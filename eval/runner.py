"""Run one method (gate | periodic:<s>) over recorded videos; one JSON per video in runs/<tag>/."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from eval import config as C
from eval.power import Tegrastats
from gate.cascade import Cascade
from gate.events import EventBuilder
from vlm.backends import VLM


def _frames(path, fps_out):
    """Yield (t, full-res BGR) at ~fps_out; skipped frames are only grabbed, not decoded."""
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened(), f"cannot open {path}"
    fps = cap.get(cv2.CAP_PROP_FPS)
    step, i = max(1, round(fps / fps_out)), 0
    while cap.grab():
        if i % step == 0:
            ok, f = cap.retrieve()
            if not ok:
                break
            yield i / fps, f
        i += 1
    cap.release()


def _frame_at(path, idx):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, f = cap.read()
    cap.release()
    assert ok, (path, idx)
    return f


def _periodic_frames(path, period):
    """Yield (t, frame) for the first frame at or after k*period, k = 0, 1, ...; other frames are only grabbed
    (not decoded), so periodic baselines pay the same decode cost per used frame as the gate."""
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened(), f"cannot open {path}"
    fps, i, k = cap.get(cv2.CAP_PROP_FPS), 0, 0
    while cap.grab():
        t = i / fps
        if t >= k * period - 1e-9:
            ok, f = cap.retrieve()
            if not ok:
                break
            yield t, f
            k = int(t / period + 1e-9) + 1
        i += 1
    cap.release()


def _roi(frame, boxes, margin=0.2):
    """Crop the union of track boxes (gate resolution, scaled to the frame) plus a margin; full frame if none."""
    if not boxes:
        return frame
    b = np.array(boxes, float)
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    mx, my = (x1 - x0) * margin + 16, (y1 - y0) * margin + 16
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = int(max(0, x0 - mx)), int(max(0, y0 - my)), int(min(W, x1 + mx)), int(min(H, y1 + my))
    return frame[y0:y1, x0:x1]


def run_video(path, method, cfg, vlm, power=True, feats=None, realtime=False):
    """method: gate | periodic:<s>. feats: cached per-frame stage values (dev sweeps only; frames are then
    decoded only for VLM calls). realtime: pace the loop to video time and drop frames that arrive while busy
    (measures event-to-alert latency directly)."""
    records, calls, dropped = [], [], 0
    vc, lc = cfg["vlm"], cfg.get("lifecycle", {})

    def call(payloads, t, t_issue):
        frames = [p[0] if p[0] is not None else _frame_at(path, p[2]) for p in payloads]
        boxes = [p[1] for p in payloads]
        if vc.get("roi"):
            frames = [_roi(f, [x[1] for x in bx]) for f, bx in zip(frames, boxes)]
        if vc["backend"] == "none":  # detector-only baseline: the tracks are the alert, no VLM
            rec = {"objects": sorted({x[2] for bx in boxes for x in bx}), "action": "detected", "description": "",
                   "confidence": 1.0, "timestamp": t}
            lat = 0.0
        else:
            rec, lat = vlm.describe(frames, t)
        records.append(rec)
        calls.append({"t": t, "t_issue": t_issue, "latency_s": lat, "n_images": len(frames),
                      "t_done": time.perf_counter() - t0 if realtime else None})

    gate = None
    if method == "gate":
        gate, builder = Cascade(cfg), EventBuilder(cfg["scoring"])  # loads (and warms up) the detector before t0
        sx = None
        if feats is not None and gate.detect:
            gate.detect.c = {**gate.detect.c, "frame_wh": feats[0]["wh"]}
        src = ((e["t"], None, e) for e in feats) if feats is not None else \
            ((t, f, None) for t, f in _frames(path, cfg["video"]["gate_fps"]))
    else:
        src = ((t, f, None) for t, f in _periodic_frames(path, float(method.split(":")[1])))
    w, n_frames, last_hb, H = cfg["video"]["gate_width"], 0, 0.0, lc.get("heartbeat_s", 0)
    H = H if gate and gate.detect else 0  # the heartbeat asks the detector whether anything is still there
    with Tegrastats(cfg["eval"]["tegrastats_interval_ms"], power) as tg:
        t0 = time.perf_counter()
        for t, f, feat in src:
            if realtime:
                lag = time.perf_counter() - t0 - t
                if lag < 0:
                    time.sleep(-lag)
                elif lag > 0.25:  # camera frame arrived while we were busy: a live system would not see it
                    dropped += 1
                    continue
            n_frames += 1
            if gate:
                if f is not None:
                    small = cv2.resize(f, (w, round(f.shape[0] * w / f.shape[1])))
                    sx = f.shape[1] / w
                else:
                    small = None
                    sx = feat.get("scale", 1.0)
                fired, sc, _ = gate.step(small, feat)
                scale = lambda tr: [(i, [v * sx for v in b], c) for i, b, c in tr]
                act = [x for x in (gate.detect.tracks if gate.detect else []) if x[0] in gate.detect.active] if gate.detect else []
                payload = (f, scale(act or (gate.detect.tracks if gate.detect else [])), feat["idx"] if feat else None)
                ev = builder.push(t, sc, payload) if fired else builder.tick(t)
                if ev and ev.frames:
                    call([x[2] for x in ev.frames], max(ev.frames, key=lambda x: x[0])[1], t)
                    last_hb = t
                elif H and builder.cur is None and t - last_hb >= H and n_frames > 1:
                    last_hb = t  # one presence check per H seconds, whatever its answer
                    tr = gate.presence(small, feat)
                    if tr:
                        call([(f, scale(tr), feat["idx"] if feat else None)], t, t)
            else:
                call([(f, [], None)], t, t)
        if gate and (ev := builder.flush()) and ev.frames:
            call([x[2] for x in ev.frames], max(ev.frames, key=lambda x: x[0])[1], t)
    return {"video": Path(path).name, "method": method, "frames": n_frames, "dropped": dropped,
            "wall_s": time.perf_counter() - t0, "records": records, "calls": calls, "power": tg.result,
            "gate": {"frames": gate.frames, "fired": gate.fired, "stage_runs": gate.runs, "stage_s": gate.secs} if gate else None}


def videos(d):
    return sorted([*Path(d).glob("*.mp4"), *Path(d).glob("*.avi")])


def run_all(video_dir, method, tag, cfg, out_root="runs", cache=None, power=True, resume=False, feat_dir=None,
            realtime=False, only=None, vlm=None):
    """method may be a dict {video stem: method} (per-clip periodic-matched)."""
    out = Path(out_root) / tag
    out.mkdir(parents=True, exist_ok=True)
    vlm = vlm or VLM(cfg["vlm"], cache)
    for v in videos(video_dir):
        if (only and v.stem not in only) or (resume and (out / f"{v.stem}.json").exists()):
            continue  # resume: raw outputs already on disk
        feats = json.loads((Path(feat_dir) / f"{v.stem}.json").read_text()) if feat_dir else None
        m = method[v.stem] if isinstance(method, dict) else method
        tmp = out / f"{v.stem}.json.tmp"  # atomic: a crash never leaves a half-written result that resume would skip
        tmp.write_text(json.dumps(run_video(v, m, cfg, vlm, power, feats, realtime), indent=1))
        tmp.rename(out / f"{v.stem}.json")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--method", default="gate", help="gate | periodic:1 | periodic:2 | periodic:5")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", nargs="*", help="dotted overrides, e.g. gate.ssim.threshold=0.9")
    a = ap.parse_args()
    cfg = C.load(a.config, C.parse_set(a.set))
    print(run_all(a.videos, a.method, a.tag, cfg, power=cfg["eval"]["power"]))
