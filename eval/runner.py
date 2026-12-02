"""Run one method (gate | periodic:<s>) over recorded videos; one JSON per video in runs/<tag>/."""
import argparse
import json
import time
from pathlib import Path

import cv2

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


def run_video(path, method, cfg, vlm, power=True):
    records, calls = [], []

    def call(frames, t):
        rec, lat = vlm.describe(frames, t)
        records.append(rec)
        calls.append({"t": t, "latency_s": lat, "n_images": len(frames)})

    gate = None
    if method == "gate":
        gate, builder = Cascade(cfg), EventBuilder(cfg["scoring"])
    else:
        period = float(method.split(":")[1])
        next_t = 0.0
    w, n_frames = cfg["video"]["gate_width"], 0
    t0 = time.perf_counter()
    with Tegrastats(cfg["eval"]["tegrastats_interval_ms"], power) as tg:
        for t, f in _frames(path, cfg["video"]["gate_fps"] if gate else 1000):
            n_frames += 1
            if gate:
                small = cv2.resize(f, (w, round(f.shape[0] * w / f.shape[1])))
                fired, sc, _ = gate.step(small)
                ev = builder.push(t, sc, f) if fired else builder.tick(t)
                if ev and ev.frames:
                    call([x[2] for x in ev.frames], max(ev.frames)[1])
            elif t >= next_t:
                call([f], t)
                next_t = (int(t / period) + 1) * period
        if gate and (ev := builder.flush()) and ev.frames:
            call([x[2] for x in ev.frames], max(ev.frames)[1])
    return {"video": Path(path).name, "method": method, "frames": n_frames, "wall_s": time.perf_counter() - t0,
            "records": records, "calls": calls, "power": tg.result,
            "gate": {"frames": gate.frames, "fired": gate.fired, "stage_runs": gate.runs, "stage_s": gate.secs} if gate else None}


def run_all(video_dir, method, tag, cfg, out_root="runs", cache=None, power=True, resume=False):
    out = Path(out_root) / tag
    out.mkdir(parents=True, exist_ok=True)
    vlm = VLM(cfg["vlm"], cache)
    for v in sorted(Path(video_dir).glob("*.mp4")):
        if resume and (out / f"{v.stem}.json").exists():  # rescoring: raw outputs already on disk
            continue
        (out / f"{v.stem}.json").write_text(json.dumps(run_video(v, method, cfg, vlm, power), indent=1))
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
