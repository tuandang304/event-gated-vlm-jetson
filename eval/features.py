"""Per-frame stage values for dev sweeps: decode and run every stage (and the tracker) on every sampled frame
once, so a threshold grid can be replayed without re-decoding. The tracker here sees every sampled frame,
unlike the live cascade, which feeds it only frames that passed the earlier stages (PROTOCOL_v2 s.4).
   python -m eval.features --videos DIR --out DIR [--config ...] [--set ...]"""
import argparse
import json
from pathlib import Path

import cv2

from eval import config as C
from eval.runner import _frames, videos
from gate.stages import DetectStage, changed_fraction, hist_distance, ssim


def extract(path, cfg):
    g, w = cfg["gate"], cfg["video"]["gate_width"]
    det = DetectStage(g["detect"])
    out, prev, ph = [], None, None
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    step = max(1, round(fps / cfg["video"]["gate_fps"]))
    for k, (t, f) in enumerate(_frames(path, cfg["video"]["gate_fps"])):
        small = cv2.resize(f, (w, round(f.shape[0] * w / f.shape[1])))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        hd, ph = hist_distance(small, ph)
        e = {"t": t, "idx": k * step, "scale": f.shape[1] / w, "wh": [gray.shape[1], gray.shape[0]]}
        tracks = [(i, [round(v, 1) for v in b], c) for i, b, c in det.presence(gray, small, gray if prev is None else prev)]
        if prev is None:
            e["first"] = True
        else:
            e.update(diff=changed_fraction(gray, prev, g["diff"]["pixel_threshold"], g["diff"].get("adaptive_k", 0)),
                     ssim=ssim(gray, prev, g["ssim"]["grid"]), hist=hd, tracks=tracks)
        out.append(e)
        prev = gray
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", nargs="*")
    a = ap.parse_args()
    cfg = C.load(a.config, C.parse_set(a.set))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for v in videos(a.videos):
        if not (Path(a.out) / f"{v.stem}.json").exists():
            (Path(a.out) / f"{v.stem}.json").write_text(json.dumps(extract(v, cfg)))
            print("features", v.stem, flush=True)
