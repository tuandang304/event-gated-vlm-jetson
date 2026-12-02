"""Synthetic test video + GT (smoke tests only; says nothing about real-scene performance).
Grey noisy background, coloured boxes crossing the frame (events), global brightness flickers
(distractors that should be gated out by SSIM/detect, not by diff)."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def make(out_dir, name="synth", dur=60, fps=15, seed=0):
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    W, H = 640, 360
    events = [(8, 12), (22, 27), (40, 43), (50, 56)]  # object visible [t0, t1]
    flickers = [(16.0, 16.3), (33.0, 33.3)]
    vw = cv2.VideoWriter(str(out_dir / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for i in range(dur * fps):
        t = i / fps
        f = np.full((H, W, 3), 110, np.uint8)
        f = np.clip(f + rng.normal(0, 2, f.shape), 0, 255).astype(np.uint8)
        if any(a <= t <= b for a, b in flickers):
            f = np.clip(f.astype(int) + 40, 0, 255).astype(np.uint8)
        for k, (a, b) in enumerate(events):
            if a <= t <= b:
                x = int((t - a) / (b - a) * (W - 80))
                cv2.rectangle(f, (x, 140 + 20 * k), (x + 70, 200 + 20 * k), (0, 0, 255), -1)
        vw.write(f)
    vw.release()
    gt = {"video": f"{name}.mp4", "events": [{"t_start": a, "t_end": b, "action": "moving", "objects": ["box"]} for a, b in events]}
    (out_dir / f"{name}.json").write_text(json.dumps(gt, indent=1))
    return out_dir


if __name__ == "__main__":
    make(sys.argv[1] if len(sys.argv) > 1 else "data/synth")
