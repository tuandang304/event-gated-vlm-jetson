"""Real-footage test set with exact GT: an empty-scene background (temporal median of a real clip)
alternates with real clip segments. GT events = the inserted segments (construction, not hand labels).
usage: compose_real.py clip.avi out_dir"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

src, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
cap = cv2.VideoCapture(src)
fps, frames = cap.get(5), []
while (ok := cap.read())[0]:
    frames.append(ok[1])
bg = np.median(np.stack(frames[::10]), axis=0).astype(np.float32)
H, W = bg.shape[:2]
plan = [("idle", 10), ("clip", 8, 5.0), ("idle", 12), ("clip", 18, 6.0), ("idle", 10), ("clip", 40, 5.0),
        ("idle", 15), ("clip", 60, 6.0), ("idle", 10)]  # clip: (start_s in source, dur_s)
rng = np.random.default_rng(0)
vw = cv2.VideoWriter(str(out / "real.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
t, events = 0.0, []
for p in plan:
    n = int(p[-1] * fps) if p[0] == "clip" else int(p[1] * fps)
    for i in range(n):
        if p[0] == "clip":
            f = frames[int(p[1] * fps) + i]
        else:
            f = np.clip(bg + rng.normal(0, 2, bg.shape) + (25 if (i // int(fps)) % 6 == 5 and i % int(fps) < 3 else 0), 0, 255).astype(np.uint8)
        vw.write(f)
    if p[0] == "clip":
        events.append({"t_start": t, "t_end": t + n / fps, "action": "walking", "objects": ["person"]})
    t += n / fps
vw.release()
(out / "real.json").write_text(json.dumps({"video": "real.mp4", "events": events}, indent=1))
print(t, events)
