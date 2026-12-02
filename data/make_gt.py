"""GT proposal for 'a person is present' events: per-second person counts from a detector that is
NOT the gate's (yolov8m vs the gate's yolov8n), runs merged over gaps <= 1 s. Boundaries were then
checked by eye on 1 fps contact sheets (test videos). usage: make_gt.py weights.pt out_dir clip.mp4..."""
import json
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

m, out = YOLO(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
for p in map(Path, sys.argv[3:]):
    c = cv2.VideoCapture(str(p))
    fps, n = c.get(5), int(c.get(7))
    pres = []
    for t in range(int(n / fps)):
        c.set(1, int(t * fps))
        pres.append(len(m(c.read()[1], imgsz=640, conf=0.3, classes=[0], verbose=False)[0].boxes) > 0)
    ev, s = [], None
    for t, x in enumerate(pres + [False, False]):
        if x and s is None:
            s = t
        if not x and s is not None and not any(pres[t:t + 2]):
            ev.append({"t_start": float(s), "t_end": float(t), "action": "present", "objects": ["person"]})
            s = None
    (out / f"{p.stem}.json").write_text(json.dumps({"video": p.name, "events": ev}, indent=1))
    print(p.stem, [(e["t_start"], e["t_end"]) for e in ev])
