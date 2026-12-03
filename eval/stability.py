"""Long-run memory test of the VLM server: send key-frames from a video back to back for N minutes and log
the server's resident memory (ps) and system RAM (tegrastats line) after every request.
   python -m eval.stability --video V --pid SERVER_PID --minutes 45 --out log.jsonl"""
import argparse
import json
import re
import subprocess
import time

import cv2

from eval import config as C
from vlm.backends import VLM

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--minutes", type=float, default=45)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/v2.yaml")
    a = ap.parse_args()
    vlm = VLM(C.load(a.config, {"vlm.backend": "llamacpp"})["vlm"])
    cap = cv2.VideoCapture(a.video)
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    tg = subprocess.Popen(["tegrastats", "--interval", "1000"], stdout=subprocess.PIPE, text=True)
    t0, k = time.time(), 0
    with open(a.out, "w") as f:
        while time.time() - t0 < a.minutes * 60:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(k * 2 * fps) % n)  # a new frame every request (2 s of video apart)
            ok, fr = cap.read()
            try:
                _, lat = vlm.describe([fr], k)
                err = None
            except OSError as e:  # server died (e.g. OOM kill): record and stop
                lat, err = None, repr(e)
            rss = subprocess.run(["ps", "-o", "rss=", "-p", str(a.pid)], capture_output=True, text=True).stdout.strip()
            line = tg.stdout.readline()
            ram = re.search(r"RAM (\d+)/", line)
            f.write(json.dumps({"k": k, "t": time.time() - t0, "lat": lat, "rss_kib": int(rss) if rss else None,
                                "ram_mib": int(ram[1]) if ram else None, "err": err}) + "\n")
            f.flush()
            k += 1
            if err or not rss:
                break
    tg.terminate()
