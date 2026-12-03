"""Long-run memory test of the VLM server: send a new frame on every request (stepping through all clips in a
directory, 2 s apart, without wrapping) for N minutes, and log the server's resident memory (ps) and system RAM in
use (MemTotal - MemAvailable from /proc/meminfo) after each request. Stops when the server dies.
   python -m eval.stability --videos DIR --pid SERVER_PID --minutes 45 --out log.jsonl"""
import argparse
import json
import subprocess
import time

import cv2

from eval import config as C
from eval.runner import videos
from vlm.backends import VLM


def frames(d, step_s=2.0):
    for v in videos(d):
        cap = cv2.VideoCapture(str(v))
        fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for i in range(0, n, int(step_s * fps)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, f = cap.read()
            if ok:
                yield f
        cap.release()


def mem_used_mib():
    m = dict(l.split(":") for l in open("/proc/meminfo"))
    kb = lambda k: int(m[k].split()[0])
    return (kb("MemTotal") - kb("MemAvailable")) / 1024


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--minutes", type=float, default=45)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/v2.yaml")
    a = ap.parse_args()
    vlm = VLM(C.load(a.config, {"vlm.backend": "llamacpp"})["vlm"])
    t0 = time.time()
    with open(a.out, "w") as f:
        for k, fr in enumerate(frames(a.videos)):
            if time.time() - t0 > a.minutes * 60:
                break
            try:
                _, lat = vlm.describe([fr], k)
                err = None
            except Exception as e:  # noqa: BLE001 - any failure here (server killed) ends the test and is recorded
                lat, err = None, repr(e)
            rss = subprocess.run(["ps", "-o", "rss=", "-p", str(a.pid)], capture_output=True, text=True).stdout.strip()
            f.write(json.dumps({"k": k, "t": time.time() - t0, "lat": lat, "rss_kib": int(rss) if rss else None,
                                "mem_used_mib": mem_used_mib(), "err": err}) + "\n")
            f.flush()
            if err or not rss:
                break
