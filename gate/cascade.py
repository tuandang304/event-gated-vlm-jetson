"""Cascade: [hist] -> diff -> SSIM -> detect+track. A stage runs only if every earlier enabled stage
fired. Disabling a stage (ablation) removes it from the chain. step(feat=...) replays cached stage values."""
import time
import cv2
from gate.stages import STAGES
from gate.events import score


class Cascade:
    ORDER = ["hist", "diff", "ssim", "detect"]

    def __init__(self, cfg):
        g = cfg["gate"]
        self.thr, self.scfg = g, cfg["scoring"]
        self.stages = [STAGES[n](g[n]) for n in self.ORDER if g["stages"].get(n)]
        self.detect = next((s for s in self.stages if s.name == "detect"), None)
        assert self.stages, "at least one gate stage must be enabled"
        self.prev = None
        self.runs = {s.name: 0 for s in self.stages}
        self.secs = {s.name: 0.0 for s in self.stages}
        self.frames = self.fired = 0
        self.detect_ran = False

    def step(self, bgr=None, feat=None):
        """-> (fired, score, {stage: value}). First frame only primes the reference. `feat` (dev sweeps):
        {"diff", "ssim", "hist", "tracks"} precomputed for this frame; None for the first frame."""
        if feat is None:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            prev, self.prev = self.prev, gray
            if self.stages[0].name == "hist" and prev is None:
                self.stages[0].run(gray, bgr, gray)  # prime its histogram
            if prev is None:
                return False, 0.0, {}
        elif feat.get("first"):
            return False, 0.0, {}
        else:
            gray = bgr = prev = None
        if self.detect:
            self.detect.tracks, self.detect.active, self.detect_ran = [], set(), False
        self.frames += 1
        vals = {}
        for s in self.stages:
            t0 = time.perf_counter()
            fired, vals[s.name] = s.run(gray, bgr, prev, None if feat is None else feat["tracks" if s.name == "detect" else s.name])
            self.secs[s.name] += time.perf_counter() - t0
            self.runs[s.name] += 1
            self.detect_ran = self.detect_ran or s.name == "detect"
            if not fired:
                return False, 0.0, vals
        self.fired += 1
        return True, score(vals, self.scfg, self.thr), vals

    def presence(self, bgr=None, feat=None):
        """Confirmed tracks visible now (heartbeat). Reuses this frame's detection if stage 3 already ran."""
        if self.detect is None:
            return []
        if self.detect_ran:
            return [x for x in self.detect.tracks if self.detect.hits.get(x[0], 0) >= self.detect.c["min_hits"]]
        t0 = time.perf_counter()
        gray = None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        tr = self.detect.confirmed(gray, bgr, self.prev, feat.get("tracks", []) if feat else None)
        self.secs["detect"] += time.perf_counter() - t0
        self.runs["detect"] += 1
        return tr
