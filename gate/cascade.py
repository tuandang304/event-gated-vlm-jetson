"""Cascade: diff -> SSIM -> detect+track. A stage runs only if every earlier enabled stage
fired. Disabling a stage (ablation) removes it from the chain."""
import time
import cv2
from gate.stages import STAGES
from gate.events import score


class Cascade:
    ORDER = ["diff", "ssim", "detect"]

    def __init__(self, cfg):
        g = cfg["gate"]
        self.thr, self.scfg = g, cfg["scoring"]
        self.stages = [STAGES[n](g[n]) for n in self.ORDER if g["stages"][n]]
        assert self.stages, "at least one gate stage must be enabled"
        self.prev = None
        self.runs = {s.name: 0 for s in self.stages}
        self.secs = {s.name: 0.0 for s in self.stages}
        self.frames = self.fired = 0

    def step(self, bgr):
        """-> (fired, score, {stage: value}). First frame only primes the reference."""
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        prev, self.prev = self.prev, gray
        if prev is None:
            return False, 0.0, {}
        self.frames += 1
        vals = {}
        for s in self.stages:
            t0 = time.perf_counter()
            fired, vals[s.name] = s.run(gray, bgr, prev)
            self.secs[s.name] += time.perf_counter() - t0
            self.runs[s.name] += 1
            if not fired:
                return False, 0.0, vals
        self.fired += 1
        return True, score(vals, self.scfg, self.thr), vals
