"""Event scoring and key-frame selection: fired frames are grouped into events; each event
yields its top-k scoring frames."""
from dataclasses import dataclass, field


@dataclass
class Event:
    t_start: float
    t_end: float
    frames: list = field(default_factory=list)  # (score, t, payload)
    peak: float = 0.0


def score(vals, c, thr):
    """vals: stage name -> measured value (only stages that ran). Weighted evidence sum."""
    s = 0.0
    if "diff" in vals:
        s += c["w_diff"] * min(vals["diff"] / (4 * thr["diff"]["min_changed_frac"]), 1.0)
    if "hist" in vals:  # hist-only baseline: pick the frame with the largest histogram change
        s += vals["hist"]
    if "ssim" in vals:
        s += c["w_ssim"] * max(0.0, 1.0 - vals["ssim"])
    if "detect" in vals:
        s += c["w_detect"] * vals["detect"]
    return s


class EventBuilder:
    def __init__(self, c):
        self.c, self.cur = c, None

    def push(self, t, sc, payload):
        """Feed a fired frame. Returns the previous event if this frame starts a new one."""
        done = None
        if self.cur and (t - self.cur.t_end > self.c["event_gap_s"]
                         or t - self.cur.t_start > self.c["max_event_s"]):
            done, self.cur = self.cur, None
        if self.cur is None:
            self.cur = Event(t, t)
        e = self.cur
        e.t_end, e.peak = t, max(e.peak, sc)
        e.frames.append((sc, t, payload))
        # keep memory bounded: only the current top-k candidates are retained
        e.frames = self.select(e.frames)
        return self._ok(done)

    def tick(self, t):
        """Call every frame: closes the open event once the gap has passed."""
        if self.cur and t - self.cur.t_end > self.c["event_gap_s"]:
            done, self.cur = self.cur, None
            return self._ok(done)

    def flush(self):
        done, self.cur = self.cur, None
        return self._ok(done)

    def _ok(self, e):
        return e if e and e.peak >= self.c["min_event_score"] else None

    def select(self, frames):
        keep = []
        for f in sorted(frames, key=lambda f: -f[0]):
            if all(abs(f[1] - k[1]) >= self.c["min_keyframe_gap_s"] for k in keep):
                keep.append(f)
            if len(keep) == self.c["keyframes_per_event"]:
                break
        return sorted(keep, key=lambda f: f[1])
