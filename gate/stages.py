"""Gate stages. Each: run(gray, bgr, prev_gray, value=None) -> (fired, value). A precomputed `value` (feature
cache, used only for dev sweeps) skips the computation and applies the threshold to it."""
import cv2
import numpy as np


def ssim(a, b, grid=1):
    """SSIM (Gaussian 11x11, sigma 1.5, Wang et al.) pooled per grid x grid cell; returns the
    worst cell. grid=1 is the usual global mean, which misses small objects."""
    a, b = a.astype(np.float32), b.astype(np.float32)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    g = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    ma, mb = g(a), g(b)
    va, vb, cov = g(a * a) - ma * ma, g(b * b) - mb * mb, g(a * b) - ma * mb
    m = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
    return float(cv2.resize(m, (grid, grid), interpolation=cv2.INTER_AREA).min())


def changed_fraction(gray, prev, px, k=0.0):
    """Fraction of pixels whose |difference| exceeds max(px, median + k * 1.4826 * MAD). k = 0 is the fixed
    v1 threshold; k > 0 raises the threshold when the whole frame changes (illumination, sensor noise)."""
    d = cv2.absdiff(gray, prev)
    thr = px
    if k > 0:
        med = float(np.median(d))
        thr = max(px, med + k * 1.4826 * float(np.median(np.abs(d.astype(np.float32) - med))))
    return float((d > thr).mean())


def hist_distance(bgr, prev_hist):
    """Bhattacharyya distance between HSV (16x8) histograms; returns (distance, this frame's histogram)."""
    h = cv2.calcHist([cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(h, h)
    return (0.0 if prev_hist is None else float(cv2.compareHist(prev_hist, h, cv2.HISTCMP_BHATTACHARYYA))), h


class DiffStage:
    name = "diff"

    def __init__(self, c):
        self.px, self.frac, self.k = c["pixel_threshold"], c["min_changed_frac"], c.get("adaptive_k", 0.0)

    def run(self, gray, bgr, prev, value=None):
        changed = changed_fraction(gray, prev, self.px, self.k) if value is None else value
        return changed >= self.frac, changed


class HistStage:
    """Classic shot/keyframe trigger: colour-histogram change between consecutive sampled frames."""
    name = "hist"

    def __init__(self, c):
        self.thr, self.prev_hist = c["threshold"], None

    def run(self, gray, bgr, prev, value=None):
        if value is None:
            value, self.prev_hist = hist_distance(bgr, self.prev_hist)
        return value >= self.thr, value


class SSIMStage:
    name = "ssim"

    def __init__(self, c):
        self.thr, self.grid = c["threshold"], c["grid"]

    def run(self, gray, bgr, prev, value=None):
        s = ssim(gray, prev, self.grid) if value is None else value
        return s < self.thr, s


class DetectStage:
    """Detector + tracker. Fires on a new confirmed track or a track that moved > min_motion.
    Value = (#new + #moved tracks). Tracker state persists across skipped frames (cascade gaps).
    motion "x" (v1): horizontal centre shift / width. "xy" (v2): centre shift / diagonal, or box area
    changed by more than area_change (approach/recede). self.tracks holds the last (id, box, class)."""
    name = "detect"

    def __init__(self, c):
        self.c, self.hits, self.last, self.tracks, self.active = c, {}, {}, [], set()
        if c["backend"] == "ultralytics":
            from ultralytics import YOLO  # optional dep, weights are a local file
            self.model = YOLO(c["weights"])
            self.model.predict(np.zeros((c["imgsz"], c["imgsz"], 3), np.uint8), imgsz=c["imgsz"], verbose=False)  # warm-up
        elif c["backend"] == "motion_proxy":
            self.model, self.prev_boxes, self.next_id = None, {}, 1
        else:
            raise ValueError(f"unknown detect backend {c['backend']}")

    def _tracks(self, gray, bgr, prev):
        """-> list of (id, (x1,y1,x2,y2))"""
        if self.model is not None:
            r = self.model.track(bgr, persist=True, tracker=self.c["tracker"], conf=self.c["conf"],
                                 imgsz=self.c["imgsz"], classes=self.c["classes"], verbose=False)[0]
            if r.boxes.id is None:
                return []
            return [(i, b, r.names[k]) for i, b, k in zip(r.boxes.id.int().tolist(), r.boxes.xyxy.tolist(), r.boxes.cls.int().tolist())]
        # motion_proxy: blobs of the frame difference + greedy IoU tracker. A stand-in so the
        # pipeline runs without weights; it is NOT YOLO/ByteTrack and must not be reported as such.
        mask = cv2.dilate((cv2.absdiff(gray, prev) > 25).astype(np.uint8), None, iterations=2)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = [(x, y, x + w, y + h) for x, y, w, h in map(cv2.boundingRect, cnts) if w * h > 30]
        out, used = [], set()
        for b in boxes:
            best = max(((self._iou(b, p), i) for i, p in self.prev_boxes.items() if i not in used),
                       default=(0, None))
            if best[0] > 0.1:
                i = best[1]
            else:
                i, self.next_id = self.next_id, self.next_id + 1
            used.add(i)
            out.append((i, b, "object"))
        self.prev_boxes = {i: b for i, b, _ in out}
        return out

    @staticmethod
    def _iou(a, b):
        iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
        if iw <= 0 or ih <= 0:
            return 0.0
        i = iw * ih
        return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)

    def presence(self, gray, bgr, prev, value=None):
        """Run the tracker on a frame and return its tracks, without a fire decision."""
        self.tracks = self._tracks(gray, bgr, prev) if value is None else value
        return self.tracks

    def confirmed(self, gray, bgr, prev, value=None):
        """Heartbeat check: tracks seen at least min_hits times (counting this frame)."""
        out = []
        for x in self.presence(gray, bgr, prev, value):
            self.hits[x[0]] = self.hits.get(x[0], 0) + 1
            if self.hits[x[0]] >= self.c["min_hits"]:
                out.append(x)
        return out

    def run(self, gray, bgr, prev, value=None):
        mode, W = self.c.get("motion", "x"), self.c.get("frame_wh", None)
        self.active = set()
        for tid, b, _ in self.presence(gray, bgr, prev, value):
            w, h = (gray.shape[1], gray.shape[0]) if gray is not None else W
            self.hits[tid] = self.hits.get(tid, 0) + 1
            if self.hits[tid] == self.c["min_hits"]:
                self.active.add(tid)
            elif tid in self.last:
                p = self.last[tid]
                if mode == "x":
                    mv = abs((b[0] + b[2]) / 2 - (p[0] + p[2]) / 2) / w > self.c["min_motion"]
                else:
                    shift = np.hypot((b[0] + b[2] - p[0] - p[2]) / 2, (b[1] + b[3] - p[1] - p[3]) / 2) / np.hypot(w, h)
                    area = lambda q: max((q[2] - q[0]) * (q[3] - q[1]), 1e-6)
                    mv = shift > self.c["min_motion"] or abs(np.log(area(b) / area(p))) > np.log1p(self.c.get("area_change", 0.5))
                if mv:
                    self.active.add(tid)
            if mode == "x" or tid in self.active or tid not in self.last:
                self.last[tid] = b  # v2 ("xy"): motion is measured from the box at the last trigger, so slow walkers accumulate
        return bool(self.active), float(len(self.active))


STAGES = {"hist": HistStage, "diff": DiffStage, "ssim": SSIMStage, "detect": DetectStage}
