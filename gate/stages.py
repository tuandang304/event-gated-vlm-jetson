"""The three gate stages. Each: run(frame_gray, frame_bgr, prev_gray, cfg) -> (fired, value)."""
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


class DiffStage:
    name = "diff"

    def __init__(self, c):
        self.px, self.frac = c["pixel_threshold"], c["min_changed_frac"]

    def run(self, gray, bgr, prev):
        changed = float((cv2.absdiff(gray, prev) > self.px).mean())
        return changed >= self.frac, changed


class SSIMStage:
    name = "ssim"

    def __init__(self, c):
        self.thr, self.grid = c["threshold"], c["grid"]

    def run(self, gray, bgr, prev):
        s = ssim(gray, prev, self.grid)
        return s < self.thr, s


class DetectStage:
    """Detector + tracker. Fires on a new confirmed track or a track that moved > min_motion.
    Value = (#new + #moved tracks). Tracker state persists across skipped frames (cascade gaps)."""
    name = "detect"

    def __init__(self, c):
        self.c, self.hits, self.last = c, {}, {}
        if c["backend"] == "ultralytics":
            from ultralytics import YOLO  # optional dep, weights are a local file
            self.model = YOLO(c["weights"])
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
            return list(zip(r.boxes.id.int().tolist(), r.boxes.xyxy.tolist()))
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
            out.append((i, b))
        self.prev_boxes = dict(out)
        return out

    @staticmethod
    def _iou(a, b):
        iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
        if iw <= 0 or ih <= 0:
            return 0.0
        i = iw * ih
        return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)

    def run(self, gray, bgr, prev):
        w, new, moved = gray.shape[1], 0, 0
        for tid, b in self._tracks(gray, bgr, prev):
            cx = (b[0] + b[2]) / 2
            self.hits[tid] = self.hits.get(tid, 0) + 1
            if self.hits[tid] == self.c["min_hits"]:
                new += 1
            elif tid in self.last and abs(cx - self.last[tid]) / w > self.c["min_motion"]:
                moved += 1
            self.last[tid] = cx
        return new + moved > 0, float(new + moved)


STAGES = {"diff": DiffStage, "ssim": SSIMStage, "detect": DetectStage}
