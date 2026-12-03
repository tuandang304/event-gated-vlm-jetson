"""Qualitative / breakdown figures from real frames and raw run outputs.
   python scripts/make_figs_qual.py --results results --videos TEST_DIR --out paper/figs
Panels use the same gate code (gate/stages.py) on the same frames; YOLO boxes in the anatomy figure are
recomputed with the gate's yolov8n weights on the figure host (illustration, not a measurement)."""
import argparse
import json
import textwrap
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gate.stages import ssim  # noqa: E402

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
                     "font.size": 7, "pdf.fonttype": 42})
W = 16.0 / 2.54


def frame(path, t):
    c = cv2.VideoCapture(str(path))
    c.set(cv2.CAP_PROP_POS_FRAMES, round(t * c.get(cv2.CAP_PROP_FPS)))
    ok, f = c.read()
    assert ok, (path, t)
    return f


def rec(results, video, t):
    r = json.loads((Path(results) / "test_rep0" / "gate" / f"{video}.json").read_text())
    return min(r["records"], key=lambda x: abs(x["timestamp"] - t))


def show(ax, img, title):
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img, cmap=None if img.ndim == 3 else "gray")
    ax.set_title(title, fontsize=7, loc="left")
    ax.axis("off")


def anatomy(a, out):
    vid, t = "worker-zone-detection", 35.44
    p = Path(a.videos) / f"{vid}.mp4"
    cur, prev = frame(p, t), frame(p, t - 0.2)
    w = 320
    sm = lambda f: cv2.resize(f, (w, round(f.shape[0] * w / f.shape[1])))
    g, gp = cv2.cvtColor(sm(cur), cv2.COLOR_BGR2GRAY), cv2.cvtColor(sm(prev), cv2.COLOR_BGR2GRAY)
    mask = (cv2.absdiff(g, gp) > 25).astype(np.uint8) * 255
    # SSIM 8x8 cell map (same formula as gate/stages.py)
    cells = np.array([[ssim(g[i * g.shape[0] // 8:(i + 1) * g.shape[0] // 8, j * w // 8:(j + 1) * w // 8],
                            gp[i * g.shape[0] // 8:(i + 1) * g.shape[0] // 8, j * w // 8:(j + 1) * w // 8]) for j in range(8)] for i in range(8)])
    from ultralytics import YOLO
    det = YOLO(a.weights)(sm(cur), imgsz=320, conf=0.3, verbose=False)[0]
    boxed = sm(cur).copy()
    for b, c in zip(det.boxes.xyxy.int().tolist(), det.boxes.cls.int().tolist()):
        cv2.rectangle(boxed, b[:2], b[2:], (0, 200, 255), 2)
        cv2.putText(boxed, det.names[c], (b[0], b[1] - 3), 0, 0.4, (0, 200, 255), 1)
    r = rec(a.results, vid, t)
    fig, ax = plt.subplots(1, 5, figsize=(W, 1.45), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.25]})
    show(ax[0], sm(prev), "(a) frame $t-0.2$ s")
    show(ax[1], mask, f"(b) diff: {100 * (mask > 0).mean():.1f}% changed")
    im = ax[2].imshow(cells, cmap="magma", vmin=min(0.5, cells.min()), vmax=1)
    ax[2].set_title(f"(c) SSIM 8x8, worst {cells.min():.2f}", fontsize=7, loc="left")
    ax[2].axis("off")
    i, j = np.unravel_index(cells.argmin(), cells.shape)
    ax[2].add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="cyan", lw=1.2))
    show(ax[3], boxed, "(d) YOLO-n + track")
    txt = json.dumps({k: r[k] for k in ("timestamp", "objects", "action", "description", "confidence")}, indent=0)
    ax[4].text(0, 1, "(e) VLM record (raw)\n" + "\n".join(textwrap.fill(l, 34) for l in txt.splitlines()),
               va="top", family="monospace", fontsize=5.6)
    ax[4].axis("off")
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "anatomy.pdf")
    fig.savefig(out / "anatomy.png", dpi=200)


def gallery(a, out):
    picks = [("worker-zone-detection", 35.44, "ok"), ("one-by-one-person-detection", 7.0, "ok"),
             ("worker-zone-detection", 72.27, "ok"), ("one-by-one-person-detection", 92.8, "error")]
    fig, ax = plt.subplots(2, 4, figsize=(W, 2.35), gridspec_kw={"height_ratios": [1.2, 0.75]})
    for k, (vid, t, tag) in enumerate(picks):
        r = rec(a.results, vid, t)
        show(ax[0, k], frame(Path(a.videos) / f"{vid}.mp4", r["timestamp"]), f"{vid.split('-')[0]} @ {r['timestamp']:.1f} s")
        s = f"action: {r['action']}\nobjects: {', '.join(r['objects'])}\n" + textwrap.fill(r["description"], 30)
        ax[1, k].text(0, 1, s, va="top", fontsize=6, color="firebrick" if tag == "error" else "black")
        ax[1, k].axis("off")
    ax[1, 3].text(0, 0.0, "hallucinated detail (red)", fontsize=6, color="firebrick")
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "gallery.pdf")
    fig.savefig(out / "gallery.png", dpi=200)


def breakdown(a, out):
    meths = [("periodic_1s", "Periodic 1 s"), ("periodic_2s", "Periodic 2 s"), ("periodic_5s", "Periodic 5 s"),
             ("periodic_matched", "Periodic (matched)"), ("diff_only", "Diff-only"), ("gate", "Full gate")]
    vlm, gate, other, calls = [], [], [], []
    for m, _ in meths:
        runs = [json.loads(f.read_text()) for f in (Path(a.results) / "test_rep0" / m).glob("*.json")]
        v = sum(c["latency_s"] for r in runs for c in r["calls"])
        g = sum(sum(r["gate"]["stage_s"].values()) for r in runs if r["gate"])
        vlm.append(v), gate.append(g), other.append(sum(r["wall_s"] for r in runs) - v - g)
        calls.append(sum(len(r["calls"]) for r in runs))
    T = sum(cv2.VideoCapture(str(p)).get(7) / cv2.VideoCapture(str(p)).get(5) for p in Path(a.videos).glob("*.mp4"))
    fig, ax = plt.subplots(figsize=(W * 0.75, 2.4))
    y = np.arange(len(meths))
    ax.barh(y, vlm, color="#4C72B0", label="VLM calls")
    ax.barh(y, gate, left=vlm, color="#DD8452", label="gate stages")
    ax.barh(y, other, left=np.add(vlm, gate), color="0.7", label="decode/other")
    for i, c in enumerate(calls):
        ax.text(vlm[i] + gate[i] + other[i] + 5, i, f"{c} calls", va="center", fontsize=6)
    ax.axvline(T, color="k", ls="--", lw=0.8)
    ax.text(T + 4, -0.45, "video length (real time)", fontsize=6, va="center")
    ax.set_yticks(y, [n for _, n in meths])
    ax.invert_yaxis()
    ax.set_xlabel("Wall time on Jetson Orin Nano, both test clips, repeat 1 (s)")
    ax.legend(fontsize=6, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "breakdown.pdf")
    fig.savefig(out / "breakdown.png", dpi=200)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--videos", required=True)
    ap.add_argument("--weights", default="models/yolov8n.pt")
    ap.add_argument("--out", default="paper/figs")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    anatomy(a, out)
    gallery(a, out)
    breakdown(a, out)
    print("wrote", out)
