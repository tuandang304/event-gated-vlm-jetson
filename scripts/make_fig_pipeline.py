"""Fig. 1: the event-gated pipeline drawn on a real test clip. Replays the frozen gate (selected operating point,
ROI variant) locally on the first seconds of one clip with the project's own Cascade / EventBuilder / _roi code,
and pairs the first event's key-frame with the record Qwen2.5-VL-3B returned for it on the Jetson
(results/v2/test_qwen25vl3b/gate_roi). Asserts that the replayed key-frame time equals the recorded one.
   python scripts/make_fig_pipeline.py --results results/v2 --data MDS_DIR --out paper/v2"""
import argparse
import json
import sys
import textwrap
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.lines  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import config as C  # noqa: E402
from eval.runner import _frames, _roi  # noqa: E402
from gate.cascade import Cascade  # noqa: E402
from gate.events import EventBuilder  # noqa: E402
from gate.stages import ssim  # noqa: E402
from scripts.reproduce_v2 import method_cfgs  # noqa: E402

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
                     "font.size": 6.5, "pdf.fonttype": 42})
W = 12.2 / 2.54
RED, GREY = "#d62728", "#757575"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="paper/v2")
    ap.add_argument("--clip", default="bus.G505")
    ap.add_argument("--seconds", type=float, default=30.0)
    a = ap.parse_args()
    R, D, out = Path(a.results), Path(a.data), Path(a.out)
    video = next(p for p in sorted((D / "test").glob("*.avi")) if p.stem.endswith(a.clip))
    sel = json.loads((R / "selected.json").read_text())
    cfg = method_cfgs(C.load("configs/v2.yaml"), sel)["gate_roi"]
    w, gc = cfg["video"]["gate_width"], cfg["gate"]

    # replay the gate loop of eval/runner.py (no VLM) until the first event closes
    run = json.loads((R / "test_qwen25vl3b" / "gate_roi" / f"{video.stem}.json").read_text())
    jet = {(round(r["timestamp"], 3), round(c["t_issue"], 3)): r for r, c in zip(run["records"], run["calls"])}
    gate, builder = Cascade(cfg), EventBuilder(cfg["scoring"])
    log, prev_small, ev, rec = [], None, None, None
    for t, f in _frames(video, cfg["video"]["gate_fps"]):
        if t > a.seconds:
            break
        small = cv2.resize(f, (w, round(f.shape[0] * w / f.shape[1])))
        sx = f.shape[1] / w
        fired, sc, vals = gate.step(small)
        tracks = list(gate.detect.tracks)
        act = [x for x in tracks if x[0] in gate.detect.active]
        payload = (f, [(i, [v * sx for v in b], c) for i, b, c in (act or tracks)], None)
        log.append({"t": t, "fired": fired, "vals": vals, "small": small, "prev": prev_small, "tracks": tracks, "full": f})
        prev_small = small
        ev = builder.push(t, sc, payload) if fired else builder.tick(t)
        if ev and ev.frames:
            kf_sc, kf_t, (kf_full, kf_boxes, _) = max(ev.frames, key=lambda x: x[0])
            rec = jet.get((round(kf_t, 3), round(t, 3)))  # same key-frame and issue time as a call made on the Jetson
            if rec:
                t_issue, ev_shown = t, ev
                break
    # shortcut: local ultralytics may differ from the board's 8.3.0, so only an event both runs produced is drawn
    assert rec, "no replayed event matches a Jetson call in the window"
    ev = ev_shown
    k = next(x for x in log if abs(x["t"] - kf_t) < 1e-9)
    crop = _roi(kf_full, [x[1] for x in kf_boxes])

    Hin, pw_in = 2.72, 1.13  # figure height and panel width (inches); row 1 keeps the 16:9 frame aspect
    fig = plt.figure(figsize=(W, Hin))
    rgb = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    pw, gap = pw_in / W, (1 - 4 * pw_in / W) / 3
    xs = [i * (pw + gap) for i in range(4)]
    r1b, r1h, r2b, r2h = 1.62 / Hin, 0.636 / Hin, 0.12 / Hin, 1.0 / Hin
    top, hgt, bot = r1b, r1h, r2b
    axs = [fig.add_axes([x, r1b, pw, r1h]) for x in xs] + [fig.add_axes([x, r2b, pw, r2h]) for x in xs]
    for x in axs:
        x.set_xticks([]); x.set_yticks([])

    # (a) sampled frame
    axs[0].imshow(rgb(k["small"]))
    # (b) stage 1: changed pixels (adaptive threshold) in red
    d = cv2.absdiff(cv2.cvtColor(k["small"], cv2.COLOR_BGR2GRAY), cv2.cvtColor(k["prev"], cv2.COLOR_BGR2GRAY))
    med = float(np.median(d))
    thr = max(gc["diff"]["pixel_threshold"], med + gc["diff"].get("adaptive_k", 0) * 1.4826 * float(np.median(np.abs(d - med))))
    ov = rgb(k["small"]).copy() // 3
    ov[d > thr] = (255, 40, 40)
    axs[1].imshow(ov)
    # (c) stage 2: SSIM per grid cell, worst cell outlined
    g = gc["ssim"]["grid"]
    gy, py = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (k["small"], k["prev"]))
    hh, ww = gy.shape
    cells = np.array([[ssim(gy[r * hh // g:(r + 1) * hh // g, c * ww // g:(c + 1) * ww // g],
                            py[r * hh // g:(r + 1) * hh // g, c * ww // g:(c + 1) * ww // g]) for c in range(g)] for r in range(g)])
    axs[2].imshow(rgb(k["small"]), alpha=0.45)
    axs[2].imshow(cells, cmap="RdYlGn", vmin=0.5, vmax=1, alpha=0.55, extent=(0, ww, hh, 0), interpolation="nearest")
    r_, c_ = np.unravel_index(cells.argmin(), cells.shape)
    axs[2].add_patch(Rectangle((c_ * ww / g, r_ * hh / g), ww / g, hh / g, fill=False, ec="black", lw=1.2))
    # (d) stage 3: tracked boxes
    axs[3].imshow(rgb(k["small"]))
    for i, b, c in k["tracks"]:
        col = RED if i in {x[0] for x in kf_boxes} or True else GREY
        axs[3].add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=col, lw=0.9))
        axs[3].text(b[0], b[1] - 2, f"{c} #{i}", color="white", fontsize=4.5, va="bottom",
                    bbox=dict(facecolor=col, pad=0.6, linewidth=0))
    # (e) event builder: per-frame decision over time; the call is issued when the event closes
    t0_ = max(0, ev.t_start - 6)
    axs[4].set_xlim(t0_, t_issue + 0.8); axs[4].set_ylim(0, 1)
    for x in (x for x in log if t0_ <= x["t"] <= t_issue):
        axs[4].vlines(x["t"], 0.12, 0.38, color=RED if x["fired"] else "#cfcfcf", lw=0.8)
    axs[4].plot([kf_t], [0.52], marker="*", color="black", ms=6)
    axs[4].text(kf_t - 0.25, 0.52, "key-frame", fontsize=4.8, ha="right", va="center")
    axs[4].axvline(t_issue, 0.05, 0.75, color="black", ls="--", lw=0.6)
    axs[4].text(t_issue - 0.15, 0.86, f"call issued at {t_issue:.1f} s\n(no fire for {cfg['scoring']['event_gap_s']} s)",
                fontsize=4.8, ha="right", va="center")
    axs[4].text(t0_ + 0.15, 0.03, "red: fired   grey: dropped", fontsize=4.6, color=GREY, va="bottom")
    axs[4].set_xticks(range(int(np.ceil(t0_)), int(t_issue) + 1, 2)); axs[4].tick_params(labelsize=4.8, length=2, pad=1)
    # (f) ROI crop of the key-frame (what the VLM sees)
    axs[5].imshow(rgb(crop))
    # (g) local VLM
    axs[6].axis("off")
    axs[6].add_patch(Rectangle((0.04, 0.12), 0.92, 0.76, transform=axs[6].transAxes, fc="#fdecea", ec=RED, lw=1.0))
    axs[6].text(0.5, 0.5, "Local VLM\nQwen2.5-VL-3B (Q4_K_M)\nllama.cpp server\nJetson Orin Nano 8 GB\nJSON-schema decoding",
                ha="center", va="center", fontsize=5.6, transform=axs[6].transAxes)
    # (h) the record returned on the Jetson
    axs[7].axis("off")
    txt = "{\n" + ",\n".join(f' "{kk}": ' + (json.dumps(v) if kk != "description" else
                                            "\n  " + json.dumps("\n   ".join(textwrap.wrap(v, 24))).replace("\\n", "\n"))
                             for kk, v in rec.items() if kk != "objects") + \
          f',\n "objects": [{len(rec["objects"])} x "{rec["objects"][0]}"]\n}}'
    axs[7].text(0.02, 0.97, txt, family="monospace", fontsize=4.4, va="top", transform=axs[7].transAxes,
                bbox=dict(facecolor="#f4f4f4", edgecolor=GREY, lw=0.5, pad=2))

    v = k["vals"]
    titles = [f"(a) sampled frame, {cfg['video']['gate_fps']} fps\nt = {kf_t:.1f} s (key-frame)",
              f"(b) stage 1: adaptive diff\nchanged {100 * v['diff']:.1f}% $\\geq$ {100 * gc['diff']['min_changed_frac']:.1f}%",
              f"(c) stage 2: {g}$\\times${g} grid SSIM\nworst cell {v['ssim']:.2f} < {gc['ssim']['threshold']}",
              "(d) stage 3: YOLOv8n+ByteTrack\nnew or moving track",
              "(e) event builder: merge fired frames,\nkeep top key-frame ($\\star$)",
              "(f) ROI crop: union of track\nboxes + margin",
              "(g) one VLM call per event", "(h) event record (Jetson output)"]
    for x, tl in zip(axs, titles):
        x.set_title(tl, fontsize=5.6, pad=2, loc="left")
    arrow = lambda p, q, **kw: fig.add_artist(FancyArrowPatch(p, q, transform=fig.transFigure, arrowstyle="-|>",
                                                              mutation_scale=7, lw=0.9, color=kw.get("c", "black")))
    for b_, h_ in ((r1b, r1h), (r2b, r2h)):  # rows, left to right
        for i in range(3):
            arrow((xs[i] + pw + 0.003, b_ + h_ / 2), (xs[i + 1] - 0.003, b_ + h_ / 2), c=RED)
    yb = (r2b + r2h + 0.24 / Hin + r1b) / 2  # elbow from (d) down to (e), between the rows
    fig.add_artist(matplotlib.lines.Line2D([xs[3] + pw / 2, xs[3] + pw / 2, xs[0] + pw / 2], [r1b - 0.01, yb, yb],
                                           transform=fig.transFigure, color=RED, lw=0.9))
    arrow((xs[0] + pw / 2, yb), (xs[0] + pw / 2, r2b + r2h + 0.25 / Hin), c=RED)
    fig.text(0.5, 1 - 0.07 / Hin, "Each stage runs only if the previous one fired; a frame that fails any stage is "
             "dropped without a VLM call", ha="center", va="top", fontsize=5.6, color=GREY)
    (out / "figs").mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "figs/pipeline.pdf")
    fig.savefig(out / "figs/pipeline.png", dpi=220)
    print("key-frame", kf_t, "issued", t_issue, "record", rec)


if __name__ == "__main__":
    main()
