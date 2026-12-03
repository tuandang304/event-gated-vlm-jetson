"""Publication figures drawn from the code: overview (pipeline) and lifecycle (schematic timeline).
Usage: .venv/bin/python scripts/make_fig_overview.py  -> paper/v2/figs/{overview,lifecycle}.{pdf,png}"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

OUT = Path("paper/v2/figs")
RED, GREY, INK, LIGHT, DARK = "#d62728", "#7f7f7f", "#222222", "#f3f3f3", "#444444"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 7,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.5, "mathtext.default": "regular"})
MM = 1 / 25.4


def canvas(w, h):
    fig = plt.figure(figsize=(w * MM, h * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, lines=(), ec=INK, fc="white", ls="-", tc=INK, fs=5.2, lw=0.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1", ec=ec, fc=fc, ls=ls, lw=lw))
    ax.text(x + w / 2, y + h - 1.0, title, ha="center", va="top", fontsize=6.1, fontweight="bold", color=tc, linespacing=1.05)
    ntl = title.count("\n") + 1
    ax.text(x + w / 2, y + h - 1.0 - 2.55 * ntl - 0.4, "\n".join(lines), ha="center", va="top", fontsize=fs, color=tc,
            linespacing=1.18)


def arrow(ax, p, q, c=INK, ls="-", lw=0.6, rad=0.0, ms=5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=c, ls=ls, shrinkA=0, shrinkB=0,
                                 connectionstyle=f"arc3,rad={rad}"))


def line(ax, xs, ys, c=INK, ls="-", lw=0.6):
    ax.plot(xs, ys, c=c, ls=ls, lw=lw, solid_capstyle="butt")


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf"); fig.savefig(OUT / f"{name}.png", dpi=200)


def overview():
    W, H = 160, 74
    fig, ax = canvas(W, H)
    # --- sink bar for early exits
    ax.add_patch(FancyBboxPatch((1, 69.5), 158, 4, boxstyle="round,pad=0,rounding_size=1", ec=GREY, fc=LIGHT, lw=0.5))
    ax.text(80, 71.5, "no VLM call (frame discarded) - early exit when a stage does not fire", ha="center", va="center",
            fontsize=6, color=DARK)
    # --- row 1: frames + cascade (left -> right)
    bw, gap, y1, h1 = 26.5, 6.0, 47, 20
    xs = [1 + i * (bw + gap) for i in range(5)]
    box(ax, xs[0], y1, bw, h1, "Video frames", ["sampled at gate_fps", "resized to gate_width", "(first frame only", "primes the reference)"])
    box(ax, xs[1], y1, bw, h1, "Stage 0 (optional)\nHSV histogram", ["stages.hist", "Bhattacharyya dist.", "between frames", r"$\geq\theta_h$ (hist.threshold)"], ls=(0, (3, 2)))
    box(ax, xs[2], y1, bw, h1, "Stage 1\nadaptive diff", [r"changed frac. $\geq\theta_d$", "(min_changed_frac)", r"$|\Delta|>$max(pixel_threshold,", r"med+k$\cdot$1.4826$\cdot$MAD)", "k = adaptive_k"])
    box(ax, xs[3], y1, bw, h1, "Stage 2\ngrid SSIM", [r"worst cell of grid$\times$grid", r"SSIM $<\theta_s$", "(ssim.grid,", "ssim.threshold)"])
    box(ax, xs[4], y1, bw, h1, "Stage 3\nYOLOv8n+ByteTrack", ["new track (min_hits) or", r"2-D motion $>\theta_m$", "(min_motion) or area", r"change $>\theta_a$ (area_change);", "class filter (classes)"])
    ymid = y1 + h1 / 2
    for i in range(4):
        arrow(ax, (xs[i] + bw, ymid), (xs[i + 1], ymid))
        ax.text(xs[i] + bw + gap / 2, ymid + 1.2, "fires", ha="center", va="bottom", fontsize=5, color=DARK)
    for i in (1, 2, 3, 4):  # early exits
        arrow(ax, (xs[i] + bw * 0.5, y1 + h1), (xs[i] + bw * 0.5, 69.5), c=GREY, lw=0.5)
        ax.text(xs[i] + bw * 0.5 + 0.8, 68.3, "no", ha="left", va="center", fontsize=5, color=GREY)
    # --- row 2: event builder -> ROI -> VLM -> record (right -> left)
    y2, h2 = 21, 20
    eb = (xs[3] + 3, 51)  # x, w
    box(ax, eb[0], y2, eb[1], h2, "Event builder", [r"score = $\Sigma$ w$\cdot$evidence (w_diff,", "w_ssim, w_detect)", r"merge: event_gap_s; cap: max_event_s", "top-k key-frames: keyframes_per_event,", "min_keyframe_gap_s; min_event_score"], fc=LIGHT)
    roi = (73, 24)
    box(ax, roi[0], y2, roi[1], h2, "ROI crop\n(optional)", ["vlm.roi: union of", "track boxes + margin", "(full frame if none)"], ls=(0, (3, 2)))
    vlm = (37, 31)
    box(ax, vlm[0], y2, vlm[1], h2, "Local VLM", ["llama-server (llama.cpp)", "image_width, jpeg_quality", "response_format = json_schema", "(constrained decoding),", "temperature, max_tokens"], ec=RED, lw=0.9)
    rec = (1, 31)
    box(ax, rec[0], y2, rec[1], h2, "JSON record", ["{timestamp, objects,", "action, description,", "confidence}", "alert: confidence $\\geq$", "min_confidence, action", "not in no_event_actions"], fc=LIGHT)
    ym2 = y2 + h2 / 2
    arrow(ax, (xs[4] + bw / 2, y1), (xs[4] + bw / 2, y2 + h2), c=RED, lw=0.8)
    ax.text(xs[4] + bw / 2 + 1, (y1 + y2 + h2) / 2, "fires", ha="left", va="center", fontsize=5, color=RED)
    arrow(ax, (eb[0], ym2), (roi[0] + roi[1], ym2), c=RED, lw=0.8)
    arrow(ax, (roi[0], ym2), (vlm[0] + vlm[1], ym2), c=RED, lw=0.8)
    arrow(ax, (vlm[0], ym2), (rec[0] + rec[1], ym2), c=RED, lw=0.8)
    # heartbeat: S3 presence check -> VLM (dashed)
    yh = 44.2
    line(ax, [xs[4] + 4, xs[4] + 4], [y1, yh], c=RED, ls=(0, (2, 1.5)), lw=0.6)
    line(ax, [xs[4] + 4, vlm[0] + 8], [yh, yh], c=RED, ls=(0, (2, 1.5)), lw=0.6)
    arrow(ax, (vlm[0] + 8, yh), (vlm[0] + 8, y2 + h2), c=RED, ls=(0, (2, 1.5)), lw=0.6)
    ax.text(vlm[0] + 11, yh + 0.5, "heartbeat (heartbeat_s = H, optional): no event open, every H s,", ha="left", va="bottom", fontsize=4.9, color=RED)
    ax.text(vlm[0] + 11, yh - 0.5, "if a confirmed track is present", ha="left", va="top", fontsize=4.9, color=RED)
    # --- gate lane label
    ax.text(1, 44.0, "Event-gated lane", ha="left", va="bottom", fontsize=6.4, fontweight="bold", color=RED)
    # --- row 3: periodic baseline + measurement taps
    y3, h3 = 1.5, 14
    box(ax, 1, y3, 31, h3, "Periodic baseline", ["method periodic:T", "first frame at or after k$\\cdot$T", "(eval.periods_s)"], ec=GREY, tc=DARK)
    arrow(ax, (32, y3 + h3 / 2), (vlm[0] + 6, y3 + h3 / 2), c=GREY, lw=0.8)
    arrow(ax, (vlm[0] + 6, y3 + h3 / 2), (vlm[0] + 6, y2), c=GREY, lw=0.8)
    ax.text(34, y3 + h3 / 2 + 0.9, "every T s,", ha="left", va="bottom", fontsize=5, color=GREY)
    ax.text(34, y3 + h3 / 2 - 0.5, "no gate", ha="left", va="top", fontsize=5, color=GREY)
    # taps
    box(ax, 76, y3, 83, h3, "Measurement taps", ["tegrastats (eval.tegrastats_interval_ms): power, RAM, over the whole run",
                                                 "per-call VLM latency (calls: t_issue, latency_s; event-to-alert delay)",
                                                 "per-stage runs and seconds (gate.stage_runs, stage_s)"], ec=DARK, ls=(0, (1.5, 1.5)), tc=DARK, fs=5.2)
    for x0, y0, x1, y1_ in [(vlm[0] + vlm[1] - 5, y2, 100, y3 + h3), (roi[0] + roi[1] + 18, y2, 112, y3 + h3)]:
        line(ax, [x0, x1], [y0, y1_], c=DARK, ls=(0, (1, 1.5)), lw=0.5)
    ax.text(vlm[0] + vlm[1] - 3, y2 - 1.2, "latency", ha="left", va="top", fontsize=4.8, color=DARK)
    save(fig, "overview")
    plt.close(fig)


def lifecycle():
    W, H = 160, 56
    fig, ax = canvas(W, H)
    x0, sx, TT = 25, 133 / 66, 66
    X = lambda t: x0 + t * sx
    gt = [(8.5, 17), (22.3, 23.7), (38, 60)]
    pad = 1.0
    yg, yp, ye = 40, 27, 13  # row centres
    # row labels
    for y, s, c in [(yg, "Ground truth\n(activity)", INK), (yp, "Periodic\n(every T s)", DARK), (ye, "Event-gated\n(cascade)", RED)]:
        ax.text(1, y, s, ha="left", va="center", fontsize=6.4, fontweight="bold", color=c, linespacing=1.1)
    # ground truth windows with +/- pad
    for a, b in gt:
        ax.add_patch(Rectangle((X(a - pad), yg - 2.5), X(b + pad) - X(a - pad), 5, fc="#dddddd", ec="none"))
        ax.add_patch(Rectangle((X(a), yg - 2.5), X(b) - X(a), 5, fc=DARK, ec="none"))
        for t in (a - pad, b + pad):
            line(ax, [X(t), X(t)], [yg - 2.5, yg + 2.5], c=GREY, lw=0.4)
        line(ax, [X(a), X(a)], [ye - 5.5, yg - 2.5], c=GREY, ls=(0, (1, 1.5)), lw=0.4)
    ax.text(X(12.75), yg + 3.3, "instance window\n[t_start, t_end]", ha="center", va="bottom", fontsize=5, color=DARK, linespacing=1.05)
    ax.text(X(8.5 - pad) - 0.6, yg - 3.1, "pad", ha="right", va="top", fontsize=5, color=GREY)
    ax.text(X(17 + pad) + 0.6, yg - 3.1, "pad", ha="left", va="top", fontsize=5, color=GREY)
    ax.text(X(4), yg, "window_pad_s", ha="center", va="center", fontsize=4.8, color=GREY) if False else None
    # periodic
    line(ax, [X(0), X(TT)], [yp, yp], c=GREY, lw=0.5)
    ticks = list(range(0, 66, 5))
    for t in ticks:
        inside = any(a - pad <= t <= b + pad for a, b in gt)
        ax.plot([X(t)], [yp], marker="o", ms=3.6, mfc=GREY if inside else "white", mec=GREY, mew=0.6)
    line(ax, [X(0), X(5)], [yp - 3.4, yp - 3.4], c=GREY, lw=0.5)
    ax.text(X(2.5), yp - 4.0, "period T", ha="center", va="top", fontsize=5, color=GREY)
    ax.text(X(36), yp + 3.0, "redundant calls: scene unchanged, record negative", ha="right", va="bottom", fontsize=5, color=GREY) if False else None
    ax.text(X(46), yp - 3.2, "filled: call in an instance window\nhollow: call on idle scene (redundant)", ha="left", va="top", fontsize=4.8, color=GREY, linespacing=1.1)
    ax.annotate("onset caught at next tick", xy=(X(10), yp + 1.0), xytext=(X(4.4), yp + 5.2), fontsize=5, color=DARK, ha="center",
                arrowprops=dict(arrowstyle="-|>", lw=0.5, color=DARK, mutation_scale=4, shrinkA=0, shrinkB=1))
    ax.annotate("short instance falls\nbetween ticks: missed", xy=(X(23), yp + 1.0), xytext=(X(27.5), yp + 5.4), fontsize=5, color=DARK, ha="center",
                arrowprops=dict(arrowstyle="-|>", lw=0.5, color=DARK, mutation_scale=4, shrinkA=0, shrinkB=1))
    ax.annotate("repeated calls", xy=(X(46), yp + 1.0), xytext=(X(61), yp + 5.4), fontsize=5, color=DARK, ha="center",
                arrowprops=dict(arrowstyle="-|>", lw=0.5, color=DARK, mutation_scale=4, shrinkA=0, shrinkB=1))
    # event-gated: key-frame (open v, record time) vs call issued at event close (solid ^)
    line(ax, [X(0), X(TT)], [ye, ye], c=RED, lw=0.5)
    gap = 1.5
    # (t_start, last fired, key-frame, issue time, is_false_alarm)
    ev = [(8.5, 12.5, 10.5, 12.5 + gap, 0), (22.3, 23.5, 22.9, 23.5 + gap, 0), (30, 31, 30.4, 31 + gap, 1),
          (38, 48, 41, 48, 0), (48.2, 52, 50, 52 + gap, 0)]
    for a, b, k, c_, fa in ev:
        ax.add_patch(Rectangle((X(a), ye - 1.6), X(b) - X(a), 3.2, fc="#f6c9c9", ec=RED, lw=0.4))
        ax.plot([X(k)], [ye + 2.6], marker="X" if fa else "v", ms=4.2 if fa else 3.8, mfc="#d62728" if fa else "white", mec=RED, mew=0.6)
        ax.plot([X(c_)], [ye - 2.3], marker="^", ms=4.0, mfc=RED, mec=RED, mew=0.4)
    for a in (12.5, 23.5, 31, 52):  # merge-gap brackets
        line(ax, [X(a), X(a + gap)], [ye - 4.3, ye - 4.3], c=RED, lw=0.5)
    ax.text(X(13.25), ye - 4.9, "event_gap_s", ha="center", va="top", fontsize=4.8, color=RED)
    arr = dict(arrowstyle="-|>", lw=0.5, color=RED, mutation_scale=4, shrinkA=0, shrinkB=1)
    ax.annotate("key-frame (highest score)\n= record time", xy=(X(10.5), ye + 3.4), xytext=(X(17.5), ye + 6.6), fontsize=5, color=RED,
                ha="center", va="center", arrowprops=arr)
    ax.annotate("call issued at close\n(last fired + event_gap_s)", xy=(X(14), ye - 2.9), xytext=(X(20), ye - 7.6), fontsize=5, color=RED,
                ha="left", va="center", arrowprops=arr)
    ax.text(X(8.0), ye + 2.4, "fired\nframes", ha="right", va="bottom", fontsize=4.8, color=RED, linespacing=1.0)
    ax.annotate("false alarm\n(outside every window)", xy=(X(30.4), ye + 3.4), xytext=(X(33.5), ye + 6.6), fontsize=5, color=RED,
                ha="center", va="center", arrowprops=arr)
    ax.annotate("max_event_s split:\ncall while activity continues", xy=(X(48), ye - 2.9), xytext=(X(44.5), ye - 7.6), fontsize=4.8, color=RED,
                ha="center", va="center", arrowprops=arr)
    # heartbeat
    th = 58
    ax.plot([X(th)], [ye], marker="D", ms=3.4, mfc="white", mec=RED, mew=0.7)
    line(ax, [X(52 + gap), X(th)], [ye + 2.5, ye + 2.5], c=RED, ls=(0, (2, 1.5)), lw=0.5)
    ax.text(X((52 + gap + th) / 2), ye + 3.2, "H = heartbeat_s", ha="center", va="bottom", fontsize=4.8, color=RED)
    ax.annotate("heartbeat call:\ntrack still present", xy=(X(th), ye - 0.9), xytext=(X(TT) - 1, ye - 5.2), fontsize=4.8, color=RED, ha="right", va="center",
                arrowprops=arr)
    # time axis
    ya = 2.2
    arrow(ax, (X(0), ya), (X(TT), ya), c=INK, lw=0.5, ms=4)
    ax.text(X(TT / 2), ya - 0.2, "time (s), schematic", ha="center", va="bottom", fontsize=5.5, color=INK, style="italic") if False else None
    ax.text(X(0), ya + 0.5, "time (s), schematic", ha="left", va="bottom", fontsize=5.5, color=INK, style="italic")
    # matching rule box
    ax.text(X(0), 55.4, "Matching (clip_counts): alert = record with confidence $\\geq$ min_confidence, action not in no_event_actions; time = key-frame", ha="left", va="top", fontsize=5.2, color=INK)
    ax.text(X(0), 52.6, "detected instance: an alert lies in [t_start $-$ pad, t_end $+$ pad], pad = window_pad_s;   "
            "false alarm: an alert lies in no window", ha="left", va="top", fontsize=5.2, color=INK)
    # legend
    save(fig, "lifecycle")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    overview(); lifecycle()
