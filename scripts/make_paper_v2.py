"""Everything the v2 paper quotes, from results_v2/report.json and the raw runs: numbers2.tex macros, table .tex
files and vector figures. Fails on any missing input.
   python scripts/make_paper_v2.py --results RESULTS_V2 --data MDS_DIR --out paper/v2"""
import argparse
import json
import textwrap
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
                     "font.size": 7, "axes.linewidth": 0.6, "pdf.fonttype": 42})
W = 12.2 / 2.54  # LNCS/CCIS text width (TAIMMA 2027)
VLMN = {"qwen25vl3b": "Qwen2.5-VL-3B", "qwen2vl2b": "Qwen2-VL-2B", "smolvlm2": "SmolVLM2-2.2B", "novlm": "no VLM"}
MN = {"periodic_1s": "Periodic 1 s", "periodic_2s": "Periodic 2 s", "periodic_5s": "Periodic 5 s",
      "periodic_matched": "Periodic (matched)", "diff_only": "Diff-only", "hist_only": "Hist-only",
      "detector_only": "Detector-only", "gate": "Gate v2", "gate_roi": "Gate v2 + ROI",
      "abl_no_adaptive": "Gate $-$ adaptive", "abl_no_ssim": "Gate $-$ SSIM", "abl_no_detect": "Gate $-$ detect",
      "abl_no_heartbeat": "Gate $-$ heartbeat"}
MAIN = ["periodic_1s", "periodic_2s", "periodic_5s", "periodic_matched", "hist_only", "diff_only", "gate", "gate_roi"]
COL = {"periodic_1s": "#9e9e9e", "periodic_2s": "#757575", "periodic_5s": "#424242", "periodic_matched": "#000000",
       "hist_only": "#8c564b", "diff_only": "#1f77b4", "detector_only": "#2ca02c", "gate": "#d62728", "gate_roi": "#ff7f0e"}


def f(x, d=2):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def tex_table(path, heads, rows, align=None):
    align = align or "l" + "C" * (len(heads) - 1)
    L = [rf"\begin{{tabularx}}{{\textwidth}}{{{align}}}", r"\toprule", " & ".join(rf"\textbf{{{h}}}" for h in heads) + r"\\", r"\midrule"]
    L += [" & ".join(map(str, r)) + r"\\" for r in rows]
    Path(path).write_text("\n".join(L + [r"\bottomrule", r"\end{tabularx}"]) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="paper/v2")
    a = ap.parse_args()
    R, D, out = Path(a.results), Path(a.data), Path(a.out)
    (out / "figs").mkdir(parents=True, exist_ok=True)
    rep = json.loads((R / "report.json").read_text())
    M = {(r["vlm"], r["method"]): r for r in rep["methods"]}
    vlms = [v for v in VLMN if v != "novlm" and (v, "gate") in M]
    P = vlms[0]
    gts = sorted((D / "test").glob("*.json"))
    G = [json.loads(g.read_text()) for g in gts]
    mac = []

    def mdef(name, val):
        mac.append(rf"\expandafter\def\csname n@{name}\endcsname{{{val}}}")

    # ---- dataset numbers
    mdef("nTest", len(G)); mdef("nInst", sum(len(g["events"]) for g in G))
    mdef("nTypes", len({e["action"] for g in G for e in g["events"]}))
    dev = sorted((D / "dev").glob("*.json"))
    mdef("nDev", len(dev)); mdef("nDevInst", sum(len(json.loads(x.read_text())["events"]) for x in dev))
    for rg in "ABC":
        mdef(f"inst{rg}", sum(len(g["events"]) for g in G if g["regime"] == rg))
    # ---- selection
    sel = rep["selected"]
    for k, v in sel.items():
        for kk, vv in v.items():
            mdef(f"sel@{k}@{kk.split('.')[-1]}", vv)
    for k, v in rep.get("dev_live", {}).items():
        mdef(f"devlive@{k}", f(v["onset_f1"])); mdef(f"devlive@{k}@calls", v["calls"])
    for k, v in sel.items():  # replay (feature-cache) dev score of each selected point
        r = next(x for x in rep["dev_sweep"] if x["method"] == k and all(x[kk] == vv for kk, vv in v.items()))
        mdef(f"devreplay@{k}", f(r["onset_f1"])); mdef(f"devreplay@{k}@calls", r["calls"])
    # ---- per method macros
    for (v, m), r in M.items():
        for k in ("onset_f1", "onset_f1_macro", "recall", "timely_recall", "fa_per_h", "coverage", "action_acc", "object_f1",
                  "unsupported_rate", "json_valid", "lat_p50", "lat_p95", "call_lat_p50", "rtf", "j_per_detected", "j_per_correct",
                  "call_reduction_pct", "window_j", "energy_j", "peak_ram_mb", "correct_inst_rate"):
            if k in r:
                d = 0 if k in ("window_j", "energy_j", "peak_ram_mb", "j_per_detected", "j_per_correct") else (1 if k in ("call_reduction_pct", "fa_per_h", "lat_p50", "lat_p95") else 2)
                mdef(f"{v}@{m}@{k}", f(r[k], d))
        mdef(f"{v}@{m}@calls", int(r["calls"]))
        lo, hi = r["recall_ci"]
        mdef(f"{v}@{m}@recall_ci", f"[{lo:.2f}, {hi:.2f}]")
    for v, ru in rep["rules"].items():
        for k in ("P1", "P2", "P3", "P4", "P5"):
            mdef(f"rule@{v}@{k}", "pass" if ru[k] else "fail")
        d, lo, hi = ru["P2_diff_ci"]
        mdef(f"rule@{v}@P2ci", f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        for k in ("P2_p_holm", "P3_p_holm", "P5_p_holm", "P3_p", "P5_p"):
            mdef(f"rule@{v}@{k}", f(ru[k], 3))
        mdef(f"rule@{v}@P3diff", f"{ru['P3_diff']:+.3f}")
        mdef(f"rule@{v}@P5fa", f"{ru['P5_fa_per_h'][0]:.1f} vs {ru['P5_fa_per_h'][1]:.1f}")
        for b, (d, lo, hi) in ru["ci_vs"].items():
            mdef(f"ci@{v}@{b}", f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    for m, v in rep["repeats"].items():
        for k, (mu, sd, n) in v.items():
            mdef(f"rep@{m}@{k}", f"{mu:.0f} $\\pm$ {sd:.0f}" if k in ("energy_j", "window_j", "peak_ram_mb") else f"{mu:.2f} $\\pm$ {sd:.2f}")
    for k, v in rep["realtime"].items():
        t = ("rt@" if k.startswith("realtime_") else "rtall@") + k.split('/')[1]
        mdef(f"{t}@meas", f(v["measured_p50"], 1)); mdef(f"{t}@mod", f(v["modelled_p50"], 1)); mdef(f"{t}@drop", v["dropped_frames"])
        mdef(f"{t}@measn", v["measured_n"]); mdef(f"{t}@modn", v["modelled_n"]); mdef(f"{t}@clips", len(v["clips"]))
    for vlm, ms in rep.get("recost", {}).items():
        for m, r in ms.items():
            for k in ("call_lat_p50", "rtf", "energy_j", "window_j", "peak_ram_mb"):
                mdef(f"recost@{vlm}@{m}@{k}", f(r[k], 2 if k in ("call_lat_p50", "rtf") else 0))
    for k, v in rep["idle_w"].items():
        mdef(f"idle@{k}", f(v)); mdef(f"idle@{k}@orig", f(rep["idle_w_original"][k]))
    for k, v in rep["stability"].items():
        for kk in ("requests", "minutes", "rss_first_mib", "rss_max_mib", "rss_last_mib", "sys_min_mib", "sys_max_mib"):
            mdef(f"st@{k}@{kk}", f(v[kk], 0) if v.get(kk) is not None else "n/a")
        mdef(f"st@{k}@died", "yes" if v["died"] else "no")
    # ---- tables
    rows = []
    for v in vlms:
        for m in MAIN + (["detector_only"] if v == P else []):
            r = M.get((v if m != "detector_only" else "novlm", m))
            if not r:
                continue
            rows.append([VLMN[v] if m == MAIN[0] else "", MN[m], f(r["onset_f1"]), f(r["onset_f1_macro"]), f(r["recall"]),
                         f(r["timely_recall"]), f(r["fa_per_h"], 1), int(r["calls"]), f(r.get("call_reduction_pct", float("nan")), 1),
                         f(r["action_acc"]), f(r["object_f1"]), f(r["lat_p50"], 1)])
    tex_table(out / "tab_main.tex", ["VLM", "Method", "F1", "F1 (macro)", "Recall", "Timely", "FA/h", "Calls", "Red. (\\%)",
                                     "Action acc.", "Obj. F1", "Lat. P50 (s)"], rows, "ll" + "C" * 10)
    rows = []
    for v in vlms:
        for m in MAIN + (["detector_only"] if v == P else []):
            r = M.get((v if m != "detector_only" else "novlm", m))
            if r:
                rows.append([VLMN[v] if m == MAIN[0] else "", MN[m], f(r["call_lat_p50"]), f(r["rtf"]), f(r["peak_ram_mb"], 0),
                             f(r["energy_j"], 0), f(r["window_j"], 0), f(r["j_per_detected"], 0), "n/a" if m == "detector_only" else f(r["j_per_correct"], 0)])
    tex_table(out / "tab_cost.tex", ["VLM", "Method", "Call lat. (s)", "Wall/video", "Peak RAM (MiB)", "Loop E (J)",
                                     "Window E (J)", "J/detected", "J/correct"], rows, "ll" + "C" * 7)
    # Clopper-Pearson intervals of the reported proportions (PROTOCOL_v2 section 7)
    ci = lambda r, k: (f"{r[k][0]:.2f}--{r[k][1]:.2f}" if r.get(k) and r[k][0] == r[k][0] else "n/a")
    rows = []
    for v in vlms:
        for m in MAIN + (["detector_only"] if v == P else []):
            r = M.get((v if m != "detector_only" else "novlm", m))
            if r:
                rows.append([VLMN[v] if m == MAIN[0] else "", MN[m], f"{f(r['recall'])} ({ci(r, 'recall_ci')})",
                             f"{f(r['alert_precision'])} ({ci(r, 'alert_precision_ci')})", "n/a" if m == "detector_only" else f"{f(r['action_acc'])} ({ci(r, 'action_acc_ci')})"])
    tex_table(out / "tab_ci.tex", ["VLM", "Method", "Recall (95\\% CP)", "Alert precision (95\\% CP)", "Action acc. (95\\% CP)"], rows, "llCCC")
    reg = {(x["vlm"], x["method"], x["regime"]): x for x in rep["regimes"]}
    rows = []
    for m in MAIN + ["detector_only"] + [k for k in MN if k.startswith("abl_")]:
        v = "novlm" if m == "detector_only" else P
        if (v, m, "A") not in reg:
            continue
        rows.append([MN[m]] + [f"{f(reg[(v, m, g)]['onset_f1'])} / {f(reg[(v, m, g)]['fa_per_h'], 0)} / {reg[(v, m, g)]['calls']}" for g in "ABC"])
    tex_table(out / "tab_regime.tex", ["Method (" + VLMN[P] + ")", "A sparse: F1 / FA/h / calls", "B distractor", "C dense"], rows, "lCCC")
    rows = []
    for v in vlms:
        ru = rep["rules"][v]
        rows.append([VLMN[v], f"{'pass' if ru['P1'] else 'fail'} ({ru['P1_value']:.1f}\\%)",
                     f"{'pass' if ru['P2'] else 'fail'} ({ru['P2_diff_ci'][0]:+.3f} [{ru['P2_diff_ci'][1]:+.3f}, {ru['P2_diff_ci'][2]:+.3f}]; p={ru['P2_p_holm']:.3f})",
                     f"{'pass' if ru['P3'] else 'fail'} ({ru['P3_diff']:+.3f}; p={ru['P3_p_holm']:.3f})",
                     f"{'pass' if ru['P4'] else 'fail'} ({ru['P4_values'][0]:.0f} vs {ru['P4_values'][1]:.0f} J)",
                     f"{'pass' if ru['P5'] else 'fail'} (p={ru['P5_p_holm']:.3f})"])
    tex_table(out / "tab_rules.tex", ["VLM", "P1 calls", "P2 non-inferior", "P3 beats matched (A+B)", "P4 J/detected", "P5 FA vs diff (A+B)"], rows, "lCCCCC")

    # ---- figures
    # (1) test scenes: one frame per clip, rows = regimes, labels inside the image
    REG = {"A": "A: sparse", "B": "B: medium", "C": "C: dense"}
    clips = sorted(zip(G, gts), key=lambda x: (x[0]["regime"], x[1].stem))
    fig = plt.figure(figsize=(W, W * 0.43))
    gs = fig.add_gridspec(3, 4, left=0.045, right=1, top=1, bottom=0, wspace=0.015, hspace=0.03)
    for k, (g, gp) in enumerate(clips):
        c = cv2.VideoCapture(str(gp.with_suffix(".avi")))
        c.set(cv2.CAP_PROP_POS_FRAMES, 4500)
        ok, fr = c.read()
        c.release()
        x = fig.add_subplot(gs[k // 4, k % 4])
        x.imshow(cv2.cvtColor(cv2.resize(fr, (384, 216)), cv2.COLOR_BGR2RGB), aspect="auto")
        site, cam = gp.stem.split(".")[-2:]
        x.text(4, 6, f"{site} {cam} · {len(g['events'])} inst.", fontsize=5.5, color="white", va="top",
               bbox=dict(facecolor="black", alpha=0.6, pad=1.2, linewidth=0))
        x.set_xticks([]); x.set_yticks([])
        for sp in x.spines.values():
            sp.set_visible(False)
        if k % 4 == 0:
            x.set_ylabel(REG[g["regime"]], fontsize=6.5, labelpad=2)
    fig.savefig(out / "figs/scenes.pdf")
    fig.savefig(out / "figs/scenes.png", dpi=200)
    plt.close(fig)
    # (2) detection quality vs VLM calls per hour (log x), per VLM; periodic schedules joined as the reference curve
    fig, axs = plt.subplots(1, len(vlms), figsize=(W, 2.35), sharey=True, squeeze=False)
    T_h = lambda r: r["wall_s"] / r["rtf"] / 3600  # observed video hours
    for x, v in zip(axs[0], vlms):
        per_ = [M[(v, m)] for m in ("periodic_1s", "periodic_2s", "periodic_5s", "periodic_matched") if (v, m) in M]
        x.plot([r["calls"] / T_h(r) for r in per_], [r["onset_f1"] for r in per_], color="#bdbdbd", lw=0.8, zorder=1)
        for m in MAIN:
            r = M.get((v, m))
            if r:
                roi = m == "gate_roi"  # same calls as the gate by construction: hollow ring so both stay visible
                x.scatter(r["calls"] / T_h(r), r["onset_f1"], s=40 if roi else 20, label=MN[m].replace("$-$", "-"), zorder=3,
                          facecolors="none" if roi else COL[m], edgecolors=COL[m], linewidths=1.0 if roi else 0,
                          marker="o" if m.startswith("gate") else ("s" if m.startswith("periodic") else "^"))
        x.set_xscale("log")
        x.set_title(VLMN[v], fontsize=7)
        x.set_xlabel("VLM calls per hour (log)")
        x.grid(alpha=0.25, lw=0.4)
    axs[0][0].set_ylabel("Onset-F1 (test)")
    h_, l_ = axs[0][0].get_legend_handles_labels()
    fig.legend(h_, l_, fontsize=5.8, frameon=False, ncol=4, loc="lower center", handletextpad=0.2, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.14, 1, 1), w_pad=0.4)
    fig.savefig(out / "figs/pareto.pdf")
    fig.savefig(out / "figs/pareto.png", dpi=200)
    plt.close(fig)
    # (3) regime bars (primary VLM): onset-F1 and FA/h
    ms = [m for m in MAIN + ["detector_only"] if ((P if m != "detector_only" else "novlm"), m, "A") in reg]
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.6))
    for j, key in enumerate(("onset_f1", "fa_per_h")):
        for i, m in enumerate(ms):
            v = "novlm" if m == "detector_only" else P
            axs[j].bar(np.arange(3) + i * 0.8 / len(ms), [reg[(v, m, g)][key] for g in "ABC"], 0.8 / len(ms), color=COL[m],
                       label=MN[m].replace("$-$", "-"))
        axs[j].set_xticks(np.arange(3) + 0.4 - 0.4 / len(ms), ["A sparse", "B distractor", "C dense"])
        axs[j].set_ylabel("Onset-F1" if j == 0 else "False alarms per hour")
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h_, l_, fontsize=5.8, frameon=False, ncol=5, loc="lower center")
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(out / "figs/regimes.pdf")
    fig.savefig(out / "figs/regimes.png", dpi=160)
    plt.close(fig)
    # (4) energy per detected instance, per VLM
    fig, ax = plt.subplots(figsize=(W * 0.49, 2.2))  # half text width in the LNCS paper
    for i, v in enumerate(vlms):
        ms_ = [m for m in MAIN if (v, m) in M]
        ax.bar(np.arange(len(ms_)) + i * 0.27, [M[(v, m)]["j_per_detected"] for m in ms_], 0.27, label=VLMN[v])
    ax.set_xticks(np.arange(len(MAIN)) + 0.27, [MN[m].replace("$-$", "-") for m in MAIN], rotation=30, ha="right")
    if any(np.isfinite(M[(v, m)]["j_per_detected"]) for v in vlms for m in MAIN if (v, m) in M):
        ax.set_yscale("log")
    else:  # no power meter (off-device dry run): keep the empty panel, never invent values
        print("WARNING: no energy values; energy figure is empty")
    ax.set_ylabel("Window energy per detected\ninstance (J, log scale)")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "figs/energy.pdf")
    fig.savefig(out / "figs/energy.png", dpi=160)
    plt.close(fig)
    # (5) stability: server RSS vs requests
    st = sorted(R.glob("stability_cache*.jsonl"))
    if st:
        fig, ax = plt.subplots(figsize=(W * 0.6, 2.2))
        for p_ in st:
            L = [json.loads(x) for x in p_.read_text().splitlines() if x.strip()]
            ax.plot([x["k"] for x in L if x["rss_kib"]], [x["rss_kib"] / 1048576 for x in L if x["rss_kib"]],
                    label=f"{VLMN[(p_.stem.split('_') + ['qwen25vl3b'])[2]]}, cache {p_.stem.split('_')[1][5:]}" + (" (killed)" if any(x["err"] for x in L) else ""))
        ax.set_xlabel("Requests")
        ax.set_ylabel("Server resident memory (GiB)")
        ax.legend(fontsize=6, frameon=False)
        fig.tight_layout()
        fig.savefig(out / "figs/stability.pdf")
        fig.savefig(out / "figs/stability.png", dpi=160)
        plt.close(fig)
    # (6) latency distributions (primary VLM) from per-clip counts
    from eval import config as C
    from eval.metrics2 import clip_counts
    ec = C.load("configs/v2.yaml")["eval"]
    fig, ax = plt.subplots(figsize=(W * 0.6, 2.2))
    for m in ("periodic_5s", "periodic_matched", "diff_only", "gate", "gate_roi"):
        lat = []
        for g, gp in zip(G, gts):
            run = json.loads((R / f"test_{P}" / m / f"{gp.stem}.json").read_text())
            lat += clip_counts(run, g, ec, 300)["lat"]
        if lat:
            xs = np.sort(lat)
            ax.plot(xs, np.arange(1, len(xs) + 1) / len(xs), color=COL[m], label=MN[m].replace("$-$", "-"),
                    ls="--" if m == "gate_roi" else "-")
    ax.set_xlim(-2, 60)
    ax.set_xlabel("Event-to-alert latency (s)")
    ax.set_ylabel("Fraction of detected instances")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "figs/latency.pdf")
    fig.savefig(out / "figs/latency.png", dpi=160)
    plt.close(fig)
    # (7) qualitative: gate key-frames (+ ROI crops) with records, one per regime, primary VLM
    fig, ax = plt.subplots(2, 3, figsize=(W, 1.85), gridspec_kw={"height_ratios": [1.0, 0.75], "wspace": 0.06, "hspace": 0.08})
    for j, rg in enumerate("ABC"):
        gp = next(p for g, p in zip(G, gts) if g["regime"] == rg)
        g = json.loads(gp.read_text())
        run = json.loads((R / f"test_{P}" / "gate" / f"{gp.stem}.json").read_text())  # full frame = what this VLM saw
        recs = [r for r in run["records"] if r["action"].lower() not in ("none", "")]
        r = recs[len(recs) // 2] if recs else run["records"][0]
        c = cv2.VideoCapture(str(gp.with_suffix(".avi")))
        c.set(cv2.CAP_PROP_POS_FRAMES, round(r["timestamp"] * 30))
        ok, fr = c.read()
        c.release()
        ax[0, j].imshow(cv2.cvtColor(cv2.resize(fr, (400, 225)), cv2.COLOR_BGR2RGB))
        ax[0, j].set_title(f"regime {rg} @ {r['timestamp']:.1f} s", fontsize=6.5, loc="left")
        ax[0, j].axis("off")
        near = [e["action"] for e in g["events"] if e["t_start"] - 1 <= r["timestamp"] <= e["t_end"] + 1]
        ax[1, j].text(0, 1, f"VLM: {r['action']}; {', '.join(r['objects'][:3])}\n" + textwrap.fill(r["description"], 40) +
                      "\nGT: " + textwrap.fill(", ".join(sorted(set(near))[:3]) or "(none)", 40), va="top", fontsize=5.6)
        ax[1, j].axis("off")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.93, bottom=0.0)
    fig.savefig(out / "figs/qualitative.pdf")
    fig.savefig(out / "figs/qualitative.png", dpi=160)
    plt.close(fig)
    # (8) timelines: GT instances vs alerts of periodic 2 s, periodic-matched and gate, first clip of each regime
    ec_ = dict(ec)
    from eval.metrics2 import positive
    fig, axs = plt.subplots(3, 1, figsize=(W, 3.6), sharex=True)
    lanes = [("periodic_2s", "Periodic 2 s"), ("periodic_matched", "Periodic (matched)"), ("gate", "Gate v2")]
    LC = {"periodic_2s": "#1f77b4", "periodic_matched": "#9467bd", "gate": "#d62728"}  # black is reserved for false alarms
    for x, rg in zip(axs, "ABC"):
        gp = next(p for g, p in zip(G, gts) if g["regime"] == rg)
        g = json.loads(gp.read_text())
        win = [(e["t_start"] - ec_["window_pad_s"], e["t_end"] + ec_["window_pad_s"]) for e in g["events"]]
        for j, e in enumerate(sorted(g["events"], key=lambda e: e["t_start"])):
            x.plot([e["t_start"], e["t_end"]], [3 + 0.6 * (j % 3) / 3] * 2, color="#2ca02c", lw=2.2, solid_capstyle="butt")
        for k, (m, lab) in enumerate(lanes):
            run = json.loads((R / f"test_{P}" / m / f"{gp.stem}.json").read_text())
            ts = [r["timestamp"] for r in run["records"] if positive(r, ec_)]
            neg = [r["timestamp"] for r in run["records"] if not positive(r, ec_)]
            fa = [t for t in ts if not any(a <= t <= b for a, b in win)]
            ok = [t for t in ts if t not in fa]
            y = 2 - k
            x.vlines(neg, y - 0.2, y + 0.2, color="#c7c7c7", lw=0.5)
            x.vlines(fa, y - 0.3, y + 0.3, color="black", lw=0.6)
            x.vlines(ok, y - 0.3, y + 0.3, color=LC[m], lw=0.8)
        x.set_yticks([3.2, 2, 1, 0], ["GT activity", *[l for _, l in lanes]], fontsize=6)
        x.set_ylim(-0.6, 3.9)
        x.set_title(f"Regime {rg}: {gp.stem.split('.')[-2]} {gp.stem.split('.')[-1]}", fontsize=6.5, loc="left")
        for s_ in ("top", "right"):
            x.spines[s_].set_visible(False)
    axs[-1].set_xlabel("Video time (s)")
    fig.tight_layout(pad=0.3, rect=(0, 0.07, 1, 1))
    fig.text(0.01, 0.005, "Green: annotated instances. Ticks at record time: coloured = alert inside an instance window,\n"
             "black = false alarm, grey = record answered 'none' (no alert).", fontsize=5.6)
    fig.savefig(out / "figs/timeline.pdf")
    fig.savefig(out / "figs/timeline.png", dpi=160)
    plt.close(fig)
    # (9) cascade funnel and per-stage cost (primary VLM, full gate): frames reaching each stage, per regime
    stg = ["diff", "ssim", "detect"]
    agg = {rg: {"frames": 0, "fired": 0, "calls": 0, **{s: 0 for s in stg}} for rg in "ABC"}
    secs = {s: 0.0 for s in stg}
    runs_ = {s: 0 for s in stg}
    for g, gp in zip(G, gts):
        run = json.loads((R / f"test_{P}" / "gate" / f"{gp.stem}.json").read_text())
        a_ = agg[g["regime"]]
        a_["frames"] += run["gate"]["frames"]
        a_["fired"] += run["gate"]["fired"]
        a_["calls"] += len(run["calls"])
        for s in stg:
            a_[s] += run["gate"]["stage_runs"].get(s, 0)
            secs[s] += run["gate"]["stage_s"].get(s, 0.0)
            runs_[s] += run["gate"]["stage_runs"].get(s, 0)
    for s in stg:
        mdef(f"stage@{s}@ms", f(1000 * secs[s] / max(runs_[s], 1), 1))
        mdef(f"stage@{s}@share", f(100 * runs_[s] / max(sum(a["frames"] for a in agg.values()), 1), 1))
    fig, ax = plt.subplots(figsize=(W * 0.49, 2.2))  # half text width in the LNCS paper
    keys = [("frames", "sampled"), ("ssim", "reach SSIM"), ("detect", "reach detector"), ("fired", "fire"), ("calls", "VLM calls")]
    for i, rg in enumerate("ABC"):
        ax.plot(range(len(keys)), [max(agg[rg][k], 0.8) for k, _ in keys], marker="o", ms=3, lw=1,
                label=f"Regime {rg}", color=["#1f77b4", "#ff7f0e", "#9467bd"][i])
    ax.set_yscale("log")
    ax.set_xticks(range(len(keys)), [l for _, l in keys], rotation=30, ha="right")
    ax.set_ylabel("Frames / calls (4 clips)")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "figs/funnel.pdf")
    fig.savefig(out / "figs/funnel.png", dpi=160)
    plt.close(fig)
    (out / "numbers2.tex").write_text("% generated by scripts/make_paper_v2.py\n\\makeatletter\n" + "\n".join(mac) +
                                      "\n\\makeatother\n\\newcommand{\\N}[1]{\\ifcsname n@#1\\endcsname\\csname n@#1\\endcsname\\else\\errmessage{numbers2.tex has no value for #1}\\fi}\n")
    print("wrote", out)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
