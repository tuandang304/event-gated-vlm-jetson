"""Turn run outputs into everything the paper quotes: paper/numbers.tex (\\V{row}{col} macros),
table .tex files, and vector figures. Fails (KeyError/FileNotFoundError) on anything missing.
   python scripts/make_paper.py --results RESULTS_DIR --test TEST_DIR"""
import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
                     "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})
W = 16.0 / 2.54  # max figure width allowed by the journal, inches


def tex(s):
    return str(s).replace("±", r"\ensuremath{\pm}").replace("_", r"\_").replace("nan", "n/a")


DEC = {"vlm_calls": 0, "duplicates": 0, "parse_errors": 0, "peak_ram_mb": 0, "energy_j": 0, "energy_j_per_event": 0,
       "energy_j_per_gt_event": 0, "call_reduction_pct": 1, "wall_s": 1, "rtf": 2, "energy_win": 0, "lat_p50_s": 2, "lat_p95_s": 2, "lat_p50_s ": 2}


def fmt(col, v, sd=True):
    """'a ± b' string or number -> rounded per column; sd=False keeps only the mean."""
    d = DEC.get(col, 3)
    try:
        parts = [float(x) for x in str(v).split("±")]
    except ValueError:
        return tex(v)
    if len(parts) == 2 and sd and parts[1] > 0:
        return rf"{parts[0]:.{d}f} \ensuremath{{\pm}} {parts[1]:.{d}f}"
    return f"{parts[0]:.{d}f}"


def rows(p):
    return list(csv.DictReader(open(p)))


def mean(s):
    return float(str(s).split("±")[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--videos", required=True, help="dir with the test .mp4 files (durations)")
    ap.add_argument("--out", default="paper")
    a = ap.parse_args()
    R, out = Path(a.results), Path(a.out)
    (out / "figs").mkdir(parents=True, exist_ok=True)
    main_r, abl_r, dev_r = rows(R / "table_main.csv"), rows(R / "table_ablation.csv"), rows(R / "table_dev.csv")
    sel = json.loads((R / "selected.json").read_text())
    m = []
    for r in main_r + abl_r:
        for k, v in r.items():
            m.append(rf"\expandafter\def\csname v@{r['method']}@{k}\endcsname{{{fmt(k, v, sd=False)}}}")
    for r in dev_r:
        for k, v in r.items():
            m.append(rf"\expandafter\def\csname d@{r['method']}@{k}\endcsname{{{fmt(k, v, sd=False)}}}")
    for g, d in sel.items():
        for k, v in d.items():
            m.append(rf"\expandafter\def\csname s@{g}@{k.split('.')[-1]}\endcsname{{{v}}}")
    pr = (R / "pass_rules.md").read_text()
    for line in pr.splitlines():
        mm = re.match(r"- vs (\S+): (\S+) \[(\S+), (\S+)\]", line)
        if mm:
            m.append(rf"\expandafter\def\csname ci@{mm[1]}\endcsname{{{mm[2]}~[{mm[3]}, {mm[4]}]}}")
        mm = re.match(r"- (P\d\w*) .*\*\*(\w+)\*\*", line)
        if mm:
            m.append(rf"\expandafter\def\csname rule@{mm[1]}\endcsname{{{mm[2]}}}")
    vids = sorted(Path(a.test).glob("*.json"))
    ev = sum(len(json.loads(v.read_text())["events"]) for v in vids)
    m.append(rf"\def\nTestEvents{{{ev}}}")
    # per-stage cost and gate fire rates, from the full-gate runs of repeat 0
    gr = [json.loads(f.read_text())["gate"] for rep in sorted(R.glob("test_rep*")) for f in sorted((rep / "gate").glob("*.json"))]
    for st in ("diff", "ssim", "detect"):
        n, t = sum(g["stage_runs"][st] for g in gr), sum(g["stage_s"][st] for g in gr)
        m.append(rf"\expandafter\def\csname ms@{st}\endcsname{{{1000 * t / n:.2f}}}")
        m.append(rf"\expandafter\def\csname runs@{st}\endcsname{{{n}}}")
    nrep = len(sorted(R.glob("test_rep*")))
    m.append(rf"\def\gateFrames{{{sum(g['frames'] for g in gr) // nrep}}}\def\gateFired{{{sum(g['fired'] for g in gr) // nrep}}}")
    m.append(rf"\def\SsimRej{{{sum(g['stage_runs']['ssim'] - g['stage_runs']['detect'] for g in gr) // nrep}}}\def\SsimRuns{{{sum(g['stage_runs']['ssim'] for g in gr) // nrep}}}")
    import cv2
    from math import comb
    T = sum(cv2.VideoCapture(str(v)).get(7) / cv2.VideoCapture(str(v)).get(5) for v in sorted(Path(a.videos).glob("*.mp4")))
    idle = np.mean([int(x) for l in (R / "idle_tegrastats.log").read_text().splitlines() if (x := (re.search(r"VDD_IN (\d+)mW", l) or [0, 0])[1])]) / 1000
    m.append(rf"\def\TestSeconds{{{T:.0f}}}\def\IdleW{{{idle:.2f}}}")
    occ = lambda d: 100 * sum(e["t_end"] - e["t_start"] for f in Path(d).glob("*.json") for e in json.loads(f.read_text())["events"])
    m.append(rf"\def\OccTest{{{occ(R / 'gt_test') / T:.0f}}}")
    Td = sum(cv2.VideoCapture(str(v)).get(7) / cv2.VideoCapture(str(v)).get(5) for v in sorted(Path(a.videos).parent.joinpath("dev").glob("*.mp4"))) if Path(a.videos).parent.joinpath("dev").exists() else None
    if Td:
        m.append(rf"\def\OccDev{{{occ(R / 'gt_dev') / Td:.0f}}}")
    # clopper-pearson lower bound for k successes of n (exact binomial)
    def cp_lo(k, n, al=0.05):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            tail = sum(comb(n, i) * mid ** i * (1 - mid) ** (n - i) for i in range(k, n + 1))  # P(X>=k)
            lo, hi = (mid, hi) if tail < al / 2 else (lo, mid)
        return hi
    g0 = json.loads((R / "test_rep0" / "gate" / sorted(Path(a.videos).glob("*.mp4"))[0].with_suffix(".json").name).read_text())
    # per-video call counts of gate and ablations (repeat 0), and share of gate calls the VLM labelled positive
    vnames = [v.stem for v in sorted(Path(a.videos).glob("*.mp4"))]
    for tag in ("gate", "abl_no_diff", "abl_no_ssim", "abl_no_detect", "diff_only"):
        for i, vn in enumerate(vnames):
            run = json.loads((R / "test_rep0" / tag / f"{vn}.json").read_text())
            m.append(rf"\expandafter\def\csname pv@{tag}@{i}\endcsname{{{len(run['calls'])}}}")
    recs = [x for vn in vnames for x in json.loads((R / "test_rep0" / "gate" / f"{vn}.json").read_text())["records"]]
    pos = sum(x["confidence"] >= 0.3 and x["action"].strip().lower() not in ("none", "nothing", "idle", "no action") for x in recs)
    m.append(rf"\def\GatePos{{{pos}}}\def\GateCalls{{{len(recs)}}}")
    gt_n = sum(len(json.loads(f.read_text())["events"]) for f in Path(R / "gt_test").glob("*.json"))
    m.append(rf"\def\RecallLo{{{cp_lo(gt_n, gt_n):.2f}}}")
    ev_all = [e for f in Path(R / "gt_test").glob("*.json") for e in json.loads(f.read_text())["events"]]
    m.append(rf"\def\NLong{{{sum(e['t_end'] - e['t_start'] >= 11 for e in ev_all)}}}")
    mm_ = {r["method"]: r for r in main_r}
    wl = lambda k: mean(mm_[k]["energy_j"]) + idle * max(0.0, T - mean(mm_[k]["wall_s"]))
    vnames = [v.stem for v in sorted(Path(a.videos).glob("*.mp4"))]
    m.append(rf"\def\DiffVsGatePct{{{100 * (1 - wl('diff_only') / wl('gate')):.0f}}}\def\PeriodMatched{{{T / sum(len(json.loads((R / 'test_rep0' / 'gate' / f'{vn}.json').read_text())['calls']) for vn in vnames):.2f}}}")
    m.append(rf"\def\RatioWinOne{{{wl('periodic_1s') / wl('gate'):.1f}}}\def\RatioWinFive{{{wl('periodic_5s') / wl('gate'):.2f}}}")
    for k_, r_ in mm_.items():
        wall = mean(r_["wall_s"])
        win = mean(r_["energy_j"]) + idle * max(0.0, T - wall)
        m.append(rf"\expandafter\def\csname win@{k_}\endcsname{{{win:.0f}}}\expandafter\def\csname rtf@{k_}\endcsname{{{wall / T:.2f}}}")
        r_["energy_win"] = f"{win:.0f}"
        r_["rtf"] = f"{wall / T:.2f}"
    en = lambda k: mean(mm_[k]["energy_j"])
    m.append(rf"\def\EnergyRatioGate{{{en('periodic_1s') / en('gate'):.1f}}}\def\EnergyRatioDiff{{{en('periodic_1s') / en('diff_only'):.1f}}}")
    m.append(rf"\def\FireRate{{{100 * sum(g['fired'] for g in gr) / sum(g['frames'] for g in gr):.1f}}}")
    m.append(rf"\def\DetectShare{{{100 * sum(g['stage_runs']['detect'] for g in gr) / sum(g['frames'] for g in gr):.1f}}}")
    (out / "numbers.tex").write_text("% generated by scripts/make_paper.py\n\\makeatletter\n" + "\n".join(m) + "\n\\makeatother\n"
        "\\newcommand{\\Tv}[2]{\\csname v@#1@#2\\endcsname}\\newcommand{\\Td}[2]{\\csname d@#1@#2\\endcsname}\n"
        "\\newcommand{\\Tci}[1]{\\csname ci@#1\\endcsname}\\newcommand{\\Trule}[1]{\\csname rule@#1\\endcsname}\n"
        "\\newcommand{\\Tpv}[2]{\\csname pv@#1@#2\\endcsname}\\newcommand{\\Twin}[1]{\\csname win@#1\\endcsname}\\newcommand{\\Trtf}[1]{\\csname rtf@#1\\endcsname}\\newcommand{\\Tms}[1]{\\csname ms@#1\\endcsname}\\newcommand{\\Truns}[1]{\\csname runs@#1\\endcsname}\\newcommand{\\Tsel}[2]{\\csname s@#1@#2\\endcsname}\n")

    def table(rs, cols, heads, path):
        lines = [r"\begin{tabularx}{\textwidth}{l" + "C" * (len(cols) - 1) + "}", r"\toprule",
                 " & ".join(rf"\textbf{{{h}}}" for h in heads) + r"\\", r"\midrule"]
        lines += [" & ".join(tex(r[c]) if c == "method" else fmt(c, r[c]) for c in cols) + r"\\" for r in rs]
        (out / path).write_text("\n".join(lines + [r"\bottomrule", r"\end{tabularx}"]) + "\n")

    names = {"periodic_1s": "Periodic 1 s", "periodic_2s": "Periodic 2 s", "periodic_5s": "Periodic 5 s",
             "periodic_matched": "Periodic (matched)", "diff_only": "Diff-only gate", "gate": "Full gate",
             "abl_no_diff": "Gate $-$ diff", "abl_no_ssim": "Gate $-$ SSIM", "abl_no_detect": "Gate $-$ detect"}
    for rs in (main_r, abl_r):
        for r in rs:
            r["method"] = names[r["method"]]
    cols = ["method", "f1", "f1_dup", "precision", "recall", "vlm_calls", "call_reduction_pct"]
    table(main_r, cols, ["Method", "F1", "F1 (dup-tol.)", "Prec.", "Recall", "VLM calls", "Call red. (\\%)"], "tab_main.tex")
    table(abl_r, cols, ["Variant", "F1", "F1 (dup-tol.)", "Prec.", "Recall", "VLM calls", "Call red. (\\%)"], "tab_abl.tex")
    cols2 = ["method", "lat_p50_s", "peak_ram_mb", "wall_s", "rtf", "energy_j", "energy_win", "energy_j_per_gt_event"]
    table(main_r, cols2, ["Method", "P50 lat. (s)", "Peak RAM (MiB)", "Wall (s)", "Wall / video", "Energy loop (J)", "Energy 215 s window (J)", "J / GT event"], "tab_cost.tex")

    # --- Pareto
    sw = rows(R / "dev" / "sweep_gate.csv")
    fig, ax = plt.subplots(figsize=(W * 0.62, 2.9))
    ax.scatter([float(r["call_reduction_pct"]) for r in sw], [float(r["f1"]) for r in sw], c="0.75", s=14, label="Gate, dev sweep")
    pts = sorted(((float(r["call_reduction_pct"]), float(r["f1"])) for r in sw))
    front = [p for p in pts if not any(q[0] >= p[0] and q[1] >= p[1] and q != p for q in pts)]
    ax.scatter(*zip(*front), s=60, facecolors="none", edgecolors="0.3", lw=0.8, label="Dev Pareto front (non-dominated)")
    mk = {"Periodic 1 s": "s", "Periodic 2 s": "s", "Periodic 5 s": "s", "Periodic (matched)": "D", "Diff-only gate": "^", "Full gate": "o"}
    for r in main_r:
        ax.scatter(mean(r["call_reduction_pct"]), mean(r["f1"]), marker=mk[r["method"]], s=34, zorder=3, label=f"Test: {r['method']}")
    ax.set_xlabel("VLM call reduction vs. periodic 1 s (%)")
    ax.set_ylabel("Event F1")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "figs/pareto.pdf")

    # --- timeline of calls on the test videos (repeat 0)
    base = R / "test_rep0"
    fig, axes = plt.subplots(len(vids), 1, figsize=(W, 1.6 * len(vids) + 0.4), squeeze=False)
    meths = [("periodic_5s", "P5"), ("periodic_matched", "Pm"), ("diff_only", "D"), ("gate", "Gate")]
    for ax, v in zip(axes[:, 0], vids):
        for e in json.loads(v.read_text())["events"]:
            ax.axvspan(e["t_start"], e["t_end"], color="0.88", lw=0)
        for i, (mtag, lab) in enumerate(meths):
            run = json.loads((base / mtag / v.name).read_text())
            ax.vlines([c["t"] for c in run["calls"]], i - 0.35, i + 0.35, lw=0.9, color=f"C{i}")
        ax.set_yticks(range(len(meths)), [l for _, l in meths])
        ax.set_title(v.stem, fontsize=7, loc="left")
        ax.set_xlim(-3, None)
    axes[-1, 0].set_xlabel("Time (s); grey = ground-truth events, ticks = VLM calls")
    fig.tight_layout()
    fig.savefig(out / "figs/timeline.pdf")
    print("wrote", out)


if __name__ == "__main__":
    main()
