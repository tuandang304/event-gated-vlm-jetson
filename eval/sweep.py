"""Threshold sweep -> CSV + Pareto plot (call reduction vs F1). VLM outputs are cached on disk
per (image, prompt), so a sweep calls the VLM only for new keyframes. Power is off in sweeps."""
import csv
import itertools
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval import config as C
from eval.evaluate import summarize
from eval.runner import run_all


def pareto(rows):
    """Non-dominated rows, maximising (call_reduction_pct, f1)."""
    return sorted((r for r in rows if not any(
        o["call_reduction_pct"] >= r["call_reduction_pct"] and o["f1"] >= r["f1"]
        and (o["call_reduction_pct"], o["f1"]) != (r["call_reduction_pct"], r["f1"]) for o in rows)),
        key=lambda r: r["call_reduction_pct"])


def sweep(cfg, videos, gt, ref_dir, out_dir, cache):
    grid = cfg["sweep"]
    rows = []
    for vals in itertools.product(*grid.values()):
        ov = dict(zip(grid, vals))
        c = C.override(cfg, ov)
        tag = "sweep/" + "_".join(f"{v}" for v in vals)
        d = run_all(videos, "gate", tag, c, out_root=out_dir, cache=cache, power=False)
        s = summarize(d, gt, c["eval"], ref_dir)
        rows.append({**ov, **s})
    out = Path(out_dir)
    with open(out / "sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    front = pareto(rows)
    plt.figure(figsize=(5, 4))
    plt.scatter([r["call_reduction_pct"] for r in rows], [r["f1"] for r in rows], c="lightgray", label="sweep point")
    plt.plot([r["call_reduction_pct"] for r in front], [r["f1"] for r in front], "o-", c="C0", label="Pareto front")
    plt.xlabel("VLM call reduction vs periodic (%)")
    plt.ylabel("event F1")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "pareto.png", dpi=150)
    plt.close()
    return rows
