"""Threshold sweep on the DEV set -> CSV rows. VLM outputs are cached on disk per (image, prompt), so a
sweep calls the VLM only for new keyframes. Cached latency is replayed and power is off: only F1 and
call counts from sweeps are measurements."""
import csv
import itertools
from pathlib import Path

from eval import config as C
from eval.evaluate import summarize
from eval.runner import run_all

LISTS = ("pred_tp", "gt_hit", "pred_tp_dup", "gt_hit_dup")


def pareto(rows):
    """Non-dominated rows, maximising (call_reduction_pct, f1)."""
    return sorted((r for r in rows if not any(
        o["call_reduction_pct"] >= r["call_reduction_pct"] and o["f1"] >= r["f1"]
        and (o["call_reduction_pct"], o["f1"]) != (r["call_reduction_pct"], r["f1"]) for o in rows)),
        key=lambda r: r["call_reduction_pct"])


def select(rows, min_f1):
    """Protocol rule: max call reduction among rows with F1 >= min_f1; ties -> higher F1, then grid order."""
    ok = [r for r in rows if r["f1"] >= min_f1]
    assert ok, f"no sweep point reaches dev F1 >= {min_f1}"
    return max(ok, key=lambda r: (r["call_reduction_pct"], r["f1"]))  # max() keeps the first of equals


def sweep(cfg, grid, videos, ref_dir, out_dir, cache, name, resume=False):
    rows = []
    for vals in itertools.product(*grid.values()):
        ov = dict(zip(grid, vals))
        c = C.override(cfg, ov)
        d = run_all(videos, "gate", f"{name}/" + "_".join(map(str, vals)), c, out_root=out_dir, cache=cache, power=False, resume=resume)
        rows.append({**ov, **summarize(d, videos, c["eval"], ref_dir)})
    with open(Path(out_dir) / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, [k for k in rows[0] if k not in LISTS])
        w.writeheader()
        w.writerows({k: v for k, v in r.items() if k not in LISTS} for r in rows)
    return rows
