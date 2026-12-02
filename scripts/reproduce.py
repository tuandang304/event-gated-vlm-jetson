"""Reproduce every table and figure (PROTOCOL.md). Phases:
  dev : periodic 1/2/5 s, gate sweep + diff-only sweep -> select operating points by the written rule
  test: R repeats of {periodic 1/2/5, periodic_matched, diff_only, gate, 3 ablations} with the frozen points
  out : tables (mean +/- SD over repeats), paired-bootstrap F1 CIs, pass rules, Pareto figure
   python scripts/reproduce.py --dev DEV_DIR --test TEST_DIR --out results   # <video>.mp4 + <video>.json each
   python scripts/reproduce.py --smoke                                      # synthetic, mock VLM, 1 repeat"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.synth import make
from eval import config as C
from eval.evaluate import summarize
from eval.runner import run_all
from eval.stats import f1_diff_ci
from eval.sweep import pareto, select, sweep

NUM = ["f1", "precision", "recall", "vlm_calls", "call_reduction_pct", "lat_p50_s", "lat_p95_s", "peak_ram_mb",
       "energy_j", "energy_j_per_event", "energy_j_per_gt_event", "parse_errors", "f1_dup", "precision_dup", "duplicates", "wall_s"]


def duration(videos):
    t = 0
    for v in Path(videos).glob("*.mp4"):
        c = cv2.VideoCapture(str(v))
        t += c.get(cv2.CAP_PROP_FRAME_COUNT) / c.get(cv2.CAP_PROP_FPS)
    return t


def write_table(rows, cols, path, title):
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    md = [f"### {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(fmt(r.get(c, "")) for c in cols) + " |" for r in rows]
    Path(path).with_suffix(".md").write_text("\n".join(md) + "\n")
    with open(Path(path).with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print("\n".join(md) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev")
    ap.add_argument("--test")
    ap.add_argument("--out", default="results")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true", help="reuse existing run outputs (rescoring only)")
    ap.add_argument("--set", nargs="*")
    a = ap.parse_args()
    ov = C.parse_set(a.set)
    out = Path(a.out)
    out.mkdir(exist_ok=True, parents=True)
    if a.smoke:  # no weights, no VLM server: proxy detector + mock backend, no power capture
        dev, test = str(make(out / "dev", seed=0)), str(make(out / "test", seed=1))
        ov.update({"gate.detect.backend": "motion_proxy", "vlm.backend": "mock", "eval.power": False,
                   "protocol.repeats": 1, "protocol.min_dev_f1": 0.5})
    else:
        assert a.dev and a.test, "--dev and --test required (or --smoke)"
        dev, test = a.dev, a.test
    cfg = C.load(a.config, ov)
    ec, pr = cfg["eval"], cfg["protocol"]
    ref_p = f"periodic_{ec['reference_period_s']:g}s"

    # ---- dev: select operating points
    runs = out / "dev"
    for p in ec["periods_s"]:
        run_all(dev, f"periodic:{p}", f"periodic_{p}s", cfg, out_root=runs, power=False, resume=a.resume)
    ref = runs / ref_p
    dev_rows = [{"method": f"periodic_{p}s", **summarize(runs / f"periodic_{p}s", dev, ec, ref)} for p in ec["periods_s"]]
    cache = str(out / "vlm_cache_dev.jsonl")
    g_rows = sweep(cfg, cfg["sweep"], dev, ref, runs, cache, "sweep_gate", a.resume)
    base_d = C.override(cfg, {"gate.stages.ssim": False, "gate.stages.detect": False})
    d_rows = sweep(base_d, cfg["sweep_diff_only"], dev, ref, runs, cache, "sweep_diff_only", a.resume)
    sel_g, sel_d = select(g_rows, pr["min_dev_f1"]), select(d_rows, pr["min_dev_f1"])
    pick = lambda r, grid: {k: r[k] for k in grid}
    sel = {"gate": pick(sel_g, cfg["sweep"]), "diff_only": pick(sel_d, cfg["sweep_diff_only"])}
    (out / "selected.json").write_text(json.dumps(sel, indent=1))
    write_table(dev_rows + [{"method": "gate(sel)", **sel_g}, {"method": "diff_only(sel)", **sel_d}],
                ["method"] + NUM[:7], out / "table_dev", "Dev set (selection only; never reported as a result)")
    print("selected on dev:", sel)

    # ---- test: frozen points, R repeats
    gate_cfg = C.override(cfg, sel["gate"])
    diff_cfg = C.override(C.override(cfg, {"gate.stages.ssim": False, "gate.stages.detect": False}), sel["diff_only"])
    T, per_rep = duration(test), []
    for r in range(pr["repeats"]):
        rd, go = out / f"test_rep{r}", lambda tag, m, c: run_all(test, m, tag, c, out_root=out / f"test_rep{r}", power=ec["power"], resume=a.resume)
        for p in ec["periods_s"]:
            go(f"periodic_{p}s", f"periodic:{p}", cfg)
        go("gate", "gate", gate_cfg)
        go("diff_only", "gate", diff_cfg)
        for st in ["diff", "ssim", "detect"]:
            go(f"abl_no_{st}", "gate", C.override(gate_cfg, {f"gate.stages.{st}": False}))
        calls = sum(len(json.loads(f.read_text())["calls"]) for f in (rd / "gate").glob("*.json"))
        pm = T / max(calls, 1)  # same VLM budget as the gate
        go("periodic_matched", f"periodic:{pm:.3f}", cfg)
        meths = [f"periodic_{p}s" for p in ec["periods_s"]] + ["periodic_matched", "diff_only", "gate",
                                                                "abl_no_diff", "abl_no_ssim", "abl_no_detect"]
        per_rep.append({m: summarize(rd / m, test, ec, rd / ref_p) for m in meths})
        per_rep[-1]["_pm"] = pm

    # ---- aggregate
    rows = []
    for m in per_rep[0]:
        if m.startswith("_"):
            continue
        row = {"method": m, "repeats": len(per_rep)}
        for k in NUM:
            v = np.array([x[m][k] for x in per_rep], float)
            row[k] = f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 and not np.isnan(v).all() else float(v.mean())
        row["f1_identical_across_repeats"] = len({round(x[m]["f1"], 9) for x in per_rep}) == 1
        rows.append(row)
    cols = ["method", "f1", "precision", "recall", "vlm_calls", "call_reduction_pct", "lat_p50_s", "lat_p95_s",
            "peak_ram_mb", "wall_s", "energy_j", "energy_j_per_event", "energy_j_per_gt_event", "parse_errors", "f1_dup", "precision_dup", "duplicates", "f1_identical_across_repeats"]
    write_table([r for r in rows if not r["method"].startswith("abl")], cols, out / "table_main",
                f"Test set, {len(per_rep)} repeats, mean ± SD (matched period {per_rep[0]['_pm']:.2f} s)")
    write_table([r for r in rows if r["method"] == "gate" or r["method"].startswith("abl")], cols, out / "table_ablation",
                "Ablation (frozen thresholds)")

    # ---- CIs and pass rules (repeat 0)
    r0 = per_rep[0]
    others = [ref_p, "periodic_2s", "periodic_matched", "diff_only"]
    dupv = lambda x: {"pred_tp": x["pred_tp_dup"], "gt_hit": x["gt_hit_dup"]}
    ci = {b: f1_diff_ci(r0["gate"], r0[b], pr["bootstrap_n"]) for b in others}
    ci_d = {b: f1_diff_ci(dupv(r0["gate"]), dupv(r0[b]), pr["bootstrap_n"]) for b in others}
    e = lambda m: np.mean([x[m]["energy_j_per_event"] for x in per_rep])
    p1 = r0["gate"]["call_reduction_pct"] >= pr["min_call_reduction_pct"]
    p4 = e("gate") < e(ref_p) if not np.isnan(e("gate")) else None
    eg = lambda m: np.mean([x[m]["energy_j_per_gt_event"] for x in per_rep])
    p4b = eg("gate") < eg(ref_p) if not np.isnan(eg("gate")) else None
    md = []
    for title, c in [("locked metric (duplicates count as false positives)", ci),
                     ("duplicate-tolerant metric (post-hoc, secondary; see PROTOCOL.md deviation log)", ci_d)]:
        p2, p3 = c[ref_p][1] >= -pr["noninferiority_margin"], c["periodic_matched"][1] > 0
        tag = "" if c is ci else "_dup"
        md += [f"### F1 difference, gate minus X, {title} (point, 95% bootstrap CI, repeat 1)", ""] + \
              [f"- vs {b}{tag}: {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for b, v in c.items()] + \
              ["", f"### Pass rules, {title}", "",
               f"- P1{tag} call reduction >= {pr['min_call_reduction_pct']}%: **{p1}** ({r0['gate']['call_reduction_pct']:.1f}%)",
               f"- P2{tag} non-inferior to {ref_p} (CI lower bound >= -{pr['noninferiority_margin']}): **{p2}**",
               f"- P3{tag} beats periodic_matched (CI lower bound > 0): **{p3}**",
               f"- P4{tag} energy per predicted event below {ref_p}: **{p4}**",
               f"- P4b{tag} energy per ground-truth event below {ref_p} (added post-hoc, see deviation log): **{p4b}**", ""]
    (out / "pass_rules.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    # ---- Pareto figure: dev sweep (selection) + frozen test points
    plt.figure(figsize=(6, 4.5))
    plt.scatter([r["call_reduction_pct"] for r in g_rows], [r["f1"] for r in g_rows], c="lightgray", label="dev sweep (gate)")
    fr = pareto(g_rows)
    plt.plot([r["call_reduction_pct"] for r in fr], [r["f1"] for r in fr], "-", c="gray", label="dev Pareto front")
    for m, mk in [("periodic_1s", "s"), ("periodic_2s", "s"), ("periodic_5s", "s"), ("periodic_matched", "D"), ("diff_only", "^"), ("gate", "o")]:
        plt.scatter(r0[m]["call_reduction_pct"], r0[m]["f1"], marker=mk, s=60, label=f"test: {m}", zorder=3)
    plt.xlabel("VLM call reduction vs periodic 1 s (%)")
    plt.ylabel("event F1")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(out / "pareto.png", dpi=150)
    print(f"\nwrote tables, pass_rules.md, pareto.png, dev sweeps in {out}")


if __name__ == "__main__":
    main()
