"""Reproduce every table and figure: baselines, gate, ablations, sweep.
   python scripts/reproduce.py --videos DIR_WITH_MP4_AND_GT_JSON --out results
   python scripts/reproduce.py --smoke      # synthetic video + mock VLM, minutes on a laptop
Outputs: results/table_main.{csv,md}, results/table_ablation.{csv,md}, results/sweep.csv, results/pareto.png"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.synth import make
from eval import config as C
from eval.evaluate import summarize
from eval.runner import run_all
from eval.sweep import sweep

COLS = ["method", "f1", "precision", "recall", "vlm_calls", "call_reduction_pct", "lat_p50_s", "lat_p95_s",
        "peak_ram_mb", "energy_j_per_event"]


def table(rows, name, out):
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    md = ["| " + " | ".join(COLS) + " |", "|" + "---|" * len(COLS)]
    md += ["| " + " | ".join(fmt(r[c]) for c in COLS) + " |" for r in rows]
    (out / f"{name}.md").write_text("\n".join(md) + "\n")
    print(f"\n{name}\n" + "\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos")
    ap.add_argument("--out", default="results")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--set", nargs="*")
    a = ap.parse_args()
    ov = C.parse_set(a.set)
    if a.smoke:  # no weights, no VLM server: proxy detector + mock backend, no power capture
        videos = str(make(Path(a.out) / "synth"))
        ov.update({"gate.detect.backend": "motion_proxy", "vlm.backend": "mock", "eval.power": False})
    else:
        assert a.videos, "--videos required (or --smoke)"
        videos = a.videos
    cfg = C.load(a.config, ov)
    out, ec, pw = Path(a.out), cfg["eval"], cfg["eval"]["power"]
    out.mkdir(exist_ok=True)
    runs = out / "runs"

    def go(tag, method, c=cfg):
        run_all(videos, method, tag, c, out_root=runs, power=pw)
        return tag

    refs = {p: go(f"periodic_{p}s", f"periodic:{p}") for p in ec["periods_s"]}
    ref = runs / f"periodic_{ec['reference_period_s']:g}s"
    main_rows = [{"method": t, **summarize(runs / t, videos, ec, ref)} for t in refs.values()]
    main_rows.append({"method": "event_gate", **summarize(runs / go("gate", "gate"), videos, ec, ref)})
    table(main_rows, "table_main", out)

    abl = [main_rows[-1] | {"method": "full_gate"}]
    for st in ["diff", "ssim", "detect"]:
        c = C.override(cfg, {f"gate.stages.{st}": False})
        abl.append({"method": f"no_{st}", **summarize(runs / go(f"abl_no_{st}", "gate", c), videos, ec, ref)})
    table(abl, "table_ablation", out)

    sweep(cfg, videos, videos, ref, out, str(out / "vlm_cache.jsonl"))
    print(f"\nwrote {out}/sweep.csv, {out}/pareto.png")


if __name__ == "__main__":
    main()
