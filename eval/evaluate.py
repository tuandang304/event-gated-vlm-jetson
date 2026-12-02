"""Score run outputs against GT: event F1, call reduction, P50/P95 latency, peak RAM, energy/event.
GT json: {"video": "x.mp4", "events": [{"t_start": s, "t_end": s, "action": "...", "objects": [...]}]}
(GT file per video: <stem>.json next to the videos)."""
import argparse
import json
from pathlib import Path

import numpy as np

from eval import config as C

NAN = float("nan")


def predicted_events(records, ec):
    """Positive records (confident, non-'none' action) merged when closer than merge_gap_s.
    Same rule for every method, so 1 s periodic polling cannot inflate FP count by repetition."""
    ts = sorted(r["timestamp"] for r in records
                if r["confidence"] >= ec["min_confidence"] and r["action"].strip().lower() not in ec["no_event_actions"])
    ev = []
    for t in ts:
        if ev and t - ev[-1][1] <= ec["merge_gap_s"]:
            ev[-1][1] = t
        else:
            ev.append([t, t])
    return ev


def match(pred, gt, tol):
    """Greedy one-to-one: pred event matches the first free GT whose [start-tol, end+tol] it overlaps."""
    used, tp = set(), 0
    for a, b in pred:
        for j, g in enumerate(gt):
            if j not in used and a <= g["t_end"] + tol and b >= g["t_start"] - tol:
                used.add(j)
                tp += 1
                break
    return tp, len(pred) - tp, len(gt) - tp


def summarize(run_dir, gt_dir, ec, ref_dir=None):
    tp = fp = fn = calls = ref_calls = 0
    lat, energy, ram, wall = [], [], [], 0.0
    for f in sorted(Path(run_dir).glob("*.json")):
        run = json.loads(f.read_text())
        gt = json.loads((Path(gt_dir) / f.name).read_text())["events"]
        a, b, c = match(predicted_events(run["records"], ec), gt, ec["tolerance_s"])
        tp, fp, fn = tp + a, fp + b, fn + c
        calls += len(run["calls"])
        lat += [x["latency_s"] for x in run["calls"]]
        energy.append(run["power"]["energy_j"])
        ram.append(run["power"]["peak_ram_mb"])
        wall += run["wall_s"]
        if ref_dir:
            ref_calls += len(json.loads((Path(ref_dir) / f.name).read_text())["calls"])
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    total_e = float(np.sum(energy))  # NaN if any run lacks tegrastats
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9),
            "vlm_calls": calls, "call_reduction_pct": 100 * (1 - calls / ref_calls) if ref_calls else NAN,
            "lat_p50_s": float(np.percentile(lat, 50)) if lat else NAN,
            "lat_p95_s": float(np.percentile(lat, 95)) if lat else NAN,
            "peak_ram_mb": float(np.max(ram)), "energy_j": total_e,
            "energy_j_per_event": total_e / max(tp + fp, 1), "wall_s": wall}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="runs/<tag> directory")
    ap.add_argument("--gt", required=True, help="dir with <video-stem>.json annotations")
    ap.add_argument("--ref", help="periodic baseline run dir for call reduction (default runs/periodic_1s)")
    ap.add_argument("--config", default="configs/default.yaml")
    a = ap.parse_args()
    ec = C.load(a.config)["eval"]
    print(json.dumps(summarize(a.runs, a.gt, ec, a.ref or Path(a.runs).parent / "periodic_1s"), indent=1))
