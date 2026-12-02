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


def match_flags(pred, gt, tol):
    """(pred_is_tp list, gt_is_hit list) for bootstrap."""
    used, pf = set(), []
    for a, b in pred:
        hit = next((j for j, g in enumerate(gt) if j not in used and a <= g["t_end"] + tol and b >= g["t_start"] - tol), None)
        if hit is not None:
            used.add(hit)
        pf.append(hit is not None)
    return pf, [j in used for j in range(len(gt))]


def match_dup(pred, gt, tol):
    """Secondary metric (post-hoc, see PROTOCOL.md deviation log): a predicted event that overlaps an
    already-matched GT event is a duplicate, neither TP nor FP. Returns (tp, fp, dup, gt_hit, pred_flags
    for non-duplicate predictions)."""
    used, flags, dup = set(), [], 0
    for a, b in pred:
        ov = [j for j, g in enumerate(gt) if a <= g["t_end"] + tol and b >= g["t_start"] - tol]
        free = [j for j in ov if j not in used]
        if free:
            used.add(free[0])
            flags.append(True)
        elif ov:
            dup += 1
        else:
            flags.append(False)
    return sum(flags), len(flags) - sum(flags), dup, [j in used for j in range(len(gt))], flags


def summarize(run_dir, gt_dir, ec, ref_dir=None):
    tp = fp = fn = calls = ref_calls = 0
    lat, energy, ram, wall, perr, pflags, gflags = [], [], [], 0.0, 0, [], []
    dtp = dfp = ddup = 0
    dpf, dgf = [], []
    for f in sorted(Path(run_dir).glob("*.json")):
        run = json.loads(f.read_text())
        gt = json.loads((Path(gt_dir) / f.name).read_text())["events"]
        pe = predicted_events(run["records"], ec)
        a, b, c = match(pe, gt, ec["tolerance_s"])
        pf, gf = match_flags(pe, gt, ec["tolerance_s"])
        pflags += pf
        gflags += gf
        x, y, z, g2, f2 = match_dup(pe, gt, ec["tolerance_s"])
        dtp, dfp, ddup, dpf, dgf = dtp + x, dfp + y, ddup + z, dpf + f2, dgf + g2
        perr += sum(bool(r.get("parse_error")) for r in run["records"])
        tp, fp, fn = tp + a, fp + b, fn + c
        calls += len(run["calls"])
        lat += [x["latency_s"] for x in run["calls"]]
        energy.append(run["power"]["mean_power_w"] * run["wall_s"])  # mean tegrastats power x loop wall time (sample count x interval undercounts ~3%)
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
            "energy_j_per_event": total_e / max(tp + fp, 1), "energy_j_per_gt_event": total_e / max(tp + fn, 1), "wall_s": wall, "parse_errors": perr,
            "precision_dup": dtp / max(dtp + dfp, 1), "f1_dup": 2 * (dtp / max(dtp + dfp, 1)) * r / max(dtp / max(dtp + dfp, 1) + r, 1e-9),
            "duplicates": ddup, "pred_tp_dup": dpf, "gt_hit_dup": dgf,
            "pred_tp": pflags, "gt_hit": gflags}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="runs/<tag> directory")
    ap.add_argument("--gt", required=True, help="dir with <video-stem>.json annotations")
    ap.add_argument("--ref", help="periodic baseline run dir for call reduction (default runs/periodic_1s)")
    ap.add_argument("--config", default="configs/default.yaml")
    a = ap.parse_args()
    ec = C.load(a.config)["eval"]
    r = summarize(a.runs, a.gt, ec, a.ref or Path(a.runs).parent / "periodic_1s")
    print(json.dumps({k: v for k, v in r.items() if k not in ("pred_tp", "gt_hit")}, indent=1))
