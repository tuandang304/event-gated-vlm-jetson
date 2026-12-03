"""PROTOCOL_v2 metrics: spacing-invariant onset detection, coverage, event-to-alert latency and rubric-based
semantic quality of the VLM records. Per-clip counts are summed for pooled metrics and resampled by clip for CIs."""
import re

import numpy as np

OBJ = {"person": r"\b(person|people|man|men|woman|women|individual|pedestrian|child|kid|worker|student|guard|someone|group)s?\b",
       "vehicle": r"\b(car|truck|van|bus|vehicle|suv|motorcycle|pickup|sedan|jeep)s?\b",
       "bicycle": r"\b(bicycle|bike|cyclist)s?\b",
       "object": r"\b(bag|box|backpack|suitcase|package|cart|luggage|object|parcel|bucket|crate)s?\b"}
GT_OBJ = {"person": "person", "vehicle": "vehicle", "bag": "object", "bicycle": "bicycle", "other": "object"}
GROUPS = {  # MEVA activity -> group (first matching pattern wins)
    "vehicle_interaction": r"person_(opens|closes)_(vehicle_door|trunk)|person_(enters|exits)_vehicle|person_(loads|unloads)_vehicle|vehicle_(drops_off|picks_up)_person",
    "vehicle_motion": r"^vehicle_",
    "enter_exit": r"person_(enters|exits)_scene",
    "door": r"facility_door",
    "carry_object": r"carries|picks_up|puts_down|transfers|abandons|purchases",
    "communicate": r"talks|texts|embraces|hand_interacts|reads_document",
    "posture": r"sits_down|stands_up",
    "bicycle": r"bicycle"}
TEXT = {"vehicle_interaction": r"(open|clos|enter|exit|get|load|unload)\w*\b.{0,30}\b(car|vehicle|truck|van|trunk|door of)|\b(car|vehicle|trunk) door",
        "vehicle_motion": r"\b(car|truck|van|bus|vehicle)s?\b.{0,40}\b(driv|turn|mov|park|stop|start|revers|pull)|\b(driv|turn|revers|park)",
        "enter_exit": r"\b(enter|exit|leav|arriv|com|walk)\w*\b.{0,30}\b(in|into|out|through|door|room|building|scene|area)\b",
        "door": r"\bdoor",
        "carry_object": r"\b(carr|hold|pick|put|plac|push|pull)\w*\b.{0,30}\b(bag|box|object|cart|package|backpack|item|suitcase)",
        "communicate": r"\b(talk|chat|convers|phone|text|hug|embrac|shak)",
        "posture": r"\b(sit|sitting|seated|stand(s|ing)? up)",
        "bicycle": r"\b(bicycle|bike|cycl)"}


def positive(r, ec):
    return r["confidence"] >= ec["min_confidence"] and r["action"].strip().lower() not in ec["no_event_actions"]


def gt_group(act):
    return next((g for g, p in GROUPS.items() if re.search(p, act)), "other")


def text_groups(r):
    s = f"{r['action']} {r['description']}".lower()
    return {g for g, p in TEXT.items() if re.search(p, s)}


def text_objects(r):
    s = " ".join([*r.get("objects", []), r["description"]]).lower()
    return {o for o, p in OBJ.items() if re.search(p, s)}


def alert_times(run):
    """Completion time of every call in video seconds: measured (real-time run) or queued from measured latency."""
    a, out = -1e9, []
    for c in run["calls"]:
        if c.get("t_done") is not None:
            a = c["t_done"]
        else:
            a = max(c.get("t_issue", c["t"]), a) + c["latency_s"]
        out.append(a)
    return out


def clip_counts(run, gt, ec, dur):
    """Counts for one clip; summed over clips for pooled metrics."""
    pad, hz = ec.get("window_pad_s", 1.0), ec.get("coverage_horizon_s", 5.0)
    ev = gt["events"]
    win = [(e["t_start"] - pad, e["t_end"] + pad) for e in ev]
    done = alert_times(run)
    al = [(r["timestamp"], d, r) for r, d in zip(run["records"], done) if positive(r, ec)]
    inwin = lambda t: [i for i, (a, b) in enumerate(win) if a <= t <= b]
    c = dict(instances=len(ev), detected=0, alerts=len(al), alert_tp=0, occ_s=0, cov_s=0, sem_n=0, sem_ok=0,
             obj_tp=0, obj_fp=0, obj_fn=0, unsupported=0, correct_inst=0, records=len(run["records"]),
             parse_err=sum(bool(r.get("parse_error")) for r in run["records"]), seconds=dur, lat=[])
    hit, good = set(), set()
    for t, d, r in al:
        idx = inwin(t)
        if not idx:
            continue
        c["alert_tp"] += 1
        hit |= set(idx)
        gtg = {gt_group(ev[i]["action"]) for i in idx}
        go = {GT_OBJ.get(o, "object") for i in idx for o in ev[i]["objects"]}
        po = text_objects(r)
        c["obj_tp"] += len(po & go)
        c["obj_fp"] += len(po - go)
        c["obj_fn"] += len(go - po)
        c["unsupported"] += bool(po - go)
        ok = bool(text_groups(r) & gtg)
        c["sem_n"] += 1
        c["sem_ok"] += ok
        if ok:
            good |= set(idx)
    c["detected"], c["correct_inst"] = len(hit), len(good)
    for i in sorted(hit):
        a, _ = win[i]
        first = min(d for t, d, r in al if a <= t <= win[i][1])
        c["lat"].append(first - ev[i]["t_start"])
    occ = {k for e in ev for k in range(int(np.floor(e["t_start"])), int(np.ceil(e["t_end"])))}
    ts = np.array([t for t, _, _ in al])
    c["occ_s"] = len(occ)
    c["cov_s"] = sum(bool(len(ts) and ((ts > k - hz) & (ts <= k)).any()) for k in occ)
    return c


def pooled(cs):
    s = {k: sum(c[k] for c in cs) for k in cs[0] if k != "lat"}
    R = s["detected"] / max(s["instances"], 1)
    P = s["alert_tp"] / max(s["alerts"], 1)
    lat = [x for c in cs for x in c["lat"]]
    return {**s, "recall": R, "alert_precision": P, "onset_f1": 2 * P * R / max(P + R, 1e-9),
            "fa_per_h": (s["alerts"] - s["alert_tp"]) / max(s["seconds"], 1) * 3600,
            "coverage": s["cov_s"] / max(s["occ_s"], 1), "action_acc": s["sem_ok"] / max(s["sem_n"], 1),
            "object_f1": 2 * s["obj_tp"] / max(2 * s["obj_tp"] + s["obj_fp"] + s["obj_fn"], 1),
            "unsupported_rate": s["unsupported"] / max(s["sem_n"], 1), "json_valid": 1 - s["parse_err"] / max(s["records"], 1),
            "correct_inst_rate": s["correct_inst"] / max(s["instances"], 1),
            "lat_p50": float(np.percentile(lat, 50)) if lat else float("nan"),
            "lat_p95": float(np.percentile(lat, 95)) if lat else float("nan")}


def cp(k, n, a=0.05):
    """Exact Clopper-Pearson interval."""
    from math import comb

    def tail(p, lo):
        return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in (range(k, n + 1) if lo else range(0, k + 1)))

    def solve(lo):
        a_, b_ = 0.0, 1.0
        for _ in range(60):
            m = (a_ + b_) / 2
            if lo:
                a_, b_ = (m, b_) if tail(m, True) < a / 2 else (a_, m)
            else:
                a_, b_ = (m, b_) if tail(m, False) > a / 2 else (a_, m)
        return (a_ + b_) / 2
    return (0.0 if k == 0 else solve(True)), (1.0 if k == n else solve(False))


def paired_ci(ca, cb, key, n=10000, seed=0):
    """Clip-level paired bootstrap of pooled(ca)[key] - pooled(cb)[key]; returns (diff, lo, hi)."""
    rng = np.random.default_rng(seed)
    m = len(ca)
    d = []
    for _ in range(n):
        ix = rng.integers(0, m, m)
        d.append(pooled([ca[i] for i in ix])[key] - pooled([cb[i] for i in ix])[key])
    return pooled(ca)[key] - pooled(cb)[key], *np.percentile(d, [2.5, 97.5])


def perm_p(ca, cb, key, n=10000, seed=0, greater=True):
    """Paired permutation test (swap methods within clips) on the pooled difference; one-sided p."""
    rng = np.random.default_rng(seed)
    obs = pooled(ca)[key] - pooled(cb)[key]
    cnt = 0
    for _ in range(n):
        sw = rng.random(len(ca)) < 0.5
        a = [b if s else a for a, b, s in zip(ca, cb, sw)]
        b = [a_ if s else b_ for a_, b_, s in zip(ca, cb, sw)]
        d = pooled(a)[key] - pooled(b)[key]
        cnt += d >= obs if greater else d <= obs
    return (cnt + 1) / (n + 1)


def holm(ps):
    """Holm-adjusted p-values, same order as input."""
    o = np.argsort(ps)
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj
