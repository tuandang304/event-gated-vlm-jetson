"""PROTOCOL_v2 metrics: spacing-invariant onset detection, coverage, event-to-alert latency and rubric-based
semantic quality of the VLM records. Per-clip counts are summed for pooled metrics and resampled by clip for CIs."""
import re

import numpy as np

OBJ = {"person": r"\b(person|people|man|men|woman|women|individual|pedestrian|child|kid|worker|student|guard|someone|group)s?\b",
       "vehicle": r"\b(car|truck|van|bus|vehicle|suv|motorcycle|pickup|sedan|jeep)s?\b",
       "bicycle": r"\b(bicycle|bike|cyclist)s?\b",
       "object": r"\b(bag|box|backpack|suitcase|package|cart|luggage|parcel|bucket|crate|laptop|trash ?can|bin)s?\b"}
GT_OBJ = {"person": "person", "vehicle": "vehicle", "bicycle": "bicycle", "bag": "object", "other": "object", "receptacle": "object"}
GROUPS = {  # MEVA activity -> group (first matching pattern wins)
    "vehicle_interaction": r"person_(opens|closes)_(vehicle_door|trunk)|person_(enters|exits)_vehicle|person_(loads|unloads)_vehicle|vehicle_(drops_off|picks_up)_person",
    "vehicle_motion": r"^vehicle_",
    "enter_exit": r"person_(enters|exits)_(scene_)?through_structure|person_(enters|exits)_scene",
    "door": r"facility_door",
    "carry_object": r"carries|picks_up|puts_down|transfers|abandons|purchases|steals",
    "communicate": r"talks|texts|embraces|hand_interacts|reads_document",
    "device": r"laptop",
    "posture": r"sits_down|stands_up",
    "bicycle": r"bicycle"}
V = r"(car|truck|van|bus|vehicle|suv|sedan|pickup|jeep)s?"
TEXT = {"vehicle_interaction": rf"\b(open|clos|enter|exit|get(s|ting)? (in|out)|load|unload)\w*\b[^.]{{0,30}}\b({V}|trunk)\b|\b({V}) (door|trunk)\b",
        "vehicle_motion": rf"\b{V}\b[^.]{{0,40}}\b(driv|turn|mov|stop|start|revers|pull|accelerat|leav|arriv)\w*|\b(driv|revers)\w*\b",
        "enter_exit": r"\b(enter|exit|leav|arriv)\w*\b|\bcom(es|ing) (in|out|into)\b|\bwalk\w* (in|into|out of|through) (the |a )?(door|doorway|room|building|entrance|scene|gate)\b",
        "door": r"\bdoors?\b",
        "carry_object": r"\b(carr|hold|pick|put|plac|push|pull|drag|transfer)\w*\b[^.]{0,30}\b(bag|box|object|cart|package|backpack|item|suitcase|luggage|bin)s?\b",
        "communicate": r"\b(talk|chat|convers|phone|text|hug|embrac|shak\w* hands|read|document|paper)\w*",
        "device": r"\b(laptop|computer)s?\b",
        "posture": r"\b(sit|sits|sitting|seated)\b|\bstand(s|ing)? up\b",
        "bicycle": r"\b(bicycle|bike|cycl)\w*"}


def positive(r, ec):
    a = r["action"].strip().strip(".!").lower()
    return r["confidence"] >= ec["min_confidence"] and a != "" and a not in ec["no_event_actions"]


def gt_group(act):
    return next((g for g, p in GROUPS.items() if re.search(p, act)), "other")


def text_groups(r):
    s = f"{r['action']} {r['description']}".lower()
    return {g for g, p in TEXT.items() if re.search(p, s)}


def text_objects(r):
    """Object types named in the record's `objects` list (the description is not scanned: negations, scenery)."""
    s = " ; ".join(r.get("objects", [])).lower()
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
    """Counts for one clip; summed over clips for pooled metrics. An alert is positive record; its time is the
    key-frame time. Alerts inside an instance window [t0 - pad, t1 + pad] are not false alarms; others are."""
    pad, hz, tw = ec.get("window_pad_s", 1.0), ec.get("coverage_horizon_s", 5.0), ec.get("timely_s", 5.0)
    ev = gt["events"]
    win = [(e["t_start"] - pad, e["t_end"] + pad) for e in ev]
    grp = [gt_group(e["action"]) for e in ev]
    done = alert_times(run)
    al = [(r["timestamp"], d, r) for r, d in zip(run["records"], done) if positive(r, ec)]
    inwin = lambda t: [i for i, (a, b) in enumerate(win) if a <= t <= b]
    c = dict(instances=len(ev), detected=0, timely=0, alerts=len(al), alert_tp=0, fa=0, occ_s=0, cov_s=0,
             sem_n=0, sem_ok=0, obj_tp=0, obj_fp=0, obj_fn=0, unsupported=0, correct_inst=0, scorable_inst=0,
             records=len(run["records"]), parse_err=sum(bool(r.get("parse_error")) for r in run["records"]),
             seconds=dur, lat=[])
    hit, good = set(), set()
    for t, d, r in al:
        idx = inwin(t)
        if not idx:
            c["fa"] += 1
            continue
        c["alert_tp"] += 1
        hit |= set(idx)
        go = {GT_OBJ[o.lower()] for i in idx for o in ev[i]["objects"] if o.lower() in GT_OBJ}
        po = text_objects(r)
        c["obj_tp"] += len(po & go)
        c["obj_fp"] += len(po - go)
        c["obj_fn"] += len(go - po)
        c["unsupported"] += bool(po - go)
        sc = [i for i in idx if grp[i] != "other"]  # "other" activities have no rubric keywords: not scorable
        if sc:
            tg = text_groups(r)
            ok = [i for i in sc if grp[i] in tg]
            c["sem_n"] += 1
            c["sem_ok"] += bool(ok)
            good |= set(ok)  # credit only the instances whose group the record names
    c["detected"], c["correct_inst"] = len(hit), len(good)
    c["scorable_inst"] = sum(g != "other" for g in grp)
    for i in sorted(hit):
        a, b = win[i]
        c["lat"].append(min(d for t, d, r in al if a <= t <= b) - ev[i]["t_start"])
        c["timely"] += any(a <= t <= ev[i]["t_start"] + tw for t, _, _ in al)
    occ = {k for e in ev for k in range(int(np.floor(e["t_start"])), int(np.ceil(e["t_end"])))}
    ts = np.array([t for t, _, _ in al])
    c["occ_s"] = len(occ)
    # second [k, k+1) is covered if a positive alert's key-frame lies in (k + 1 - horizon, k + 1]
    c["cov_s"] = sum(bool(len(ts) and ((ts > k + 1 - hz) & (ts <= k + 1)).any()) for k in occ)
    return c


def pooled(cs):
    s = {k: sum(c[k] for c in cs) for k in cs[0] if k != "lat"}
    D, N, FA = s["detected"], s["instances"], s["fa"]
    lat = [x for c in cs for x in c["lat"]]
    return {**s, "recall": D / max(N, 1), "timely_recall": s["timely"] / max(N, 1),
            "alert_precision": s["alert_tp"] / max(s["alerts"], 1),
            "onset_f1": 2 * D / max(2 * D + (N - D) + FA, 1),  # instance-level: repeated in-window alerts earn nothing
            "fa_per_h": FA / max(s["seconds"], 1) * 3600,
            "coverage": s["cov_s"] / max(s["occ_s"], 1), "action_acc": s["sem_ok"] / max(s["sem_n"], 1),
            "object_f1": 2 * s["obj_tp"] / max(2 * s["obj_tp"] + s["obj_fp"] + s["obj_fn"], 1),
            "unsupported_rate": s["unsupported"] / max(s["alert_tp"], 1), "json_valid": 1 - s["parse_err"] / max(s["records"], 1),
            "correct_inst_rate": s["correct_inst"] / max(s["scorable_inst"], 1),
            "lat_p50": float(np.percentile(lat, 50)) if lat else float("nan"),
            "lat_p95": float(np.percentile(lat, 95)) if lat else float("nan")}


def macro(cs, key):
    """Mean of the per-clip metric (each clip weighs the same)."""
    return float(np.nanmean([pooled([c])[key] for c in cs]))


def cp(k, n, a=0.05):
    """Exact two-sided Clopper-Pearson interval (log-space binomial tails: no overflow for large n)."""
    from math import exp, lgamma, log

    def logpmf(i, p):
        return lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) + i * log(p) + (n - i) * log(1 - p)

    def tail(p, upper):  # P(X >= k) if upper else P(X <= k)
        rng = range(k, n + 1) if upper else range(0, k + 1)
        return sum(exp(logpmf(i, p)) for i in rng)

    def solve(upper):
        lo, hi = 1e-12, 1 - 1e-12
        for _ in range(60):
            m = (lo + hi) / 2
            if upper:  # lower bound: P(X >= k | p) = a/2
                lo, hi = (m, hi) if tail(m, True) < a / 2 else (lo, m)
            else:      # upper bound: P(X <= k | p) = a/2
                lo, hi = (m, hi) if tail(m, False) > a / 2 else (lo, m)
        return (lo + hi) / 2
    return (0.0 if k == 0 else solve(True)), (1.0 if k == n else solve(False))


def _strata(cs, strata):
    groups = {}
    for i, g in enumerate(strata or [0] * len(cs)):
        groups.setdefault(g, []).append(i)
    return list(groups.values())


def paired_boot(ca, cb, key, n=10000, seed=0, strata=None):
    """Clip-level paired bootstrap of pooled(ca)[key] - pooled(cb)[key], resampling clips within each stratum
    (regime). Returns (diff, lo95, hi95, draws)."""
    rng = np.random.default_rng(seed)
    gs, d = _strata(ca, strata), []
    for _ in range(n):
        ix = [i for g in gs for i in rng.choice(g, len(g))]
        d.append(pooled([ca[i] for i in ix])[key] - pooled([cb[i] for i in ix])[key])
    d = np.array(d)
    return pooled(ca)[key] - pooled(cb)[key], *np.nanpercentile(d, [2.5, 97.5]), d


def paired_ci(ca, cb, key, n=10000, seed=0, strata=None):
    return paired_boot(ca, cb, key, n, seed, strata)[:3]


def perm_p(ca, cb, key, greater=True):
    """Exact paired permutation test (all 2^m within-clip swaps, m <= 16) on the pooled difference; one-sided."""
    import itertools
    obs = pooled(ca)[key] - pooled(cb)[key]
    if np.isnan(obs):
        return float("nan")
    cnt = tot = 0
    for sw in itertools.product([False, True], repeat=len(ca)):
        a = [y if s else x for x, y, s in zip(ca, cb, sw)]
        b = [x if s else y for x, y, s in zip(ca, cb, sw)]
        d = pooled(a)[key] - pooled(b)[key]
        cnt += (d >= obs - 1e-12) if greater else (d <= obs + 1e-12)
        tot += 1
    return cnt / tot


def holm(ps):
    """Holm-adjusted p-values, same order as input."""
    o = np.argsort(ps)
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj
