import numpy as np


def _f1(pred_tp, gt_hit):
    tp = sum(pred_tp)
    p, r = tp / max(len(pred_tp), 1), sum(gt_hit) / max(len(gt_hit), 1)
    return 2 * p * r / max(p + r, 1e-9)


def f1_diff_ci(a, b, n=2000, seed=0):
    """a, b: summaries with pred_tp/gt_hit. Resample GT events jointly (paired recall), predicted
    events independently per method. Returns (point, lo, hi) of F1(a) - F1(b), 95%."""
    rng = np.random.default_rng(seed)
    ga, gb = np.array(a["gt_hit"], bool), np.array(b["gt_hit"], bool)
    pa, pb = np.array(a["pred_tp"], bool), np.array(b["pred_tp"], bool)
    d = []
    for _ in range(n):
        g = rng.integers(0, len(ga), len(ga))
        ra = pa[rng.integers(0, len(pa), len(pa))] if len(pa) else pa
        rb = pb[rng.integers(0, len(pb), len(pb))] if len(pb) else pb
        d.append(_f1(ra, ga[g]) - _f1(rb, gb[g]))
    return _f1(pa, ga) - _f1(pb, gb), *np.percentile(d, [2.5, 97.5])
