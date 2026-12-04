"""Post-hoc (exploratory) numbers the v2 paper quotes, generated from the raw run outputs: paper/v2/posthoc.tex,
macro keys ph@... read with \\N{} (defined in numbers2.tex). Not part of the pre-registered analysis.
   python scripts/posthoc_v2.py --results results/v2 --data MDS_DIR --out paper/v2"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import config as C  # noqa: E402
from eval.metrics2 import paired_boot, perm_p, pooled  # noqa: E402
from eval.runner import _frames, videos  # noqa: E402
import cv2  # noqa: E402
from scripts.reproduce_v2 import PRIMARY, counts  # noqa: E402


def adaptive(path, cfg, frac):
    """Over the sampled gate frames (gate/stages.py): the largest adaptive term med + k*1.4826*MAD of |g_t - g_{t-}|,
    the frame pairs where it exceeds tau_p, and those where it flips the stage decision at changed fraction `frac`."""
    w, k, px = cfg["video"]["gate_width"], cfg["gate"]["diff"]["adaptive_k"], cfg["gate"]["diff"]["pixel_threshold"]
    prev, mx, over, flips = None, 0.0, 0, 0
    for _, f in _frames(path, cfg["video"]["gate_fps"]):
        g = cv2.cvtColor(cv2.resize(f, (w, round(f.shape[0] * w / f.shape[1]))), cv2.COLOR_BGR2GRAY)
        if prev is not None:
            d = cv2.absdiff(g, prev)
            med = float(np.median(d))
            t = med + k * 1.4826 * float(np.median(np.abs(d.astype(np.float32) - med)))
            mx, over = max(mx, t), over + (t > px)
            flips += t > px and (d > px).mean() >= frac > (d > t).mean()
        prev = g
    return mx, over, flips


def min_perm_p(ca, cb, key):
    """Smallest p-value the exact one-sided paired permutation test (metrics2.perm_p) can return on these clips."""
    d = []
    for sw in itertools.product([False, True], repeat=len(ca)):
        a = [y if s else x for x, y, s in zip(ca, cb, sw)]
        b = [x if s else y for x, y, s in zip(ca, cb, sw)]
        d.append(pooled(a)[key] - pooled(b)[key])
    d = np.array(d)
    return float(np.mean(d >= d.max() - 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="paper/v2")
    ap.add_argument("--config", default="configs/v2.yaml")
    a = ap.parse_args()
    R, D, out = Path(a.results), Path(a.data), Path(a.out)
    cfg = C.load(a.config)
    ec, pr = cfg["eval"], cfg["protocol"]
    rep = json.loads((R / "report.json").read_text())
    M = {(r["vlm"], r["method"]): r for r in rep["methods"]}
    RG = {(r["vlm"], r["method"], r["regime"]): r for r in rep["regimes"]}
    P = PRIMARY
    vids = videos(D / "test")
    G = [json.loads(v.with_suffix(".json").read_text()) for v in vids]
    reg = [g["regime"] for g in G]
    per = lambda v, m: [counts(R / f"test_{v}" / m, D / "test", ec)[x.stem] for x in vids]
    mac = []

    def mdef(name, val):
        mac.append(rf"\expandafter\def\csname n@ph@{name}\endcsname{{{val}}}")

    # ---- cost ratios against periodic 5 s (primary VLM)
    g, p5 = M[(P, "gate")], M[(P, "periodic_5s")]
    mdef("loopratio", f"{p5['energy_j'] / g['energy_j']:.1f}")
    mdef("winratio", f"{p5['window_j'] / g['window_j']:.1f}")
    for m in ("gate", "periodic_5s"):
        r = rep["realtime"][f"realtime_{P}/{m}"]
        mdef(f"rt@{m}@measn", r["measured_n"]); mdef(f"rt@{m}@modn", r["modelled_n"]); mdef(f"rt@{m}@clips", len(r["clips"]))
    # ---- adaptive threshold (all test clips)
    ad = [adaptive(v, cfg, rep["selected"]["gate"]["gate.diff.min_changed_frac"]) for v in vids]
    am = [x[0] for x in ad]
    tp = cfg["gate"]["diff"]["pixel_threshold"]
    mdef("adapt@min", f"{min(am):.1f}"); mdef("adapt@max", f"{max(am):.1f}")
    mdef("adapt@n", len(am)); mdef("adapt@over", sum(x > tp for x in am))
    mdef("adapt@frames", sum(x[1] for x in ad)); mdef("adapt@flips", sum(x[2] for x in ad))
    mdef("adapt@maxbelow", f"{max(x for x in am if x <= tp):.1f}")
    # ---- development set
    dg = [r for r in rep["dev_sweep"] if r["method"] == "gate"]
    selg = rep["selected"]["gate"]
    pick = lambda hb: next(r for r in dg if all(r[k] == (hb if k == "lifecycle.heartbeat_s" else v) for k, v in selg.items()))
    for tag, r in (("sel", pick(selg["lifecycle.heartbeat_s"])), ("hb10", pick(10))):
        mdef(f"dev@{tag}@recall", f"{r['recall']:.2f}"); mdef(f"dev@{tag}@calls", r["calls"])
    mdef("dev@maxclip", max(len(json.loads(x.read_text())["events"]) for x in (D / "dev").glob("*.json")))
    # ---- content: action accuracy, paired bootstrap, correctly described instances
    cg, c2 = per(P, "gate"), per(P, "periodic_2s")
    pg = pooled(cg)
    mdef("acc@gate@ok", pg["sem_ok"]); mdef("acc@gate@n", pg["sem_n"])
    lo, hi = M[(P, "gate")]["action_acc_ci"]
    mdef("acc@gate@cp", f"{lo:.2f}--{hi:.2f}")
    d, lo, hi, _ = paired_boot(cg, c2, "action_acc", pr["bootstrap_n"], strata=reg)
    mdef("acc@gate@vs2s", f"${d:+.2f}$"); mdef("acc@gate@vs2s@lo", f"${lo:+.2f}$"); mdef("acc@gate@vs2s@hi", f"${hi:+.2f}$")
    for m in ("gate", "periodic_matched"):
        s = pooled(per("smolvlm2", m))
        mdef(f"acc@smol@{m}", f"{s['sem_ok']}/{s['sem_n']}")
    for m, cs in (("gate", cg), ("periodic_2s", c2), ("periodic_1s", per(P, "periodic_1s"))):
        mdef(f"corr@{m}", pooled(cs)["correct_inst"])
    # ---- P3/P4/P5 context
    mdef("det@gate", g["detected"]); mdef("det@matched", M[(P, "periodic_matched")]["detected"])
    rp = rep["repeats"]
    for m in ("gate", "periodic_matched"):
        w = rp[m]["window_j"][0]
        mdef(f"rep@{m}@win", f"{w:.0f}"); mdef(f"rep@{m}@jpd", f"{w / M[(P, m)]['detected']:.0f}")
    mdef("rep@n", rp["gate"]["window_j"][2])
    cm = per(P, "periodic_matched")
    d, lo, hi = rep["rules"][P]["ci_vs"]["periodic_matched"]  # stratified paired bootstrap, from the report
    mdef("matched12@diff", f"${d:+.2f}$"); mdef("matched12@ci", f"{lo:.2f} to {hi:.2f}")
    mdef("matched12@p", f"{perm_p(cg, cm, 'onset_f1', greater=True):.3f}")
    ab = [i for i, r in enumerate(reg) if r in "AB"]
    sg, sm = per("smolvlm2", "gate"), per("smolvlm2", "periodic_matched")
    sub = lambda cs: [cs[i] for i in ab]
    mdef("smol@nab", len(ab))
    mdef("smol@nzclips", sum(pooled([sg[i]])["detected"] + pooled([sm[i]])["detected"] > 0 for i in ab))
    mdef("smol@P3minp", f"{min_perm_p(sub(sg), sub(sm), 'onset_f1'):.3f}")
    for v in ("smolvlm2", "qwen2vl2b"):
        for m in ("gate", "diff_only"):
            mdef(f"P5fa@{v}@{m}", sum(RG[(v, m, x)]["fa"] for x in "AB"))
    # ---- where the recall is lost (primary VLM)
    for x in "ABC":
        r = RG[(P, "gate", x)]
        mdef(f"reg@{x}@det", r["detected"]); mdef(f"reg@{x}@inst", r["instances"]); mdef(f"reg@{x}@calls", r["calls"])
    span = [e["t_end"] - e["t_start"] for gg in G for e in gg["events"]]
    mdef("span@p50", f"{np.percentile(span, 50):.1f}"); mdef("span@p90", f"{np.percentile(span, 90):.1f}")
    fun = {"detect": 0, "fired": 0, "calls": 0}  # mirrors make_paper_v2.py figure (9)
    for v, gg in zip(vids, G):
        if gg["regime"] == "C":
            run = json.loads((R / f"test_{P}" / "gate" / f"{v.stem}.json").read_text())
            fun["detect"] += run["gate"]["stage_runs"].get("detect", 0)
            fun["fired"] += run["gate"]["fired"]
            fun["calls"] += len(run["calls"])
    fun["sec"] = sum(c["seconds"] for c, r in zip(cg, reg) if r == "C")
    mdef("funC@detect", fun["detect"]); mdef("funC@fired", fun["fired"]); mdef("funC@calls", fun["calls"])
    mdef("funC@firesec", f"{fun['fired'] / cfg['video']['gate_fps']:.0f}"); mdef("funC@sec", f"{fun['sec']:.0f}")
    nd = M[(P, "abl_no_detect")]
    mdef("abl@gate@det", g["detected"]); mdef("abl@nodet@det", nd["detected"])
    mdef("abl@gate@fa", g["fa"]); mdef("abl@nodet@fa", nd["fa"]); mdef("abl@nossim@fa", M[(P, "abl_no_ssim")]["fa"])
    mdef("abl@gate@calls", int(g["calls"])); mdef("abl@nodet@calls", int(nd["calls"])); mdef("abl@nossim@calls", int(M[(P, "abl_no_ssim")]["calls"]))
    mdef("abl@nodet@red", f"{nd['call_reduction_pct']:.0f}")
    for b in ("abl_no_detect", "abl_no_ssim"):  # report stores gate - ablation; print ablation - gate
        d, lo, hi = rep["rules"][P]["ci_vs"][b]
        mdef(f"abl@{b}@d", f"${-d:+.3f}$ [${-hi:+.3f}$, ${-lo:+.3f}$]")
    gain = [a["detected"] - b["detected"] for a, b in zip(per(P, "abl_no_detect"), cg)]
    mdef("abl@nodet@gain", sum(gain)); mdef("abl@nodet@top", max(gain))
    mdef("abl@nodet@perm", f"{perm_p(per(P, 'abl_no_detect'), cg, 'onset_f1', greater=True):.3f}")  # one-sided, 2^12 swaps
    for m, cs in (("gate", cg), ("periodic_2s", c2)):  # action accuracy by regime (regime mix of scored alerts)
        for x in "ABC":
            s = pooled([c for c, r in zip(cs, reg) if r == x])
            mdef(f"accreg@{m}@{x}", f"{s['sem_ok']}/{s['sem_n']}")
    dA, gA, pA = RG[("novlm", "detector_only", "A")], RG[(P, "gate", "A")], RG[(P, "periodic_5s", "A")]
    mdef("A@det@f1", f"{dA['onset_f1']:.2f}"); mdef("A@det@recall", f"{dA['recall']:.2f}")
    mdef("A@p5@f1", f"{pA['onset_f1']:.2f}"); mdef("A@gate@f1", f"{gA['onset_f1']:.2f}")
    mdef("A@gate@fah", f"{gA['fa_per_h']:.0f}"); mdef("A@det@fah", f"{dA['fa_per_h']:.0f}"); mdef("A@p5@fah", f"{pA['fa_per_h']:.0f}")
    mdef("A@gate@fa", gA["fa"])
    mdef("A@min", f"{sum(c['seconds'] for c, r in zip(cg, reg) if r == 'A') / 60:.0f}")

    # self-checks against report.json (recomputed per-clip counts must agree with the pooled report rows)
    assert pg["detected"] == g["detected"], (pg["detected"], g["detected"])
    assert abs(pg["action_acc"] - g["action_acc"]) < 1e-12 and pooled(cm)["detected"] == M[(P, "periodic_matched")]["detected"]
    assert sum(RG[(P, "gate", x)]["calls"] for x in "ABC") == g["calls"] and fun["calls"] == RG[(P, "gate", "C")]["calls"]
    (out / "posthoc.tex").write_text("% generated by scripts/posthoc_v2.py (post-hoc, exploratory)\n\\makeatletter\n" +
                                     "\n".join(mac) + "\n\\makeatother\n")
    print("\n".join(mac))


if __name__ == "__main__":
    main()
