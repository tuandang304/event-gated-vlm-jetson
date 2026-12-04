"""PROTOCOL_v2 runner. Phases (each resumable; outputs under --out):
   features  dev feature cache (all stages on every sampled frame)
   dev       replay grids on dev with the primary VLM, select operating points by the written rule
   test      all test methods for one VLM (server must serve it), --ablate adds the stage ablations
   repeats   extra cost repeats (gate, periodic-matched, periodic 5 s)
   realtime  paced runs for measured event-to-alert latency on two test clips
   report    pooled/regime metrics, CIs, tests, pass rules -> CSV/JSON (no device needed)
   python scripts/reproduce_v2.py <phase> --data DATA --out OUT [--vlm NAME] [--set k=v ...]"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import math

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import config as C  # noqa: E402
from eval.features import extract  # noqa: E402
from eval.metrics2 import clip_counts, cp, holm, paired_boot, paired_ci, perm_p, pooled  # noqa: E402
from eval.runner import run_all, videos  # noqa: E402

VLMS = {"qwen25vl3b": "Qwen2.5-VL-3B-Instruct", "qwen2vl2b": "Qwen2-VL-2B-Instruct", "smolvlm2": "SmolVLM2-2.2B-Instruct"}
PRIMARY = "qwen25vl3b"


def dur(p):
    c = cv2.VideoCapture(str(p))
    d = c.get(cv2.CAP_PROP_FRAME_COUNT) / c.get(cv2.CAP_PROP_FPS)
    c.release()
    return d


def counts(run_dir, data_dir, ec):
    out = {}
    for v in videos(data_dir):
        f = Path(run_dir) / f"{v.stem}.json"
        if f.exists():
            out[v.stem] = clip_counts(json.loads(f.read_text()), json.loads(v.with_suffix(".json").read_text()), ec, dur(v))
    return out


def method_cfgs(cfg, sel):
    g = C.override(cfg, sel["gate"])
    only = lambda st, extra: C.override(cfg, {**{f"gate.stages.{k}": k == st for k in ("hist", "diff", "ssim", "detect")}, **extra})
    return {"gate": g, "gate_roi": C.override(g, {"vlm.roi": True}), "diff_only": only("diff", sel["diff_only"]),
            "hist_only": only("hist", sel["hist_only"])}


def ablations(cfg, sel):
    g = C.override(cfg, sel["gate"])
    out = {"abl_no_adaptive": C.override(g, {"gate.diff.adaptive_k": 0.0}), "abl_no_ssim": C.override(g, {"gate.stages.ssim": False}),
           "abl_no_detect": C.override(g, {"gate.stages.detect": False, "lifecycle.heartbeat_s": 0})}
    if g["lifecycle"]["heartbeat_s"]:
        out["abl_no_heartbeat"] = C.override(g, {"lifecycle.heartbeat_s": 0})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["features", "novlm", "dev", "test", "repeats", "realtime", "report"])
    ap.add_argument("--data", required=True, help="dir with dev/ and test/ (videos + GT json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/v2.yaml")
    ap.add_argument("--vlm", default=PRIMARY, choices=list(VLMS))
    ap.add_argument("--ablate", action="store_true")
    ap.add_argument("--all-clips", action="store_true", help="realtime: all test clips (post-hoc extension) into realtimeall_<vlm>")
    ap.add_argument("--set", nargs="*")
    a = ap.parse_args()
    cfg = C.load(a.config, C.parse_set(a.set))
    ec, pr, out, D = cfg["eval"], cfg["protocol"], Path(a.out), Path(a.data)
    dev, test = D / "dev", D / "test"
    out.mkdir(parents=True, exist_ok=True)
    cfg = C.override(cfg, {"vlm.model": VLMS[a.vlm]})

    if a.phase == "features":
        (out / "features").mkdir(exist_ok=True)
        for v in videos(dev):
            f = out / "features" / f"{v.stem}.json"
            if not f.exists():
                f.write_text(json.dumps(extract(v, cfg)))
                print("features", v.stem, flush=True)

    elif a.phase == "dev":
        ref = {v.stem: math.ceil(dur(v) - 1e-9) for v in videos(dev)}  # periodic 1 s calls: t = 0, 1, ... < duration
        rows = []
        for name, grid, base in [("gate", cfg["sweep"], cfg),
                                 ("diff_only", cfg["sweep_diff_only"], C.override(cfg, {"gate.stages.ssim": False, "gate.stages.detect": False})),
                                 ("hist_only", cfg["sweep_hist"], C.override(cfg, {"gate.stages.hist": True, "gate.stages.diff": False, "gate.stages.ssim": False, "gate.stages.detect": False}))]:
            for vals in itertools.product(*grid.values()):
                ov = dict(zip(grid, vals))
                tag = f"dev_{a.vlm}/{name}/" + "_".join(map(str, vals))
                run_all(dev, "gate", tag, C.override(base, ov), out_root=out, cache=str(out / f"vlm_cache_{a.vlm}.jsonl"),
                        power=False, resume=True, feat_dir=out / "features")
                cs = counts(out / tag, dev, ec)
                p = pooled(list(cs.values()))
                calls = sum(len(json.loads((out / tag / f"{k}.json").read_text())["calls"]) for k in cs)
                rows.append({"method": name, **ov, "onset_f1": p["onset_f1"], "recall": p["recall"], "fa": p["fa"], "calls": calls,
                             "call_reduction_pct": 100 * (1 - calls / sum(ref.values()))})
                print(rows[-1], flush=True)
        (out / "dev_sweep.json").write_text(json.dumps(rows, indent=1))
        sel = {}
        for name, grid in [("gate", cfg["sweep"]), ("diff_only", cfg["sweep_diff_only"]), ("hist_only", cfg["sweep_hist"])]:
            mine = [r for r in rows if r["method"] == name]
            ok = [r for r in mine if r["onset_f1"] >= pr["min_dev_f1"]]
            if ok:
                best = max(ok, key=lambda r: (round(r["call_reduction_pct"], 9), round(r["onset_f1"], 9)))  # first of equals wins
            else:  # pre-registered fallback: no point reaches the F1 floor -> highest dev F1, then fewer calls
                best = max(mine, key=lambda r: (round(r["onset_f1"], 9), round(r["call_reduction_pct"], 9)))
                print(f"FALLBACK: no {name} point reaches dev onset-F1 {pr['min_dev_f1']}", flush=True)
            sel[name] = {k: best[k] for k in grid}
        (out / "selected.json").write_text(json.dumps(sel, indent=1))
        print("selected", sel)
        live = {}
        for tag, c in method_cfgs(cfg, sel).items():  # replay-vs-live check of the selected points on dev
            d = run_all(dev, "gate", f"dev_live_{a.vlm}/{tag}", c, out_root=out, cache=str(out / f"vlm_cache_{a.vlm}.jsonl"),
                        power=False, resume=True)
            live[tag] = {"onset_f1": pooled(list(counts(d, dev, ec).values()))["onset_f1"],
                         "calls": sum(len(json.loads(f.read_text())["calls"]) for f in d.glob("*.json"))}
        (out / "dev_live.json").write_text(json.dumps(live, indent=1))
        print("dev live onset-F1", live)

    elif a.phase in ("test", "repeats", "realtime"):
        sel = json.loads((out / "selected.json").read_text())
        mc = method_cfgs(cfg, sel)
        R = out / f"test_{a.vlm}"
        go = lambda tag, m, c, root=R, **kw: run_all(test, m, tag, c, out_root=root, resume=True, **kw)
        if a.phase == "test":
            for p in (1, 2, 5):
                go(f"periodic_{p}s", f"periodic:{p}", cfg)
            for tag, c in mc.items():
                go(tag, "gate", c)
            gcalls = {v.stem: len(json.loads((R / "gate" / f"{v.stem}.json").read_text())["calls"]) for v in videos(test)}
            go("periodic_matched", {v.stem: f"periodic:{dur(v) / max(gcalls[v.stem], 1):.3f}" for v in videos(test)}, cfg)
            if a.ablate:
                for tag, c in ablations(cfg, sel).items():
                    go(tag, "gate", c)
        elif a.phase == "repeats":
            for r in range(1, pr["cost_repeats"]):
                root = out / f"repeat{r}_{a.vlm}"
                go("gate", "gate", mc["gate"], root=root)
                go("periodic_5s", "periodic:5", cfg, root=root)
                gcalls = {v.stem: len(json.loads((R / "gate" / f"{v.stem}.json").read_text())["calls"]) for v in videos(test)}
                go("periodic_matched", {v.stem: f"periodic:{dur(v) / max(gcalls[v.stem], 1):.3f}" for v in videos(test)}, cfg, root=root)
        else:
            reg = {v.stem: json.loads(v.with_suffix(".json").read_text())["regime"] for v in videos(test)}
            clips = [c for c in (next((k for k, r in sorted(reg.items()) if r == g), None) for g in "ABC") if c]  # first clip per regime
            for tag, m, c in [("gate", "gate", mc["gate"]), ("periodic_5s", "periodic:5", cfg)]:
                go(tag, m, c, root=out / (f"realtimeall_{a.vlm}" if a.all_clips else f"realtime_{a.vlm}"), realtime=True,
                   only=None if a.all_clips else set(clips))

    elif a.phase == "novlm":  # detector-only baseline, run while no VLM server is resident
        sel = json.loads((out / "selected.json").read_text())
        run_all(test, "gate", "detector_only", C.override(method_cfgs(cfg, sel)["gate"], {
            "gate.stages.diff": False, "gate.stages.ssim": False, "vlm.backend": "none", "lifecycle.heartbeat_s": 0}),
            out_root=out / "test_novlm", resume=True)

    else:  # report: every number the paper uses, from raw outputs
        report(out, test, dev, ec, pr)


def idle_w(out, model, original=False):
    import re
    f = out / f"idle_{model}.log"
    if not original and (out / f"idle_{model}_remeasure.log").exists():  # post-hoc re-measurement (PROTOCOL_v2 deviation 7) replaces the original
        f = out / f"idle_{model}_remeasure.log"
    vals = [int(m[1]) for l in f.read_text().splitlines() if (m := re.search(r"VDD_IN (\d+)mW", l))] if f.exists() else []
    return float(np.mean(vals)) / 1000 if vals else float("nan")


def cost(run_dir, vids, idle):
    """Loop energy (mean VDD_IN x wall), window energy (+ idle power for time left before the clip ends), calls."""
    e = w = calls = win = ram = 0.0
    lat = []
    for v in vids:
        r = json.loads((run_dir / f"{v.stem}.json").read_text())
        ej = r["power"]["mean_power_w"] * r["wall_s"]
        e, w, calls = e + ej, w + r["wall_s"], calls + len(r["calls"])
        win += ej + idle * max(0.0, dur(v) - r["wall_s"])
        ram = max(ram, r["power"]["peak_ram_mb"])
        lat += [c["latency_s"] for c in r["calls"] if c["latency_s"] > 0]
    T = sum(dur(v) for v in vids)
    return {"calls": calls, "wall_s": w, "rtf": w / T, "energy_j": e, "window_j": win, "peak_ram_mb": ram,
            "call_lat_p50": float(np.percentile(lat, 50)) if lat else float("nan")}


def report(out, test, dev, ec, pr):
    vids = videos(test)
    reg = [json.loads(v.with_suffix(".json").read_text())["regime"] for v in vids]
    rows, rules, regime_rows = [], {}, []
    for vd in sorted(out.glob("test_*")):
        vlm = vd.name[5:]
        model = VLMS.get(vlm)
        idle = idle_w(out, model) if model else idle_w(out, VLMS[PRIMARY])
        per = {}
        for md in sorted(p for p in vd.iterdir() if p.is_dir()):
            cs = counts(md, test, ec)
            if len(cs) < len(vids):
                print("incomplete", md)
                continue
            per[md.name] = [cs[v.stem] for v in vids]
            p = pooled(per[md.name])
            k = cost(md, vids, idle)
            ci = {x: cp(p[n], p[d]) for x, n, d in [("recall", "detected", "instances"), ("alert_precision", "alert_tp", "alerts"),
                                                    ("action_acc", "sem_ok", "sem_n")]}
            rows.append({"vlm": vlm, "method": md.name, **{x: p[x] for x in ("instances", "detected", "fa", "alerts", "onset_f1", "recall",
                         "timely_recall", "alert_precision", "fa_per_h", "coverage", "action_acc", "object_f1", "unsupported_rate",
                         "json_valid", "correct_inst_rate", "lat_p50", "lat_p95")},
                         "onset_f1_macro": float(np.nanmean([pooled([c])["onset_f1"] for c in per[md.name]])),
                         **{f"{x}_ci": v for x, v in ci.items()}, **k,
                         "j_per_detected": k["window_j"] / max(p["detected"], 1), "j_per_correct": k["window_j"] / max(p["correct_inst"], 1)})
            for g in sorted(set(reg)):
                pg = pooled([c for c, r in zip(per[md.name], reg) if r == g])
                regime_rows.append({"vlm": vlm, "method": md.name, "regime": g, **{x: pg[x] for x in ("onset_f1", "recall", "fa_per_h",
                                    "alert_precision", "coverage", "action_acc", "detected", "instances", "fa", "alerts")},
                                    "calls": sum(len(json.loads((md / f"{v.stem}.json").read_text())["calls"]) for v, r in zip(vids, reg) if r == g)})
        if vlm == "novlm" or "gate" not in per:
            continue
        ref = next(r for r in rows if r["vlm"] == vlm and r["method"] == "periodic_1s")
        for r in rows:
            if r["vlm"] == vlm:
                r["call_reduction_pct"] = 100 * (1 - r["calls"] / ref["calls"])
        g = next(r for r in rows if r["vlm"] == vlm and r["method"] == "gate")
        m = next(r for r in rows if r["vlm"] == vlm and r["method"] == "periodic_matched")
        d2, lo, hi, draws = paired_boot(per["gate"], per["periodic_2s"], "onset_f1", pr["bootstrap_n"], strata=reg)
        p2 = (np.sum(draws <= -pr["noninferiority_margin"]) + 1) / (len(draws) + 1)
        ab = [i for i, r in enumerate(reg) if r in "AB"]
        sub_ = lambda k: [per[k][i] for i in ab]
        p3 = perm_p(sub_("gate"), sub_("periodic_matched"), "onset_f1", greater=True)
        p5 = perm_p(sub_("gate"), sub_("diff_only"), "fa_per_h", greater=False)
        guard = pooled(sub_("gate"))["recall"] >= pooled(sub_("diff_only"))["recall"] - 0.10
        h = holm([p2, p3, p5])
        rules[vlm] = {"P1": g["call_reduction_pct"] >= pr["min_call_reduction_pct"], "P1_value": g["call_reduction_pct"],
                      "P2": bool(lo >= -pr["noninferiority_margin"] and h[0] < 0.05), "P2_diff_ci": [d2, lo, hi], "P2_p": p2, "P2_p_holm": h[0],
                      "P3": bool(h[1] < 0.05), "P3_p": p3, "P3_p_holm": h[1],
                      "P3_diff": pooled(sub_("gate"))["onset_f1"] - pooled(sub_("periodic_matched"))["onset_f1"],
                      "P4": g["j_per_detected"] < m["j_per_detected"], "P4_values": [g["j_per_detected"], m["j_per_detected"]],
                      "P5": bool(h[2] < 0.05 and guard), "P5_p": p5, "P5_p_holm": h[2], "P5_recall_guard": bool(guard),
                      "P5_fa_per_h": [pooled(sub_("gate"))["fa_per_h"], pooled(sub_("diff_only"))["fa_per_h"]],
                      "ci_vs": {b: paired_ci(per["gate"], per[b], "onset_f1", pr["bootstrap_n"], strata=reg)
                                for b in per if b not in ("gate",)}}
    rep = {"methods": rows, "regimes": regime_rows, "rules": rules}
    # cost repeats (primary VLM): test run + repeat dirs
    rp = {}
    for meth in ("gate", "periodic_matched", "periodic_5s"):
        dirs = [out / f"test_{PRIMARY}" / meth] + [d / meth for d in sorted(out.glob(f"repeat*_{PRIMARY}"))]
        ks = [cost(d, vids, idle_w(out, VLMS[PRIMARY])) for d in dirs if all((d / f"{v.stem}.json").exists() for v in vids)]
        if ks:
            rp[meth] = {k: [float(np.mean([x[k] for x in ks])), float(np.std([x[k] for x in ks], ddof=1)) if len(ks) > 1 else 0.0, len(ks)]
                        for k in ("energy_j", "window_j", "wall_s", "call_lat_p50", "peak_ram_mb")}
    rep["repeats"] = rp
    # post-hoc cost re-runs of other VLMs (PROTOCOL_v2 deviation 8): repeat1_<vlm> dirs, cost only
    rep["recost"] = {vlm: {d.name: cost(d, vids, idle_w(out, VLMS[vlm])) for d in sorted((out / f"repeat1_{vlm}").iterdir())
                           if all((d / f"{v.stem}.json").exists() for v in vids)}
                     for vlm in VLMS if vlm != PRIMARY and (out / f"repeat1_{vlm}").is_dir()}
    # measured vs modelled event-to-alert latency on the real-time clips
    rt = {}
    for d in sorted(out.glob("realtime*_*/*")):
        clips = [f.stem for f in d.glob("*.json")]
        sv = [v for v in vids if v.stem in clips]
        meas = [x for v in sv for x in counts(d, test, ec)[v.stem]["lat"]]
        mod = [x for v in sv for x in counts(out / f"test_{d.parent.name.split('_', 1)[1]}" / d.name, test, ec)[v.stem]["lat"]]
        drop = sum(json.loads(f.read_text())["dropped"] for f in d.glob("*.json"))
        rt[f"{d.parent.name}/{d.name}"] = {"measured_p50": float(np.median(meas)) if meas else None,
                                           "modelled_p50": float(np.median(mod)) if mod else None,
                                           "measured_n": len(meas), "modelled_n": len(mod), "dropped_frames": drop, "clips": clips}
    rep["realtime"] = rt
    st = {}
    for f in sorted(out.glob("stability_cache*.jsonl")):
        L = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        ok = [x for x in L if not x["err"]]  # completed requests; a failed one marks the server's death
        rss = [x["rss_kib"] for x in L if x["rss_kib"]]
        sysm = [x["mem_used_mib"] for x in L if x.get("mem_used_mib")]
        st[f.stem] = {"requests": len(ok), "minutes": ok[-1]["t"] / 60 if ok else 0, "rss_first_mib": rss[0] / 1024 if rss else None,
                      "rss_max_mib": max(rss) / 1024 if rss else None, "rss_last_mib": rss[-1] / 1024 if rss else None,
                      "sys_min_mib": min(sysm) if sysm else None, "sys_max_mib": max(sysm) if sysm else None,
                      "died": any(x["err"] for x in L) or (L and not L[-1]["rss_kib"])}
    rep["stability"] = st
    rep["idle_w"] = {k: idle_w(out, m) for k, m in VLMS.items()}  # used value (re-measured where a re-measurement exists)
    rep["idle_w_original"] = {k: idle_w(out, m, original=True) for k, m in VLMS.items()}
    for f in ("selected.json", "dev_live.json", "dev_sweep.json"):
        if (out / f).exists():
            rep[f[:-5]] = json.loads((out / f).read_text())
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    print("report:", len(rows), "method rows;", {k: {x: v[x] for x in ("P1", "P2", "P3", "P4", "P5")} for k, v in rules.items()})


if __name__ == "__main__":
    main()
