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

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import config as C  # noqa: E402
from eval.features import extract  # noqa: E402
from eval.metrics2 import clip_counts, cp, holm, paired_ci, perm_p, pooled  # noqa: E402
from eval.runner import run_all, videos  # noqa: E402

VLMS = {"qwen25vl3b": "Qwen2.5-VL-3B-Instruct", "qwen2vl2b": "Qwen2-VL-2B-Instruct", "smolvlm2": "SmolVLM2-2.2B-Instruct"}
PRIMARY = "qwen25vl3b"


def dur(p):
    c = cv2.VideoCapture(str(p))
    return c.get(cv2.CAP_PROP_FRAME_COUNT) / c.get(cv2.CAP_PROP_FPS)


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
    ap.add_argument("phase", choices=["features", "dev", "test", "repeats", "realtime", "report"])
    ap.add_argument("--data", required=True, help="dir with dev/ and test/ (videos + GT json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/v2.yaml")
    ap.add_argument("--vlm", default=PRIMARY, choices=list(VLMS))
    ap.add_argument("--ablate", action="store_true")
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
        ref = {v.stem: int(dur(v)) + 1 for v in videos(dev)}  # periodic 1 s calls = samples at t = 0, 1, ...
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
                rows.append({"method": name, **ov, "onset_f1": p["onset_f1"], "recall": p["recall"], "calls": calls,
                             "call_reduction_pct": 100 * (1 - calls / sum(ref.values()))})
                print(rows[-1], flush=True)
        (out / "dev_sweep.json").write_text(json.dumps(rows, indent=1))
        sel = {}
        for name, grid in [("gate", cfg["sweep"]), ("diff_only", cfg["sweep_diff_only"]), ("hist_only", cfg["sweep_hist"])]:
            ok = [r for r in rows if r["method"] == name and r["onset_f1"] >= pr["min_dev_f1"]]
            assert ok, f"no {name} point reaches dev onset-F1 {pr['min_dev_f1']}"
            best = max(ok, key=lambda r: (round(r["call_reduction_pct"], 9), round(r["onset_f1"], 9)))  # first of equals wins
            sel[name] = {k: best[k] for k in grid}
        (out / "selected.json").write_text(json.dumps(sel, indent=1))
        print("selected", sel)
        live = {}
        for tag, c in method_cfgs(cfg, sel).items():  # replay-vs-live check of the selected points on dev
            d = run_all(dev, "gate", f"dev_live_{a.vlm}/{tag}", c, out_root=out, cache=str(out / f"vlm_cache_{a.vlm}.jsonl"),
                        power=False, resume=True)
            live[tag] = pooled(list(counts(d, dev, ec).values()))["onset_f1"]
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
            if a.vlm == PRIMARY:
                go("detector_only", "gate", C.override(mc["gate"], {"gate.stages.diff": False, "gate.stages.ssim": False,
                                                                    "vlm.backend": "none", "lifecycle.heartbeat_s": 0}),
                   root=out / "test_novlm")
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
            sp = {c["clip"]: c["regime"] for c in json.loads((D / "split.json").read_text())["test"]}
            clips = [next(k for k, r in sp.items() if r == g) for g in "AB"]  # first regime-A and first regime-B test clip
            for tag, m, c in [("gate", "gate", mc["gate"]), ("periodic_5s", "periodic:5", cfg)]:
                go(tag, m, c, root=out / f"realtime_{a.vlm}", realtime=True, only=set(clips))

    else:  # report
        rep = {}
        for vd in sorted(out.glob("test_*")):
            for md in sorted(p for p in vd.iterdir() if p.is_dir()):
                cs = counts(md, test, ec)
                if len(cs) < len(videos(test)):
                    print("incomplete", md)
                    continue
                rep[f"{vd.name}/{md.name}"] = cs
        (out / "counts.json").write_text(json.dumps(rep))
        print(len(rep), "method runs counted")


if __name__ == "__main__":
    main()
