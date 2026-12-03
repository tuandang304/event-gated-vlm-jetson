from eval import config as C
from eval.features import extract
from eval.runner import run_video
from vlm.backends import VLM
from data.synth import make


def test_feature_replay_matches_live(tmp_path):
    """The dev-sweep feature cache must reproduce the live cascade exactly for the stages that do not track."""
    make(tmp_path, "s", dur=30, seed=4)
    cfg = C.load("configs/v2.yaml", {"gate.detect.backend": "motion_proxy", "vlm.backend": "mock", "eval.power": False,
                                     "gate.stages.detect": False, "gate.stages.hist": True, "gate.hist.threshold": 0.0})
    v, vlm = tmp_path / "s.mp4", VLM(cfg["vlm"])
    live = run_video(v, "gate", cfg, vlm, power=False)
    replay = run_video(v, "gate", cfg, vlm, power=False, feats=extract(v, cfg))
    assert [c["t"] for c in live["calls"]] == [c["t"] for c in replay["calls"]] and live["calls"]
    assert [r["action"] for r in live["records"]] == [r["action"] for r in replay["records"]]
