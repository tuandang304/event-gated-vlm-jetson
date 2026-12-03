import math
import numpy as np
from eval.evaluate import match, predicted_events
from eval.power import parse
from gate.stages import ssim
from vlm.backends import parse_record

EC = {"min_confidence": 0.3, "no_event_actions": ["none"], "merge_gap_s": 2.0}


def test_ssim_identity_and_change():
    a = np.random.default_rng(0).integers(0, 255, (64, 64)).astype(np.uint8)
    assert abs(ssim(a, a) - 1) < 1e-6 and ssim(a, 255 - a) < 0.5


def test_matching_merges_periodic_repeats():
    recs = [{"timestamp": t, "confidence": .9, "action": "walk"} for t in (1, 2, 3, 4, 20)]
    ev = predicted_events(recs, EC)
    assert ev == [[1, 4], [20, 20]]
    assert match(ev, [{"t_start": 2, "t_end": 3}, {"t_start": 40, "t_end": 41}], 1.0) == (1, 1, 1)


def test_tegrastats_parse():
    l = "12-02-2026 10:00:00 RAM 3000/7620MB (lfb 6x4MB) VDD_IN 5000mW/5000mW VDD_SOC 1000mW/1000mW"
    r = parse([l, l.replace("3000", "3500")], 200)
    assert r["peak_ram_mb"] == 3500 and abs(r["energy_j"] - 2.0) < 1e-9
    assert math.isnan(parse([], 200)["energy_j"])


def test_parse_record():
    assert parse_record('noise {"objects":["car"],"action":"drive","confidence":0.8} x')["action"] == "drive"
    assert parse_record("no json") is None


def test_metrics2_basics():
    from eval.metrics2 import clip_counts, pooled, cp, holm, gt_group, text_groups, perm_p
    ec = {"min_confidence": 0.3, "no_event_actions": ["none"], "window_pad_s": 1.0, "coverage_horizon_s": 5.0}
    gt = {"events": [{"t_start": 10, "t_end": 20, "action": "vehicle_turns_left", "objects": ["vehicle"]},
                     {"t_start": 50, "t_end": 52, "action": "person_opens_facility_door", "objects": ["person"]}]}
    rec = lambda t, a, d: {"timestamp": t, "action": a, "description": d, "objects": [], "confidence": 0.9}
    run = {"records": [rec(12, "driving", "A car turns left."), rec(13, "driving", "car"), rec(30, "walking", "a man"),
                       rec(40, "none", "")],
           "calls": [{"t": 12, "t_issue": 12, "latency_s": 2}, {"t": 13, "t_issue": 13, "latency_s": 2},
                     {"t": 30, "t_issue": 30, "latency_s": 2}, {"t": 40, "t_issue": 40, "latency_s": 2}]}
    p = pooled([clip_counts(run, gt, ec, 100)])
    assert p["detected"] == 1 and p["alerts"] == 3 and p["alert_tp"] == 2 and p["fa"] == 1
    assert abs(p["onset_f1"] - 2 / (2 + 1 + 1)) < 1e-9  # D=1, missed 1, 1 false alarm; the in-window repeat earns nothing
    assert p["lat"] if False else abs(p["lat_p50"] - 4) < 1e-9  # alert done at 14, onset 10
    assert p["action_acc"] == 1.0 and gt_group("person_opens_facility_door") == "door" and "door" in text_groups(rec(0, "x", "opens the door"))
    lo, hi = cp(11, 11)
    assert abs(lo - 0.025 ** (1 / 11)) < 1e-6 and hi == 1.0
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    lo, hi = cp(1800, 3600)
    assert 0.48 < lo < 0.5 < hi < 0.52  # no overflow for large n
    assert "vehicle_motion" not in text_groups(rec(0, "walking", "A man walks across a parking lot"))
    assert "posture" not in text_groups(rec(0, "walking", "a construction site"))
    c = clip_counts(run, gt, ec, 100)
    assert perm_p([c, c], [c, c], "onset_f1") == 1.0
