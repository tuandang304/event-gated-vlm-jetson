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
