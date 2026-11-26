"""report.py: resolved share, reply >= 4 share, and the pick of the cheapest arm within the margin."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import report  # noqa: E402


def msg(id, pred, gold, esc, lat=100.0, sgd=0.001):
    return [{"id": id, "stage": 1, "pred": pred, "gold": gold, "latency_ms": lat, "sgd": sgd},
            {"id": id, "stage": 2, "pred": esc, "gold": False, "latency_ms": 0.0, "sgd": 0.0},
            {"id": id, "stage": 3, "pred": None if esc else "r", "gold": None, "latency_ms": 0.0 if esc else lat,
             "sgd": 0.0 if esc else sgd}]


def test_outcomes_resolved_needs_right_intent_and_score_4():
    log = msg(1, "pay", "pay", False) + msg(2, "pay", "invoices", False) + msg(3, "pay", "pay", False) \
        + msg(4, "human_agent", "human_agent", True)
    o = report.outcomes(log, {1: 5, 2: 5, 3: 3})
    assert o["resolved"] == 1 / 4  # 2 has the wrong intent, 3 scored 3, 4 escalated
    assert o["reply4"] == 2 / 3
    assert o["per1k"] == (3 * 0.002 + 0.001) / 4 * 1000
    assert o["lat"] == (200.0, 200.0)


def test_outcomes_batch_run_has_no_latency():
    log = msg(1, "pay", "pay", False, lat=None)
    assert report.outcomes(log, {1: 4})["lat"] is None


def test_pick_cheapest_within_margin():
    out = {"small": {"resolved": 0.80, "per1k": 0.2}, "mid": {"resolved": 0.86, "per1k": 1.0},
           "flagship": {"resolved": 0.84, "per1k": 8.0}}
    lines = report.pick(out, {"small": "a", "mid": "b", "flagship": "c"})
    assert lines[0].startswith("**Pick: mid tier")  # small is 6 points behind the best, outside the margin
    assert "8.0x cheaper" in lines[1] and "+2.0 points" in lines[1]
