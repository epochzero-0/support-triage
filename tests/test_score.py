"""Scorers on a 10-message toy set over 3 intents, every expected value worked out by hand below."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import score  # noqa: E402

D, R, P = "dispute_invoice", "report_problem", "pay"  # D is in the policy set and the trio, R in the trio only
#        1    2    3    4    5    6    7    8    9    10
GOLD = [D,   D,   D,   D,   R,   R,   R,   P,   P,   P]
PRED = [D,   D,   D,   R,   R,   R,   P,   P,   P,   D]
CONF = [0.9, 0.9, 0.4, 0.6, 0.9, 0.3, 0.9, 0.9, 0.2, 0.9]


def test_accuracy():
    # wrong: 4, 7, 10
    assert score.accuracy(GOLD, PRED) == pytest.approx(7 / 10)


def test_macro_f1():
    # F1 = 2·TP / (n_pred + n_gold).  D: 2·3/(4+4) = 3/4.  R: 2·2/(3+3) = 2/3.  P: 2·2/(3+3) = 2/3.
    # mean = (3/4 + 2/3 + 2/3) / 3 = 25/36
    assert score.macro_f1(GOLD, PRED) == pytest.approx(25 / 36)


def test_macro_f1_counts_a_label_only_predicted():
    # gold {D}, pred {D, R}: F1(D) = 2·1/(1+2) = 2/3, F1(R) = 0, mean 1/3
    assert score.macro_f1([D, D], [D, R]) == pytest.approx(1 / 3)


def test_parse_failure_is_wrong_and_escalated():
    # row 2 failed to parse: accuracy 1/2; F1(D) = 2·1/(1+2) = 2/3 over the one label D
    assert score.accuracy([D, D], [D, None]) == pytest.approx(1 / 2)
    assert score.macro_f1([D, D], [D, None]) == pytest.approx(2 / 3)
    assert score.escalate(None, 0.0, 0.0)


def test_confusion():
    assert score.confusion(GOLD, PRED, [D, R, P]) == [
        [3, 1, 0],
        [0, 2, 1],
        [1, 0, 2],
    ]


def test_trio_accuracy():
    # gold in the trio: rows 1-7; wrong: 4, 7
    assert score.trio_accuracy(GOLD, PRED) == pytest.approx(5 / 7)


def test_escalation_at_t_050():
    # escalate when pred is D or conf < 0.5: rows 1, 2, 3, 10 (pred D) and 6, 9 (conf 0.3, 0.2)
    esc = [score.escalate(p, c, 0.5) for p, c in zip(PRED, CONF)]
    assert esc == [True, True, True, False, False, True, False, False, True, True]
    # should escalate (gold D): rows 1-4; caught: 1, 2, 3
    precision, recall = score.escalation_pr(GOLD, esc)
    assert precision == pytest.approx(3 / 6)
    assert recall == pytest.approx(3 / 4)
    assert score.share(esc) == pytest.approx(6 / 10)


def test_escalation_precision_is_0_when_nothing_escalates():
    assert score.escalation_pr([D, P], [False, False]) == (0.0, 0.0)


def test_resolved():
    esc = [score.escalate(p, c, 0.5) for p, c in zip(PRED, CONF)]
    # not escalated: 4 (wrong intent, 5), 5 (right, 4), 7 (wrong, 5), 8 (right, 3). Only 5 resolves.
    replies = [None, None, None, 5, 4, None, 5, 3, None, None]
    assert score.resolved(GOLD, PRED, esc, replies) == [False] * 4 + [True] + [False] * 5


def test_lost_at():
    gold = ["pay", "pay", "pay", "pay", "pay", "dispute_invoice"]
    pred = ["pay", "invoices", "pay", "pay", "pay", "dispute_invoice"]
    esc = [False, False, True, False, False, True]
    replies = [5, 5, None, 3, None, None]
    # resolved; wrong intent; right but escalated; reply 3; reply unparsed; policy gold, never resolvable
    assert score.lost_at(gold, pred, esc, replies) == [0, 1, 2, 3, 3, None]


def test_pick_threshold():
    # recall 3/4 from the policy rule alone, so t = 0 passes 0.75
    assert score.pick_threshold(GOLD, PRED, CONF, min_recall=0.75) == 0.0
    # row 4 (gold D, pred R, conf 0.6) is escalated only once t > 0.6
    assert score.pick_threshold(GOLD, PRED, CONF, min_recall=0.95) == pytest.approx(0.61)


def test_agreement():
    # exact: 5/5, 3/3; within one: those two plus 4/5 and 2/1; None and 1/4 miss both
    assert score.agreement([5, 4, 3, None, 1, 2], [5, 5, 3, 5, 4, 1]) == (2, 4)
