"""Scorers for stage 1 (classify), stage 2 (escalate) and end to end. Pure functions over lists, no I/O."""

from collections import Counter

POLICY = frozenset({"human_agent", "get_compensation", "dispute_invoice"})
TRIO = frozenset({"dispute_invoice", "check_excess_data_charges", "report_problem"})


def accuracy(gold: list[str], pred: list[str]) -> float:
    return sum(g == p for g, p in zip(gold, pred, strict=True)) / len(gold)


def macro_f1(gold: list[str], pred: list[str]) -> float:
    """Unweighted mean of per-label F1 over every label in gold or pred; a label with no true positives scores 0.

    A pred of None (parse failure) is a miss for its gold label but not a label of its own.
    """
    tp, n_pred, n_gold = Counter(), Counter(pred), Counter(gold)
    for g, p in zip(gold, pred, strict=True):
        if g == p:
            tp[g] += 1
    labels = sorted((set(gold) | set(pred)) - {None})
    f1s = [2 * tp[l] / (n_pred[l] + n_gold[l]) for l in labels]
    return sum(f1s) / len(labels)


def confusion(gold: list[str], pred: list[str], labels: list[str]) -> list[list[int]]:
    """Rows are gold, columns are predicted, both in the order of `labels`."""
    idx = {l: i for i, l in enumerate(labels)}
    m = [[0] * len(labels) for _ in labels]
    for g, p in zip(gold, pred, strict=True):
        m[idx[g]][idx[p]] += 1
    return m


def trio_accuracy(gold: list[str], pred: list[str]) -> float:
    """Accuracy on the messages whose gold intent is in the confusable trio."""
    pairs = [(g, p) for g, p in zip(gold, pred, strict=True) if g in TRIO]
    return sum(g == p for g, p in pairs) / len(pairs)


def escalate(pred: str | None, confidence: float, t: float) -> bool:
    """pred None is a stage 1 parse failure: the message goes to a person."""
    return pred is None or pred in POLICY or confidence < t


def escalation_pr(gold: list[str], escalated: list[bool]) -> tuple[float, float]:
    """(precision, recall) of handover, where a message should go to a person when its gold intent is in POLICY.

    Precision is 0 when nothing is escalated.
    """
    need = [g in POLICY for g in gold]
    tp = sum(n and e for n, e in zip(need, escalated, strict=True))
    n_esc, n_need = sum(escalated), sum(need)
    return (tp / n_esc if n_esc else 0.0), tp / n_need


def share(flags: list[bool]) -> float:
    """Share of True; escalated share when given the escalation flags."""
    return sum(flags) / len(flags)


def resolved(gold: list[str], pred: list[str], escalated: list[bool], reply_score: list[int | None]) -> list[bool]:
    """Not escalated, intent right, reply scored 4 or 5. An escalated message carries reply_score None."""
    return [
        not e and g == p and s is not None and s >= 4
        for g, p, e, s in zip(gold, pred, escalated, reply_score, strict=True)
    ]


def lost_at(gold: list[str], pred: list[str], escalated: list[bool], reply_score: list[int | None]) -> list[int | None]:
    """The stage each message is lost at: 1 intent wrong, 2 escalated, 3 reply under 4; 0 resolved. A policy-intent
    message belongs with a person, so it can't be resolved and gets None."""
    return [
        None if g in POLICY else 1 if p != g else 2 if e else 3 if s is None or s < 4 else 0
        for g, p, e, s in zip(gold, pred, escalated, reply_score, strict=True)
    ]


def agreement(judge: list[int | None], reference: list[int]) -> tuple[int, int]:
    """(exact, within one point) counts. An unparsed judge score (None) agrees with nothing."""
    pairs = [(j, r) for j, r in zip(judge, reference, strict=True) if j is not None]
    return sum(j == r for j, r in pairs), sum(abs(j - r) <= 1 for j, r in pairs)


def pick_threshold(gold: list[str], pred: list[str], confidence: list[float], min_recall: float = 0.95) -> float:
    """Smallest t on a 0.01 grid from 0 to 1.01 that keeps escalation recall >= min_recall.

    Raising t only adds escalations, so the smallest passing t escalates the fewest messages. 1.01 escalates
    every message, so it always passes.
    """
    for k in range(102):
        t = k / 100
        esc = [escalate(p, c, t) for p, c in zip(pred, confidence, strict=True)]
        if escalation_pr(gold, esc)[1] >= min_recall:
            return t
    raise AssertionError("unreachable: t = 1.01 escalates everything")
