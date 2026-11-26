from collections import Counter

from eval.sample import eligible, length_bins, sample


def rows(n_intents=23, per_intent=20):
    return [{"id": i * 100 + j, "intent": f"intent_{i:02}", "message": "m", "kb": "a.md",
             "reply": " ".join(["w"] * (10 + (i * 7 + j * 13) % 90))}
            for i in range(n_intents) for j in range(per_intent)]


def test_eligible_drops_escalated_and_failed_replies():
    log = [{"id": 1, "stage": 3, "pred": "hi", "kb": ["a.md", "b.md"]},
           {"id": 2, "stage": 3, "pred": None, "kb": []},
           {"id": 1, "stage": 1, "pred": "pay", "kb": None}]
    msgs = [{"id": 1, "text": "t1", "intent": "pay"}, {"id": 2, "text": "t2", "intent": "human_agent"}]
    assert eligible(log, msgs) == [{"id": 1, "intent": "pay", "message": "t1", "kb": "a.md; b.md", "reply": "hi"}]


def test_sample_covers_every_intent_and_balances_length():
    r = rows()
    s = sample(r, 30)
    bins = length_bins(r)
    assert len(s) == 30 and len({x["id"] for x in s}) == 30
    assert len({x["intent"] for x in s}) == 23
    assert sorted(Counter(bins[x["id"]] for x in s).values()) == [10, 10, 10]


def test_sample_is_deterministic():
    assert sample(rows(), 30) == sample(rows(), 30)


def test_sample_falls_back_to_nearest_bin():
    r = [x for x in rows(3, 30) if x["intent"] != "intent_00" or length_bins(rows(3, 30))[x["id"]] == 2]
    assert len(sample(r, 9)) == 9
