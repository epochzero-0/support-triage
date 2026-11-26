"""The keyword rule: a term list per intent built from train.jsonl, highest match wins. No reply stage.

python baseline.py   pick t on dev, run test and hard, write runs/keyword-{dev,test,hard}.jsonl

A term (a word or a two-word phrase of the normalised text) joins an intent's list when it appears in at least
MIN_DF train messages and at least MIN_SHARE of them carry that intent; its weight is that share. A message scores
each intent by the summed weights of its matched terms. Confidence is the winner's score over the sum of all
intents' scores; a message that matches no term gets FALLBACK at confidence 0, which stage 2 escalates.
"""

import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from data import DATA, normalise, read_jsonl
from eval import score

MIN_DF, MIN_SHARE = 3, 0.5  # picked on dev, see PROGRESS.md
FALLBACK = "customer_service"
ARM = "keyword"
RUNS = Path(__file__).parent / "runs"


def terms(text: str) -> set[str]:
    words = normalise(text).split()
    return set(words) | {f"{a} {b}" for a, b in zip(words, words[1:])}


def build(train: list[dict], min_df: int = MIN_DF, min_share: float = MIN_SHARE) -> dict[str, tuple[str, float]]:
    """term -> (intent, weight). A term goes to its most common intent only."""
    df = defaultdict(Counter)
    for r in train:
        for t in terms(r["text"]):
            df[t][r["intent"]] += 1
    table = {}
    for t, by_intent in df.items():
        n = sum(by_intent.values())
        intent, k = by_intent.most_common(1)[0]
        if n >= min_df and k / n >= min_share:
            table[t] = (intent, k / n)
    return table


def classify(table: dict[str, tuple[str, float]], text: str) -> tuple[str, float]:
    scores = Counter()
    for t in terms(text):
        if t in table:
            intent, w = table[t]
            scores[intent] += w
    if not scores:
        return FALLBACK, 0.0
    intent, top = max(sorted(scores.items()), key=lambda kv: kv[1])
    return intent, top / sum(scores.values())


def run(table, rows: list[dict], t: float, split: str) -> list[dict]:
    """Per-request log rows: one stage-1 row and one stage-2 row per message."""
    log = []
    for r in rows:
        start = time.perf_counter()
        pred, conf = classify(table, r["text"])
        ms = (time.perf_counter() - start) * 1000
        base = {"id": r["id"], "arm": ARM, "split": split, "latency_ms": round(ms, 3),
                "tokens_in": 0, "tokens_out": 0, "sgd": 0.0}
        log.append({**base, "stage": 1, "pred": pred, "gold": r["intent"], "confidence": round(conf, 4)})
        log.append({**base, "stage": 2, "pred": score.escalate(pred, conf, t), "gold": r["intent"] in score.POLICY,
                    "t": t, "latency_ms": 0.0})
    return log


def main() -> None:
    table = build(read_jsonl(DATA / "train.jsonl"))
    dev = read_jsonl(DATA / "dev.jsonl")
    preds = [classify(table, r["text"]) for r in dev]
    t = score.pick_threshold([r["intent"] for r in dev], [p for p, _ in preds], [c for _, c in preds])
    RUNS.mkdir(exist_ok=True)
    for split in ("dev", "test", "hard"):
        log = run(table, read_jsonl(DATA / f"{split}.jsonl"), t, split)
        with open(RUNS / f"{ARM}-{split}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(row) + "\n" for row in log)
        stage1 = [row for row in log if row["stage"] == 1]
        acc = score.accuracy([row["gold"] for row in stage1], [row["pred"] for row in stage1])
        print(f"{split:5} {len(stage1):4} messages  intent acc {acc:.3f}")
    print(f"{len(table)} terms, t = {t:.2f}")


if __name__ == "__main__":
    main()
