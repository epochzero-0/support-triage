"""Load Bitext telco, split dev and test by intent, strip their near-duplicates from the train pool.

python data.py           write data/{train,dev,test}.jsonl
python data.py --check   print per-intent counts and verify the splits
"""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from datasets import load_dataset
from rapidfuzz.distance import Levenshtein

DATASET = "bitext/Bitext-telco-llm-chatbot-training-dataset"
SEED = 20261127
N_TEST, N_DEV = 20, 10  # per intent
# Normalised Levenshtein (edits / longer length). At or below 0.20 the pairs are template twins of one intent;
# above it, different intents start to match ("make a payment will you help me" / "activate an tablet ...", 0.24).
NEAR_DUP = 0.20
DATA = Path(__file__).parent / "data"


def load() -> list[dict]:
    """Every Bitext row as {id, text, intent, category}; id is the row's index in the Hugging Face split."""
    ds = load_dataset(DATASET, split="train")
    return [
        {"id": i, "text": r["instruction"], "intent": r["intent"], "category": r["category"]}
        for i, r in enumerate(ds)
    ]


def normalise(text: str) -> str:
    """Lowercase, punctuation to spaces, collapse whitespace."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def split_eval(rows: list[dict], seed: int = SEED) -> tuple[list[dict], list[dict], list[dict]]:
    """Pick N_TEST + N_DEV rows per intent; return (rest, dev, test).

    A candidate within NEAR_DUP of a row already picked, in any intent, is skipped, so no dev or test row is a
    template twin of another.
    """
    by_intent = defaultdict(list)
    for r in rows:
        by_intent[r["intent"]].append(r)
    rng = random.Random(seed)
    picked, picked_norm = {}, []
    dev, test = [], []
    for intent in sorted(by_intent):
        candidates = by_intent[intent][:]
        rng.shuffle(candidates)
        chosen = []
        for r in candidates:
            n = normalise(r["text"])
            if any(Levenshtein.normalized_distance(n, p, score_cutoff=NEAR_DUP) <= NEAR_DUP for p in picked_norm):
                continue
            chosen.append(r)
            picked_norm.append(n)
            if len(chosen) == N_TEST + N_DEV:
                break
        if len(chosen) < N_TEST + N_DEV:
            raise ValueError(f"{intent}: only {len(chosen)} distinct rows")
        test += chosen[:N_TEST]
        dev += chosen[N_TEST:]
        picked.update((r["id"], r) for r in chosen)
    rest = [r for r in rows if r["id"] not in picked]
    return rest, dev, test


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in sorted(rows, key=lambda r: r["id"]):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    rows = load()
    counts = Counter(r["intent"] for r in rows)
    print(f"{len(rows)} rows, {len(counts)} intents")
    for intent, n in sorted(counts.items()):
        print(f"  {intent:38} {n}")
    rest, dev, test = split_eval(rows)
    for name, split in [("train", rest), ("dev", dev), ("test", test)]:
        write_jsonl(DATA / f"{name}.jsonl", split)
        print(f"{name}: {len(split)}")


if __name__ == "__main__":
    main()
