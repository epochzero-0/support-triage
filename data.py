"""Load Bitext telco, split dev and test by intent, strip their near-duplicates from the train pool.

python data.py           write data/{train,dev,test}.jsonl
python data.py --check   print per-intent counts and verify the splits
"""

import argparse
import re
from collections import Counter

from datasets import load_dataset

DATASET = "bitext/Bitext-telco-llm-chatbot-training-dataset"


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


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    rows = load()
    counts = Counter(r["intent"] for r in rows)
    print(f"{len(rows)} rows, {len(counts)} intents")
    for intent, n in sorted(counts.items()):
        print(f"  {intent:38} {n}")


if __name__ == "__main__":
    main()
