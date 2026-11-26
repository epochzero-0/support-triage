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

import numpy as np
from datasets import load_dataset
from rapidfuzz import process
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


def near_dup_mask(pool: list[dict], held_out: list[dict]) -> np.ndarray:
    """True for each pool row within NEAR_DUP of any held-out row."""
    d = process.cdist(
        [normalise(r["text"]) for r in pool],
        [normalise(r["text"]) for r in held_out],
        scorer=Levenshtein.normalized_distance,
        dtype=np.float32,
        workers=-1,
    )
    return (d <= NEAR_DUP).any(axis=1)


def filter_pool(rest: list[dict], held_out: list[dict]) -> tuple[list[dict], int]:
    """Drop every pool row within NEAR_DUP of a dev or test row; return (train, dropped count)."""
    mask = near_dup_mask(rest, held_out)
    return [r for r, m in zip(rest, mask) if not m], int(mask.sum())


def build() -> dict[str, list[dict]]:
    rest, dev, test = split_eval(load())
    train, dropped = filter_pool(rest, dev + test)
    print(f"{dropped} near-duplicates of dev/test dropped from the pool of {len(rest)}")
    return {"train": train, "dev": dev, "test": test}


def check() -> bool:
    """Print per-intent counts of each written split and verify sizes, overlap and the near-duplicate filter."""
    splits = {name: read_jsonl(DATA / f"{name}.jsonl") for name in ("train", "dev", "test")}
    counts = {name: Counter(r["intent"] for r in rows) for name, rows in splits.items()}
    intents = sorted(counts["train"] | counts["dev"] | counts["test"])
    print(f"{'intent':38} {'train':>6} {'dev':>4} {'test':>4}")
    for i in intents:
        print(f"{i:38} {counts['train'][i]:6} {counts['dev'][i]:4} {counts['test'][i]:4}")
    print(f"{len(intents)} intents; train {len(splits['train'])}, dev {len(splits['dev'])}, test {len(splits['test'])}")

    ok = len(intents) == 26
    ok &= all(counts["test"][i] == N_TEST and counts["dev"][i] == N_DEV for i in intents)
    ids = [{r["id"] for r in rows} for rows in splits.values()]
    overlap = len(ids[0] & ids[1]) + len(ids[0] & ids[2]) + len(ids[1] & ids[2])
    near = int(near_dup_mask(splits["train"], splits["dev"] + splits["test"]).sum())
    total = sum(len(rows) for rows in splits.values())
    print(f"id overlap between splits: {overlap}")
    print(f"train rows within {NEAR_DUP} of a dev/test row: {near}")
    print(f"dropped from the pool: {26000 - total}")
    ok &= overlap == 0 and near == 0
    print("OK" if ok else "FAIL")
    return ok


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in sorted(rows, key=lambda r: r["id"]):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true", help="verify the written splits instead of building them")
    if p.parse_args().check:
        raise SystemExit(0 if check() else 1)
    for name, rows in build().items():
        write_jsonl(DATA / f"{name}.jsonl", rows)
        print(f"{name}: {len(rows)}")


if __name__ == "__main__":
    main()
