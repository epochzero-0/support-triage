"""Sample stage 3 replies for hand scoring.

python -m eval.sample                 30 replies from runs/small-test.jsonl into eval/hand_scores.csv

Only messages with a reply are eligible (not escalated, reply parsed). The sample covers every eligible intent once,
then spends the rest on intents drawn at random. Each slot takes its intent's reply from the length bin (word-count
tertile of all eligible replies) picked least so far, among the bins that intent has a reply in, so lengths come out
as close to 10 / 10 / 10 as the intents allow. Intent is the gold intent: the scorer judges the reply against what
the customer asked.
"""

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from data import DATA, SEED, read_jsonl

ROOT = Path(__file__).parent.parent
FIELDS = ["id", "intent", "message", "kb", "reply", "score"]


def eligible(log: list[dict], messages: list[dict]) -> list[dict]:
    """Messages with a stage 3 reply, joined to their text and gold intent."""
    text = {m["id"]: m for m in messages}
    return [{"id": r["id"], "intent": text[r["id"]]["intent"], "message": text[r["id"]]["text"],
             "kb": "; ".join(r["kb"]), "reply": r["pred"]}
            for r in log if r["stage"] == 3 and r["pred"] is not None]


def length_bins(rows: list[dict]) -> dict:
    """id -> 0, 1 or 2: the reply's word-count tertile among all rows."""
    ranked = sorted(rows, key=lambda r: (len(r["reply"].split()), r["id"]))
    return {r["id"]: 3 * i // len(ranked) for i, r in enumerate(ranked)}


def sample(rows: list[dict], n: int = 30, seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    bins = length_bins(rows)
    cells = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["id"]):
        cells[r["intent"], bins[r["id"]]].append(r)
    intents = sorted({r["intent"] for r in rows})
    rng.shuffle(intents)
    slots = intents[:n]
    while len(slots) < n:
        slots += rng.sample(intents, min(len(intents), n - len(slots)))
    picked, filled = [], [0, 0, 0]
    for i, intent in enumerate(slots):
        open_bins = [b for b in range(3) if any(r not in picked for r in cells[intent, b])]
        if not open_bins:
            continue
        b = min(open_bins, key=lambda b: (filled[b], abs(b - i % 3), b))
        picked.append(rng.choice([r for r in cells[intent, b] if r not in picked]))
        filled[b] += 1
    return picked


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="small")
    ap.add_argument("--n", type=int, default=30)
    args = ap.parse_args()
    log = [json.loads(l) for l in (ROOT / "runs" / f"{args.arm}-test.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = eligible(log, read_jsonl(DATA / "test.jsonl"))
    picked = sample(rows, args.n)
    out = ROOT / "eval" / "hand_scores.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows({**r, "score": ""} for r in picked)
    bins = length_bins(rows)
    print(f"{len(picked)} of {len(rows)} eligible replies, {len({r['intent'] for r in picked})} intents, "
          f"length bins {[sum(bins[r['id']] == b for r in picked) for b in range(3)]} -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
