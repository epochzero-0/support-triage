"""Mask personal data in a customer message before it reaches a model or a trace.

python pii.py --split hard    print every message in data/hard.jsonl that masking changes, before and after

Four kinds, each replaced by a tag: [EMAIL], [CARD] (13 to 19 digits that pass the Luhn check), [NRIC] (an NRIC or FIN:
S, T, F, G or M, seven digits, a letter) and [PHONE] (a Singapore number, eight digits from 3, 6, 8 or 9, with or
without +65; or any + number of 8 to 15 digits). Emails go first so a phone-like run inside an address stays one
[EMAIL]; cards go before phones so a card's digits never read as a phone.
"""

import argparse
import re

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
CARD = re.compile(r"(?<![\d+])\d(?:[ -]?\d){12,18}(?!\d)")
NRIC = re.compile(r"\b[STFGM]\d{7}[A-Z]\b", re.IGNORECASE)
PHONE = re.compile(r"(?<![\w+])(?<!\d[ -])(?:(?:\+65|65)[ -]?)?[3689]\d{3}[ -]?\d{4}(?![ -]?\d)"
                   r"|\+\d(?:[ -]?\d){7,14}(?![ -]?\d)")


def luhn(digits: str) -> bool:
    total = 0
    for i, d in enumerate(reversed(digits)):
        n = int(d) * (2 if i % 2 else 1)
        total += n - 9 if n > 9 else n
    return total % 10 == 0


def _card(m: re.Match) -> str:
    return "[CARD]" if luhn(re.sub(r"\D", "", m.group())) else m.group()


def mask(text: str) -> str:
    text = EMAIL.sub("[EMAIL]", text)
    text = CARD.sub(_card, text)
    text = NRIC.sub("[NRIC]", text)
    return PHONE.sub("[PHONE]", text)


def main() -> None:
    from data import DATA, read_jsonl

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test", "hard"], required=True)
    rows = read_jsonl(DATA / f"{ap.parse_args().split}.jsonl")
    changed = [(r["id"], r["text"], mask(r["text"])) for r in rows if mask(r["text"]) != r["text"]]
    for id, before, after in changed:
        print(f"{id}\n  {before}\n  {after}")
    print(f"{len(changed)} of {len(rows)} messages changed")


if __name__ == "__main__":
    main()
