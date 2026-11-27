"""pii.mask on each pattern, on near misses that must stay (amounts, plan sizes, long non-card numbers), and on a
message with none."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pii import luhn, mask  # noqa: E402


@pytest.mark.parametrize("text, want", [
    ("my ic is S1234567D pls check", "my ic is [NRIC] pls check"),
    ("FIN g7654321x", "FIN [NRIC]"),
    ("call me at 9123 4567", "call me at [PHONE]"),
    ("call me at +65 81234567 or 61234567", "call me at [PHONE] or [PHONE]"),
    ("my uk number +44 20 7946 0958", "my uk number [PHONE]"),
    ("email tan.ah.kow+bills@gmail.com ok", "email [EMAIL] ok"),
    ("card 4111 1111 1111 1111 got charged", "card [CARD] got charged"),
    ("card 4111-1111-1111-1111", "card [CARD]"),
])
def test_masks(text, want):
    assert mask(text) == want


@pytest.mark.parametrize("text", [
    "why my bill got charge $45 for IDD calls",  # an amount
    "want a postpaid plan with 100gb, went over my 5GB on the 20th",  # plan sizes, a date
    "order 1234 5678 9012 3456 failed",  # 16 digits that fail Luhn: not a card, and too long for a phone
    "plan 2468 1357",  # eight digits starting 2: not a Singapore number
    "how much data i got left this month",  # no digits at all
])
def test_leaves_alone(text):
    assert mask(text) == text


def test_luhn():
    assert luhn("4111111111111111") and not luhn("4111111111111112")
