"""llm.py against a fake client: cost arithmetic, the retry path, a double parse failure scored as wrong."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import pydantic
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import llm  # noqa: E402
from eval import score  # noqa: E402

RATE = 1.29089  # prices.yaml usd_to_sgd


class Intent(pydantic.BaseModel):
    intent: Literal["pay", "dispute_invoice"]
    confidence: float


def reply(parsed, tokens_in=100, cached=0, out=10):
    usage = SimpleNamespace(input_tokens=tokens_in, input_tokens_details=SimpleNamespace(cached_tokens=cached),
                            output_tokens=out)
    return SimpleNamespace(output_parsed=parsed, usage=usage)


class FakeClient:
    """Plays back a list of responses or exceptions, one per responses.parse call."""

    def __init__(self, *outcomes):
        self.outcomes, self.calls = list(outcomes), 0
        self.responses = SimpleNamespace(parse=self._parse)

    def _parse(self, **kwargs):
        self.calls += 1
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def test_cost_on_known_token_counts():
    # luna: 500 uncached × $0.10 + 1,500 cached × $0.01 + 100 out × $0.50 = $115 per 1M → $0.000115
    assert llm.cost_sgd("gpt-6-luna", 2000, 1500, 100) == pytest.approx(0.000115 * RATE)
    # astra: 1M uncached input × $8.00 = $8.00
    assert llm.cost_sgd("gpt-6.2-astra", 1_000_000, 0, 0) == pytest.approx(8.00 * RATE)


def test_every_configured_model_has_a_price():
    cfg = llm.pipeline_config()
    for model in [*cfg["arms"].values(), cfg["judge"]]:
        assert set(llm.prices()["usd_per_1m_tokens"][model]) == {"input", "cached_input", "cache_write", "output"}


def test_first_try_parses():
    fake = FakeClient(reply(Intent(intent="pay", confidence=0.9)))
    res = llm.call("gpt-6-luna", "classify", "pay my bill", Intent, oai=fake)
    assert (res.parsed.intent, res.attempts, fake.calls) == ("pay", 1, 1)


def test_retry_after_unparsed_output_sums_both_attempts():
    fake = FakeClient(reply(None, 100, 0, 10), reply(Intent(intent="pay", confidence=0.9), 100, 80, 10))
    res = llm.call("gpt-6-luna", "classify", "pay my bill", Intent, oai=fake)
    assert res.parsed.intent == "pay"
    assert (res.attempts, res.tokens_in, res.tokens_cached, res.tokens_out) == (2, 200, 80, 20)
    # 120 uncached × 0.10 + 80 cached × 0.01 + 20 out × 0.50 = $22.8 per 1M
    assert res.sgd == pytest.approx(22.8e-6 * RATE)


def test_retry_after_parse_exception():
    fake = FakeClient(json.JSONDecodeError("bad", "{", 0), reply(Intent(intent="pay", confidence=0.9)))
    res = llm.call("gpt-6-luna", "classify", "pay my bill", Intent, oai=fake)
    assert (res.parsed.intent, res.attempts) == ("pay", 2)


def test_second_failure_is_scored_wrong_and_escalated():
    fake = FakeClient(reply(None), json.JSONDecodeError("bad", "{", 0))
    res = llm.call("gpt-6-luna", "classify", "pay my bill", Intent, oai=fake)
    assert (res.parsed, res.attempts, fake.calls) == (None, 2, 2)
    pred = res.parsed.intent if res.parsed else None
    row = llm.log_row(res, id=1, arm="small", split="dev", stage=1, pred=pred, gold="pay", confidence=0.0)
    assert score.accuracy([row["gold"]], [row["pred"]]) == 0.0
    assert score.escalate(row["pred"], row["confidence"], t=0.0)


def test_log_row_has_the_baseline_fields():
    res = llm.Result(parsed=None, attempts=1, tokens_in=10, tokens_out=2, latency_ms=12.34, sgd=1e-6)
    row = llm.log_row(res, id=7, arm="small", split="test", stage=1, pred="pay", gold="pay", confidence=0.8)
    baseline = {"id", "arm", "split", "stage", "pred", "gold", "latency_ms", "tokens_in", "tokens_out", "sgd",
                "confidence"}
    assert baseline <= row.keys()
