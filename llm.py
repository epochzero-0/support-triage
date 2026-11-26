"""One OpenAI client for every arm and the judge: structured output, one retry on a parse failure, cost in S$.

A call whose output fails to parse twice returns parsed=None; stage 1 scores that as a wrong answer and stage 2
escalates it (eval/score.py). Tokens, latency and cost cover both attempts, since both are paid for.
Transport errors (429, 5xx, timeouts) are retried inside the client (max_retries) and don't count as attempts.
"""

import json
import time
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import openai
import pydantic
import yaml

CONFIG = Path(__file__).parent / "config"
PARSE_ERRORS = (pydantic.ValidationError, json.JSONDecodeError, openai.LengthFinishReasonError,
                openai.ContentFilterFinishReasonError)


@cache
def prices() -> dict:
    return yaml.safe_load((CONFIG / "prices.yaml").read_text(encoding="utf-8"))


@cache
def pipeline_config() -> dict:
    return yaml.safe_load((CONFIG / "pipeline.yaml").read_text(encoding="utf-8"))


@cache
def client() -> openai.OpenAI:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).parent / ".env")
    return openai.OpenAI(max_retries=3, timeout=60)


def cost_sgd(model: str, tokens_in: int, tokens_cached: int, tokens_out: int) -> float:
    """tokens_in includes the cached tokens, as OpenAI reports it; reasoning tokens are inside tokens_out."""
    p = prices()["usd_per_1m_tokens"][model]
    usd = ((tokens_in - tokens_cached) * p["input"] + tokens_cached * p["cached_input"]
           + tokens_out * p["output"]) / 1e6
    return usd * prices()["usd_to_sgd"]["rate"]


@dataclass
class Result:
    parsed: pydantic.BaseModel | None
    attempts: int
    tokens_in: int = 0
    tokens_cached: int = 0
    tokens_out: int = 0
    latency_ms: float = 0.0
    sgd: float = 0.0


def call(model: str, instructions: str, message: str, schema: type[pydantic.BaseModel],
         oai: openai.OpenAI | None = None, **kwargs) -> Result:
    """Ask `model` for a `schema` object. The fixed `instructions` go first so they're a cacheable prefix."""
    oai = oai or client()
    res = Result(parsed=None, attempts=0)
    for _ in range(2):
        res.attempts += 1
        start = time.perf_counter()
        try:
            resp = oai.responses.parse(model=model, instructions=instructions, input=message, text_format=schema,
                                       **kwargs)
        except PARSE_ERRORS:
            res.latency_ms += (time.perf_counter() - start) * 1000
            continue  # no usage comes back with a raised parse error, so this attempt's tokens go unlogged
        res.latency_ms += (time.perf_counter() - start) * 1000
        u = resp.usage
        cached = u.input_tokens_details.cached_tokens if u.input_tokens_details else 0
        res.tokens_in += u.input_tokens
        res.tokens_cached += cached
        res.tokens_out += u.output_tokens
        res.sgd += cost_sgd(model, u.input_tokens, cached, u.output_tokens)
        if resp.output_parsed is not None:
            res.parsed = resp.output_parsed
            break
    return res


def log_row(res: Result, *, id, arm: str, split: str, stage: int, pred, gold, **extra) -> dict:
    """One runs/*.jsonl row, the same fields baseline.py writes plus tokens_cached and attempts. A batch call has
    latency None and adds sgd_billed, its cost at the batch rate."""
    billed = {"sgd_billed": round(res.billed, 8)} if hasattr(res, "billed") else {}
    return {"id": id, "arm": arm, "split": split, "stage": stage, "pred": pred, "gold": gold,
            "latency_ms": None if res.latency_ms is None else round(res.latency_ms, 1), "tokens_in": res.tokens_in,
            "tokens_cached": res.tokens_cached, "tokens_out": res.tokens_out, "sgd": round(res.sgd, 8),
            "attempts": res.attempts, **billed, **extra}
