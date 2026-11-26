"""Run many llm.call-shaped requests through the OpenAI Batch API at half price, for runs where latency isn't measured.

Each request is (custom_id, model, instructions, input, schema). A request whose output fails to parse, or that
errors, goes into one more batch, as llm.call retries once. The batch id is saved to runs/batch-<name>.id before
waiting, so an interrupted wait resumes on the same batch instead of paying twice.
"""

import io
import json
import time
from pathlib import Path

import pydantic
from openai.lib._parsing._responses import type_to_text_format_param

import llm

RUNS = Path(__file__).parent / "runs"
POLL_S = 60


def body(model: str, instructions: str, message: str, schema: type[pydantic.BaseModel], **kwargs) -> dict:
    return {"model": model, "instructions": instructions, "input": message,
            "text": {"format": type_to_text_format_param(schema)}, **kwargs}


def output_text(resp: dict) -> str | None:
    for item in resp.get("output", []):
        if item.get("type") == "message":
            for c in item.get("content", []):
                if c.get("type") == "output_text":
                    return c["text"]
    return None


def parse(resp: dict, schema: type[pydantic.BaseModel]) -> pydantic.BaseModel | None:
    text = output_text(resp)
    try:
        return schema.model_validate_json(text) if text is not None else None
    except pydantic.ValidationError:
        return None


def submit(name: str, bodies: dict[str, dict], oai) -> str:
    id_file = RUNS / f"batch-{name}.id"
    if id_file.exists():
        return id_file.read_text().strip()
    lines = "".join(json.dumps({"custom_id": cid, "method": "POST", "url": "/v1/responses", "body": b}) + "\n"
                    for cid, b in bodies.items())
    f = oai.files.create(file=(f"{name}.jsonl", io.BytesIO(lines.encode("utf-8"))), purpose="batch")
    b = oai.batches.create(input_file_id=f.id, endpoint="/v1/responses", completion_window="24h")
    id_file.write_text(b.id)
    return b.id


def wait(batch_id: str, oai):
    while True:
        b = oai.batches.retrieve(batch_id)
        c = b.request_counts
        print(f"{batch_id} {b.status} {c.completed if c else 0}/{c.total if c else 0}", flush=True)
        if b.status in ("completed", "failed", "expired", "cancelled"):
            return b
        time.sleep(POLL_S)


def results(b, oai) -> dict[str, dict]:
    """custom_id -> response body; requests that errored are left out."""
    if not b.output_file_id:
        return {}
    out = {}
    for line in oai.files.content(b.output_file_id).text.splitlines():
        r = json.loads(line)
        if r.get("response") and r["response"]["status_code"] == 200:
            out[r["custom_id"]] = r["response"]["body"]
    return out


def run(name: str, requests: dict[str, tuple], oai=None) -> dict[str, llm.Result]:
    """requests: custom_id -> (model, instructions, input, schema, kwargs). Returns custom_id -> Result with sgd at
    standard rates and `billed` (S$ at the batch rate) set as an attribute."""
    oai = oai or llm.client()
    factor = llm.prices()["batch_factor"]
    res = {cid: llm.Result(parsed=None, attempts=0) for cid in requests}
    todo = list(requests)
    for attempt in (1, 2):
        if not todo:
            break
        bodies = {cid: body(*requests[cid][:4], **requests[cid][4]) for cid in todo}
        b = wait(submit(f"{name}-{attempt}", bodies, oai), oai)
        got = results(b, oai)
        for cid in todo:
            r = res[cid]
            r.attempts += 1
            resp = got.get(cid)
            if resp is None:
                continue
            u = resp["usage"]
            cached = (u.get("input_tokens_details") or {}).get("cached_tokens", 0)
            r.tokens_in += u["input_tokens"]
            r.tokens_cached += cached
            r.tokens_out += u["output_tokens"]
            r.sgd += llm.cost_sgd(requests[cid][0], u["input_tokens"], cached, u["output_tokens"])
            r.parsed = parse(resp, requests[cid][3])
        todo = [cid for cid in todo if res[cid].parsed is None]
    for r in res.values():
        r.latency_ms = None
        r.billed = r.sgd * factor
    return res
