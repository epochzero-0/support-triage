"""The three stages on one OpenAI model, one Langfuse trace per message.

python pipeline.py --split dev            run every dev message, append to runs/<arm>-dev.jsonl (resumes)
python pipeline.py --split dev --one      run the first dev message (or --id N) only and print its trace URL
python pipeline.py --split dev --pick-t   pick t from runs/<arm>-dev.jsonl, print it with its recall
python pipeline.py --split test --arm flagship --batch   the same stages through the Batch API, half price, no latency
python pipeline.py --split test --arm mid --tag fix      the mid model, logged as arm mid-fix to runs/mid-fix-test.jsonl

pii.mask runs on every message before it reaches a model or Langfuse. Stage 1 classifies into the 26 intents. Stage 2 escalates a policy intent, a parse failure or a confidence below t.
Stage 3 writes a reply from the KB entries kb/intent_map.json gives for the predicted intent. Every message gets one
row per stage; an escalated message's stage 3 row has reply None and zero tokens. t comes from config/pipeline.yaml
(0 if unset), so a dev run made before t is picked writes replies for every non-policy message.
"""

import argparse
import json
import os
import random
from collections import defaultdict
from functools import cache
from pathlib import Path
from typing import Literal

import pydantic
import yaml

import llm
import pii
from data import DATA, SEED, read_jsonl
from eval import score

ROOT = Path(__file__).parent
PROMPTS = ROOT / "config" / "prompts"
KB = ROOT / "kb"
RUNS = ROOT / "runs"

INTENT_LINES = yaml.safe_load((PROMPTS / "intents.yaml").read_text(encoding="utf-8"))
INTENTS = tuple(sorted(INTENT_LINES))


class Classification(pydantic.BaseModel):
    intent: Literal[INTENTS]  # type: ignore[valid-type]
    confidence: float


class Reply(pydantic.BaseModel):
    reply: str


@cache
def classify_instructions() -> str:
    """Every intent with its line and two train examples, picked by a seeded shuffle. Fixed per run: a cached prefix."""
    by_intent = defaultdict(list)
    for r in read_jsonl(DATA / "train.jsonl"):
        by_intent[r["intent"]].append(r["text"])
    rng = random.Random(SEED)
    blocks = []
    for intent in INTENTS:
        a, b = rng.sample(sorted(by_intent[intent]), 2)
        blocks.append(f"{intent}: {INTENT_LINES[intent]}\n  - {a}\n  - {b}")
    return (PROMPTS / "classify.md").read_text(encoding="utf-8").format(intents="\n".join(blocks))


@cache
def reply_instructions() -> str:
    return (PROMPTS / "reply.md").read_text(encoding="utf-8")


@cache
def intent_map() -> dict[str, list[str]]:
    return json.loads((KB / "intent_map.json").read_text(encoding="utf-8"))


def retrieve(intent: str) -> list[str]:
    return intent_map()[intent]


def reply_input(message: str, entries: list[str]) -> str:
    kb = "\n\n".join(f"<entry name=\"{e}\">\n{(KB / e).read_text(encoding='utf-8').strip()}\n</entry>" for e in entries)
    return f"Knowledge base entries:\n\n{kb}\n\nCustomer message:\n{message}"


def threshold() -> float:
    return llm.pipeline_config().get("threshold", {}).get("t", 0.0)


def usd(sgd: float) -> float:
    return sgd / llm.prices()["usd_to_sgd"]["rate"]


def trace_usage(gen, res: llm.Result) -> None:
    """Tokens and cost on a Langfuse generation. Langfuse shows cost in US$; the run log keeps S$."""
    gen.update(usage_details={"input": res.tokens_in - res.tokens_cached, "input_cached_tokens": res.tokens_cached,
                              "output": res.tokens_out},
               cost_details={"total": usd(res.sgd)},
               metadata={"attempts": res.attempts, "latency_ms": round(res.latency_ms), "sgd": res.sgd})


def triage(row: dict, arm: str, split: str, t: float, lf, name: str | None = None) -> list[dict]:
    """One message through the three stages. Returns its three run-log rows, labelled `name` (default the arm)."""
    from langfuse import propagate_attributes

    model, name = llm.pipeline_config()["arms"][arm], name or arm
    ids = dict(id=row["id"], arm=name, split=split)
    text = pii.mask(row["text"])
    with lf.start_as_current_observation(name="triage", input=text) as root, \
            propagate_attributes(trace_name="triage", session_id=f"{name}-{split}", tags=[name, split],
                                 metadata={"id": str(row["id"]), "gold": row["intent"]}):
        with lf.start_as_current_observation(name="stage1-classify", as_type="generation", model=model,
                                             input=text) as gen:
            r1 = llm.call(model, classify_instructions(), text, Classification, breakpoint=True,
                          prompt_cache_key="stage1")
            pred = r1.parsed.intent if r1.parsed else None
            conf = r1.parsed.confidence if r1.parsed else 0.0
            gen.update(output={"intent": pred, "confidence": conf})
            trace_usage(gen, r1)

        with lf.start_as_current_observation(name="stage2-escalate", input={"intent": pred, "confidence": conf,
                                                                           "t": t}) as span:
            esc = score.escalate(pred, conf, t)
            span.update(output={"escalated": esc})

        entries = [] if esc else retrieve(pred)
        with lf.start_as_current_observation(name="stage3-reply", as_type="generation", model=model,
                                             input={"kb": entries} if entries else None) as gen:
            if esc:
                r3, reply = llm.Result(parsed=None, attempts=0), None
                gen.update(output="escalated, no reply")
            else:
                r3 = llm.call(model, reply_instructions(), reply_input(text, entries), Reply)
                reply = r3.parsed.reply if r3.parsed else None
                gen.update(output=reply)
                trace_usage(gen, r3)
        root.update(output={"intent": pred, "escalated": esc, "reply": reply})
        row["trace_id"] = lf.get_current_trace_id()

    return [
        llm.log_row(r1, **ids, stage=1, pred=pred, gold=row["intent"], confidence=conf),
        {**llm.log_row(llm.Result(parsed=None, attempts=0), **ids, stage=2, pred=esc,
                       gold=row["intent"] in score.POLICY), "t": t},
        llm.log_row(r3, **ids, stage=3, pred=reply, gold=None, kb=entries),
    ]


def run(split: str, arm: str, one: bool, id: int | None = None, name: str | None = None) -> None:
    from langfuse import get_client

    llm.client()  # loads .env, which holds the Langfuse keys too
    lf = get_client()
    rows = read_jsonl(DATA / f"{split}.jsonl")
    out = RUNS / f"{name or arm}-{split}.jsonl"
    done = {json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines()} if out.exists() else set()
    todo = [next(r for r in rows if id in (None, r["id"]))] if one else [r for r in rows if r["id"] not in done]
    t = threshold()
    RUNS.mkdir(exist_ok=True)
    with open(os.devnull if one else out, "a", encoding="utf-8", newline="\n") as f:  # --one logs nothing
        for i, r in enumerate(todo, 1):
            log = triage(r, arm, split, t, lf, name)
            if not one:
                f.writelines(json.dumps(x) + "\n" for x in log)
                f.flush()
            s1 = log[0]
            print(f"{i:3}/{len(todo)} {r['id']:>6} {s1['pred']} ({s1['confidence']:.2f}) gold {r['intent']}  "
                  f"cached {s1['tokens_cached']}/{s1['tokens_in']}  S${sum(x['sgd'] for x in log):.5f}", flush=True)
            if one:
                print(json.dumps(log, indent=1))
                print(lf.get_trace_url(trace_id=r["trace_id"]))
    lf.flush()


def run_batch(split: str, arm: str, name: str | None = None) -> None:
    """The three stages through the Batch API: stage 1 for every message, then stage 3 for those not escalated.
    Same rows as run(), with latency None and sgd_billed added; no Langfuse traces. Writes the whole log at the end."""
    import batch

    model, t, arm = llm.pipeline_config()["arms"][arm], threshold(), name or arm
    out = RUNS / f"{arm}-{split}.jsonl"
    assert not out.exists(), f"{out} exists; a batch run writes the whole log at once"
    rows = [{**r, "text": pii.mask(r["text"])} for r in read_jsonl(DATA / f"{split}.jsonl")]
    r1 = batch.run(f"{arm}-{split}-s1", {str(r["id"]): (model, classify_instructions(), r["text"], Classification,
                                                       {"breakpoint": True, "prompt_cache_key": "stage1"})
                                     for r in rows})
    pred = {k: (v.parsed.intent, v.parsed.confidence) if v.parsed else (None, 0.0) for k, v in r1.items()}
    esc = {k: score.escalate(p, c, t) for k, (p, c) in pred.items()}
    r3 = batch.run(f"{arm}-{split}-s3", {str(r["id"]): (model, reply_instructions(),
                                                       reply_input(r["text"], retrieve(pred[str(r["id"])][0])),
                                                       Reply, {}) for r in rows if not esc[str(r["id"])]})
    log = []
    for r in rows:
        k, ids = str(r["id"]), dict(id=r["id"], arm=arm, split=split)
        p, c = pred[k]
        log.append(llm.log_row(r1[k], **ids, stage=1, pred=p, gold=r["intent"], confidence=c))
        log.append({**llm.log_row(llm.Result(parsed=None, attempts=0), **ids, stage=2, pred=esc[k],
                                  gold=r["intent"] in score.POLICY), "t": t})
        if esc[k]:
            log.append(llm.log_row(llm.Result(parsed=None, attempts=0), **ids, stage=3, pred=None, gold=None, kb=[]))
        else:
            res = r3[k]
            log.append(llm.log_row(res, **ids, stage=3, pred=res.parsed.reply if res.parsed else None, gold=None,
                                   kb=retrieve(p)))
    out.write_text("".join(json.dumps(x) + "\n" for x in log), encoding="utf-8", newline="\n")
    print(f"{len(rows)} messages, {sum(esc.values())} escalated, S${sum(x['sgd'] for x in log):.4f} standard, "
          f"S${sum(x.get('sgd_billed', 0) for x in log):.4f} billed")


def pick_t(split: str, arm: str) -> None:
    log = [json.loads(l) for l in (RUNS / f"{arm}-{split}.jsonl").read_text(encoding="utf-8").splitlines()]
    s1 = [x for x in log if x["stage"] == 1]
    gold, pred, conf = [x["gold"] for x in s1], [x["pred"] for x in s1], [x["confidence"] for x in s1]
    t = score.pick_threshold(gold, pred, conf)
    esc = [score.escalate(p, c, t) for p, c in zip(pred, conf)]
    p, r = score.escalation_pr(gold, esc)
    print(f"{len(s1)} messages, stages {sorted({x['stage'] for x in log})}, rows {len(log)}")
    print(f"intent acc {score.accuracy(gold, pred):.4f}  macro-F1 {score.macro_f1(gold, pred):.4f}  "
          f"trio {score.trio_accuracy(gold, pred):.4f}  parse failures {pred.count(None)}")
    print(f"t = {t:.2f}  escalation recall {r:.4f}  precision {p:.4f}  escalated share {score.share(esc):.4f}")
    print(f"S$ {sum(x['sgd'] for x in log):.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test", "hard"], required=True)
    ap.add_argument("--arm", choices=["small", "mid", "flagship"], default="small")
    ap.add_argument("--one", action="store_true")
    ap.add_argument("--id", type=int, help="with --one: the message to run, instead of the first")
    ap.add_argument("--pick-t", action="store_true")
    ap.add_argument("--batch", action="store_true", help="run through the Batch API at half price; no latency")
    ap.add_argument("--tag", help="label the run <arm>-<tag> in its rows and log name, e.g. fix -> runs/mid-fix-test.jsonl")
    a = ap.parse_args()
    name = f"{a.arm}-{a.tag}" if a.tag else None
    if a.pick_t:
        pick_t(a.split, name or a.arm)
    elif a.batch:
        run_batch(a.split, a.arm, name)
    else:
        run(a.split, a.arm, a.one, a.id, name)


if __name__ == "__main__":
    main()
