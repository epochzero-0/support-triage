"""Score stage 3 replies 1 to 5 against eval/rubric.md with the judge model from config/pipeline.yaml.

python -m eval.judge    judge the 30 reference-scored replies in eval/hand_scores.csv into runs/judge-reference.jsonl
python -m eval.judge --run small-test    judge every reply in runs/small-test.jsonl into runs/judge-small-test.jsonl

The judge sees the customer message (masked by pii.mask, as the pipeline saw it), the KB entries the reply was written from, and the reply. Calls run on parallel
workers; BUILD.md sets no latency rule for the judge. The log is rewritten on every run, so after a rubric rewrite it
holds the re-judged scores only, each row tagged with the rubric's hash.
"""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import pydantic

import llm
import pii

ROOT = Path(__file__).parent.parent
RUBRIC = ROOT / "eval" / "rubric.md"
REFERENCE = ROOT / "eval" / "hand_scores.csv"
LOG = ROOT / "runs" / "judge-reference.jsonl"
KB = ROOT / "kb"

PREAMBLE = """You grade one customer-support reply written by a telecom operator's bot. Apply the rubric below exactly.
Check every fact in the reply against the knowledge base entries before you score. Give a short reason naming the
fact, question or next step that decided the score, then the score.

"""


class Verdict(pydantic.BaseModel):
    reason: str
    score: Literal[1, 2, 3, 4, 5]


def instructions() -> str:
    return PREAMBLE + RUBRIC.read_text(encoding="utf-8")


def rubric_hash() -> str:
    return hashlib.sha256(RUBRIC.read_bytes()).hexdigest()[:12]


def judge_input(message: str, entries: list[str], reply: str) -> str:
    kb = "\n\n".join(f"<entry name=\"{e}\">\n{(KB / e).read_text(encoding='utf-8').strip()}\n</entry>" for e in entries)
    return f"Knowledge base entries:\n\n{kb}\n\nCustomer message:\n{pii.mask(message)}\n\nReply:\n{reply}"


def judge(message: str, entries: list[str], reply: str, oai=None) -> llm.Result:
    model = llm.pipeline_config()["judge"]
    return llm.call(model, instructions(), judge_input(message, entries, reply), Verdict, oai=oai,
                    prompt_cache_key="judge")


def reference_rows() -> list[dict]:
    with REFERENCE.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    bad = [r["id"] for r in rows if r["score"] not in {"1", "2", "3", "4", "5"}]
    assert len(rows) == 30 and not bad, f"{len(rows)} rows; no 1 to 5 score on {bad}"
    return rows


def judge_reference(workers: int) -> list[dict]:
    rows = reference_rows()
    sha = rubric_hash()

    def one(r: dict) -> dict:
        res = judge(r["message"], r["kb"].split("; "), r["reply"])
        v = res.parsed
        return llm.log_row(res, id=int(r["id"]), arm="judge", split="reference", stage=3,
                           pred=v.score if v else None, gold=int(r["score"]), reason=v.reason if v else None,
                           rubric=sha)

    with ThreadPoolExecutor(workers) as pool:
        out = list(pool.map(one, rows))
    LOG.write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out), encoding="utf-8", newline="\n")
    return out


def judge_run(run: str) -> list[dict]:
    """Judge every reply in runs/<run>.jsonl through the Batch API into runs/judge-<run>.jsonl (arm "judge", split
    the run's name). Escalated messages and replies that failed to parse have no reply, so they get no row."""
    import batch
    from data import DATA, read_jsonl

    log = [json.loads(l) for l in (ROOT / "runs" / f"{run}.jsonl").read_text(encoding="utf-8").splitlines()]
    replies = [r for r in log if r["stage"] == 3 and r["pred"] is not None]
    split = replies[0]["split"]
    text = {r["id"]: r["text"] for r in read_jsonl(DATA / f"{split}.jsonl")}
    model, inst, sha = llm.pipeline_config()["judge"], instructions(), rubric_hash()
    res = batch.run(f"judge-{run}", {str(r["id"]): (model, inst, judge_input(text[r["id"]], r["kb"], r["pred"]),
                                                    Verdict, {"prompt_cache_key": "judge"}) for r in replies})
    out = []
    for r in replies:
        v = res[str(r["id"])]
        out.append(llm.log_row(v, id=r["id"], arm="judge", split=run, stage=3,
                               pred=v.parsed.score if v.parsed else None, gold=None,
                               reason=v.parsed.reason if v.parsed else None, rubric=sha))
    path = ROOT / "runs" / f"judge-{run}.jsonl"
    path.write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out), encoding="utf-8", newline="\n")
    scores = [o["pred"] for o in out]
    print(f"{run}: {len(out)} replies, {sum(s is not None and s >= 4 for s in scores)} scored 4+, "
          f"{scores.count(None)} unparsed, S${sum(o['sgd_billed'] for o in out):.4f} billed")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--run", help="judge runs/<run>.jsonl's replies through the Batch API, e.g. small-test")
    a = ap.parse_args()
    if a.run:
        judge_run(a.run)
        return
    out = judge_reference(a.workers)
    from eval import score

    pairs = [(o["pred"], o["gold"]) for o in out]
    exact, within = score.agreement([p for p, _ in pairs], [g for _, g in pairs])
    print(f"{within}/{len(out)} within one, {exact}/{len(out)} exact, "
          f"{sum(o['pred'] is None for o in out)} unparsed, S${sum(o['sgd'] for o in out):.4f}")
    for o in out:
        if o["pred"] != o["gold"]:
            print(f"{o['id']}: judge {o['pred']}, reference {o['gold']}: {o['reason']}")


if __name__ == "__main__":
    main()
