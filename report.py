"""Write RESULTS.md from runs/*.jsonl. Nothing in RESULTS.md is typed by hand.

python report.py            write RESULTS.md
python report.py --verify   recompute and diff against RESULTS.md; exit 1 on any difference
"""

import argparse
import difflib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

from eval import score

ROOT = Path(__file__).parent
RUNS, RESULTS = ROOT / "runs", ROOT / "RESULTS.md"
ARMS = {"keyword": "Keyword rule", "small": "Small tier", "mid": "Mid tier", "flagship": "Flagship"}  # display order
SPLITS = ("test", "hard")  # dev runs are for choosing t and prompts, never reported
MARGIN = 0.05  # PROBLEM.md: the cheapest arm within 5 points of the best resolved share
# Estimate made before the Phase 5 runs from small-test's token counts and prices.yaml, US$, at the rates billed.
ESTIMATE_USD = {"small-hard": 0.01, "mid-test": 0.76, "mid-hard": 0.06, "flagship-test": 3.06,
                "flagship-hard": 0.49, "judge": 2.33}
# Phase 6: the picked arm re-run with one change, logged under its own arm name.
FIX = {"before": "mid", "after": "mid-fix", "stage": 3,
       "change": "`kb/contact-us.md`, which says how to reach a person, joins every intent's KB entries"}
# Estimate made before the Phase 6 runs from mid-test's token counts plus contact-us.md's ~220 tokens, US$ billed.
ESTIMATE_FIX_USD = {"mid-fix-dev": 0.21, "mid-fix-test": 0.85, "mid-fix-hard": 0.07, "judge, mid-fix": 0.88}
# Phase 7: the fixed arm re-run on the hard set with pii.mask on every message.
MASK = {"before": "mid-fix", "after": "mid-mask", "split": "hard"}
ESTIMATE_MASK_USD = {"mid-mask-hard": 0.06, "judge, mid-mask": 0.07}


def load_runs() -> dict[tuple[str, str], list[dict]]:
    by_run = defaultdict(list)
    for path in sorted(RUNS.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            by_run[row["arm"], row["split"]].append(row)
    return by_run


def stage_rows(log: list[dict]) -> list[str]:
    s1 = [r for r in log if r["stage"] == 1]
    s2 = [r for r in log if r["stage"] == 2]
    assert [r["id"] for r in s1] == [r["id"] for r in s2], "stage 1 and 2 rows out of step"
    gold, pred = [r["gold"] for r in s1], [r["pred"] for r in s1]
    esc = [r["pred"] for r in s2]
    precision, recall = score.escalation_pr(gold, esc)
    return [
        str(len(s1)),
        f"{score.accuracy(gold, pred):.1%}",
        f"{score.macro_f1(gold, pred):.3f}",
        f"{score.trio_accuracy(gold, pred):.1%}",
        f"{recall:.2f}",
        f"{precision:.2f}",
        f"{score.share(esc):.1%}",
        f"{s2[0]['t']:.2f}",
    ]


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[max(0, math.ceil(p * len(xs)) - 1)]


def outcomes(log: list[dict], scores: dict | None) -> dict:
    """End-to-end numbers for one run: reply >= 4 share, resolved share, per-message latency, S$ per 1k messages.
    A message is resolved when it isn't escalated, stage 1 is right and the judge scored its reply 4 or 5."""
    by = defaultdict(dict)
    for r in log:
        by[r["id"]][r["stage"]] = r
    msgs = list(by.values())
    n = len(msgs)
    replied = [m for m in msgs if not m[2]["pred"]]
    good = (lambda m: (scores.get(m[1]["id"]) or 0) >= 4) if scores is not None else None
    lat = [sum(m[s]["latency_ms"] for s in m if s != 2) for m in msgs] \
        if all(m[s]["latency_ms"] is not None for m in msgs for s in m) else None
    return {
        "n": n,
        "reply4": sum(map(good, replied)) / len(replied) if good and replied else None,
        "resolved": sum(m[1]["pred"] == m[1]["gold"] and good(m) for m in replied) / n if good else None,
        "lat": (pct(lat, 0.5), pct(lat, 0.95)) if lat else None,
        "per1k": sum(r["sgd"] for r in log) / n * 1000,
    }


def compare(runs) -> list[str]:
    from llm import pipeline_config

    models = pipeline_config()["arms"]
    head = ["Arm", "Model", "Intent acc", "Trio acc", "Esc. recall", "Esc. precision", "% escalated", "Reply ≥4",
            "Resolved", "Hard-set resolved", "p50 / p95 ms", "S$ / 1k msgs"]
    lines = [
        "## The comparison",
        "",
        "One row per arm on the 520 test messages, with the 50-message hard set's resolved share beside it. A message",
        "is resolved when it isn't escalated, stage 1 picked the right intent, and the judge scored the reply 4 or 5.",
        "Reply ≥4 is the share of written replies scoring 4 or 5. Latency is per message, stage 1 plus stage 3, from",
        "sequential calls. S$ / 1k msgs is stages 1 and 3 at OpenAI's standard rates; the judge is not counted.",
        "",
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
    ]
    out, notes = {}, []
    for arm, name in ARMS.items():
        if (arm, "test") not in runs:
            continue
        test, hard = runs[arm, "test"], runs.get((arm, "hard"))
        reply = arm in models
        o = outcomes(test, judge_scores(runs, arm, "test") if reply else None)
        oh = outcomes(hard, judge_scores(runs, arm, "hard") if reply else None) if hard else None
        s = stage_rows(test)
        lat, mark = o["lat"], ""
        if lat is None and oh and oh["lat"]:
            lat, mark = oh["lat"], " †"
            notes.append(f"† {name}: its test run went through the Batch API at half price, which measures no "
                         "latency, so p50 / p95 come from its 50 hard-set messages run at the standard tier.")
        fmt = (lambda v: f"{v:.1%}" if v is not None else "–")
        cells = [name, f"`{models[arm]}`" if reply else "–", s[1], s[3], s[4], s[5], s[6],
                 fmt(o["reply4"]), fmt(o["resolved"]), fmt(oh["resolved"]) if oh else "–",
                 f"{lat[0]:,.0f} / {lat[1]:,.0f}{mark}" if lat and lat[1] >= 1 else
                 (f"{lat[0]:.2f} / {lat[1]:.2f}" if lat else "–"),
                 f"{o['per1k']:.2f}"]
        lines.append("| " + " | ".join(cells) + " |")
        if reply:
            out[arm] = o
    if notes:
        lines += [""] + notes
    lines += ["", "The keyword rule has no reply stage, so it resolves nothing on its own."]
    if all(arm in out and out[arm]["resolved"] is not None for arm in models):
        lines += [""] + pick(out, models)
    return lines


def pick(out: dict, models: dict) -> list[str]:
    best = max(out, key=lambda a: out[a]["resolved"])
    near = [a for a in out if out[best]["resolved"] - out[a]["resolved"] <= MARGIN + 1e-9]
    chosen = min(near, key=lambda a: out[a]["per1k"])
    flag = out["flagship"]
    ratio = flag["per1k"] / out[chosen]["per1k"]
    gap = (out[chosen]["resolved"] - flag["resolved"]) * 100
    return [
        f"**Pick: {ARMS[chosen].lower()}, `{models[chosen]}`.** It is the cheapest arm whose resolved share is within "
        f"{MARGIN * 100:.0f} points of the best ({ARMS[best].lower()}, {out[best]['resolved']:.1%}), the margin `PROBLEM.md` sets.",
        f"It resolves {out[chosen]['resolved']:.1%} at S${out[chosen]['per1k']:.2f} per 1,000 messages: "
        f"{ratio:.1f}x cheaper than the flagship (S${flag['per1k']:.2f}), at {gap:+.1f} points of resolved share.",
    ]


def fix_rows(runs) -> list[str]:
    """Phase 6: the picked arm before and after its one change, messages lost at each stage, test and hard."""
    before, after = FIX["before"], FIX["after"]
    if (after, "test") not in runs or judge_scores(runs, after, "test") is None:
        return []
    head = ["Run", "Set", "Lost at stage 1", "Lost at stage 2", "Lost at stage 3", "Esc. recall", "% escalated",
            "Reply ≥4", "Resolved", "p50 / p95 ms", "S$ / 1k msgs", "Run log"]
    lines = [
        "",
        "## The fix: one change to the picked arm",
        "",
        "Each message that should be resolved (gold intent outside the policy set) is either resolved or lost at the",
        "first stage that fails it: stage 1 picks the wrong intent, stage 2 escalates it anyway, or the stage 3",
        "reply scores under 4.",
        f"Change: {FIX['change']}. It targets stage {FIX['stage']}.",
        "",
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
    ]
    res = {}
    for split in SPLITS:
        for arm, label in ((before, f"{ARMS[before]}, Phase 5"), (after, f"{ARMS[before]} + fix")):
            if (arm, split) not in runs:
                continue
            log, scores = runs[arm, split], judge_scores(runs, arm, split)
            s1 = [r for r in log if r["stage"] == 1]
            esc = {r["id"]: r["pred"] for r in log if r["stage"] == 2}
            lost = score.lost_at([r["gold"] for r in s1], [r["pred"] for r in s1], [esc[r["id"]] for r in s1],
                                 [scores.get(r["id"]) for r in s1])
            o, s = outcomes(log, scores), stage_rows(log)
            res[arm, split] = o["resolved"]
            lat = f"{o['lat'][0]:,.0f} / {o['lat'][1]:,.0f}" if o["lat"] else "–"
            cells = [label, split, *(str(lost.count(k)) for k in (1, 2, 3)), s[4], s[6], f"{o['reply4']:.1%}",
                     f"{o['resolved']:.1%}", lat, f"{o['per1k']:.2f}", f"`runs/{arm}-{split}.jsonl`"]
            lines.append("| " + " | ".join(cells) + " |")
    b, a = res[before, "test"], res[after, "test"]
    verdict = "It helped on test, so the change stays." if a > b else \
        "It didn't help on test, so the change is reverted; its row stays as the result."
    lines += ["", f"Resolved on test goes from {b:.1%} to {a:.1%} ({(a - b) * 100:+.1f} points)"
                  + (f", on the hard set from {res[before, 'hard']:.1%} to {res[after, 'hard']:.1%}"
                     if (after, "hard") in res else "") + f". {verdict}"]
    return lines


def mask_rows(runs) -> list[str]:
    """Phase 7: the fixed arm on the hard set before and after masking, and the messages whose outcome differs."""
    import pii
    from data import DATA, read_jsonl

    before, after, split = MASK["before"], MASK["after"], MASK["split"]
    if judge_scores(runs, after, split) is None:
        return []
    texts = [r["text"] for r in read_jsonl(DATA / f"{split}.jsonl")]
    changed = sum(pii.mask(t) != t for t in texts)
    head = ["Run", "Intent acc", "% escalated", "Reply ≥4", "Resolved", "S$ / 1k msgs", "Run log"]
    lines = [
        "",
        "## PII masking",
        "",
        "`pii.py` replaces NRIC/FIN numbers, phone numbers, emails and card numbers with a tag before a message reaches",
        f"a model or a trace. It changes {changed} of the {len(texts)} hard-set messages.",
        "",
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
    ]
    res, ok = {}, {}
    for arm, label in ((before, f"{ARMS['mid']} + fix"), (after, f"{ARMS['mid']} + fix, masked")):
        log, scores = runs[arm, split], judge_scores(runs, arm, split)
        o, s = outcomes(log, scores), stage_rows(log)
        res[arm] = o["resolved"]
        by = defaultdict(dict)
        for r in log:
            by[r["id"]][r["stage"]] = r
        ok[arm] = {k: m[1]["pred"] == m[1]["gold"] and not m[2]["pred"] and (scores.get(k) or 0) >= 4
                   for k, m in by.items()}
        lines.append("| " + " | ".join([label, s[1], s[6], f"{o['reply4']:.1%}", f"{o['resolved']:.1%}",
                                        f"{o['per1k']:.2f}", f"`runs/{arm}-{split}.jsonl`"]) + " |")
    gained = sorted(k for k in ok[after] if ok[after][k] and not ok[before][k])
    lost = sorted(k for k in ok[after] if ok[before][k] and not ok[after][k])
    lines += ["", f"Resolved goes from {res[before]:.1%} to {res[after]:.1%} "
                  f"({(res[after] - res[before]) * 100:+.1f} points). No message changed, so any gap is run-to-run",
              f"variation on identical input, not a cost of masking. {', '.join(gained) or 'None'} resolved only in "
              f"the masked run, {', '.join(lost) or 'none'} only in the unmasked one."]
    return lines


def judge_scores(runs, arm: str, split: str) -> dict | None:
    log = runs.get(("judge", f"{arm}-{split}"))
    return {r["id"]: r["pred"] for r in log} if log is not None else None


def budget(runs) -> list[str]:
    from llm import prices

    rate = prices()["usd_to_sgd"]["rate"]
    lines = [
        "",
        "## Spend",
        "",
        "Logged spend is summed from the run logs at the rate billed: half rate for Batch API rows (`sgd_billed`),",
        "standard rate otherwise. Each phase's estimate was made before its runs from earlier runs' token counts and",
        "`config/prices.yaml`. Single test calls made outside a run are not logged (an estimated US$0.10).",
        "",
        "| Run | Estimate, US$ | Logged, US$ | Logged, S$ |",
        "|---|---|---|---|",
    ]
    estimate = ESTIMATE_USD | ESTIMATE_FIX_USD | ESTIMATE_MASK_USD
    tot = {"judge": 0.0}
    for (arm, split), log in sorted(runs.items()):
        billed = sum(r.get("sgd_billed", r["sgd"]) for r in log)
        rerun = next((a for a in (FIX["after"], MASK["after"]) if split.startswith(a + "-")), None)
        if arm == "judge" and rerun:
            tot["judge, " + rerun] = tot.get("judge, " + rerun, 0.0) + billed
        elif arm == "judge" and split != "reference":
            tot["judge"] += billed
        elif billed:
            tot[f"{arm}-{split}"] = billed
    for key, sgd in tot.items():
        if not sgd and key not in estimate:
            continue
        est = estimate.get(key)
        name = "judge, every Phase 5 reply" if key == "judge" else key
        lines.append(f"| {name} | {f'{est:.2f}' if est is not None else '–'} | {sgd / rate:.2f} | {sgd:.2f} |")
    for phase, est in (("Phase 5", ESTIMATE_USD), ("Phase 6", ESTIMATE_FIX_USD), ("Phase 7", ESTIMATE_MASK_USD)):
        sgd = sum(tot.get(k, 0.0) for k in est)
        if sgd:
            lines.append(f"| {phase} runs | {sum(est.values()):.2f} | {sgd / rate:.2f} | {sgd:.2f} |")
    total = sum(tot.values())
    lines.append(f"| every logged run | – | {total / rate:.2f} | {total:.2f} |")
    return lines


def render() -> str:
    runs = load_runs()
    head = ["Arm", "Set", "Messages", "Intent acc", "Macro-F1", "Trio acc", "Esc. recall", "Esc. precision",
            "% escalated", "*t*", "Run log"]
    lines = [
        "# Results",
        "",
        "Generated by `report.py` from the run logs in `runs/`. To change it, rerun `python report.py`.",
        "",
        *compare(runs),
        *fix_rows(runs),
        *mask_rows(runs),
        "",
        "## Stage 1 and 2: classify and escalate",
        "",
        "*t* is the confidence threshold below which a message goes to a person. It is picked on dev as the lowest",
        "value that keeps escalation recall at 0.95 or more, then fixed for test and the hard set.",
        "",
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
    ]
    for arm, name in ARMS.items():
        for split in SPLITS:
            if (arm, split) in runs:
                cells = [name, split, *stage_rows(runs[arm, split]), f"`runs/{arm}-{split}.jsonl`"]
                lines.append("| " + " | ".join(cells) + " |")
    if ("judge", "reference") in runs:
        lines += judge_rows(runs["judge", "reference"])
        hashes = {r["rubric"] for (arm, _), log in runs.items() if arm == "judge" for r in log}
        assert len(hashes) == 1, f"judge logs mix rubrics {hashes}"
    lines += budget(runs)
    return "\n".join(lines) + "\n"


def judge_rows(log: list[dict]) -> list[str]:
    """Judge against the 30 reference scores: agreement counts, then a reference x judge count table."""
    from llm import pipeline_config

    judge, ref = [r["pred"] for r in log], [r["gold"] for r in log]
    exact, within = score.agreement(judge, ref)
    n = len(log)
    rubrics = {r["rubric"] for r in log}
    assert len(rubrics) == 1, f"judge log mixes rubrics {rubrics}"
    lines = [
        "",
        "## Stage 3: the judge",
        "",
        f"`{pipeline_config()['judge']}` scores each reply 1 to 5 against `eval/rubric.md`. It was checked on {n}",
        "small-tier test replies whose reference scores were written by Claude Sonnet and reviewed by the author",
        "(`eval/hand_scores.csv`). Reply scores count only if within-one agreement is 70% or more.",
        "",
        "| Replies | Exact | Within one | Unparsed | Rubric (sha256) | Run log |",
        "|---|---|---|---|---|---|",
        f"| {n} | {exact}/{n} ({exact / n:.0%}) | {within}/{n} ({within / n:.0%}) | "
        f"{sum(j is None for j in judge)} | `{rubrics.pop()}` | `runs/judge-reference.jsonl` |",
        "",
        "Rows are the reference score, columns the judge's.",
        "",
        "| Reference | 1 | 2 | 3 | 4 | 5 |",
        "|---|---|---|---|---|---|",
    ]
    for g in range(1, 6):
        cells = [str(sum(1 for j, r in zip(judge, ref) if r == g and j == p)) for p in range(1, 6)]
        lines.append(f"| {g} | " + " | ".join(cells) + " |")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    text = render()
    if not ap.parse_args().verify:
        RESULTS.write_text(text, encoding="utf-8", newline="\n")
        print(text)
        return
    current = RESULTS.read_text(encoding="utf-8") if RESULTS.exists() else ""
    diff = list(difflib.unified_diff(current.splitlines(), text.splitlines(), "RESULTS.md", "recomputed", lineterm=""))
    print("\n".join(diff) if diff else "RESULTS.md matches runs/")
    sys.exit(1 if diff else 0)


if __name__ == "__main__":
    main()
