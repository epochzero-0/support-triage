"""Type a message, see the three stages, the reply, latency and cost. Live calls on the mid tier; nothing is logged.

python demo.py                          prompt for messages until an empty line
python demo.py "bill wrong"             run one message
python demo.py --t 0.70 "excess data??" run with a confidence threshold above the shipped one (0.00)

The shipped t is 0.00 (config/pipeline.yaml): on dev the policy rule alone keeps escalation recall at 1.00, so no
message escalates on confidence. --t shows what the threshold does when it is set.
"""

import argparse
import itertools
import logging
import textwrap

import llm
import pipeline
from eval import score

WIDTH = 96


def show(text: str, arm: str, t: float, lf, n: int) -> None:
    s1, s2, s3 = pipeline.triage({"id": f"demo-{n}", "text": text, "intent": None}, arm, "demo", t, lf, name="demo")
    intent, conf, esc = s1["pred"], s1["confidence"], s2["pred"]
    if not esc:
        route = "answer"
    elif intent in score.POLICY:
        route = "ESCALATE  (policy: a person handles this intent)"
    elif intent is None:
        route = "ESCALATE  (stage 1 output did not parse)"
    else:
        route = f"ESCALATE  (confidence {conf:.2f} < t {t:.2f})"
    print(f"\nIN   {text}")
    print(f"1    intent  {intent}   conf {conf:.2f}")
    print(f"2    route   {route}")
    if esc:
        print("3    reply   none: handed to a person")
    else:
        lines = textwrap.wrap(s3["pred"] or "(reply did not parse)", WIDTH - 13)
        print("3    reply   " + "\n             ".join(lines))
        print(f"             from {', '.join(s3['kb'])}")
    ms = sum(r["latency_ms"] or 0 for r in (s1, s3))
    tin, tout = sum(r["tokens_in"] for r in (s1, s3)), sum(r["tokens_out"] for r in (s1, s3))
    print(f"     {ms:,.0f} ms  {tin:,} in / {tout:,} out tokens  S${s1['sgd'] + s3['sgd']:.5f}"
          f"  ({llm.pipeline_config()['arms'][arm]})\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("message", nargs="?", help="one message to run; without it, prompt until an empty line")
    ap.add_argument("--arm", choices=["small", "mid", "flagship"], default="mid")
    ap.add_argument("--t", type=float, default=None, help="confidence threshold (default: config/pipeline.yaml)")
    a = ap.parse_args()

    from langfuse import get_client

    logging.getLogger("langfuse").setLevel(logging.ERROR)  # a typed message has no gold intent; that warns
    llm.client()  # loads .env, which holds the Langfuse keys too
    lf = get_client()
    t = pipeline.threshold() if a.t is None else a.t
    try:
        if a.message:
            show(a.message, a.arm, t, lf, 1)
        else:
            for n in itertools.count(1):
                text = input("message> ").strip()
                if not text:
                    break
                show(text, a.arm, t, lf, n)
    finally:
        lf.flush()


if __name__ == "__main__":
    main()
