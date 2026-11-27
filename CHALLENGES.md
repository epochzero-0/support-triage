# Challenges

Three things that went wrong while building this, taken from the commit history and the run logs in `runs/`.
Numbers without a source here are in [`RESULTS.md`](RESULTS.md).

## The flagship model cached nothing

**What went wrong.** Stage 1 sends the same 1,590-token list of intents and examples with every message, so from the
second call on it should come back from OpenAI's prompt cache at a tenth of the input price. On the small and mid
models it did. The flagship's 50 hard-set messages cost US$0.95 against a US$0.49 estimate, and its run log
(`runs/flagship-hard.jsonl`) shows 0 of 80,092 stage 1 input tokens cached.

**What I tried.** The usage numbers, not the bill, pointed at the cause. On `gpt-6.2-astra` the cache point sits at
the end of the request by default, and the end of the request is the customer's message, which changes on every
call, so nothing ever matched. I moved the fixed instructions into a developer message that ends in an explicit
cache breakpoint (commit `1752e67`). On a 5-request check batch, 1,583 of 1,596 tokens came back cached from the
second request on. The flagship's test run that followed cached 821,577 of 832,938 stage 1 tokens.

**What it cost.** The hard-set run had already been paid for uncached, and I didn't re-run it. Cache writes on that
model are billed at their own rate, so the cost code now tracks a fourth token type, and rows logged before the fix
price their writes at the plain input rate.

## The replies lost the messages, not the classifier

**What went wrong.** The picked model, the mid tier, resolved 79.4% of test messages. Counting where each lost message
dropped out (`score.lost_at`, commit `b91b73f`): 1 at stage 1 (wrong intent), 0 at stage 2, 46 at stage 3 (reply
scored under 4). In more than 30 of those 46, the knowledge base didn't cover the question. The reply then either
told the customer to "contact support" with no way to do it, which the judge scored 3, or invented a route such as
"ask for an agent in this chat", which it scored 1.

**What I tried.** The reply prompt already said to give a route to a person if the entries say how. The entries never
did: `kb/contact-us.md` (live chat, hotline 6100 1700) was mapped to only two intents. I weighed rewording the prompt
and adding example replies, and instead added `contact-us.md` to every intent's entries (commit `3ec87fa`), since the
rule was right and the fact was missing. Judging the dev set would have cost about US$0.40, so I checked it on dev
with a regex for replies that point to a person without saying how: 0 of 228, against 11.7% of the earlier test
replies.

**What it cost.** Resolved on test went from 79.4% to 87.7%, and on the hard set from 56.0% to 62.0%. Each reply
now carries about 260 more input tokens (573 to 832 on average in the test run logs), so the price went from S$1.85
to S$2.14 per 1,000 messages. The flagship and small tiers never got the fix, so the main comparison table still
compares the three tiers before it.

## US$10 for every API call in the project

**What went wrong.** The budget was US$10 of OpenAI credit for everything. The judge alone scores about 1,470 replies,
and the flagship's 520-message test run was estimated at US$3.06 on its own. At standard rates the comparison did not
fit.

**What I tried.** Two ways to make the judge cheaper. Its rubric is under the 1,024 tokens a prompt needs before
OpenAI caches it, so padding the rubric would have turned on caching. But the rubric had already been checked against
30 reference scores (30 of 30 within one point), and padding it would have changed the instructions that check
covered. I sent the judge and the flagship test run through the Batch API instead (commits `0a41163`, `a87b6e2`,
`72ee28a`), which is half price and returns within 24 hours.

**What it cost.** Batch calls report no latency, so the flagship's latency in `RESULTS.md` comes from its 50 hard-set
messages run at the standard tier and is marked with a dagger. Phase 5 spent US$6.47 against a US$6.71 estimate, and
the whole build logged US$8.85.
