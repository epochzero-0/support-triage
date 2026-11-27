# Deploying it

What running this pipeline would cost a Singapore telco each month, what it would save, and what changes before it
handles real customers. Measured numbers come from [`RESULTS.md`](RESULTS.md): the mid tier (`gpt-6.1-terra`) with
the Phase 6 fix, on the 520 test messages unless a row says otherwise. Every other number has a source or is marked
as an estimate.

## Cost per month

The volume is an estimate. I found no published count of text contacts per subscriber for a Singapore operator, so
both inputs are assumptions:

| Input | Value | Basis |
|---|---|---|
| Subscribers | 1,000,000 | assumed, a mid-sized operator |
| Text contacts (chat, app, email) per subscriber per year | 2.4 | assumed |
| Messages per month | 1,000,000 × 2.4 ÷ 12 = **200,000** | estimate |

At S$2.14 per 1,000 messages (`RESULTS.md`, mid tier + fix, test), stages 1 and 3 cost
200,000 ÷ 1,000 × S$2.14 = **S$428 a month** (estimate). That is OpenAI's standard rate. It leaves out the judge
sample below, tracing, hosting, and the staff who take escalated messages. Data residency adds 10% on newer
models (see Data), which would make it S$471 (estimate).

Each message takes 6,955 ms at the median and 9,004 ms at p95, stage 1 plus stage 3 (`RESULTS.md`). That is fine
in a chat window and too slow for anything a person waits on line for.

## Value per month

The test set resolves 87.7% of messages: not escalated, right intent, and a reply the judge scored 4 or 5. Each
resolved message is a contact a person didn't take. Gartner puts a live contact at US$8.01
([press release, 25 Sep 2019](https://www.gartner.com/en/newsroom/press-releases/2019-09-25-gartner-says-only-9--of-customers-report-solving-thei));
that is a US figure, and I found no Singapore one. The lower contact cost, US$2.00, is an assumption for a cheaper
offshore or chat-only desk. The 50-message hard set (written by hand: near-identical billing intents, two requests in
one message, angry customers who want a person without saying so) resolves 62.0%, so it stands in for messier real
traffic.

Value = resolved share × 200,000 × cost per contact, converted at US$1 = S$1.29089 (ExchangeRate-API, 26 Nov 2026,
as in `config/prices.yaml`). All of it is an estimate:

| Resolved share | Messages resolved a month | At US$8.01 a contact | At US$2.00 a contact |
|---|---|---|---|
| 87.7% (test) | 175,400 | S$1,813,641 | S$452,844 |
| 62.0% (hard set) | 124,000 | S$1,282,164 | S$320,141 |

The cheapest cell is still about 750 times the S$428 model bill. The figure to watch is the resolved share. Gartner's
release says only 9% of customers report resolving their issue completely through self-service, and the judge's 4 or
5 is not the customer's verdict. A reply that doesn't resolve the question sends the customer to a person anyway, and
the company pays for both. On test that happens to 0.8% of messages (87.7% resolved and 11.5% escalated leave 0.8%
answered badly); real traffic will be worse, and the pilot would have to measure by how much.

## Human fallback

Three intents always go to a person: `human_agent`, `get_compensation` and `dispute_invoice` (the policy set,
`PROBLEM.md`). The confidence threshold *t* is 0.00. It was picked on dev as the lowest value that keeps escalation
recall at 0.95 or more, and the policy rule alone already gets there, so in practice the threshold never fires.

| Set | Escalation recall | % escalated |
|---|---|---|
| Test | 1.00 | 11.5% |
| Hard set | 1.00 | 38.0% |

At 200,000 messages that is about 23,000 handovers a month on test-like traffic (estimate: 11.5% × 200,000). The
hard set's 38.0% shows how far the share rises on messier messages.

On handover the agent should see the masked message, the predicted intent and the confidence. All three are in each
message's Langfuse trace today (`stage1-classify` holds the intent and confidence). Pushing them into a ticket queue
is not built.

## Data

`pii.py` masks four kinds of personal data before a message reaches a model or a trace: NRIC/FIN numbers, Singapore
and international phone numbers, emails, and card numbers that pass the Luhn check. Each becomes a tag such as
`[NRIC]`. `pipeline.py` masks every message as its first step, in both the live and the Batch path, and the judge
masks its input too. Names, street addresses and account numbers are not masked.

Masking costs no accuracy on the hard set: resolved is 62.0% with and without it (`RESULTS.md`, "PII masking").
It changes none of the 50 hard-set messages, so the two runs saw identical input and the two messages that swapped
are run-to-run variation.

What leaves the operator's network:

- To OpenAI: the masked message, the instructions and two training examples per intent (stage 1), and the KB entries
  for the predicted intent (stage 3).
- To Langfuse Cloud, EU region: the masked message, the predicted intent and confidence, the reply, token counts and
  cost. Langfuse is open source and can be self-hosted inside the operator's network instead.

The unmasked message never leaves.

OpenAI's API terms, from its [data controls guide](https://developers.openai.com/api/docs/guides/your-data) (read
27 Nov 2026): API data is not used to train its models unless the customer opts in, and abuse-monitoring logs are kept
for up to 30 days by default. Zero Data Retention keeps customer content out of those logs. It needs OpenAI's prior
approval, and some endpoints are not eligible, including `/v1/batches`, which this project's judge runs through.

OpenAI's [data residency guide](https://developers.openai.com/api/docs/guides/data-residency) (read 27 Nov 2026)
sets the region per API project, at creation, and the region can't be changed afterwards. Eligible organisations
apply through sales. Singapore (`sg.api.openai.com`) offers storage at rest in Singapore but not regional
processing, and in that case the guide says OpenAI "may also process and temporarily store Customer Content outside
of the Region". The regions with in-region processing nearest Singapore are Japan, Australia and India. Residency
endpoints are charged a 10% uplift on models released on or after 5 March 2026.

A buyer bound by PDPA that needs data processed in Singapore has two options. One is storage-only residency in
Singapore with inference elsewhere, under its own transfer assessment. The other is an open model it hosts itself,
which this project did not measure.

## Running it

Every message is one Langfuse trace, `triage`, with a span per stage, its latency, tokens and cost.

What to alert on, not built:

- Escalation share drifting. The baseline is 11.5% on test. A weekly share well above it means the traffic has
  moved towards the policy intents or away from what the classifier saw in training. The hard set's 38.0% is what
  messier traffic looks like.
- Judge score dropping. Each week the judge scores a sample of replies; on test, 99.3% score 4 or more. A falling
  share usually means a KB entry has gone stale (a fee changed, a plan was withdrawn). Judging 200 replies a week
  costs about US$0.40 at Batch rates (estimate, from the 32 masked hard-set replies judged for US$0.06).

Adding an intent:

1. Add its one-line description to `config/prompts/intents.yaml`.
2. Write its KB entry in `kb/` and map it in `kb/intent_map.json`.
3. Label enough messages to supply the two stage 1 examples and a test slice for it.
4. If a person must always handle it, add it to `POLICY` in `eval/score.py`.
5. Re-run dev to re-pick *t*, then test, and check escalation recall stays at 0.95 or more.

## Not built

- Multi-turn conversation needs the earlier turns passed to stages 1 and 3, and a test set of whole conversations
  scored on whether the last turn resolves.
- Account lookups ("why is my bill S$38 more") need a tool call into the operator's billing system, customer
  authentication, and masking for far more personal data.
- Chinese, Malay and Tamil each need a test set, a translated KB and a fresh run of the comparison; the model ranking
  may differ by language.
