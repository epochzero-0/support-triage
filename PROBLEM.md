# The problem

Written before any code or model run. Every number here has a source or is marked as an estimate.

## Who has it

Singapore's telcos, and IMDA, which regulates them. Every quarter IMDA publishes complaints per 10,000 subscribers
and the average hotline wait for each operator
([IMDA, telecom service providers consumer feedback, Apr to Jun 2026](https://www.imda.gov.sg/about-imda/research-and-statistics/telecom-service-providers-consumer-feedback/statistics-for-apr-jun-2026),
the latest quarter, page updated 4 Sep 2026).

In that quarter the average wait to reach an officer was 0.81 minutes for mobile and 1.5 minutes for broadband,
as labelled on IMDA's charts. Selected operators:

| Apr to Jun 2026 | Complaints per 10,000 subscribers (Apr / May / Jun) | Average hotline wait, min |
|---|---|---|
| Singtel mobile | 0.01 / 0.01 / 0.08 | 0.15 / 0.28 / 0.40 |
| M1 mobile | 0.30 / 0.40 / 0.40 | 1.60 / 1.10 / 1.90 |
| redONE mobile | 1.67 / 1.34 / 9.17 | no hotline or live chat |
| Singtel broadband | 0.10 / 0.16 / 0.19 | 0.34 / 0.25 / 0.45 |
| MyRepublic broadband | 5.32 / 5.23 / 3.57 | 4.61 / 5.00 / 4.09 |

IMDA counts a complaint as "any expression of dissatisfaction with a telecom service that requires follow-up by the
provider". The wait runs from the customer asking for an officer until one responds.

## What a contact costs

Gartner's 2019 poll of customer service leaders put live channels (phone, live chat, email) at US$8.01 per contact
and self-service (company websites and apps) at about US$0.10
([Gartner press release, 25 Sep 2019](https://www.gartner.com/en/newsroom/press-releases/2019-09-25-gartner-says-only-9--of-customers-report-solving-thei)).
These are US figures; I found no Singapore equivalent.

Gartner counts live chat as a live channel. A bot answering in the chat window is self-service, but a chat handed to
a person costs the live rate. On those figures, 1,000 messages answered by a person cost about US$8,010 and 1,000
answered by self-service about US$100 (estimate: Gartner's per-contact costs times 1,000).

The same release gives the risk on the other side: only 9% of customers say they resolved their issue completely
through self-service (no sample size is given for this figure). A bot reply that doesn't resolve the question sends
the customer back to a live channel, so the company pays for both.

## Which queries, and where misrouting hurts

The pipeline covers the 26 intents in Bitext's telco dataset: English text, one message, no account lookup. Billing
and plan questions are where a wrong guess costs most, because three intents read almost the same:

- `dispute_invoice`: the customer says a charge is wrong
- `check_excess_data_charges`: the customer wants to know why the bill is this high
- `report_problem`: something is broken

"Why is my bill S$38 more this month" could be any of the three. Answer a dispute with an explanation of excess data
billing and the customer contacts the telco again. That second contact is the cost a classifier
has to avoid, so accuracy on these three is reported on its own.

## The policy set

Three intents always go to a person, whatever the model's confidence:

- `human_agent`: the customer asked for a person. A bot that answers instead ignores the request.
- `get_compensation`: the customer wants money back for a failure. Whether they get it, and how much, is a decision
  the company makes case by case.
- `dispute_invoice`: the customer says a charge is wrong, so money is in question. A reply that defends the charge
  or quotes a fee invites a second contact and a complaint to the regulator, and only a person can issue the
  adjustment.

Any message whose classification confidence falls below a threshold *t* is handed over too. *t* is set on the dev
set and then fixed before the test run.

## What counts as success

- **Resolved share** is the headline. A message is resolved when it isn't handed over, its intent is right, and the
  LLM judge scores the reply 4 or 5 out of 5.
- **Escalation recall at least 0.95** on the test set: at most 1 in 20 messages that needed a person gets a bot
  reply. Missing one costs more than an extra handover.
- **S$ per 1,000 messages** for each model, from logged token counts and the provider's prices on the run date.
- **The pick:** the cheapest model whose resolved share is within 5 points of the best. On 520 test messages, a share
  near 50% has a standard error of about 2.2 points (95% interval about ±4.3), so a smaller gap can't be told apart
  from noise.
