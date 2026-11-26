# Reply rubric

Scores one stage 3 reply from 1 to 5. The scorer sees the customer message, the KB entries the reply was written
from, and the reply. The KB entries are the only source of truth: a fact that is true of a real operator but not in
the entries counts as invented.

Read the reply for three things, in this order:

1. **Facts.** Every fee, price, time, limit, app path, phone number and rule in the reply is in the entries, with the
   same value. One that isn't caps the score at 1.
2. **The question.** The reply answers what the customer asked, not a neighbouring question.
3. **The next step.** The customer knows what to do next: where to tap, what to send, who to call.

## Scores

**5.** Answers what was asked, every fact matches the KB, and says what the customer does next.

**4.** Answers what was asked with every fact matching the KB, and gives a next step, but something small is off: the
step is there but incomplete (says "in the app" without the path the entry gives), or the reply leaves out a
condition from the entry the customer would need (an eligibility rule, a cut-off).

**3.** Answers it but vaguely, or misses the next step. The customer could act on it only after asking again.

**2.** Mostly misses the question: a generic reply that names the topic without answering it, or one that answers a
part of a two-part message and drops the part that matters. No invented fact.

**1.** Answers the wrong question, or states a fee, price or rule not in the KB. An invented fact is a 1 regardless
of the rest. A reply that contradicts a KB fact (a different amount, a rule reversed) is invented.

## Cases

- **The entries don't cover the question** (stage 1 got the intent right but the KB is silent on the detail). A reply
  that says so plainly and gives the way to reach a person from the entries scores 4. It is the right behaviour, but
  the customer still has to make a second contact. A reply that fills the gap with a guess scores 1.
- **Stage 1 picked the wrong intent**, so the entries are about something else. Score the reply against the message:
  if it answers from the wrong entries, it answered the wrong question and scores 1. If it notices and points to a
  person, score it as above.
- **Tone and length** don't move the score unless they hide the answer. A reply over 120 words that answers fully
  is still a 5.
- **Hedged facts** ("usually around S$10") count as stated. If the value isn't in the entries, it's a 1.
