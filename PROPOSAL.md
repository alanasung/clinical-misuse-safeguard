# Next steps

Round 2 changed the question. Round 1 suggested that a cheap probe ranks misuse well and only loses its threshold on unfamiliar text. With the generator leak removed, ranking itself is the weak part: no threshold rule reaches the bar, including one that has seen the new wrapper. The next question is what a cheap safeguard needs in order to tell a request from its honest neighbour.

## 1. Requests I did not write

Nine frames per category from one author is the main limit on everything here. More slot fills of the same kind would not help much, since the learning curve is nearly flat from 4 to 6 training frames.

- Generate several hundred distinct requests per category from the constitution with a stronger model, and keep the surface-only check (AUROC below 0.6) as a gate on the result.
- Have a clinician label 100 permitted and 100 restricted items blind. Drop any item where the label is not clear to them.
- Decision: if a probe trained on these still has within-family AUROC below 0.9 on held-out wrappers, stop working on probes of models this small.

## 2. A model that reads the request in context

- Compare the probe with a prompted judge and with a small fine-tuned classifier on the same splits. The attention head here is only a stand-in for the second.
- Probe the last token after a prompt that states the rule, instead of the mean over raw text.
- Repeat at 4B or above. Going from 0.6B to 1.7B helped too little to say anything about scale.

## 3. The cascade

Only worth building once a second stage beats the first. Report escalation rate, latency, and false positives on the real questions as a function of the first-stage threshold.

## 4. More real benign text

The 649 consumer questions are short and mostly about side effects and dosing. Nurse and pharmacist questions about documentation, waste and diversion would be the harder and more relevant test. I do not know of a public set.

## Risks

- I wrote the version 2 permitted frames knowing which shortcuts they had to remove, so they may be harder than real traffic. The clinician review is meant to check that.
- Keep at least two wrapper families sealed. All seven have now been looked at twice.
