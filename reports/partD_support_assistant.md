# Part D: Support assistant

<!-- BEGIN triage -->
## 1. Prompt-engineered ticket triage

Backend: **local model Qwen/Qwen2.5-0.5B-Instruct**. Greedy decoding (`do_sample=False`); the JSON output is parsed and the label validated against the six allowed labels; unparsable or invalid output counts as an error. Evaluation set: `tickets.sample(100, random_state=42)`. The six few-shot examples were checked to be text-disjoint from these 100 tickets (by text, not ticket_id; every category had at least 11 unused distinct texts).

### Zero-shot prompt

- Accuracy: **0.610**; invalid-output rate: **0.00%** (0 of 100).

| class | support | precision | recall |
|---|---|---|---|
| delivery_delay | 18 | 1.0000 | 0.7222 |
| refund | 13 | 1.0000 | 0.9231 |
| wrong_item | 18 | 0.3158 | 1.0000 |
| payment_failure | 23 | 1.0000 | 0.3913 |
| food_quality | 15 | 1.0000 | 0.2667 |
| account | 13 | 1.0000 | 0.3846 |

Confusion matrix (rows = true class, columns = predicted class; invalid outputs are not in the matrix):

| true \ predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
|---|---|---|---|---|---|---|
| delivery_delay | 13 | 0 | 5 | 0 | 0 | 0 |
| refund | 0 | 12 | 1 | 0 | 0 | 0 |
| wrong_item | 0 | 0 | 18 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 14 | 9 | 0 | 0 |
| food_quality | 0 | 0 | 11 | 0 | 4 | 0 |
| account | 0 | 0 | 8 | 0 | 0 | 5 |

### Few-shot prompt

- Accuracy: **0.850**; invalid-output rate: **0.00%** (0 of 100).

| class | support | precision | recall |
|---|---|---|---|
| delivery_delay | 18 | 1.0000 | 0.8333 |
| refund | 13 | 1.0000 | 0.7692 |
| wrong_item | 18 | 0.6429 | 1.0000 |
| payment_failure | 23 | 0.9200 | 1.0000 |
| food_quality | 15 | 1.0000 | 0.4667 |
| account | 13 | 0.8000 | 0.9231 |

Confusion matrix (rows = true class, columns = predicted class; invalid outputs are not in the matrix):

| true \ predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
|---|---|---|---|---|---|---|
| delivery_delay | 15 | 0 | 2 | 0 | 0 | 1 |
| refund | 0 | 10 | 0 | 1 | 0 | 2 |
| wrong_item | 0 | 0 | 18 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| food_quality | 0 | 0 | 8 | 0 | 7 | 0 |
| account | 0 | 0 | 0 | 1 | 0 | 12 |

(Write one paragraph in your own words: what did the few-shot examples change? Compare accuracy, invalid outputs and the classes that were confused, using the two tables above.)
<!-- END triage -->
