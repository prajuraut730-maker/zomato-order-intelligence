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

<!-- BEGIN index -->
## 2. Retrieval index

- Embedding: **all-MiniLM-L6-v2 (384-dim, normalised)**. Every document is indexed as the string `<doc_id>: <text>` (for example `ZPOL-GC-04: Gift cards are valid for 12 months ...`) for every retriever, because customers quote policy identifiers and the identifier is part of what they search for.
- Vector dimension 384; all 18 document vectors have unit length (assertion within 1e-6 passed).
- Longest document: **130 characters** for the policy text alone and **142 characters** for the indexed string. A `RecursiveCharacterTextSplitter` with chunk size 300 leaves all 18 documents as single chunks either way, so one document is one chunk.
- Chroma collection `help_center`, persisted in `chroma_store/` (gitignored; rebuilt by `scripts/partD_build_index.py`), created with **cosine** distance; similarity = 1 - distance; metadata `{category: <two letters after ZPOL->}`.
- **Collection count: 18**

Metadata-filtered query (question: 'How do I get my money back for a refund?', filter category = RF):

| doc_id | cosine similarity (1 - distance) |
|---|---|
| ZPOL-RF-02 | 0.4574 |
| ZPOL-RF-01 | 0.4358 |
| ZPOL-RF-03 | 0.4026 |

(Write in your own words why splitting these short, self-contained policies would only damage them.)
<!-- END index -->

<!-- BEGIN retrieval -->
## 3. Retrieval strategies and measurement

Dense = all-MiniLM-L6-v2 (384-dim, normalised). BM25 over tokens from `re.findall(r'[a-z0-9]+', text.lower())` (so ZPOL-GC-04 becomes zpol, gc, 04), positive scores only. Hybrid = reciprocal rank fusion of the top 10 of each, score = 1/(60 + rank_dense) + 1/(60 + rank_bm25). 
Re-ranker (d): cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`.

### Rank of the expected document in the top 10 for each of the 16 golden questions

| Q | expected_doc_id | (a) dense | (b) BM25 | (c) hybrid RRF | (d) hybrid + re-rank |
|---|---|---|---|---|---|
| 1 | ZPOL-RF-01 | 2 | 8 | 3 | 7 |
| 2 | ZPOL-RF-02 | 1 | 3 | 2 | 1 |
| 3 | ZPOL-RF-03 | 1 | 1 | 1 | 2 |
| 4 | ZPOL-DL-01 | 6 | 1 | 3 | 1 |
| 5 | ZPOL-DL-02 | 5 | miss | 9 | 6 |
| 6 | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| 7 | ZPOL-PY-02 | 1 | 2 | 1 | 1 |
| 8 | ZPOL-AC-01 | 1 | miss | 1 | 1 |
| 9 | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| 10 | ZPOL-QL-01 | 1 | miss | 8 | 1 |
| 11 | ZPOL-QL-02 | 1 | 2 | 1 | 1 |
| 12 | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| 13 | ZPOL-GC-04 | 10 | 1 | 2 | 1 |
| 14 | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| 15 | ZPOL-RP-09 | 1 | 2 | 1 | 1 |
| 16 | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

### Hit Rate@3 and Mean Reciprocal Rank (computed from the table above)

| retriever | Hit Rate@3 | MRR |
|---|---|---|
| (a) dense | 0.8125 | 0.8104 |
| (b) BM25 | 0.7500 | 0.6224 |
| (c) hybrid RRF | 0.8750 | 0.7439 |
| (d) hybrid + re-rank | 0.8750 | 0.8631 |

Best retriever by MRR: **(d) hybrid + re-rank**.

### Cases where a retriever ranks the expected document outside the top 3

| Q | question | expected | retriever | rank |
|---|---|---|---|---|
| 4 | My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | (a) dense | 6 |
| 5 | The delivery partner is not picking up calls | ZPOL-DL-02 | (a) dense | 5 |
| 13 | What does ZPOL-GC-04 say? | ZPOL-GC-04 | (a) dense | 10 |
| 1 | I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | (b) BM25 | 8 |
| 5 | The delivery partner is not picking up calls | ZPOL-DL-02 | (b) BM25 | miss |
| 8 | I want all my personal data erased | ZPOL-AC-01 | (b) BM25 | miss |
| 10 | The dal was spoiled, until when can I complain? | ZPOL-QL-01 | (b) BM25 | miss |
| 5 | The delivery partner is not picking up calls | ZPOL-DL-02 | (c) hybrid RRF | 9 |
| 10 | The dal was spoiled, until when can I complain? | ZPOL-QL-01 | (c) hybrid RRF | 8 |
| 1 | I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | (d) hybrid + re-rank | 7 |
| 5 | The delivery partner is not picking up calls | ZPOL-DL-02 | (d) hybrid + re-rank | 6 |

(Write at least two failure analyses in your own words: is each case a vocabulary mismatch or a missing exact term? Which retriever fixes it? If no retriever fixes a case, say so and name what would fix it, for example a query rewrite or an alias list.)
<!-- END retrieval -->

<!-- BEGIN answer -->
## 4. Grounded answers and the similarity-threshold guardrail

`answer(question)` (in `app/assistant.py`) first computes the top dense cosine similarity (1 - Chroma cosine distance). If it is below the threshold it returns exactly `I don't have information about that. Please contact support.` without generating. Otherwise it retrieves with the best retriever from section 3 (**(c) hybrid RRF**), puts the top 3 documents into the prompt `prompts/rag_answer.txt` and generates with the local model `Qwen/Qwen2.5-0.5B-Instruct` (greedy decoding).

`data/oos_questions.json` holds 8 out-of-scope questions: 4 near-domain (food-delivery vocabulary, but the corpus does not contain the answer) and 4 far-domain.

### Threshold sweep

Golden questions 'answered' = top dense similarity at or above the threshold (this measures the guardrail, not answer quality); out-of-scope 'refused' = below the threshold; combined = (answered + refused) / 24.

| threshold | golden answered | out-of-scope refused | combined correct rate |
|---|---|---|---|
| 0.2500 | 1.0000 | 0.5000 | 0.8333 |
| 0.3000 | 1.0000 | 0.5000 | 0.8333 |
| 0.3500 | 0.8125 | 0.5000 | 0.7083 |
| 0.4000 | 0.7500 | 0.6250 | 0.7083 |
| 0.4500 | 0.6875 | 0.8750 | 0.7500 |
| 0.5000 | 0.3750 | 1.0000 | 0.5833 |

**Chosen threshold: 0.25** (highest combined rate; ties go to the lower threshold). Saved in `models/guard_threshold.json`.

(Write in your own words why a threshold that is too high is harmful and why one that is too low is harmful.)

### Top dense similarity per question

| set | question | top dense cosine similarity |
|---|---|---|
| golden | I never received the paneer roll I paid for, can I get compensated? | 0.3091 |
| golden | How long until my cancelled order's money comes back? | 0.6725 |
| golden | The restaurant already started cooking and I cancelled, what do I get back? | 0.4683 |
| golden | My food came 40 minutes later than promised, do I get anything? | 0.4531 |
| golden | The delivery partner is not picking up calls | 0.3509 |
| golden | UPI debited my bank but there is no order in the app | 0.5122 |
| golden | Can I pay cash for a 4,500 rupee party order? | 0.4741 |
| golden | I want all my personal data erased | 0.3084 |
| golden | How can I change the mobile number linked to my profile? | 0.5816 |
| golden | The dal was spoiled, until when can I complain? | 0.3336 |
| golden | I am allergic to peanuts, can the kitchen be told? | 0.4744 |
| golden | I have two coupon codes, can both be applied to one order? | 0.6410 |
| golden | What does ZPOL-GC-04 say? | 0.4371 |
| golden | Which form is used for ZF-330 disputes? | 0.4978 |
| golden | On which weekday do partners receive payouts? | 0.6652 |
| golden | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | 0.6832 |
| near-domain | Do you deliver to London? | 0.3789 |
| near-domain | How much does a Gold membership cost per month? | 0.4589 |
| near-domain | Can I tip my delivery rider through the app? | 0.4464 |
| near-domain | Can I schedule an order for next week? | 0.4223 |
| far-domain | What is the capital of France? | 0.1180 |
| far-domain | How do I bake a chocolate cake? | 0.0913 |
| far-domain | Explain how photosynthesis works. | 0.0208 |
| far-domain | Who wrote the play Hamlet? | 0.0312 |

### Example answers

| question | refused | sources | top similarity | answer |
|---|---|---|---|---|
| I never received the paneer roll I paid for, can I get compensated? | False | ZPOL-RP-09, ZPOL-PR-02, ZPOL-RF-01 | 0.3091 | Based on the provided policies:  1. The first policy states that if an order is completed in the previous week, it will be paid out every Tuesday. 2. The second policy mentions that gold members receive free delivery on  |
| How long until my cancelled order's money comes back? | False | ZPOL-PY-01, ZPOL-RF-02, ZPOL-RF-03 | 0.6725 | The money from your cancelled order will be returned within 3 working days. |
| The restaurant already started cooking and I cancelled, what do I get back? | False | ZPOL-RF-03, ZPOL-RF-02, ZPOL-PR-02 | 0.4683 | If you cancel an order that has already started preparing, you will receive a refund of at most 50% of the food value. This applies regardless of whether the order was cancelled before or after the restaurant accepted it |
| Do you deliver to London? | False | ZPOL-SF-02, ZPOL-PR-01, ZPOL-DL-01 | 0.3789 | No, I do not deliver to London. The policies mentioned above do not specify any deliveries to specific locations within the United Kingdom. |
| How much does a Gold membership cost per month? | False | ZPOL-PR-02, ZPOL-RP-07, ZPOL-RF-03 | 0.4589 | A Gold membership costs INR 199 per month. |
| What is the capital of France? | True |  | 0.1180 | I don't have information about that. Please contact support. |
| How do I bake a chocolate cake? | True |  | 0.0913 | I don't have information about that. Please contact support. |
<!-- END answer -->
