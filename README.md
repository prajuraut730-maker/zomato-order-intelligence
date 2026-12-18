# Zomato Order Intelligence Platform (capstone)

An end-to-end machine-learning system on synthetic Zomato-style data: a cleaned and audited order dataset, a delivery-time
(ETA) model, a cancellation-risk classifier with a neural challenger, customer segmentation, anomaly detection and a
restaurant recommender, an LLM-powered support assistant with retrieval and guardrails, and a served, monitored,
fairness-checked API. All data is synthetic and comes from `data/generate_data.py` (seed 2026); no real Zomato data,
policy or system is involved. Every script fixes its random seed to 42.

## Environment

Python 3.12 on Windows, CPU only. Main versions: numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, xgboost 3.4.1,
shap 0.54.1, imbalanced-learn 0.14.2 (every version is pinned in `requirements.txt`).

```text
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`requirements-api.txt` is the smaller subset that the Docker image installs (the API needs only the web stack and the
two scikit-learn/XGBoost pipelines). Run every command from the repository root with `PYTHONPATH=.`
(PowerShell: `$env:PYTHONPATH="."`; bash: `export PYTHONPATH=.`).

## Free-path choices

- **Language model** (triage, answers, judge, security classifier): the local `Qwen/Qwen2.5-0.5B-Instruct` model through
  Hugging Face transformers on CPU, with greedy decoding. It is downloaded once and then runs offline. The judge falls
  back to a deterministic overlap-based scorer when the model's JSON cannot be parsed (the report states the counts).
  `app/llm.py` contains a keyword stub that is used only if the model cannot be loaded.
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, normalised), run locally.
- **Re-ranker:** the cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`, run locally.
- **Vector store:** ChromaDB, in-process, persisted in `chroma_store/` (gitignored; rebuilt by `scripts/partD_build_index.py`).
- **Docker:** the image was built and run on this machine and `/health` returned ok (see `docs/verification_log.md`).
  The image installs `requirements-api.txt`; it has no Chroma store or model downloads, so `/support/ask` inside the
  container returns the refusal text.

## Repository layout

```text
README.md  requirements.txt  requirements-api.txt  Dockerfile  .dockerignore  .gitignore
data/         generate_data.py, every generated file, train/test splits (raw and imputed), oos_questions.json, human_scores.json
src/          cleaning.py, features.py, retrieval.py, utils.py
scripts/      partA_*, partB_* (eta, cancel, neural), partC_*, partD_* (triage, build_index, retrieval, answer, guardrails, judge), partE_*
reports/      partA_data_audit.md, partB_eta_model.md, partB_cancel_risk.md, partB_neural_challenger.md,
              partC_customer_intelligence.md, partD_support_assistant.md, partE_serving_and_responsible_ai.md
experiments/  experiment_log.csv
models/       eta_pipeline.joblib, cancel_pipeline.joblib, cancel_threshold.json, cancel_mlp.pt (+ two small JSON settings)
prompts/      triage_zero_shot.txt, triage_few_shot.txt, rag_answer.txt, judge_rubric.txt
app/          main.py (FastAPI), assistant.py, triage.py, llm.py
guardrails/   input_guard.py, output_guard.py
mlops/        pipeline_gates.py, monitoring.py, drift.py
tests/        api_checks.py
docs/         verification_log.md, model_card_eta.md, model_card_cancel_risk.md, decisions.md
logs/         predictions.jsonl (written when the API runs; gitignored)
chroma_store/ persisted Chroma collection (gitignored)
```

## Data dictionary: orders.csv (raw, deliberately dirty)

| Column | Meaning |
|---|---|
| order_id | Order identifier |
| customer_id | Joins to customers.csv |
| restaurant_id | Joins to restaurants.csv |
| order_ts | Order time, text in two formats (YYYY-MM-DD HH:MM and DD/MM/YYYY HH:MM) |
| city | City, with inconsistent case, stray spaces and the spelling "Bangalore" |
| items | Number of items |
| order_value_inr | Basket value in INR; some rows are text such as "INR 1,240" |
| distance_km | Restaurant-to-customer distance |
| prep_time_min | Kitchen preparation time |
| rider_load | Orders already assigned to the rider |
| weather | clear, rain, heavy_rain, or the text NA |
| payment_mode | upi, card, cod, wallet |
| promo_used | 0/1 |
| delivery_time_min | Target of Part B Stage 1 (ETA) |
| cancelled | 0/1, target of Part B Stage 2 (cancellation risk) |
| refund_issued | 0/1, recorded after the order outcome (leaky on purpose) |

## Other data files

- `restaurants.csv`: restaurant_id, cuisine, rating, avg_prep_min, price_tier (1 to 3).
- `customers.csv`: customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share (segmentation, Part C).
- `interactions.csv`: user_id, restaurant_id, rating (1 to 5); a separate rating panel, user_id is not customer_id.
- `tickets.csv`: ticket_id, text, category (six support categories).
- `help_center.json`: 18 policy documents (doc_id, text). `golden_set.json`: 16 questions with the expected_doc_id.
- `anomaly_truth.csv`: order_id of the 120 injected abnormal baskets (used only to score detectors).
- `train.csv`, `test.csv`: cleaned 80/20 split with missing values kept; `train_imputed.csv`, `test_imputed.csv`: imputed with training-set statistics only.

## Reproduction commands (run in this order, from the repository root)

PowerShell form; with bash, set `PYTHONPATH=.` once and drop the `$env:` prefix. The one-line result after each
command is from the reference run on this machine; figures can differ slightly with other library versions.

```text
python data/generate_data.py
```
Writes 8 data files; prints 12,400 raw order rows, 400 duplicates, cancel rate 0.0653.

```text
$env:PYTHONPATH="."; python scripts/partA_clean_and_audit.py
```
Cleaned row count 11,960; train 9,568 and test 2,392 rows; zero missing values after imputation.

```text
$env:PYTHONPATH="."; python scripts/partA_analysis.py
```
Merge has no unmatched rows; NumPy and pandas tables agree (max difference about 1e-13); EDA and four hypothesis tests written.

```text
$env:PYTHONPATH="."; python scripts/partB_eta.py
```
Baseline RMSE 14.750; chosen model Lasso; FINAL test RMSE 5.569 (62.2 percent below baseline); 28 logged runs; model saved.

```text
$env:PYTHONPATH="."; python scripts/partB_cancel.py
```
Leaky-model ROC-AUC 0.9977; XGBoost best by CV PR-AUC (near-tie); cost-chosen threshold 0.58; SHAP additivity checks pass; pipeline saved.

```text
$env:PYTHONPATH="."; python scripts/partB_neural.py
```
Both parameter counts 4,609; early stopping at epoch 14; XGBoost beats the network (PR-AUC 0.336 vs 0.261).

```text
$env:PYTHONPATH="."; python scripts/partC_customer_intelligence.py
```
K = 3 segments; z-score finds all 120 anomalies; RMSE 1.1751 (global mean) vs 1.0055 (item-based); three top-5 lists.

```text
$env:PYTHONPATH="."; python scripts/partD_triage.py
```
Downloads the local model on first use; zero-shot accuracy 0.610, few-shot 0.850, no invalid outputs.

```text
$env:PYTHONPATH="."; python scripts/partD_build_index.py
$env:PYTHONPATH="."; python scripts/partD_retrieval.py
$env:PYTHONPATH="."; python scripts/partD_answer.py
```
Chroma collection with 18 documents (384-dim, unit length); four retrievers compared (best by MRR: hybrid with re-ranking);
guardrail threshold 0.25 chosen from the six-value sweep.

```text
$env:PYTHONPATH="."; python scripts/partD_guardrails.py
$env:PYTHONPATH="."; python scripts/partD_judge.py
```
Injection and harmful-content tables and output masking; judge scores and the human-versus-judge comparison
(needs `data/human_scores.json`, which holds my own grades of 8 answers).

```text
$env:PYTHONPATH="."; python tests/api_checks.py
$env:PYTHONPATH="."; python mlops/pipeline_gates.py
$env:PYTHONPATH="."; python scripts/partE_latency.py
$env:PYTHONPATH="."; python scripts/partE_drift.py
$env:PYTHONPATH="."; python scripts/partE_responsible.py
$env:PYTHONPATH="."; python scripts/partE_docs.py
```
API checks pass (exit status 0); the three release gates pass (exit status 0); P50, P95 and P99 latency about 17, 23
and 24 ms; shifted data shows significant drift for distance_km; fairness, privacy and oversight tables; model-card tables.

Note: each script rewrites its own report (or report section). The written analysis in the reports and model cards was
added by hand afterwards, so rerunning a script replaces that text.

## Running the API

```text
$env:PYTHONPATH="."; uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open the interactive documentation at `/docs` on port 8000, or call the endpoints: `GET /`, `GET /health`, `GET /info`,
`POST /predict/eta`, `POST /predict/cancel-risk` (both take the order fields listed by `/info`) and `POST /support/ask`
(a JSON body with a `question`). The models load once at start-up from `models/`. `/support/ask` needs the Chroma
store, so run `scripts/partD_build_index.py` once first. Prediction requests are logged as JSON lines to
`logs/predictions.jsonl` (no request bodies or personal data).

Docker:

```text
docker build -t zomato-api .
docker run -d -p 8000:8000 --name zomato-api zomato-api
```

## Safety notes

A pickled model file must never be loaded from an untrusted source, because loading it can run code.
No keys, tokens or passwords are used anywhere in this project.