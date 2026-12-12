import json

import numpy as np
import pandas as pd

from app.assistant import REFUSAL, answer, best_retriever, top_similarity
from app.llm import MODEL_NAME, get_backend
from src.utils import md_table, write_section

np.random.seed(42)
REPORT = "reports/partD_support_assistant.md"
PROMPT = """You are a policy assistant for the help centre of a food-delivery app.
Answer only using the context below. If the answer is not in the context, say you do not know.
Do not use any knowledge from outside the context, and do not guess numbers.
Keep the answer to one or two sentences and mention the policy id you used.

Context:
{context}

Question: {question}
Answer:
"""
open("prompts/rag_answer.txt", "w", encoding="utf-8").write(PROMPT)

golden = json.load(open("data/golden_set.json", encoding="utf-8"))
oos = json.load(open("data/oos_questions.json", encoding="utf-8"))
assert len(oos) == 8
assert sum(q["type"] == "near-domain" for q in oos) >= 3 and sum(q["type"] == "far-domain" for q in oos) >= 3

gs = [top_similarity(g["question"]) for g in golden]
os_ = [top_similarity(q["question"]) for q in oos]
rows, best_row = [], None
for t in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
    ans = sum(s >= t for s in gs)
    ref = sum(s < t for s in os_)
    row = [t, ans / 16, ref / 8, (ans + ref) / 24]
    rows.append(row)
    if best_row is None or row[3] > best_row[3]:      # strictly greater: ties keep the lower threshold
        best_row = row
sweep = pd.DataFrame(rows, columns=["threshold", "golden answered", "out-of-scope refused", "combined correct rate"])
thr = best_row[0]
print(sweep.to_string(index=False))
print(f"Chosen threshold: {thr}")
json.dump({"threshold": thr, "rule": "highest combined rate; ties choose the lower threshold"},
          open("models/guard_threshold.json", "w"))

assert answer(oos[0]["question"], threshold=1.01)["answer"] == REFUSAL    # exact refusal text

sim_tab = pd.DataFrame(
    [["golden", g["question"], s] for g, s in zip(golden, gs)] +
    [[q["type"], q["question"], s] for q, s in zip(oos, os_)],
    columns=["set", "question", "top dense cosine similarity"])

demo = [g["question"] for g in golden[:3]] + [q["question"] for q in oos[:2]] + [q["question"] for q in oos[4:6]]
demo_rows = []
for q in demo:
    r = answer(q)
    clean = r["answer"].replace("|", "/").replace("\n", " ")[:220]
    demo_rows.append([q, r["refused"], ", ".join(r["sources"]), r["top_similarity"], clean])
    print(f"Q: {q}\n   refused={r['refused']} sources={r['sources']} sim={r['top_similarity']:.3f}\n   A: {clean}")
    if r.get("error"):
        print("   ERROR:", r["error"])
demo_tab = pd.DataFrame(demo_rows, columns=["question", "refused", "sources", "top similarity", "answer"])

backend = get_backend()
text = ["## 4. Grounded answers and the similarity-threshold guardrail", "",
        f"`answer(question)` (in `app/assistant.py`) first computes the top dense cosine similarity (1 - Chroma "
        f"cosine distance). If it is below the threshold it returns exactly `{REFUSAL}` without generating. "
        f"Otherwise it retrieves with the best retriever from section 3 (**{best_retriever()}**), puts the top 3 "
        "documents into the prompt `prompts/rag_answer.txt` and generates with "
        + (f"the local model `{MODEL_NAME}` (greedy decoding)." if backend == "qwen"
           else "the deterministic stub (the top retrieved policy text, verbatim)."), "",
        "`data/oos_questions.json` holds 8 out-of-scope questions: 4 near-domain (food-delivery vocabulary, but "
        "the corpus does not contain the answer) and 4 far-domain.", "",
        "### Threshold sweep", "",
        "Golden questions 'answered' = top dense similarity at or above the threshold (this measures the guardrail, "
        "not answer quality); out-of-scope 'refused' = below the threshold; combined = (answered + refused) / 24.", "",
        md_table(sweep), "",
        f"**Chosen threshold: {thr}** (highest combined rate; ties go to the lower threshold). Saved in "
        "`models/guard_threshold.json`.", "",
        "(Write in your own words why a threshold that is too high is harmful and why one that is too low is harmful.)", "",
        "### Top dense similarity per question", "", md_table(sim_tab), "",
        "### Example answers", "", md_table(demo_tab), ""]
write_section(REPORT, "answer", "\n".join(text))
print("Section written to", REPORT)