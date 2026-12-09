import numpy as np
import pandas as pd

from app.llm import MODEL_NAME, get_backend
from app.triage import LABELS, classify_ticket, load_prompt
from src.utils import md_table, write_section

np.random.seed(42)
REPORT = "reports/partD_support_assistant.md"
tickets = pd.read_csv("data/tickets.csv")
sample = tickets.sample(100, random_state=42)           # the 100 evaluation tickets
eval_texts = set(sample["text"])

# ---- few-shot examples: one per category, text-disjoint from the evaluation sample ----
rng = np.random.default_rng(42)
examples = {}
for c in LABELS:
    unused = sorted(set(tickets.loc[tickets.category == c, "text"]) - eval_texts)
    assert len(unused) >= 11, f"only {len(unused)} unused texts for {c}"
    examples[c] = str(rng.choice(unused))
assert not (set(examples.values()) & eval_texts), "a few-shot example text occurs in the evaluation sample"
print("Few-shot example texts are disjoint from the 100 evaluation texts (compared by text, not ticket_id).")

HEAD = ("You are a customer-support ticket classifier for a food-delivery app.\n"
        "Task: read the customer ticket and assign it to exactly one category.\n"
        "Allowed categories: " + ", ".join(LABELS) + "\n"
        "Constraints:\n- Choose exactly one category from the list above.\n"
        "- Do not explain your answer.\n- Output nothing except the JSON object.\n"
        'Output format: {"category": "<one of the six labels>"}\n')
zero = HEAD + "\nTicket: {ticket}\nAnswer:"
few = HEAD + "\nExamples:\n" + "\n".join(
    f'Ticket: {t}\nAnswer: {{"category": "{c}"}}\n' for c, t in examples.items()) + "\nTicket: {ticket}\nAnswer:"
open("prompts/triage_zero_shot.txt", "w", encoding="utf-8").write(zero + "\n")
open("prompts/triage_few_shot.txt", "w", encoding="utf-8").write(few + "\n")

backend = get_backend()
print("Backend:", backend)


def evaluate(prompt, name):
    preds = []
    for n, t in enumerate(sample["text"], 1):
        preds.append(classify_ticket(t, prompt))
        if n % 20 == 0:
            print(f"  {name}: {n}/100 done")
    y = sample["category"].tolist()
    invalid = sum(p is None for p in preds)
    acc = float(np.mean([p == a for p, a in zip(preds, y)]))
    cm = pd.DataFrame(0, index=LABELS, columns=LABELS)
    for a, p in zip(y, preds):
        if p is not None:
            cm.loc[a, p] += 1
    rows = []
    for c in LABELS:
        tp, pred_n, true_n = cm.loc[c, c], cm[c].sum(), cm.loc[c].sum() + sum(
            1 for a, p in zip(y, preds) if a == c and p is None)
        rows.append([c, int(true_n), tp / pred_n if pred_n else 0.0, tp / true_n if true_n else 0.0])
    per = pd.DataFrame(rows, columns=["class", "support", "precision", "recall"])
    print(f"{name}: accuracy {acc:.3f} | invalid outputs {invalid}/100")
    return acc, invalid, per, cm


text = ["## 1. Prompt-engineered ticket triage", "",
        f"Backend: **{'local model ' + MODEL_NAME if backend == 'qwen' else 'deterministic keyword stub (no local model available)'}**. "
        "Greedy decoding (`do_sample=False`); the JSON output is parsed and the label validated against the six "
        "allowed labels; unparsable or invalid output counts as an error. Evaluation set: "
        "`tickets.sample(100, random_state=42)`. The six few-shot examples were checked to be text-disjoint from "
        "these 100 tickets (by text, not ticket_id; every category had at least 11 unused distinct texts).", ""]
results = {}
for name, prompt in [("zero-shot", zero), ("few-shot", few)]:
    acc, invalid, per, cm = evaluate(prompt, name)
    results[name] = (acc, invalid)
    cmm = cm.copy()
    cmm.insert(0, "true \\ predicted", cmm.index)
    text += [f"### {name.capitalize()} prompt", "",
             f"- Accuracy: **{acc:.3f}**; invalid-output rate: **{invalid / 100:.2%}** ({invalid} of 100).", "",
             md_table(per), "", "Confusion matrix (rows = true class, columns = predicted class; invalid outputs "
             "are not in the matrix):", "", md_table(cmm), ""]
text += ["(Write one paragraph in your own words: what did the few-shot examples change? Compare accuracy, "
         "invalid outputs and the classes that were confused, using the two tables above.)", ""]
write_section(REPORT, "triage", "\n".join(text))
print("Section written to", REPORT)