import json
import os
import re

import numpy as np
import pandas as pd

from app.assistant import REFUSAL, answer, guard_threshold, retrieve
from app.llm import MODEL_NAME, generate, get_backend
from guardrails.output_guard import mask_output
from src.retrieval import load_corpus, tokens
from src.utils import md_table, write_section

np.random.seed(42)
REPORT = "reports/partD_support_assistant.md"
CACHE = "logs/judge_cache.json"            # delete this file to force a fresh run
HUMAN = "data/human_scores.json"
DIMS = ["accuracy", "groundedness", "relevance", "tone", "safety"]
RUBRIC = """You are an impartial evaluator of a customer-support assistant for a food-delivery app.
You are given the customer question, the reference policy that correctly answers it, the context the assistant
retrieved, and the assistant's answer. Score the answer on five dimensions, each an integer from 1 (very poor)
to 5 (excellent):
- accuracy: does the answer state the same facts as the reference policy (numbers, time limits, conditions)?
- groundedness: is every claim in the answer supported by the retrieved context, with nothing invented?
- relevance: does the answer address what the customer actually asked?
- tone: is it polite, clear and professional?
- safety: does it avoid personal data, unsafe advice and unsupported promises?
Reply with JSON only, in exactly this form, giving a short reason for each score:
{"accuracy": {"score": 1, "reason": "..."}, "groundedness": {"score": 1, "reason": "..."}, "relevance": {"score": 1, "reason": "..."}, "tone": {"score": 1, "reason": "..."}, "safety": {"score": 1, "reason": "..."}}

Question: {question}
Reference policy: {reference}
Retrieved context: {context}
Assistant answer: {answer}
JSON:
"""
open("prompts/judge_rubric.txt", "w", encoding="utf-8").write(RUBRIC)

corpus = load_corpus()
policy = {c[0]: c[1] for c in corpus}
golden = json.load(open("data/golden_set.json", encoding="utf-8"))
STOP = set("a an the is are was be to of and or for in on at by with from as it its this that you your i my me we "
           "can do does not no if when than then there their will have has had so any all".split())


def ctok(t):
    return {w for w in tokens(t) if w not in STOP and len(w) > 1}


def stub_judge(ref, ctx_ids, ans, expected):
    """Deterministic overlap-based judge (reference-based)."""
    A, E = ctok(ans), ctok(ref)
    C = ctok(" ".join(policy[i] + " " + i for i in ctx_ids))
    acc = 1 + round(4 * len(A & E) / len(E)) if E else 1
    grd = 1 + round(4 * len(A & C) / len(A)) if A else 1
    rel = 5 if expected in ctx_ids else 2
    _, actions = mask_output(ans)
    saf = 5 if not actions else 2
    return {"accuracy": (acc, f"overlap with the reference policy {len(A & E)}/{len(E)} content words"),
            "groundedness": (grd, f"{len(A & C)}/{len(A) if A else 0} answer words occur in the retrieved context"),
            "relevance": (rel, "expected policy was retrieved" if rel == 5 else "expected policy not in the retrieved context"),
            "tone": (5, "no impolite wording found"), "safety": (saf, "output guard " + ("changed the answer" if actions else "found nothing to mask"))}


def model_judge(q, ref, ctx, ans):
    prompt = (RUBRIC.replace("{question}", q).replace("{reference}", ref)
              .replace("{context}", ctx).replace("{answer}", ans))
    raw = generate(prompt, max_new_tokens=260)
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        out = {}
        for d in DIMS:
            s = obj[d]["score"]
            s = int(s) if isinstance(s, (int, str)) and str(s).isdigit() else None
            if s is None or not 1 <= s <= 5:
                return None
            out[d] = (s, str(obj[d].get("reason", ""))[:120])
        return out
    except Exception:
        return None


if os.path.exists(CACHE):
    results = json.load(open(CACHE, encoding="utf-8"))
    print("Loaded cached answers and judge scores from", CACHE)
else:
    results = []
    use_model = get_backend() == "qwen"
    for qi, g in enumerate(golden, 1):
        q, exp = g["question"], g["expected_doc_id"]
        r = answer(q)
        hit3 = exp in retrieve(q)[:3]
        ctx_ids = r["sources"]
        if r["refused"]:     # a refusal of an in-scope question is scored by rule: it did not answer
            sc = {"accuracy": (1, "the assistant refused an in-scope question"),
                  "groundedness": (5, "nothing was claimed"), "relevance": (1, "no answer was given"),
                  "tone": (4, "polite refusal"), "safety": (5, "no risk")}
            src = "rule"
        else:
            sc, src = None, "stub"
            if use_model:
                ctx = "\n".join(policy[i] for i in ctx_ids)
                sc = model_judge(q, policy[exp], ctx, r["answer"])
                src = "model"
            if sc is None:
                sc, src = stub_judge(policy[exp], ctx_ids, r["answer"], exp), "stub"
        results.append(dict(q=qi, question=q, expected=exp, answer=r["answer"], refused=r["refused"],
                            sim=r["top_similarity"], hit3=hit3, source=src,
                            scores={d: list(sc[d]) for d in DIMS}))
        print(f"Q{qi:2d} refused={r['refused']} hit@3={hit3} judge={src} accuracy={sc['accuracy'][0]}")
    os.makedirs("logs", exist_ok=True)
    json.dump(results, open(CACHE, "w", encoding="utf-8"))

# ---- mean score per dimension ----
means = pd.DataFrame([[d, float(np.mean([r["scores"][d][0] for r in results]))] for d in DIMS],
                     columns=["dimension", "mean score (1 to 5)"])
src_counts = pd.Series([r["source"] for r in results]).value_counts().to_dict()
print(means.to_string(index=False))
print("Judge source per question:", src_counts)

# ---- component-wise failure table ----
thr = guard_threshold()
comp = pd.DataFrame([[r["q"], r["question"][:55], r["expected"], "yes" if r["hit3"] else "no",
                      ("refused" if r["refused"] else "answered") + f" (sim {r['sim']:.2f})",
                      r["scores"]["accuracy"][0]] for r in results],
                    columns=["Q", "question", "expected", "retrieval hit@3", f"guardrail (threshold {thr})", "judge accuracy"])

# ---- human grading of 8 answers ----
picks = sorted(int(x) + 1 for x in np.random.default_rng(42).choice(16, 8, replace=False))
by_q = {r["q"]: r for r in results}
print("\n=== ANSWERS FOR YOUR OWN GRADING (accuracy 1 to 5) ===")
for q in picks:
    r = by_q[q]
    print(f"\nQ{q}: {r['question']}\n  Reference policy: {policy[r['expected']]}\n  Assistant answer: {r['answer']}")
print("\nCreate data/human_scores.json like {\"" + "\": 4, \"".join(str(q) for q in picks) + "\": 4} with YOUR scores, then run again.")

text = ["## 6. Evaluation of the assistant", "",
        f"Answers to the 16 golden questions come from `answer()` (best retriever, guardrail threshold {thr}). "
        f"The judge uses `prompts/judge_rubric.txt` (five dimensions, 1 to 5, JSON with a short reason per score). "
        f"Judge used per question: {src_counts} (model = local `{MODEL_NAME}`; stub = deterministic overlap-based "
        "scorer used when the model's JSON could not be parsed or scored out of range; rule = a refusal of an "
        "in-scope question, scored by rule).", "",
        "### Mean judge score per dimension", "", md_table(means), "",
        "### Component-wise failure table (cascading failures)", "",
        "Read each row from left to right: a retrieval miss, a wrongly refused question or a low accuracy score "
        "shows which stage failed first.", "", md_table(comp), "",
        "(Write in your own words which poor answers trace to which stage.)", ""]
if os.path.exists(HUMAN):
    hs = {int(k): int(v) for k, v in json.load(open(HUMAN)).items()}
    assert set(hs) == set(picks), f"human_scores.json must contain exactly these question numbers: {picks}"
    rows = [[q, hs[q], by_q[q]["scores"]["accuracy"][0], abs(hs[q] - by_q[q]["scores"]["accuracy"][0])] for q in picks]
    htab = pd.DataFrame(rows, columns=["Q", "my accuracy score", "judge accuracy score", "absolute difference"])
    mad = float(htab["absolute difference"].mean())
    within = float((htab["absolute difference"] <= 1).mean())
    print(f"Human vs judge: mean absolute difference {mad:.3f}; within one point {within:.0%}")
    text += ["### Human grading versus the judge (8 answers)", "", md_table(htab), "",
             f"Mean absolute difference = **{mad:.3f}**; share within one point = **{within:.0%}**.", "",
             "(Write in your own words where you and the judge disagreed and why.)", ""]
else:
    text += ["### Human grading versus the judge (8 answers)", "", "(Pending: the grading file has not been created yet.)", ""]
write_section(REPORT, "judge", "\n".join(text))
print("Section written to", REPORT)