"""Retrieval-augmented support assistant (used by the scripts now and by the API in Part E)."""
import json
import re

from app.llm import generate, get_backend
from src.retrieval import (BM25Retriever, Embedder, Reranker, dense_search, get_collection,
                           load_corpus, rrf)

REFUSAL = "I don't have information about that. Please contact support."
PROMPT_PATH = "prompts/rag_answer.txt"
_S = {}


def _setup():
    if not _S:
        corpus = load_corpus()
        _S.update(text_of={c[0]: c[2] for c in corpus}, emb=Embedder([c[2] for c in corpus]),
                  col=get_collection(), bm=BM25Retriever(corpus), rer=Reranker())
    return _S


def best_retriever():
    try:
        return json.load(open("models/retriever_choice.json"))["best"]
    except Exception:
        return "(c) hybrid RRF"


def guard_threshold():
    try:
        return float(json.load(open("models/guard_threshold.json"))["threshold"])
    except Exception:
        return 0.35


def top_similarity(question):
    """Top dense cosine similarity (1 - Chroma cosine distance)."""
    s = _setup()
    hits = dense_search(s["col"], s["emb"], question, k=1)
    return float(hits[0][1]) if hits else 0.0


def retrieve(question, strategy=None, k=10):
    s = _setup()
    strategy = strategy or best_retriever()
    dense = dense_search(s["col"], s["emb"], question, k=10)
    if strategy.startswith("(a)"):
        return [i for i, _ in dense][:k]
    bm = s["bm"].search(question, k=10)
    if strategy.startswith("(b)"):
        return [i for i, _ in bm][:k]
    hybrid = rrf(dense, bm, k=60, top=10)
    if strategy.startswith("(c)"):
        return [i for i, _ in hybrid][:k]
    return s["rer"].rerank(question, hybrid, s["text_of"])[:k]


def _refusal(sim=0.0, error=None):
    r = dict(answer=REFUSAL, refused=True, sources=[], top_similarity=sim, generated=False)
    if error:
        r["error"] = error
    return r


def _numbers(text):
    return {n.replace(",", "").strip(".") for n in re.findall(r"\d[\d,.]*", text)}


def answer(question, threshold=None):
    """Guardrail first: if the top dense similarity is below the threshold, refuse without generating."""
    try:
        s = _setup()
        thr = guard_threshold() if threshold is None else threshold
        sim = top_similarity(question)
        if sim < thr:
            return _refusal(sim)
        ids = retrieve(question)[:2]
        if not ids:
            return _refusal(sim)
        if get_backend() == "qwen":
            context = "\n".join(s["text_of"][i] for i in ids)
            prompt = (open(PROMPT_PATH, encoding="utf-8").read()
                      .replace("{context}", context).replace("{question}", question))
            text, generated = generate(prompt, max_new_tokens=120), True
            low = text.lower()
            if "don't know" in low or "do not know" in low or "don't have information" in low:
                return _refusal(sim)      # the model itself says the context has no answer
            # grounding check: every number in the answer must appear in the context, the ids or the question
            if _numbers(text) - _numbers(context + " " + " ".join(ids) + " " + question):
                return _refusal(sim)
        else:   # stub: the top retrieved policy text, verbatim
            text, generated = s["text_of"][ids[0]].split(": ", 1)[1], False
        return dict(answer=text, refused=False, sources=ids, top_similarity=sim, generated=generated)
    except Exception as e:     # missing store or models: refuse safely, but keep the reason visible
        return _refusal(error=repr(e)[:160])