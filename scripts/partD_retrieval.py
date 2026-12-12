import json

import numpy as np
import pandas as pd

from src.retrieval import (BM25Retriever, Embedder, Reranker, dense_search, get_collection,
                           load_corpus, rrf)
from src.utils import md_table, write_section

np.random.seed(42)
REPORT = "reports/partD_support_assistant.md"
corpus = load_corpus()
text_of = {c[0]: c[2] for c in corpus}
emb = Embedder([c[2] for c in corpus])
col = get_collection()
bm = BM25Retriever(corpus)
rer = Reranker()
golden = json.load(open("data/golden_set.json", encoding="utf-8"))
NAMES = ["(a) dense", "(b) BM25", "(c) hybrid RRF", "(d) hybrid + re-rank"]


def rank_of(expected, ids):
    return ids.index(expected) + 1 if expected in ids else None


rows, ranks = [], {n: [] for n in NAMES}
for qi, g in enumerate(golden, 1):
    q, exp = g["question"], g["expected_doc_id"]
    d = dense_search(col, emb, q, k=10)
    b = bm.search(q, k=10)
    h = rrf(d, b, k=60, top=10)
    r = rer.rerank(q, h, text_of)
    lists = [[i for i, _ in d], [i for i, _ in b], [i for i, _ in h], r]
    rk = [rank_of(exp, L) for L in lists]
    for n, v in zip(NAMES, rk):
        ranks[n].append(v)
    rows.append([qi, exp] + [v if v else "miss" for v in rk])
rank_tab = pd.DataFrame(rows, columns=["Q", "expected_doc_id"] + NAMES)

metr = []
for n in NAMES:
    rs = ranks[n]
    hr3 = float(np.mean([1 if (v and v <= 3) else 0 for v in rs]))
    mrr = float(np.mean([1 / v if v else 0.0 for v in rs]))
    metr.append([n, hr3, mrr])
mtab = pd.DataFrame(metr, columns=["retriever", "Hit Rate@3", "MRR"])
print(rank_tab.to_string(index=False))
print(mtab.to_string(index=False))
best = mtab.sort_values(["MRR", "Hit Rate@3"], ascending=False).iloc[0]["retriever"]
print("Best retriever by MRR:", best)

fails = []
for n in NAMES:
    for qi, v in enumerate(ranks[n], 1):
        if v is None or v > 3:
            fails.append([qi, golden[qi - 1]["question"], golden[qi - 1]["expected_doc_id"], n, v if v else "miss"])
if not fails:    # fallback required by the brief: the two lowest-ranked questions of the dense retriever
    order = sorted(range(16), key=lambda i: -(ranks[NAMES[0]][i] or 99))[:2]
    fails = [[i + 1, golden[i]["question"], golden[i]["expected_doc_id"], NAMES[0], ranks[NAMES[0]][i] or "miss"]
             for i in order]
ftab = pd.DataFrame(fails, columns=["Q", "question", "expected", "retriever", "rank"])
print(ftab.to_string(index=False))

text = ["## 3. Retrieval strategies and measurement", "",
        f"Dense = {emb.label}. BM25 over tokens from `re.findall(r'[a-z0-9]+', text.lower())` (so ZPOL-GC-04 becomes "
        "zpol, gc, 04), positive scores only. Hybrid = reciprocal rank fusion of the top 10 of each, "
        "score = 1/(60 + rank_dense) + 1/(60 + rank_bm25). ",
        ("Re-ranker (d): cross-encoder `" + Reranker.NAME + "`." if rer.available else
         "Re-ranker (d): **no cross-encoder could be downloaded on this machine, so row (d) is identical to row (c)**, "
         "as the brief allows."), "",
        "### Rank of the expected document in the top 10 for each of the 16 golden questions", "",
        md_table(rank_tab), "",
        "### Hit Rate@3 and Mean Reciprocal Rank (computed from the table above)", "", md_table(mtab), "",
        f"Best retriever by MRR: **{best}**.", "",
        "### Cases where a retriever ranks the expected document outside the top 3", "", md_table(ftab), "",
        "(Write at least two failure analyses in your own words: is each case a vocabulary mismatch or a missing "
        "exact term? Which retriever fixes it? If no retriever fixes a case, say so and name what would fix it, "
        "for example a query rewrite or an alias list.)"]

import os
os.makedirs("models", exist_ok=True)
json.dump({"best": best}, open("models/retriever_choice.json", "w"))
write_section(REPORT, "retrieval", "\n".join(text))
print("Section written to", REPORT)