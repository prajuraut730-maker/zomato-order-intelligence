import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.retrieval import Embedder, build_index, dense_search, load_corpus
from src.utils import md_table, write_section
import pandas as pd

np.random.seed(42)
REPORT = "reports/partD_support_assistant.md"
corpus = load_corpus()
indexed = [c[2] for c in corpus]
emb = Embedder(indexed)
col, vecs = build_index(emb, corpus)

dim = vecs.shape[1]
if emb.kind == "minilm":
    assert dim == 384
else:
    assert dim == len(emb.vec.vocabulary_)
norms = np.linalg.norm(vecs, axis=1)
assert np.all(np.abs(norms - 1) < 1e-6), "a vector is not unit length"
print(f"Embedding: {emb.label} | dimension {dim} | all {len(vecs)} vectors have unit length (within 1e-6)")

max_text = max(len(c[1]) for c in corpus)
max_idx = max(len(c[2]) for c in corpus)
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)
for c in corpus:
    assert len(splitter.split_text(c[1])) == 1 and len(splitter.split_text(c[2])) == 1
print(f"Longest policy text {max_text} chars; longest indexed string {max_idx} chars; all 18 stay single chunks at size 300")

n = col.count()
hits = dense_search(col, emb, "How do I get my money back for a refund?", k=5, where={"category": "RF"})
print("Collection count:", n)
print("Metadata-filtered query (category RF):", [(i, round(s, 3)) for i, s in hits])

hit_tab = pd.DataFrame([[i, s] for i, s in hits], columns=["doc_id", "cosine similarity (1 - distance)"])
text = ["## 2. Retrieval index", "",
        f"- Embedding: **{emb.label}**. Every document is indexed as the string `<doc_id>: <text>` "
        "(for example `ZPOL-GC-04: Gift cards are valid for 12 months ...`) for every retriever, because customers "
        "quote policy identifiers and the identifier is part of what they search for.",
        f"- Vector dimension {dim}; all {len(vecs)} document vectors have unit length (assertion within 1e-6 passed).",
        f"- Longest document: **{max_text} characters** for the policy text alone and **{max_idx} characters** for the "
        "indexed string. A `RecursiveCharacterTextSplitter` with chunk size 300 leaves all 18 documents as single "
        "chunks either way, so one document is one chunk.",
        "- Chroma collection `help_center`, persisted in `chroma_store/` (gitignored; rebuilt by "
        "`scripts/partD_build_index.py`), created with **cosine** distance; similarity = 1 - distance; metadata "
        "`{category: <two letters after ZPOL->}`.",
        f"- **Collection count: {n}**", "",
        "Metadata-filtered query (question: 'How do I get my money back for a refund?', filter category = RF):", "",
        md_table(hit_tab), "",
        "(Write in your own words why splitting these short, self-contained policies would only damage them.)"]
write_section(REPORT, "index", "\n".join(text))
print("Section written to", REPORT)