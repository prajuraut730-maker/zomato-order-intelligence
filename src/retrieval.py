"""Retrieval utilities: embeddings (MiniLM or TF-IDF fallback), Chroma, BM25, RRF, optional cross-encoder."""
import json
import os
import re
import socket

import chromadb
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

COLL = "help_center"
STORE = "chroma_store"


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def _online():
    if os.environ.get("FORCE_OFFLINE") == "1":
        return False
    old = socket.getdefaulttimeout()
    try:
        socket.setdefaulttimeout(3)
        socket.gethostbyname("huggingface.co")
        return True
    except OSError:
        return False
    finally:
        socket.setdefaulttimeout(old)


def load_corpus():
    """[(doc_id, text, indexed_string)] where indexed_string = '<doc_id>: <text>'."""
    docs = json.load(open("data/help_center.json", encoding="utf-8"))
    return [(d["doc_id"], d["text"], f'{d["doc_id"]}: {d["text"]}') for d in docs]


class Embedder:
    """all-MiniLM-L6-v2 (from the hub or the local cache); TF-IDF with cosine only if it cannot be loaded."""

    def __init__(self, indexed_docs):
        self.kind, self.model = "tfidf", None
        online = _online()
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",
                                             local_files_only=not online)
            self.kind = "minilm"
        except Exception as e:
            print("MiniLM not available, using TF-IDF:", repr(e)[:120])
        if self.kind == "tfidf":
            self.vec = TfidfVectorizer(token_pattern=r"[a-z0-9]+", stop_words="english",
                                       sublinear_tf=True).fit(indexed_docs)
        self.label = ("all-MiniLM-L6-v2 (384-dim, normalised)" if self.kind == "minilm"
                      else "TF-IDF vectors with cosine similarity (stand-in for dense embeddings)")

    def encode(self, texts):
        if self.kind == "minilm":
            return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=float)
        return self.vec.transform(texts).toarray().astype(float)


def build_index(emb, corpus):
    client = chromadb.PersistentClient(path=STORE)
    try:
        client.delete_collection(COLL)
    except Exception:
        pass
    try:   # cosine distance (Chroma's default is squared Euclidean)
        col = client.create_collection(COLL, configuration={"hnsw": {"space": "cosine"}})
    except Exception:
        col = client.create_collection(COLL, metadata={"hnsw:space": "cosine"})
    vecs = emb.encode([c[2] for c in corpus])
    col.add(ids=[c[0] for c in corpus], embeddings=vecs.tolist(), documents=[c[2] for c in corpus],
            metadatas=[{"category": c[0].split("-")[1]} for c in corpus])
    return col, vecs


def get_collection():
    return chromadb.PersistentClient(path=STORE).get_collection(COLL)


def dense_search(col, emb, query, k=10, where=None):
    """[(doc_id, cosine similarity)] with similarity = 1 - Chroma cosine distance."""
    q = emb.encode([query])
    if np.linalg.norm(q) == 0:      # no known word in the query: no similarity to anything
        return []
    res = col.query(query_embeddings=q.tolist(), n_results=min(k, col.count()), where=where)
    return [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]


class BM25Retriever:
    def __init__(self, corpus):
        self.ids = [c[0] for c in corpus]
        self.bm = BM25Okapi([tokens(c[2]) for c in corpus])

    def search(self, query, k=10):
        s = self.bm.get_scores(tokens(query))
        order = np.argsort(-s, kind="stable")
        return [(self.ids[i], float(s[i])) for i in order[:k] if s[i] > 0]   # positive scores only


def rrf(dense, bm25, k=60, top=10):
    """Reciprocal rank fusion: 1/(k + rank_dense) + 1/(k + rank_bm25)."""
    sc = {}
    for lst in (dense, bm25):
        for r, (d, _) in enumerate(lst, 1):
            sc[d] = sc.get(d, 0.0) + 1.0 / (k + r)
    return sorted(sc.items(), key=lambda t: (-t[1], t[0]))[:top]


class Reranker:
    NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(self):
        self.model = None
        try:
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder(self.NAME, local_files_only=not _online())
        except Exception as e:
            print("Cross-encoder not available:", repr(e)[:120])

    @property
    def available(self):
        return self.model is not None

    def rerank(self, query, candidates, text_of):
        if not self.available:
            return [d for d, _ in candidates]
        scores = self.model.predict([(query, text_of[d]) for d, _ in candidates])
        order = np.argsort(-np.asarray(scores), kind="stable")
        return [candidates[i][0] for i in order]