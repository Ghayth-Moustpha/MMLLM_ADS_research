"""LightRAG retrieval modules.

MCQ (Sec. 6.3.4): training-split action descriptions encoded with Sentence-BERT
(all-mpnet-base-v2), stored in a FAISS inner-product index over L2-normalised
vectors; query = the sample's own action; top-3 (action, justification) pairs are
inserted as text-only in-context examples. Train samples never retrieve themselves.

Open-ended generation (Sec. 6.5.6): a different retriever, score =
0.7 * cosine(8x8 RGB thumbnail of the first frame, 192-d) + 0.3 * word overlap of the action.
"""

from __future__ import annotations

import math
import re
import time

SBERT_MODEL = "sentence-transformers/all-mpnet-base-v2"


class SbertRetriever:
    def __init__(self, train_recs: list[dict], model_name: str = SBERT_MODEL, device: str | None = None):
        import faiss
        from sentence_transformers import SentenceTransformer

        self.recs = train_recs
        self.model = SentenceTransformer(model_name, device=device)
        emb = self.model.encode([r["action"] for r in train_recs], batch_size=256,
                                normalize_embeddings=True, show_progress_bar=True, convert_to_numpy=True)
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb.astype("float32"))

    def topk_batch(self, recs: list[dict], k: int = 3) -> list[list[int]]:
        """Indices into train_recs, excluding the query clip itself."""
        q = self.model.encode([r["action"] for r in recs], batch_size=256, normalize_embeddings=True,
                              show_progress_bar=True, convert_to_numpy=True).astype("float32")
        _, idx = self.index.search(q, k + 1)
        out = []
        for r, row in zip(recs, idx):
            hits = [int(i) for i in row if i >= 0 and self.recs[int(i)]["clip"] != r["clip"]]
            out.append(hits[:k])
        return out

    def query_latency(self, recs: list[dict], k: int = 3, n: int = 200) -> dict:
        """Single-query retrieval latency (encode one action + index search), thesis L8836-8838: <10 ms."""
        ts = []
        for r in recs[:n]:
            t = time.perf_counter()
            q = self.model.encode([r["action"]], normalize_embeddings=True, show_progress_bar=False,
                                  convert_to_numpy=True).astype("float32")
            self.index.search(q, k + 1)
            ts.append(1000 * (time.perf_counter() - t))
        return {**latency_stats(ts), "device": str(getattr(self.model, "device", ""))}


def latency_stats(ts: list[float]) -> dict:
    """mean / p95 (nearest rank) / n of a list of latencies in ms."""
    if not ts:
        return {"mean_ms": None, "p95_ms": None, "n": 0}
    s = sorted(ts)
    return {"mean_ms": sum(s) / len(s), "p95_ms": s[max(0, math.ceil(0.95 * len(s)) - 1)], "n": len(s)}


def _words(s: str) -> set[str]:
    return set(re.findall(r"[a-z]+", s.lower()))


def _cos(a: list[float], b: list[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0


def color_signature(img) -> list[float]:
    """192-d descriptor: the frame resized to 8x8 RGB, values in [0,1]."""
    small = img.convert("RGB").resize((8, 8))
    return [c / 255.0 for px in small.getdata() for c in px]


def open_ended_topk_batch(queries: list[dict], pool: list[dict], k: int = 3, w_color: float = 0.7,
                          w_text: float = 0.3) -> list[list[int]]:
    """Vectorised colour-signature (cosine) + action word-overlap (Jaccard) retrieval."""
    import numpy as np

    P = np.asarray([r["color_sig"] for r in pool], dtype=np.float32)
    P /= np.linalg.norm(P, axis=1, keepdims=True) + 1e-8
    vocab = {w: i for i, w in enumerate(sorted(set().union(*(_words(r["action"]) for r in pool))))}

    def bow(s):
        v = np.zeros(len(vocab), dtype=np.float32)
        for w in _words(s):
            if w in vocab:
                v[vocab[w]] = 1
        return v

    W = np.stack([bow(r["action"]) for r in pool])
    w_sz = W.sum(1)
    pool_clips = np.asarray([r["clip"] for r in pool])
    out = []
    for q in queries:
        c = np.asarray(q["color_sig"], dtype=np.float32)
        c /= np.linalg.norm(c) + 1e-8
        qb = bow(q["action"])
        q_sz = len(_words(q["action"]))  # OOV words still count in the union
        inter = W @ qb
        union = w_sz + q_sz - inter
        jac = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
        score = w_color * (P @ c) + w_text * jac
        score[pool_clips == q["clip"]] = -np.inf
        out.append([int(i) for i in np.argsort(-score, kind="stable")[:k]])
    return out


def open_ended_topk(query: dict, pool: list[dict], k: int = 3, w_color: float = 0.7,
                    w_text: float = 0.3) -> list[int]:
    """Reference (pure-Python) implementation, used in tests."""
    qa = _words(query["action"])
    scored = []
    for i, r in enumerate(pool):
        if r["clip"] == query["clip"]:
            continue
        ra = _words(r["action"])
        jac = len(qa & ra) / len(qa | ra) if qa | ra else 0.0
        scored.append((-(w_color * _cos(query["color_sig"], r["color_sig"]) + w_text * jac), i))
    scored.sort()
    return [i for _, i in scored[:k]]
