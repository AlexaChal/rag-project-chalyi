import json
import re
from pathlib import Path
from rank_bm25 import BM25Okapi
from search import search as dense_search

CHUNKS_PATH = Path("data/processed/chunks.jsonl")
RRF_K = 60


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def load_chunks() -> list[dict]:
    chunks = []
    with CHUNKS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


_CHUNKS_CACHE = None
_BM25_CACHE = None


def get_bm25_index() -> tuple[list[dict], BM25Okapi]:
    global _CHUNKS_CACHE, _BM25_CACHE
    if _CHUNKS_CACHE is None or _BM25_CACHE is None:
        _CHUNKS_CACHE = load_chunks()
        corpus_tokens = [tokenize(c["text"]) for c in _CHUNKS_CACHE]
        _BM25_CACHE = BM25Okapi(corpus_tokens)
    return _CHUNKS_CACHE, _BM25_CACHE


def bm25_search(query: str, top_k: int = 5) -> list[dict]:
    chunks, bm25 = get_bm25_index()
    q_tokens = tokenize(query)
    scores = bm25.get_scores(q_tokens)
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

    hits = []
    for rank, idx in enumerate(top_indices, 1):
        c = chunks[idx]
        hits.append(
            {
                "rank": rank,
                "chunk_id": c["chunk_id"],
                "arxiv_id": c["arxiv_id"],
                "title": c["title"],
                "score": round(float(scores[idx]), 4),
                "text": c["text"],
            }
        )
    return hits


def hybrid_rrf_search(query: str, top_k: int = 5, pool_size: int = 20, k: int = RRF_K) -> list[dict]:
    dense_hits = dense_search(query, top_k=pool_size)
    sparse_hits = bm25_search(query, top_k=pool_size)

    rrf_scores: dict[str, float] = {}
    doc_map: dict[str, dict] = {}

    for rank, h in enumerate(dense_hits, 1):
        cid = h["chunk_id"]
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank)
        doc_map[cid] = h

    for rank, h in enumerate(sparse_hits, 1):
        cid = h["chunk_id"]
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank)
        if cid not in doc_map:
            doc_map[cid] = h

    ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    results = []
    for rank, (cid, score) in enumerate(ranked, 1):
        item = dict(doc_map[cid])
        item["rank"] = rank
        item["rrf_score"] = round(score, 5)
        results.append(item)
    return results


def compare_retrievers(queries: list[str], top_k: int = 3) -> None:
    for q in queries:
        print(f"=== Запит: {q} ===")
        d_hits = dense_search(q, top_k=top_k)
        b_hits = bm25_search(q, top_k=top_k)
        r_hits = hybrid_rrf_search(q, top_k=top_k)

        print("  Dense top-3:")
        for h in d_hits:
            print(f"    #{h['rank']} {h['chunk_id']} (sim={h['similarity']}) | {h['title'][:60]}")

        print("  BM25 top-3:")
        for h in b_hits:
            print(f"    #{h['rank']} {h['chunk_id']} (bm25={h['score']}) | {h['title'][:60]}")

        print("  Hybrid RRF (k=60) top-3:")
        for h in r_hits:
            print(f"    #{h['rank']} {h['chunk_id']} (rrf={h['rrf_score']}) | {h['title'][:60]}")
        print()


if __name__ == "__main__":
    sample_queries = [
        "How does a contextual-bandit approach improve personalized news article recommendation?",
        "What is local component analysis and how is it used?",
        "Wirtinger's calculus in general Hilbert spaces",
        "CHAID based performance prediction model in educational data mining",
    ]
    compare_retrievers(sample_queries, top_k=3)