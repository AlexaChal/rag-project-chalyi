import json
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

EVAL_PATH = Path("tests/eval-set.jsonl")
CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "arxiv_chunks"
MODEL_NAME = "all-MiniLM-L6-v2"


def load_eval_set() -> list[dict]:
    items = []
    with EVAL_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def evaluate() -> None:
    eval_set = load_eval_set()
    model = SentenceTransformer(MODEL_NAME)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(name=COLLECTION_NAME)

    hit_5 = 0
    hit_10 = 0

    for item in eval_set:
        query = item["query"]
        target_id = item["relevant_chunk_id"]

        q_emb = model.encode([query], normalize_embeddings=True).tolist()
        results = collection.query(query_embeddings=q_emb, n_results=10)
        retrieved_ids = results["ids"][0]

        if target_id in retrieved_ids[:5]:
            hit_5 += 1
        if target_id in retrieved_ids[:10]:
            hit_10 += 1

        rank = retrieved_ids.index(target_id) + 1 if target_id in retrieved_ids else None
        status = f"rank={rank}" if rank else "MISS"
        print(f"[{status}] {query[:65]} -> {target_id}")

    n = len(eval_set)
    print(f"\nВсього запитів: {n}")
    print(f"Recall@5:  {hit_5}/{n} ({hit_5 / n * 100:.2f}%)")
    print(f"Recall@10: {hit_10}/{n} ({hit_10 / n * 100:.2f}%)")


if __name__ == "__main__":
    evaluate()