import sys
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "arxiv_chunks"
MODEL_NAME = "all-MiniLM-L6-v2"


def search(query: str, top_k: int = 5) -> list[dict]:
    model = SentenceTransformer(MODEL_NAME)
    query_embedding = model.encode([query], normalize_embeddings=True).tolist()

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(name=COLLECTION_NAME)

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    hits = []
    for i in range(len(results["ids"][0])):
        distance = results["distances"][0][i]
        similarity = round(1.0 - float(distance), 4)
        hits.append(
            {
                "rank": i + 1,
                "chunk_id": results["ids"][0][i],
                "arxiv_id": results["metadatas"][0][i]["arxiv_id"],
                "title": results["metadatas"][0][i]["title"],
                "similarity": similarity,
                "text": results["documents"][0][i],
            }
        )
    return hits


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Використання: python src/search.py "ваш запит"')
        sys.exit(1)

    user_query = " ".join(sys.argv[1:])
    print(f"Запит: {user_query}\n")
    for hit in search(user_query, top_k=5):
        preview = hit["text"][:220].replace("\n", " ")
        print(f"#{hit['rank']} | similarity={hit['similarity']} | {hit['chunk_id']}")
        print(f"   Назва: {hit['title']}")
        print(f"   Фрагмент: {preview}...\n")