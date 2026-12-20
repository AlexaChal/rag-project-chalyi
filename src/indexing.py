import json
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

CHUNKS_PATH = Path("data/processed/chunks.jsonl")
CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "arxiv_chunks"
MODEL_NAME = "all-MiniLM-L6-v2"
BATCH_SIZE = 128


def get_dir_size_mb(path: Path) -> float:
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total / (1024 * 1024), 2)


def load_chunks() -> list[dict]:
    chunks = []
    with CHUNKS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def build_index() -> None:
    chunks = load_chunks()
    print(f"Завантажено чанків: {len(chunks)}")

    model = SentenceTransformer(MODEL_NAME)
    texts = [c["text"] for c in chunks]
    ids = [c["chunk_id"] for c in chunks]
    metadatas = [
        {
            "arxiv_id": c["arxiv_id"],
            "chunk_index": int(c["chunk_index"]),
            "title": c["title"],
            "categories": c["categories"],
        }
        for c in chunks
    ]

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    existing = [col.name for col in client.list_collections()]
    if COLLECTION_NAME in existing:
        client.delete_collection(name=COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    for i in range(0, len(chunks), BATCH_SIZE):
        end = i + BATCH_SIZE
        collection.add(
            ids=ids[i:end],
            documents=texts[i:end],
            embeddings=embeddings[i:end].tolist(),
            metadatas=metadatas[i:end],
        )

    dim = int(embeddings.shape[1])
    disk_mb = get_dir_size_mb(CHROMA_DIR)

    print(f"Модель ембедингів: {MODEL_NAME}")
    print(f"Кількість векторів у індексі: {collection.count()}")
    print(f"Розмірність вектора: {dim}")
    print(f"Розмір індексу на диску (МБ): {disk_mb}")
    print(f"Шлях до індексу: {CHROMA_DIR}")


if __name__ == "__main__":
    build_index()