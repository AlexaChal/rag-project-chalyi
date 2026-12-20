import json
import random
import re
from collections import Counter
from pathlib import Path
import pandas as pd
from bs4 import BeautifulSoup

PARQUET_PATH = Path("data/raw/arxiv_cs_from2010to2024-01-01.parquet")
RAW_OUTPUT = Path("data/raw/raw_papers.jsonl")
CHUNKS_OUTPUT = Path("data/processed/chunks.jsonl")
SAMPLE_OUTPUT = Path("reports/lab-2/sample_10_docs.txt")

TARGET_CATEGORIES = ("cs.lg", "cs.cl")
LIMIT = 2000
MIN_CHARS = 100
CHUNK_SIZE_WORDS = 300
OVERLAP_WORDS = 45

STOP_WORDS = {
    "the", "and", "of", "to", "in", "a", "for", "is", "on", "that",
    "with", "as", "by", "are", "this", "we", "an", "from", "be", "at",
    "or", "which", "can", "it", "our", "have", "has", "not", "their",
    "its", "also", "been", "more", "than", "between", "such", "these",
    "was", "were", "into", "using", "used", "based", "two", "one",
    "both", "all", "new", "show", "method", "paper", "propose", "proposed",
}


def fetch_raw_data() -> list[dict]:
    df = pd.read_parquet(PARQUET_PATH)
    RAW_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    records = []

    with RAW_OUTPUT.open("w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            categories = str(row.get("categories") or "")
            if not any(cat in categories.lower() for cat in TARGET_CATEGORIES):
                continue

            abstract = str(row.get("abstract") or "").strip()
            if not abstract or abstract.lower() == "nan":
                continue

            record = {
                "arxiv_id": str(row.get("id") or ""),
                "title": str(row.get("title") or "").strip(),
                "categories": categories,
                "abstract": abstract,
            }
            records.append(record)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

            if len(records) >= LIMIT:
                break

    print(f"Збережено сирих документів: {len(records)} -> {RAW_OUTPUT}")
    return records


def clean_text(text: str) -> str:
    text = text.encode("utf-8", errors="ignore").decode("utf-8")
    text = BeautifulSoup(text, "html.parser").get_text(separator=" ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def chunk_words(text: str, chunk_size: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = chunk_size - overlap
    chunks = []
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + chunk_size])
        if chunk:
            chunks.append(chunk)
        if i + chunk_size >= len(words):
            break
    return chunks


def process_and_save() -> None:
    raw_records = fetch_raw_data()
    cleaned_records = []

    for rec in raw_records:
        cleaned_abstract = clean_text(rec["abstract"])
        cleaned_title = clean_text(rec["title"])
        if len(cleaned_abstract) < MIN_CHARS:
            continue
        cleaned_records.append(
            {
                "arxiv_id": rec["arxiv_id"],
                "title": cleaned_title,
                "categories": rec["categories"],
                "text": f"{cleaned_title}. {cleaned_abstract}".strip(),
            }
        )

    CHUNKS_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    all_chunks = []
    total_words_in_chunks = 0
    word_counter = Counter()

    with CHUNKS_OUTPUT.open("w", encoding="utf-8") as f:
        for doc in cleaned_records:
            doc_chunks = chunk_words(doc["text"], CHUNK_SIZE_WORDS, OVERLAP_WORDS)
            for idx, chunk_text in enumerate(doc_chunks):
                words = re.findall(r"[a-zA-Z]{3,}", chunk_text.lower())
                word_counter.update(w for w in words if w not in STOP_WORDS)
                total_words_in_chunks += len(chunk_text.split())

                chunk_obj = {
                    "chunk_id": f"{doc['arxiv_id']}::chunk_{idx}",
                    "arxiv_id": doc["arxiv_id"],
                    "chunk_index": idx,
                    "title": doc["title"],
                    "categories": doc["categories"],
                    "text": chunk_text,
                }
                all_chunks.append(chunk_obj)
                f.write(json.dumps(chunk_obj, ensure_ascii=False) + "\n")

    avg_chunk_words = (
        round(total_words_in_chunks / len(all_chunks), 2) if all_chunks else 0
    )

    SAMPLE_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    random.seed(42)
    sample_docs = random.sample(cleaned_records, min(10, len(cleaned_records)))
    with SAMPLE_OUTPUT.open("w", encoding="utf-8") as f:
        for i, doc in enumerate(sample_docs, 1):
            f.write(f"=== Документ {i}: {doc['arxiv_id']} ({doc['categories']}) ===\n")
            f.write(f"{doc['text']}\n\n")

    print(f"Документів до очищення: {len(raw_records)}")
    print(f"Документів після очищення: {len(cleaned_records)}")
    print(f"Кількість чанків: {len(all_chunks)}")
    print(f"Середній розмір чанка (слів): {avg_chunk_words}")
    print(f"Файл чанків: {CHUNKS_OUTPUT}")
    print(f"Вибірка 10 документів для перевірки: {SAMPLE_OUTPUT}")
    print("Топ-20 слів:")
    for word, count in word_counter.most_common(20):
        print(f"  {word}: {count}")


if __name__ == "__main__":
    process_and_save()