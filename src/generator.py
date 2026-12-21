import re
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2:3b"

SYSTEM_PROMPT = (
    "You are a precise ML research assistant. Answer the user's question ONLY using the provided context. "
    "Cite sources for every key claim using the exact format [chunk_id], for example [1003.0146::chunk_0]. "
    "If the context does not contain enough information to answer the question, explicitly state that you do not have enough data in the provided abstracts."
)


def build_prompt(query: str, chunks: list[dict]) -> str:
    context_blocks = []
    for c in chunks:
        context_blocks.append(
            f"Source [{c['chunk_id']}] (Title: {c['title']}):\n{c['text']}"
        )
    context_text = "\n\n".join(context_blocks)
    return f"Context:\n{context_text}\n\nQuestion: {query}\n\nAnswer:"


def extract_citations(answer: str, valid_ids: set[str]) -> tuple[list[str], list[str]]:
    found = re.findall(r"\[([0-9a-zA-Z.\-]+::chunk_\d+)\]", answer)
    unique_found = list(dict.fromkeys(found))
    valid = [cid for cid in unique_found if cid in valid_ids]
    invalid = [cid for cid in unique_found if cid not in valid_ids]
    return valid, invalid


def generate_answer(query: str, chunks: list[dict], model: str = MODEL_NAME) -> dict:
    prompt = build_prompt(query, chunks)
    payload = {
        "model": model,
        "system": SYSTEM_PROMPT,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1},
    }

    response = requests.post(OLLAMA_URL, json=payload, timeout=180)
    response.raise_for_status()
    answer = response.json().get("response", "").strip()

    valid_ids = {c["chunk_id"] for c in chunks}
    valid_citations, invalid_citations = extract_citations(answer, valid_ids)

    return {
        "answer": answer,
        "valid_citations": valid_citations,
        "invalid_citations": invalid_citations,
        "has_valid_citation": len(valid_citations) > 0,
    }