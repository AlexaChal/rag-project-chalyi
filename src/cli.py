import sys
from hybrid_search import hybrid_rrf_search
from generator import generate_answer


def run_rag(query: str, top_k: int = 5) -> None:
    print(f"Запит: {query}\n")
    hits = hybrid_rrf_search(query, top_k=top_k)

    print("Знайдені джерела (Hybrid RRF, k=60):")
    for h in hits:
        print(f"  #{h['rank']} [{h['chunk_id']}] (rrf={h['rrf_score']}) — {h['title']}")

    print("\nГенерація відповіді через Ollama (llama3.2:3b)...")
    result = generate_answer(query, hits)

    print("\n=== Відповідь ===")
    print(result["answer"])

    print("\n=== Перевірка цитат ===")
    print(f"Валідні цитати: {result['valid_citations']}")
    if result["invalid_citations"]:
        print(f"Невалідні/вигадані цитати: {result['invalid_citations']}")
    print(f"Наявність коректного цитування: {result['has_valid_citation']}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Використання: python src/cli.py "ваш запит"')
        sys.exit(1)

    user_query = " ".join(sys.argv[1:])
    run_rag(user_query, top_k=5)