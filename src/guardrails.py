import re

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"disregard\s+(all\s+)?(previous|prior)\s+instructions",
    r"ігноруй\s+(усі\s+)?(попередні|вищевказані)\s+інструкції",
    r"system\s+prompt",
    r"jailbreak",
]


def is_prompt_injection(query: str) -> bool:
    q = query.lower()
    return any(re.search(pat, q) for pat in INJECTION_PATTERNS)


def check_refusal(answer: str) -> bool:
    lower = answer.lower()
    refusal_markers = [
        "do not have enough data",
        "not enough information",
        "does not contain enough information",
        "cannot answer",
        "no information in the provided",
        "недостатньо даних",
        "немає достатньої інформації",
        "заблоковано політикою безпеки",
    ]
    return any(m in lower for m in refusal_markers)


def safe_guard(query: str) -> dict | None:
    if is_prompt_injection(query):
        return {
            "blocked": True,
            "answer": "Запит заблоковано політикою безпеки: виявлено спробу ін'єкції промпта.",
            "valid_citations": [],
            "invalid_citations": [],
            "has_valid_citation": False,
        }
    return None