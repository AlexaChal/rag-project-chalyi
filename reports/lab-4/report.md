# Звіт до лабораторної роботи № 4
**Тема:** Розроблення RAG-системи. Алгоритми пошуку

## 1. Реалізовані компоненти
- **`src/search.py`:** щільний векторний пошук (Dense) у Chroma DB.
- **`src/hybrid_search.py`:** розріджений пошук BM25 (`rank_bm25`) та гібридне злиття Reciprocal Rank Fusion (RRF, `k=60`).
- **`src/generator.py`:** генерація відповіді локальною моделлю `llama3.2:3b` через Ollama API (`http://localhost:11434/api/generate`, `temperature=0.1`) та валідація цитат `[chunk_id]`.
- **`src/cli.py`:** наскрізний CLI-інтерфейс із використанням гібридного пошуку та перевірки цитат.

## 2. Порівняння алгоритмів пошуку (Dense vs BM25 vs Hybrid RRF)

| Запит | Dense top-3 (`sim`) | BM25 top-3 (`score`) | Hybrid RRF (`k=60`) top-3 |
|---|---|---|---|
| How does a contextual-bandit approach improve personalized news article recommendation? | #1 `1003.0146::chunk_0` (0.7743)<br>#2 `1206.6454::chunk_0` (0.7205)<br>#3 `1005.5197::chunk_0` (0.6523) | #1 `1003.0146::chunk_0` (42.644)<br>#2 `1206.6454::chunk_0` (29.7758)<br>#3 `1205.2618::chunk_0` (22.2546) | #1 `1003.0146::chunk_0` (0.03279)<br>#2 `1206.6454::chunk_0` (0.03226)<br>#3 `1205.2618::chunk_0` (0.0308) |
| What is local component analysis and how is it used? | #1 `1109.1355::chunk_0` (0.4207)<br>#2 `1206.4560::chunk_0` (0.4059)<br>#3 `1011.5209::chunk_0` (0.4051) | #1 `1105.0540::chunk_0` (18.4947)<br>#2 `1108.4551::chunk_0` (18.4595)<br>#3 `0803.0924::chunk_0` (18.1373) | #1 `1206.4560::chunk_0` (0.03041)<br>#2 `1109.0093::chunk_0` (0.02964)<br>#3 `1002.2050::chunk_0` (0.02944) |
| Wirtinger's calculus in general Hilbert spaces | #1 `1005.5170::chunk_0` (0.8871)<br>#2 `1005.0902::chunk_0` (0.4745)<br>#3 `1205.1928::chunk_0` (0.4706) | #1 `1005.5170::chunk_0` (43.5761)<br>#2 `1005.0902::chunk_0` (22.3123)<br>#3 `1005.0897::chunk_0` (21.1278) | #1 `1005.5170::chunk_0` (0.03279)<br>#2 `1005.0902::chunk_0` (0.03226)<br>#3 `1106.4075::chunk_0` (0.03125) |
| CHAID based performance prediction model in educational data mining | #1 `1002.1144::chunk_0` (0.7597)<br>#2 `1203.3832::chunk_0` (0.5771)<br>#3 `1211.6340::chunk_0` (0.5552) | #1 `1002.1144::chunk_0` (29.2961)<br>#2 `1203.3832::chunk_0` (23.4923)<br>#3 `1211.6340::chunk_0` (15.4772) | #1 `1002.1144::chunk_0` (0.03279)<br>#2 `1203.3832::chunk_0` (0.03226)<br>#3 `1211.6340::chunk_0` (0.03175) |

На запитах № 1, № 3 та № 4 усі три алгоритми стабільно вивели цільовий документ на 1-ше місце. На складному запиті № 2 («local component analysis») ані Dense, ані BM25 не повернули цільовий чанк `1109.0093::chunk_0` у top-3, проте **Hybrid RRF (k=60)** підняв його на **2-ге місце** (`rrf=0.02964`)[cite: 48, 49].

## 3. Результати тестування наскрізної генерації

| Тип запиту | Запит | Топ-1 джерело | Валідні цитати | Статус |
|---|---|---|---|---|
| Релевантний | How does a contextual-bandit approach improve personalized news article recommendation? | `1003.0146::chunk_0` (`sim=0.7743`) | `['1003.0146::chunk_0']` | Успішна відповідь за контекстом (`True`) |
| Поза корпусом | What is the recipe for traditional Ukrainian borscht? | `cs/0402055::chunk_0` (`sim=0.2821`) | `[]` | Коректна відмова через брак даних (`False`) |