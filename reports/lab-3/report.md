# Звіт до лабораторної роботи № 3
**Тема:** Розроблення RAG-системи. Векторні представлення даних

## 1. Характеристики векторного індексу
- **Модель ембедингів:** `all-MiniLM-L6-v2` (`sentence-transformers`)
- **Кількість векторів у індексі:** 2 002
- **Розмірність вектора:** 384
- **Векторне сховище:** Chroma DB (метрика `cosine`, індекс HNSW)
- **Розмір індексу на диску:** 23,1 МБ (`chroma_db/`)

## 2. Приклад CLI-пошуку
Команда запуску:
```bash
python src/search.py "contextual bandit personalized news recommendation"
```

Результати (`top-5`):

| Ранг | Chunk ID | Similarity | Назва статті |
|---|---|---|---|
| 1 | `1003.0146::chunk_0` | 0.7460 | a contextual-bandit approach to personalized news article recommendation |
| 2 | `1206.6454::chunk_0` | 0.7150 | hierarchical exploration for accelerating contextual bandits |
| 3 | `1005.5197::chunk_0` | 0.6082 | ranked bandits in metric spaces: learning optimally diverse rankings over large document collections |
| 4 | `1204.5721::chunk_0` | 0.5929 | regret analysis of stochastic and nonstochastic multi-armed bandit problems |
| 5 | `1210.4839::chunk_0` | 0.5872 | leveraging side observations in stochastic bandits |

## 3. Оцінювання якості пошуку
Оцінювання проведено на наборі `tests/eval-set.jsonl` (20 пар «запит — релевантний чанк»).

- **Recall@5:** 19/20 (**95,00%**)
- **Recall@10:** 20/20 (**100,00%**)
- **Запити з рангом 1:** 19 із 20

Єдиний запит, що не потрапив до `top-5`: *«What is local component analysis and how is it used?»* (`1109.0093::chunk_0`), який отримав **`rank=6`**. Причиною є коротка та загальна назва статті, що семантично перетинається з іншими роботами щодо компонентного аналізу та зниження розмірності.