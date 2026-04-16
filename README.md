# Conversational Document Retrieval (BM25 + MonoT5)

**University of Stavanger — Information Retrieval and Text Mining (DAT640)**

## Overview

Built a multi-stage retrieval pipeline on the MS MARCO corpus (8.8M passages) combining BM25 for initial candidate retrieval, MonoT5 for neural re-ranking, and hybrid T5 query rewriting for conversational context. Improved NDCG@3 from **0.098 to 0.274** over the BM25 baseline.

## Pipeline

```
Query → T5 Query Rewriting → BM25 (First-stage Retrieval) → MonoT5 Re-ranking → Ranked Results
```

## Results

| Method | NDCG@3 |
|--------|--------|
| BM25 Baseline | 0.098 |
| BM25 + MonoT5 Re-ranking | **0.274** |
| Improvement | +180% |

## Tech Stack

- Python
- BM25 (rank_bm25)
- MonoT5 (Hugging Face Transformers)
- SQLite (inverted index)
- NLTK
- Pandas

## Dataset

MS MARCO Passage Ranking dataset (8.8M passages) — available at [microsoft.github.io/msmarco](https://microsoft.github.io/msmarco/).

> Dataset not included due to size. Download `collection.tsv` and place in the project root.

## Files

| File | Description |
|------|-------------|
| `G1.py` | Full retrieval pipeline with BM25 + inverted index |
| `G1_Group1.py` | Group submission version |
| `new_bm25.py` | Optimized BM25 implementation |
| `draft.ipynb` | Exploration and experimentation notebook |
| `queries_train.csv` | Training queries |
| `Final_DAT640___Group_1.pdf` | Full project report |
| `assignments/` | Individual coursework assignments (A1–A4) |

## Assignments

The `assignments/` folder contains coursework building toward the final pipeline:

- **A1**: Indexing and basic retrieval
- **A2**: Inverted index with SQLite
- **A3**: Re-ranking and evaluation
- **A4**: Final pipeline integration

## How to Run

```bash
pip install rank-bm25 transformers torch pandas nltk sqlitedict

python G1.py
```
