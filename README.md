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
- T5 Query Rewriting
- NLTK
- Pandas

## Dataset

MS MARCO Passage Ranking dataset (8.8M passages) — available at [microsoft.github.io/msmarco](https://microsoft.github.io/msmarco/).

> Dataset not included due to size. Download `collection.tsv` and place in the project root.

## Files

| File | Description |
|------|-------------|
| `Baseline Code.py` | BM25 baseline retrieval implementation |
| `Advanced Method Code.py` | Full pipeline — BM25 + MonoT5 re-ranking |
| `Query ReWriting.py` | T5-based query rewriting for conversational context |
| `queries_train.csv` | Training queries |
| `TREC_RUNFILE.txt` | TREC-format evaluation output |
| `Final_DAT640___Group_1.pdf` | Full project report |

## How to Run

```bash
pip install rank-bm25 transformers torch pandas nltk

# Run baseline
python "Baseline Code.py"

# Run full pipeline with re-ranking
python "Advanced Method Code.py"

# Run query rewriting
python "Query ReWriting.py"
```
