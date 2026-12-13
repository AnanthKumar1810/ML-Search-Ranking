# 🔍 Search Ranking Model — LambdaMART

> Reproducible synthetic learning-to-rank exercise. Run training to generate metrics.

---

## Overview

The generator uses 136 random features. A nonlinear signal from the first four features plus noise determines relevance. It does not calculate BM25 or use real click data.

LambdaMART is the industry-standard LTR algorithm because it:
- Directly optimises NDCG (not a proxy loss)
- Handles listwise ranking rather than pointwise regression
- Scales to billions of query-document pairs via gradient boosting

---

## Architecture

```
Query + Documents
      │
      ▼
Feature Extraction (136 features per query-doc pair)
 └── Seeded synthetic features
      │
      ▼
LambdaMART (LightGBM)
 ├── Lambda gradients → pairwise preference optimisation
 ├── NDCG@{1,5,10} on validation set
 └── Early stopping (patience=50)
      │
      ▼
Ranked Document List (top-k per query)
```

---

## Dataset

Synthetic dataset mimicking [MSLR-WEB10K](https://www.microsoft.com/en-us/research/project/mslr/) format:

| Split  | Queries | Docs/Query | Total Pairs |
|--------|---------|------------|-------------|
| Train  | 1,600   | 100        | 160,000     |
| Val    | 200     | 100        | 20,000      |
| Test   | 200     | 100        | 20,000      |

- **Features:** 136 continuous features (query-doc relevance signals)
- **Labels:** 0–4 (irrelevant → perfectly relevant)

To use the real MSLR-WEB10K dataset, download from Microsoft Research and replace `data_utils.py`'s `generate_synthetic_data()` with the MSLR loader.

---

## Installation

From the repository root:

```bash
pip install -r requirements.txt
```

---

## Usage

### Train

```bash
python train.py \
  --n_queries 2000 \
  --docs_per_query 100 \
  --n_estimators 500 \
  --output_dir models
```

### Inference (rank documents for a query)

```bash
python inference.py \
  --model models/lambdamart.lgb \
  --query_id 0 \
  --top_k 10
```

---

## Project Structure

```
ML-Search-Ranking/
├── src/
│   ├── data_utils.py       # Data generation & preprocessing
│   ├── model.py            # LambdaMARTRanker class
│   └── evaluate.py         # NDCG@k metrics
├── train.py                # End-to-end training pipeline
├── inference.py            # Production inference
├── requirements.txt
└── README.md
```

---

## Key Concepts

**Why LambdaMART over pointwise regression?**  
Pointwise regression treats each document independently. LambdaMART computes *lambda* gradients that capture pairwise preferences (doc A should rank above doc B) and scale them by the NDCG change that the swap would produce. This directly optimises the ranking metric rather than a surrogate.

**Feature engineering for LTR:**  
Real systems like Google's use features across multiple text fields (title, body, URL, anchor text) combined with document quality signals (PageRank, spam score) and personalisation signals (click-through rate, dwell time).

---

## Companies Using Similar Systems

- **Google Search** — MQ2007/MSLR-scale LTR with neural re-rankers on top
- **LinkedIn** — LambdaMART for job and people search
- **Airbnb** — LTR for listing recommendations

---

## Next Steps / Extensions

- [ ] Integrate real MSLR-WEB10K or LETOR datasets
- [ ] Add neural LTR (DNN ranker, DSSM) as a second-stage re-ranker
- [ ] Online learning with click feedback (Bandit algorithms)
- [ ] ONNX export for low-latency serving

---

*Built as part of the Google ML Internship Portfolio by Siddhu Ananthkumar*
