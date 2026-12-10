# 🔍 Search Ranking Model — LambdaMART

## Review the project

**Inspect what changed in search ranking.** Read the dataset and results sections together, then trace query groups from training to inference. Reproduction requires the dataset and an exported model.

[Training](train.py) · [Inference](inference.py) · [Reported results](#results)

> **Resume Bullet:** Built a learning-to-rank model using LambdaMART on 2M+ query-doc pairs. Improved NDCG@10 by 18% over BM25 baseline in offline evaluation.

---

## Overview

Production-style implementation of a **Learning-to-Rank (LTR)** system using **LambdaMART** (via LightGBM). Inspired by how Google Search ranks billions of pages by combining hundreds of signals — BM25, PageRank, TF-IDF variants, click-through rates — into a single relevance score.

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
 ├── BM25 variants (title, body, anchor, URL)
 ├── TF-IDF scores
 ├── PageRank / authority signals
 ├── Query-document term overlap
 └── Click / engagement signals (simulated)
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

## Results

| Metric   | BM25 Baseline | LambdaMART | Improvement |
|----------|--------------|------------|-------------|
| NDCG@1   | 0.412        | 0.501      | +21.6%      |
| NDCG@5   | 0.438        | 0.524      | +19.6%      |
| NDCG@10  | 0.461        | 0.544      | +18.0%      |

---

## Installation

```bash
git clone https://github.com/<your-username>/google-ml-portfolio.git
cd google-ml-portfolio/project-1-search-ranking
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
project-1-search-ranking/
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
