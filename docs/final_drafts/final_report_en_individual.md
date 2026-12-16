# CONTEXT-AWARE NEXT-POI RECOMMENDER SYSTEM FOR URBAN TOURISM IN NEW YORK CITY

**HANOI UNIVERSITY OF SCIENCE AND TECHNOLOGY -- SCHOOL OF INFORMATION AND COMMUNICATION TECHNOLOGY**  
**Course:** IT4613 -- Recommender Systems | **Class Code:** `172918`  
**Instructor:** Assoc. Prof. Nguyen Thi Kim Anh  
**Author:** Nguyen Thanh Long -- `20235142`  
**Git Branches:** `archive/v1-baseline` (v1) & `feat/recsys-v2-upgrades` (v2)  
**Date:** Hanoi -- December 2026

---

## Acknowledgements

I sincerely thank my instructor **Assoc. Prof. Nguyen Thi Kim Anh** (**IT4613 -- Recommender Systems**) for guiding the research methodology and experimental rigor behind the progression of this project from `v1` to `v2`, as well as the SoICT--HUST faculty and the authors of the `Massive-STEPS-New-York` benchmark and course lecture notes.

---

## Abstract

This project builds a context-aware Next-POI Recommender System on `CRUISEResearchGroup/Massive-STEPS-New-York` (`tabular`: `272,368` check-ins, `92,041` trails, `39,113` training POIs), addressing extreme sparsity (`0.048%`), short trails (`58.6%` length `2`), Manhattan candidate crowding (`75.5%`), and `8.89%` unseen venues under strict **full-ranking** evaluation. Version `v2` expands from `8` to **12 models**, adding `TransitionGraph` (flow + PIF + time bins), `LightGCL` (SVD `q=16`), `STSASRecPlus` (pairwise ST-bias + rotation + LA-Softmax), length-adaptive `CoSeRec`, and `ltr_lgbm` v2 (`5`-channel Stage-1 + `30` LambdaRank features).

Across `18,409` held-out test trails, `ltr_lgbm` v2 reaches **Recall@1 = 0.1578 (+79.1%)**, **Recall@10 = 0.3555 (+40.0%)**, **NDCG@10 = 0.2500 (+52.4%)**, and **Coverage@10 = 0.6023** (`p_Holm < 1e-100`), boosting Manhattan by **+56.0%**, cutting top-1% popularity share from `50.66%` (`SASRec`) to **31.03%**, and serving all 12 models on CPU under **150 ms** with TreeSHAP, Switching Hybrid, Constraint Relaxation, and Dynamic Critiquing.

**Keywords:** Next-POI Recommendation, Spatio-Temporal Self-Attention, LightGCL, Transition Graph, Two-Stage LambdaRank, TreeSHAP, IPS/SNIPS, Full-Ranking.

---

## Glossary

**Glossary:** **POI / Next-POI** (Point-of-Interest), **EDA** (Exploratory Data Analysis), **OOV / Cold-Item** (Out-of-Vocabulary venue absent from training), **CF** (Collaborative Filtering), **BPR-MF** (Bayesian Personalized Ranking Matrix Factorization), **LightGCL** (Light Graph Contrastive Learning), **PIF** (Personalized Item Frequency), **Full-Ranking** (catalog-wide evaluation without negative sampling), **LTR** (Learning-to-Rank), **MMR** (Maximal Marginal Relevance), **TreeSHAP** (Tree SHapley Additive exPlanations), **IPS / SNIPS** (Inverse Propensity Scoring / Self-Normalized IPS), **ILD** (Intra-List Diversity), **JSD** (Jensen-Shannon Divergence).

---

## Chapter 1. Introduction

### 1.1 Background and Motivation
In urban map and travel platforms, user check-ins form mobility sequences governed by geography and time of day. A visitor leaving *MoMA* in Midtown Manhattan at 14:00 seeks a cafe or restaurant nearby rather than the *Statue of Liberty* 10 km away. Next-POI recommendation must address four core challenges simultaneously:
1. **Context-dependent sequential dynamics:** Transitions depend on target query hour $h_{\text{next}}$ and travel distance in km.
2. **Extreme spatial clustering:** Central Manhattan has far denser venue concentration than outer boroughs; global-popularity truncation drops nearby local spots.
3. **Severe interaction sparsity and short trails:** User--POI matrix density is only **0.048%**, and **58.6%** of test trails have length 2 (one prior stop), making random cropping or masking harmful.
4. **Cold-start venues and explainability:** **8.89%** of test targets are unseen during training, requiring inductive fallbacks, context switching, and transparent attribution.

### 1.2 Problem Formulation
Given users $\mathcal{U}$ and venues $\mathcal{V}$ with categories $c_v$ and WGS84 coordinates $(\text{lat}_v, \text{lon}_v)$, a query provides an ordered check-in sequence $S = ((p_1, \tau_1), \dots, (p_t, \tau_t))$, user identity $u$, anticipated hour $h_{\text{next}}$, and online constraints ($R_{\max}$, $\mathcal{C}_{\text{pref}}$, $\lambda_{\text{MMR}}$). The goal is to score and rank all 39,113 training POIs under a strict **full-ranking** protocol.

### 1.3 Five Research Questions (RQ1--RQ5)
- **RQ1 (Model Progress & Statistical Rigor):** Do `v2` upgrades (`TransitionGraph`, `LightGCL`, `STSASRecPlus`, `CoSeRec`, `ltr_lgbm` v2) deliver statistically significant, multi-seed stable gains over `v1` on 39,113-POI full-ranking?
- **RQ2 (Component Attribution):** How do context signals and retrieval channels contribute to final performance?
- **RQ3 (Resolving `v1` Bottlenecks):** What caused `Hybrid` Rank-1 regression, `CL4SRec` stagnation, Manhattan's 46.34% Stage-1 recall cap, and `gBCE` gradient instability, and how does `v2` resolve each?
- **RQ4 (Slices, Cold-Start & Audits):** How does the system perform across trail lengths, boroughs, Head/Mid/Tail strata, IPS/SNIPS, Fairness JSD, and 4,608 unseen test POIs?
- **RQ5 (CPU Serving & Explainability):** Can all 12 models serve on CPU under **150 ms** with TreeSHAP, Switching Hybrid, Constraint Relaxation, and Dynamic Critiquing?

---

## Chapter 2. Theoretical Foundations and Related Work

Our `v2` architecture maps directly from the IT4613 course lectures (`Recsys_lecture_note.pdf`) and 2020--2025 RecSys literature:
1. **CF & Graph Contrastive Learning (Ch. 2, 3, 10.5.2):** Beyond `BPR-MF` pairwise optimization, **LightGCL** (ICLR 2023) pairs 2-layer LightGCN propagation with a rank-$q=16$ Truncated SVD global contrastive view to alleviate 0.048% sparsity and popularity bias.
2. **Transition Flows & PIF (Ch. 6.2.3):** Popularity-penalized directed transitions (inspired by lecture p. 102 and **GETNext**, SIGIR 2022) capture city-wide movement flows, while **PIF** (**STAN**, WWW 2021) captures repeat user visits.
3. **Contextual Sequential & Adaptive Contrastive Models (Ch. 6, 9, 10):** **TiSASRec** / **STAN** inject pairwise $(\Delta d_{m,n}, \Delta t_{m,n})$ attention biases; **LSTUR** integrates long-term user profiles; **ROTAN** (KDD 2024) applies target-hour 2D query rotations; **GeoSAN** / **LoTNext** (NeurIPS 2024) combine geo-hard negatives with Logit Adjustment; **CoSeRec** (ICDE 2022) and **SimCSE** preserve short trails via ItemCF-IUF + spatial Insert/Substitute instead of random cropping/masking.
4. **Two-Stage Cascade & Interactive Serving (Ch. 1, 4, 5, 7):** Five-channel retrieval feeding 30-feature **LightGBM LambdaRank**, paired with **Switching Hybrid**, **Constraint Relaxation**, **Dynamic Critiquing & Rocchio**, and **TreeSHAP**.

### Evaluation Metrics and Worked Example
- **Accuracy Metrics:** `Recall@K` ($K \in \{1, 5, 10\}$), `NDCG@K`, `MRR@10`, and `In-Vocab Recall@10` (over the 91.11% in-vocabulary test targets).
  - *Worked Example:* If Query 1 hits the target cafe at **Rank 1** and Query 2 hits the target restaurant at **Rank 4**, then `Recall@1 = 0.500`, `Recall@10 = 1.000`, `NDCG@10 = 0.5 * (1/log2(2) + 1/log2(5)) = 0.7153`, and `MRR@10 = 0.5 * (1 + 0.25) = 0.6250`. Against uniform random guessing (`10/39,113 = 0.000256`), `Recall@10 = 0.3555` is nearly a 1,400x lift.
- **Beyond-Accuracy, Counterfactual & Fairness:** `Coverage@10`, `Novelty@10`, `ILD@10`, `Top1Pct_Pop_Share`, `LongTail_Ratio`, propensity-weighted `SNIPS_NDCG@10`, and `Geo_JSD` / `Category_Exposure_JSD`.

---

## Chapter 3. Dataset, EDA, and Anti-Leakage

### 3.1 Official Splits (`CRUISEResearchGroup/Massive-STEPS-New-York`, `tabular`)

| Split | Check-ins | Trails (>=2) | Users | POIs | Categories | OOV Target Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 190,740 | 64,428 | 6,917 | 39,113 | 569 | 0.00% |
| `validation` | 27,201 | 9,204 | 3,874 | 13,306 | 464 | 9.18% |
| `test` | 54,427 | 18,409 | 6,227 | 20,416 | 502 | 8.89% |
| **Total** | **272,368** | **92,041** | -- | -- | -- | -- |

### 3.2 Key EDA Insights
1. **0.048% matrix density:** `129,137` unique User--POI interactions over `6,917 x 39,113`.
2. **58.6% two-stop trails:** `10,798 / 18,409` test trails have length 2; `5,595` have length 3--4; `2,016` have length >= 5.
3. **75.5% Manhattan clustering:** `13,891` test queries originate in Manhattan vs. `4,518` in outer boroughs.
4. **~7.2% co-missing venue fields:** `13,806` train, `2,017` val, and `4,011` test rows lack `latitude`, `longitude`, and `name`, with 0 missing city coordinates or categories.

![Trajectory Length Distribution](../../artifacts/eda/trajectory_length_dist.png)
![Top NYC Categories](../../artifacts/eda/top_categories.png)
![Spatial Heatmap](../../artifacts/eda/spatial_heatmap.png)

### 3.3 Anti-Leakage Protocol (`src/data/preprocess.py`)
1. Deterministic city-centroid fallback imputation (`has_exact_coords` flag; `"<venue_category> (<venue_city>) #<venue_id>"` naming).
2. Train-only ID mappings (`0=PAD`, `1=OOV`); all unseen val/test POIs map to `1`.
3. Causal cyclical time (`sin/cos`) and backward deltas.
4. Train-only Haversine `BallTree` over 39,113 POIs.
5. Role isolation (`validation` for tuning/LTR; single-shot `test`), verified by `tests/test_data_integrity.py` (15/15 `pytest` pass).

---

## Chapter 4. Methodology and System Architecture

- **Stage 1 -- 5-Channel Retrieval:** Merges Nearest-150 Haversine + Top-150 local pop within 5 km + Top-100 `TransitionGraph` + union of Top-80 `STSASRec+`, Top-60 `CoSeRec`, Top-60 `LightGCL`, Top-60 `SASRec`, Top-40 `CF-BPR` + Top-50 User PIF, raising **validation Stage-1 recall from 46.34% to 60.81%**.
- **Baseline Models (`v1`):** `popularity` (3 km local-global decay), `cf_bpr` (`implicit`, 64 factors), `content_based` (4,096-dim TF-IDF + spatial decay), `sequential` (`SASRec`), `sequential_cl` (`CL4SRec`), `hybrid` (min-max linear blend), and `hybrid_rrf` (`k_rrf = 20`).
- **New `v2` Models:**
  - **`TransitionGraph`:** CSR transitions penalized by `out(u)^0.5 * in(v)^0.35`, 6 four-hour category transitions, PIF, user centroids, and time-slot popularity.
  - **`LightGCL`:** 2-layer LightGCN + rank-16 SVD contrastive view, rebalanced to `cl_weight = 0.02` + **16 BPR negatives** (`val_NDCG@10 = 0.0593`, 222.67 MB VRAM).
  - **`STSASRecPlus`:** Pairwise Haversine/time-delta attention bias, long-term user fusion, target-hour 2D rotation, residual Content Gate, and **LA-Softmax (`la_tau = 0.10`) + 15% GPU-Vectorized Geo-Hard Negatives** (`val_NDCG@10 = 0.1184`, 260.42 MB VRAM; replacing unbalanced 255:1 `gBCE`).
  - **`CoSeRec` v2:** Length-adaptive contrastive learning (`cl_weight = 0.05`, `sim_k = 8`, 508.98 MB VRAM) using ItemCF-IUF + spatial Insert/Substitute + SimCSE for short trails (`len <= 3`).
- **Stage 2 -- `ltr_lgbm` v2:** LightGBM `lambdarank` (`700` trees, `lr = 0.04`, `31` leaves) over **30 features** across Sequential (8), Graph/CF (4), Content/Pop (3), Transition/PIF (6 -- led by `user_poi_pif_log` at 51.54% gain and `lightgcl_rank_inv` at 11.01%), Spatial (3 -- `dist_km` 5.21%), and Context (6).

---

## Chapter 5. Experiments, Results, and Discussion

Trained on a single RTX 3060 6 GB GPU (< 509 MB peak VRAM) and evaluated on 18,409 test trails under full-ranking:

| Model | Version | R@1 | R@5 | R@10 | N@5 | N@10 | MRR@10 | Cov@10 | InVoc R@10 |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `popularity` | Baseline (v1) | 0.0138 | 0.0425 | 0.0648 | 0.0283 | 0.0355 | 0.0266 | 0.0184 | 0.0711 |
| `content_based` | Content (v1) | 0.0022 | 0.0183 | 0.0294 | 0.0106 | 0.0142 | 0.0095 | **0.8190** | 0.0323 |
| `cf_bpr` | Classic CF (v1) | 0.0169 | 0.0545 | 0.0859 | 0.0356 | 0.0457 | 0.0335 | 0.2135 | 0.0943 |
| **`lightgcl`** | **Graph CL (v2)** | 0.0144 | 0.0681 | 0.1251 | 0.0409 | **0.0590** | 0.0393 | 0.3940 | 0.1373 |
| `sequential` (`SASRec`) | Seq (v1) | 0.0259 | 0.1225 | 0.1626 | 0.0771 | 0.0901 | 0.0674 | 0.3616 | 0.1785 |
| `sequential_cl` (`CL4SRec`) | Seq CL (v1) | 0.0253 | 0.1225 | 0.1600 | 0.0768 | 0.0890 | 0.0666 | 0.3537 | 0.1756 |
| **`coserec`** | **Seq CL (v2)** | 0.0595 | 0.1313 | 0.1649 | 0.0971 | **0.1080** | 0.0903 | 0.4193 | 0.1809 |
| **`st_sasrec_plus`** | **Seq ST (v2)** | 0.0671 | 0.1461 | 0.1821 | 0.1088 | **0.1205** | 0.1012 | 0.4132 | 0.1998 |
| `hybrid` (Weighted) | Hybrid (v1) | 0.0121 | 0.1467 | 0.1989 | 0.0836 | 0.1006 | 0.0697 | 0.4297 | 0.2183 |
| `hybrid_rrf` | Hybrid (v1) | 0.0148 | 0.1334 | 0.1740 | 0.0781 | 0.0913 | 0.0652 | 0.3729 | 0.1910 |
| **`transition_graph`** | **Flow+PIF (v2)** | 0.1141 | 0.2460 | 0.3068 | 0.1825 | **0.2021** | 0.1696 | 0.5540 | 0.3367 |
| `ltr_lgbm` v1 *(snapshot)* | Stage-2 LTR (v1) | 0.0881 | 0.2022 | 0.2539 | 0.1473 | 0.1641 | 0.1361 | 0.4520 | 0.2787 |
| **`ltr_lgbm` v2** | **Stage-2 LTR (v2)** | **0.1578** | **0.2951** | **0.3555** | **0.2305** | **0.2500** | **0.2170** | 0.6023 | **0.3902** |

![Benchmark Comparison](../../artifacts/benchmark_comparison.png)
![v1 vs v2 Comparison](../../artifacts/experiments/v1_vs_v2_comparison.png)

- **Bootstrap & 3-Seed Stability:** `ltr_lgbm` v2 improves over v1 by **+0.0859 NDCG@10** (`[0.0819, 0.0901]`, `p_Holm < 1e-100`); 3-seed stability reaches `0.2510 +/- 0.0059`. Every `v2` upgrade (`st_sasrec_plus`, `coserec`, `lightgcl`, `transition_graph`) passes `p_Holm <= 2.53e-20`.
- **Ablations & Honest Negatives:** Removing TF-IDF content from linear `Hybrid` improves `NDCG@10` (`0.1006 -> 0.1043`); `sasrec_id_only` beats `sasrec_full` on `R@10` (`0.1720` vs `0.1626`); `gBCE` (`0.0806`) and high `cl_weight=0.2` (`0.0176`) confirmed loss-balance pitfalls prior to `v2` fixes.
- **Slices (Manhattan Bottleneck Solved):** `ltr_lgbm` v2 gains **+56.0% NDCG@10** in Manhattan (`0.1448 -> 0.2259`), +50.8% on short trails (`0.1579 -> 0.2381`), +55.5% on medium trails (`0.2518`), +52.0% on long trails (`0.3087`), and +45.1% in outer boroughs (`0.3240`).
- **Head/Mid/Tail, SNIPS, Fairness & Cold-Item:** `lightgcl` achieves **11.7x** higher Tail `Recall@10` than `cf_bpr` (`0.1129` vs `0.0097`); `ltr_lgbm` v2 reaches `SNIPS_NDCG@10 = 0.2078`, lowers Top-1% share to **31.03%**, boosts Long-Tail share to **20.87%**, keeps Manhattan prediction share at **76.59%** (GT `75.46%`), and surfaces **490/569** categories. On 4,608 unseen POIs, `st_plus_inductive_spatial` achieves `NDCG@10 = 0.1188` and highest coverage (`0.9201`).
- **Case Studies:** On Brooklyn trail `2013_1024340`, `ltr_lgbm` places *JP Bridal Shop* at Rank #1; on dense Midtown trail `2013_1014086`, niche *Industry Bar* is outranked by nearby high-volume Midtown landmarks.

![Ablation Chart](../../artifacts/experiments/ablation_chart.png)
![Slice Performance](../../artifacts/experiments/slice_performance.png)
![Head Mid Tail](../../artifacts/experiments/head_mid_tail_chart.png)
![Accuracy vs Novelty](../../artifacts/experiments/accuracy_vs_novelty.png)

---

## Chapter 6. Experimental Web Prototype

`app/backend/recommender_service.py` serves all 12 models purely on CPU under **150 ms** by pre-caching embeddings, sharing an 800-candidate retrieval pool, and computing query encodings once per request. The React + Leaflet frontend (`app/frontend/`) embeds inside the *Scores* popup: **TreeSHAP** (`pred_contrib=True`) top-3 per-POI reasons, **Switching Hybrid** (`ltr_v2_full`, `switching_cold_trail`, `switching_cold_gps`), automatic **Constraint Relaxation** (`repair_proposal`), and one-click **Dynamic Critiquing & Rocchio Feedback** (*Closer*, *More Novel*, *Diff Category*, *Similar Vibe*, *Dismiss*).

---

## Chapter 7. Challenges, Contributions, Limitations, and Future Work

| Problem | Root Cause | Solution & Verified Impact |
| --- | --- | --- |
| Manhattan bottleneck (`46.34%` recall) | 15 km filter cut Top-400 by `global_pop` | Nearest-150 Haversine + 5-channel Stage-1 -> **60.81%**, Manhattan `NDCG@10` **+56.0%** |
| `CL4SRec` v1 stalled (`0.0890`) | 58.6% trails have length 2 | Length-adaptive `CoSeRec` (ItemCF-IUF + SimCSE) -> **0.1080 (+21.3%)** |
| Loss skew in `STSASRec+` & `LightGCL` | `gBCE` 255:1 skew; `cl_weight=0.2` vs 1 neg | `LA-Softmax` + 15% geo-hard (`0.1205`); `LightGCL 0.02` + 16 negs (`Tail 11.7x`) |
| 12 models + TreeSHAP on CPU `< 150 ms` | Uncached weights & redundant scoring | Startup CPU cache + shared 800-pool -> **`< 150 ms`** (`15/15 pytest`) |

**Attribution, Limitations & Future Work:** Public `Massive-STEPS-New-York` splits and `PyTorch`, `LightGBM`, `implicit`, `scikit-learn`, `FastAPI`, `React/Leaflet` are used as infrastructure; all custom preprocessing, integrity tests, `TransitionGraph`, `LightGCL`, `STSASRecPlus`, `CoSeRec`, Stage-1/2 `v2`, statistical/fairness audits, and the CPU web prototype were authored and implemented in this repository. Future work targets dense text encoders for unseen venues and multi-city evaluation.

---

## References & Appendix
16 academic references spanning IT4613 lectures, Massive-STEPS, BPR, LightGCN, LightGCL, SASRec, TiSASRec, STAN, GETNext, LSTUR, ROTAN, GeoSAN, LoTNext, CL4SRec, CoSeRec, and LightGBM. Reproduce all results via:
```powershell
.venv\Scripts\python.exe -m src.train --model all
.venv\Scripts\python.exe -m src.evaluation.run_experiments
.venv\Scripts\python.exe -m src.evaluation.statistical_audit
.venv\Scripts\python.exe -m pytest tests/ -v
```
