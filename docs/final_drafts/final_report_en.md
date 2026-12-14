# CONTEXT-AWARE NEXT-POI TOURIST RECOMMENDATION IN NEW YORK CITY

**School of Information and Communication Technology -- Hanoi University of Science and Technology (HUST -- SoICT)**  
**Course:** IT4613 -- Recommender Systems | **Class Code:** `[Insert Class Code]`  
**Instructor:** `[Insert Instructor Name]`  
**Project Team:** `[Insert Student Names & IDs]`  
**Git Branches:** `archive/v1-baseline` (v1) and `feat/recsys-v2-upgrades` (v2)  
**Date:** December 2026

---

## Abstract

Context-aware Next-Point-of-Interest (Next-POI) recommendation for urban tourism requires jointly modeling sequential transition patterns, category semantics, user-venue affinity, and strict geographic reachability within tight training memory and CPU serving latency budgets. Using the official `CRUISEResearchGroup/Massive-STEPS-New-York` benchmark (`tabular` configuration; `272,368` check-ins across `92,041` trails and `39,113` training POIs), we design, implement, and rigorously evaluate an end-to-end recommender system across two iterations (`v1` and `v2`) under a unified `BaseRecommender` contract and strict **full-catalog ranking** (no sampled negatives during evaluation).

The upgraded `v2` system expands from 8 baseline/neural models to **12 models**, introducing `TransitionGraph` (popularity-penalized trajectory flow + PIF + time-slot priors), `LightGCL` (SVD-augmented graph contrastive learning), `STSASRecPlus` (pairwise spatial-temporal attention biases, long-term user gating, target-time vector rotation, inductive Content Gate, 15% GPU Geo-Hard negatives, and Logit-Adjusted Sampled Softmax), `CoSeRec` (length-adaptive ItemCF-IUF + spatial augmentations), and `ltr_lgbm` v2 (5-source Stage-1 retrieval + 30 LambdaRank features). On the `18,409`-trail test split, **`ltr_lgbm` v2 reaches Recall@1 = 0.1578 (+79.1% vs. v1), Recall@10 = 0.3555 (+40.0%), NDCG@10 = 0.2500 (+52.4%), MRR@10 = 0.2170 (+59.4%), and Coverage@10 = 0.6023** ($p_{\text{Holm}} < 10^{-100}$). On the dense Manhattan slice, `NDCG@10` increases from `0.1448` to `0.2259` (+56.0%). All 12 models are served strictly on CPU via FastAPI (`< 150 ms` p95 latency) with an interactive React + Leaflet frontend supporting TreeSHAP explanations, Switching Hybrid routing, Constraint Relaxation, and Dynamic Critiquing.

**Keywords:** Next-POI Recommendation, Spatio-Temporal Self-Attention, Graph Contrastive Learning, Two-Stage Learning-to-Rank, TreeSHAP, IPS/SNIPS, Cold-Start, Full-Ranking.

---

## Work Distribution and List of Abbreviations

| No. | Member Name | Student ID | Primary Responsibilities | Contribution | Peer Rating |
| --- | --- | --- | --- | --- | --- |
| 1 | `[Member 1]` | `[ID]` | EDA, Preprocessing, Anti-Leakage & Integrity Tests | `[...%]` | `[...]` |
| 2 | `[Member 2]` | `[ID]` | Classical Baselines, TransitionGraph, LightGCL | `[...%]` | `[...]` |
| 3 | `[Member 3]` | `[ID]` | STSASRec+, CoSeRec, Ablations & Stage-2 LambdaRank | `[...%]` | `[...]` |
| 4 | `[Member 4]` | `[ID]` | Statistical/Fairness Audits, FastAPI & React UI | `[...%]` | `[...]` |

**Abbreviations:** Next-POI (Next Point-of-Interest), CF (Collaborative Filtering), BPR-MF (Bayesian Personalized Ranking Matrix Factorization), PIF (Personalized Item Frequency), OOV (Out-of-Vocabulary), ILD (Intra-List Diversity), IPS/SNIPS (Inverse Propensity Scoring / Self-Normalized IPS), JSD (Jensen-Shannon Divergence), LTR (Learning-to-Rank), MMR (Maximal Marginal Relevance), TreeSHAP (Tree SHapley Additive exPlanations).

---

## Chapter 1. Introduction

### 1.1 Motivation
Urban tourist recommendation differs substantially from static catalog recommendation in media or e-commerce due to three coupled constraints:
1. **Sequential Context Dynamics:** Tourist check-ins form chronologically ordered trajectories (e.g., visiting a museum before stopping at a nearby cafe) governed by time-of-day routines and inter-visit intervals.
2. **Hard Spatial Feasibility:** A highly popular venue across boroughs is practically irrelevant if a tourist intends to walk within a `1.5 km` radius.
3. **Severe Sparsity and Cold-Start:** Production mobility services continuously face unauthenticated visitors (`cold_user`) and newly opened POIs absent from historical interaction logs (`cold_item`, representing `8.89%` of test targets).

### 1.2 Problem Formulation
Let $\mathcal{U}$ denote the user set and $\mathcal{V}$ the catalog of NYC POIs, where each venue $v \in \mathcal{V}$ has category $c_v$, WGS84 coordinates $(\text{lat}_v, \text{lon}_v)$, name, and address. Given an observed prefix trajectory up to step $t$:
$$S = \big((p_1, \tau_1), (p_2, \tau_2), \dots, (p_t, \tau_t)\big), \quad p_i \in \mathcal{V}$$
along with user identity $u \in \mathcal{U} \cup \{\text{cold-start}\}$, query hour $h_{\text{next}}$, and knowledge-based constraints (maximum radius $R_{\max}$, preferred categories $\mathcal{C}_{\text{pref}}$, diversity weight $\lambda_{\text{MMR}} \in [0, 1]$), the task ranks candidate venues in $\mathcal{V}$ to predict $p_{t+1}$.

### 1.3 Research Questions (RQ1--RQ5)
- **RQ1 (Model Progression & Statistical Significance):** Do our lecture-grounded `v2` models (`LightGCL`, `TransitionGraph`, `STSASRecPlus`, `CoSeRec`, `ltr_lgbm` v2) yield statistically significant gains over `v1` baselines under full-catalog ranking (`39,113` POIs) and multi-seed evaluation?
- **RQ2 (Component & Feature Ablations):** How strongly do cyclical time, spatial-temporal deltas, and categories contribute inside `SASRec`, and which Stage-1 signals drive or degrade fusion?
- **RQ3 (Diagnosing & Resolving v1 Bottlenecks):** Why did `v1` fail on Manhattan candidates (`46.34%` Stage-1 recall), `CL4SRec` on short trails, Weighted Hybrid on `Recall@1`, and initial `gBCE` on 64 negatives, and how do `v2` fixes resolve each failure?
- **RQ4 (Slices, Cold-Start & Multi-Objective Auditing):** How do models perform across trail lengths, Manhattan vs. outer boroughs, Head/Mid/Tail items, counterfactual IPS/SNIPS estimators, geographic/category fairness (JSD), and `4,608` unseen test venues?
- **RQ5 (Practical CPU Serving & Interactive Explainability):** Can all 12 models operate under `< 150 ms` p95 on CPU while supporting TreeSHAP explanations, Switching Hybrid routing, Constraint Relaxation, and Dynamic Critiquing?

---

## Chapter 2. Background and Related Work

Our `v2` architecture maps directly to foundational theory in the HUST IT4613 lectures (`Recsys_lecture_note.pdf`) and recent Next-POI / RecSys studies (2020--2025):

1. **Collaborative Filtering & Graph Contrastive Learning (Lectures Ch. 2, 3, 10.5.2):** Alongside `BPR-MF`, **LightGCL** (Cai et al., ICLR 2023; Lecture Ch. 10.5.2, p. 178) pairs 2-layer LightGCN neighborhood aggregation with a global contrastive view obtained via truncated SVD ($A' = U_q \Sigma_q V_q^\top$, $q = 16$). This design mitigates interaction sparsity and dampens head popularity amplification.
2. **Global Flow Transition Graphs & PIF (Lecture Ch. 6.2.3):** Building on popularity-penalized conditional co-occurrence similarity $\text{freq}(u \to v) / (\text{out}(u)^\alpha \cdot \text{in}(v)^\beta)$ (p. 102) and **GETNext** (SIGIR 2022), directed POI transition statistics capture city-wide movement flows, while Personalized Item Frequency (**PIF**, **STAN**, WWW 2021) models repeat user habits.
3. **Spatio-Temporal Transformers & Contrastive Sequences (Lectures Ch. 6, 9, 10):**
   - **TiSASRec** (WSDM 2020; Lecture Ch. 6.5.7, p. 117) and **STAN** (WWW 2021) inject pairwise spatial distance $\Delta d_{m,n}$ and temporal interval $\Delta t_{m,n}$ biases directly into self-attention logits.
   - **LSTUR** (Lecture Ch. 9.5, p. 156) fuses a static long-term user embedding with a short-term sequence encoder.
   - **ROTAN** (KDD 2024) inspires rotating query representations conditioned on target visit time.
   - **GeoSAN** (KDD 2020) and **LoTNext** (NeurIPS 2024) motivate geography-aware negative sampling and prior logit adjustment ($\tau_{la}\log \pi_i$) to curb long-tail degradation.
   - **CoSeRec** (ICDE 2022; Lecture Ch. 10.4, p. 172) and **SimCSE / ECL-SR** (Ch. 10.1.3 & 10.5.1, p. 176) replace destructive random Crop/Mask operations on short sequences with informative ItemCF-IUF + spatial Insert/Substitute operations and dropout invariance views.
4. **Hybrid Routing, Constraints & Multi-Perspective Evaluation (Lectures Ch. 1, 5, 7, 8):** The deployed stack integrates Cascade Hybrid reranking (Ch. 7.5.2), Switching Hybrid routing (Ch. 7.4.4), Constraint Relaxation and Repair Proposals (Ch. 5.5.2), Dynamic Critiquing with Rocchio negative feedback (Ch. 4.2.3 & 5.6), and counterfactual IPS/SNIPS and metadata fairness audits (Ch. 1.1.1).

### Evaluation Metrics
- **Ranking Accuracy (`K = 1, 5, 10`):** `Recall@K`, `NDCG@K`, `MRR@10`, and `in_vocab Recall@10` (restricted to the 91.11% in-vocabulary test targets).
- **Beyond-Accuracy:** `Coverage@10` (fraction of catalog surfaced), `Novelty@10` ($\mathbb{E}[-\log_2 p(v)]$), `ILD@10` (pairwise category dissimilarity within Top-10), `Top1Pct_Pop_Share` (share of recommendations in top-1% popular POIs), and `LongTail_Ratio` (share in bottom 80% POIs).
- **Counterfactual & Fairness Metrics:** Using propensity $p_i = \text{clip}((\text{pop}_i / \max \text{pop})^{0.5}, 0.01, 1.0)$ and $w_q = 1/p_{i_q}$, we report `SNIPS_NDCG@10` $= \frac{\sum w_q \cdot \text{NDCG@10}_q}{\sum w_q}$. Exposure calibration across Manhattan vs. outer boroughs and Top-15 categories is measured via Jensen-Shannon Divergence (`JSD`, lower is fairer).

---

## Chapter 3. Dataset, Exploratory Analysis, and Leakage Defense

### 3.1 Official Splits
We retain the exact official `train`, `validation`, and `test` partitions of `CRUISEResearchGroup/Massive-STEPS-New-York` (`tabular`, filtering trajectories with length $\ge 2$).

| Split | Check-ins | Trails ($\ge 2$) | Unique Users | Unique POIs | Unique Cats | OOV Target Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 190,740 | 64,428 | 6,917 | 39,113 | 569 | 0.00% |
| `validation` | 27,201 | 9,204 | 3,874 | 13,306 | 464 | 9.18% |
| `test` | 54,427 | 18,409 | 6,227 | 20,416 | 502 | 8.89% |

### 3.2 Key EDA Findings
1. **Extreme Sparsity:** Only `129,137` unique user-POI pairs exist across `6,917 x 39,113` entries (**0.048% density**).
2. **Short-Trail Dominance:** `58.6%` of test trails (`10,798 / 18,409`) have length 2 (only 1 historical stop prior to target), while only `10.95%` (`2,016`) contain $\ge 5$ stops.
3. **Spatial Concentration:** `75.5%` of test query anchors (`13,891`) lie in Manhattan, vs. `24.5%` (`4,518`) in outer boroughs.
4. **Co-occurring Missing Metadata:** Roughly `7.2%` of check-ins (`13,806` train; `2,017` val; `4,011` test) miss `latitude`, `longitude`, and `name` simultaneously, while `venue_city_latitude`, `venue_city_longitude`, `venue_category`, and `venue_city` have zero missing entries.

![Trajectory length distribution](../../artifacts/eda/trajectory_length_dist.png)
![Top categories in NYC](../../artifacts/eda/top_categories.png)
![NYC check-in spatial heatmap](../../artifacts/eda/spatial_heatmap.png)

### 3.3 Preprocessing & Anti-Leakage Protocol
- **Deterministic Imputation (`_impute_missing`):** Missing exact coordinates fall back to city coordinates flagged via `has_exact_coords`, and missing names use a deterministic fallback string from category, city, and `venue_id`.
- **Train-Only Vocabulary:** `0 = PAD`, `1 = OOV`. Unseen POIs in `validation` (`9.18%`) and `test` (`8.89%`) map strictly to `1`.
- **Causal Features & Spatial Index:** Cyclical time (`sin/cos`) and step spatial-temporal deltas are strictly backward-looking; the `BallTree` indexes only the `39,113` training POIs. Hyperparameter tuning and `ltr_lgbm` training use `validation` exclusively; `test` is touched once for final evaluation. Automated tests in `tests/test_data_integrity.py` enforce split disjointness and index invariants.

---

## Chapter 4. Methodology and System Architecture

### 4.1 Two-Stage Architecture (v2)
Our `v2` pipeline follows a **Multi-Source Stage-1 Retrieval -> 30-Feature LambdaRank + TreeSHAP Stage-2 Reranking -> Knowledge-Based Post-Processing** architecture:
- **Diagnosing and Fixing v1 Stage-1:** In `v1`, Stage-1 queried a `15 km` BallTree radius and truncated to Top-400 purely by `global_pop`. Because `15 km` spans almost all of Manhattan, nearby long-tail venues were systematically dropped, capping validation candidate recall at `46.34%`. In `v2`, Stage-1 merges **5 complementary sources**: (1) **Nearest-150** strictly by Haversine distance; (2) Top-150 local popular POIs within `5 km`; (3) Top-100 outgoing `TransitionGraph` neighbors; (4) Neural/Graph union (Top-80 `STSASRecPlus`, Top-60 `CoSeRec`, Top-60 `LightGCL`, Top-60 `SASRec`, Top-40 `CF-BPR`); and (5) Top-50 user `PIF` history. This raises validation Stage-1 candidate recall from **`46.34%` to `60.81%`**.

### 4.2 Core v2 Model Designs & Empirical Calibration
1. **`TransitionGraphRecommender` (`src/models/transition_graph.py`):** Builds a directed POI-to-POI transition CSR weighted by $\text{count}(u \to v) / (\text{out}(u)^{0.5}\text{in}(v)^{0.35})$, 6 four-hour category-transition tables, user PIF counts, user spatial centroids, and time-slot popularity priors.
2. **`LightGCLRecommender` (`src/models/lightgcl.py`):** Performs 2-layer LightGCN propagation alongside a rank-16 SVD global contrastive view (`U_q * sqrt(S_q)`). Balancing InfoNCE (`cl_weight=0.02`) against **16-negative BPR** prevents contrastive collapse and lifts validation `NDCG@10` monotonically to `0.0593` (222.67 MB VRAM).
3. **`STSASRecPlusRecommender` (`src/models/st_sasrec_plus.py`):** Enhances causal self-attention with 16-bucket pairwise spatial distance and temporal interval biases (`TiSASRec`/`STAN`), gated long-term user fusion with 20% `user_dropout` (`LSTUR`), target-time 2D rotation (`ROTAN`), and a residual inductive Content Gate (`id_e + gate * meta_e`). Replacing un-normalized 64-negative `gBCE` (which suffered a 255:1 negative-gradient imbalance and reached `0.0806`) with **Logit-Adjusted Sampled Softmax ($\tau_{la}=0.10$) + 15% GPU Geo-Hard Negatives** lifts validation `NDCG@10` to **`0.1184`** (`260.42 MB` VRAM).
4. **`CoSeRecRecommender` (`src/models/coserec.py`):** Replaces destructive Crop/Reorder on short trails (`len <= 3`) with ItemCF-IUF + spatial **Insert / Substitute** operations and SimCSE dropout views, using `cl_weight=0.05` (`508.98 MB` VRAM).
5. **`ltr_lgbm` v2 (`src/models/reranker_ltr.py`):** Expands from 18 to **30 features** across all retrieval sources, PIF/transition probabilities, time-slot popularity, and user centroids (`early_stopping=50`, stopping at tree `47`). Top validation gain drivers: `user_poi_pif_log` (`51.54%`), `lightgcl_rank_inv` (`11.01%`), `dist_km` (`5.21%`), `st_plus_rank_inv` (`5.20%`), `coserec_rank_inv` (`3.60%`), and `user_cat_ratio` (`3.00%`).

---

## Chapter 5. Experiments, Results, and Discussion

### 5.1 Full-Catalog Test Benchmark (`18,409` Trails, `39,113` POIs)

| Model | Recall@1 | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 | MRR@10 | Coverage@10 | In-Voc R@10 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `popularity` (v1) | 0.0138 | 0.0425 | 0.0648 | 0.0283 | 0.0355 | 0.0266 | 0.0184 | 0.0711 |
| `cf_bpr` (v1) | 0.0169 | 0.0545 | 0.0859 | 0.0356 | 0.0457 | 0.0335 | 0.2135 | 0.0943 |
| `content_based` (v1) | 0.0022 | 0.0183 | 0.0294 | 0.0106 | 0.0142 | 0.0095 | **0.8190** | 0.0323 |
| `lightgcl` (v2 new) | 0.0144 | 0.0681 | 0.1251 | 0.0409 | 0.0590 | 0.0393 | 0.3940 | 0.1373 |
| `sequential` (`SASRec` v1) | 0.0259 | 0.1225 | 0.1626 | 0.0771 | 0.0901 | 0.0674 | 0.3616 | 0.1785 |
| `sequential_cl` (`CL4SRec` v1) | 0.0253 | 0.1225 | 0.1600 | 0.0768 | 0.0890 | 0.0666 | 0.3537 | 0.1756 |
| `coserec` (v2 new) | 0.0595 | 0.1313 | 0.1649 | 0.0971 | 0.1080 | 0.0903 | 0.4193 | 0.1809 |
| `st_sasrec_plus` (v2 new) | 0.0671 | 0.1461 | 0.1821 | 0.1088 | 0.1205 | 0.1012 | 0.4132 | 0.1998 |
| `hybrid` (Weighted v1) | 0.0121 | 0.1467 | 0.1989 | 0.0836 | 0.1006 | 0.0697 | 0.4297 | 0.2183 |
| `hybrid_rrf` (v1) | 0.0148 | 0.1334 | 0.1740 | 0.0781 | 0.0913 | 0.0652 | 0.3729 | 0.1910 |
| `transition_graph` (v2 new) | <u>0.1141</u> | <u>0.2460</u> | <u>0.3068</u> | <u>0.1825</u> | <u>0.2021</u> | <u>0.1696</u> | 0.5540 | <u>0.3367</u> |
| `ltr_lgbm` v1 *(snapshot)* | 0.0881 | 0.2022 | 0.2539 | 0.1473 | 0.1641 | 0.1361 | 0.4520 | 0.2787 |
| **`ltr_lgbm` v2 (Best)** | **0.1578** | **0.2951** | **0.3555** | **0.2305** | **0.2500** | **0.2170** | <u>0.6023</u> | **0.3902** |

![12-Model Benchmark Comparison](../../artifacts/benchmark_comparison.png)
![Direct v1 vs v2 Comparison](../../artifacts/experiments/v1_vs_v2_comparison.png)

### 5.2 Statistical Significance & 3-Seed Stability (RQ1)
Across 5,000 paired bootstrap resamples and Holm-adjusted two-sided Wilcoxon tests on `NDCG@10`:
- `ltr_lgbm` v2 vs. `ltr_lgbm` v1: `+0.0859` (95% CI `[+0.0819, +0.0901]`, $p_{\text{Holm}} < 10^{-100}$).
- `st_sasrec_plus` vs. `sequential` (v1): `+0.0303` (+33.7%, CI `[+0.0273, +0.0335]`, $p_{\text{Holm}} = 3.34\times 10^{-75}$).
- `coserec` vs. `sequential_cl` (v1): `+0.0190` (+21.3%, CI `[+0.0160, +0.0221]`, $p_{\text{Holm}} = 4.69\times 10^{-32}$).
- `lightgcl` vs. `cf_bpr`: `+0.0134` (+29.1%, CI `[+0.0107, +0.0160]`, $p_{\text{Holm}} = 2.53\times 10^{-20}$).
- **Multi-Seed Stability (seeds 42, 43, 44):** `ltr_lgbm` v2 achieves `NDCG@10 = 0.2510 +/- 0.0059`, `Recall@10 = 0.3561 +/- 0.0048`, and `Coverage@10 = 0.6064 +/- 0.0049` (vs. v1: `0.1638 +/- 0.0013`).

### 5.3 Ablation Analysis & Negative Results (RQ2, RQ3)
- **Hybrid Component Ablation:** Dropping `sequential` collapses `NDCG@10` (`0.1006 -> 0.0728`), whereas dropping noisy `content` (`hybrid_no_content`) improves `NDCG@10` to `0.1043`. Query-wise min-max fusion also compresses top-1 separation, cutting `Recall@1` from `0.0259` (`SASRec`) to `0.0121` (`Hybrid`).
- **SASRec Feature Ablation:** Full context (`sasrec_full`) lifts `Recall@1` by +35.6% over `id_only` (`0.0259` vs. `0.0191`), whereas `id_only` preserves slightly higher `Recall@10` (`0.1720` vs. `0.1626`).
- **Negative Findings Reported Honestly:** Initial `gBCE` (64 summed negatives) in `st_sasrec_plus` underperformed (`val_NDCG@10 = 0.0806`), and random Crop/Mask in `CL4SRec` v1 trailed `SASRec` v1 (`0.0890` vs. `0.0901`), directly motivating `LA-Softmax` and `CoSeRec`.

![Hybrid and SASRec Ablation Results](../../artifacts/experiments/ablation_chart.png)

### 5.4 Slices, Head/Mid/Tail, IPS/SNIPS, Fairness & Inductive Cold-Item (RQ4)
- **Slice Performance:** On Manhattan (`13,891` queries), `ltr_lgbm` climbs from `0.1448` (v1) to **`0.2259` (v2)** (+56.0%); on `long_trail` (`2,016`), from `0.2031` to **`0.3087`** (`Recall@10 = 0.4355`); on `short_trail` (`10,798`), from `0.1579` to **`0.2381`** (+50.8%). On the tiny `cold_user` slice (`n = 11`), offline LTR remains `0.0000` (handled online via Switching Hybrid).
- **Head/Mid/Tail Breakdown:** `ltr_lgbm` v2 reaches `NDCG@10 = 0.3189` (Head), `0.1911` (Mid), and `0.0735` / `Recall@10 = 0.1477` (Tail). Notably, `lightgcl` hits `Tail Recall@10 = 0.1129`, **11.7x higher** than `cf_bpr` (`0.0097`).
- **Beyond-Accuracy & Counterfactual SNIPS:** `ltr_lgbm` v2 increases `Coverage@10` (`0.4520 -> 0.6023`), `LongTail_Ratio` (`12.83% -> 20.87%`), and `Novelty@10` (`12.51 -> 13.03`), while reducing `Top1Pct_Pop_Share` (`38.78% -> 31.03%`; `st_sasrec_plus` drops from `50.66%` in `SASRec` to `33.74%`). Under propensity-debiased evaluation, `ltr_lgbm` v2 leads with **`SNIPS_NDCG@10 = 0.2078`**.
- **Fairness & Inductive Cold-Item (`4,608` unseen POIs):** `ltr_lgbm` v2 maintains a low Manhattan exposure gap (`0.7659` vs. GT `0.7546`, gap `0.0114`) and surfaces `490/569` categories (`Category_Exposure_JSD = 0.0114`; `st_sasrec_plus` lowest at `0.0098`). For unseen venues (`1,636` trails), `spatial_only` leads at `NDCG@10 = 0.1220`, while `st_plus_inductive_spatial` achieves `0.1188` (beating `v1` `inductive_content_spatial` `0.0969`) with the highest unseen coverage (`0.9201`).

![Slice Performance](../../artifacts/experiments/slice_performance.png)
![Head Mid Tail Chart](../../artifacts/experiments/head_mid_tail_chart.png)
![Accuracy vs Novelty Trade-off](../../artifacts/experiments/accuracy_vs_novelty.png)

### 5.5 Qualitative Case Studies (`case_studies.json`)
- **Success Case (`trail_id = 2013_1024340`):** After a Brooklyn travel/bakery sequence ending at `Natalie Bakery`, `popularity` suggests distant hubs (`Chinatown`, `Brooklyn Bridge`), `sequential` repeats `Natalie Bakery`, whereas `ltr_lgbm` ranks the true next venue `JP Bridal Wedding Gowns` at `#1`.
- **Error Case (`trail_id = 2013_1014086`):** After `Kashkaval Cheese Market` (Wine Bar), the target `Industry Bar` (Gay Bar) is outranked by high-density Midtown landmarks (`Saatchi & Saatchi`, `Shake Shack`, `Times Square`), reflecting dense urban ambiguity where fine-grained social vibe is unobserved.

---

## Chapter 6. Prototype System and Interactive Demo

Training runs on GPU (RTX 3060, peak `508.98 MB` VRAM for `coserec`), while production serving runs **100% on CPU** inside **FastAPI** + **React/Leaflet**:
1. **Switching Hybrid Routing (`routing_mode`):** Routes zero-history GPS visitors (`switching_cold_gps`) to spatial + time-slot popularity priors, cold-user trails (`switching_cold_trail`) to inductive `STSASRec+`/`CoSeRec`/`TransitionGraph` features inside `ltr_lgbm`, and returning users to `ltr_v2_full`.
2. **Exact TreeSHAP Explanations:** Calls LightGBM `pred_contrib=True` only on the final Top-$K$ items (`< 1 ms`), surfacing the top 3 driving features (`top_factors`) inside the `Scores` popup modal.
3. **Constraint Relaxation & Repair Proposals:** Automatically widens radius (up to `15 km`) or relaxes strict category filters if zero venues qualify, returning an explicit `repair_proposal` notice.
4. **Dynamic Critiquing & Rocchio Negative Feedback:** One-click critique controls (`Closer`, `More Novel`, `Diff Category`, `Similar Vibe`, `Dismiss`) refine rankings interactively.
5. **Verification:** All `15/15` tests in `pytest tests/ -v` pass (`21.36s`), verifying `< 150 ms` CPU inference across all 12 models, TreeSHAP factors, relaxation, critiquing, and data invariants; the frontend production bundle builds cleanly (`78` modules, `2.34s`).

---

## Chapter 7. Challenges, Attribution, Limitations, and Future Work

### 7.1 Challenges and Solutions

| Challenge | Root Cause | Implemented Resolution |
| --- | --- | --- |
| Low v1 Stage-1 recall (`46.34%`) in Manhattan | `15 km` BallTree radius truncated top-400 strictly by `global_pop` | Replaced with 5-source union retaining **Nearest-150 by Haversine** (`stage1_recall -> 0.6081`) |
| Slow/low `STSASRec+` convergence under `gBCE` | Summed 64 softplus negative terms caused 255:1 gradient skew | Switched to **Logit-Adjusted Sampled Softmax** ($\tau_{la}=0.10$) + 15% Geo-Hard Negatives (`0.1205`) |
| `CL4SRec` v1 degradation on length-2 trails | Random Crop/Mask corrupts 1-stop prefixes (`58.6%` of test) | Implemented `CoSeRec` using ItemCF-IUF Insert/Substitute & SimCSE dropout views |
| Cold-start API latency spike (`155.35 ms`) | Per-request `.cpu().numpy()` copies & scalar MMR loops | Cached CPU embedding matrices at startup and vectorized MMR distance updates |

### 7.2 Attribution
- **External Resources:** Public `CRUISEResearchGroup/Massive-STEPS-New-York` dataset (`tabular`) and open-source frameworks (`PyTorch`, `implicit`, `LightGBM`, `scikit-learn`, `FastAPI`, `React`, `Leaflet`).
- **Self-Built Components:** Anti-leakage preprocessing pipeline, unified `BaseRecommender` implementations across all 12 models, GPU-vectorized augmentations, full-ranking/statistical/IPS/Fairness evaluation suite, CPU inference service (TreeSHAP, Switching, Relaxation, Critiquing), React + Leaflet UI, and 15 automated tests.

### 7.3 Limitations & Future Work
- Offline `cold_user` (`n = 11`) has zero user/trail overlap, limiting pure offline gains without interactive onboarding.
- Future extensions include session-to-session hypergraph neural encoders (`STHGCN`), auxiliary review text representations, and active preference elicitation for zero-history tourists.

---

## References

1. Ngo Van Linh. *Recommender Systems Lecture Notes (IT4613)*. SoICT, HUST.
2. Kang, W.-C., & McAuley, J. (2018). Self-Attentive Sequential Recommendation (`SASRec`). *IEEE ICDM*.
3. Rendle, S., et al. (2009). BPR: Bayesian Personalized Ranking from Implicit Feedback. *UAI*.
4. He, X., et al. (2020). LightGCN: Simplifying and Powering Graph Convolution Network. *ACM SIGIR*.
5. Li, J., Wang, Y., & McAuley, J. (2020). Time Interval Aware Self-Attention (`TiSASRec`). *ACM WSDM*.
6. Lian, D., et al. (2020). Geography-Aware Sequential Location Recommendation (`GeoSAN`). *ACM KDD*.
7. Luo, Y., Liu, Q., & Liu, Z. (2021). STAN: Spatio-Temporal Attention Network. *WWW*.
8. Yang, S., Liu, J., & Zhao, K. (2022). GETNext: Trajectory Flow Map Enhanced Transformer. *ACM SIGIR*.
9. Liu, Z., et al. (2021/2022). Contrastive Learning for Sequential Recommendation (`CL4SRec` & `CoSeRec`). *IEEE ICDE*.
10. Cai, X., et al. (2023). LightGCL: Simple Yet Effective Graph Contrastive Learning. *ICLR*.
11. Petrov, A., & Macdonald, C. (2023). gSASRec: Reducing Overconfidence with Negative Sampling. *ACM RecSys*.
12. Feng, S., et al. (2024). ROTAN: Rotation-based Temporal Attention Network. *ACM KDD*.
13. Xu, X., et al. (2024). Taming the Long Tail in Human Mobility Prediction (`LoTNext`). *NeurIPS*.
14. CRUISEResearchGroup (2025). Massive-STEPS: Massive Semantic Trajectories for Understanding POI Check-ins (`arXiv:2505.11239`).

---

## Appendix: Git Branches and Reproduction Commands

```powershell
# Inspect frozen v1 baseline
git checkout archive/v1-baseline

# Work on upgraded v2 system
git checkout feat/recsys-v2-upgrades

# Full reproduction pipeline
.venv\Scripts\python.exe -m src.train --model all
.venv\Scripts\python.exe -m src.evaluation.run_experiments
.venv\Scripts\python.exe -m src.evaluation.statistical_audit
.venv\Scripts\python.exe -m pytest tests/ -v
```
