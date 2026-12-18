# NYC Context-Aware Next-POI Tourist Recommender -- Technical Documentation (EN)

**Course Context:** HUST IT4613 (Recommender Systems)  
**Target Domain:** New York City Tourism / Next Point-of-Interest (Next-POI) Recommendation  
**Dataset:** `CRUISEResearchGroup/Massive-STEPS-New-York` (`tabular` configuration)

---

## 1. Project Overview & Academic Context

This project is a complete, reproducible, end-to-end recommender system built for the HUST IT4613 (Recommender Systems) course project. Unlike static Top-N item recommenders (e.g., movie or e-commerce ratings), **tourist Next-POI recommendation** is inherently **sequential, spatio-temporal, and constraint-driven**: what a tourist wants to visit next depends heavily on where they just came from, how far they are willing to travel, the time of day, and the semantic flow of their trip (e.g., a morning museum visit followed by a nearby cafe or restaurant).

To satisfy both academic depth and practical usability, the project delivers:
1. **Modular, reproducible ML pipeline (`src/`):** Data download, Exploratory Data Analysis (EDA), strict leak-free preprocessing, 6 recommender models spanning all major IT4613 paradigms, and full-ranking offline evaluation.
2. **Comprehensive Offline Benchmark (`artifacts/`):** Quantitative comparison across `Recall@1/5/10`, `NDCG@5/10`, `MRR@10`, `Coverage@10`, `in_vocab_Recall@10`, GPU peak VRAM, and CPU/GPU wall-clock timings.
3. **Interactive Web Prototype (`app/`):** A CPU-served FastAPI inference backend (`< 150 ms` per request) paired with a React + Leaflet OpenStreetMap split-screen UI supporting both **Returning Tourist** trajectory replay and **Cold-Start Tourist** interactive itinerary building.

---

## 2. Problem Formulation & Core Challenges

### 2.1 Formal Problem Definition
Let $\mathcal{U}$ be the set of tourists and $\mathcal{V}$ be the catalog of New York City Points of Interest (POIs). Each POI $v \in \mathcal{V}$ has metadata $(c_v, \text{lat}_v, \text{lon}_v, \text{name}_v, \text{addr}_v)$, where $c_v$ is its Foursquare venue category and $(\text{lat}_v, \text{lon}_v)$ are its WGS84 coordinates.

Given a tourist's chronological visit trajectory up to step $t$:
$$S = \big((p_1, \tau_1), (p_2, \tau_2), \dots, (p_t, \tau_t)\big), \quad p_i \in \mathcal{V}$$
together with optional user identity $u \in \mathcal{U} \cup \{\text{cold-start}\}$ and real-time **knowledge-based constraints**:
- Maximum travel radius $R_{\max}$ (in km) from the current anchor $(\text{lat}_{\text{cur}}, \text{lon}_{\text{cur}})$
- Preferred venue categories $\mathcal{C}_{\text{pref}}$
- Query hour of day $h \in \{0, \dots, 23\}$

the goal is to compute a ranked Top-$K$ list of candidate venues $v \in \mathcal{V}$ maximizing the probability that $v = p_{t+1}$.

### 2.2 Real-World Engineering & Modeling Challenges
1. **Extreme Sparsity & Large Catalog:** The training split contains `39,113` unique POIs and `6,917` users (`129,137` unique user-POI pairs), yielding a user-item interaction density of roughly `0.048%`.
2. **Cold-Start Items (OOV Targets):** In the official splits, `9.51%` of validation check-ins (`9.18%` of final sequence targets) and `9.28%` of test check-ins (`8.89%` of final sequence targets) correspond to venues never seen in `train`. Models must handle OOV inputs gracefully without crashing or leaking test statistics.
3. **Cold-Start Tourists:** A first-time visitor using the web demo has no historical `user_id` embedding. Collaborative Filtering alone cannot serve them without session folding-in, sequential encoders, content features, and spatial constraints.
4. **Missing Metadata in Raw Data:** EDA revealed that `~7.2%` of check-ins (`13,806` train, `2,017` validation, `4,011` test) simultaneously lack `latitude`, `longitude`, and `name`, and `~12.5%` lack `address`.
5. **Hardware & Latency Budgets:** Neural models must train within **6 GB VRAM** (NVIDIA RTX 3060 Laptop GPU) without out-of-memory errors across a `39,113`-class vocabulary, while live web inference must run strictly on **CPU** in under **`150 ms`** per request.

---

## 3. Dataset, EDA & Preprocessing Reasoning

### 3.1 Official Splits (`CRUISEResearchGroup/Massive-STEPS-New-York`)
The pipeline loads the `tabular` configuration (structured check-in records rather than the `default` LLM prompt-text format) and strictly preserves the official splits (`src/data/download_eda.py`):

| Split | Check-ins | Valid Trails (`len >= 2`) | Unique Users | Unique POIs | OOV Target Rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| `train` | 190,740 | 64,428 | 6,917 | 39,113 | 0.00% |
| `validation` | 27,201 | 9,204 | 3,874 | 13,306 | 9.18% |
| `test` | 54,427 | 18,409 | 6,227 | 20,416 | 8.89% |

### 3.2 Design Reasoning in `src/data/preprocess.py`
- **Train-Only ID Mappings:** `user2idx`, `poi2idx`, and `cat2idx` are fitted **exclusively** on `train` (`0` reserved for `PAD`, `1` reserved for `OOV/unseen`, known entities indexed from `2` onward: `num_users = 6,919`, `num_pois = 39,115`, `num_cats = 571`). Unseen venues or users in `validation`/`test` map deterministically to `1`, preventing any test-set vocabulary leakage.
- **Deterministic Imputation:** Because `venue_city_latitude`, `venue_city_longitude`, `venue_category`, and `venue_city` have **0 missing values** across all splits, missing `latitude`/`longitude` fall back to city coordinates, missing `name` falls back to `"{venue_category} ({venue_city}) #{venue_id}"`, and missing `address` falls back to `venue_city`. When deduplicating `poi_metadata.parquet` (`39,113` catalog rows), rows with `has_exact_coords=True` are prioritized.
- **Cyclical Temporal & Spatial Delta Features:**
  - Timestamps are sorted chronologically within each `trail_id`.
  - Hour of day ($h + m/60$) and day of week ($0..6$) are encoded via $(\sin, \cos)$ pairs so `23:59` and `00:01` remain continuous in embedding space.
  - Step-to-step Haversine distance (`delta_dist_km`) and elapsed minutes (`delta_time_min`, clipped to `[0, 10080]`) are computed per step; `NextPOIDataset` applies $\log(1 + x)$ to prevent extreme long-distance jumps from destabilizing neural gradients.
- **Spatial Indexing (`src/utils/geo.py`):** A `scikit-learn` Haversine `BallTree` is prebuilt over all `39,113` training POIs (`poi_balltree.pkl`), turning arbitrary radius queries into sub-millisecond spatial lookups.

---

## 4. Recommender Paradigms & Techniques

All six models share a unified abstract interface (`BaseRecommender` in `src/models/base.py`) exposing `fit()`, `predict_topk()`, `score_candidates()`, `save()`, and `load()`.

### 4.1 Global + Distance-Aware Local Popularity (`src/models/popularity.py`, CPU)
- **Technique:** Computes normalized log-popularity $g(v) = \frac{\log(1 + \text{pop}(v))}{\max_{v'} \log(1 + \text{pop}(v'))}$ from training check-in counts and combines it with an exponential spatial decay within $R = 3.0\text{ km}$:
  $$s_{\text{pop}}(q, v) = (1 - w_{\text{loc}}) g(v) + w_{\text{loc}} \cdot \mathbb{I}[d(q, v) \le R] \cdot \exp\!\left(-\frac{d(q, v)}{R}\right) g(v), \quad w_{\text{loc}} = 0.6.$$
- **Reasoning:** Establishes the non-personalized, geography-aware lower bound and highlights popularity bias (very low catalog coverage).

### 4.2 Collaborative Filtering via BPR-MF (`src/models/cf_bpr.py`, CPU)
- **Technique:** Trains Bayesian Personalized Ranking Matrix Factorization (`implicit.cpu.bpr.BayesianPersonalizedRanking`, `factors=64`, `lr=0.05`, `reg=0.01`, `iterations=50`) on the binary `(6919 x 39115)` user-POI CSR matrix.
- **Cold-Start Fold-In:** For unseen/anonymous users (`user_idx < 2`), the user vector is synthesized on the fly by averaging `item_factors` of the known POIs in their current trajectory (`poi_seq`), falling back to the mean user vector if no stops are known.
- **Reasoning:** Captures long-term user-venue affinity beyond global popularity, though it ignores step order and real-time spatial proximity.

### 4.3 Content-Based TF-IDF + Spatial Proximity (`src/models/content_based.py`, CPU)
- **Technique:** Builds a 4,096-feature unigram/bigram `TfidfVectorizer` (`sublinear_tf=True`) over `"category + name"` for all `39,113` catalog POIs. For a query trail of length $L$, it constructs an L2-normalized recency-weighted profile vector using weights $0.7^{L - 1 - i}$, computes cosine similarity, and fuses with spatial proximity ($\sigma = 2.0\text{ km}$):
  $$s_{\text{cnt}}(q, v) = 0.6 \cdot \cos(\mathbf{u}_{\text{tfidf}}, \mathbf{v}_{\text{tfidf}}) + 0.4 \cdot \exp\!\left(-\frac{d(q, v)}{\sigma}\right).$$
- **Reasoning:** Zero dependence on user IDs makes it ideal for cold-start thematic matching (e.g., recommending cafes/museums), and it achieves the highest catalog diversity (`Coverage@10 = 81.9%`), though precision alone is low without popularity or transition signals.

### 4.4 Spatial-Temporal SASRec (`src/models/sequential.py`, CUDA GPU)
- **Architecture:** A 2-layer, 2-head causal Transformer (`embed_dim=64`, `max_seq_len=50`, `dropout=0.2`) using left-padded sequences. Input representations fuse:
  $$\mathbf{x}_t = \text{LN}\Big(\text{Drop}\big(\mathbf{e}^{\text{poi}}_{p_t} + 0.5\,\mathbf{e}^{\text{cat}}_{c_t} + 0.25\,W_{\tau}\mathbf{f}^{\text{time}}_t + 0.25\,W_{\delta}\mathbf{f}^{\text{delta}}_t + \mathbf{e}^{\text{pos}}_t\big)\Big)$$
- **6 GB VRAM & Mixed-Precision Safeguards:**
  - **AMP & Gradient Accumulation:** Uses `torch.amp.autocast("cuda")` and `torch.amp.GradScaler("cuda")` with `batch_size=128` and `grad_accum_steps=2` (effective batch `256`).
  - **Pad-Safe Causal Masking:** Left-padded query rows have all earlier keys masked. To prevent all-`-inf` rows from producing `NaN` in fp16 softmax, self-diagonal attention `(j == i)` is kept unmasked before zeroing padded positions after each block, and softmax is evaluated in `float32`.
  - **64-Negative Sampled Softmax:** Instead of computing a dense `39,113`-way softmax per sequence step during training, each valid target (`targets >= 2`) is contrasted against `64` uniformly sampled negative POIs (`CrossEntropyLoss`), keeping peak training VRAM at only **`130.59 MB`**.

### 4.5 Contrastive Learning Sequential Rec -- CL4SRec (`src/models/sequential_cl.py`, CUDA GPU)
- **Technique:** Extends `SpatialTemporalSASRec` with a 2-layer MLP projection head and self-supervised NT-Xent contrastive loss ($\lambda_{\text{cl}} = 0.1$, temperature $\tau = 0.2$) across two augmented views of each trajectory:
  $$\mathcal{L} = \mathcal{L}_{\text{rec}} + \lambda_{\text{cl}} \cdot \frac{1}{2}\Big(\text{CE}\big(\tfrac{Z_1 Z_2^\top}{\tau}, \mathbf{I}\big) + \text{CE}\big(\tfrac{Z_2 Z_1^\top}{\tau}, \mathbf{I}\big)\Big).$$
- **Vectorized GPU Augmentations:** All three CL4SRec operators (`crop` at `0.6`, `mask` at `0.2`, and local `reorder` via Gaussian key jitter) are implemented purely with vectorized PyTorch tensor gathers/masks on GPU -- avoiding per-sample Python loops and CPU-GPU `.item()` sync stalls. Peak VRAM is **`219.53 MB`**.

### 4.6 Context-Aware Hybrid Reranker (`src/models/hybrid.py`, CPU)
- **Two-Stage Retrieve-and-Rerank:**
  1. **Candidate Retrieval:** Queries `BallTree` within `15.0 km` (capped at `500` by popularity) and unions with Top-100 sequential candidates and Top-50 CF candidates (or enforces hard `max_distance_km` and `categories` filters when `strict_constraints=True`).
  2. **Per-Query Normalization & Fusion:** Applies per-query min-max normalization to sequential, content, and CF scores so incompatible logit scales remain comparable, combines with $\exp(-d/\sigma)$ spatial proximity, and tunes weights exclusively on `2,000` validation queries:
     $$s_{\text{hybrid}}(q, v) = 0.65\,\hat{s}_{\text{seq}} + 0.05\,\hat{s}_{\text{cnt}} + 0.15\,\hat{s}_{\text{cf}} + 0.15\,s_{\text{spatial}}.$$
- **Reasoning:** Combines sequential intent, personal affinity, semantic content, and hard geographic reachability while running purely on CPU.

---

## 5. Evaluation Methodology & Benchmark Analysis

### 5.1 Full-Ranking Evaluation Protocol (`src/evaluation/metrics.py`)
Rather than misleading sampled-100 evaluation (which inflates metrics by ranking against only 99 random negatives), **all 6 models are evaluated via full-catalog ranking across all `39,113` training POIs** on the complete `18,409`-trail test split. Unseen test targets (`target < 2`, `8.89%` of trails) count strictly as misses in overall `Recall@K` and `NDCG@K`; we also report `in_vocab_Recall@10` to isolate performance on known venues.

### 5.2 Offline Test Benchmark Results (`18,409` trails, `39,113` POIs)

| Model | Recall@1 | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 | MRR@10 | Coverage@10 | in_vocab Recall@10 | Eval Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `popularity` | 0.0138 | 0.0425 | 0.0648 | 0.0283 | 0.0355 | 0.0266 | 0.0184 | 0.0711 | 30.96 |
| `cf_bpr` | 0.0169 | 0.0545 | 0.0859 | 0.0356 | 0.0457 | 0.0335 | 0.2135 | 0.0943 | 4.60 |
| `content_based` | 0.0022 | 0.0183 | 0.0294 | 0.0106 | 0.0142 | 0.0095 | **0.8190** | 0.0323 | 60.97 |
| `sequential` (SASRec) | **0.0259** | 0.1225 | 0.1626 | 0.0771 | 0.0901 | 0.0674 | 0.3616 | 0.1785 | 2.51 |
| `sequential_cl` (CL4SRec) | 0.0253 | 0.1225 | 0.1600 | 0.0768 | 0.0890 | 0.0666 | 0.3537 | 0.1756 | 2.54 |
| `hybrid` | 0.0121 | **0.1467** | **0.1989** | **0.0836** | **0.1006** | **0.0697** | 0.4297 | **0.2183** | 47.45 |

### 5.3 Key Observations & Academic Reasoning
1. **Sequential Context Doubles Accuracy:** `sequential` (`Recall@10 = 0.1626`, `NDCG@10 = 0.0901`) nearly doubles `cf_bpr` (`0.0859` / `0.0457`) and beats `popularity` by `2.5x`, proving that ordered visit history plus spatial-temporal deltas carry far stronger predictive signal than static co-occurrence.
2. **Why `hybrid` Excels at Top-5 / Top-10 (`Recall@10 = 0.1989`, `+22.3%` over SASRec):** Fusing `BallTree` local retrieval with CF and spatial proximity surfaces relevant nearby alternatives (`in_vocab_Recall@10 = 0.2183`, `Coverage@10 = 0.4297`).
3. **Why `hybrid` Has Lower `Recall@1` (`0.0121`) Than `sequential` (`0.0259`):** Per-query min-max normalization can inflate a local CF/spatial candidate's relative score to `[1.0]` when the sequential model's top-1 prediction is slightly farther away or has a sharper logit gap, shifting the #1 spot while boosting #2-#10 recall substantially. Rank-based fusion (e.g., Reciprocal Rank Fusion) or learned LTR reranking is a natural next improvement.
4. **Why `CL4SRec` Matched/Slightly Trailed `SASRec` (`0.1600` vs `0.1626`):** Many NYC Massive-STEPS trails have only 2-3 check-ins (`prefix_len = 1` or `2`). On 2-stop prefixes, `crop` (`0.6`) and `mask` (`0.2`) perturb a large fraction of the signal within a 15-epoch budget; contrastive pretraining tends to help more on longer trajectories or with longer schedules.

---

## 6. System Architecture & Interactive Web Prototype

### 6.1 Strict CPU / GPU Device Scoping
- **GPU (CUDA):** Reserved solely for training `sequential.py` and `sequential_cl.py`.
- **CPU:** Used for data preprocessing, `BallTree` queries, CPU baselines, `hybrid.py`, offline evaluation, and **all live FastAPI serving** (`map_location="cpu"`, `model.eval()`, `torch.no_grad()`).

### 6.2 FastAPI CPU Backend (`app/backend/`)
- `GET /health` -- Reports loaded models (`6`), total indexed POIs (`39,113`), and device (`cpu`).
- `GET /pois/search?q=&category=&limit=20` -- Case-insensitive search sorted by training popularity.
- `GET /pois/nearby?lat=&lon=&radius_km=0.8&limit=8` -- `BallTree` nearest-POI lookup used by map-click selection.
- `GET /pois/categories` -- Sorted category counts (`569` categories).
- `GET /users/sample?limit=20` -- 20 diverse Manhattan/NYC test trajectories with stops and ground-truth next POI.
- `POST /recommend` -- Enforces `max_distance_km`, `categories`, `hour_of_day`, and optional `diversity_lambda` (greedy MMR re-ranking), excludes the immediate last stop from next-step predictions, serves all 8 models (`ltr_lgbm` default, `hybrid`, `hybrid_rrf`, `sequential_cl`, `sequential`, `content_based`, `cf_bpr`, `popularity`), and runs in **`< 150 ms`** on CPU (aided by startup warmup in `RecommenderService.__init__`).

### 6.3 React + Leaflet Interactive UI (`app/frontend/`)
- **Returning Tourist Mode:** Pick from 20 real NYC test trails, toggle ground-truth marker visibility (green pin), and compare all 8 models live.
- **Cold-Start Tourist Mode:** Build a 1-to-5 stop NYC itinerary via:
  - **Autocomplete Search** displaying venue name, category, **subdued address line**, a **`Locate`** button (fly map to preview marker), and **`+ Add`** button.
  - **Map-Click POI Picker** (enabled by default in Cold-Start): clicking anywhere on NYC queries `/pois/nearby` and lists the 6 closest real venues with `Locate`, `+ Add`, or `Anchor Only`, plus `+ Add as Next Stop` inside recommended map popups.
- **Clean, Uncluttered Interface:**
  - Compact `Model` selector (defaulting to `2-Stage LightGBM LambdaRank`) + `Recommend` trigger.
  - Collapsible **Filters & Constraints** panel (`Max Radius` 0.5-15.0 km, `Top-K` 5/10/15, `Time of Day` 00:00-23:00, `MMR Diversity` 0.0-0.8, multi-select `Category` chips) with a 1-line summary bar.
  - Slim recommendation cards with a **`Scores`** button opening a modal popup displaying the explanation and 4 horizontal score bars (`Sequential`, `Content`, `CF-BPR`, `Spatial`).

---

## 7. Setup, Operations, Testing & Packaging

- **Setup (Python 3.12 via `uv` + Node 22):**
  ```powershell
  uv venv --python 3.12 .venv
  uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu124
  uv pip install --python .venv\Scripts\python.exe -r requirements.txt
  cd app\frontend && npm install
  ```
- **Pipeline Commands:**
  - EDA: `.venv\Scripts\python.exe -m src.data.download_eda --config configs/data.yaml`
  - Preprocess: `.venv\Scripts\python.exe -m src.data.preprocess --config configs/data.yaml`
  - Train all: `.venv\Scripts\python.exe -m src.train --model all`
  - Experiments (LTR, RRF, Ablations, 3-Seed, Cold-Item): `.venv\Scripts\python.exe -m src.evaluation.run_experiments`
  - Statistical Audit & Plots: `.venv\Scripts\python.exe -m src.evaluation.statistical_audit`
- **Launch Servers (from `d:\Repo\Recommender`):**
  - Terminal 1: `.venv\Scripts\python.exe -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000`
  - Terminal 2: `cd app\frontend && npm run dev` -> open `http://127.0.0.1:5173`
  - Stop servers: `Ctrl + C` in each terminal (confirm `Y` if prompted).
- **Verification & Submission Archive:**
  - Full test suite (`14/14 passed` across API latency, data integrity & anti-leakage, models & ablations): `.venv\Scripts\python.exe -m pytest tests/ -v`
  - Frontend build: `cd app\frontend && npm run build`
  - Package clean source zip: `.venv\Scripts\python.exe scripts/package_submission.py` -> `artifacts/IT4613_NYC_POI_Recommender_Source.zip`

---

## 8. Key Phase 8-10 Findings & Future Work

1. **Stage-2 Learning-to-Rank Resolves `Recall@1` Drop:** `ltr_lgbm` (18 zero-leakage features trained strictly on validation) achieves **`Recall@1 = 0.0881`**, **`Recall@10 = 0.2539`** (`0.2787` in-vocab), **`NDCG@10 = 0.1641`** (`p_holm < 1e-100` vs `hybrid` `0.1006` and `sequential` `0.0901`), and the highest intra-list category diversity (**`ILD@10 = 0.9343`**), stable across 3 seeds (`0.1638 +- 0.0013` NDCG@10).
2. **Component & Feature Ablations:** Removing `content` from weighted `hybrid` improves `NDCG@10` (`0.1006 -> 0.1043`), whereas removing `sequential` (`0.0728`) or `cf` (`0.0869`) causes sharp drops. Inside `SASRec`, category + time + spatial deltas boost `Recall@1` by `+35.6%` (`0.0191 -> 0.0259`).
3. **Inductive Cold-Item & Slices:** Over the `4,608` unseen test POIs (`1,636` cold-item targets), `spatial_only` reaches `Recall@10 = 0.2176` (`89x` random); on long trails (`len >= 5`), `ltr_lgbm` reaches `NDCG@10 = 0.2031` (`Recall@10 = 0.3229`).
4. **Remaining Gaps & Future Work:** Integrating an inductive encoder directly into live serving for newly opened venues, incorporating live opening-hours/weather context (highlighted by our nightlife error case study), and extending single-step prediction to full-day multi-stop itinerary routing.
