# FINAL PRESENTATION DRAFT (ENGLISH)
**Course:** IT4613 -- Recommender Systems | **Format:** 21 Main Slides + 3 Backup Q&A Slides (4:3)

---

### Slide 1: Title Slide
- **Title:** Context-Aware Next-POI Tourist Recommendation in New York City (v2)
- **Subtitle:** Transition Flow Graphs, Graph Contrastive Learning, Spatio-Temporal Transformers, and Two-Stage LambdaRank
- **Metadata:** School of Information and Communication Technology, HUST | Course IT4613 (`[Class Code]`) | Instructor: `[Name]` | December 2026
- *Speaker note:* Today we present our end-to-end NYC Next-POI recommender system, detailing the v1 baseline, quantitative bottlenecks, and our lecture-grounded v2 upgrades.

---

### Slide 2: Work Distribution & v1-to-v2 Upgrade Summary
- **Work Distribution Table:** `[Member 1..4]` -- `[Student IDs]` -- Core modules (Data/Leakage, Graph/Flow, STSASRec+/CoSeRec, LTR/Audits/Web) -- `% Share` -- Peer evaluation.
- **v1 to v2 Progression:**
  - `archive/v1-baseline` (8 models): `ltr_lgbm` v1 reached `NDCG@10 = 0.1641`.
  - `feat/recsys-v2-upgrades` (12 models): **`ltr_lgbm` v2 reaches `NDCG@10 = 0.2500` (+52.4%)**, Stage-1 recall `46.34% -> 60.81%`, CPU latency `< 150 ms`.
- *Speaker note:* The original v1 snapshot is preserved cleanly on git branch `archive/v1-baseline` for reproducible before/after benchmarking.

---

### Slide 3: Problem Formulation & Research Questions (RQ1--RQ5)
- **Formulation:** Rank all 39,113 POIs for next venue $p_{t+1}$ given prefix trajectory $S = ((p_1,\tau_1),\dots,(p_t,\tau_t))$, radius $R_{\max}$, categories $\mathcal{C}_{\text{pref}}$, hour $h_{\text{next}}$, and $\lambda_{\text{MMR}}$.
- **Five Research Questions:**
  - **RQ1:** Do `v2` models deliver statistically significant gains across full-catalog ranking and multiple seeds?
  - **RQ2:** How do context features and Stage-1 sources drive ranking performance?
  - **RQ3:** How do `v2` fixes resolve Hybrid `Recall@1` drop, `CL4SRec` short-trail loss, Manhattan starvation (`46.34%`), and `gBCE` skew?
  - **RQ4:** How do models perform across slices, Head/Mid/Tail, IPS/SNIPS, Fairness JSD, and 4,608 unseen POIs?
  - **RQ5:** Can 12 models serve `< 150 ms` on CPU with TreeSHAP, Switching Hybrid, Relaxation, and Critiquing?
- *Speaker note:* Unlike static item recommendation, urban Next-POI demands strict geographic reachability and short-trajectory modeling.

---

### Slide 4: Massive-STEPS NYC Dataset & EDA Insights
- **Official Splits (`tabular`):** Train `190,740` check-ins (`64,428` trails, `6,917` users, `39,113` POIs, `569` categories); Val `9,204` (`9.18%` OOV); Test `18,409` (`8.89%` OOV = `4,608` unseen POIs).
- **Four Structural Findings:** Interaction density **0.048%**; **58.6%** of test trails have length 2; **75.5%** localize in Manhattan; **7.2%** miss coordinates and name together.
- **Figures:** `trajectory_length_dist.png`, `top_categories.png`.
- *Speaker note:* Because 58.6% of trails contain only one historical stop, random sequence masking hurts while transition flows and PIF excel.

---

### Slide 5: Anti-Leakage Pipeline & Two-Stage v2 Architecture
- **Anti-Leakage Protocol:** Fixed chronological splits; train-only vocabulary (`0=PAD, 1=OOV`) and Haversine `BallTree`; deterministic city-level fallback imputation; automated checks in `tests/test_data_integrity.py`.
- **Two-Stage v2 Pipeline:**
  - **Stage-1 Multi-Source Union (5 channels):** Nearest-150 Haversine + Local Pop 5 km + `TransitionGraph` + Union (`STSASRec+`, `CoSeRec`, `LightGCL`, `SASRec`, `CF-BPR`) + User `PIF` $\rightarrow$ **Val Recall: `46.34% -> 60.81%`**.
  - **Stage-2 & Post-Processing:** 30-Feature `LightGBM LambdaRank` + `TreeSHAP` + `Switching Hybrid` + `Constraint Relaxation` + `Dynamic Critiquing` + `MMR`.
- *Speaker note:* Retaining the true Haversine Nearest-150 eliminated Manhattan candidate starvation and unlocked a +31.2% Stage-1 recall jump.

---

### Slide 6: New Retriever (1) -- TransitionGraph + PIF + Time-Slot Priors
- **Core Idea (Lecture Ch. 6.2.3 & GETNext + STAN):** Combine popularity-penalized directed flow transitions with Personalized Item Frequency (`PIF`).
- **Design:** Edge weights $\text{count}(u \to v) / (\text{out}(u)^{0.5}\text{in}(v)^{0.35})$ in fast CSR lookup, 6 four-hour category transition matrices, `user_centroids`, and time-slot popularity.
- **Test Performance:** Achieves **`NDCG@10 = 0.2021`**, `Recall@10 = 0.3068`, `Recall@1 = 0.1141`, beating all individual `v1` models.
- *Speaker note:* Even as a standalone CPU retriever, TransitionGraph captures immediate spatial transitions and repeat habits effectively.

---

### Slide 7: New Retriever (2) -- LightGCL (SVD Graph Contrastive Learning)
- **Core Idea (Lecture Ch. 3.2.5 & 10.5.2):** Contrast 2-layer LightGCN propagation against a rank-16 truncated SVD global view to mitigate 0.048% interaction sparsity.
- **Empirical Calibration:** Using **16 BPR negatives** + `cl_weight = 0.02` prevented contrastive collapse (`222.67 MB` peak VRAM).
- **Test Performance:** `NDCG@10 = 0.0590` (**+29.1%** vs. `cf_bpr` `0.0457`, $p_{\text{Holm}} = 2.53\times 10^{-20}$); **Tail Recall@10 = `0.1129`** (**11.7x** `cf_bpr`).
- *Speaker note:* Balancing BPR and SVD contrastive signals boosts overall CF accuracy while recovering 11.7x more long-tail venues.

---

### Slide 8: Sequential Upgrade -- STSASRecPlus (TiSASRec + STAN + LSTUR + ROTAN + LA-Softmax)
- **Core Idea (Lectures Ch. 6.5.7 & 9.5 + KDD'24 / NeurIPS'24):** Inject pairwise spatial-temporal attention biases, gated long-term user vectors (`user_dropout=0.2`), target-time 2D rotation, and residual inductive Content Gate.
- **Loss Calibration:** Switched from 64-negative summed `gBCE` (`val_NDCG@10 = 0.0806`) to **Logit-Adjusted Sampled Softmax ($\tau_{la}=0.10$) + 15% GPU Geo-Hard Negatives** (`val_NDCG@10 = 0.1184`, `260.42 MB` VRAM).
- **Test Performance:** **`NDCG@10 = 0.1205`** (+33.7% vs. `SASRec` v1 `0.0901`, $p_{\text{Holm}} = 3.34\times 10^{-75}$); `Recall@1` jumps 2.6x (`0.0259 -> 0.0671`).
- *Speaker note:* Logit-Adjusted Sampled Softmax with 15% geographic hard negatives resolved gBCE gradient skew and sharpened top-1 ranking.

---

### Slide 9: Contrastive Upgrade -- CoSeRec (Length-Adaptive ItemCF-IUF)
- **Core Idea (Lectures Ch. 10.4 & 10.1.3):** Fix `CL4SRec` degradation on `58.6%` length-2 trails via informative, length-adaptive augmentations.
- **Mechanism:** Build top-8 neighbor table combining **ItemCF-IUF** ($1/\log(1+|I_u|)$), spatial decay, and category match; restrict short trails ($\le 3$) to *Insert*, *Substitute*, and *SimCSE dropout* (no Crop/Reorder).
- **Test Performance:** **`NDCG@10 = 0.1080`** (**+21.3%** vs. `CL4SRec` v1 `0.0890`, $p_{\text{Holm}} = 4.69\times 10^{-32}$); `Recall@1` +135% (`0.0253 -> 0.0595`).
- *Speaker note:* Informative ItemCF-IUF substitutions and length adaptivity validate the course critique of random CL operations on short sessions.

---

### Slide 10: Stage-2 Reranker -- 30-Feature LightGBM LambdaRank v2
- **Upgrade Summary:** Expanded from 18 to **30 features** across all Stage-1 models, `PIF`, `user_cat_ratio`, `poi_time_slot_pop`, and `dist_to_user_centroid_km`; converged at tree `47` on validation.
- **Top Gain Drivers:** `user_poi_pif_log` (`51.54%`), `lightgcl_rank_inv` (`11.01%`), `dist_km` (`5.21%`), `st_plus_rank_inv` (`5.20%`), `coserec_rank_inv` (`3.60%`), `user_cat_ratio` (`3.00%`).
- *Speaker note:* LambdaRank integrates personal repeat behavior with deep spatio-temporal and graph signals seamlessly on CPU.

---

### Slide 11: Main Test Benchmark -- All 12 Models (Full Ranking over 39,113 POIs)
- **Headline Table (`18,409` trails):**
  - `popularity`: `R@1=0.0138`, `R@10=0.0648`, `NDCG@10=0.0355`
  - `lightgcl` (v2): `R@1=0.0144`, `R@10=0.1251`, `NDCG@10=0.0590`
  - `sequential` (v1): `R@1=0.0259`, `R@10=0.1626`, `NDCG@10=0.0901`
  - `coserec` (v2): `R@1=0.0595`, `R@10=0.1649`, `NDCG@10=0.1080`
  - `st_sasrec_plus` (v2): `R@1=0.0671`, `R@10=0.1821`, `NDCG@10=0.1205`
  - `transition_graph` (v2): `R@1=0.1141`, `R@10=0.3068`, `NDCG@10=0.2021`
  - `ltr_lgbm` v1 (snapshot): `R@1=0.0881`, `R@10=0.2539`, `NDCG@10=0.1641`, `Cov@10=0.4520`
  - **`ltr_lgbm` v2:** **`R@1=0.1578`, `R@10=0.3555`, `NDCG@10=0.2500`, `MRR@10=0.2170`, `Cov@10=0.6023`**
- **Figure:** `benchmark_comparison.png`.
- *Speaker note:* Across all accuracy metrics, `ltr_lgbm` v2 establishes a clear margin while covering 60.23% of the 39,113-venue catalog.

---

### Slide 12: Direct v1 vs. v2 Progression, Significance & 3-Seed Stability
- **`ltr_lgbm` v2 vs. v1 Gains:** `Recall@1 +79.1%`, `Recall@10 +40.0%`, `NDCG@10 +52.4%`, `MRR@10 +59.4%`, `Coverage@10 +33.2%`.
- **5,000-Resample Paired Bootstrap & Holm-Wilcoxon (`NDCG@10`):** Every v2 upgrade is statistically significant ($p_{\text{Holm}} \le 2.53\times 10^{-20}$; `ltr_lgbm` v2 vs. v1: `+0.0859`, CI `[+0.0819, +0.0901]`, $p_{\text{Holm}} < 10^{-100}$).
- **3-Seed Stability (42, 43, 44):** `ltr_lgbm` v2 achieves `NDCG@10 = 0.2510 +/- 0.0059`, `Recall@10 = 0.3561 +/- 0.0048`.
- **Figure:** `v1_vs_v2_comparison.png`.
- *Speaker note:* Tight confidence intervals and low multi-seed standard deviation confirm the v2 gains are systematic, not random noise.

---

### Slide 13: Ablations & Honest Negative Findings (RQ2, RQ3)
- **Hybrid & SASRec Ablations:** Removing `sequential` drops Hybrid `NDCG@10` to `0.0728`, whereas removing noisy `content` rises slightly to `0.1043`. Inside `SASRec`, full context raises `Recall@1` by +35.6% (`0.0259` vs. `0.0191`) while `id_only` retains `Recall@10 = 0.1720`.
- **Negative Findings Reported:** Un-normalized 64-negative `gBCE` (`val_NDCG@10 = 0.0806`) and `CL4SRec` v1 (`0.0890` vs. `0.0901`) failed to outperform baselines until replaced by `LA-Softmax` and `CoSeRec`.
- **Figure:** `ablation_chart.png`.
- *Speaker note:* Documenting both negative observations and component ablations grounded every architectural choice in v2.

---

### Slide 14: Slice Performance -- Resolving the Manhattan Bottleneck
- **Geographic & Length Slices (`ltr_lgbm` v1 $\rightarrow$ v2 `NDCG@10`):**
  - `manhattan` (`13,891` queries): `0.1448 ->` **`0.2259` (+56.0%)**; `Recall@1`: `0.0772 -> 0.1417`.
  - `short_trail` (`10,798`): `0.1579 -> 0.2381` (+50.8%).
  - `medium_trail` (`5,595`): `0.1619 -> 0.2518` (+55.5%).
  - `long_trail` (`2,016`): `0.2031 -> 0.3087` (`R@10 = 0.4355`).
  - `outer_boroughs` (`4,518`): `0.2233 -> 0.3240` (+45.1%).
- **Figure:** `slice_performance.png`.
- *Speaker note:* Fixing Manhattan candidate truncation drove the largest single slice gain (+56.0% NDCG@10 on 75.5% of test queries).

---

### Slide 15: Head / Mid / Tail Breakdown & Counterfactual IPS / SNIPS Evaluation
- **Head / Mid / Tail (`ltr_lgbm` v2 `NDCG@10` / `R@10`):** Head (`12,351`) `0.3189 / 0.4430`; Mid (`2,872`) `0.1911 / 0.2939` (`7.3x` `SASRec` v1); Tail (`1,550`) `0.0735 / 0.1477`.
- **LightGCL Tail Lift:** `Tail Recall@10 = 0.1129`, **11.7x higher** than `cf_bpr` (`0.0097`).
- **Propensity-Debiased `SNIPS_NDCG@10`:** `ltr_lgbm` v2 leads at **`0.2078`** (`SNIPS_R@10 = 0.3078`), `transition_graph = 0.1616`, `st_sasrec_plus = 0.0805` (vs. `SASRec` v1 `0.0565`).
- **Figure:** `head_mid_tail_chart.png`.
- *Speaker note:* Counterfactual SNIPS auditing verifies that gains are not merely artifacts of head-item popularity bias.

---

### Slide 16: Beyond-Accuracy, Fairness Auditing & Inductive Cold-Item (4,608 POIs)
- **Beyond-Accuracy:** `ltr_lgbm` v2 cuts `Top1Pct_Pop_Share` from `38.78% ->` **`31.03%`** (`st_sasrec_plus` cuts from `50.66% -> 33.74%`), raises `LongTail_Ratio` to **`20.87%`**, `Novelty@10 = 13.03`, `Coverage@10 = 0.6023`.
- **Fairness Audit:** Manhattan exposure gap is `0.0114` (`76.59%` vs. `75.46%` GT); surfaces `490/569` categories (`Cat_JSD = 0.0114`; `st_sasrec_plus` lowest at `0.0098`).
- **Inductive Cold-Item (`1,636` trails / `4,608` unseen POIs):** `spatial_only` `NDCG@10 = 0.1220`, `st_plus_inductive_spatial = 0.1188` (`Cov@10 = 0.9201`, beating `v1` `inductive_content_spatial` `0.0969`).
- **Figure:** `accuracy_vs_novelty.png`.
- *Speaker note:* Accuracy gains come alongside healthier catalog coverage, category balance, and reduced head concentration.

---

### Slide 17: CPU Serving Architecture (`< 150 ms`) & Knowledge-Based Features
- **Online Pipeline (FastAPI CPU + React/Leaflet):**
  - Pre-cached embedding matrices + vectorized MMR $\rightarrow$ all 12 models serve **`< 150 ms`**.
  - **Switching Hybrid (`routing_mode`):** `ltr_v2_full`, `switching_cold_trail`, `switching_cold_gps`.
  - **TreeSHAP Explanations:** Exact `pred_contrib=True` on Top-$K$ candidates (`< 1 ms`), surfacing top 3 positive/negative drivers.
  - **Constraint Relaxation & Dynamic Critiquing:** Automatic radius/category relaxation (`Repair Proposal`) + one-click `Closer`, `More Novel`, `Diff Category`, `Similar Vibe`, and `Dismiss`.
- *Speaker note:* The serving layer pairs sub-150 ms CPU inference with transparent explanations and interactive critiquing controls.

---

### Slide 18: Interactive Live Demo Workflow
1. **Returning Tourist Mode:** Replay real Manhattan trajectories with ground-truth overlay, compare `ltr_lgbm` v2 vs. `popularity` / `SASRec`, and inspect `TreeSHAP` bars inside `Scores`.
2. **Cold-Start & Dynamic Critiquing:** Switch to `Cold-Start Tourist`, pick initial POIs via map click or address-annotated search (`Locate`), then apply `More Novel` or `Diff Category` critiques.
3. **Constraint Relaxation:** Set a `0.5 km` radius with a sparse category to trigger the automated `Repair Proposal` banner.
- *Speaker note:* We now briefly walk through these three scenarios in the live React + FastAPI application.

---

### Slide 19: Technical Challenges, Root Causes & Verified Solutions
- **Manhattan Stage-1 Starvation (`46.34%`):** Truncating `15 km` purely by `global_pop` $\rightarrow$ 5-source union with Nearest-150 Haversine (`60.81%`).
- **`gBCE` Slow Convergence (`0.0806`):** Un-normalized 64 softplus negatives caused 255:1 skew $\rightarrow$ **LA-Softmax ($\tau_{la}=0.10$) + 15% Geo-Hard Negatives** (`0.1205`).
- **`CL4SRec` Short-Trail Drop:** Random Crop/Mask broke length-2 trails $\rightarrow$ **`CoSeRec`** (ItemCF-IUF Insert/Substitute + SimCSE).
- **Cold-Start API `155.35 ms`:** Per-request embedding copies & scalar MMR $\rightarrow$ Startup caching + vectorized MMR (`15/15 pytest PASSED < 150 ms`).
- *Speaker note:* Each bottleneck was diagnosed empirically and verified through automated regression tests.

---

### Slide 20: Attribution, Limitations & Future Work
- **Attribution:** Public `Massive-STEPS-New-York` dataset and open-source libraries (`PyTorch`, `implicit`, `LightGBM`, `FastAPI`, `React`, `Leaflet`); team built the anti-leakage pipeline, 12 unified models, statistical/IPS/fairness suite, CPU engine, interactive UI, and 15 tests.
- **Limitations:** Offline zero-history `cold_user` ($n = 11$) lacks overlap; no session hypergraphs or review text yet.
- **Future Work:** Incorporate spatio-temporal hypergraphs (`STHGCN`), POI review text encoders, and active cold-start preference elicitation.
- *Speaker note:* Clear attribution and transparent scoping highlight concrete directions for future extension.

---

### Slide 21: Conclusion
- Delivered a **12-model** context-aware Next-POI system grounded in HUST IT4613 theory and 2020--2025 RecSys studies.
- Lifted `ltr_lgbm` from `NDCG@10 = 0.1641` (v1) to **`0.2500` (v2, +52.4%)**, `Recall@10 = 0.3555`, `Coverage@10 = 0.6023`, and Manhattan `+56.0%` ($p_{\text{Holm}} < 10^{-100}$).
- Deployed 100% on CPU (`< 150 ms`) with **TreeSHAP**, **Switching Hybrid**, **Constraint Relaxation**, and **Dynamic Critiquing** (`15/15` tests passing).
- *Speaker note:* Thank you for your attention; we are ready for questions and the live system demonstration.

---

### Backup Slide 1 (Q&A): Full 12-Model & v1 Snapshot Metrics Table
- Complete 13-row table with exact `Recall@K`, `NDCG@K`, `MRR@10`, `Coverage@10`, and `in_vocab Recall@10`.
- *Speaker note:* Reference slide for detailed per-model numerical questions.

### Backup Slide 2 (Q&A): Head / Mid / Tail Breakdown & Case Studies (`case_studies.json`)
- Detailed Head (`12,351`), Mid (`2,872`), Tail (`1,550`) rows plus `2013_1024340` (success) and `2013_1014086` (Times Square error analysis).
- *Speaker note:* Reference slide for long-tail behavior and qualitative error inspection.

### Backup Slide 3 (Q&A): GPU Resource Profile & Git Reproduction Guide
- Peak VRAM (`lightgcl`: `222.67 MB`, `st_sasrec_plus`: `260.42 MB`, `coserec`: `508.98 MB` on 6 GB RTX 3060) and git commands across `archive/v1-baseline` and `feat/recsys-v2-upgrades`.
- *Speaker note:* Reference slide for hardware budget and reproducibility inquiries.
