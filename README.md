# NYC Context-Aware Next-POI Tourist Recommender (HUST IT4613)

End-to-end recommender system for Next-POI tourist recommendation in New York City using `CRUISEResearchGroup/Massive-STEPS-New-York` (`tabular` config). Grounded in HUST IT4613 lecture notes (`docs/Recsys_lecture_note.pdf`) and recent RecSys / Next-POI research (2020-2025), implementing and benchmarking **12 models** alongside a `< 150 ms` CPU-served FastAPI backend and an interactive React + Leaflet map UI.

- **Git Branches:**
  - `archive/v1-baseline`: Frozen snapshot of the original 8-model v1 project (`artifacts/v1_baseline_snapshot/`).
  - `feat/recsys-v2-upgrades`: Upgraded v2 system (12 models, TreeSHAP, Switching Hybrid, Constraint Relaxation, Critiquing, Head/Mid/Tail, IPS/SNIPS & Fairness audits).
- **Detailed v1-to-v2 Technical Comparison Report (Vietnamese):** [docs/IMPROVEMENT_REPORT_V1_TO_V2.md](docs/IMPROVEMENT_REPORT_V1_TO_V2.md)

---

## 1. Repository Structure

```text
Recommender/
+-- configs/
|   +-- data.yaml                # Dataset and EDA/preprocessing paths
|   +-- baselines.yaml           # Popularity, BPR-MF, Content-Based, TransitionGraph, LightGCL
|   +-- sequential.yaml          # SASRec, CL4SRec, STSASRecPlus, CoSeRec CUDA configs
|   \-- hybrid.yaml              # Candidate retrieval & fusion weights
+-- data/                        # Raw and processed Parquet/BallTree artifacts
+-- artifacts/                   # Checkpoints, EDA plots, benchmark tables, v1_baseline_snapshot/
+-- src/
|   +-- utils/                   # seed.py, geo.py (Haversine + BallTree), io.py
|   +-- data/                    # download_eda.py, preprocess.py, dataset.py
|   +-- models/                  # base.py, popularity.py, cf_bpr.py, content_based.py,
|   |                            # transition_graph.py, lightgcl.py, sequential.py, sequential_cl.py,
|   |                            # st_sasrec_plus.py, coserec.py, hybrid.py, reranker_ltr.py
|   +-- evaluation/              # metrics.py, benchmark.py, run_experiments.py, statistical_audit.py
|   \-- train.py                 # Unified training CLI (12 models)
+-- app/
|   +-- backend/                 # FastAPI CPU inference API (TreeSHAP, Switching, Critiquing, Relaxation)
|   \-- frontend/                # Vite + React + Leaflet interactive NYC map UI
+-- docs/                        # Improvement report (v1->v2), Report, 4:3 slides, EN/VI docs, Lecture notes
+-- scripts/                     # package_submission.py
+-- tests/                       # test_api.py, test_data_integrity.py, test_models.py (15 tests)
+-- requirements.txt
\-- README.md
```

---

## 2. Environment Setup

### Python Environment (Recommended: Python 3.12 via `uv`)
```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

### Node.js Frontend Setup (Node 18+ / 22+)
```powershell
cd app/frontend
npm install
```

---

## 3. Data Pipeline & Model Training

1. **Download Dataset & Run EDA**
   ```powershell
   .venv\Scripts\python.exe -m src.data.download_eda --config configs/data.yaml
   ```
2. **Preprocess Splits, Mappings, Metadata & BallTree**
   ```powershell
   .venv\Scripts\python.exe -m src.data.preprocess --config configs/data.yaml
   ```
3. **Train All Models (CPU Baselines/Graph + CUDA Sequential/GraphCL + CPU LTR v2)**
   ```powershell
   .venv\Scripts\python.exe -m src.train --model all
   ```
   Or train v2 models individually:
   ```powershell
   .venv\Scripts\python.exe -m src.train --model transition_graph --config configs/baselines.yaml
   .venv\Scripts\python.exe -m src.train --model lightgcl --config configs/baselines.yaml
   .venv\Scripts\python.exe -m src.train --model st_sasrec_plus --config configs/sequential.yaml
   .venv\Scripts\python.exe -m src.train --model coserec --config configs/sequential.yaml
   .venv\Scripts\python.exe -m src.train --model ltr_lgbm --config configs/hybrid.yaml
   ```
4. **Run Offline Benchmark & Research Audits (18,409 Trails, Full-Ranking over 39,113 POIs)**
   ```powershell
   .venv\Scripts\python.exe -m src.evaluation.run_experiments
   .venv\Scripts\python.exe -m src.evaluation.statistical_audit
   ```

---

## 4. Offline Test Benchmark Results (12 Models)

| Model | Recall@1 | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 | MRR@10 | Coverage@10 | in_vocab Recall@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `popularity` | 0.0138 | 0.0425 | 0.0648 | 0.0283 | 0.0355 | 0.0266 | 0.0184 | 0.0711 |
| `cf_bpr` | 0.0169 | 0.0545 | 0.0859 | 0.0356 | 0.0457 | 0.0335 | 0.2135 | 0.0943 |
| `content_based` | 0.0022 | 0.0183 | 0.0294 | 0.0106 | 0.0142 | 0.0095 | 0.8190 | 0.0323 |
| `lightgcl` | 0.0144 | 0.0681 | 0.1251 | 0.0409 | 0.0590 | 0.0393 | 0.3940 | 0.1373 |
| `sequential` (`SASRec` v1) | 0.0259 | 0.1225 | 0.1626 | 0.0771 | 0.0901 | 0.0674 | 0.3616 | 0.1785 |
| `sequential_cl` (`CL4SRec` v1) | 0.0253 | 0.1225 | 0.1600 | 0.0768 | 0.0890 | 0.0666 | 0.3537 | 0.1756 |
| `coserec` (v2) | 0.0595 | 0.1313 | 0.1649 | 0.0971 | 0.1080 | 0.0903 | 0.4193 | 0.1809 |
| `st_sasrec_plus` (v2) | 0.0671 | 0.1461 | 0.1821 | 0.1088 | 0.1205 | 0.1012 | 0.4132 | 0.1998 |
| `hybrid` (Weighted v1) | 0.0121 | 0.1467 | 0.1989 | 0.0836 | 0.1006 | 0.0697 | 0.4297 | 0.2183 |
| `hybrid_rrf` (v1) | 0.0148 | 0.1334 | 0.1740 | 0.0781 | 0.0913 | 0.0652 | 0.3729 | 0.1910 |
| `transition_graph` (v2) | 0.1141 | 0.2460 | 0.3068 | 0.1825 | 0.2021 | 0.1696 | 0.5540 | 0.3367 |
| **`ltr_lgbm` (v2)** | **0.1578** | **0.2951** | **0.3555** | **0.2305** | **0.2500** | **0.2170** | **0.6023** | **0.3902** |

*(v1 baseline `ltr_lgbm` scored R@1=0.0881, R@10=0.2539, NDCG@10=0.1641; Stage-1 candidate recall improved from `0.4634` to `0.6081`.)*

---

## 5. Launching the Web Prototype

1. **Start FastAPI CPU Backend (Port 8000):**
   ```powershell
   .venv\Scripts\python.exe -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
   ```
2. **Start Vite + React + Leaflet Frontend (Port 5173):**
   ```powershell
   cd app/frontend
   npm run dev
   ```
   Open `http://127.0.0.1:5173` in your browser. Features include Switching Hybrid routing, TreeSHAP feature explanations (`Scores` popup), Constraint Relaxation repair proposals, and interactive Dynamic Critiquing (`Closer`, `More Novel`, `Diff Category`, `Similar Vibe`, `Dismiss`).

---

## 6. Verification & Packaging

- **Run Full Test Suite (15 tests: API <150ms latency, Data Integrity, Models, TreeSHAP, Relaxation, Critiquing):**
  ```powershell
  .venv\Scripts\python.exe -m pytest tests/ -v
  ```
- **Build Production Frontend Bundle:**
  ```powershell
  cd app/frontend; npm run build
  ```
- **Create Clean Submission Zip:**
  ```powershell
  .venv\Scripts\python.exe scripts/package_submission.py
  ```

---

## 7. Detailed Documentation

- **Final Submission Drafts (Report & Slides, EN/VI in MD & LaTeX):** `docs/final_drafts/`
  - [Final Report VI (Markdown)](docs/final_drafts/final_report_vi.md) | [Final Report VI (LaTeX)](docs/final_drafts/final_report_vi.tex)
  - [Final Report EN (Markdown)](docs/final_drafts/final_report_en.md) | [Final Report EN (LaTeX)](docs/final_drafts/final_report_en.tex)
  - [Final Presentation VI (Markdown)](docs/final_drafts/final_presentation_vi.md) | [Final Presentation VI (LaTeX 4:3)](docs/final_drafts/final_presentation_vi.tex)
  - [Final Presentation EN (Markdown)](docs/final_drafts/final_presentation_en.md) | [Final Presentation EN (LaTeX 4:3)](docs/final_drafts/final_presentation_en.tex)
- **v1 -> v2 Improvement & Comparison Report (Vietnamese):** [docs/IMPROVEMENT_REPORT_V1_TO_V2.md](docs/IMPROVEMENT_REPORT_V1_TO_V2.md)
- **English Technical Documentation:** [docs/PROJECT_DOCUMENTATION_EN.md](docs/PROJECT_DOCUMENTATION_EN.md)
- **Vietnamese Technical Documentation:** [docs/PROJECT_DOCUMENTATION_VI.md](docs/PROJECT_DOCUMENTATION_VI.md)
- **15-Minute Presentation & Live Demo Script:** [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md)
- **Vietnamese Evaluation Milestone Presentation (LaTeX Beamer):** [docs/presentation_milestone_vi.tex](docs/presentation_milestone_vi.tex)
- **LaTeX Academic Report Template:** [docs/report_template.tex](docs/report_template.tex)
- **Architecture Diagram (Mermaid):** [docs/architecture.mmd](docs/architecture.mmd)
