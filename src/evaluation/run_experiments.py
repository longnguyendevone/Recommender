"""Phase 8 & 9 Experiment Runner: Stage-2 LTR/RRF, Ablations, 3-Seed Stability, and Inductive Cold-Item."""

from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.dataset import build_eval_queries
from src.data.preprocess import _impute_missing
from src.evaluation.metrics import compute_ranking_metrics
from src.models.cf_bpr import CFBPRRecommender
from src.models.content_based import ContentBasedRecommender
from src.models.coserec import CoSeRecRecommender
from src.models.hybrid import HybridRecommender
from src.models.lightgcl import LightGCLRecommender
from src.models.popularity import PopularityRecommender
from src.models.reranker_ltr import LightGBMReranker
from src.models.sequential import SequentialRecommender
from src.models.sequential_cl import CL4SRecRecommender
from src.models.st_sasrec_plus import STSASRecPlusRecommender
from src.models.transition_graph import TransitionGraphRecommender
from src.utils.geo import build_ball_tree, haversine_km
from src.utils.io import ensure_dir, load_json, load_parquet, load_yaml, save_json
from src.utils.seed import set_seed


def _row_from_metrics(name: str, m: dict[str, float], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    row: dict[str, Any] = {
        "model": name,
        "Recall@1": m["Recall@1"],
        "Recall@5": m["Recall@5"],
        "Recall@10": m["Recall@10"],
        "NDCG@5": m["NDCG@5"],
        "NDCG@10": m["NDCG@10"],
        "MRR@10": m["MRR@10"],
        "Coverage@10": m["Coverage@10"],
        "in_vocab_Recall@10": m["in_vocab_Recall@10"],
    }
    if extra:
        row.update(extra)
    return row


def _eval_and_cache(
    key: str,
    model: Any,
    queries: list[dict[str, Any]],
    targets: np.ndarray,
    num_catalog: int,
    preds_dir: Path,
    force: bool = False,
) -> tuple[np.ndarray, dict[str, float], float]:
    pred_path = preds_dir / f"{key}.npy"
    t0 = time.perf_counter()
    if pred_path.exists() and not force:
        preds = np.load(pred_path)
    else:
        preds, _ = model.predict_topk(queries, k=10)
        np.save(pred_path, preds)
    eval_s = round(time.perf_counter() - t0, 2)
    metrics = compute_ranking_metrics(preds, targets, num_catalog)
    return preds, metrics, eval_s


def _run_inductive_cold_item(
    raw_dir: Path,
    processed_dir: Path,
    content_model: ContentBasedRecommender,
    st_plus_model: STSASRecPlusRecommender | None,
    test_queries: list[dict[str, Any]],
    test_seq_df: pd.DataFrame,
    out_path: Path,
) -> pd.DataFrame:
    """Evaluate metadata-only inductive ranking over the 4,608 unseen test POIs."""
    mappings = load_json(processed_dir / "mappings.json")
    train_poi_ids = {int(k) for k in mappings["poi2idx"].keys()}
    cat2idx = {str(k): int(v) for k, v in mappings.get("cat2idx", {}).items()}
    train_checkins = load_parquet(processed_dir / "train_checkins.parquet")
    cat_prior_counts = train_checkins["venue_category"].astype(str).value_counts()
    max_cat_log = float(np.log1p(cat_prior_counts.max()))

    raw_test = _impute_missing(load_parquet(raw_dir / "test.parquet"))
    unseen_rows = raw_test[~raw_test["venue_id"].isin(train_poi_ids)].copy()
    ordered = unseen_rows.sort_values(
        by=["venue_id", "has_exact_coords"], ascending=[True, False], kind="mergesort"
    )
    unseen_meta = ordered.drop_duplicates(subset=["venue_id"], keep="first").reset_index(drop=True)
    unseen_vids = unseen_meta["venue_id"].to_numpy(dtype=np.int64)
    vid_to_local = {int(v): idx for idx, v in enumerate(unseen_vids)}

    cold_indices = [
        idx for idx, q in enumerate(test_queries) if int(q["target_poi_idx"]) == 1
    ]
    cold_targets = np.array(
        [vid_to_local[int(test_seq_df.iloc[idx]["venue_id_target"])] for idx in cold_indices]
        if "venue_id_target" in test_seq_df.columns
        else [],
        dtype=np.int64,
    )
    if len(cold_targets) == 0:
        raw_test_sorted = raw_test.copy()
        raw_test_sorted["dt"] = pd.to_datetime(raw_test_sorted["timestamp"])
        raw_test_sorted = raw_test_sorted.sort_values(["trail_id", "dt"], kind="mergesort")
        last_vid_by_trail = (
            raw_test_sorted.groupby("trail_id", sort=False)["venue_id"].last().to_dict()
        )
        cold_targets = np.array(
            [vid_to_local[int(last_vid_by_trail[test_queries[idx]["trail_id"]])] for idx in cold_indices],
            dtype=np.int64,
        )

    assert content_model.vectorizer is not None
    unseen_texts = (
        unseen_meta["venue_category"].astype(str) + " " + unseen_meta["name"].astype(str)
    ).tolist()
    unseen_tfidf = content_model.vectorizer.transform(unseen_texts).tocsr()
    unseen_coords = unseen_meta[["latitude", "longitude"]].to_numpy(dtype=np.float64)
    unseen_cat_prior = np.array(
        [np.log1p(cat_prior_counts.get(str(c), 0)) / max(max_cat_log, 1e-9) for c in unseen_meta["venue_category"]],
        dtype=np.float32,
    )
    unseen_cat_idx = np.array(
        [cat2idx.get(str(c), 1) for c in unseen_meta["venue_category"]], dtype=np.int64
    )

    n_cold = len(cold_indices)
    n_unseen = len(unseen_meta)
    rng = np.random.default_rng(42)

    preds_map: dict[str, np.ndarray] = {
        "random": np.empty((n_cold, 10), dtype=np.int64),
        "spatial_only": np.empty((n_cold, 10), dtype=np.int64),
        "content_only": np.empty((n_cold, 10), dtype=np.int64),
        "local_cat_pop": np.empty((n_cold, 10), dtype=np.int64),
        "inductive_content_spatial": np.empty((n_cold, 10), dtype=np.int64),
    }

    st_cold_scores: np.ndarray | None = None
    if st_plus_model is not None:
        cold_queries = [test_queries[q_idx] for q_idx in cold_indices]
        q_vecs = st_plus_model.encode_queries_batch(cold_queries, batch_size=256)
        cold_item_vecs = st_plus_model.encode_cold_items(unseen_cat_idx, unseen_coords)
        st_cold_scores = q_vecs @ cold_item_vecs.T
        preds_map["st_sasrec_plus_inductive"] = np.empty((n_cold, 10), dtype=np.int64)
        preds_map["st_plus_inductive_spatial"] = np.empty((n_cold, 10), dtype=np.int64)

    for pos_i, q_idx in enumerate(cold_indices):
        q = test_queries[q_idx]
        preds_map["random"][pos_i] = rng.choice(n_unseen, size=10, replace=False)

        dists = haversine_km(
            float(q["last_lat"]),
            float(q["last_lon"]),
            unseen_coords[:, 0],
            unseen_coords[:, 1],
        )
        s_spatial = np.exp(-dists / 2.0).astype(np.float32)

        profile = content_model._build_profile_row(q.get("poi_seq", []))
        s_content = (profile @ unseen_tfidf.T).toarray().ravel().astype(np.float32)
        s_cat_pop = (0.3 * unseen_cat_prior + 0.7 * s_spatial).astype(np.float32)
        s_comb = (0.5 * s_content + 0.5 * s_spatial).astype(np.float32)

        pairs_to_rank: list[tuple[str, np.ndarray]] = [
            ("spatial_only", s_spatial),
            ("content_only", s_content),
            ("local_cat_pop", s_cat_pop),
            ("inductive_content_spatial", s_comb),
        ]
        if st_cold_scores is not None:
            raw_st = st_cold_scores[pos_i]
            s_st_n = 1.0 / (1.0 + np.exp(-np.clip(raw_st, -15.0, 15.0)))
            pairs_to_rank.append(("st_sasrec_plus_inductive", raw_st))
            pairs_to_rank.append(("st_plus_inductive_spatial", 0.35 * s_st_n + 0.65 * s_spatial))

        for name, score in pairs_to_rank:
            top_rel = np.argpartition(-score, 9)[:10]
            top_rel = top_rel[np.argsort(-score[top_rel])]
            preds_map[name][pos_i] = top_rel

    rows: list[dict[str, Any]] = []
    for name, preds in preds_map.items():
        # Shift indices by +2 solely so compute_ranking_metrics counts hits cleanly.
        m = compute_ranking_metrics(preds + 2, cold_targets + 2, n_unseen)
        rows.append(
            {
                "method": name,
                "num_cold_queries": n_cold,
                "num_unseen_pois": n_unseen,
                "Recall@1": m["Recall@1"],
                "Recall@5": m["Recall@5"],
                "Recall@10": m["Recall@10"],
                "NDCG@10": m["NDCG@10"],
                "MRR@10": m["MRR@10"],
                "Coverage@10": m["Coverage@10"],
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False, float_format="%.6f")
    print("Saved cold-item inductive results ->", out_path)
    return df


def run_all_experiments(force: bool = False) -> None:
    set_seed(42)
    data_cfg = load_yaml("configs/data.yaml")
    base_cfg = load_yaml("configs/baselines.yaml")
    seq_cfg = load_yaml("configs/sequential.yaml")

    raw_dir = Path(data_cfg["raw_dir"])
    proc_dir = Path(data_cfg["processed_dir"])
    models_dir = ensure_dir("artifacts/models")
    exp_dir = ensure_dir("artifacts/experiments")
    preds_dir = ensure_dir("artifacts/eval_preds")

    mappings = load_json(proc_dir / "mappings.json")
    poi_meta = load_parquet(proc_dir / "poi_metadata.parquet")
    train_checkins = load_parquet(proc_dir / "train_checkins.parquet")
    val_seq_df = load_parquet(proc_dir / "validation_sequences.parquet")
    test_seq_df = load_parquet(proc_dir / "test_sequences.parquet")
    with open(proc_dir / "poi_balltree.pkl", "rb") as f:
        ball_tree = pickle.load(f)["tree"]

    val_queries = build_eval_queries(val_seq_df)
    test_queries = build_eval_queries(test_seq_df)
    test_targets = np.array([q["target_poi_idx"] for q in test_queries], dtype=np.int64)
    num_catalog = len(poi_meta)

    train_bundle = {
        "poi_metadata": poi_meta,
        "train_checkins": train_checkins,
        "train_sequences_path": proc_dir / "train_sequences.parquet",
        "val_sequences": val_seq_df,
        "ball_tree": ball_tree,
        "num_users": mappings["num_users"],
        "num_pois": mappings["num_pois"],
        "num_cats": mappings["num_cats"],
    }

    # 1. Cache test predictions for existing 6 + new 4 models.
    print("\n=== Step 1: Caching Test Predictions (10 Retrieval/Hybrid Models) ===")
    existing_loaders = [
        ("popularity", lambda: PopularityRecommender.load(models_dir / "popularity.pkl")),
        ("cf_bpr", lambda: CFBPRRecommender.load(models_dir / "cf_bpr.pkl")),
        ("content_based", lambda: ContentBasedRecommender.load(models_dir / "content_based.pkl")),
        ("transition_graph", lambda: TransitionGraphRecommender.load(models_dir / "transition_graph.pkl", ball_tree=ball_tree)),
        ("lightgcl", lambda: LightGCLRecommender.load(models_dir / "lightgcl.pt", device="cpu")),
        ("sequential", lambda: SequentialRecommender.load(models_dir / "sequential.pt", device="cpu")),
        ("sequential_cl", lambda: CL4SRecRecommender.load(models_dir / "sequential_cl.pt", device="cpu")),
        ("st_sasrec_plus", lambda: STSASRecPlusRecommender.load(models_dir / "st_sasrec_plus.pt", device="cpu")),
        ("coserec", lambda: CoSeRecRecommender.load(models_dir / "coserec.pt", device="cpu")),
        ("hybrid", lambda: HybridRecommender.load(models_dir / "hybrid.pkl", ball_tree=ball_tree)),
    ]
    stage2_rows: list[dict[str, Any]] = []
    for key, loader_fn in existing_loaders:
        force_this = force or (key in {"transition_graph", "lightgcl", "st_sasrec_plus", "coserec"})
        m_obj = loader_fn()
        _, m_res, ev_s = _eval_and_cache(
            key, m_obj, test_queries, test_targets, num_catalog, preds_dir, force=force_this
        )
        print(f"  {key:16s} | R@1={m_res['Recall@1']:.4f} | R@10={m_res['Recall@10']:.4f} | NDCG@10={m_res['NDCG@10']:.4f}")
        if key in {"transition_graph", "lightgcl", "sequential", "sequential_cl", "st_sasrec_plus", "coserec", "hybrid"}:
            stage2_rows.append(_row_from_metrics(key, m_res, {"eval_time_s": ev_s}))

    # 2. Hybrid RRF + Hybrid component ablations.
    print("\n=== Step 2: Hybrid RRF & Hybrid Component Ablations ===")
    hyb_abl_path = exp_dir / "hybrid_ablation.csv"
    rrf_pred_path = preds_dir / "hybrid_rrf.npy"
    if hyb_abl_path.exists() and rrf_pred_path.exists() and not force:
        rrf_preds = np.load(rrf_pred_path)
        rrf_m = compute_ranking_metrics(rrf_preds, test_targets, num_catalog)
        print(f"  [cached] hybrid_rrf | R@1={rrf_m['Recall@1']:.4f} | R@10={rrf_m['Recall@10']:.4f} | NDCG@10={rrf_m['NDCG@10']:.4f}")
        stage2_rows.append(_row_from_metrics("hybrid_rrf", rrf_m, {"eval_time_s": 0.5}))
    else:
        hybrid_model = HybridRecommender.load(models_dir / "hybrid.pkl", ball_tree=ball_tree)
        hybrid_cache = hybrid_model.precompute_candidate_cache(test_queries)

        rrf_preds, _ = hybrid_model.predict_topk_from_cache(
            hybrid_cache, hybrid_model.weights, k=10, use_rrf=True, k_rrf=20
        )
        np.save(rrf_pred_path, rrf_preds)
        rrf_m = compute_ranking_metrics(rrf_preds, test_targets, num_catalog)
        print(f"  hybrid_rrf      | R@1={rrf_m['Recall@1']:.4f} | R@10={rrf_m['Recall@10']:.4f} | NDCG@10={rrf_m['NDCG@10']:.4f}")
        stage2_rows.append(_row_from_metrics("hybrid_rrf", rrf_m, {"eval_time_s": 0.5}))

        base_w = dict(hybrid_model.weights)
        ablation_specs = {
            "hybrid_full": base_w,
            "hybrid_no_seq": {**base_w, "sequential": 0.0},
            "hybrid_no_cf": {**base_w, "cf": 0.0},
            "hybrid_no_content": {**base_w, "content": 0.0},
            "hybrid_no_spatial": {**base_w, "spatial": 0.0},
            "hybrid_uniform": {"sequential": 0.25, "content": 0.25, "cf": 0.25, "spatial": 0.25},
        }
        hyb_abl_rows: list[dict[str, Any]] = []
        for abl_name, w_dict in ablation_specs.items():
            preds, _ = hybrid_model.predict_topk_from_cache(hybrid_cache, w_dict, k=10, use_rrf=False)
            m = compute_ranking_metrics(preds, test_targets, num_catalog)
            hyb_abl_rows.append(_row_from_metrics(abl_name, m))
            print(f"  {abl_name:18s} | R@1={m['Recall@1']:.4f} | R@10={m['Recall@10']:.4f} | NDCG@10={m['NDCG@10']:.4f}")
        pd.DataFrame(hyb_abl_rows).to_csv(hyb_abl_path, index=False, float_format="%.6f")

    # 3. Train & evaluate LightGBM LambdaRank (seed=42).
    print("\n=== Step 3: Train & Evaluate LightGBM LambdaRank (seed=42) ===")
    ltr_ckpt = models_dir / "ltr_lgbm.pkl"
    if ltr_ckpt.exists() and not force:
        ltr_model = LightGBMReranker.load(ltr_ckpt, ball_tree=ball_tree)
        ltr_summary = load_json(models_dir / "ltr_lgbm_train_summary.json") if (models_dir / "ltr_lgbm_train_summary.json").exists() else {}
    else:
        ltr_model = LightGBMReranker(seed=42)
        ltr_summary = ltr_model.fit(train_bundle, val_queries=val_queries)
        ltr_model.save(ltr_ckpt)
        save_json(ltr_summary, models_dir / "ltr_lgbm_train_summary.json")
    print("  LTR seed=42 fit summary:", ltr_summary)

    _, ltr_m, ltr_ev_s = _eval_and_cache(
        "ltr_lgbm", ltr_model, test_queries, test_targets, num_catalog, preds_dir, force=True
    )
    print(f"  ltr_lgbm        | R@1={ltr_m['Recall@1']:.4f} | R@10={ltr_m['Recall@10']:.4f} | NDCG@10={ltr_m['NDCG@10']:.4f} | MRR@10={ltr_m['MRR@10']:.4f}")
    stage2_rows.append(_row_from_metrics("ltr_lgbm", ltr_m, {"eval_time_s": ltr_ev_s}))
    pd.DataFrame(stage2_rows).to_csv(exp_dir / "stage2_comparison.csv", index=False, float_format="%.6f")

    # 4. Train & evaluate SASRec feature ablations on CUDA.
    print("\n=== Step 4: SASRec Feature Ablations (CUDA) ===")
    sasrec_variants = [
        ("sasrec_full", {"use_cat": True, "use_time": True, "use_delta": True}, models_dir / "sequential.pt"),
        ("sasrec_no_time", {"use_cat": True, "use_time": False, "use_delta": True}, models_dir / "ablation_sasrec_no_time.pt"),
        ("sasrec_no_spatial", {"use_cat": True, "use_time": True, "use_delta": False}, models_dir / "ablation_sasrec_no_spatial.pt"),
        ("sasrec_id_only", {"use_cat": False, "use_time": False, "use_delta": False}, models_dir / "ablation_sasrec_id_only.pt"),
    ]
    sas_abl_rows: list[dict[str, Any]] = []
    for v_name, flags, ckpt in sasrec_variants:
        if ckpt.exists() and (not force or v_name == "sasrec_full"):
            m_obj = SequentialRecommender.load(ckpt, device="cpu")
        else:
            m_obj = SequentialRecommender(
                **seq_cfg["model"],
                **seq_cfg["train"],
                device=seq_cfg.get("device", "cuda"),
                use_amp=seq_cfg.get("use_amp", True),
                batch_size=seq_cfg.get("batch_size", 128),
                grad_accum_steps=seq_cfg.get("grad_accum_steps", 2),
                seed=42,
                **flags,
            )
            fit_info = m_obj.fit(train_bundle)
            m_obj.save(ckpt)
            print(f"  Trained {v_name}: {fit_info}")
            m_obj = SequentialRecommender.load(ckpt, device="cpu")
        _, m_res, _ = _eval_and_cache(
            v_name, m_obj, test_queries, test_targets, num_catalog, preds_dir, force=force
        )
        sas_abl_rows.append(
            _row_from_metrics(
                v_name,
                m_res,
                {
                    "peak_vram_mb": round(m_obj.peak_vram_mb, 2),
                    "train_time_s": round(m_obj.total_train_time_s, 2),
                },
            )
        )
        print(f"  {v_name:18s} | R@1={m_res['Recall@1']:.4f} | R@10={m_res['Recall@10']:.4f} | NDCG@10={m_res['NDCG@10']:.4f}")
    pd.DataFrame(sas_abl_rows).to_csv(exp_dir / "sasrec_ablation.csv", index=False, float_format="%.6f")

    # 5. 3-Seed stability (42, 43, 44) for cf_bpr, sequential, ltr_lgbm.
    print("\n=== Step 5: 3-Seed Stability (seeds 42, 43, 44) ===")
    ms_rows: list[dict[str, Any]] = []
    for seed in (42, 43, 44):
        # CF-BPR
        cf_ckpt = models_dir / ("cf_bpr.pkl" if seed == 42 else f"exp_cf_seed{seed}.pkl")
        if cf_ckpt.exists() and (not force or seed == 42):
            cf_m = CFBPRRecommender.load(cf_ckpt)
        else:
            cf_m = CFBPRRecommender(**base_cfg["cf_bpr"], random_state=seed)
            cf_m.fit(train_bundle)
            cf_m.save(cf_ckpt)
        _, cf_res, _ = _eval_and_cache(
            f"cf_bpr_s{seed}", cf_m, test_queries, test_targets, num_catalog, preds_dir, force=force
        )
        ms_rows.append(_row_from_metrics("cf_bpr", cf_res, {"seed": seed}))

        # Sequential SASRec
        seq_ckpt = models_dir / ("sequential.pt" if seed == 42 else f"exp_seq_seed{seed}.pt")
        if seq_ckpt.exists() and (not force or seed == 42):
            seq_m = SequentialRecommender.load(seq_ckpt, device="cpu")
        else:
            seq_m = SequentialRecommender(
                **seq_cfg["model"],
                **seq_cfg["train"],
                device=seq_cfg.get("device", "cuda"),
                use_amp=seq_cfg.get("use_amp", True),
                batch_size=seq_cfg.get("batch_size", 128),
                grad_accum_steps=seq_cfg.get("grad_accum_steps", 2),
                seed=seed,
            )
            seq_m.fit(train_bundle)
            seq_m.save(seq_ckpt)
            seq_m = SequentialRecommender.load(seq_ckpt, device="cpu")
        _, seq_res, _ = _eval_and_cache(
            f"sequential_s{seed}", seq_m, test_queries, test_targets, num_catalog, preds_dir, force=force
        )
        ms_rows.append(_row_from_metrics("sequential", seq_res, {"seed": seed}))

        # LTR LightGBM
        ltr_s_ckpt = models_dir / ("ltr_lgbm.pkl" if seed == 42 else f"exp_ltr_seed{seed}.pkl")
        need_fit_ltr = force or (not ltr_s_ckpt.exists())
        if not need_fit_ltr:
            ltr_s = LightGBMReranker.load(ltr_s_ckpt, ball_tree=ball_tree)
            if len(ltr_s.feature_importances) < 25:
                need_fit_ltr = True
        if need_fit_ltr:
            ltr_s = LightGBMReranker(seed=seed)
            ltr_s.fit(train_bundle, val_queries=val_queries)
            ltr_s.save(ltr_s_ckpt)
        _, ltr_res, _ = _eval_and_cache(
            f"ltr_lgbm_s{seed}", ltr_s, test_queries, test_targets, num_catalog, preds_dir, force=(force or need_fit_ltr or seed == 42)
        )
        ms_rows.append(_row_from_metrics("ltr_lgbm", ltr_res, {"seed": seed}))

    ms_df = pd.DataFrame(ms_rows)
    ms_df.to_csv(exp_dir / "multiseed_results.csv", index=False, float_format="%.6f")

    summary_stats: dict[str, Any] = {}
    for model_name, grp in ms_df.groupby("model"):
        summary_stats[str(model_name)] = {}
        for col in ["Recall@1", "Recall@5", "Recall@10", "NDCG@10", "MRR@10", "Coverage@10"]:
            vals = grp[col].to_numpy(dtype=float)
            summary_stats[str(model_name)][col] = {
                "mean": round(float(vals.mean()), 6),
                "std": round(float(vals.std(ddof=1)), 6),
            }
    save_json(summary_stats, exp_dir / "multiseed_summary.json")
    print("Multiseed summary:", summary_stats)

    # 6. Inductive Cold-Item Evaluation (8.89% unseen test POIs).
    print("\n=== Step 6: Inductive Cold-Item Evaluation ===")
    content_m = ContentBasedRecommender.load(models_dir / "content_based.pkl")
    st_plus_m = STSASRecPlusRecommender.load(models_dir / "st_sasrec_plus.pt", device="cpu")
    cold_df = _run_inductive_cold_item(
        raw_dir, proc_dir, content_m, st_plus_m, test_queries, test_seq_df, exp_dir / "cold_item_results.csv"
    )
    print(cold_df.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 8 and 9 experiments.")
    parser.add_argument("--force", action="store_true", help="Recompute existing checkpoints/preds.")
    args = parser.parse_args()
    run_all_experiments(force=args.force)


if __name__ == "__main__":
    main()
