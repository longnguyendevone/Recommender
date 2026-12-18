"""Two-stage LightGBM LambdaRank v2 reranker (CPU) with Multi-Source Stage-1, 30 Features & TreeSHAP."""

from __future__ import annotations

import pickle
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from src.data.dataset import build_eval_queries
from src.evaluation.metrics import compute_ranking_metrics
from src.models.base import BaseRecommender
from src.models.cf_bpr import CFBPRRecommender
from src.models.content_based import ContentBasedRecommender
from src.models.coserec import CoSeRecRecommender
from src.models.hybrid import _minmax_norm
from src.models.lightgcl import LightGCLRecommender
from src.models.popularity import PopularityRecommender
from src.models.sequential import SequentialRecommender
from src.models.sequential_cl import CL4SRecRecommender
from src.models.st_sasrec_plus import STSASRecPlusRecommender
from src.models.transition_graph import TransitionGraphRecommender
from src.utils.geo import build_ball_tree, haversine_km, query_radius_km
from src.utils.io import ensure_dir

FEATURE_NAMES = [
    "seq_score",
    "seq_rank_inv",
    "seq_cl_score",
    "seq_cl_rank_inv",
    "st_plus_score",
    "st_plus_rank_inv",
    "coserec_score",
    "coserec_rank_inv",
    "cf_score",
    "cf_rank_inv",
    "lightgcl_score",
    "lightgcl_rank_inv",
    "content_score",
    "content_rank_inv",
    "pop_score",
    "poi_trans_prob",
    "cat_hour_trans_prob",
    "user_poi_pif_log",
    "user_cat_ratio",
    "poi_time_slot_pop",
    "dist_to_user_centroid_km",
    "dist_km",
    "spatial_prox",
    "log_train_pop",
    "same_cat_as_last",
    "cat_trail_ratio",
    "seq_len",
    "is_known_user",
    "hour_sin",
    "hour_cos",
]

FEATURE_LABELS = {
    "seq_score": "Sequential trail affinity (SASRec)",
    "seq_rank_inv": "Top SASRec sequence rank",
    "seq_cl_score": "Contrastive trajectory score (CL4SRec)",
    "seq_cl_rank_inv": "Top CL4SRec sequence rank",
    "st_plus_score": "Spatio-temporal + ROTAN time fit (STSASRec+)",
    "st_plus_rank_inv": "Top STSASRec+ spatio-temporal rank",
    "coserec_score": "Length-adaptive contrastive score (CoSeRec)",
    "coserec_rank_inv": "Top CoSeRec sequential rank",
    "cf_score": "Collaborative user-venue affinity (BPR-MF)",
    "cf_rank_inv": "Top BPR-MF collaborative rank",
    "lightgcl_score": "Graph contrastive affinity (LightGCL)",
    "lightgcl_rank_inv": "Top LightGCL graph rank",
    "content_score": "Category & name TF-IDF similarity",
    "content_rank_inv": "Top content similarity rank",
    "pop_score": "Local-global popularity signal",
    "poi_trans_prob": "Frequent next-stop transition from previous POI",
    "cat_hour_trans_prob": "Time-of-day category transition pattern",
    "user_poi_pif_log": "Matches your personal visit history (PIF)",
    "user_cat_ratio": "Matches your favorite venue categories",
    "poi_time_slot_pop": "Popular during this time window",
    "dist_to_user_centroid_km": "Near your typical NYC activity area",
    "dist_km": "Walking/travel distance from current stop",
    "spatial_prox": "Close spatial proximity to current location",
    "log_train_pop": "Overall NYC venue popularity",
    "same_cat_as_last": "Same category as current stop",
    "cat_trail_ratio": "Consistent with current trail categories",
    "seq_len": "Trajectory length context",
    "is_known_user": "Returning user profile signal",
    "hour_sin": "Cyclical hour context",
    "hour_cos": "Cyclical hour context",
}


def _rank_inv(scores: np.ndarray) -> np.ndarray:
    ranks = np.empty(len(scores), dtype=np.float32)
    order = np.argsort(-scores, kind="mergesort")
    ranks[order] = np.arange(len(scores), dtype=np.float32)
    return 1.0 / (1.0 + ranks)


class LightGBMReranker(BaseRecommender):
    """Two-stage Multi-Source Stage-1 + 30-Feature LightGBM LambdaRank with TreeSHAP."""

    name = "ltr_lgbm"

    def __init__(
        self,
        candidate_radius_km: float = 15.0,
        candidate_limit: int = 400,
        spatial_sigma_km: float = 2.0,
        seed: int = 42,
        seq_model_path: str = "artifacts/models/sequential.pt",
        seq_cl_model_path: str = "artifacts/models/sequential_cl.pt",
        st_plus_model_path: str = "artifacts/models/st_sasrec_plus.pt",
        coserec_model_path: str = "artifacts/models/coserec.pt",
        cf_model_path: str = "artifacts/models/cf_bpr.pkl",
        lightgcl_model_path: str = "artifacts/models/lightgcl.pt",
        content_model_path: str = "artifacts/models/content_based.pkl",
        pop_model_path: str = "artifacts/models/popularity.pkl",
        transition_model_path: str = "artifacts/models/transition_graph.pkl",
    ) -> None:
        self.candidate_radius_km = float(candidate_radius_km)
        self.candidate_limit = int(candidate_limit)
        self.spatial_sigma_km = float(spatial_sigma_km)
        self.seed = int(seed)

        self.seq_model_path = str(seq_model_path)
        self.seq_cl_model_path = str(seq_cl_model_path)
        self.st_plus_model_path = str(st_plus_model_path)
        self.coserec_model_path = str(coserec_model_path)
        self.cf_model_path = str(cf_model_path)
        self.lightgcl_model_path = str(lightgcl_model_path)
        self.content_model_path = str(content_model_path)
        self.pop_model_path = str(pop_model_path)
        self.transition_model_path = str(transition_model_path)

        self.seq_model: SequentialRecommender | None = None
        self.seq_cl_model: CL4SRecRecommender | None = None
        self.st_plus_model: STSASRecPlusRecommender | None = None
        self.coserec_model: CoSeRecRecommender | None = None
        self.cf_model: CFBPRRecommender | None = None
        self.lightgcl_model: LightGCLRecommender | None = None
        self.content_model: ContentBasedRecommender | None = None
        self.pop_model: PopularityRecommender | None = None
        self.trans_model: TransitionGraphRecommender | None = None

        self.ranker: lgb.LGBMRanker | None = None
        self.poi_indices: np.ndarray | None = None
        self.coords_deg: np.ndarray | None = None
        self.cat_indices: np.ndarray | None = None
        self.categories: np.ndarray | None = None
        self.log_pop: np.ndarray | None = None
        self.global_pop: np.ndarray | None = None
        self.ball_tree: Any = None
        self.feature_importances: dict[str, float] = {}

    def _load_submodels(self) -> None:
        self.seq_model = SequentialRecommender.load(self.seq_model_path, device="cpu")
        self.seq_cl_model = CL4SRecRecommender.load(self.seq_cl_model_path, device="cpu")
        self.st_plus_model = STSASRecPlusRecommender.load(self.st_plus_model_path, device="cpu")
        self.coserec_model = CoSeRecRecommender.load(self.coserec_model_path, device="cpu")
        self.cf_model = CFBPRRecommender.load(self.cf_model_path)
        self.lightgcl_model = LightGCLRecommender.load(self.lightgcl_model_path, device="cpu")
        self.content_model = ContentBasedRecommender.load(self.content_model_path)
        self.pop_model = PopularityRecommender.load(self.pop_model_path)
        self.trans_model = TransitionGraphRecommender.load(
            self.transition_model_path, ball_tree=self.ball_tree
        )

    def _attach_metadata(self, poi_meta: Any, ball_tree: Any = None) -> None:
        self.poi_indices = poi_meta["poi_idx"].to_numpy(dtype=np.int64)
        self.coords_deg = poi_meta[["lat", "lon"]].to_numpy(dtype=np.float64)
        self.cat_indices = poi_meta["cat_idx"].to_numpy(dtype=np.int64)
        self.categories = poi_meta["category"].astype(str).to_numpy()
        raw_pop = poi_meta["train_popularity"].to_numpy(dtype=np.float64)
        self.log_pop = np.log1p(raw_pop).astype(np.float32)
        self.global_pop = (self.log_pop / max(float(self.log_pop.max()), 1e-12)).astype(np.float32)
        self.ball_tree = ball_tree or build_ball_tree(self.coords_deg)

    def _retrieve_candidates(
        self,
        q: dict[str, Any],
        extra_top_pos: np.ndarray,
        max_distance_km: float | None = None,
        categories: list[str] | None = None,
        strict_constraints: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Multi-source Stage-1 union: Nearest-150 + LocalPop-150 + Transition-100 + Neural/Graph + PIF."""
        assert (
            self.ball_tree is not None
            and self.coords_deg is not None
            and self.global_pop is not None
            and self.categories is not None
            and self.trans_model is not None
        )
        lat = float(q["last_lat"])
        lon = float(q["last_lon"])

        # 1) Nearest-150 strictly by Haversine distance (fixes Manhattan popular-only truncation).
        near_k = min(150, len(self.coords_deg))
        near_rad, near_ind = self.ball_tree.query([[np.radians(lat), np.radians(lon)]], k=near_k)
        near_pos = np.asarray(near_ind[0], dtype=np.int64)
        if strict_constraints and max_distance_km:
            near_dists = near_rad[0] * 6371.0088
            near_pos = near_pos[near_dists <= float(max_distance_km)]

        # 2) Local popularity within 5 km (or constraint radius).
        local_r = (
            float(max_distance_km)
            if strict_constraints and max_distance_km
            else min(self.candidate_radius_km, 5.0)
        )
        pop_pos, _ = query_radius_km(self.ball_tree, lat, lon, local_r, sort_results=False)
        if not strict_constraints and len(pop_pos) < 50:
            pop_pos, _ = query_radius_km(
                self.ball_tree, lat, lon, self.candidate_radius_km, sort_results=False
            )
        if len(pop_pos) > 150:
            top_local = np.argpartition(-self.global_pop[pop_pos], 149)[:150]
            pop_pos = pop_pos[top_local]

        # 3) Transition graph outgoing POIs from last stop + 4) User PIF history.
        poi_seq = q.get("poi_seq", [])
        last_poi = int(poi_seq[-1]) if poi_seq else -1
        trans_pos = self.trans_model.get_top_transitions(last_poi, k=100) - 2
        trans_pos = trans_pos[trans_pos >= 0]
        pif_pos = self.trans_model.get_user_pif_top(int(q.get("user_idx", 1)), k=50) - 2
        pif_pos = pif_pos[pif_pos >= 0]

        extra_union = np.unique(
            np.concatenate([extra_top_pos[extra_top_pos >= 0], trans_pos, pif_pos])
        )
        if strict_constraints and max_distance_km and len(extra_union) > 0:
            extra_dists = haversine_km(
                lat, lon, self.coords_deg[extra_union, 0], self.coords_deg[extra_union, 1]
            )
            extra_union = extra_union[extra_dists <= float(max_distance_km)]

        cand_pos = np.unique(np.concatenate([near_pos, pop_pos, extra_union]))
        if len(cand_pos) == 0 and not strict_constraints:
            cand_pos = np.unique(extra_top_pos[extra_top_pos >= 0])

        if len(cand_pos) > 0 and categories:
            allowed = {c.strip().lower() for c in categories if c.strip()}
            if allowed:
                mask = np.array(
                    [self.categories[p].lower() in allowed for p in cand_pos], dtype=bool
                )
                if mask.any():
                    cand_pos = cand_pos[mask]
                elif strict_constraints:
                    return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

        if len(cand_pos) == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

        dists = haversine_km(lat, lon, self.coords_deg[cand_pos, 0], self.coords_deg[cand_pos, 1])
        return cand_pos.astype(np.int64), np.asarray(dists, dtype=np.float64)

    def _precompute_batch_signals(
        self, queries: list[dict[str, Any]], retrieve_topk: bool = True
    ) -> dict[str, Any]:
        assert (
            self.seq_model is not None
            and self.seq_cl_model is not None
            and self.st_plus_model is not None
            and self.coserec_model is not None
            and self.cf_model is not None
            and self.lightgcl_model is not None
        )
        assert (
            self.seq_model.net is not None
            and self.seq_cl_model.net is not None
            and self.cf_model.valid_item_factors is not None
            and self.lightgcl_model.poi_embeddings is not None
        )
        seq_vecs = self.seq_model.encode_queries(queries, batch_size=256)
        seq_item_emb = (
            self.seq_model.net.poi_emb.weight[self.seq_model.poi_indices]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        seq_cl_vecs = self.seq_cl_model.encode_queries(queries, batch_size=256)
        seq_cl_item_emb = (
            self.seq_cl_model.net.poi_emb.weight[self.seq_cl_model.poi_indices]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        st_plus_vecs = self.st_plus_model.encode_queries_batch(queries, batch_size=256)
        st_plus_item_emb = self.st_plus_model._get_item_matrix()[2:]
        coserec_vecs = self.coserec_model.encode_queries_batch(queries, batch_size=256)
        coserec_item_emb = self.coserec_model._get_item_matrix()[2:]

        cf_vecs = self.cf_model._build_query_vectors(queries)
        cf_item_emb = self.cf_model.valid_item_factors

        gcl_vecs = np.stack(
            [self.lightgcl_model._query_user_vector(q) for q in queries], axis=0
        ).astype(np.float32)
        gcl_item_emb = self.lightgcl_model.poi_embeddings[2:]

        out: dict[str, Any] = {
            "seq_vecs": seq_vecs,
            "seq_item_emb": seq_item_emb,
            "seq_cl_vecs": seq_cl_vecs,
            "seq_cl_item_emb": seq_cl_item_emb,
            "st_plus_vecs": st_plus_vecs,
            "st_plus_item_emb": st_plus_item_emb,
            "coserec_vecs": coserec_vecs,
            "coserec_item_emb": coserec_item_emb,
            "cf_vecs": cf_vecs,
            "cf_item_emb": cf_item_emb,
            "gcl_vecs": gcl_vecs,
            "gcl_item_emb": gcl_item_emb,
        }
        if retrieve_topk:
            out["seq_top_idx"] = self.seq_model.predict_topk(queries, k=60, batch_size=256)[0]
            out["st_plus_top_idx"] = self.st_plus_model.predict_topk(queries, k=80, batch_size=256)[0]
            out["coserec_top_idx"] = self.coserec_model.predict_topk(queries, k=60, batch_size=256)[0]
            out["cf_top_idx"] = self.cf_model.predict_topk(queries, k=40, batch_size=512)[0]
            out["gcl_top_idx"] = self.lightgcl_model.predict_topk(queries, k=60)[0]
        return out

    def _build_query_features(
        self,
        q: dict[str, Any],
        i: int,
        cand_pos: np.ndarray,
        dists: np.ndarray,
        sig: dict[str, Any],
    ) -> np.ndarray:
        assert (
            self.content_model is not None
            and self.pop_model is not None
            and self.trans_model is not None
            and self.poi_indices is not None
            and self.cat_indices is not None
            and self.coords_deg is not None
            and self.log_pop is not None
        )
        m = len(cand_pos)
        s_seq = sig["seq_item_emb"][cand_pos] @ sig["seq_vecs"][i]
        s_cl = sig["seq_cl_item_emb"][cand_pos] @ sig["seq_cl_vecs"][i]
        s_st_plus = sig["st_plus_item_emb"][cand_pos] @ sig["st_plus_vecs"][i]
        s_coserec = sig["coserec_item_emb"][cand_pos] @ sig["coserec_vecs"][i]
        s_cf = sig["cf_item_emb"][cand_pos] @ sig["cf_vecs"][i]
        s_gcl = sig["gcl_item_emb"][cand_pos] @ sig["gcl_vecs"][i]

        profile = self.content_model._build_profile_row(q.get("poi_seq", []))
        s_cnt = (profile @ self.content_model.item_tfidf[cand_pos].T).toarray().ravel()
        s_pop = self.pop_model._score_positions(
            float(q["last_lat"]), float(q["last_lon"]), cand_pos
        )

        cand_pois = self.poi_indices[cand_pos]
        cand_cats = self.cat_indices[cand_pos]
        cand_coords = self.coords_deg[cand_pos]
        tg_feats = self.trans_model.extract_candidate_features(
            q, cand_pois, cand_cats=cand_cats, cand_coords=cand_coords
        )

        trail_cats = [int(c) for c in q.get("cat_seq", []) if int(c) >= 2]
        last_cat = trail_cats[-1] if trail_cats else -1
        same_last = (cand_cats == last_cat).astype(np.float32)

        if trail_cats:
            cat_counts: dict[int, int] = {}
            for c in trail_cats:
                cat_counts[c] = cat_counts.get(c, 0) + 1
            t_len = float(len(trail_cats))
            cat_ratio = np.array(
                [cat_counts.get(int(c), 0) / t_len for c in cand_cats], dtype=np.float32
            )
        else:
            cat_ratio = np.zeros(m, dtype=np.float32)

        feat = np.empty((m, len(FEATURE_NAMES)), dtype=np.float32)
        feat[:, 0] = s_seq
        feat[:, 1] = _rank_inv(s_seq)
        feat[:, 2] = s_cl
        feat[:, 3] = _rank_inv(s_cl)
        feat[:, 4] = s_st_plus
        feat[:, 5] = _rank_inv(s_st_plus)
        feat[:, 6] = s_coserec
        feat[:, 7] = _rank_inv(s_coserec)
        feat[:, 8] = s_cf
        feat[:, 9] = _rank_inv(s_cf)
        feat[:, 10] = s_gcl
        feat[:, 11] = _rank_inv(s_gcl)
        feat[:, 12] = s_cnt
        feat[:, 13] = _rank_inv(s_cnt)
        feat[:, 14] = s_pop
        feat[:, 15] = tg_feats["poi_trans_prob"]
        feat[:, 16] = tg_feats["cat_hour_trans_prob"]
        feat[:, 17] = tg_feats["user_poi_pif_log"]
        feat[:, 18] = tg_feats["user_cat_ratio"]
        feat[:, 19] = tg_feats["poi_time_slot_pop"]
        feat[:, 20] = tg_feats["dist_to_user_centroid_km"]
        feat[:, 21] = dists.astype(np.float32)
        feat[:, 22] = np.exp(-dists / max(self.spatial_sigma_km, 1e-6)).astype(np.float32)
        feat[:, 23] = self.log_pop[cand_pos]
        feat[:, 24] = same_last
        feat[:, 25] = cat_ratio
        feat[:, 26] = float(len(q.get("poi_seq", [])))
        feat[:, 27] = 1.0 if int(q.get("user_idx", 1)) >= 2 else 0.0
        feat[:, 28] = float(q.get("target_hour_sin", q.get("hour_sin", 0.0)))
        feat[:, 29] = float(q.get("target_hour_cos", q.get("hour_cos", 1.0)))
        return feat

    def _collect_extra_top_pos(self, sig: dict[str, Any], i: int) -> np.ndarray:
        return np.concatenate(
            [
                sig["st_plus_top_idx"][i] - 2,
                sig["coserec_top_idx"][i] - 2,
                sig["gcl_top_idx"][i] - 2,
                sig["seq_top_idx"][i] - 2,
                sig["cf_top_idx"][i] - 2,
            ]
        )

    def _build_ltr_matrix(
        self, queries: list[dict[str, Any]], require_positive: bool = True
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        assert self.poi_indices is not None
        sig = self._precompute_batch_signals(queries, retrieve_topk=True)
        x_parts: list[np.ndarray] = []
        y_parts: list[np.ndarray] = []
        groups: list[int] = []
        hits = 0

        for i, q in enumerate(queries):
            cand_pos, dists = self._retrieve_candidates(
                q, self._collect_extra_top_pos(sig, i)
            )
            cand_pois = self.poi_indices[cand_pos]
            target = int(q.get("target_poi_idx", -1))
            y = (cand_pois == target).astype(np.int32)
            has_pos = bool(y.any())
            if has_pos:
                hits += 1
            if require_positive and not has_pos:
                continue

            x_parts.append(self._build_query_features(q, i, cand_pos, dists, sig))
            y_parts.append(y)
            groups.append(len(cand_pois))

        cand_recall = hits / max(len(queries), 1)
        if not x_parts:
            return (
                np.empty((0, len(FEATURE_NAMES)), dtype=np.float32),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int32),
                cand_recall,
            )
        return (
            np.vstack(x_parts),
            np.concatenate(y_parts),
            np.asarray(groups, dtype=np.int32),
            cand_recall,
        )

    def fit(self, train_data: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        t0 = time.perf_counter()
        self._attach_metadata(train_data["poi_metadata"], train_data.get("ball_tree"))
        self._load_submodels()

        val_queries = kwargs.get("val_queries")
        if val_queries is None:
            val_queries = build_eval_queries(train_data["val_sequences"])

        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(len(val_queries))
        split_pt = int(0.75 * len(val_queries))
        tr_queries = [val_queries[idx] for idx in perm[:split_pt]]
        es_queries = [val_queries[idx] for idx in perm[split_pt:]]

        X_tr, y_tr, g_tr, tr_cand_recall = self._build_ltr_matrix(tr_queries, require_positive=True)
        X_es, y_es, g_es, es_cand_recall = self._build_ltr_matrix(es_queries, require_positive=True)

        self.ranker = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            eval_at=[1, 5, 10],
            n_estimators=700,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=self.seed,
            n_jobs=4,
            verbose=-1,
        )
        self.ranker.fit(
            X_tr,
            y_tr,
            group=g_tr,
            eval_set=[(X_es, y_es)],
            eval_group=[g_es],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )

        gains = self.ranker.booster_.feature_importance(importance_type="gain")
        total_gain = float(gains.sum()) if float(gains.sum()) > 0 else 1.0
        self.feature_importances = {
            name: round(float(g / total_gain), 4)
            for name, g in sorted(zip(FEATURE_NAMES, gains), key=lambda x: -x[1])
        }

        es_preds, _ = self.predict_topk(es_queries, k=10)
        es_targets = np.array([q["target_poi_idx"] for q in es_queries], dtype=np.int64)
        es_metrics = compute_ranking_metrics(
            es_preds, es_targets, len(self.poi_indices)  # type: ignore[arg-type]
        )

        val_recall = float(0.75 * tr_cand_recall + 0.25 * es_cand_recall)
        elapsed = time.perf_counter() - t0
        print(
            f"[ltr_lgbm] stage1_recall={val_recall:.4f} | best_iter={self.ranker.best_iteration_} | "
            f"es_NDCG@10={es_metrics['NDCG@10']:.4f} | es_R@10={es_metrics['Recall@10']:.4f} | {elapsed:.1f}s"
        )
        return {
            "model": self.name,
            "seed": self.seed,
            "num_features": len(FEATURE_NAMES),
            "ltr_train_groups": int(len(g_tr)),
            "ltr_es_groups": int(len(g_es)),
            "val_candidate_recall": round(val_recall, 4),
            "best_iteration": int(self.ranker.best_iteration_ or 0),
            "es_NDCG@10": round(es_metrics["NDCG@10"], 5),
            "es_Recall@1": round(es_metrics["Recall@1"], 5),
            "es_Recall@10": round(es_metrics["Recall@10"], 5),
            "top_features": dict(list(self.feature_importances.items())[:10]),
            "fit_time_s": round(elapsed, 2),
        }

    def explain_features(self, feat: np.ndarray, top_n: int = 3) -> list[list[dict[str, Any]]]:
        """Compute exact TreeSHAP feature contributions via LightGBM pred_contrib."""
        assert self.ranker is not None
        if len(feat) == 0:
            return []
        shap_full = np.asarray(self.ranker.predict(feat, pred_contrib=True), dtype=np.float32)
        shap_vals = shap_full[:, : len(FEATURE_NAMES)]
        explanations: list[list[dict[str, Any]]] = []
        for row in shap_vals:
            order = np.argsort(-np.abs(row))[:top_n]
            factors = [
                {
                    "feature": FEATURE_NAMES[idx],
                    "label": FEATURE_LABELS.get(FEATURE_NAMES[idx], FEATURE_NAMES[idx]),
                    "contribution": round(float(row[idx]), 4),
                }
                for idx in order
            ]
            explanations.append(factors)
        return explanations

    def score_candidates(
        self, query: dict[str, Any], candidate_poi_indices: np.ndarray
    ) -> np.ndarray:
        assert self.ranker is not None and self.coords_deg is not None
        cand = np.asarray(candidate_poi_indices, dtype=np.int64)
        positions = cand - 2
        dists = haversine_km(
            float(query["last_lat"]),
            float(query["last_lon"]),
            self.coords_deg[positions, 0],
            self.coords_deg[positions, 1],
        )
        sig = self._precompute_batch_signals([query], retrieve_topk=False)
        X = self._build_query_features(query, 0, positions, dists, sig)
        return np.asarray(self.ranker.predict(X), dtype=np.float32)

    def recommend_with_breakdown(
        self,
        query: dict[str, Any],
        k: int = 10,
        max_distance_km: float | None = None,
        categories: list[str] | None = None,
        strict_constraints: bool = True,
    ) -> list[dict[str, Any]]:
        """Single-query constrained LTR recommendation with TreeSHAP + component breakdown."""
        assert self.ranker is not None and self.poi_indices is not None
        sig = self._precompute_batch_signals([query], retrieve_topk=True)
        cand_pos, dists = self._retrieve_candidates(
            query,
            self._collect_extra_top_pos(sig, 0),
            max_distance_km=max_distance_km,
            categories=categories,
            strict_constraints=strict_constraints,
        )
        if len(cand_pos) == 0:
            return []

        X = self._build_query_features(query, 0, cand_pos, dists, sig)
        scores = np.asarray(self.ranker.predict(X), dtype=np.float32)
        s_seq_n = _minmax_norm(X[:, 6])  # CoSeRec
        s_cf_n = _minmax_norm(X[:, 10])  # LightGCL
        s_cnt_n = _minmax_norm(X[:, 12])
        s_sp = X[:, 22]

        k_eff = min(k, len(scores))
        top_rel = np.argpartition(-scores, k_eff - 1)[:k_eff]
        top_rel = top_rel[np.argsort(-scores[top_rel])]
        shap_top = self.explain_features(X[top_rel], top_n=3)
        cand_pois = self.poi_indices[cand_pos]

        return [
            {
                "poi_idx": int(cand_pois[idx]),
                "total_score": float(scores[idx]),
                "distance_km": float(dists[idx]),
                "score_breakdown": {
                    "sequential": float(s_seq_n[idx]),
                    "content": float(s_cnt_n[idx]),
                    "cf": float(s_cf_n[idx]),
                    "spatial": float(s_sp[idx]),
                },
                "top_factors": shap_top[rank_i],
            }
            for rank_i, idx in enumerate(top_rel)
        ]

    def predict_topk(
        self, queries: list[dict[str, Any]], k: int = 10, batch_size: int = 256
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self.ranker is not None and self.poi_indices is not None
        n = len(queries)
        out_idx = np.zeros((n, k), dtype=np.int64)
        out_scores = np.zeros((n, k), dtype=np.float32)
        if n == 0:
            return out_idx, out_scores

        sig = self._precompute_batch_signals(queries, retrieve_topk=True)

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            x_parts: list[np.ndarray] = []
            cands_list: list[np.ndarray] = []
            counts: list[int] = []

            for i in range(start, end):
                q = queries[i]
                cand_pos, dists = self._retrieve_candidates(
                    q, self._collect_extra_top_pos(sig, i)
                )
                x_parts.append(self._build_query_features(q, i, cand_pos, dists, sig))
                cands_list.append(self.poi_indices[cand_pos])
                counts.append(len(cand_pos))

            X_batch = np.vstack(x_parts)
            preds_flat = np.asarray(self.ranker.predict(X_batch), dtype=np.float32)

            offset = 0
            for local_i, cnt in enumerate(counts):
                q_idx = start + local_i
                scores = preds_flat[offset : offset + cnt]
                offset += cnt
                k_eff = min(k, cnt)
                top_rel = np.argpartition(-scores, k_eff - 1)[:k_eff]
                top_rel = top_rel[np.argsort(-scores[top_rel])]
                out_idx[q_idx, :k_eff] = cands_list[local_i][top_rel]
                out_scores[q_idx, :k_eff] = scores[top_rel]

        return out_idx, out_scores

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        ensure_dir(out_path.parent)
        with open(out_path, "wb") as f:
            pickle.dump(
                {
                    "candidate_radius_km": self.candidate_radius_km,
                    "candidate_limit": self.candidate_limit,
                    "spatial_sigma_km": self.spatial_sigma_km,
                    "seed": self.seed,
                    "seq_model_path": self.seq_model_path,
                    "seq_cl_model_path": self.seq_cl_model_path,
                    "st_plus_model_path": self.st_plus_model_path,
                    "coserec_model_path": self.coserec_model_path,
                    "cf_model_path": self.cf_model_path,
                    "lightgcl_model_path": self.lightgcl_model_path,
                    "content_model_path": self.content_model_path,
                    "pop_model_path": self.pop_model_path,
                    "transition_model_path": self.transition_model_path,
                    "ranker": self.ranker,
                    "poi_indices": self.poi_indices,
                    "coords_deg": self.coords_deg,
                    "cat_indices": self.cat_indices,
                    "categories": self.categories,
                    "log_pop": self.log_pop,
                    "global_pop": self.global_pop,
                    "feature_importances": self.feature_importances,
                },
                f,
            )
        return out_path

    @classmethod
    def load(
        cls,
        path: str | Path,
        ball_tree: Any = None,
    ) -> "LightGBMReranker":
        with open(path, "rb") as f:
            state = pickle.load(f)
        obj = cls(
            candidate_radius_km=state["candidate_radius_km"],
            candidate_limit=state["candidate_limit"],
            spatial_sigma_km=state["spatial_sigma_km"],
            seed=state["seed"],
            seq_model_path=state["seq_model_path"],
            seq_cl_model_path=state["seq_cl_model_path"],
            st_plus_model_path=state.get("st_plus_model_path", "artifacts/models/st_sasrec_plus.pt"),
            coserec_model_path=state.get("coserec_model_path", "artifacts/models/coserec.pt"),
            cf_model_path=state["cf_model_path"],
            lightgcl_model_path=state.get("lightgcl_model_path", "artifacts/models/lightgcl.pt"),
            content_model_path=state["content_model_path"],
            pop_model_path=state["pop_model_path"],
            transition_model_path=state.get("transition_model_path", "artifacts/models/transition_graph.pkl"),
        )
        obj.ranker = state["ranker"]
        obj.poi_indices = state["poi_indices"]
        obj.coords_deg = state["coords_deg"]
        obj.cat_indices = state["cat_indices"]
        obj.categories = state["categories"]
        obj.log_pop = state["log_pop"]
        obj.global_pop = state["global_pop"]
        obj.feature_importances = state.get("feature_importances", {})
        obj.ball_tree = ball_tree or build_ball_tree(obj.coords_deg)
        obj._load_submodels()
        return obj
