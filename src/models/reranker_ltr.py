"""Two-stage LightGBM LambdaRank reranker (CPU) for NYC Next-POI recommendation."""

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
from src.models.hybrid import _minmax_norm
from src.models.popularity import PopularityRecommender
from src.models.sequential import SequentialRecommender
from src.models.sequential_cl import CL4SRecRecommender
from src.utils.geo import build_ball_tree, haversine_km, query_radius_km
from src.utils.io import ensure_dir

FEATURE_NAMES = [
    "seq_score",
    "seq_rank_inv",
    "seq_cl_score",
    "seq_cl_rank_inv",
    "cf_score",
    "cf_rank_inv",
    "content_score",
    "content_rank_inv",
    "pop_score",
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


def _rank_inv(scores: np.ndarray) -> np.ndarray:
    ranks = np.empty(len(scores), dtype=np.float32)
    order = np.argsort(-scores, kind="mergesort")
    ranks[order] = np.arange(len(scores), dtype=np.float32)
    return 1.0 / (1.0 + ranks)


class LightGBMReranker(BaseRecommender):
    """Two-stage BallTree + Stage-1 union candidate generator with LightGBM LambdaRank."""

    name = "ltr_lgbm"

    def __init__(
        self,
        candidate_radius_km: float = 15.0,
        candidate_limit: int = 400,
        spatial_sigma_km: float = 2.0,
        seed: int = 42,
        seq_model_path: str = "artifacts/models/sequential.pt",
        seq_cl_model_path: str = "artifacts/models/sequential_cl.pt",
        cf_model_path: str = "artifacts/models/cf_bpr.pkl",
        content_model_path: str = "artifacts/models/content_based.pkl",
        pop_model_path: str = "artifacts/models/popularity.pkl",
    ) -> None:
        self.candidate_radius_km = float(candidate_radius_km)
        self.candidate_limit = int(candidate_limit)
        self.spatial_sigma_km = float(spatial_sigma_km)
        self.seed = int(seed)

        self.seq_model_path = str(seq_model_path)
        self.seq_cl_model_path = str(seq_cl_model_path)
        self.cf_model_path = str(cf_model_path)
        self.content_model_path = str(content_model_path)
        self.pop_model_path = str(pop_model_path)

        self.seq_model: SequentialRecommender | None = None
        self.seq_cl_model: CL4SRecRecommender | None = None
        self.cf_model: CFBPRRecommender | None = None
        self.content_model: ContentBasedRecommender | None = None
        self.pop_model: PopularityRecommender | None = None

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
        self.cf_model = CFBPRRecommender.load(self.cf_model_path)
        self.content_model = ContentBasedRecommender.load(self.content_model_path)
        self.pop_model = PopularityRecommender.load(self.pop_model_path)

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
        lat: float,
        lon: float,
        seq_top_pos: np.ndarray,
        cf_top_pos: np.ndarray,
        max_distance_km: float | None = None,
        categories: list[str] | None = None,
        strict_constraints: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert (
            self.ball_tree is not None
            and self.coords_deg is not None
            and self.global_pop is not None
            and self.categories is not None
        )
        radius = (
            float(max_distance_km)
            if strict_constraints and max_distance_km
            else self.candidate_radius_km
        )
        nearby_pos, _ = query_radius_km(self.ball_tree, lat, lon, radius, sort_results=False)
        if len(nearby_pos) > self.candidate_limit:
            top_local = np.argpartition(-self.global_pop[nearby_pos], self.candidate_limit - 1)[
                : self.candidate_limit
            ]
            nearby_pos = nearby_pos[top_local]

        if strict_constraints:
            cand_pos = nearby_pos
            extra = np.unique(np.concatenate([seq_top_pos, cf_top_pos]))
            if len(extra) > 0:
                extra_dists = haversine_km(
                    lat, lon, self.coords_deg[extra, 0], self.coords_deg[extra, 1]
                )
                cand_pos = np.unique(np.concatenate([cand_pos, extra[extra_dists <= radius]]))
        else:
            cand_pos = np.unique(np.concatenate([nearby_pos, seq_top_pos, cf_top_pos]))

        if len(cand_pos) == 0:
            cand_pos = np.unique(np.concatenate([seq_top_pos, cf_top_pos]))

        if categories:
            allowed = {c.strip().lower() for c in categories if c.strip()}
            if allowed:
                mask = np.array(
                    [self.categories[p].lower() in allowed for p in cand_pos], dtype=bool
                )
                if mask.any():
                    cand_pos = cand_pos[mask]
                elif strict_constraints:
                    return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

        dists = haversine_km(lat, lon, self.coords_deg[cand_pos, 0], self.coords_deg[cand_pos, 1])
        return cand_pos.astype(np.int64), np.asarray(dists, dtype=np.float64)

    def _precompute_batch_signals(self, queries: list[dict[str, Any]]) -> dict[str, Any]:
        assert (
            self.seq_model is not None
            and self.seq_cl_model is not None
            and self.cf_model is not None
        )
        assert (
            self.seq_model.net is not None
            and self.seq_cl_model.net is not None
            and self.cf_model.valid_item_factors is not None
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
        cf_vecs = self.cf_model._build_query_vectors(queries)
        cf_item_emb = self.cf_model.valid_item_factors

        seq_top_idx, _ = self.seq_model.predict_topk(queries, k=100, batch_size=256)
        cf_top_idx, _ = self.cf_model.predict_topk(queries, k=50, batch_size=512)
        return {
            "seq_vecs": seq_vecs,
            "seq_item_emb": seq_item_emb,
            "seq_cl_vecs": seq_cl_vecs,
            "seq_cl_item_emb": seq_cl_item_emb,
            "cf_vecs": cf_vecs,
            "cf_item_emb": cf_item_emb,
            "seq_top_idx": seq_top_idx,
            "cf_top_idx": cf_top_idx,
        }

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
            and self.cat_indices is not None
            and self.log_pop is not None
        )
        m = len(cand_pos)
        s_seq = sig["seq_item_emb"][cand_pos] @ sig["seq_vecs"][i]
        s_cl = sig["seq_cl_item_emb"][cand_pos] @ sig["seq_cl_vecs"][i]
        s_cf = sig["cf_item_emb"][cand_pos] @ sig["cf_vecs"][i]
        profile = self.content_model._build_profile_row(q.get("poi_seq", []))
        s_cnt = (profile @ self.content_model.item_tfidf[cand_pos].T).toarray().ravel()
        s_pop = self.pop_model._score_positions(
            float(q["last_lat"]), float(q["last_lon"]), cand_pos
        )

        cand_cats = self.cat_indices[cand_pos]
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
        feat[:, 4] = s_cf
        feat[:, 5] = _rank_inv(s_cf)
        feat[:, 6] = s_cnt
        feat[:, 7] = _rank_inv(s_cnt)
        feat[:, 8] = s_pop
        feat[:, 9] = dists.astype(np.float32)
        feat[:, 10] = np.exp(-dists / max(self.spatial_sigma_km, 1e-6)).astype(np.float32)
        feat[:, 11] = self.log_pop[cand_pos]
        feat[:, 12] = same_last
        feat[:, 13] = cat_ratio
        feat[:, 14] = float(len(q.get("poi_seq", [])))
        feat[:, 15] = 1.0 if int(q.get("user_idx", 1)) >= 2 else 0.0
        feat[:, 16] = float(q.get("hour_sin", 0.0))
        feat[:, 17] = float(q.get("hour_cos", 1.0))
        return feat

    def _build_ltr_matrix(
        self, queries: list[dict[str, Any]], require_positive: bool = True
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        assert self.poi_indices is not None
        sig = self._precompute_batch_signals(queries)
        x_parts: list[np.ndarray] = []
        y_parts: list[np.ndarray] = []
        groups: list[int] = []
        hits = 0

        for i, q in enumerate(queries):
            cand_pos, dists = self._retrieve_candidates(
                float(q["last_lat"]),
                float(q["last_lon"]),
                sig["seq_top_idx"][i] - 2,
                sig["cf_top_idx"][i] - 2,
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
        self._load_submodels()
        self._attach_metadata(train_data["poi_metadata"], train_data.get("ball_tree"))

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
            n_estimators=500,
            learning_rate=0.05,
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
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )

        gains = self.ranker.booster_.feature_importance(importance_type="gain")
        total_gain = float(gains.sum()) if float(gains.sum()) > 0 else 1.0
        self.feature_importances = {
            name: round(float(g / total_gain), 4)
            for name, g in sorted(
                zip(FEATURE_NAMES, gains), key=lambda x: -x[1]
            )
        }

        es_preds, _ = self.predict_topk(es_queries, k=10)
        es_targets = np.array([q["target_poi_idx"] for q in es_queries], dtype=np.int64)
        es_metrics = compute_ranking_metrics(
            es_preds, es_targets, len(self.poi_indices)  # type: ignore[arg-type]
        )

        elapsed = time.perf_counter() - t0
        return {
            "model": self.name,
            "seed": self.seed,
            "ltr_train_groups": int(len(g_tr)),
            "ltr_es_groups": int(len(g_es)),
            "val_candidate_recall": round(float(0.75 * tr_cand_recall + 0.25 * es_cand_recall), 4),
            "best_iteration": int(self.ranker.best_iteration_ or 0),
            "es_NDCG@10": round(es_metrics["NDCG@10"], 5),
            "es_Recall@1": round(es_metrics["Recall@1"], 5),
            "es_Recall@10": round(es_metrics["Recall@10"], 5),
            "top_features": dict(list(self.feature_importances.items())[:8]),
            "fit_time_s": round(elapsed, 2),
        }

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
        sig = self._precompute_batch_signals([query])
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
        """Single-query constrained LTR recommendation with component breakdown."""
        assert self.ranker is not None and self.poi_indices is not None
        sig = self._precompute_batch_signals([query])
        cand_pos, dists = self._retrieve_candidates(
            float(query["last_lat"]),
            float(query["last_lon"]),
            sig["seq_top_idx"][0] - 2,
            sig["cf_top_idx"][0] - 2,
            max_distance_km=max_distance_km,
            categories=categories,
            strict_constraints=strict_constraints,
        )
        if len(cand_pos) == 0:
            return []

        X = self._build_query_features(query, 0, cand_pos, dists, sig)
        scores = np.asarray(self.ranker.predict(X), dtype=np.float32)
        s_seq_n = _minmax_norm(X[:, 0])
        s_cf_n = _minmax_norm(X[:, 4])
        s_cnt_n = _minmax_norm(X[:, 6])
        s_sp = X[:, 10]

        k_eff = min(k, len(scores))
        top_rel = np.argpartition(-scores, k_eff - 1)[:k_eff]
        top_rel = top_rel[np.argsort(-scores[top_rel])]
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
            }
            for idx in top_rel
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

        sig = self._precompute_batch_signals(queries)

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            x_parts: list[np.ndarray] = []
            cands_list: list[np.ndarray] = []
            counts: list[int] = []

            for i in range(start, end):
                q = queries[i]
                cand_pos, dists = self._retrieve_candidates(
                    float(q["last_lat"]),
                    float(q["last_lon"]),
                    sig["seq_top_idx"][i] - 2,
                    sig["cf_top_idx"][i] - 2,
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
                    "cf_model_path": self.cf_model_path,
                    "content_model_path": self.content_model_path,
                    "pop_model_path": self.pop_model_path,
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
            cf_model_path=state["cf_model_path"],
            content_model_path=state["content_model_path"],
            pop_model_path=state["pop_model_path"],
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
