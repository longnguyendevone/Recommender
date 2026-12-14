"""CPU-only inference service loading trained NYC Next-POI v2 artifacts."""

from __future__ import annotations

import math
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from app.backend.schemas import (
    CategoryCount,
    ExplanationFactor,
    NearbyPOI,
    POIRecommendation,
    POISummary,
    RecommendRequest,
    RecommendResponse,
    SampleTrajectory,
    ScoreBreakdown,
)
from src.models.hybrid import HybridRecommender, _minmax_norm
from src.models.reranker_ltr import FEATURE_NAMES, LightGBMReranker
from src.utils.geo import haversine_km, query_radius_km
from src.utils.io import load_json, load_parquet

MIDTOWN_LAT = 40.7580
MIDTOWN_LON = -73.9855


class RecommenderService:
    """Loads metadata, BallTree, and all 12 v1+v2 models on CPU for <150ms inference."""

    def __init__(
        self,
        processed_dir: str | Path = "data/processed",
        models_dir: str | Path = "artifacts/models",
    ) -> None:
        self.processed_dir = Path(processed_dir)
        self.models_dir = Path(models_dir)
        self.device = "cpu"

        self.mappings = load_json(self.processed_dir / "mappings.json")
        self.user2idx = {int(k): int(v) for k, v in self.mappings["user2idx"].items()}
        self.poi2idx = {int(k): int(v) for k, v in self.mappings["poi2idx"].items()}

        self.poi_meta = load_parquet(self.processed_dir / "poi_metadata.parquet")
        with open(self.processed_dir / "poi_balltree.pkl", "rb") as f:
            bt_payload = pickle.load(f)
        self.ball_tree = bt_payload["tree"]

        self.poi_indices = self.poi_meta["poi_idx"].to_numpy(dtype=np.int64)
        self.venue_ids = self.poi_meta["venue_id"].to_numpy(dtype=np.int64)
        self.vid_to_pos = {int(v): i for i, v in enumerate(self.venue_ids)}
        self.names = self.poi_meta["name"].astype(str).to_numpy()
        self.categories_arr = self.poi_meta["category"].astype(str).to_numpy()
        self.cat_indices = self.poi_meta["cat_idx"].to_numpy(dtype=np.int64)
        self.lats = self.poi_meta["lat"].to_numpy(dtype=np.float64)
        self.lons = self.poi_meta["lon"].to_numpy(dtype=np.float64)
        self.addresses = self.poi_meta["address"].astype(str).to_numpy()
        self.pops = self.poi_meta["train_popularity"].to_numpy(dtype=np.int64)
        self.log_pop = np.log1p(self.pops).astype(np.float32)
        self.max_log_pop = max(float(self.log_pop.max()), 1e-6)
        self.categories_lower = [str(c).lower() for c in self.categories_arr]
        self.search_text = [
            f"{n} {c}".lower() for n, c in zip(self.names, self.categories_arr)
        ]

        self.cat_counts = self._build_category_counts()
        hybrid_model = HybridRecommender.load(
            self.models_dir / "hybrid.pkl", ball_tree=self.ball_tree
        )
        ltr_model = LightGBMReranker.load(
            self.models_dir / "ltr_lgbm.pkl", ball_tree=self.ball_tree
        )
        self.models: dict[str, Any] = {
            "popularity": ltr_model.pop_model,
            "cf_bpr": ltr_model.cf_model,
            "content_based": ltr_model.content_model,
            "transition_graph": ltr_model.trans_model,
            "lightgcl": ltr_model.lightgcl_model,
            "sequential": ltr_model.seq_model,
            "sequential_cl": ltr_model.seq_cl_model,
            "st_sasrec_plus": ltr_model.st_plus_model,
            "coserec": ltr_model.coserec_model,
            "hybrid": hybrid_model,
            "hybrid_rrf": hybrid_model,
            "ltr_lgbm": ltr_model,
        }

        # Pre-cache CPU item embedding matrices for instant scoring (<40 ms).
        if ltr_model.st_plus_model is not None:
            ltr_model.st_plus_model._get_item_matrix()
        if ltr_model.coserec_model is not None:
            ltr_model.coserec_model._get_item_matrix()
        self._seq_item_emb = (
            ltr_model.seq_model.net.poi_emb.weight[ltr_model.seq_model.poi_indices]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        self._seq_cl_item_emb = (
            ltr_model.seq_cl_model.net.poi_emb.weight[ltr_model.seq_cl_model.poi_indices]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        self.sample_trajectories = self._build_sample_trajectories(limit=20)
        if self.sample_trajectories:
            first = self.sample_trajectories[0]
            self.recommend(
                RecommendRequest(
                    user_id=first.user_id,
                    trajectory=[s.poi_id for s in first.stops],
                    model="ltr_lgbm",
                    top_k=5,
                )
            )

    def _build_category_counts(self) -> list[CategoryCount]:
        vc = self.poi_meta["category"].astype(str).value_counts()
        return [CategoryCount(category=str(cat), count=int(cnt)) for cat, cnt in vc.items()]

    def _poi_summary_from_pos(self, pos: int) -> POISummary:
        return POISummary(
            poi_id=int(self.venue_ids[pos]),
            name=str(self.names[pos]),
            category=str(self.categories_arr[pos]),
            lat=float(self.lats[pos]),
            lon=float(self.lons[pos]),
            address=str(self.addresses[pos]),
            train_popularity=int(self.pops[pos]),
        )

    def _build_sample_trajectories(self, limit: int = 20) -> list[SampleTrajectory]:
        seq_path = self.processed_dir / "test_sequences.parquet"
        if not seq_path.exists():
            return []
        df = load_parquet(seq_path)
        samples: list[SampleTrajectory] = []
        seen_users: set[int] = set()

        for row in df.itertuples(index=False):
            p_seq = [int(x) for x in row.poi_seq]
            if len(p_seq) < 3 or len(p_seq) > 8:
                continue
            if any(p < 2 for p in p_seq):
                continue
            uid = int(row.user_id)
            if uid in seen_users:
                continue
            last_lat = float(row.lat_seq[-2])
            last_lon = float(row.lon_seq[-2])
            if not (40.68 <= last_lat <= 40.82 and -74.02 <= last_lon <= -73.92):
                continue

            stops = [self._poi_summary_from_pos(p - 2) for p in p_seq[:-1]]
            gt = self._poi_summary_from_pos(p_seq[-1] - 2)
            samples.append(
                SampleTrajectory(
                    trail_id=str(row.trail_id),
                    user_id=uid,
                    stops=stops,
                    ground_truth=gt,
                )
            )
            seen_users.add(uid)
            if len(samples) >= limit:
                break
        return samples

    def search_pois(self, q: str = "", category: str = "", limit: int = 20) -> list[POISummary]:
        mask = np.ones(len(self.poi_indices), dtype=bool)
        if category.strip():
            cat_lower = category.strip().lower()
            mask &= np.array([c == cat_lower for c in self.categories_lower], dtype=bool)
        if q.strip():
            q_lower = q.strip().lower()
            mask &= np.array([q_lower in s for s in self.search_text], dtype=bool)

        matched = np.flatnonzero(mask)
        if len(matched) == 0:
            return []
        order = matched[np.argsort(-self.pops[matched])][:limit]
        return [self._poi_summary_from_pos(int(pos)) for pos in order]

    def get_nearby_pois(
        self, lat: float, lon: float, radius_km: float = 0.8, limit: int = 8
    ) -> list[NearbyPOI]:
        cand_pos, dists = query_radius_km(
            self.ball_tree, lat, lon, radius_km, sort_results=True
        )
        if len(cand_pos) < limit:
            cand_pos, dists = query_radius_km(
                self.ball_tree, lat, lon, max(radius_km, 3.0), sort_results=True
            )

        results: list[NearbyPOI] = []
        seen_ids: set[int] = set()
        for pos, dist_val in zip(cand_pos, dists):
            pid = int(self.venue_ids[pos])
            if pid in seen_ids:
                continue
            seen_ids.add(pid)
            results.append(
                NearbyPOI(
                    poi_id=pid,
                    name=str(self.names[pos]),
                    category=str(self.categories_arr[pos]),
                    lat=float(self.lats[pos]),
                    lon=float(self.lons[pos]),
                    address=str(self.addresses[pos]),
                    train_popularity=int(self.pops[pos]),
                    distance_km=round(float(dist_val), 3),
                )
            )
            if len(results) >= limit:
                break
        return results

    def get_categories(self) -> list[CategoryCount]:
        return self.cat_counts

    def get_sample_trajectories(self, limit: int = 20) -> list[SampleTrajectory]:
        return self.sample_trajectories[:limit]

    def _filter_candidates(
        self,
        anchor_lat: float,
        anchor_lon: float,
        radius_km: float,
        allowed_cats: set[str] | None,
        excluded_cat: str | None,
        excluded_positions: set[int],
    ) -> tuple[np.ndarray, np.ndarray]:
        cand_pos, dists = query_radius_km(
            self.ball_tree, anchor_lat, anchor_lon, radius_km, sort_results=True
        )
        if len(cand_pos) == 0:
            return cand_pos, dists

        keep = np.ones(len(cand_pos), dtype=bool)
        if allowed_cats:
            keep &= np.array([self.categories_lower[p] in allowed_cats for p in cand_pos], dtype=bool)
        if excluded_cat:
            keep &= np.array([self.categories_lower[p] != excluded_cat for p in cand_pos], dtype=bool)
        if excluded_positions:
            keep &= np.array([int(p) not in excluded_positions for p in cand_pos], dtype=bool)
        return cand_pos[keep], dists[keep]

    def _build_explanation(
        self,
        model_name: str,
        trail_cats: list[str],
        dist_km: float,
        breakdown: dict[str, float],
        is_cold_start: bool,
        top_factors: list[ExplanationFactor] | None = None,
        critique_type: str | None = None,
    ) -> str:
        parts: list[str] = []
        if top_factors and model_name == "ltr_lgbm":
            pos_labels = [f.label for f in top_factors if f.contribution > 0][:2]
            if pos_labels:
                parts.append("Key drivers: " + " + ".join(pos_labels))

        unique_cats: list[str] = []
        for c in trail_cats[-3:]:
            if c not in unique_cats:
                unique_cats.append(c)
        if unique_cats:
            parts.append(f"Trail: {' -> '.join(unique_cats[-2:])}")
        elif is_cold_start:
            parts.append("Cold-start NYC recommendation")

        parts.append(f"{dist_km:.2f} km away")
        if critique_type:
            parts.append(f"Adjusted for '{critique_type.replace('_', ' ')}'")
        elif model_name != "ltr_lgbm":
            best_comp = max(
                [
                    ("sequential", breakdown["sequential"]),
                    ("content", breakdown["content"]),
                    ("cf", breakdown["cf"]),
                    ("spatial", breakdown["spatial"]),
                ],
                key=lambda x: x[1],
            )[0]
            label_map = {
                "sequential": "Top sequential match",
                "content": "Strong category similarity",
                "cf": "High collaborative affinity",
                "spatial": "Very close to current stop",
            }
            parts.append(label_map[best_comp])

        return " | ".join(parts)

    @torch.no_grad()
    def recommend(self, req: RecommendRequest) -> RecommendResponse:
        t0 = time.perf_counter()
        model_name = req.model if req.model in self.models else "ltr_lgbm"
        model = self.models[model_name]

        user_idx = self.user2idx.get(req.user_id, 1) if req.user_id is not None else 1
        is_cold_start = user_idx < 2

        poi_seq_idx: list[int] = []
        cat_seq_idx: list[int] = []
        lat_seq: list[float] = []
        lon_seq: list[float] = []
        trail_cats: list[str] = []
        for vid in req.trajectory:
            p_idx = self.poi2idx.get(int(vid), 1)
            poi_seq_idx.append(p_idx)
            if p_idx >= 2:
                pos = p_idx - 2
                cat_seq_idx.append(int(self.cat_indices[pos]))
                lat_seq.append(float(self.lats[pos]))
                lon_seq.append(float(self.lons[pos]))
                trail_cats.append(str(self.categories_arr[pos]))
            else:
                cat_seq_idx.append(1)
                lat_seq.append(float(req.current_lat or MIDTOWN_LAT))
                lon_seq.append(float(req.current_lon or MIDTOWN_LON))

        if req.current_lat is not None and req.current_lon is not None:
            anchor_lat = float(req.current_lat)
            anchor_lon = float(req.current_lon)
        else:
            known_idx = [p for p in poi_seq_idx if p >= 2]
            if known_idx:
                last_pos = known_idx[-1] - 2
                anchor_lat = float(self.lats[last_pos])
                anchor_lon = float(self.lons[last_pos])
            else:
                anchor_lat = MIDTOWN_LAT
                anchor_lon = MIDTOWN_LON

        hour = req.hour_of_day if req.hour_of_day is not None else 14
        hour_sin = math.sin(2.0 * math.pi * hour / 24.0)
        hour_cos = math.cos(2.0 * math.pi * hour / 24.0)

        query: dict[str, Any] = {
            "user_idx": user_idx,
            "poi_seq": poi_seq_idx,
            "cat_seq": cat_seq_idx,
            "lat_seq": lat_seq,
            "lon_seq": lon_seq,
            "last_lat": anchor_lat,
            "last_lon": anchor_lon,
            "hour_sin": hour_sin,
            "hour_cos": hour_cos,
            "target_hour_sin": hour_sin,
            "target_hour_cos": hour_cos,
            "dow_sin": 0.0,
            "dow_cos": 1.0,
            "target_dow_sin": 0.0,
            "target_dow_cos": 1.0,
        }

        # Build exclusions (last stop + Rocchio dismissed POIs + optional different_category critique).
        excluded_positions: set[int] = set()
        if poi_seq_idx and poi_seq_idx[-1] >= 2:
            excluded_positions.add(int(poi_seq_idx[-1] - 2))
        for ex_vid in req.excluded_poi_ids:
            if int(ex_vid) in self.vid_to_pos:
                excluded_positions.add(self.vid_to_pos[int(ex_vid)])

        critique_pos = (
            self.vid_to_pos.get(int(req.critique_poi_id))
            if req.critique_poi_id is not None
            else None
        )
        excluded_cat: str | None = None
        if req.critique_type == "different_category" and critique_pos is not None:
            excluded_cat = self.categories_lower[critique_pos]
            excluded_positions.add(critique_pos)

        allowed_cats = (
            {c.strip().lower() for c in req.categories if c.strip()}
            if req.categories
            else None
        )

        # Constraint filtering + Knowledge-Based Relaxation & Repair Proposals (Ch. 5.5.2).
        constraint_relaxed = False
        repair_proposal: str | None = None
        cand_pos, dists = self._filter_candidates(
            anchor_lat, anchor_lon, req.max_distance_km, allowed_cats, excluded_cat, excluded_positions
        )

        if len(cand_pos) == 0 and req.allow_relaxation:
            relaxed_r = min(max(req.max_distance_km * 2.5, 5.0), 15.0)
            if relaxed_r > req.max_distance_km + 1e-6:
                cand_pos, dists = self._filter_candidates(
                    anchor_lat, anchor_lon, relaxed_r, allowed_cats, excluded_cat, excluded_positions
                )
                if len(cand_pos) > 0:
                    constraint_relaxed = True
                    repair_proposal = (
                        f"No matching venues within {req.max_distance_km:.1f} km; "
                        f"relaxed search radius to {relaxed_r:.1f} km."
                    )

            if len(cand_pos) == 0 and (allowed_cats or excluded_cat):
                cand_pos, dists = self._filter_candidates(
                    anchor_lat, anchor_lon, max(req.max_distance_km, 5.0), None, None, excluded_positions
                )
                if len(cand_pos) > 0:
                    constraint_relaxed = True
                    repair_proposal = (
                        "No venues matched the active category constraints nearby; "
                        "relaxed category filter to show closest alternatives."
                    )

            if len(cand_pos) == 0:
                cand_pos, dists = self._filter_candidates(
                    anchor_lat, anchor_lon, 15.0, None, None, excluded_positions
                )
                if len(cand_pos) > 0:
                    constraint_relaxed = True
                    repair_proposal = "Relaxed radius (15.0 km) and category filters to recover NYC venues."

        if len(cand_pos) == 0:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return RecommendResponse(
                model_used=model_name,
                inference_time_ms=round(elapsed_ms, 2),
                is_cold_start=is_cold_start,
                routing_mode="direct_model",
                constraint_relaxed=constraint_relaxed,
                repair_proposal=repair_proposal,
                recommendations=[],
            )

        # Balanced candidate pool <= 800: nearest-300 + top-300 pop + transition + PIF (fixes Manhattan pop cap).
        if len(cand_pos) > 800:
            near_idx = np.arange(min(300, len(cand_pos)), dtype=np.int64)
            pop_idx = np.argpartition(-self.pops[cand_pos], min(299, len(cand_pos) - 1))[:300]
            trans_model = self.models["transition_graph"]
            last_poi = int(poi_seq_idx[-1]) if poi_seq_idx else -1
            extra_pois = set(trans_model.get_top_transitions(last_poi, k=100).tolist()) | set(
                trans_model.get_user_pif_top(user_idx, k=100).tolist()
            )
            extra_idx = np.array(
                [i for i, p in enumerate(cand_pos) if int(p + 2) in extra_pois], dtype=np.int64
            )
            merged_idx = np.unique(np.concatenate([near_idx, pop_idx, extra_idx]))[:800]
            cand_pos = cand_pos[merged_idx]
            dists = dists[merged_idx]

        cand_pois = self.poi_indices[cand_pos]
        ltr_model: LightGBMReranker = self.models["ltr_lgbm"]
        hybrid_model: HybridRecommender = self.models["hybrid"]

        st_plus_model = ltr_model.st_plus_model
        coserec_model = ltr_model.coserec_model
        gcl_model = ltr_model.lightgcl_model
        trans_model = ltr_model.trans_model
        content_model = ltr_model.content_model
        cf_model = ltr_model.cf_model
        seq_model = ltr_model.seq_model
        seq_cl_model = ltr_model.seq_cl_model

        # Compute query vectors ONCE and reuse across breakdown, LTR features, and model scoring.
        st_plus_vecs = st_plus_model.encode_queries_batch([query], batch_size=1)
        st_plus_item_all = st_plus_model._get_item_matrix()[2:]
        s_st_raw = (st_plus_item_all[cand_pos] @ st_plus_vecs[0]).astype(np.float32)

        gcl_vecs = gcl_model._query_user_vector(query)[None, :]
        gcl_item_all = gcl_model.poi_embeddings[2:]
        s_gcl_raw = (gcl_item_all[cand_pos] @ gcl_vecs[0]).astype(np.float32)

        cf_vecs = cf_model._build_query_vectors([query])
        cf_item_all = cf_model.valid_item_factors
        s_cf_raw = (cf_item_all[cand_pos] @ cf_vecs[0]).astype(np.float32)

        profile = content_model._build_profile_row(poi_seq_idx)
        s_content_raw = (profile @ content_model.item_tfidf[cand_pos].T).toarray().ravel()
        s_spatial = np.exp(-dists / max(ltr_model.spatial_sigma_km, 1e-6)).astype(np.float32)

        s_seq_n = _minmax_norm(s_st_raw)
        s_cf_n = _minmax_norm(s_gcl_raw)
        s_content_n = _minmax_norm(s_content_raw)

        # Switching Hybrid routing metadata (Ch. 7.4.4).
        if model_name == "ltr_lgbm":
            if is_cold_start and len(poi_seq_idx) == 0:
                routing_mode = "switching_cold_gps"
            elif is_cold_start:
                routing_mode = "switching_cold_trail"
            else:
                routing_mode = "ltr_v2_full"
        else:
            routing_mode = "direct_model"

        feat_matrix: np.ndarray | None = None
        if model_name == "ltr_lgbm":
            if routing_mode == "switching_cold_gps":
                tg_f = trans_model.extract_candidate_features(
                    query,
                    cand_pois,
                    cand_cats=self.cat_indices[cand_pos],
                    cand_coords=np.column_stack([self.lats[cand_pos], self.lons[cand_pos]]),
                )
                scores = _minmax_norm(
                    0.50 * s_spatial
                    + 0.30 * tg_f["poi_time_slot_pop"]
                    + 0.20 * _minmax_norm(self.log_pop[cand_pos])
                )
            else:
                coserec_vecs = coserec_model.encode_queries_batch([query], batch_size=1)
                sig = {
                    "seq_vecs": seq_model.encode_queries([query], batch_size=1),
                    "seq_item_emb": self._seq_item_emb,
                    "seq_cl_vecs": seq_cl_model.encode_queries([query], batch_size=1),
                    "seq_cl_item_emb": self._seq_cl_item_emb,
                    "st_plus_vecs": st_plus_vecs,
                    "st_plus_item_emb": st_plus_item_all,
                    "coserec_vecs": coserec_vecs,
                    "coserec_item_emb": coserec_model._get_item_matrix()[2:],
                    "cf_vecs": cf_vecs,
                    "cf_item_emb": cf_item_all,
                    "gcl_vecs": gcl_vecs,
                    "gcl_item_emb": gcl_item_all,
                }
                feat_matrix = ltr_model._build_query_features(query, 0, cand_pos, dists, sig)
                scores = _minmax_norm(
                    np.asarray(ltr_model.ranker.predict(feat_matrix), dtype=np.float32)
                )
        elif model_name == "hybrid":
            s_seq_v1 = _minmax_norm(seq_model.score_candidates(query, cand_pois))
            w = hybrid_model.weights
            scores = (
                w["sequential"] * s_seq_v1
                + w["content"] * s_content_n
                + w["cf"] * _minmax_norm(s_cf_raw)
                + w["spatial"] * s_spatial
            )
        elif model_name == "hybrid_rrf":
            def _rrf(arr: np.ndarray) -> np.ndarray:
                ranks = np.empty(len(arr), dtype=np.float32)
                order = np.argsort(-arr, kind="mergesort")
                ranks[order] = np.arange(len(arr), dtype=np.float32)
                return 1.0 / (21.0 + ranks)

            s_seq_v1 = seq_model.score_candidates(query, cand_pois)
            w = hybrid_model.weights
            scores = _minmax_norm(
                w["sequential"] * _rrf(s_seq_v1)
                + w["content"] * _rrf(s_content_raw)
                + w["cf"] * _rrf(s_cf_raw)
                + w["spatial"] * _rrf(s_spatial)
            )
        elif model_name == "st_sasrec_plus":
            scores = s_seq_n
        elif model_name == "coserec":
            coserec_vecs = coserec_model.encode_queries_batch([query], batch_size=1)
            s_coserec_raw = (coserec_model._get_item_matrix()[2:][cand_pos] @ coserec_vecs[0]).astype(
                np.float32
            )
            scores = _minmax_norm(s_coserec_raw)
        elif model_name == "lightgcl":
            scores = s_cf_n
        elif model_name == "cf_bpr":
            scores = _minmax_norm(s_cf_raw)
        elif model_name == "sequential":
            scores = _minmax_norm(seq_model.score_candidates(query, cand_pois))
        elif model_name == "sequential_cl":
            scores = _minmax_norm(seq_cl_model.score_candidates(query, cand_pois))
        else:
            scores = _minmax_norm(model.score_candidates(query, cand_pois))

        # Dynamic Critiquing (Ch. 5.6 & Rocchio Ch. 4.2.3).
        eff_diversity = float(req.diversity_lambda)
        if req.critique_type == "closer":
            bonus = np.zeros(len(cand_pos), dtype=np.float32)
            if critique_pos is not None:
                c_dist = float(
                    haversine_km(
                        anchor_lat,
                        anchor_lon,
                        np.array([self.lats[critique_pos]]),
                        np.array([self.lons[critique_pos]]),
                    )[0]
                )
                bonus = np.where(dists < c_dist, 0.15, 0.0).astype(np.float32)
            scores = _minmax_norm(scores + 0.35 * s_spatial + bonus)
        elif req.critique_type == "more_novel":
            norm_pop = self.log_pop[cand_pos] / self.max_log_pop
            scores = _minmax_norm(scores - 0.30 * norm_pop)
            eff_diversity = max(eff_diversity, 0.35)
        elif req.critique_type == "different_category" and critique_pos is not None:
            c_cat = self.cat_indices[critique_pos]
            diff_mask = (self.cat_indices[cand_pos] != c_cat).astype(np.float32)
            scores = _minmax_norm(scores + 0.15 * diff_mask)
        elif req.critique_type == "similar_vibe" and critique_pos is not None:
            vibe_row = content_model.item_tfidf[critique_pos]
            sim_vibe = (vibe_row @ content_model.item_tfidf[cand_pos].T).toarray().ravel().astype(
                np.float32
            )
            scores = _minmax_norm(scores + 0.35 * sim_vibe)

        k_eff = min(req.top_k, len(scores))
        if eff_diversity > 0.0 and k_eff > 1 and len(scores) > 1:
            pool_k = min(50, len(scores))
            pool_rel = np.argpartition(-scores, pool_k - 1)[:pool_k]
            pool_rel = pool_rel[np.argsort(-scores[pool_rel])]
            pool_pos = cand_pos[pool_rel]
            pool_cats = self.cat_indices[pool_pos]
            pool_lats = self.lats[pool_pos]
            pool_lons = self.lons[pool_pos]
            lam = eff_diversity
            selected_idx: list[int] = [0]
            min_div = np.full(pool_k, 1e9, dtype=np.float32)
            remaining = np.ones(pool_k, dtype=bool)
            remaining[0] = False

            while len(selected_idx) < k_eff and remaining.any():
                last_i = selected_idx[-1]
                cat_diff = (pool_cats != pool_cats[last_i]).astype(np.float32)
                d_vec = haversine_km(pool_lats[last_i], pool_lons[last_i], pool_lats, pool_lons).astype(
                    np.float32
                )
                div_new = 0.6 * cat_diff + 0.4 * np.minimum(1.0, d_vec)
                min_div = np.minimum(min_div, div_new)
                mmr_vals = np.where(remaining, (1.0 - lam) * scores[pool_rel] + lam * min_div, -1e9)
                best_i = int(np.argmax(mmr_vals))
                selected_idx.append(best_i)
                remaining[best_i] = False
            top_rel = pool_rel[np.asarray(selected_idx, dtype=np.int64)]
        else:
            top_rel = np.argpartition(-scores, k_eff - 1)[:k_eff]
            top_rel = top_rel[np.argsort(-scores[top_rel])]

        # TreeSHAP exact attributions ONLY on final Top-K rows (< 1 ms).
        shap_lists: list[list[ExplanationFactor]] = [[] for _ in range(len(top_rel))]
        if feat_matrix is not None and len(top_rel) > 0:
            raw_shap = ltr_model.explain_features(feat_matrix[top_rel], top_n=3)
            shap_lists = [
                [ExplanationFactor(**item) for item in row_items] for row_items in raw_shap
            ]

        recs: list[POIRecommendation] = []
        for idx_in_top, rel in enumerate(top_rel):
            pos = int(cand_pos[rel])
            breakdown = {
                "sequential": round(float(s_seq_n[rel]), 4),
                "content": round(float(s_content_n[rel]), 4),
                "cf": round(float(s_cf_n[rel]), 4),
                "spatial": round(float(s_spatial[rel]), 4),
            }
            dist_val = float(dists[rel])
            factors = shap_lists[idx_in_top]
            recs.append(
                POIRecommendation(
                    rank=idx_in_top + 1,
                    poi_id=int(self.venue_ids[pos]),
                    name=str(self.names[pos]),
                    category=str(self.categories_arr[pos]),
                    lat=float(self.lats[pos]),
                    lon=float(self.lons[pos]),
                    distance_km=round(dist_val, 3),
                    total_score=round(float(scores[rel]), 4),
                    score_breakdown=ScoreBreakdown(**breakdown),
                    explanation=self._build_explanation(
                        model_name,
                        trail_cats,
                        dist_val,
                        breakdown,
                        is_cold_start,
                        top_factors=factors,
                        critique_type=req.critique_type,
                    ),
                    top_factors=factors,
                )
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RecommendResponse(
            model_used=model_name,
            inference_time_ms=round(elapsed_ms, 2),
            is_cold_start=is_cold_start,
            routing_mode=routing_mode,
            constraint_relaxed=constraint_relaxed,
            repair_proposal=repair_proposal,
            recommendations=recs,
        )
