"""Popularity-penalized Trajectory Transition Graph + PIF + Time-Slot recommender (CPU)."""

from __future__ import annotations

import math
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix

from src.models.base import BaseRecommender
from src.utils.geo import build_ball_tree, haversine_km, query_radius_km
from src.utils.io import ensure_dir, load_parquet

MIDTOWN_LAT = 40.7580
MIDTOWN_LON = -73.9855


def _hour_to_bin(hour_sin: float, hour_cos: float) -> int:
    angle = math.atan2(float(hour_sin), float(hour_cos))
    if angle < 0.0:
        angle += 2.0 * math.pi
    hour = (angle / (2.0 * math.pi)) * 24.0
    return int(hour // 4.0) % 6


def _csr_row_lookup(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    row_idx: int,
    col_ids: np.ndarray,
) -> np.ndarray:
    """Fast O(K log deg) lookup of sorted CSR row values for target column IDs."""
    out = np.zeros(len(col_ids), dtype=np.float32)
    if row_idx < 0 or row_idx + 1 >= len(indptr) or len(col_ids) == 0:
        return out
    start = int(indptr[row_idx])
    end = int(indptr[row_idx + 1])
    if start >= end:
        return out
    r_cols = indices[start:end]
    r_vals = data[start:end]
    pos = np.searchsorted(r_cols, col_ids)
    pos_clipped = np.minimum(pos, len(r_cols) - 1)
    matched = r_cols[pos_clipped] == col_ids
    out[matched] = r_vals[pos_clipped[matched]]
    return out


class TransitionGraphRecommender(BaseRecommender):
    """Global flow transition graph (Ch. 6.2.3 & GETNext) + PIF (STAN) + time-slot priors."""

    name = "transition_graph"

    def __init__(
        self,
        alpha: float = 0.5,
        beta: float = 0.35,
        max_out_edges: int = 200,
        spatial_sigma_km: float = 2.0,
    ) -> None:
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.max_out_edges = int(max_out_edges)
        self.spatial_sigma_km = float(spatial_sigma_km)

        self.num_users: int = 0
        self.num_pois: int = 0
        self.num_cats: int = 0
        self.poi_indices: np.ndarray | None = None
        self.cat_indices: np.ndarray | None = None
        self.coords_deg: np.ndarray | None = None
        self.global_pop: np.ndarray | None = None
        self.top_global_pos: np.ndarray | None = None
        self.ball_tree: Any = None

        # POI -> POI transition CSR (column-sorted) and pre-sorted top outgoing neighbor lists.
        self.trans_csr: csr_matrix | None = None
        self.top_trans_indptr: np.ndarray | None = None
        self.top_trans_cols: np.ndarray | None = None

        # Category x TimeBin -> Category conditional probabilities: (6, num_cats, num_cats)
        self.cat_time_trans: np.ndarray | None = None
        # POI x TimeBin normalized log popularity: (num_pois, 6)
        self.poi_time_pop: np.ndarray | None = None

        # User Personalized Item Frequency & profile
        self.user_poi_csr: csr_matrix | None = None
        self.top_pif_indptr: np.ndarray | None = None
        self.top_pif_cols: np.ndarray | None = None
        self.user_cat_csr: csr_matrix | None = None
        self.user_centroids: np.ndarray | None = None

    def fit(self, train_data: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        t0 = time.perf_counter()
        poi_meta = train_data["poi_metadata"]
        train_checkins = train_data["train_checkins"]
        train_seq_df = train_data.get("train_sequences")
        if train_seq_df is None:
            train_seq_df = load_parquet(train_data["train_sequences_path"])

        self.num_users = int(train_data["num_users"])
        self.num_pois = int(train_data["num_pois"])
        self.num_cats = int(train_data["num_cats"])

        self.poi_indices = poi_meta["poi_idx"].to_numpy(dtype=np.int64)
        self.cat_indices = poi_meta["cat_idx"].to_numpy(dtype=np.int64)
        self.coords_deg = poi_meta[["lat", "lon"]].to_numpy(dtype=np.float64)
        raw_pop = poi_meta["train_popularity"].to_numpy(dtype=np.float64)
        log_pop = np.log1p(raw_pop)
        self.global_pop = (log_pop / max(float(log_pop.max()), 1e-12)).astype(np.float32)
        self.top_global_pos = np.argsort(-self.global_pop)[:150].astype(np.int64)
        self.ball_tree = train_data.get("ball_tree") or build_ball_tree(self.coords_deg)

        # 1) Build directed POI -> POI & (TimeBin, Cat) -> Cat transition statistics from train sequences.
        src_pois: list[int] = []
        dst_pois: list[int] = []
        cat_time_counts = np.ones((6, self.num_cats, self.num_cats), dtype=np.float32) * 1e-3

        for row in train_seq_df.itertuples(index=False):
            p_seq = row.poi_seq
            c_seq = row.cat_seq
            h_sin = row.hour_sin_seq
            h_cos = row.hour_cos_seq
            if len(p_seq) < 2:
                continue
            for idx in range(len(p_seq) - 1):
                u = int(p_seq[idx])
                v = int(p_seq[idx + 1])
                if u >= 2 and v >= 2 and u != v:
                    src_pois.append(u)
                    dst_pois.append(v)
                cu = int(c_seq[idx])
                cv = int(c_seq[idx + 1])
                if cu >= 2 and cv >= 2:
                    tbin = _hour_to_bin(float(h_sin[idx + 1]), float(h_cos[idx + 1]))
                    cat_time_counts[tbin, cu, cv] += 1.0

        row_sums = cat_time_counts.sum(axis=-1, keepdims=True)
        self.cat_time_trans = (cat_time_counts / np.maximum(row_sums, 1e-9)).astype(np.float32)

        raw_trans = csr_matrix(
            (np.ones(len(src_pois), dtype=np.float64), (src_pois, dst_pois)),
            shape=(self.num_pois, self.num_pois),
        )
        raw_trans.sum_duplicates()

        out_deg = np.asarray(raw_trans.sum(axis=1)).ravel()
        in_deg = np.asarray(raw_trans.sum(axis=0)).ravel()

        coo = raw_trans.tocoo()
        denom = np.power(np.maximum(out_deg[coo.row], 1.0), self.alpha) * np.power(
            np.maximum(in_deg[coo.col], 1.0), self.beta
        )
        penalized_vals = coo.data / np.maximum(denom, 1e-9)
        penalized_csr = csr_matrix(
            (penalized_vals.astype(np.float32), (coo.row, coo.col)),
            shape=(self.num_pois, self.num_pois),
        )

        # Keep top-max_out_edges per row, row-normalize, and store both fast lookups.
        kept_rows: list[int] = []
        kept_cols: list[int] = []
        kept_vals: list[float] = []
        top_indptr = np.zeros(self.num_pois + 1, dtype=np.int64)
        top_cols_list: list[np.ndarray] = []

        for r in range(self.num_pois):
            s = penalized_csr.indptr[r]
            e = penalized_csr.indptr[r + 1]
            if e > s:
                cols = penalized_csr.indices[s:e]
                vals = penalized_csr.data[s:e]
                if len(vals) > self.max_out_edges:
                    top_k = np.argpartition(-vals, self.max_out_edges - 1)[: self.max_out_edges]
                    cols = cols[top_k]
                    vals = vals[top_k]
                order = np.argsort(-vals)
                cols_sorted = cols[order]
                vals_sorted = vals[order]
                v_sum = float(vals_sorted.sum())
                if v_sum > 0.0:
                    vals_sorted = (vals_sorted / v_sum).astype(np.float32)
                kept_rows.extend([r] * len(cols_sorted))
                kept_cols.extend(cols_sorted.tolist())
                kept_vals.extend(vals_sorted.tolist())
                top_cols_list.append(cols_sorted.astype(np.int64))
                top_indptr[r + 1] = top_indptr[r] + len(cols_sorted)
            else:
                top_indptr[r + 1] = top_indptr[r]

        self.trans_csr = csr_matrix(
            (np.asarray(kept_vals, dtype=np.float32), (kept_rows, kept_cols)),
            shape=(self.num_pois, self.num_pois),
        )
        self.trans_csr.sort_indices()
        self.top_trans_indptr = top_indptr
        self.top_trans_cols = (
            np.concatenate(top_cols_list) if top_cols_list else np.empty(0, dtype=np.int64)
        )

        # 2) Build PIF (user-POI, user-Category), Time-Slot POI popularity, and User Centroids.
        valid_ck = train_checkins[
            (train_checkins["user_idx"] >= 2) & (train_checkins["poi_idx"] >= 2)
        ]
        u_arr = valid_ck["user_idx"].to_numpy(dtype=np.int64)
        p_arr = valid_ck["poi_idx"].to_numpy(dtype=np.int64)
        c_arr = valid_ck["cat_idx"].to_numpy(dtype=np.int64)
        lat_arr = valid_ck["latitude"].to_numpy(dtype=np.float64)
        lon_arr = valid_ck["longitude"].to_numpy(dtype=np.float64)
        hs_arr = valid_ck["hour_sin"].to_numpy(dtype=np.float64)
        hc_arr = valid_ck["hour_cos"].to_numpy(dtype=np.float64)

        self.user_poi_csr = csr_matrix(
            (np.ones(len(u_arr), dtype=np.float32), (u_arr, p_arr)),
            shape=(self.num_users, self.num_pois),
        )
        self.user_poi_csr.sum_duplicates()
        self.user_poi_csr.sort_indices()

        # Precompute top PIF POIs sorted by user visit count descending.
        pif_indptr = np.zeros(self.num_users + 1, dtype=np.int64)
        pif_cols_list: list[np.ndarray] = []
        for u in range(self.num_users):
            s = self.user_poi_csr.indptr[u]
            e = self.user_poi_csr.indptr[u + 1]
            if e > s:
                cols = self.user_poi_csr.indices[s:e]
                vals = self.user_poi_csr.data[s:e]
                order = np.argsort(-vals)[:80]
                pif_cols_list.append(cols[order].astype(np.int64))
                pif_indptr[u + 1] = pif_indptr[u] + len(order)
            else:
                pif_indptr[u + 1] = pif_indptr[u]
        self.top_pif_indptr = pif_indptr
        self.top_pif_cols = (
            np.concatenate(pif_cols_list) if pif_cols_list else np.empty(0, dtype=np.int64)
        )

        # User-category ratios normalized per user.
        valid_c_mask = c_arr >= 2
        uc_raw = csr_matrix(
            (
                np.ones(int(valid_c_mask.sum()), dtype=np.float32),
                (u_arr[valid_c_mask], c_arr[valid_c_mask]),
            ),
            shape=(self.num_users, self.num_cats),
        )
        uc_raw.sum_duplicates()
        u_totals = np.maximum(np.asarray(uc_raw.sum(axis=1)).ravel(), 1.0)
        uc_coo = uc_raw.tocoo()
        self.user_cat_csr = csr_matrix(
            ((uc_coo.data / u_totals[uc_coo.row]).astype(np.float32), (uc_coo.row, uc_coo.col)),
            shape=(self.num_users, self.num_cats),
        )
        self.user_cat_csr.sort_indices()

        # User spatial centroids.
        centroids = np.tile(np.array([[MIDTOWN_LAT, MIDTOWN_LON]], dtype=np.float32), (self.num_users, 1))
        u_counts = np.bincount(u_arr, minlength=self.num_users).astype(np.float64)
        u_lat_sum = np.bincount(u_arr, weights=lat_arr, minlength=self.num_users)
        u_lon_sum = np.bincount(u_arr, weights=lon_arr, minlength=self.num_users)
        known_u = u_counts > 0
        centroids[known_u, 0] = (u_lat_sum[known_u] / u_counts[known_u]).astype(np.float32)
        centroids[known_u, 1] = (u_lon_sum[known_u] / u_counts[known_u]).astype(np.float32)
        self.user_centroids = centroids

        # POI x TimeBin popularity.
        angles = np.arctan2(hs_arr, hc_arr)
        angles = np.where(angles < 0.0, angles + 2.0 * np.pi, angles)
        tbins = (np.floor((angles / (2.0 * np.pi)) * 24.0 / 4.0).astype(np.int64)) % 6
        poi_t_counts = np.zeros((self.num_pois, 6), dtype=np.float32)
        np.add.at(poi_t_counts, (p_arr, tbins), 1.0)
        poi_t_log = np.log1p(poi_t_counts)
        col_max = np.maximum(poi_t_log.max(axis=0, keepdims=True), 1e-6)
        self.poi_time_pop = (poi_t_log / col_max).astype(np.float32)

        elapsed = time.perf_counter() - t0
        return {
            "model": self.name,
            "fit_time_s": round(elapsed, 4),
            "num_trans_edges": int(self.trans_csr.nnz),
            "num_user_poi_edges": int(self.user_poi_csr.nnz),
        }

    def get_top_transitions(self, last_poi_idx: int, k: int = 100) -> np.ndarray:
        if (
            self.top_trans_indptr is None
            or self.top_trans_cols is None
            or last_poi_idx < 2
            or last_poi_idx + 1 >= len(self.top_trans_indptr)
        ):
            return np.empty(0, dtype=np.int64)
        s = int(self.top_trans_indptr[last_poi_idx])
        e = min(int(self.top_trans_indptr[last_poi_idx + 1]), s + k)
        return self.top_trans_cols[s:e]

    def get_user_pif_top(self, user_idx: int, k: int = 50) -> np.ndarray:
        if (
            self.top_pif_indptr is None
            or self.top_pif_cols is None
            or user_idx < 2
            or user_idx + 1 >= len(self.top_pif_indptr)
        ):
            return np.empty(0, dtype=np.int64)
        s = int(self.top_pif_indptr[user_idx])
        e = min(int(self.top_pif_indptr[user_idx + 1]), s + k)
        return self.top_pif_cols[s:e]

    def extract_candidate_features(
        self,
        query: dict[str, Any],
        cand_pois: np.ndarray,
        cand_cats: np.ndarray | None = None,
        cand_coords: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Extract fast transition, PIF, time-slot, and user-centroid features."""
        assert (
            self.trans_csr is not None
            and self.cat_time_trans is not None
            and self.user_poi_csr is not None
            and self.user_cat_csr is not None
            and self.poi_time_pop is not None
            and self.user_centroids is not None
            and self.cat_indices is not None
            and self.coords_deg is not None
        )
        cand_pois = np.asarray(cand_pois, dtype=np.int64)
        cand_pos = cand_pois - 2
        if cand_cats is None:
            cand_cats = self.cat_indices[cand_pos]
        if cand_coords is None:
            cand_coords = self.coords_deg[cand_pos]

        poi_seq = query.get("poi_seq", [])
        last_poi = int(poi_seq[-1]) if poi_seq else -1
        poi_trans_prob = _csr_row_lookup(
            self.trans_csr.indptr,
            self.trans_csr.indices,
            self.trans_csr.data,
            last_poi,
            cand_pois,
        )

        cat_seq = query.get("cat_seq", [])
        last_cat = int(cat_seq[-1]) if cat_seq else 0
        t_hsin = float(query.get("target_hour_sin", query.get("hour_sin", 0.0)))
        t_hcos = float(query.get("target_hour_cos", query.get("hour_cos", 1.0)))
        tbin = _hour_to_bin(t_hsin, t_hcos)

        if 2 <= last_cat < self.num_cats:
            valid_c = np.where((cand_cats >= 0) & (cand_cats < self.num_cats), cand_cats, 0)
            cat_hour_trans_prob = self.cat_time_trans[tbin, last_cat, valid_c]
        else:
            cat_hour_trans_prob = np.zeros(len(cand_pois), dtype=np.float32)

        user_idx = int(query.get("user_idx", 1))
        if 2 <= user_idx < self.num_users:
            raw_pif = _csr_row_lookup(
                self.user_poi_csr.indptr,
                self.user_poi_csr.indices,
                self.user_poi_csr.data,
                user_idx,
                cand_pois,
            )
            user_poi_pif_log = np.log1p(raw_pif).astype(np.float32)
            valid_c = np.where((cand_cats >= 0) & (cand_cats < self.num_cats), cand_cats, 0)
            user_cat_ratio = _csr_row_lookup(
                self.user_cat_csr.indptr,
                self.user_cat_csr.indices,
                self.user_cat_csr.data,
                user_idx,
                valid_c,
            )
            c_lat = float(self.user_centroids[user_idx, 0])
            c_lon = float(self.user_centroids[user_idx, 1])
            dist_centroid = haversine_km(
                c_lat, c_lon, cand_coords[:, 0], cand_coords[:, 1]
            ).astype(np.float32)
        else:
            user_poi_pif_log = np.zeros(len(cand_pois), dtype=np.float32)
            user_cat_ratio = np.zeros(len(cand_pois), dtype=np.float32)
            dist_centroid = haversine_km(
                float(query["last_lat"]),
                float(query["last_lon"]),
                cand_coords[:, 0],
                cand_coords[:, 1],
            ).astype(np.float32)

        valid_p = np.where((cand_pois >= 0) & (cand_pois < self.num_pois), cand_pois, 0)
        poi_time_slot_pop = self.poi_time_pop[valid_p, tbin]

        return {
            "poi_trans_prob": poi_trans_prob,
            "cat_hour_trans_prob": cat_hour_trans_prob.astype(np.float32),
            "user_poi_pif_log": user_poi_pif_log,
            "user_cat_ratio": user_cat_ratio,
            "poi_time_slot_pop": poi_time_slot_pop.astype(np.float32),
            "dist_to_user_centroid_km": dist_centroid,
        }

    def score_candidates(
        self, query: dict[str, Any], candidate_poi_indices: np.ndarray
    ) -> np.ndarray:
        assert self.coords_deg is not None
        cand = np.asarray(candidate_poi_indices, dtype=np.int64)
        positions = cand - 2
        feats = self.extract_candidate_features(query, cand)

        dists = haversine_km(
            float(query["last_lat"]),
            float(query["last_lon"]),
            self.coords_deg[positions, 0],
            self.coords_deg[positions, 1],
        ).astype(np.float32)
        spatial = np.exp(-dists / max(self.spatial_sigma_km, 1e-6)).astype(np.float32)
        pif_norm = np.tanh(feats["user_poi_pif_log"] / 1.5)
        trans_norm = np.sqrt(np.maximum(feats["poi_trans_prob"], 0.0))

        return (
            0.45 * trans_norm
            + 0.25 * pif_norm
            + 0.15 * np.minimum(1.0, feats["cat_hour_trans_prob"] * 10.0)
            + 0.10 * feats["poi_time_slot_pop"]
            + 0.05 * spatial
        ).astype(np.float32)

    def predict_topk(
        self, queries: list[dict[str, Any]], k: int = 10
    ) -> tuple[np.ndarray, np.ndarray]:
        assert (
            self.poi_indices is not None
            and self.ball_tree is not None
            and self.top_global_pos is not None
        )
        n = len(queries)
        out_idx = np.zeros((n, k), dtype=np.int64)
        out_scores = np.zeros((n, k), dtype=np.float32)
        global_pool = self.top_global_pos[:100]

        for i, q in enumerate(queries):
            lat = float(q["last_lat"])
            lon = float(q["last_lon"])
            _, near_ind = self.ball_tree.query([[np.radians(lat), np.radians(lon)]], k=300)
            near_pos = np.asarray(near_ind[0], dtype=np.int64)

            poi_seq = q.get("poi_seq", [])
            last_poi = int(poi_seq[-1]) if poi_seq else -1
            trans_pos = self.get_top_transitions(last_poi, k=200) - 2
            trans_pos = trans_pos[trans_pos >= 0]
            pif_pos = self.get_user_pif_top(int(q.get("user_idx", 1)), k=80) - 2
            pif_pos = pif_pos[pif_pos >= 0]

            cand_pos = np.unique(np.concatenate([near_pos, trans_pos, pif_pos, global_pool]))
            if last_poi >= 2 and len(cand_pos) > k:
                cand_pos = cand_pos[cand_pos != (last_poi - 2)]

            cand_pois = self.poi_indices[cand_pos]
            scores = self.score_candidates(q, cand_pois)
            k_eff = min(k, len(scores))
            top_rel = np.argpartition(-scores, k_eff - 1)[:k_eff]
            top_rel = top_rel[np.argsort(-scores[top_rel])]
            out_idx[i, :k_eff] = cand_pois[top_rel]
            out_scores[i, :k_eff] = scores[top_rel]

        return out_idx, out_scores

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        ensure_dir(out_path.parent)
        state = {
            "alpha": self.alpha,
            "beta": self.beta,
            "max_out_edges": self.max_out_edges,
            "spatial_sigma_km": self.spatial_sigma_km,
            "num_users": self.num_users,
            "num_pois": self.num_pois,
            "num_cats": self.num_cats,
            "poi_indices": self.poi_indices,
            "cat_indices": self.cat_indices,
            "coords_deg": self.coords_deg,
            "global_pop": self.global_pop,
            "top_global_pos": self.top_global_pos,
            "trans_csr": self.trans_csr,
            "top_trans_indptr": self.top_trans_indptr,
            "top_trans_cols": self.top_trans_cols,
            "cat_time_trans": self.cat_time_trans,
            "poi_time_pop": self.poi_time_pop,
            "user_poi_csr": self.user_poi_csr,
            "top_pif_indptr": self.top_pif_indptr,
            "top_pif_cols": self.top_pif_cols,
            "user_cat_csr": self.user_cat_csr,
            "user_centroids": self.user_centroids,
        }
        with open(out_path, "wb") as f:
            pickle.dump(state, f)
        return out_path

    @classmethod
    def load(cls, path: str | Path, ball_tree: Any = None) -> "TransitionGraphRecommender":
        with open(path, "rb") as f:
            state = pickle.load(f)
        obj = cls(
            alpha=state["alpha"],
            beta=state["beta"],
            max_out_edges=state["max_out_edges"],
            spatial_sigma_km=state["spatial_sigma_km"],
        )
        for key, val in state.items():
            if hasattr(obj, key):
                setattr(obj, key, val)
        obj.ball_tree = ball_tree or build_ball_tree(obj.coords_deg)
        return obj
