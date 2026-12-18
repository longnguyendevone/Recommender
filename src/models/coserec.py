"""Length-Adaptive Contrastive Sequential Recommender (CoSeRec, Ch. 10.4 & 10.5.1) built on STSASRecPlus."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import csr_matrix, diags

from src.models.st_sasrec_plus import STSASRecPlusNet, STSASRecPlusRecommender


class CoSeRecRecommender(STSASRecPlusRecommender):
    """Extends STSASRecPlus with ItemCF-IUF + Spatial Substitute/Insert and length-adaptive CL."""

    name = "coserec"

    def __init__(
        self,
        cl_weight: float = 0.1,
        temperature: float = 0.2,
        crop_ratio: float = 0.6,
        mask_ratio: float = 0.2,
        reorder_ratio: float = 0.2,
        sim_k: int = 8,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.cl_weight = float(cl_weight)
        self.temperature = float(temperature)
        self.crop_ratio = float(crop_ratio)
        self.mask_ratio = float(mask_ratio)
        self.reorder_ratio = float(reorder_ratio)
        self.sim_k = int(sim_k)

    def _build_network(self, num_users: int, num_pois: int, num_cats: int) -> STSASRecPlusNet:
        net = super()._build_network(num_users, num_pois, num_cats)
        net.cl_proj = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.GELU(),
            nn.Linear(self.embed_dim, self.embed_dim),
        ).to(self.device)
        net.register_buffer(
            "sim_table", torch.zeros(num_pois, self.sim_k, dtype=torch.long, device=self.device)
        )
        net.register_buffer("poi_lat_raw", torch.zeros(num_pois, dtype=torch.float32, device=self.device))
        net.register_buffer("poi_lon_raw", torch.zeros(num_pois, dtype=torch.float32, device=self.device))
        return net

    def _prepare_dataset(self, train_data: dict[str, Any]):
        train_ds = super()._prepare_dataset(train_data)
        assert self.net is not None

        poi_meta = train_data["poi_metadata"]
        idx_arr = poi_meta["poi_idx"].to_numpy(dtype=np.int64)
        poi_cats = np.zeros(self.num_pois, dtype=np.int64)
        poi_cats[idx_arr] = poi_meta["cat_idx"].to_numpy(dtype=np.int64)
        poi_coords = np.zeros((self.num_pois, 2), dtype=np.float64)
        poi_coords[idx_arr] = poi_meta[["lat", "lon"]].to_numpy(dtype=np.float64)

        lat_raw = np.zeros(self.num_pois, dtype=np.float32)
        lon_raw = np.zeros(self.num_pois, dtype=np.float32)
        lat_raw[idx_arr] = poi_coords[idx_arr, 0].astype(np.float32)
        lon_raw[idx_arr] = poi_coords[idx_arr, 1].astype(np.float32)

        # Compute ItemCF-IUF co-visitation matrix blended with spatial & category similarity (Ch. 10.4).
        t0 = time.perf_counter()
        train_checkins = train_data["train_checkins"]
        valid_ck = train_checkins[
            (train_checkins["user_idx"] >= 2) & (train_checkins["poi_idx"] >= 2)
        ]
        u_arr = valid_ck["user_idx"].to_numpy(dtype=np.int64)
        p_arr = valid_ck["poi_idx"].to_numpy(dtype=np.int64)
        r_bin = csr_matrix(
            (np.ones(len(u_arr), dtype=np.float32), (u_arr, p_arr)),
            shape=(self.num_users, self.num_pois),
        )
        r_bin.sum_duplicates()
        r_bin.data[:] = 1.0

        u_deg = np.asarray(r_bin.sum(axis=1)).ravel()
        iuf_weights = np.where(u_deg > 0, 1.0 / np.log1p(np.maximum(u_deg, 1.0)), 0.0).astype(
            np.float32
        )
        r_iuf = diags(iuf_weights) @ r_bin
        co_iuf = (r_iuf.T @ r_bin).tocsr()

        item_norms = np.maximum(np.asarray(r_bin.sum(axis=0)).ravel(), 1.0)
        geo_cand = self._build_geo_neighbors(
            poi_coords, k=max(self.geo_pool_k, 32), ball_tree=train_data.get("ball_tree")
        )

        sim_table = np.zeros((self.num_pois, self.sim_k), dtype=np.int64)
        for i in range(2, self.num_pois):
            nbrs = geo_cand[i]
            nbrs = nbrs[nbrs >= 2]
            if len(nbrs) == 0:
                sim_table[i] = i
                continue

            row_s = co_iuf.indptr[i]
            row_e = co_iuf.indptr[i + 1]
            if row_e > row_s:
                cols = co_iuf.indices[row_s:row_e]
                vals = co_iuf.data[row_s:row_e]
                pos = np.searchsorted(cols, nbrs)
                pos_c = np.minimum(pos, len(cols) - 1)
                co_vals = np.where(cols[pos_c] == nbrs, vals[pos_c], 0.0)
                cf_sim = co_vals / np.sqrt(item_norms[i] * item_norms[nbrs])
            else:
                cf_sim = np.zeros(len(nbrs), dtype=np.float32)

            cat_match = (poi_cats[nbrs] == poi_cats[i]).astype(np.float32)
            dlat = 111.0 * (lat_raw[nbrs] - lat_raw[i])
            dlon = 84.3 * (lon_raw[nbrs] - lon_raw[i])
            dists = np.sqrt(dlat * dlat + dlon * dlon + 1e-6)
            geo_sim = np.exp(-dists / 1.0).astype(np.float32)

            score = cf_sim * 2.0 + 0.35 * cat_match + 0.25 * geo_sim
            top_k_idx = np.argsort(-score)[: self.sim_k]
            chosen = nbrs[top_k_idx]
            if len(chosen) < self.sim_k:
                chosen = np.pad(chosen, (0, self.sim_k - len(chosen)), mode="edge")
            sim_table[i] = chosen

        self.net.sim_table.copy_(torch.from_numpy(sim_table).to(self.device))
        self.net.poi_lat_raw.copy_(torch.from_numpy(lat_raw).to(self.device))
        self.net.poi_lon_raw.copy_(torch.from_numpy(lon_raw).to(self.device))
        print(f"[coserec] Built ItemCF-IUF + Spatial substitute table in {time.perf_counter() - t0:.2f}s")
        return train_ds

    def _augment_adaptive_view(
        self,
        poi_seq: torch.Tensor,
        cat_seq: torch.Tensor,
        time_feats: torch.Tensor,
        delta_feats: torch.Tensor,
        lat_seq: torch.Tensor,
        lon_seq: torch.Tensor,
        cum_time_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Length-adaptive GPU augmentations: Insert/Substitute/SimCSE for short; +Mask/Crop/Reorder for long."""
        assert self.net is not None
        bsz, seq_len = poi_seq.shape
        device = poi_seq.device

        valid_mask = poi_seq != 0
        valid_len = valid_mask.sum(dim=1)
        pos = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
        is_last = pos == (seq_len - 1)

        # Op codes: 0=SimCSE(dropout-only), 1=Insert, 2=Substitute, 3=Mask, 4=Crop, 5=Reorder
        r_ops = torch.rand(bsz, device=device)
        ops = torch.zeros(bsz, dtype=torch.long, device=device)

        is_len1 = valid_len == 1
        is_short = (valid_len >= 2) & (valid_len <= 3)
        is_long = valid_len >= 4

        # Short valid_len==1: 50% Insert, 50% SimCSE
        ops = torch.where(is_len1 & (r_ops < 0.50), torch.ones_like(ops), ops)

        # Short valid_len in {2,3}: 45% Insert, 30% Substitute, 25% SimCSE
        ops_short = torch.where(
            r_ops < 0.45,
            torch.ones_like(ops),
            torch.where(r_ops < 0.75, torch.full_like(ops, 2), torch.zeros_like(ops)),
        )
        ops = torch.where(is_short, ops_short, ops)

        # Long valid_len >= 4: 20% Insert, 20% Substitute, 20% Mask, 20% Crop, 20% Reorder
        ops_long = torch.where(
            r_ops < 0.20,
            torch.ones_like(ops),
            torch.where(
                r_ops < 0.40,
                torch.full_like(ops, 2),
                torch.where(
                    r_ops < 0.60,
                    torch.full_like(ops, 3),
                    torch.where(r_ops < 0.80, torch.full_like(ops, 4), torch.full_like(ops, 5)),
                ),
            ),
        )
        ops = torch.where(is_long, ops_long, ops)

        # Candidate correlated POI table lookups
        rand_k = torch.randint(0, self.sim_k, (bsz, seq_len), device=device)
        safe_poi = torch.clamp(poi_seq, 0, self.num_pois - 1)
        cand_sub_all = self.net.sim_table[safe_poi, rand_k]

        # 1) Insert correlated POI before last stop (shifts prefix left by 1)
        last_poi = safe_poi[:, -1]
        ins_k = torch.randint(0, self.sim_k, (bsz,), device=device)
        ins_poi = torch.where(last_poi >= 2, self.net.sim_table[last_poi, ins_k], last_poi)
        ins_cat = self.net.poi_cat_table[ins_poi]
        ins_lat = self.net.poi_lat_raw[ins_poi]
        ins_lon = self.net.poi_lon_raw[ins_poi]

        shift_idx = torch.clamp(pos + 1, 0, seq_len - 1)
        p_ins = poi_seq.gather(1, shift_idx)
        c_ins = cat_seq.gather(1, shift_idx)
        t_ins = time_feats.gather(1, shift_idx.unsqueeze(-1).expand(-1, -1, 4))
        d_ins = delta_feats.gather(1, shift_idx.unsqueeze(-1).expand(-1, -1, 2))
        la_ins = lat_seq.gather(1, shift_idx)
        lo_ins = lon_seq.gather(1, shift_idx)
        ct_ins = cum_time_seq.gather(1, shift_idx)

        if seq_len >= 2:
            p_ins[:, -2] = ins_poi
            c_ins[:, -2] = ins_cat
            t_ins[:, -2, :] = time_feats[:, -1, :]
            d_ins[:, -2, :] = 0.0
            la_ins[:, -2] = ins_lat
            lo_ins[:, -2] = ins_lon
            ct_ins[:, -2] = cum_time_seq[:, -1]
        p_ins[:, -1] = poi_seq[:, -1]
        c_ins[:, -1] = cat_seq[:, -1]
        t_ins[:, -1, :] = time_feats[:, -1, :]
        d_ins[:, -1, :] = delta_feats[:, -1, :]
        la_ins[:, -1] = lat_seq[:, -1]
        lo_ins[:, -1] = lon_seq[:, -1]
        ct_ins[:, -1] = cum_time_seq[:, -1]

        # 2) Substitute correlated POI on valid non-last stops
        sub_mask = valid_mask & (~is_last) & (cand_sub_all >= 2) & (
            torch.rand((bsz, seq_len), device=device) < max(0.35, self.mask_ratio)
        )
        p_sub = torch.where(sub_mask, cand_sub_all, poi_seq)
        c_sub = torch.where(sub_mask, self.net.poi_cat_table[cand_sub_all], cat_seq)
        la_sub = torch.where(sub_mask, self.net.poi_lat_raw[cand_sub_all], lat_seq)
        lo_sub = torch.where(sub_mask, self.net.poi_lon_raw[cand_sub_all], lon_seq)

        # 3) Mask view
        m_mask = valid_mask & (~is_last) & (torch.rand((bsz, seq_len), device=device) < self.mask_ratio)
        p_mask = torch.where(m_mask, torch.ones_like(poi_seq), poi_seq)
        c_mask = torch.where(m_mask, torch.ones_like(cat_seq), cat_seq)

        # 4) Crop view
        keep_len = torch.clamp((valid_len.float() * self.crop_ratio).round().long(), min=2)
        max_off = torch.clamp(valid_len - keep_len, min=0)
        off = torch.minimum(
            (torch.rand(bsz, device=device) * (max_off.float() + 1.0)).long(), max_off
        )
        start_base = seq_len - valid_len
        dst_start = seq_len - keep_len.unsqueeze(1)
        crop_keep = pos >= dst_start
        src_idx = torch.clamp(start_base.unsqueeze(1) + off.unsqueeze(1) + (pos - dst_start), 0, seq_len - 1)
        p_crop = torch.where(crop_keep, poi_seq.gather(1, src_idx), torch.zeros_like(poi_seq))
        c_crop = torch.where(crop_keep, cat_seq.gather(1, src_idx), torch.zeros_like(cat_seq))
        t_crop = torch.where(
            crop_keep.unsqueeze(-1),
            time_feats.gather(1, src_idx.unsqueeze(-1).expand(-1, -1, 4)),
            torch.zeros_like(time_feats),
        )
        d_crop = torch.where(
            crop_keep.unsqueeze(-1),
            delta_feats.gather(1, src_idx.unsqueeze(-1).expand(-1, -1, 2)),
            torch.zeros_like(delta_feats),
        )
        la_crop = torch.where(crop_keep, lat_seq.gather(1, src_idx), torch.zeros_like(lat_seq))
        lo_crop = torch.where(crop_keep, lon_seq.gather(1, src_idx), torch.zeros_like(lon_seq))
        ct_crop = torch.where(crop_keep, cum_time_seq.gather(1, src_idx), torch.zeros_like(cum_time_seq))

        # 5) Local reorder view
        pos_f = pos.float()
        jitter = torch.randn((bsz, seq_len), device=device) * max(self.reorder_ratio * 3.0, 0.5)
        keys = torch.where(valid_mask, pos_f + jitter, pos_f - 10000.0)
        perm_idx = torch.argsort(keys, dim=1)
        p_reord = poi_seq.gather(1, perm_idx)
        c_reord = cat_seq.gather(1, perm_idx)
        t_reord = time_feats.gather(1, perm_idx.unsqueeze(-1).expand(-1, -1, 4))
        d_reord = delta_feats.gather(1, perm_idx.unsqueeze(-1).expand(-1, -1, 2))
        la_reord = lat_seq.gather(1, perm_idx)
        lo_reord = lon_seq.gather(1, perm_idx)
        ct_reord = cum_time_seq.gather(1, perm_idx)

        def _sel(op_val: int, t_val: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
            m = (ops == op_val)
            while m.dim() < base.dim():
                m = m.unsqueeze(-1)
            return torch.where(m, t_val, base)

        p_out = _sel(1, p_ins, _sel(2, p_sub, _sel(3, p_mask, _sel(4, p_crop, _sel(5, p_reord, poi_seq)))))
        c_out = _sel(1, c_ins, _sel(2, c_sub, _sel(3, c_mask, _sel(4, c_crop, _sel(5, c_reord, cat_seq)))))
        t_out = _sel(1, t_ins, _sel(4, t_crop, _sel(5, t_reord, time_feats)))
        d_out = _sel(1, d_ins, _sel(4, d_crop, _sel(5, d_reord, delta_feats)))
        la_out = _sel(1, la_ins, _sel(2, la_sub, _sel(4, la_crop, _sel(5, la_reord, lat_seq))))
        lo_out = _sel(1, lo_ins, _sel(2, lo_sub, _sel(4, lo_crop, _sel(5, lo_reord, lon_seq))))
        ct_out = _sel(1, ct_ins, _sel(4, ct_crop, _sel(5, ct_reord, cum_time_seq)))
        return p_out, c_out, t_out, d_out, la_out, lo_out, ct_out

    def _compute_step_loss(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        assert self.net is not None
        poi_seq = batch["poi_seq"].to(self.device, non_blocking=True)
        cat_seq = batch["cat_seq"].to(self.device, non_blocking=True)
        time_feats = batch["time_feats"].to(self.device, non_blocking=True)
        delta_feats = batch["delta_feats"].to(self.device, non_blocking=True)
        lat_seq = batch["lat_seq"].to(self.device, non_blocking=True)
        lon_seq = batch["lon_seq"].to(self.device, non_blocking=True)
        cum_time_seq = batch["cum_time_seq"].to(self.device, non_blocking=True)
        target_time_feats = batch["target_time_feats"].to(self.device, non_blocking=True)
        user_idx = batch["user_idx"].to(self.device, non_blocking=True)
        targets = batch["targets"].to(self.device, non_blocking=True)
        negatives = batch["negatives"].to(self.device, non_blocking=True)

        h_seq = self.net.encode_sequence(
            poi_seq, cat_seq, time_feats, delta_feats, lat_seq, lon_seq, cum_time_seq
        )
        h_out = self.net.apply_user_and_time(
            h_seq, user_idx, target_time_feats, user_dropout_p=self.user_dropout
        )
        rec_loss = self._compute_rec_loss(h_out, targets, negatives)

        v1 = self._augment_adaptive_view(
            poi_seq, cat_seq, time_feats, delta_feats, lat_seq, lon_seq, cum_time_seq
        )
        v2 = self._augment_adaptive_view(
            poi_seq, cat_seq, time_feats, delta_feats, lat_seq, lon_seq, cum_time_seq
        )
        tgt_last = target_time_feats[:, -1, :]
        h1 = self.net.apply_user_and_time(
            self.net.encode_sequence(*v1)[:, -1, :],
            user_idx,
            tgt_last,
            user_dropout_p=self.user_dropout,
        )
        h2 = self.net.apply_user_and_time(
            self.net.encode_sequence(*v2)[:, -1, :],
            user_idx,
            tgt_last,
            user_dropout_p=self.user_dropout,
        )

        z1 = F.normalize(self.net.cl_proj(h1).float(), dim=-1)
        z2 = F.normalize(self.net.cl_proj(h2).float(), dim=-1)
        sim = torch.matmul(z1, z2.T) / max(self.temperature, 1e-4)
        labels = torch.arange(sim.size(0), device=sim.device)
        cl_loss = 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))

        total_loss = rec_loss + self.cl_weight * cl_loss
        return total_loss, {
            "rec_loss": float(rec_loss.detach().item()),
            "cl_loss": float(cl_loss.detach().item()),
        }

    def _checkpoint_payload(self) -> dict[str, Any]:
        payload = super()._checkpoint_payload()
        payload["cl_config"] = {
            "cl_weight": self.cl_weight,
            "temperature": self.temperature,
            "crop_ratio": self.crop_ratio,
            "mask_ratio": self.mask_ratio,
            "reorder_ratio": self.reorder_ratio,
            "sim_k": self.sim_k,
        }
        return payload

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "CoSeRecRecommender":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        cl_cfg = ckpt.get("cl_config", {})
        obj = cls(**cl_cfg, **cfg, device=device)
        obj.num_users = int(ckpt["num_users"])
        obj.num_pois = int(ckpt["num_pois"])
        obj.num_cats = int(ckpt["num_cats"])
        obj.poi_indices = np.asarray(ckpt["poi_indices"], dtype=np.int64)
        obj.train_history = ckpt.get("train_history", [])
        obj.peak_vram_mb = float(ckpt.get("peak_vram_mb", 0.0))
        obj.total_train_time_s = float(ckpt.get("total_train_time_s", 0.0))
        obj.net = obj._build_network(obj.num_users, obj.num_pois, obj.num_cats)
        obj.net.load_state_dict({k: v.to(obj.device) for k, v in ckpt["state_dict"].items()})
        obj.net.eval()
        return obj
