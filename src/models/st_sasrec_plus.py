"""Spatio-Temporal SASRec+ with TiSASRec/STAN pairwise bias, LSTUR user fusion, ROTAN time rotation, Content-Gate, Geo-hard negatives, gBCE, and LoTNext LA."""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.dataset import NextPOIDataset, build_eval_queries
from src.evaluation.metrics import compute_ranking_metrics
from src.models.base import BaseRecommender
from src.utils.geo import build_ball_tree
from src.utils.io import ensure_dir
from src.utils.seed import set_seed


class SpatioTemporalAttentionBlock(nn.Module):
    """Causal self-attention with TiSASRec/STAN pairwise spatial & temporal interval biases."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float, num_buckets: int = 16) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.num_buckets = num_buckets

        self.norm1 = nn.LayerNorm(embed_dim)
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        self.spatial_bias_emb = nn.Embedding(num_buckets, num_heads)
        self.time_bias_emb = nn.Embedding(num_buckets, num_heads)

        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        dist_buckets: torch.Tensor,
        time_buckets: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv_proj(h).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, L, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        st_bias = (self.spatial_bias_emb(dist_buckets) + self.time_bias_emb(time_buckets)).permute(
            0, 3, 1, 2
        )
        scores = scores + st_bias

        causal_ok = torch.tril(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool)
        ).unsqueeze(0).unsqueeze(0)
        key_ok = valid_mask.unsqueeze(1).unsqueeze(2)
        diag_eye = torch.eye(seq_len, device=x.device, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
        attn_ok = (causal_ok & key_ok) | diag_eye

        scores = scores.masked_fill(~attn_ok, -1e4)
        attn_weights = F.softmax(scores.float(), dim=-1).to(q.dtype)
        attn_weights = self.attn_drop(attn_weights)

        context = torch.matmul(attn_weights, v)
        context = context.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + self.resid_drop(self.out_proj(context))
        x = x + self.ffn(self.norm2(x))
        return x * valid_mask.unsqueeze(-1).to(x.dtype)


class STSASRecPlusNet(nn.Module):
    """Unified Spatio-Temporal Next-POI encoder with Content Gate, LSTUR, and ROTAN."""

    def __init__(
        self,
        num_users: int,
        num_pois: int,
        num_cats: int,
        max_seq_len: int = 50,
        embed_dim: int = 64,
        num_heads: int = 2,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_users = int(num_users)
        self.num_pois = int(num_pois)
        self.num_cats = int(num_cats)
        self.max_seq_len = int(max_seq_len)
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.num_layers = int(num_layers)
        self.dropout_p = float(dropout)

        # Item embeddings + lightweight Content Gate inductive metadata tower
        self.poi_id_emb = nn.Embedding(self.num_pois, self.embed_dim, padding_idx=0)
        self.cat_emb = nn.Embedding(self.num_cats, self.embed_dim, padding_idx=0)
        self.coord_proj = nn.Linear(2, self.embed_dim)
        self.meta_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.gate_proj = nn.Linear(2 * self.embed_dim, self.embed_dim)

        # Sequence positional & step context encoders
        self.pos_emb = nn.Embedding(self.max_seq_len, self.embed_dim)
        self.time_proj = nn.Linear(4, self.embed_dim)
        self.delta_proj = nn.Linear(2, self.embed_dim)
        self.emb_drop = nn.Dropout(self.dropout_p)
        self.emb_norm = nn.LayerNorm(self.embed_dim)

        self.blocks = nn.ModuleList(
            [
                SpatioTemporalAttentionBlock(self.embed_dim, self.num_heads, self.dropout_p)
                for _ in range(self.num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(self.embed_dim)

        # LSTUR long-term user fusion
        self.user_emb = nn.Embedding(self.num_users, self.embed_dim, padding_idx=0)
        self.user_gate = nn.Linear(2 * self.embed_dim, self.embed_dim)
        self.user_fuse_norm = nn.LayerNorm(self.embed_dim)

        # ROTAN target-time pairwise rotation
        self.time_rot_mlp = nn.Sequential(
            nn.Linear(4, self.embed_dim),
            nn.GELU(),
            nn.Linear(self.embed_dim, self.embed_dim // 2),
        )

        # Registered metadata lookup buffers (populated before training)
        self.register_buffer("poi_cat_table", torch.zeros(self.num_pois, dtype=torch.long))
        self.register_buffer("poi_coord_norm", torch.zeros(self.num_pois, 2, dtype=torch.float32))
        self.register_buffer("poi_log_prior", torch.zeros(self.num_pois, dtype=torch.float32))
        self.register_buffer("geo_neighbors", torch.zeros(self.num_pois, 32, dtype=torch.long))
        self.register_buffer("coord_stats", torch.tensor([40.75, 0.05, -73.98, 0.05], dtype=torch.float32))

        self._init_weights()

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                if mod.padding_idx is not None:
                    with torch.no_grad():
                        mod.weight[mod.padding_idx].zero_()
            elif isinstance(mod, nn.Linear):
                nn.init.xavier_uniform_(mod.weight)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
        nn.init.normal_(self.meta_proj.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.gate_proj.bias, -1.5)
        nn.init.constant_(self.user_gate.bias, -1.5)
        nn.init.zeros_(self.time_rot_mlp[-1].weight)
        nn.init.zeros_(self.time_rot_mlp[-1].bias)
        for blk in self.blocks:
            nn.init.zeros_(blk.spatial_bias_emb.weight)
            nn.init.zeros_(blk.time_bias_emb.weight)

    def set_poi_metadata(
        self,
        poi_cats: np.ndarray,
        poi_coords: np.ndarray,
        poi_log_prior: np.ndarray,
        geo_neighbors: np.ndarray | None = None,
    ) -> None:
        lats = poi_coords[2:, 0]
        lons = poi_coords[2:, 1]
        lat_mean = float(lats.mean())
        lat_std = max(float(lats.std()), 1e-4)
        lon_mean = float(lons.mean())
        lon_std = max(float(lons.std()), 1e-4)

        coords_norm = np.zeros((self.num_pois, 2), dtype=np.float32)
        coords_norm[2:, 0] = ((poi_coords[2:, 0] - lat_mean) / lat_std).astype(np.float32)
        coords_norm[2:, 1] = ((poi_coords[2:, 1] - lon_mean) / lon_std).astype(np.float32)

        self.poi_cat_table.copy_(torch.from_numpy(poi_cats.astype(np.int64)))
        self.poi_coord_norm.copy_(torch.from_numpy(coords_norm))
        self.poi_log_prior.copy_(torch.from_numpy(poi_log_prior.astype(np.float32)))
        if geo_neighbors is not None:
            k_cols = min(geo_neighbors.shape[1], self.geo_neighbors.size(1))
            self.geo_neighbors[:, :k_cols].copy_(
                torch.from_numpy(geo_neighbors[:, :k_cols].astype(np.int64))
            )
        self.coord_stats.copy_(
            torch.tensor([lat_mean, lat_std, lon_mean, lon_std], dtype=torch.float32)
        )

    def _encode_meta(self, cat_ids: torch.Tensor, coords_norm: torch.Tensor) -> torch.Tensor:
        c_e = self.cat_emb(cat_ids)
        xy_e = self.coord_proj(coords_norm)
        return self.meta_proj(F.gelu(c_e + xy_e))

    def get_item_embeddings(self, poi_ids: torch.Tensor) -> torch.Tensor:
        """Compute residual Content-Gated item embeddings preserving ID sharpness for warm POIs."""
        cat_ids = self.poi_cat_table[poi_ids]
        coords = self.poi_coord_norm[poi_ids]
        meta_e = self._encode_meta(cat_ids, coords)
        id_e = self.poi_id_emb(poi_ids)
        gate = torch.sigmoid(self.gate_proj(torch.cat([id_e, meta_e], dim=-1)))
        is_warm = (poi_ids >= 2).unsqueeze(-1).to(meta_e.dtype)
        blended = is_warm * (id_e + gate * meta_e) + (1.0 - is_warm) * meta_e
        non_pad = (poi_ids != 0).unsqueeze(-1).to(meta_e.dtype)
        return blended * non_pad

    def encode_sequence_items(
        self,
        poi_seq: torch.Tensor,
        cat_seq: torch.Tensor,
        lat_seq: torch.Tensor,
        lon_seq: torch.Tensor,
    ) -> torch.Tensor:
        """Encode input sequence stops inductively using sequence coords & categories."""
        lat_mean, lat_std, lon_mean, lon_std = self.coord_stats.unbind()
        coords_norm = torch.stack(
            [(lat_seq - lat_mean) / lat_std, (lon_seq - lon_mean) / lon_std], dim=-1
        )
        meta_e = self._encode_meta(cat_seq, coords_norm)
        id_e = self.poi_id_emb(poi_seq)
        gate = torch.sigmoid(self.gate_proj(torch.cat([id_e, meta_e], dim=-1)))
        is_warm = (poi_seq >= 2).unsqueeze(-1).to(meta_e.dtype)
        blended = is_warm * (id_e + gate * meta_e) + (1.0 - is_warm) * meta_e
        non_pad = (poi_seq != 0).unsqueeze(-1).to(meta_e.dtype)
        return blended * non_pad

    def encode_metadata_items(self, cat_indices: torch.Tensor, coords_deg: torch.Tensor) -> torch.Tensor:
        """Inductively encode unseen cold-start POIs purely from category & coordinates."""
        lat_mean, lat_std, lon_mean, lon_std = self.coord_stats.unbind()
        coords_norm = torch.stack(
            [(coords_deg[:, 0] - lat_mean) / lat_std, (coords_deg[:, 1] - lon_mean) / lon_std],
            dim=-1,
        )
        return self._encode_meta(cat_indices, coords_norm)

    def _compute_st_buckets(
        self, lat_seq: torch.Tensor, lon_seq: torch.Tensor, cum_time_seq: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dlat_km = 111.0 * (lat_seq.unsqueeze(-1) - lat_seq.unsqueeze(-2))
        dlon_km = 84.3 * (lon_seq.unsqueeze(-1) - lon_seq.unsqueeze(-2))
        d_km = torch.sqrt(dlat_km * dlat_km + dlon_km * dlon_km + 1e-6)
        dist_buckets = torch.clamp((torch.log1p(d_km) * 4.0).long(), 0, 15)

        dt_min = torch.abs(cum_time_seq.unsqueeze(-1) - cum_time_seq.unsqueeze(-2))
        time_buckets = torch.clamp((torch.log1p(dt_min) * 2.0).long(), 0, 15)
        return dist_buckets, time_buckets

    def apply_user_and_time(
        self,
        h_seq: torch.Tensor,
        user_idx: torch.Tensor,
        target_time_feats: torch.Tensor,
        user_dropout_p: float = 0.0,
    ) -> torch.Tensor:
        """Apply LSTUR long-term user gating and ROTAN target-time 2D rotation."""
        if self.training and user_dropout_p > 0.0:
            drop_mask = torch.rand(user_idx.shape, device=user_idx.device) < user_dropout_p
            u_in = torch.where(drop_mask, torch.ones_like(user_idx), user_idx)
        else:
            u_in = user_idx
        u_vec = self.user_emb(u_in)
        if h_seq.dim() == 3:
            u_exp = u_vec.unsqueeze(1).expand(-1, h_seq.size(1), -1)
        else:
            u_exp = u_vec

        u_gate = torch.sigmoid(self.user_gate(torch.cat([h_seq, u_exp], dim=-1)))
        u_mask = (u_in >= 2).unsqueeze(-1).to(h_seq.dtype)
        if h_seq.dim() == 3:
            u_mask = u_mask.unsqueeze(1)
        h_fused = self.user_fuse_norm(h_seq + u_mask * u_gate * u_exp)

        theta = torch.tanh(self.time_rot_mlp(target_time_feats)) * math.pi
        cos_t = torch.cos(theta)
        sin_t = torch.sin(theta)
        h_even = h_fused[..., 0::2]
        h_odd = h_fused[..., 1::2]
        rot_even = h_even * cos_t - h_odd * sin_t
        rot_odd = h_even * sin_t + h_odd * cos_t
        return torch.stack([rot_even, rot_odd], dim=-1).flatten(-2)

    def encode_sequence(
        self,
        poi_seq: torch.Tensor,
        cat_seq: torch.Tensor,
        time_feats: torch.Tensor,
        delta_feats: torch.Tensor,
        lat_seq: torch.Tensor,
        lon_seq: torch.Tensor,
        cum_time_seq: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len = poi_seq.shape
        valid_mask = poi_seq != 0
        positions = torch.arange(seq_len, device=poi_seq.device).unsqueeze(0).expand(bsz, -1)

        item_e = self.encode_sequence_items(poi_seq, cat_seq, lat_seq, lon_seq)
        x = (
            item_e
            + self.pos_emb(positions)
            + 0.35 * self.cat_emb(cat_seq)
            + 0.25 * self.time_proj(time_feats)
            + 0.25 * self.delta_proj(delta_feats)
        )
        x = self.emb_norm(self.emb_drop(x)) * valid_mask.unsqueeze(-1).to(x.dtype)

        dist_buckets, time_buckets = self._compute_st_buckets(lat_seq, lon_seq, cum_time_seq)
        for blk in self.blocks:
            x = blk(x, valid_mask, dist_buckets, time_buckets)
        return self.final_norm(x) * valid_mask.unsqueeze(-1).to(x.dtype)

    def encode_query(
        self,
        poi_seq: torch.Tensor,
        cat_seq: torch.Tensor,
        time_feats: torch.Tensor,
        delta_feats: torch.Tensor,
        lat_seq: torch.Tensor,
        lon_seq: torch.Tensor,
        cum_time_seq: torch.Tensor,
        user_idx: torch.Tensor,
        target_time_feats: torch.Tensor,
    ) -> torch.Tensor:
        h_last = self.encode_sequence(
            poi_seq, cat_seq, time_feats, delta_feats, lat_seq, lon_seq, cum_time_seq
        )[:, -1, :]
        return self.apply_user_and_time(h_last, user_idx, target_time_feats, user_dropout_p=0.0)

    def compute_all_item_embeddings(self) -> torch.Tensor:
        all_ids = torch.arange(self.num_pois, device=self.poi_id_emb.weight.device, dtype=torch.long)
        chunks: list[torch.Tensor] = []
        for s in range(0, self.num_pois, 4096):
            chunks.append(self.get_item_embeddings(all_ids[s : s + 4096]))
        return torch.cat(chunks, dim=0)


class STSASRecPlusRecommender(BaseRecommender):
    """Unified Spatio-Temporal Sequential recommender trained with Geo-Hard Negatives + gBCE + LA."""

    name = "st_sasrec_plus"

    def __init__(
        self,
        max_seq_len: int = 50,
        embed_dim: int = 64,
        num_heads: int = 2,
        num_layers: int = 2,
        dropout: float = 0.2,
        num_negatives: int = 64,
        geo_hard_ratio: float = 0.15,
        geo_pool_k: int = 32,
        gbce_t: float = 0.0,
        la_tau: float = 0.10,
        user_dropout: float = 0.2,
        device: str = "cuda",
        use_amp: bool = True,
        batch_size: int = 256,
        grad_accum_steps: int = 1,
        epochs: int = 15,
        lr: float = 1.5e-3,
        weight_decay: float = 1e-4,
        patience: int = 4,
        seed: int = 42,
    ) -> None:
        self.max_seq_len = int(max_seq_len)
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.num_negatives = int(num_negatives)
        self.geo_hard_ratio = float(geo_hard_ratio)
        self.geo_pool_k = int(geo_pool_k)
        self.gbce_t = float(gbce_t)
        self.la_tau = float(la_tau)
        self.user_dropout = float(user_dropout)
        self.use_amp = bool(use_amp)
        self.batch_size = int(batch_size)
        self.grad_accum_steps = int(grad_accum_steps)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.patience = int(patience)
        self.seed = int(seed)

        if device == "cuda" and not torch.cuda.is_available():
            self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        self.net: STSASRecPlusNet | None = None
        self.poi_indices: np.ndarray | None = None
        self.num_users: int = 0
        self.num_pois: int = 0
        self.num_cats: int = 0
        self._cached_item_matrix: np.ndarray | None = None
        self.train_history: list[dict[str, float]] = []
        self.peak_vram_mb: float = 0.0
        self.total_train_time_s: float = 0.0

    def _build_network(self, num_users: int, num_pois: int, num_cats: int) -> STSASRecPlusNet:
        return STSASRecPlusNet(
            num_users=num_users,
            num_pois=num_pois,
            num_cats=num_cats,
            max_seq_len=self.max_seq_len,
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            num_layers=self.num_layers,
            dropout=self.dropout,
        ).to(self.device)

    @staticmethod
    def _build_geo_neighbors(coords_norm_padded: np.ndarray, k: int, ball_tree: Any) -> np.ndarray:
        """Build (num_pois, k) array of nearest neighbor poi_idx for geography-aware negatives."""
        num_pois = len(coords_norm_padded)
        geo_nbrs = np.zeros((num_pois, k), dtype=np.int64)
        if ball_tree is None:
            ball_tree = build_ball_tree(coords_norm_padded[2:])
        rads = np.radians(coords_norm_padded[2:])
        _, ind = ball_tree.query(rads, k=min(k + 1, len(rads)))
        # ind values are 0-based positions into poi_metadata -> add 2 for poi_idx.
        nbr_pois = ind[:, 1 : k + 1] + 2
        geo_nbrs[2:, : nbr_pois.shape[1]] = nbr_pois
        return geo_nbrs

    def _compute_rec_loss(
        self,
        h_out: torch.Tensor,
        targets: torch.Tensor,
        negatives: torch.Tensor,
    ) -> torch.Tensor:
        assert self.net is not None
        valid_mask = targets >= 2
        if not valid_mask.any():
            return h_out.sum() * 0.0

        h_flat = h_out[valid_mask].float()
        pos_ids = targets[valid_mask]
        neg_ids = negatives[valid_mask].clone()

        # Vectorized GPU replacement of 15% uniform negatives with local Geo-Hard negatives.
        if self.geo_hard_ratio > 0.0 and self.net.geo_neighbors.size(1) > 0:
            n_hard = min(
                neg_ids.size(1),
                max(1, int(round(neg_ids.size(1) * self.geo_hard_ratio))),
            )
            rand_cols = torch.randint(
                0,
                self.net.geo_neighbors.size(1),
                (pos_ids.size(0), n_hard),
                device=neg_ids.device,
            )
            hard_ids = self.net.geo_neighbors[pos_ids.unsqueeze(1), rand_cols]
            valid_hard = (hard_ids >= 2) & (hard_ids != pos_ids.unsqueeze(1))
            neg_ids[:, :n_hard] = torch.where(valid_hard, hard_ids, neg_ids[:, :n_hard])

        pos_emb = self.net.get_item_embeddings(pos_ids).float()
        uniq_neg, inv_idx = torch.unique(neg_ids.reshape(-1), return_inverse=True)
        uniq_neg_emb = self.net.get_item_embeddings(uniq_neg).float()
        neg_emb = uniq_neg_emb[inv_idx].view(neg_ids.size(0), neg_ids.size(1), -1)

        pos_logits = (h_flat * pos_emb).sum(dim=-1)
        neg_logits = torch.bmm(neg_emb, h_flat.unsqueeze(-1)).squeeze(-1)

        if self.la_tau > 0.0:
            pos_logits = pos_logits - self.la_tau * self.net.poi_log_prior[pos_ids]
            neg_logits = neg_logits - self.la_tau * self.net.poi_log_prior[neg_ids]

        logits = torch.cat([pos_logits.unsqueeze(-1), neg_logits], dim=-1)
        labels = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
        return F.cross_entropy(logits, labels)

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
        loss = self._compute_rec_loss(h_out, targets, negatives)
        return loss, {"rec_loss": float(loss.detach().item())}

    def _prepare_dataset(self, train_data: dict[str, Any]) -> NextPOIDataset:
        assert self.net is not None
        poi_meta = train_data["poi_metadata"]
        poi_cats = np.zeros(self.num_pois, dtype=np.int64)
        poi_coords = np.zeros((self.num_pois, 2), dtype=np.float64)
        poi_log_prior = np.zeros(self.num_pois, dtype=np.float32)

        idx_arr = poi_meta["poi_idx"].to_numpy(dtype=np.int64)
        poi_cats[idx_arr] = poi_meta["cat_idx"].to_numpy(dtype=np.int64)
        poi_coords[idx_arr] = poi_meta[["lat", "lon"]].to_numpy(dtype=np.float64)
        raw_pop = poi_meta["train_popularity"].to_numpy(dtype=np.float64)
        log_pop = np.log1p(raw_pop)
        max_log = max(float(log_pop.max()), 1e-12)
        poi_log_prior[idx_arr] = (log_pop / max_log).astype(np.float32)

        geo_neighbors = self._build_geo_neighbors(
            poi_coords, k=self.geo_pool_k, ball_tree=train_data.get("ball_tree")
        )
        self.net.set_poi_metadata(poi_cats, poi_coords, poi_log_prior, geo_neighbors=geo_neighbors)
        return NextPOIDataset(
            sequences_path=train_data["train_sequences_path"],
            num_pois=self.num_pois,
            max_seq_len=self.max_seq_len,
            num_negatives=self.num_negatives,
            mode="train",
            seed=self.seed,
            geo_neighbors=None,
            geo_hard_ratio=0.0,
        )

    def fit(self, train_data: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        set_seed(self.seed)
        self.num_users = int(train_data["num_users"])
        self.num_pois = int(train_data["num_pois"])
        self.num_cats = int(train_data["num_cats"])
        self.poi_indices = train_data["poi_metadata"]["poi_idx"].to_numpy(dtype=np.int64)

        val_queries = build_eval_queries(train_data["val_sequences"])
        val_targets = np.array([q["target_poi_idx"] for q in val_queries], dtype=np.int64)

        self.net = self._build_network(self.num_users, self.num_pois, self.num_cats)
        train_ds = self._prepare_dataset(train_data)
        train_loader = DataLoader(
            train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=(self.device.type == "cuda"),
            drop_last=False,
        )

        optimizer = torch.optim.AdamW(
            self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(self.epochs, 1), eta_min=self.lr * 0.1
        )
        amp_enabled = self.use_amp and self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

        best_ndcg = -1.0
        best_state: dict[str, torch.Tensor] | None = None
        no_improve = 0
        self.train_history = []
        self.peak_vram_mb = 0.0
        t0 = time.perf_counter()

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        for epoch in range(1, self.epochs + 1):
            ep_t0 = time.perf_counter()
            self.net.train()
            self._cached_item_matrix = None
            optimizer.zero_grad(set_to_none=True)

            total_loss = 0.0
            steps = 0
            num_batches = len(train_loader)
            for step_idx, batch in enumerate(train_loader):
                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    loss, _ = self._compute_step_loss(batch)
                    scaled_loss = loss / self.grad_accum_steps

                scaler.scale(scaled_loss).backward()
                is_boundary = ((step_idx + 1) % self.grad_accum_steps == 0) or (
                    step_idx + 1 == num_batches
                )
                if is_boundary:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)

                total_loss += float(loss.detach().item())
                steps += 1

            scheduler.step()
            self.net.eval()
            self._cached_item_matrix = None
            val_preds, _ = self.predict_topk(val_queries, k=10)
            val_metrics = compute_ranking_metrics(val_preds, val_targets, len(self.poi_indices))
            val_ndcg = float(val_metrics["NDCG@10"])
            val_r10 = float(val_metrics["Recall@10"])
            ep_s = time.perf_counter() - ep_t0

            if self.device.type == "cuda":
                vram_mb = torch.cuda.max_memory_allocated(self.device) / (1024.0 ** 2)
                self.peak_vram_mb = max(self.peak_vram_mb, float(vram_mb))

            self.train_history.append(
                {
                    "epoch": float(epoch),
                    "loss": round(total_loss / max(steps, 1), 5),
                    "val_NDCG@10": round(val_ndcg, 6),
                    "val_Recall@10": round(val_r10, 6),
                    "epoch_s": round(ep_s, 2),
                }
            )
            print(
                f"[{self.name}] epoch {epoch:02d}/{self.epochs:02d} | "
                f"loss={total_loss / max(steps, 1):.4f} | "
                f"val_NDCG@10={val_ndcg:.4f} | val_R@10={val_r10:.4f} | {ep_s:.1f}s"
            )

            if val_ndcg > best_ndcg:
                best_ndcg = val_ndcg
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in self.net.state_dict().items()})
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    break

        if best_state is not None:
            self.net.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        self.net.eval()
        self._cached_item_matrix = None

        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        self.total_train_time_s = round(time.perf_counter() - t0, 2)
        return {
            "model": self.name,
            "best_val_NDCG@10": round(best_ndcg, 6),
            "epochs_ran": len(self.train_history),
            "peak_vram_mb": round(self.peak_vram_mb, 2),
            "train_time_s": self.total_train_time_s,
        }

    def _get_item_matrix(self) -> np.ndarray:
        assert self.net is not None
        if self._cached_item_matrix is None:
            self.net.eval()
            with torch.no_grad():
                mat = self.net.compute_all_item_embeddings().float().cpu().numpy()
            self._cached_item_matrix = mat.astype(np.float32)
        return self._cached_item_matrix

    def _pack_queries(self, queries: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        bsz = len(queries)
        L = self.max_seq_len
        poi_pad = np.zeros((bsz, L), dtype=np.int64)
        cat_pad = np.zeros((bsz, L), dtype=np.int64)
        time_pad = np.zeros((bsz, L, 4), dtype=np.float32)
        delta_pad = np.zeros((bsz, L, 2), dtype=np.float32)
        lat_pad = np.zeros((bsz, L), dtype=np.float32)
        lon_pad = np.zeros((bsz, L), dtype=np.float32)
        cum_t_pad = np.zeros((bsz, L), dtype=np.float32)
        user_arr = np.ones(bsz, dtype=np.int64)
        tgt_time_arr = np.zeros((bsz, 4), dtype=np.float32)

        for i, q in enumerate(queries):
            p_seq = q.get("poi_seq", [])
            c_seq = q.get("cat_seq", [])
            user_arr[i] = int(q.get("user_idx", 1))
            tgt_time_arr[i, 0] = float(q.get("target_hour_sin", q.get("hour_sin", 0.0)))
            tgt_time_arr[i, 1] = float(q.get("target_hour_cos", q.get("hour_cos", 1.0)))
            tgt_time_arr[i, 2] = float(q.get("target_dow_sin", q.get("dow_sin", 0.0)))
            tgt_time_arr[i, 3] = float(q.get("target_dow_cos", q.get("dow_cos", 1.0)))

            if not p_seq:
                poi_pad[i, -1] = 1
                cat_pad[i, -1] = 1
                time_pad[i, -1, 0] = float(q.get("hour_sin", 0.0))
                time_pad[i, -1, 1] = float(q.get("hour_cos", 1.0))
                time_pad[i, -1, 2] = float(q.get("dow_sin", 0.0))
                time_pad[i, -1, 3] = float(q.get("dow_cos", 1.0))
                lat_pad[i, -1] = float(q.get("last_lat", 40.7580))
                lon_pad[i, -1] = float(q.get("last_lon", -73.9855))
                continue

            p_arr = np.asarray(p_seq[-L:], dtype=np.int64)
            used = len(p_arr)
            off = L - used
            poi_pad[i, off:] = p_arr
            if len(c_seq) >= used:
                cat_pad[i, off:] = np.asarray(c_seq[-used:], dtype=np.int64)
            else:
                cat_pad[i, off:] = 1

            lat_src = q.get("lat_seq")
            lon_src = q.get("lon_seq")
            if lat_src is not None and lon_src is not None and len(lat_src) >= used:
                lat_pad[i, off:] = np.asarray(lat_src[-used:], dtype=np.float32)
                lon_pad[i, off:] = np.asarray(lon_src[-used:], dtype=np.float32)
            else:
                lat_pad[i, off:] = float(q.get("last_lat", 40.7580))
                lon_pad[i, off:] = float(q.get("last_lon", -73.9855))

            h_sin = q.get("hour_sin_seq")
            h_cos = q.get("hour_cos_seq")
            d_sin = q.get("dow_sin_seq")
            d_cos = q.get("dow_cos_seq")
            if h_sin is not None and len(h_sin) >= used:
                time_pad[i, off:, 0] = np.asarray(h_sin[-used:], dtype=np.float32)
                time_pad[i, off:, 1] = np.asarray(h_cos[-used:], dtype=np.float32)
                time_pad[i, off:, 2] = np.asarray(d_sin[-used:], dtype=np.float32)
                time_pad[i, off:, 3] = np.asarray(d_cos[-used:], dtype=np.float32)
            else:
                time_pad[i, off:, 0] = float(q.get("hour_sin", 0.0))
                time_pad[i, off:, 1] = float(q.get("hour_cos", 1.0))
                time_pad[i, off:, 2] = float(q.get("dow_sin", 0.0))
                time_pad[i, off:, 3] = float(q.get("dow_cos", 1.0))

            dd = q.get("delta_dist_seq")
            dt = q.get("delta_time_seq")
            if dd is not None and dt is not None and len(dd) >= used:
                delta_pad[i, off:, 0] = np.log1p(np.maximum(0.0, np.asarray(dd[-used:], dtype=np.float32)))
                dt_arr = np.maximum(0.0, np.asarray(dt[-used:], dtype=np.float32))
                delta_pad[i, off:, 1] = np.log1p(dt_arr)
                dt_copy = dt_arr.copy()
                dt_copy[0] = 0.0
                cum_t_pad[i, off:] = np.cumsum(dt_copy, dtype=np.float32)

        return {
            "poi_seq": torch.from_numpy(poi_pad).to(self.device),
            "cat_seq": torch.from_numpy(cat_pad).to(self.device),
            "time_feats": torch.from_numpy(time_pad).to(self.device),
            "delta_feats": torch.from_numpy(delta_pad).to(self.device),
            "lat_seq": torch.from_numpy(lat_pad).to(self.device),
            "lon_seq": torch.from_numpy(lon_pad).to(self.device),
            "cum_time_seq": torch.from_numpy(cum_t_pad).to(self.device),
            "user_idx": torch.from_numpy(user_arr).to(self.device),
            "target_time_feats": torch.from_numpy(tgt_time_arr).to(self.device),
        }

    @torch.no_grad()
    def encode_queries_batch(self, queries: list[dict[str, Any]], batch_size: int = 256) -> np.ndarray:
        assert self.net is not None
        self.net.eval()
        vecs: list[np.ndarray] = []
        for s in range(0, len(queries), batch_size):
            packed = self._pack_queries(queries[s : s + batch_size])
            q_vec = self.net.encode_query(**packed).float().cpu().numpy()
            vecs.append(q_vec)
        return np.vstack(vecs).astype(np.float32) if vecs else np.zeros((0, self.embed_dim), dtype=np.float32)

    @torch.no_grad()
    def encode_cold_items(self, cat_indices: np.ndarray, coords_deg: np.ndarray) -> np.ndarray:
        """Inductively embed unseen cold-start POIs using metadata tower only."""
        assert self.net is not None
        self.net.eval()
        c_t = torch.from_numpy(cat_indices.astype(np.int64)).to(self.device)
        xy_t = torch.from_numpy(coords_deg.astype(np.float32)).to(self.device)
        return self.net.encode_metadata_items(c_t, xy_t).float().cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def score_candidates(
        self, query: dict[str, Any], candidate_poi_indices: np.ndarray
    ) -> np.ndarray:
        assert self.net is not None
        self.net.eval()
        cand = np.asarray(candidate_poi_indices, dtype=np.int64)
        packed = self._pack_queries([query])
        q_vec = self.net.encode_query(**packed)[0].float().cpu().numpy().astype(np.float32)
        item_mat = self._get_item_matrix()
        return (item_mat[cand] @ q_vec).astype(np.float32)

    @torch.no_grad()
    def predict_topk(
        self, queries: list[dict[str, Any]], k: int = 10, batch_size: int = 256
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self.net is not None and self.poi_indices is not None
        item_mat = self._get_item_matrix()[2:]
        q_vecs = self.encode_queries_batch(queries, batch_size=batch_size)

        n = len(queries)
        out_idx = np.zeros((n, k), dtype=np.int64)
        out_scores = np.zeros((n, k), dtype=np.float32)

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            scores = q_vecs[start:end] @ item_mat.T
            top_rel = np.argpartition(-scores, k - 1, axis=1)[:, :k]
            row_idx = np.arange(end - start)[:, None]
            top_scores = scores[row_idx, top_rel]
            order = np.argsort(-top_scores, axis=1)
            sorted_rel = top_rel[row_idx, order]
            out_idx[start:end] = self.poi_indices[sorted_rel]
            out_scores[start:end] = scores[row_idx, sorted_rel]

        return out_idx, out_scores

    def _checkpoint_payload(self) -> dict[str, Any]:
        assert self.net is not None
        return {
            "config": {
                "max_seq_len": self.max_seq_len,
                "embed_dim": self.embed_dim,
                "num_heads": self.num_heads,
                "num_layers": self.num_layers,
                "dropout": self.dropout,
                "num_negatives": self.num_negatives,
                "geo_hard_ratio": self.geo_hard_ratio,
                "geo_pool_k": self.geo_pool_k,
                "gbce_t": self.gbce_t,
                "la_tau": self.la_tau,
                "user_dropout": self.user_dropout,
                "seed": self.seed,
            },
            "num_users": self.num_users,
            "num_pois": self.num_pois,
            "num_cats": self.num_cats,
            "poi_indices": self.poi_indices,
            "state_dict": {k: v.detach().cpu() for k, v in self.net.state_dict().items()},
            "train_history": self.train_history,
            "peak_vram_mb": self.peak_vram_mb,
            "total_train_time_s": self.total_train_time_s,
        }

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        ensure_dir(out_path.parent)
        torch.save(self._checkpoint_payload(), out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "STSASRecPlusRecommender":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls(**ckpt["config"], device=device)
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
