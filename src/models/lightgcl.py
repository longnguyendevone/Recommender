"""SVD-Augmented Light Graph Contrastive Learning recommender (LightGCL, Ch. 3.2.5 & 10.5.2)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

from src.data.dataset import build_eval_queries
from src.evaluation.metrics import compute_ranking_metrics
from src.models.base import BaseRecommender
from src.utils.io import ensure_dir
from src.utils.seed import set_seed


def _scipy_csr_to_torch_coo(mat: csr_matrix, device: torch.device) -> torch.Tensor:
    coo = mat.tocoo()
    indices = np.vstack([coo.row, coo.col]).astype(np.int64)
    values = coo.data.astype(np.float32)
    t = torch.sparse_coo_tensor(
        torch.from_numpy(indices),
        torch.from_numpy(values),
        size=coo.shape,
    )
    return t.coalesce().to(device)


class LightGCLNet(nn.Module):
    """2-layer LightGCN + Truncated-SVD global graph view for contrastive CF."""

    def __init__(
        self,
        num_users: int,
        num_pois: int,
        embed_dim: int = 64,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.num_users = int(num_users)
        self.num_pois = int(num_pois)
        self.embed_dim = int(embed_dim)
        self.num_layers = int(num_layers)

        self.user_emb = nn.Embedding(self.num_users, self.embed_dim)
        self.poi_emb = nn.Embedding(self.num_pois, self.embed_dim)
        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.poi_emb.weight)
        with torch.no_grad():
            self.user_emb.weight[:2].zero_()
            self.poi_emb.weight[:2].zero_()

    def propagate(
        self,
        a_norm: torch.Tensor,
        a_norm_t: torch.Tensor,
        u_svd: torch.Tensor,
        v_svd: torch.Tensor,
        dropout_p: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute main LightGCN embeddings (E_u, E_i) and SVD global view (G_u, G_i)."""
        e_u = self.user_emb.weight
        e_i = self.poi_emb.weight

        e_u_layers = [e_u]
        e_i_layers = [e_i]
        g_u_layers = []
        g_i_layers = []

        cur_u, cur_i = e_u, e_i
        for _ in range(self.num_layers):
            if self.training and dropout_p > 0.0:
                cur_u_in = F.dropout(cur_u, p=dropout_p, training=True)
                cur_i_in = F.dropout(cur_i, p=dropout_p, training=True)
            else:
                cur_u_in = cur_u
                cur_i_in = cur_i

            next_u = torch.sparse.mm(a_norm, cur_i_in)
            next_i = torch.sparse.mm(a_norm_t, cur_u_in)

            g_u = torch.matmul(u_svd, torch.matmul(v_svd.T, cur_i_in))
            g_i = torch.matmul(v_svd, torch.matmul(u_svd.T, cur_u_in))

            e_u_layers.append(next_u)
            e_i_layers.append(next_i)
            g_u_layers.append(g_u)
            g_i_layers.append(g_i)
            cur_u, cur_i = next_u, next_i

        final_eu = torch.stack(e_u_layers, dim=0).mean(dim=0)
        final_ei = torch.stack(e_i_layers, dim=0).mean(dim=0)
        final_gu = torch.stack(g_u_layers, dim=0).mean(dim=0)
        final_gi = torch.stack(g_i_layers, dim=0).mean(dim=0)
        return final_eu, final_ei, final_gu, final_gi


class LightGCLRecommender(BaseRecommender):
    """SVD-augmented Graph Contrastive Recommender trained on GPU, served on CPU."""

    name = "lightgcl"

    def __init__(
        self,
        embed_dim: int = 64,
        num_layers: int = 2,
        svd_q: int = 16,
        cl_weight: float = 0.02,
        temperature: float = 0.2,
        reg_weight: float = 1e-4,
        dropout: float = 0.05,
        num_negatives: int = 16,
        batch_size: int = 1024,
        epochs: int = 35,
        lr: float = 3e-3,
        patience: int = 6,
        device: str = "cuda",
        seed: int = 42,
    ) -> None:
        self.embed_dim = int(embed_dim)
        self.num_layers = int(num_layers)
        self.svd_q = int(svd_q)
        self.cl_weight = float(cl_weight)
        self.temperature = float(temperature)
        self.reg_weight = float(reg_weight)
        self.dropout = float(dropout)
        self.num_negatives = int(num_negatives)
        self.batch_size = int(batch_size)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.patience = int(patience)
        self.seed = int(seed)

        if device == "cuda" and not torch.cuda.is_available():
            self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        self.num_users: int = 0
        self.num_pois: int = 0
        self.poi_indices: np.ndarray | None = None
        self.user_embeddings: np.ndarray | None = None
        self.poi_embeddings: np.ndarray | None = None
        self.train_history: list[dict[str, float]] = []
        self.peak_vram_mb: float = 0.0
        self.total_train_time_s: float = 0.0

    @staticmethod
    def _info_nce(z1: torch.Tensor, z2: torch.Tensor, temperature: float) -> torch.Tensor:
        if z1.size(0) < 2:
            return z1.sum() * 0.0
        z1_n = F.normalize(z1, dim=-1)
        z2_n = F.normalize(z2, dim=-1)
        logits = torch.matmul(z1_n, z2_n.T) / max(temperature, 1e-4)
        labels = torch.arange(logits.size(0), device=logits.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

    def fit(self, train_data: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        set_seed(self.seed)
        t0 = time.perf_counter()

        self.num_users = int(train_data["num_users"])
        self.num_pois = int(train_data["num_pois"])
        self.poi_indices = train_data["poi_metadata"]["poi_idx"].to_numpy(dtype=np.int64)
        train_checkins = train_data["train_checkins"]
        val_queries = build_eval_queries(train_data["val_sequences"])
        val_targets = np.array([q["target_poi_idx"] for q in val_queries], dtype=np.int64)

        valid_ck = train_checkins[
            (train_checkins["user_idx"] >= 2) & (train_checkins["poi_idx"] >= 2)
        ]
        u_raw = valid_ck["user_idx"].to_numpy(dtype=np.int64)
        p_raw = valid_ck["poi_idx"].to_numpy(dtype=np.int64)

        r_mat = csr_matrix(
            (np.ones(len(u_raw), dtype=np.float32), (u_raw, p_raw)),
            shape=(self.num_users, self.num_pois),
        )
        r_mat.sum_duplicates()
        r_mat.data[:] = 1.0

        coo = r_mat.tocoo()
        pos_u_all = coo.row.astype(np.int64)
        pos_i_all = coo.col.astype(np.int64)

        d_u = np.asarray(r_mat.sum(axis=1)).ravel()
        d_i = np.asarray(r_mat.sum(axis=0)).ravel()
        d_u_inv_sqrt = np.where(d_u > 0, np.power(np.maximum(d_u, 1e-12), -0.5), 0.0)
        d_i_inv_sqrt = np.where(d_i > 0, np.power(np.maximum(d_i, 1e-12), -0.5), 0.0)

        norm_vals = d_u_inv_sqrt[coo.row] * coo.data * d_i_inv_sqrt[coo.col]
        a_norm_csr = csr_matrix(
            (norm_vals.astype(np.float32), (coo.row, coo.col)),
            shape=(self.num_users, self.num_pois),
        )

        q_eff = min(self.svd_q, min(self.num_users, self.num_pois) - 2)
        u_q, s_q, vt_q = svds(a_norm_csr.astype(np.float64), k=q_eff)
        order = np.argsort(-s_q)
        s_q = np.maximum(s_q[order], 1e-12)
        u_q = u_q[:, order]
        v_q = vt_q[order, :].T
        s_sqrt = np.sqrt(s_q)

        u_svd = torch.from_numpy((u_q * s_sqrt).astype(np.float32)).to(self.device)
        v_svd = torch.from_numpy((v_q * s_sqrt).astype(np.float32)).to(self.device)
        a_norm_t_coo = _scipy_csr_to_torch_coo(a_norm_csr.T.tocsr(), self.device)
        a_norm_coo = _scipy_csr_to_torch_coo(a_norm_csr, self.device)

        net = LightGCLNet(
            num_users=self.num_users,
            num_pois=self.num_pois,
            embed_dim=self.embed_dim,
            num_layers=self.num_layers,
        ).to(self.device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=0.0)

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        rng = np.random.default_rng(self.seed)
        n_edges = len(pos_u_all)
        best_ndcg = -1.0
        best_u: np.ndarray | None = None
        best_i: np.ndarray | None = None
        no_improve = 0
        self.train_history = []

        for epoch in range(1, self.epochs + 1):
            ep_t0 = time.perf_counter()
            net.train()
            perm = rng.permutation(n_edges)
            neg_pool = rng.integers(
                2, self.num_pois, size=(n_edges, self.num_negatives), dtype=np.int64
            )

            total_loss_val = 0.0
            total_bpr_val = 0.0
            total_cl_val = 0.0
            steps = 0

            for start in range(0, n_edges, self.batch_size):
                idx_sl = perm[start : start + self.batch_size]
                u_b = torch.from_numpy(pos_u_all[idx_sl]).to(self.device, non_blocking=True)
                i_b = torch.from_numpy(pos_i_all[idx_sl]).to(self.device, non_blocking=True)
                j_b = torch.from_numpy(neg_pool[idx_sl]).to(self.device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                e_u, e_i, g_u, g_i = net.propagate(
                    a_norm_coo, a_norm_t_coo, u_svd, v_svd, dropout_p=self.dropout
                )

                u_vec = e_u[u_b]
                i_vec = e_i[i_b]
                j_vec = e_i[j_b]  # (B, K_neg, D)
                pos_scores = (u_vec * i_vec).sum(dim=-1, keepdim=True)
                neg_scores = torch.bmm(j_vec, u_vec.unsqueeze(-1)).squeeze(-1)
                bpr_loss = -F.logsigmoid(pos_scores - neg_scores).mean()

                reg_loss = (
                    0.5
                    * (
                        net.user_emb.weight[u_b].pow(2).sum()
                        + net.poi_emb.weight[i_b].pow(2).sum()
                        + net.poi_emb.weight[j_b].pow(2).mean(dim=1).sum()
                    )
                    / len(u_b)
                )

                u_uniq = torch.unique(u_b)
                i_uniq = torch.unique(i_b)
                cl_loss = 0.5 * (
                    self._info_nce(e_u[u_uniq], g_u[u_uniq], self.temperature)
                    + self._info_nce(e_i[i_uniq], g_i[i_uniq], self.temperature)
                )

                loss = bpr_loss + self.reg_weight * reg_loss + self.cl_weight * cl_loss
                loss.backward()
                optimizer.step()

                total_loss_val += float(loss.detach().item())
                total_bpr_val += float(bpr_loss.detach().item())
                total_cl_val += float(cl_loss.detach().item())
                steps += 1

            net.eval()
            with torch.no_grad():
                e_u_eval, e_i_eval, _, _ = net.propagate(
                    a_norm_coo, a_norm_t_coo, u_svd, v_svd, dropout_p=0.0
                )
                self.user_embeddings = e_u_eval.detach().cpu().numpy().astype(np.float32)
                self.poi_embeddings = e_i_eval.detach().cpu().numpy().astype(np.float32)

            val_preds, _ = self.predict_topk(val_queries, k=10)
            val_metrics = compute_ranking_metrics(val_preds, val_targets, len(self.poi_indices))
            val_ndcg = float(val_metrics["NDCG@10"])
            val_r10 = float(val_metrics["Recall@10"])
            ep_s = time.perf_counter() - ep_t0

            self.train_history.append(
                {
                    "epoch": float(epoch),
                    "loss": round(total_loss_val / max(steps, 1), 5),
                    "bpr_loss": round(total_bpr_val / max(steps, 1), 5),
                    "cl_loss": round(total_cl_val / max(steps, 1), 5),
                    "val_NDCG@10": round(val_ndcg, 6),
                    "val_Recall@10": round(val_r10, 6),
                    "epoch_s": round(ep_s, 2),
                }
            )
            print(
                f"[lightgcl] epoch {epoch:02d}/{self.epochs:02d} | "
                f"loss={total_loss_val / max(steps, 1):.4f} | "
                f"val_NDCG@10={val_ndcg:.4f} | val_R@10={val_r10:.4f} | {ep_s:.1f}s"
            )

            if val_ndcg > best_ndcg:
                best_ndcg = val_ndcg
                best_u = self.user_embeddings.copy()
                best_i = self.poi_embeddings.copy()
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    break

        if best_u is not None and best_i is not None:
            self.user_embeddings = best_u
            self.poi_embeddings = best_i

        if self.device.type == "cuda":
            self.peak_vram_mb = round(
                torch.cuda.max_memory_allocated(self.device) / (1024.0 ** 2), 2
            )
            torch.cuda.empty_cache()

        self.total_train_time_s = round(time.perf_counter() - t0, 2)
        return {
            "model": self.name,
            "best_val_NDCG@10": round(best_ndcg, 6),
            "epochs_ran": len(self.train_history),
            "peak_vram_mb": self.peak_vram_mb,
            "train_time_s": self.total_train_time_s,
        }

    def _query_user_vector(self, query: dict[str, Any]) -> np.ndarray:
        assert self.user_embeddings is not None and self.poi_embeddings is not None
        u_idx = int(query.get("user_idx", 1))
        if 2 <= u_idx < self.num_users:
            return self.user_embeddings[u_idx]
        known = [int(p) for p in query.get("poi_seq", []) if 2 <= int(p) < self.num_pois]
        if known:
            return self.poi_embeddings[known].mean(axis=0)
        return np.zeros(self.embed_dim, dtype=np.float32)

    def score_candidates(
        self, query: dict[str, Any], candidate_poi_indices: np.ndarray
    ) -> np.ndarray:
        assert self.poi_embeddings is not None
        cand = np.asarray(candidate_poi_indices, dtype=np.int64)
        u_vec = self._query_user_vector(query)
        return (self.poi_embeddings[cand] @ u_vec).astype(np.float32)

    def predict_topk(
        self, queries: list[dict[str, Any]], k: int = 10
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self.poi_embeddings is not None and self.poi_indices is not None
        n = len(queries)
        out_idx = np.zeros((n, k), dtype=np.int64)
        out_scores = np.zeros((n, k), dtype=np.float32)

        user_vecs = np.stack([self._query_user_vector(q) for q in queries], axis=0).astype(
            np.float32
        )
        valid_item_embs = self.poi_embeddings[2:]

        chunk_size = 512
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            scores = user_vecs[start:end] @ valid_item_embs.T
            top_rel = np.argpartition(-scores, k - 1, axis=1)[:, :k]
            row_idx = np.arange(end - start)[:, None]
            top_scores = scores[row_idx, top_rel]
            order = np.argsort(-top_scores, axis=1)
            sorted_rel = top_rel[row_idx, order]
            out_idx[start:end] = self.poi_indices[sorted_rel]
            out_scores[start:end] = scores[row_idx, sorted_rel]

        return out_idx, out_scores

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        ensure_dir(out_path.parent)
        torch.save(
            {
                "config": {
                    "embed_dim": self.embed_dim,
                    "num_layers": self.num_layers,
                    "svd_q": self.svd_q,
                    "cl_weight": self.cl_weight,
                    "temperature": self.temperature,
                    "reg_weight": self.reg_weight,
                    "dropout": self.dropout,
                    "seed": self.seed,
                },
                "num_users": self.num_users,
                "num_pois": self.num_pois,
                "poi_indices": self.poi_indices,
                "user_embeddings": self.user_embeddings,
                "poi_embeddings": self.poi_embeddings,
                "train_history": self.train_history,
                "peak_vram_mb": self.peak_vram_mb,
                "total_train_time_s": self.total_train_time_s,
            },
            out_path,
        )
        return out_path

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "LightGCLRecommender":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls(**ckpt["config"], device=device)
        obj.num_users = int(ckpt["num_users"])
        obj.num_pois = int(ckpt["num_pois"])
        obj.poi_indices = np.asarray(ckpt["poi_indices"], dtype=np.int64)
        obj.user_embeddings = np.asarray(ckpt["user_embeddings"], dtype=np.float32)
        obj.poi_embeddings = np.asarray(ckpt["poi_embeddings"], dtype=np.float32)
        obj.train_history = ckpt.get("train_history", [])
        obj.peak_vram_mb = float(ckpt.get("peak_vram_mb", 0.0))
        obj.total_train_time_s = float(ckpt.get("total_train_time_s", 0.0))
        return obj
