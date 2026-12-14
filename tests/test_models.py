"""Unit tests for ranking metrics, PyTorch dataset, SASRec ablations, and model save/load."""

from __future__ import annotations

import numpy as np
import torch

from src.data.dataset import NextPOIDataset
from src.evaluation.metrics import compute_ranking_metrics
from src.models.cf_bpr import CFBPRRecommender
from src.models.content_based import ContentBasedRecommender
from src.models.popularity import PopularityRecommender
from src.models.reranker_ltr import LightGBMReranker
from src.models.sequential import SequentialRecommender, SpatialTemporalSASRec
from src.utils.io import load_json


def test_compute_ranking_metrics_exact_values() -> None:
    preds = np.array(
        [
            [2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
            [2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            [2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        ],
        dtype=np.int64,
    )
    targets = np.array([2, 30, 999, 1], dtype=np.int64)
    m = compute_ranking_metrics(preds, targets, num_catalog_items=100)
    assert np.isclose(m["Recall@1"], 0.25)
    assert np.isclose(m["Recall@5"], 0.50)
    assert np.isclose(m["Recall@10"], 0.50)
    assert np.isclose(m["NDCG@10"], (1.0 + 0.5) / 4.0)
    assert np.isclose(m["MRR@10"], (1.0 + 1.0 / 3.0) / 4.0)
    assert np.isclose(m["oov_target_rate"], 0.25)
    assert np.isclose(m["in_vocab_Recall@10"], 2.0 / 3.0)


def test_nextpoi_dataset_active_negatives_and_padding() -> None:
    mappings = load_json("data/processed/mappings.json")
    ds = NextPOIDataset(
        "data/processed/train_sequences.parquet",
        num_pois=mappings["num_pois"],
        max_seq_len=50,
        num_negatives=64,
        mode="train",
        seed=42,
    )
    sample = ds[0]
    used_len = int(sample["seq_len"].item())
    assert 1 <= used_len <= 50
    pad_len = 50 - used_len
    assert torch.all(sample["poi_seq"][:pad_len] == 0)
    assert torch.all(sample["targets"][:pad_len] == 0)
    assert torch.all(sample["negatives"][:pad_len] == 0)
    active_negs = sample["negatives"][pad_len:].numpy()
    assert (active_negs >= 2).all()
    assert (active_negs < mappings["num_pois"]).all()
    positives = set(sample["poi_seq"][pad_len:].tolist()) | set(sample["targets"][pad_len:].tolist())
    assert positives.isdisjoint(set(active_negs.ravel().tolist()))


def test_sasrec_ablation_flags_forward_nan_free() -> None:
    for flags in [
        {"use_cat": True, "use_time": True, "use_delta": True},
        {"use_cat": False, "use_time": False, "use_delta": False},
        {"use_cat": True, "use_time": False, "use_delta": True},
    ]:
        net = SpatialTemporalSASRec(
            num_pois=50,
            num_cats=10,
            max_seq_len=12,
            embed_dim=16,
            num_heads=2,
            num_layers=1,
            **flags,
        )
        net.eval()
        poi_seq = torch.tensor([[0, 0, 2, 5], [0, 3, 4, 6]], dtype=torch.long)
        cat_seq = torch.tensor([[0, 0, 2, 3], [0, 2, 4, 5]], dtype=torch.long)
        time_feats = torch.zeros((2, 4, 4), dtype=torch.float32)
        delta_feats = torch.zeros((2, 4, 2), dtype=torch.float32)
        out = net.encode_last(poi_seq, cat_seq, time_feats, delta_feats)
        assert out.shape == (2, 16)
        assert not torch.isnan(out).any()


def test_checkpoints_load_and_score_cold_start_and_empty_seq() -> None:
    cold_query = {
        "user_idx": 1,
        "poi_seq": [],
        "cat_seq": [],
        "last_lat": 40.7580,
        "last_lon": -73.9855,
        "hour_sin": 0.0,
        "hour_cos": 1.0,
    }
    cand = np.array([2, 3, 4, 5, 6], dtype=np.int64)

    for cls, path in [
        (PopularityRecommender, "artifacts/models/popularity.pkl"),
        (CFBPRRecommender, "artifacts/models/cf_bpr.pkl"),
        (ContentBasedRecommender, "artifacts/models/content_based.pkl"),
        (SequentialRecommender, "artifacts/models/sequential.pt"),
        (LightGBMReranker, "artifacts/models/ltr_lgbm.pkl"),
    ]:
        model = cls.load(path)
        scores = model.score_candidates(cold_query, cand)
        assert scores.shape == (5,)
        assert np.isfinite(scores).all()


def test_save_load_equivalence_for_sequential_and_ltr(tmp_path) -> None:
    q = {
        "user_idx": 2,
        "poi_seq": [2, 10, 25],
        "cat_seq": [2, 5, 8],
        "last_lat": 40.7580,
        "last_lon": -73.9855,
        "hour_sin": 0.5,
        "hour_cos": 0.866,
    }
    cand = np.array([15, 20, 30, 40], dtype=np.int64)

    seq = SequentialRecommender.load("artifacts/models/sequential.pt", device="cpu")
    seq_copy = tmp_path / "seq_copy.pt"
    seq.save(seq_copy)
    seq_reloaded = SequentialRecommender.load(seq_copy, device="cpu")
    assert np.allclose(seq.score_candidates(q, cand), seq_reloaded.score_candidates(q, cand), atol=1e-6)

    ltr = LightGBMReranker.load("artifacts/models/ltr_lgbm.pkl")
    ltr_copy = tmp_path / "ltr_copy.pkl"
    ltr.save(ltr_copy)
    ltr_reloaded = LightGBMReranker.load(ltr_copy)
    assert np.allclose(ltr.score_candidates(q, cand), ltr_reloaded.score_candidates(q, cand), atol=1e-6)
