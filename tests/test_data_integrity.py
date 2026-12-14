"""Automated data integrity, anti-leakage, geospatial, and artifact tests."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.geo import haversine_km, query_radius_km
from src.utils.io import load_json, load_parquet

PROC_DIR = Path("data/processed")
EXP_DIR = Path("artifacts/experiments")


def test_mappings_reserve_pad_and_oov_and_fit_train_only() -> None:
    mappings = load_json(PROC_DIR / "mappings.json")
    assert mappings["pad_idx"] == 0
    assert mappings["oov_idx"] == 1
    assert mappings["num_pois"] == len(mappings["poi2idx"]) + 2
    assert mappings["num_users"] == len(mappings["user2idx"]) + 2
    assert mappings["num_cats"] == len(mappings["cat2idx"]) + 2

    train_raw = load_parquet("data/raw/train.parquet")
    train_vids = set(train_raw["venue_id"].astype(str).tolist())
    assert set(mappings["poi2idx"].keys()) == train_vids


def test_no_trail_id_overlap_across_splits() -> None:
    tr = set(load_parquet(PROC_DIR / "train_sequences.parquet")["trail_id"].astype(str))
    va = set(load_parquet(PROC_DIR / "validation_sequences.parquet")["trail_id"].astype(str))
    te = set(load_parquet(PROC_DIR / "test_sequences.parquet")["trail_id"].astype(str))
    assert tr.isdisjoint(va)
    assert tr.isdisjoint(te)
    assert va.isdisjoint(te)


def test_poi_metadata_contiguous_and_nan_free() -> None:
    mappings = load_json(PROC_DIR / "mappings.json")
    meta = load_parquet(PROC_DIR / "poi_metadata.parquet")
    expected_idx = np.arange(2, mappings["num_pois"], dtype=np.int64)
    assert np.array_equal(meta["poi_idx"].to_numpy(dtype=np.int64), expected_idx)
    assert not meta[["lat", "lon", "name", "category", "train_popularity"]].isna().any().any()
    assert (meta["train_popularity"] >= 1).all()


def test_checkins_temporal_cyclical_and_delta_invariants() -> None:
    for split in ("train", "validation", "test"):
        df = load_parquet(PROC_DIR / f"{split}_checkins.parquet")
        req_cols = [
            "latitude",
            "longitude",
            "hour_sin",
            "hour_cos",
            "dow_sin",
            "dow_cos",
            "delta_dist_km",
            "delta_time_min",
        ]
        assert not df[req_cols].isna().any().any()
        hour_norm = df["hour_sin"] ** 2 + df["hour_cos"] ** 2
        dow_norm = df["dow_sin"] ** 2 + df["dow_cos"] ** 2
        assert np.allclose(hour_norm, 1.0, atol=1e-5)
        assert np.allclose(dow_norm, 1.0, atol=1e-5)
        assert (df["delta_dist_km"] >= 0.0).all()
        assert ((df["delta_time_min"] >= 0.0) & (df["delta_time_min"] <= 10080.0)).all()


def test_balltree_matches_bruteforce_haversine() -> None:
    meta = load_parquet(PROC_DIR / "poi_metadata.parquet")
    coords = meta[["lat", "lon"]].to_numpy(dtype=np.float64)
    with open(PROC_DIR / "poi_balltree.pkl", "rb") as f:
        tree = pickle.load(f)["tree"]

    for lat, lon, rad in [(40.7580, -73.9855, 1.5), (40.7128, -74.0060, 2.0)]:
        bt_idx, bt_dists = query_radius_km(tree, lat, lon, rad, sort_results=True)
        brute_dists = haversine_km(lat, lon, coords[:, 0], coords[:, 1])
        brute_idx = np.flatnonzero(brute_dists <= rad)
        assert set(bt_idx.tolist()) == set(brute_idx.tolist())
        assert np.allclose(bt_dists, brute_dists[bt_idx], atol=1e-6)


def test_experiment_csvs_present_and_valid() -> None:
    expected = [
        Path("artifacts/benchmark_results.csv"),
        EXP_DIR / "stage2_comparison.csv",
        EXP_DIR / "hybrid_ablation.csv",
        EXP_DIR / "sasrec_ablation.csv",
        EXP_DIR / "multiseed_results.csv",
        EXP_DIR / "cold_item_results.csv",
        EXP_DIR / "statistical_tests.csv",
        EXP_DIR / "slice_evaluation.csv",
        EXP_DIR / "beyond_accuracy.csv",
    ]
    for path in expected:
        assert path.exists(), f"Missing {path}"
        df = pd.read_csv(path)
        assert len(df) > 0
        assert not df.isna().any().any()
