"""FastAPI endpoint and CPU latency tests for NYC Next-POI Recommender."""

from __future__ import annotations

import time

import numpy as np
from fastapi.testclient import TestClient

from app.backend.main import app


def test_health_and_catalog_endpoints() -> None:
    with TestClient(app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["device"] == "cpu"
        assert body["total_pois_indexed"] == 39113
        assert set(body["loaded_models"]) == {
            "cf_bpr",
            "content_based",
            "coserec",
            "hybrid",
            "hybrid_rrf",
            "lightgcl",
            "ltr_lgbm",
            "popularity",
            "sequential",
            "sequential_cl",
            "st_sasrec_plus",
            "transition_graph",
        }

        search_res = client.get("/pois/search?q=coffee&limit=5")
        assert search_res.status_code == 200
        assert len(search_res.json()) > 0

        nearby_res = client.get("/pois/nearby?lat=40.7580&lon=-73.9855&radius_km=1.0&limit=6")
        assert nearby_res.status_code == 200
        nearby_items = nearby_res.json()
        assert len(nearby_items) > 0
        assert "address" in nearby_items[0]
        assert "distance_km" in nearby_items[0]

        cats_res = client.get("/pois/categories")
        assert cats_res.status_code == 200
        assert len(cats_res.json()) > 100

        samples_res = client.get("/users/sample?limit=20")
        assert samples_res.status_code == 200
        samples = samples_res.json()
        assert len(samples) == 20
        assert len(samples[0]["stops"]) >= 2


def test_recommend_all_8_models_and_cold_start_under_150ms() -> None:
    with TestClient(app) as client:
        samples = client.get("/users/sample?limit=5").json()
        sample = samples[0]
        known_traj = [s["poi_id"] for s in sample["stops"]]

        latencies: list[float] = []
        for model_name in [
            "popularity",
            "cf_bpr",
            "content_based",
            "transition_graph",
            "lightgcl",
            "sequential",
            "sequential_cl",
            "st_sasrec_plus",
            "coserec",
            "hybrid",
            "hybrid_rrf",
            "ltr_lgbm",
        ]:
            t0 = time.perf_counter()
            res = client.post(
                "/recommend",
                json={
                    "user_id": sample["user_id"],
                    "trajectory": known_traj,
                    "max_distance_km": 5.0,
                    "model": model_name,
                    "top_k": 10,
                },
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0
            assert res.status_code == 200
            data = res.json()
            assert data["model_used"] == model_name
            assert data["is_cold_start"] is False
            assert len(data["recommendations"]) > 0
            assert data["inference_time_ms"] < 150.0
            assert wall_ms < 250.0
            if model_name == "ltr_lgbm":
                assert len(data["recommendations"][0]["top_factors"]) > 0
            latencies.append(data["inference_time_ms"])

        assert float(np.percentile(latencies, 95)) < 150.0

        # Switching cold-start test + critiquing + constraint relaxation test.
        cold_res = client.post(
            "/recommend",
            json={
                "user_id": None,
                "trajectory": known_traj[:2],
                "current_lat": 40.7580,
                "current_lon": -73.9855,
                "hour_of_day": 18,
                "max_distance_km": 3.0,
                "categories": ["Coffee Shop", "Italian Restaurant"],
                "model": "ltr_lgbm",
                "top_k": 5,
                "diversity_lambda": 0.5,
            },
        )
        assert cold_res.status_code == 200
        cold_data = cold_res.json()
        assert cold_data["is_cold_start"] is True
        assert cold_data["routing_mode"] == "switching_cold_trail"
        assert cold_data["model_used"] == "ltr_lgbm"
        assert cold_data["inference_time_ms"] < 150.0
        for rec in cold_data["recommendations"]:
            assert rec["distance_km"] <= 3.01
            assert rec["category"] in {"Coffee Shop", "Italian Restaurant"}

        # Dynamic critiquing (different_category + excluded_poi_ids)
        first_rec = cold_data["recommendations"][0]
        crit_res = client.post(
            "/recommend",
            json={
                "user_id": sample["user_id"],
                "trajectory": known_traj,
                "max_distance_km": 5.0,
                "model": "ltr_lgbm",
                "top_k": 5,
                "critique_type": "different_category",
                "critique_poi_id": first_rec["poi_id"],
                "excluded_poi_ids": [first_rec["poi_id"]],
            },
        )
        assert crit_res.status_code == 200
        crit_data = crit_res.json()
        assert len(crit_data["recommendations"]) > 0
        for rec in crit_data["recommendations"]:
            assert rec["poi_id"] != first_rec["poi_id"]
            assert rec["category"] != first_rec["category"]

        # Constraint relaxation + repair proposal when category+radius yields empty set
        relax_res = client.post(
            "/recommend",
            json={
                "user_id": None,
                "trajectory": [],
                "current_lat": 40.58,
                "current_lon": -74.15,
                "max_distance_km": 0.5,
                "categories": ["Planetarium"],
                "model": "ltr_lgbm",
                "top_k": 5,
                "allow_relaxation": True,
            },
        )
        assert relax_res.status_code == 200
        relax_data = relax_res.json()
        assert relax_data["constraint_relaxed"] is True
        assert relax_data["repair_proposal"] is not None
        assert len(relax_data["recommendations"]) > 0


def test_mmr_diversity_increases_or_maintains_category_variety() -> None:
    with TestClient(app) as client:
        sample = client.get("/users/sample?limit=3").json()[0]
        traj = [s["poi_id"] for s in sample["stops"]]
        base = client.post(
            "/recommend",
            json={
                "user_id": sample["user_id"],
                "trajectory": traj,
                "max_distance_km": 5.0,
                "model": "ltr_lgbm",
                "top_k": 10,
                "diversity_lambda": 0.0,
            },
        ).json()
        div = client.post(
            "/recommend",
            json={
                "user_id": sample["user_id"],
                "trajectory": traj,
                "max_distance_km": 5.0,
                "model": "ltr_lgbm",
                "top_k": 10,
                "diversity_lambda": 0.7,
            },
        ).json()
        base_cats = len({r["category"] for r in base["recommendations"]})
        div_cats = len({r["category"] for r in div["recommendations"]})
        assert div_cats >= base_cats
        assert div["inference_time_ms"] < 150.0
