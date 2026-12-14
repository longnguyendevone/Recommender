"""Statistical significance, slice evaluation, beyond-accuracy audit, case studies, and plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.evaluation.metrics import compute_ranking_metrics
from src.utils.io import ensure_dir, load_parquet, save_json

ALL_MODELS = [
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
]


def _per_query_vectors(preds: np.ndarray, targets: np.ndarray) -> dict[str, np.ndarray]:
    hits10 = preds[:, :10] == targets[:, None]
    has10 = hits10.any(axis=1)
    pos10 = np.argmax(hits10, axis=1)
    return {
        "Recall@1": (preds[:, 0] == targets).astype(np.float64),
        "Recall@10": has10.astype(np.float64),
        "NDCG@10": np.where(has10, 1.0 / np.log2(pos10 + 2.0), 0.0),
    }


def _paired_bootstrap_ci(
    diff: np.ndarray, n_boot: int = 5000, seed: int = 42
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(diff)
    boot_means = np.empty(n_boot, dtype=np.float64)
    chunk = 500
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        idx = rng.integers(0, n, size=(m, n))
        boot_means[start : start + m] = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def _holm_adjust(p_vals: list[float]) -> list[float]:
    m = len(p_vals)
    order = np.argsort(p_vals)
    adjusted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        val = (m - rank) * p_vals[orig_idx]
        running_max = max(running_max, min(1.0, val))
        adjusted[orig_idx] = running_max
    return adjusted.tolist()


def _format_markdown_table(df: pd.DataFrame) -> str:
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        cells = []
        for h in headers:
            v = row[h]
            if isinstance(v, (float, np.floating)):
                cells.append(f"{float(v):.4f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _plot_main_benchmark(df: pd.DataFrame, out_path: Path) -> None:
    metrics_to_plot = ["Recall@1", "Recall@5", "Recall@10", "NDCG@10", "MRR@10"]
    models = df["model"].tolist()
    x = np.arange(len(models))
    width = 0.15

    fig, ax = plt.subplots(figsize=(12, 5.5))
    colors = ["#64748b", "#0284c7", "#2563eb", "#0d9488", "#ea580c"]
    for j, m_col in enumerate(metrics_to_plot):
        offset = (j - (len(metrics_to_plot) - 1) / 2.0) * width
        ax.bar(x + offset, df[m_col].to_numpy(dtype=float), width=width, label=m_col, color=colors[j])

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=18, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("NYC Next-POI Offline Benchmark Comparison (8 Models, Full Ranking)")
    ax.legend(frameon=False, ncol=5, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_ablations(hyb_df: pd.DataFrame, sas_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Hybrid ablation
    ax = axes[0]
    y = np.arange(len(hyb_df))
    ax.barh(y - 0.18, hyb_df["NDCG@10"], height=0.35, color="#2563eb", label="NDCG@10")
    ax.barh(y + 0.18, hyb_df["Recall@1"] * 5.0, height=0.35, color="#ea580c", label="5x Recall@1")
    ax.set_yticks(y)
    ax.set_yticklabels(hyb_df["model"].tolist())
    ax.invert_yaxis()
    ax.set_xlabel("Score")
    ax.set_title("Hybrid Component Ablation")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", alpha=0.25)

    # SASRec ablation
    ax2 = axes[1]
    y2 = np.arange(len(sas_df))
    ax2.barh(y2 - 0.18, sas_df["NDCG@10"], height=0.35, color="#0d9488", label="NDCG@10")
    ax2.barh(y2 + 0.18, sas_df["Recall@1"] * 5.0, height=0.35, color="#d97706", label="5x Recall@1")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(sas_df["model"].tolist())
    ax2.invert_yaxis()
    ax2.set_xlabel("Score")
    ax2.set_title("SASRec Feature Ablation")
    ax2.legend(frameon=False, loc="lower right")
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_slices(slice_df: pd.DataFrame, out_path: Path) -> None:
    slices = ["short_trail", "medium_trail", "long_trail", "warm_user", "cold_user", "manhattan", "outer_boroughs"]
    focus_models = ["cf_bpr", "lightgcl", "sequential", "st_sasrec_plus", "ltr_lgbm"]
    colors = {
        "cf_bpr": "#64748b",
        "lightgcl": "#0284c7",
        "sequential": "#2563eb",
        "st_sasrec_plus": "#0d9488",
        "ltr_lgbm": "#ea580c",
    }

    x = np.arange(len(slices))
    width = 0.16
    fig, ax = plt.subplots(figsize=(12.5, 5))
    for j, m_name in enumerate(focus_models):
        sub = slice_df[slice_df["model"] == m_name].set_index("slice")
        vals = [float(sub.loc[s, "NDCG@10"]) for s in slices]
        offset = (j - (len(focus_models) - 1) / 2.0) * width
        ax.bar(x + offset, vals, width=width, label=m_name, color=colors[m_name])

    ax.set_xticks(x)
    ax.set_xticklabels(slices, rotation=18, ha="right")
    ax.set_ylabel("NDCG@10")
    ax.set_title("Performance Across Trajectory Length, Cold-User & Borough Slices")
    ax.legend(frameon=False, ncol=5, loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_head_mid_tail(hmt_df: pd.DataFrame, out_path: Path) -> None:
    focus = [
        "popularity",
        "cf_bpr",
        "lightgcl",
        "transition_graph",
        "sequential",
        "st_sasrec_plus",
        "coserec",
        "ltr_lgbm",
    ]
    buckets = ["head", "mid", "tail"]
    x = np.arange(len(buckets))
    width = 0.1
    colors = ["#64748b", "#94a3b8", "#0284c7", "#0369a1", "#2563eb", "#0d9488", "#16a34a", "#ea580c"]

    fig, ax = plt.subplots(figsize=(11, 5))
    for j, m_name in enumerate(focus):
        sub = hmt_df[hmt_df["model"] == m_name].set_index("bucket")
        vals = [float(sub.loc[b, "NDCG@10"]) for b in buckets]
        offset = (j - (len(focus) - 1) / 2.0) * width
        ax.bar(x + offset, vals, width=width, label=m_name, color=colors[j])

    ax.set_xticks(x)
    ax.set_xticklabels(["Head (Top 20% Pop)", "Mid (20%-50% Pop)", "Tail (Bottom 50% Pop)"])
    ax.set_ylabel("NDCG@10")
    ax.set_title("Long-Tail Breakdown: Head vs. Mid vs. Tail POI Accuracy (NDCG@10)")
    ax.legend(frameon=False, ncol=4, loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_v1_vs_v2(
    bench_df: pd.DataFrame, v1_ltr_metrics: dict[str, float] | None, out_path: Path
) -> None:
    b_map = bench_df.set_index("model")
    pairs = [
        ("CF: BPR -> LightGCL", "cf_bpr", "lightgcl"),
        ("Seq: SASRec -> STSASRec+", "sequential", "st_sasrec_plus"),
        ("CL: CL4SRec -> CoSeRec", "sequential_cl", "coserec"),
    ]
    labels = [p[0] for p in pairs]
    v1_vals = [float(b_map.loc[p[1], "NDCG@10"]) for p in pairs]
    v2_vals = [float(b_map.loc[p[2], "NDCG@10"]) for p in pairs]
    if v1_ltr_metrics is not None:
        labels.append("Stage-2: LTR v1 -> LTR v2")
        v1_vals.append(float(v1_ltr_metrics["NDCG@10"]))
        v2_vals.append(float(b_map.loc["ltr_lgbm", "NDCG@10"]))

    x = np.arange(len(labels))
    width = 0.34
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.bar(x - width / 2, v1_vals, width=width, label="v1 Baseline", color="#94a3b8")
    ax.bar(x + width / 2, v2_vals, width=width, label="v2 Upgraded", color="#ea580c")
    for idx, (a, b) in enumerate(zip(v1_vals, v2_vals)):
        ax.text(idx - width / 2, a + 0.003, f"{a:.4f}", ha="center", va="bottom", fontsize=8.5)
        ax.text(idx + width / 2, b + 0.003, f"{b:.4f}", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=10, ha="right")
    ax.set_ylabel("NDCG@10 (Full Ranking)")
    ax.set_title("RecSys v1 Baseline vs. v2 Lecture-Aligned Upgrades")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_accuracy_vs_novelty(beyond_df: pd.DataFrame, bench_df: pd.DataFrame, out_path: Path) -> None:
    merged = pd.merge(bench_df[["model", "NDCG@10"]], beyond_df, on="model")
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    sizes = np.maximum(80.0, merged["Coverage@10"].to_numpy(dtype=float) * 700.0)
    ax.scatter(
        merged["Novelty@10"],
        merged["NDCG@10"],
        s=sizes,
        c="#2563eb",
        alpha=0.72,
        edgecolors="#0f172a",
        linewidths=1.2,
    )
    for _, row in merged.iterrows():
        ax.annotate(
            f"{row['model']}\n(Cov {row['Coverage@10']:.2f})",
            (float(row["Novelty@10"]), float(row["NDCG@10"])),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8.5,
        )
    ax.set_xlabel("Novelty@10 (-log2 p(v))")
    ax.set_ylabel("NDCG@10 (Full Ranking)")
    ax.set_title("Accuracy vs. Novelty Trade-off (Bubble Size = Catalog Coverage@10)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def run_statistical_audit(
    processed_dir: str | Path = "data/processed",
    preds_dir: str | Path = "artifacts/eval_preds",
    exp_dir: str | Path = "artifacts/experiments",
    art_dir: str | Path = "artifacts",
) -> None:
    proc_path = Path(processed_dir)
    p_dir = Path(preds_dir)
    e_dir = ensure_dir(exp_dir)
    a_dir = ensure_dir(art_dir)

    poi_meta = load_parquet(proc_path / "poi_metadata.parquet")
    test_seq_df = load_parquet(proc_path / "test_sequences.parquet")
    num_catalog = len(poi_meta)

    targets = np.array([int(seq[-1]) for seq in test_seq_df["poi_seq"]], dtype=np.int64)
    seq_lens = test_seq_df["seq_len"].to_numpy(dtype=np.int64)
    user_indices = test_seq_df["user_idx"].to_numpy(dtype=np.int64)
    last_lats = np.array([float(lats[-2]) for lats in test_seq_df["lat_seq"]], dtype=np.float64)
    last_lons = np.array([float(lons[-2]) for lons in test_seq_df["lon_seq"]], dtype=np.float64)

    preds_map: dict[str, np.ndarray] = {}
    vec_map: dict[str, dict[str, np.ndarray]] = {}
    bench_rows: list[dict[str, Any]] = []

    for m_name in ALL_MODELS:
        preds = np.load(p_dir / f"{m_name}.npy")
        preds_map[m_name] = preds
        vec_map[m_name] = _per_query_vectors(preds, targets)
        m = compute_ranking_metrics(preds, targets, num_catalog)
        bench_rows.append(
            {
                "model": m_name,
                "Recall@1": m["Recall@1"],
                "Recall@5": m["Recall@5"],
                "Recall@10": m["Recall@10"],
                "NDCG@5": m["NDCG@5"],
                "NDCG@10": m["NDCG@10"],
                "MRR@10": m["MRR@10"],
                "Coverage@10": m["Coverage@10"],
                "in_vocab_Recall@10": m["in_vocab_Recall@10"],
            }
        )

    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(a_dir / "benchmark_results.csv", index=False, float_format="%.6f")
    with open(a_dir / "benchmark_results.md", "w", encoding="utf-8") as f:
        f.write(f"# NYC Next-POI Benchmark (test split, {len(targets)} trails, {len(ALL_MODELS)} models)\n\n")
        f.write(_format_markdown_table(bench_df))
    _plot_main_benchmark(bench_df, a_dir / "benchmark_comparison.png")

    # Optional v1 LTR snapshot predictions for paired statistical test.
    v1_ltr_path = p_dir / "ltr_lgbm_v1.npy"
    v1_ltr_metrics: dict[str, float] | None = None
    if v1_ltr_path.exists():
        v1_preds = np.load(v1_ltr_path)
        preds_map["ltr_lgbm_v1"] = v1_preds
        vec_map["ltr_lgbm_v1"] = _per_query_vectors(v1_preds, targets)
        v1_ltr_metrics = compute_ranking_metrics(v1_preds, targets, num_catalog)
    _plot_v1_vs_v2(bench_df, v1_ltr_metrics, e_dir / "v1_vs_v2_comparison.png")

    # 2. Paired Bootstrap 95% CI + Holm-Bonferroni Wilcoxon tests.
    pairs = [
        ("ltr_lgbm", "hybrid"),
        ("ltr_lgbm", "coserec"),
        ("ltr_lgbm", "st_sasrec_plus"),
        ("ltr_lgbm", "sequential"),
        ("st_sasrec_plus", "sequential"),
        ("coserec", "sequential_cl"),
        ("lightgcl", "cf_bpr"),
        ("transition_graph", "popularity"),
    ]
    if "ltr_lgbm_v1" in preds_map:
        pairs.insert(0, ("ltr_lgbm", "ltr_lgbm_v1"))
    stat_rows: list[dict[str, Any]] = []
    for metric_name in ("NDCG@10", "Recall@10", "Recall@1"):
        raw_pvals: list[float] = []
        temp_rows: list[dict[str, Any]] = []
        for a, b in pairs:
            diff = vec_map[a][metric_name] - vec_map[b][metric_name]
            mean_d, ci_lo, ci_hi = _paired_bootstrap_ci(diff, n_boot=5000, seed=42)
            nonzero = diff[diff != 0.0]
            if len(nonzero) > 0:
                _, p_val = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
            else:
                p_val = 1.0
            raw_pvals.append(float(p_val))
            temp_rows.append(
                {
                    "metric": metric_name,
                    "model_a": a,
                    "model_b": b,
                    "mean_diff": mean_d,
                    "ci95_low": ci_lo,
                    "ci95_high": ci_hi,
                    "p_raw": float(p_val),
                }
            )
        adj_pvals = _holm_adjust(raw_pvals)
        for row, p_adj in zip(temp_rows, adj_pvals):
            row["p_holm"] = p_adj
            row["significant_0_05"] = bool(p_adj < 0.05)
            stat_rows.append(row)

    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(e_dir / "statistical_tests.csv", index=False, float_format="%.6g")

    # 3. Slice Evaluation.
    is_manhattan = (
        (last_lats >= 40.70)
        & (last_lats <= 40.82)
        & (last_lons >= -74.02)
        & (last_lons <= -73.92)
    )
    slice_masks = {
        "short_trail": seq_lens == 2,
        "medium_trail": (seq_lens >= 3) & (seq_lens <= 4),
        "long_trail": seq_lens >= 5,
        "warm_user": user_indices >= 2,
        "cold_user": user_indices == 1,
        "manhattan": is_manhattan,
        "outer_boroughs": ~is_manhattan,
    }
    slice_rows: list[dict[str, Any]] = []
    for s_name, mask in slice_masks.items():
        n_q = int(mask.sum())
        for m_name in ALL_MODELS:
            v = vec_map[m_name]
            slice_rows.append(
                {
                    "slice": s_name,
                    "n_queries": n_q,
                    "model": m_name,
                    "Recall@1": float(v["Recall@1"][mask].mean()) if n_q else 0.0,
                    "Recall@10": float(v["Recall@10"][mask].mean()) if n_q else 0.0,
                    "NDCG@10": float(v["NDCG@10"][mask].mean()) if n_q else 0.0,
                }
            )
    slice_df = pd.DataFrame(slice_rows)
    slice_df.to_csv(e_dir / "slice_evaluation.csv", index=False, float_format="%.6f")
    _plot_slices(slice_df, e_dir / "slice_performance.png")

    # 4. Beyond-Accuracy Metrics.
    pops = poi_meta["train_popularity"].to_numpy(dtype=np.float64)
    total_pop = float(pops.sum())
    prob_v = np.maximum(pops / max(total_pop, 1.0), 1e-12)
    self_info = -np.log2(prob_v)  # (39113,)

    cat_idx_arr = poi_meta["cat_idx"].to_numpy(dtype=np.int64)
    pop_order = np.argsort(-pops)
    top1_cut = max(1, int(0.01 * num_catalog))
    top20_cut = max(1, int(0.20 * num_catalog))
    is_top1 = np.zeros(num_catalog, dtype=bool)
    is_top1[pop_order[:top1_cut]] = True
    is_long_tail = np.ones(num_catalog, dtype=bool)
    is_long_tail[pop_order[:top20_cut]] = False

    beyond_rows: list[dict[str, Any]] = []
    for m_name in ALL_MODELS:
        preds = preds_map[m_name][:, :10]
        pos = np.clip(preds - 2, 0, num_catalog - 1)
        novelty = float(self_info[pos].mean())
        top1_share = float(is_top1[pos].mean())
        longtail_share = float(is_long_tail[pos].mean())

        # Fast ILD@10: pairwise category mismatch fraction per Top-10 list.
        cats_top10 = cat_idx_arr[pos]  # (N, 10)
        neq_pairs = (cats_top10[:, :, None] != cats_top10[:, None, :]).sum(axis=(1, 2))
        ild = float((neq_pairs / 90.0).mean())

        cov = float(len(np.unique(preds)) / num_catalog)
        beyond_rows.append(
            {
                "model": m_name,
                "Coverage@10": cov,
                "Novelty@10": novelty,
                "ILD@10": ild,
                "Top1Pct_Pop_Share": top1_share,
                "LongTail_Ratio": longtail_share,
            }
        )
    beyond_df = pd.DataFrame(beyond_rows)
    beyond_df.to_csv(e_dir / "beyond_accuracy.csv", index=False, float_format="%.6f")
    _plot_accuracy_vs_novelty(beyond_df, bench_df, e_dir / "accuracy_vs_novelty.png")

    # 4b. Head / Mid / Tail Breakdown (LoTNext / Ch. 1.1.1).
    mid_cut = max(top20_cut + 1, int(0.50 * num_catalog))
    poi_bucket_map = np.full(num_catalog + 2, -1, dtype=np.int64)
    poi_bucket_map[pop_order[:top20_cut] + 2] = 0  # head
    poi_bucket_map[pop_order[top20_cut:mid_cut] + 2] = 1  # mid
    poi_bucket_map[pop_order[mid_cut:] + 2] = 2  # tail
    safe_t = np.where((targets >= 2) & (targets < len(poi_bucket_map)), targets, 0)
    tgt_buckets = poi_bucket_map[safe_t]

    hmt_rows: list[dict[str, Any]] = []
    for b_id, b_name in [(0, "head"), (1, "mid"), (2, "tail")]:
        b_mask = tgt_buckets == b_id
        n_q = int(b_mask.sum())
        for m_name in ALL_MODELS:
            v = vec_map[m_name]
            hmt_rows.append(
                {
                    "bucket": b_name,
                    "n_queries": n_q,
                    "model": m_name,
                    "Recall@1": float(v["Recall@1"][b_mask].mean()) if n_q else 0.0,
                    "Recall@10": float(v["Recall@10"][b_mask].mean()) if n_q else 0.0,
                    "NDCG@10": float(v["NDCG@10"][b_mask].mean()) if n_q else 0.0,
                }
            )
    hmt_df = pd.DataFrame(hmt_rows)
    hmt_df.to_csv(e_dir / "head_mid_tail.csv", index=False, float_format="%.6f")
    _plot_head_mid_tail(hmt_df, e_dir / "head_mid_tail_chart.png")

    # 4c. Counterfactual IPS / SNIPS Unbiased Evaluation (Ch. 1.1.1).
    in_vocab_mask = (targets >= 2) & ((targets - 2) < num_catalog)
    propensity_all = np.clip(np.power(pops / max(float(pops.max()), 1.0), 0.5), 0.01, 1.0)
    t_pos = np.clip(targets[in_vocab_mask] - 2, 0, num_catalog - 1)
    inv_prop = 1.0 / propensity_all[t_pos]
    sum_inv_prop = float(inv_prop.sum())
    n_invoc = float(in_vocab_mask.sum())

    ips_rows: list[dict[str, Any]] = []
    for m_name in ALL_MODELS:
        v = vec_map[m_name]
        ndcg_iv = v["NDCG@10"][in_vocab_mask]
        rec_iv = v["Recall@10"][in_vocab_mask]
        ips_rows.append(
            {
                "model": m_name,
                "InVoc_NDCG@10": float(ndcg_iv.mean()),
                "IPS_NDCG@10": float((inv_prop * ndcg_iv).sum() / max(n_invoc, 1.0)),
                "SNIPS_NDCG@10": float((inv_prop * ndcg_iv).sum() / max(sum_inv_prop, 1e-9)),
                "InVoc_Recall@10": float(rec_iv.mean()),
                "SNIPS_Recall@10": float((inv_prop * rec_iv).sum() / max(sum_inv_prop, 1e-9)),
            }
        )
    ips_df = pd.DataFrame(ips_rows)
    ips_df.to_csv(e_dir / "ips_evaluation.csv", index=False, float_format="%.6f")

    # 4d. Geographic & Category Exposure Fairness Audit (Ch. 1.1.1).
    lats_all = poi_meta["lat"].to_numpy(dtype=np.float64)
    lons_all = poi_meta["lon"].to_numpy(dtype=np.float64)
    poi_is_manhattan = (
        (lats_all >= 40.70) & (lats_all <= 40.82) & (lons_all >= -74.02) & (lons_all <= -73.92)
    )
    gt_man_share = float(is_manhattan.mean())

    cat_names_all = poi_meta["category"].astype(str).to_numpy()
    top15_cats = pd.Series(cat_names_all[t_pos]).value_counts().head(15).index.tolist()
    cat_bucket_map = {c: idx for idx, c in enumerate(top15_cats)}
    poi_cat_bucket = np.array([cat_bucket_map.get(c, 15) for c in cat_names_all], dtype=np.int64)
    gt_cat_hist = np.bincount(poi_cat_bucket[t_pos], minlength=16).astype(np.float64) + 1e-9
    gt_cat_dist = gt_cat_hist / gt_cat_hist.sum()

    def _jsd(p_arr: np.ndarray, q_arr: np.ndarray) -> float:
        m_arr = 0.5 * (p_arr + q_arr)
        return float(
            0.5
            * (
                np.sum(p_arr * np.log2(np.maximum(p_arr, 1e-12) / np.maximum(m_arr, 1e-12)))
                + np.sum(q_arr * np.log2(np.maximum(q_arr, 1e-12) / np.maximum(m_arr, 1e-12)))
            )
        )

    fair_rows: list[dict[str, Any]] = []
    gt_geo_dist = np.array([gt_man_share, 1.0 - gt_man_share], dtype=np.float64)
    for m_name in ALL_MODELS:
        pos = np.clip(preds_map[m_name][:, :10] - 2, 0, num_catalog - 1)
        pred_man_share = float(poi_is_manhattan[pos].mean())
        pred_geo_dist = np.array([pred_man_share, 1.0 - pred_man_share], dtype=np.float64)

        pred_cat_hist = np.bincount(poi_cat_bucket[pos.ravel()], minlength=16).astype(np.float64) + 1e-9
        pred_cat_dist = pred_cat_hist / pred_cat_hist.sum()
        unique_cats_10 = int(len(np.unique(cat_idx_arr[pos])))

        fair_rows.append(
            {
                "model": m_name,
                "GT_Manhattan_Share": gt_man_share,
                "Pred_Manhattan_Share": pred_man_share,
                "Geo_Exposure_Gap": abs(pred_man_share - gt_man_share),
                "Geo_JSD": _jsd(pred_geo_dist, gt_geo_dist),
                "Category_Exposure_JSD": _jsd(pred_cat_dist, gt_cat_dist),
                "Unique_Categories_Surfaced": unique_cats_10,
            }
        )
    fair_df = pd.DataFrame(fair_rows)
    fair_df.to_csv(e_dir / "fairness_audit.csv", index=False, float_format="%.6f")

    # 5. Ablation chart.
    hyb_abl = pd.read_csv(e_dir / "hybrid_ablation.csv")
    sas_abl = pd.read_csv(e_dir / "sasrec_ablation.csv")
    _plot_ablations(hyb_abl, sas_abl, e_dir / "ablation_chart.png")

    # 6. Qualitative Case Studies (1 success + 1 error analysis).
    names = poi_meta["name"].astype(str).to_numpy()
    cats = poi_meta["category"].astype(str).to_numpy()

    def _describe_poi(p_idx: int) -> dict[str, Any]:
        if p_idx < 2 or (p_idx - 2) >= num_catalog:
            return {"poi_idx": int(p_idx), "name": "OOV Venue", "category": "Unknown"}
        pos = p_idx - 2
        return {"poi_idx": int(p_idx), "name": str(names[pos]), "category": str(cats[pos])}

    ltr_preds = preds_map["ltr_lgbm"]
    pop_preds = preds_map["popularity"]
    hyb_preds = preds_map["hybrid"]
    seq_preds = preds_map["sequential"]

    success_idx = None
    error_idx = None
    for idx in range(len(targets)):
        tgt = int(targets[idx])
        if tgt < 2 or int(seq_lens[idx]) < 4 or not is_manhattan[idx]:
            continue
        stops = [int(p) for p in test_seq_df.iloc[idx]["poi_seq"][:-1]]
        if any(p < 2 for p in stops):
            continue
        if (
            success_idx is None
            and int(ltr_preds[idx, 0]) == tgt
            and int(pop_preds[idx, 0]) != tgt
            and int(hyb_preds[idx, 0]) != tgt
        ):
            success_idx = idx
        if (
            error_idx is None
            and tgt not in set(int(x) for x in ltr_preds[idx, :10])
            and int(ltr_preds[idx, 0]) >= 2
        ):
            error_idx = idx
        if success_idx is not None and error_idx is not None:
            break

    case_studies: dict[str, Any] = {}
    for label, idx in [("success_case", success_idx), ("error_case", error_idx)]:
        if idx is None:
            continue
        row = test_seq_df.iloc[idx]
        stops = [_describe_poi(int(p)) for p in row["poi_seq"][:-1]]
        case_studies[label] = {
            "trail_id": str(row["trail_id"]),
            "user_id": int(row["user_id"]),
            "history_stops": stops,
            "ground_truth": _describe_poi(int(targets[idx])),
            "top3_predictions": {
                "popularity": [_describe_poi(int(p)) for p in pop_preds[idx, :3]],
                "sequential": [_describe_poi(int(p)) for p in seq_preds[idx, :3]],
                "hybrid": [_describe_poi(int(p)) for p in hyb_preds[idx, :3]],
                "ltr_lgbm": [_describe_poi(int(p)) for p in ltr_preds[idx, :3]],
            },
        }
    save_json(case_studies, e_dir / "case_studies.json")

    print("Saved statistical_tests.csv, slice_evaluation.csv, beyond_accuracy.csv, case_studies.json, and 3 plots.")
    print("\n--- Statistical Tests (NDCG@10) ---")
    print(stat_df[stat_df["metric"] == "NDCG@10"].to_string(index=False))
    print("\n--- Beyond Accuracy ---")
    print(beyond_df.to_string(index=False))


if __name__ == "__main__":
    run_statistical_audit()
