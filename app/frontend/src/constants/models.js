export const MODEL_OPTIONS = [
  {
    value: "ltr_lgbm",
    label: "ltr_lgbm — Two-Stage Ranker (LightGBM v2, Best)",
    badge: "ltr_lgbm · Two-Stage Ranker v2",
    description:
      "5-channel retrieval + 30-feature LightGBM LambdaRank with TreeSHAP explanations.",
  },
  {
    value: "transition_graph",
    label: "transition_graph — POI Transition Graph + Habits (v2)",
    badge: "transition_graph · Transition Graph v2",
    description:
      "Directed POI-to-POI flow graph with personal revisit frequency (PIF) & time slots.",
  },
  {
    value: "st_sasrec_plus",
    label: "st_sasrec_plus — Spatio-Temporal Transformer (v2)",
    badge: "st_sasrec_plus · ST-Transformer v2",
    description:
      "Upgraded SASRec with pairwise distance/time bias, target-hour rotation & LA-Softmax.",
  },
  {
    value: "coserec",
    label: "coserec — Contrastive Sequence Transformer (v2)",
    badge: "coserec · Contrastive Seq v2",
    description:
      "Length-adaptive contrastive learning built for short NYC check-in trails.",
  },
  {
    value: "lightgcl",
    label: "lightgcl — SVD Graph Collaborative Filtering (v2)",
    badge: "lightgcl · SVD Graph CF v2",
    description:
      "LightGCN + truncated SVD contrastive view to surface long-tail venues.",
  },
  {
    value: "hybrid",
    label: "hybrid — Weighted Multi-Model Blend (v1)",
    badge: "hybrid · Weighted Blend v1",
    description:
      "Weighted linear blend of SASRec v1, TF-IDF Content, BPR-MF, and spatial proximity.",
  },
  {
    value: "hybrid_rrf",
    label: "hybrid_rrf — Rank Fusion Blend (RRF, v1)",
    badge: "hybrid_rrf · Rank Fusion v1",
    description:
      "Combines model rankings via Reciprocal Rank Fusion across four signals.",
  },
  {
    value: "sequential",
    label: "sequential — Basic Sequence Transformer (SASRec v1)",
    badge: "sequential · SASRec v1",
    description:
      "2-layer causal self-attention over recent check-in history.",
  },
  {
    value: "sequential_cl",
    label: "sequential_cl — Contrastive Sequence (CL4SRec v1)",
    badge: "sequential_cl · CL4SRec v1",
    description:
      "SASRec v1 with random crop, mask, and reorder contrastive views.",
  },
  {
    value: "cf_bpr",
    label: "cf_bpr — Matrix Factorization (BPR-MF, v1)",
    badge: "cf_bpr · Matrix Factorization v1",
    description:
      "Classic user-venue collaborative filtering trained with pairwise BPR loss.",
  },
  {
    value: "content_based",
    label: "content_based — Category & Name Similarity (TF-IDF, v1)",
    badge: "content_based · TF-IDF Content v1",
    description:
      "Matches venue categories and names to recent stops using TF-IDF + distance.",
  },
  {
    value: "popularity",
    label: "popularity — Nearby & City Popularity (v1)",
    badge: "popularity · Local & Global Pop v1",
    description:
      "Ranks venues by global check-in count and local popularity within 3 km.",
  },
];

const MODEL_MAP = Object.fromEntries(MODEL_OPTIONS.map((m) => [m.value, m]));

export function getModelMeta(modelKey) {
  return (
    MODEL_MAP[modelKey] || {
      value: modelKey,
      label: modelKey,
      badge: modelKey,
      description: "",
    }
  );
}

export const ROUTING_LABELS = {
  ltr_v2_full: "ltr_v2_full · Full 2-Stage",
  switching_cold_trail: "switching_cold_trail · Cold User + Trail",
  switching_cold_gps: "switching_cold_gps · Cold GPS Only",
};

export function getRoutingLabel(routingMode) {
  return ROUTING_LABELS[routingMode] || routingMode;
}
