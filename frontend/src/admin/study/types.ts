// Shapes of the /admin/placement-study responses (backend/app/services/admin_reports.py). The
// generated client types these routes as Record<string, unknown>; these name what they hold.
export type Pair = [number | null, number | null];

export type Scores = {
  n: number;
  n_positives: number;
  placed_rate: number | null;
  pr_auc: number | null;
  pr_auc_bootstrap_se?: number | null;
  roc_auc: number | null;
  f1: number | null;
  precision: number | null;
  recall: number | null;
  threshold: number | null;
  accuracy: number | null;
  accuracy_all_not_placed: number | null;
  brier: number | null;
  balanced_accuracy: number | null;
  mcc: number | null;
  tp: number | null;
  fp: number | null;
  fn: number | null;
  tn: number | null;
  ci95?: Record<string, Pair>;
};

export type GridWarning = { arm: string; param: string; value: unknown; edge: string; action: string; round?: number };

export type Diagnostics = {
  feature_dimension: number;
  tfidf_vocabulary: Record<string, number>;
  svd_explained_variance: Record<string, { components: number; explained_variance: number }>;
  pca_explained_variance: Record<string, { components: number; explained_variance: number }>;
  embedding_coverage: Record<string, { kind: string; value: number | null }>;
};

export type Arm = {
  arm: string;
  kind: "cell" | "reference" | "control";
  representation: string | null;
  classifier: string | null;
  is_serving_cell: boolean;
  params: Record<string, unknown> | null;
  threshold: number | null;
  validation: Scores | null;
  test: Scores | null;
  test_scenarios: Record<string, Scores | null>;
  validation_rank: number | null;
  test_rank: number | null;
  feature_dimension: number | null;
  model_size_bytes: number | null;
  timings: { representation_fit_seconds?: number; classifier_fit_seconds?: number; inference_seconds_per_1000?: number } | null;
  diagnostics: Diagnostics | null;
  grid_edge_warnings: GridWarning[];
  config_hash: string | null;
  finished_at: string | null;
};

export type Study = {
  data_provenance: string;
  banner: string;
  model_version: string | null;
  protocol: Record<string, string>;
  sample_sizes: { rows: Record<string, number> | null; positives: Record<string, number> | null };
  serving_rank: { validation_rank?: number; test_rank?: number; test_pr_auc?: number; test_pr_auc_ci95?: Pair; test_roc_auc?: number; test_roc_auc_ci95?: Pair; validation_pr_auc?: number; validation_pr_auc_se?: number; test_n_positives?: number };
  data: Record<string, unknown> & { split_counts?: Record<string, number>; split_positives?: Record<string, number> };
  n_arms_done: number;
  arms_missing: string[] | null;
  similarity_ablation: string | null;
  serving_cell: string | null;
  serving_statement: string | null;
  serving_status: string | null;
  selection_role: string | null;
  explanation_fidelity: Record<string, unknown> | null;
  serving_paired_difference: { difference: number; ci95: Pair; p: number; p_holm: number } | null;
  serving_best_by_test: string | null;
  serving_registered: { threshold: number | null; validation_precision: number | null; validation_recall: number | null; calibration: Record<string, unknown> | null; data_gate_status: string | null; artifact_sha256: string | null } | null;
  scenarios: Record<string, string>;
  grid_edge_warnings: GridWarning[];
  ceiling: { pr_auc: number | null; roc_auc: number | null; source: string } | null;
  reproducibility: {
    seed: number | null;
    config_hash: string | null;
    config: Record<string, unknown> | null;
    first_arm_finished_at: string | null;
    last_arm_finished_at: string | null;
    fit_seconds_total: number | null;
    arm_environments: { python: string; platform: string; libraries: Record<string, string | null> }[];
    arms_without_environment: string[];
    aggregated_with: { python: string; platform: string; libraries: Record<string, string | null> } | null;
    aggregated_at: string | null;
  } | null;
  arms: Arm[];
};

export type SweepPoint = { threshold: number; precision: number | null; recall: number | null; f1: number | null; n_flagged: number };

export type Curves = {
  roc: { fpr: number[]; tpr: number[] };
  pr: { precision: number[]; recall: number[] };
  calibration_bins: { lower: number; upper: number; n: number; mean_predicted: number; observed_rate: number }[];
  threshold_sweep: SweepPoint[];
  confusion_matrix: { tp: number; fp: number; fn: number; tn: number };
  top_false_positive_ids: string[];
  lowest_false_negative_ids: string[];
};

export type CellDetail = { data_provenance: string; banner: string; cell: Record<string, unknown>; curves: Curves };

export type PairStat = { difference: number; ci95: Pair; p: number; p_holm: number };
export type ComparisonMatrix = { data_provenance: string; banner: string; scenario: string; pairs: ({ a: string; b: string } & Record<"pr_auc" | "roc_auc", PairStat>)[] };

export type LearningPoint = { fraction: number; n_train: number; n_train_positives: number; validation_pr_auc: number | null };
export type LearningCurves = { data_provenance: string; banner: string; metric: string; arms: Record<string, LearningPoint[] | null> };

export type ModelRecord = {
  id: string;
  version: string;
  status: string;
  data_gate_status: string;
  data_provenance: string;
  gate: { display_status?: string } | null;
  promotion_checklist: { item: string; passed: boolean; detail?: string }[] | null;
  promoted_at: string | null;
};
