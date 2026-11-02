# Placement prediction (module M5)

Design: docs/architecture.md, "Placement prediction methodology". Code: ml/placement, the api's
`/predictions` and `/admin/models`, config `configs/placement.yaml`.

## Pipeline

```bash
make students-import FILE=students.jsonl          # verified academics (college records)
make applications-import FILE=applications.jsonl  # outcomes (placement office records)
make placement-dataset   # export from `applications`, register data/datasets/placement_applications
make placement-audit     # leakage audit (also run by training)
make placement-train     # gated training; the run (or the gate failure) goes into model_registry
```

File formats are in `backend/app/services/ground_truth.py`. Every value must come from
verified college or placement-office records.

1. **Dataset builder** (`app/services/placement_dataset.py`): one row per application with a
   verified outcome (selected = 1, rejected = 0; withdrawn and unknown are left out). It uses
   the résumé snapshot dated before the drive and the verified academic record. Features:
   verified academics (CGPA, 10th, 12th, backlogs, branch), experience counts (projects,
   internships, internship months, certifications), coding evidence (repository and
   coding-platform mentions), skill coverage, lexical and semantic similarity, and the
   posting's role family. Sensitive attributes, name, college and city are never features.
   Rows without a drive date, a verified record or a pre-drive snapshot are listed as excluded.
2. **Leakage audit** (`ml/placement/leakage.py`). It fails on:
   - a feature that isn't declared `available: pre_drive`;
   - an excluded or outcome-like feature;
   - a snapshot not dated before the drive;
   - an offer word in the text;
   - the posting's own employer named in the text.
   Other employers' names are warnings.
3. **Data gate** (`ml/placement/gate.py`, thresholds in the config): ≥ 150 positives overall,
   ≥ 30 in the time hold-out (latest batch), ≥ 10 training positives per candidate predictor
   (numeric features plus categorical levels − 1). On failure, the CLI exits with code 3 and
   writes `gate.json`, `report.md` and a `gate_failed` registry record. It says exactly how
   many more positives are needed, per criterion and in total. Nothing is trained for serving.
4. **Gate passed:**
   - **Cross-validation.** An outer StratifiedGroupKFold runs on the development batches.
     Groups keep each student together, along with near-duplicate and shared-project résumés.
     GridSearchCV is nested inside each training part.
   - **Calibration.** Platt (or isotonic) calibration is fitted inside the folds.
   - **Imbalance.** Balanced class weights for LR and RF; `scale_pos_weight` computed inside
     each fit for XGBoost.
   - **Selection.** The chosen model has the best out-of-fold PR-AUC among LR, RF and XGBoost.
     Its F1-optimal threshold is chosen on the same out-of-fold predictions.
   - **Baselines.** Prevalence and CGPA-only.
   - **Experimental arm.** SMOTE-NC creates synthetic minority rows only inside `fit`, so only
     from a training fold. It is labelled experimental and is never chosen.
   - **Hold-out.** The hold-out batch is scored once.
5. **Ablation:** the chosen model without the similarity features, on identical folds and the
   same hold-out, with a paired bootstrap of the difference. An effect is reported only if the
   interval excludes zero.
6. **Metrics** (95% bootstrap over students, with n and n_positives): PR-AUC against
   prevalence, ROC-AUC, Brier, calibration slope and calibration-in-the-large intercept, and
   F1 / precision / recall at the chosen threshold. Accuracy is never computed.
7. **Outputs:** `results/placement/<run>/`: `model.joblib` (the model plus bootstrap replicates
   for per-prediction intervals), `metrics.json`, `model_card.md`, `registry.json`,
   `gate.json` and `leakage_audit.json`.

## Serving: `POST /api/v1/predictions {resume_id, posting_id}`

- **A promoted model exists** (`POST /api/v1/admin/models/{id}/promote`, admin_editor). It is
  refused unless the record is a candidate that passed the gate on non-synthetic data. The
  response carries `probability`, `interval` (2.5–97.5% of the bootstrap replicates), `band`
  (low / medium / high, edges in the config) and `data_gate_status: passed`. It needs a match
  first (`POST /matches`) and a verified academic record. ml-service loads the artifact only
  if its SHA-256 matches the registry.
- **Otherwise** the response is the readiness score, `data_gate_status: failed`, labelled
  **"indicative, not a prediction"**:
  - Eligibility against the posting's hard rules (`eligibility`: `min_cgpa`, `max_backlogs`,
    `branches`, `graduation_years`), checked against the verified record only. With no
    verified record it is `unknown`.
  - score = 100 × (0.7 × skill coverage + 0.3 × share of mandatory skills evidenced). These
    are the published weights in `ml/placement/readiness.py`.
  - The current gate shortfall.

Every response carries `model_version` and `data_gate_status`. Serving code contains no `.fit(`;
a test checks this.

## Status with the real data (2026-10-31)

- No application outcomes have been imported, so the dataset has 0 rows. `make placement-train`
  stops: "150 more positive applications are needed" (overall 150, hold-out 30, and 120 for
  12 predictors). That is recorded as `gate_failed`, and every student gets the readiness score.
- The college export records 3 students placed at UBS. To use them as applications, the UBS
  posting (its real description and drive date), the applications of the other students, and
  the verified academic records are needed.
- The SIMULATED UBS experiment (`make placement-sim`, CLAUDE.md rule 1 exception) is separate.
  Its numbers describe the simulator, and it is never served.

## Tests

`tests/test_placement.py`:
- the gate below, at and above each threshold, and the exact shortfall message;
- the leakage audit catching deliberately bad FIXTURE features;
- refusal of synthetic data;
- the gate-failed acceptance case (nothing trained, "131 more" on the fixture);
- the full gated training path on the fixture with lowered thresholds;
- no accuracy anywhere;
- SMOTE-NC using only training rows;
- the calibration metrics;
- readiness;
- no `.fit(` in serving.

`tests/test_predictions_api.py` (integration):
- readiness responses;
- eligibility from verified records;
- the gate-failed record never being promoted;
- the export using the snapshot dated before the drive;
- a promoted model serving a probability.
