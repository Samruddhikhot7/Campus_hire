# Placement study (SIMULATION MODE)

> **SIMULATION: synthetic data, labels are simulated, not real placements.** Nothing here is
> evidence of how the system performs for real students.

## Data

| Dataset (data/datasets/, gitignored) | Rows | Use |
|---|---|---|
| `ubs_simulation_train` | 20,000 + `split_manifest.json` | train 17,000 / validation 3,000 |
| `ubs_simulation_test` | 4,000 | test |

* **Provenance.** Both datasets are registered with provenance `synthetic`, label
  `ubs_placed (simulated)` and consent basis `synthetic: no persons`. The registry is in the
  `datasets` table (`make datasets-register`).
* **Split.** The split is the manifest's, used exactly. It is never re-split.
* **Forbidden files.** `label_generation_audit.json` and `source_trace.json` are never
  opened. A test enforces this.
* **Loader.** The loader is `ml/data/synthetic_ubs.py`.
* **Model text.** Name, e-mail, phone, college, school, city and state are masked
  (`ml/data/masking.py`). The education lines stay.
* **Academics.** Academic values are the résumé's own stated values (unverified). No other
  academic source exists.

## Arms

| Kind | Arms |
|---|---|
| Text cells (12) | {tfidf, word2vec, tfidf_word2vec, tfidf_bert} × {logreg, random_forest, svc} |
| Reference | majority, structured__logreg, structured__gradient_boosting, hybrid__logreg |
| Control | shuffled__tfidf__logreg (shuffled training labels) |

* **Representations:**
  * Word2Vec is pretrained GoogleNews 300-d.
  * tfidf_word2vec is SVD 256 + IDF-weighted Word2Vec.
  * tfidf_bert is SVD 256 + frozen bert-base-uncased, PCA 128, with cached embeddings.
* **Random Forest:** 500 trees, `class_weight: balanced_subsample` (config `random_forest`), grid
  over `max_features` and `min_samples_leaf`. `min_samples_leaf` is widened past an edge; the
  categorical `max_features` has no edge.
* **Structured features:**
  * median imputer + scaler;
  * missing indicators for the academic fields;
  * one-hot branch and graduation year;
  * a binary skill vocabulary (min_df 5).

  All of these are fitted on train inside the Pipeline.
* **Similarity features:** not evaluated on synthetic data, because there is no job posting.

## Protocol

* Fit on train, tune on validation (PR-AUC) and choose the F1 threshold on validation.
  The test split is scored **once** per cell and scenario, and a guard enforces it.
* **Scenarios:**
  * (a) academics as stated;
  * (b) academics removed from the features and the text;
  * (c) 30% of test résumés with academics removed (seeded).

  (b) and (c) are applied to the model trained in (a).
* **Metrics:** PR-AUC, ROC-AUC, F1, precision and recall at the threshold, and Brier score,
  with 2,000-resample bootstrap 95% intervals and the number of positives. Accuracy is shown
  only beside the all-not-placed baseline.
* **Comparisons:** paired bootstrap on the test split, two-sided p, Holm-corrected.
* Model selection follows [model_selection.md](model_selection.md).

## Run

```
make placement-study-embed     # BERT embeddings (resumable, about 4 h on CPU)
make placement-study           # all arms (resumes from cache; CELLS=a,b for a subset)
make placement-study-select    # register the serving cell (refit, calibration); rule as information
make placement-study-latency   # BERT encoding time of new résumés (DEVICE=cuda on a GPU)
make placement-study-explain   # the serving cell's explainer (docs/explain.md)
make placement-study-register  # import the serving cell's record into model_registry
```

An arm's results are reused while its config hash is unchanged. The hash leaves out
`output_dir` and `serving`, and counts the `random_forest` section only for Random Forest arms.
So `CELLS=tfidf_bert__random_forest make placement-study` re-runs one cell without touching
the others.

## Outputs

`results/placement_study/` contains:
* summary.json, report.md, per_cell_validation.csv, comparison_matrix.json and selection.json;
* one folder per arm (cell.json, curves.json, scores.npz);
* models/ (the serving cell's artifact, explainer and registry record).

Every file carries `data_provenance: "synthetic"`.

Each arm's cell.json also records `diagnostics` (TF-IDF vocabulary size, SVD and PCA explained
variance, the share of training tokens with a pretrained word vector, feature dimension), the
`seed` and the `environment` (Python and library versions) it ran with. Arms cached from before
this was added have none until re-run. summary.json adds `reproducibility` (seed, config
and its hash, run times, environments) and `ceiling`: an optional reference line for the admin
forest plot, taken from the config key `ceiling` only when it names a `source`. It is never
taken from the dataset's audit files and is not part of any arm's config hash. The admin
dashboard reads all of these ([admin_dashboard.md](admin_dashboard.md)).
`python -m ml.placement_study.run --provenance synthetic --aggregate-only` (no retraining) rewrites
summary.json and report.md from the cached arms.

## Serving

* **Screening first.** `POST /api/v1/predictions` runs only when the résumé's match reaches the
  fixed similarity threshold of 0.25, and every answer carries `scope_note`; see
  [workflow.md](workflow.md#step-4-screening).
* `POST /api/v1/predictions` serves the promoted serving cell, the only registered model. The serving default is
  `serving_choice`, the cell fixed by project decision; see
  [model_selection.md](model_selection.md#serving-cell-project-decision).
* **Asynchronous for BERT.** A model with the BERT step needs the résumé text's embedding.
  * The API asks ml-service whether it is cached (`POST /placement/embedding`). The cache is
    keyed by SHA-256 of model version and text.
  * If it is cached, the answer comes at once (200, `status: "ready"`).
  * If not, the prediction is stored `pending` and an embedding job goes on the `embeddings`
    queue. The API answers **202** with `prediction_id`, `job_id` and a `Location` header.
  * The `embedding-worker` service has ml-service compute the embedding (once per text: a
    second job finds it cached), scores the résumé and marks the prediction `ready`, or
    `failed` with an error code.
  * `GET /api/v1/predictions/{id}` answers `pending`, `ready` or `failed`. Every state carries
    model_version, data_gate_status, data_provenance and the banner.
* **Explanation.** `GET /api/v1/predictions/{id}/explanation` gives SHAP over résumé sections
  through the serving pipeline and a companion model with its fidelity. It is computed on
  demand by the `explain-worker`; see [explain.md](explain.md).
* **Weights.** `bert-base-uncased` is baked into the ml-service image at the revision pinned
  in the config and the registry record (`infra/docker/ml.Dockerfile`). It is loaded with
  `local_files_only`, so there is no download at runtime.
* **Latency** is measured by `make placement-study-latency` and reported in report.md. The
  last run: median 0.45 s, p90 0.92 s per résumé on a 6-thread Ryzen 5 5600H CPU. No GPU was
  available, so no GPU time was measured.
* The record is built from the parsed résumé only (`ml/placement_study/real_record.py`).
  Résumé fields the generator had but the parser does not produce are left to the training
  imputer:
  * max problems solved;
  * rating;
  * positions;
  * coursework.

  The response lists them under `approximations`.
* The response carries:
  * the label, the calibrated probability and its interval, and the band;
  * the threshold, with the precision and recall there;
  * the placed rate and n_positives;
  * academics_used and academics_source;
  * data_gate_status "passed (synthetic: not evidence for real students)" and the gate
    criteria that are not met;
  * data_provenance "synthetic", model_version and the banner.
