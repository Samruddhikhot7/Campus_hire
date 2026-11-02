# Model selection (placement study)

> SIMULATION: synthetic data, labels are simulated, not real placements.

## One served model (project decision)

* **Fixed, not selected.** The project serves and registers ONE model, the serving cell
  `tfidf_bert__random_forest` (`serving.cell` in `configs/placement_study.yaml`, CLAUDE.md
  rule 10). Its registry record is named `serving_choice`.
* **No other model is registered or promoted.**
  * The former candidates `rule_winner` and `best_of_12` (and their earlier name `overall`)
    are retired by migration 0008: status `retired`, `metrics.retirement.reason` "removed by
    project decision". Their rows are kept.
  * Importing a placement-study record with another name is refused.
* **The study stays.** The 12 cells and the reference arms are still run, stored and shown in
  every table of report.md.

## Chosen model: the serving cell against the study

report.md ("Chosen model: the serving cell"), the registry record (`metrics.chosen_model`)
and `GET /api/v1/admin/models/candidates` show the serving cell:

* **Ranks.** Its rank by validation PR-AUC and by test PR-AUC among the 12 cells and the
  reference arms (16 arms; the shuffled-label control is excluded).
* **Tie test.** Whether it is statistically tied with the best arm by test PR-AUC:
  * paired bootstrap over test rows (scenario a, the same resamples for both arms);
  * two-sided p, Holm-adjusted over all pairs;
  * tied when the adjusted p ≥ 0.05.
* **Statement.** Exactly one of:
  * "The serving cell has the highest test PR-AUC of the 12 cells and the reference arms."
  * "The serving cell is statistically tied with the best arm, X (paired bootstrap,
    Holm-adjusted p >= 0.05)."
  * "The serving cell is behind the best arm, X (paired bootstrap, Holm-adjusted p < 0.05)."
* **Wording.** The serving cell is never called "best" unless it is the best or tied with
  the best.

## The written selection rule (information only)

`ml/placement_study/select.py` still computes this rule on every study. Its outcome is written
to `selection.json` and report.md as information, and it registers nothing.
`tests/test_placement_study.py::test_selection_rule_with_a_deliberate_tie` tests it. It was
fixed before any test-split result was seen.

* **Data.** Validation split only (scenario a). Metric: validation PR-AUC with its bootstrap
  standard error (SE) from `bootstrap.validation_samples` resamples, with a fixed seed.
* **Pool.** The 12 text cells and the reference arms structured__logreg,
  structured__gradient_boosting and hybrid__logreg. The majority baseline and the
  shuffled-label control are excluded. The same rule is also shown for the text cells only.
* **Rule.**
  1. Find the arm with the highest validation PR-AUC (the *best*).
  2. Every arm whose validation PR-AUC is at least best − SE(best) is **tied** with it.
  3. Choose the **simplest** tied arm:
     * first, structured-only logistic regression;
     * then by classifier: logistic regression < SVC < Random Forest < gradient boosting;
     * then by representation: TF-IDF < Word2Vec < TF-IDF + Word2Vec < TF-IDF + BERT < hybrid.

## Registering the serving cell

`make placement-study-select` does the following:

* **Refit.** The serving cell is refitted on **train** with its selected hyper-parameters. The
  refit must reproduce the study's validation scores to 1e-6, or registration stops.
* **Calibrate.** Sigmoid calibration is fitted on **validation**
  (`CalibratedClassifierCV(FrozenEstimator(...))`).
* **Threshold.** The threshold maximises F1 on the calibrated validation probabilities. The
  record stores the precision and recall at it.
* **Calibration report.** The report gives:
  * the Brier score on validation (in-sample for the calibrator);
  * the Brier score on test, with an interval, and the calibration curve on test.

  The test probabilities are the validation-fitted sigmoid applied to the study's stored test
  scores, so the test split is not scored again.
* **Interval.** The per-prediction interval comes from Platt fits on bootstrap resamples of
  the validation scores.
* **Saved model.** One fitted sklearn Pipeline in
  `results/placement_study/models/serving_choice.joblib`.
  * Its registry record has status **candidate** and carries the validation and test scores,
    the chosen-model comparison and the pinned `bert-base-uncased` repository and revision.
  * ml-service refuses an artifact whose loaded BERT does not match the pin.
* **Leakage audit,** with the rules of `configs/placement.yaml`:
  * the splits are disjoint;
  * no field is an excluded attribute or is named like the outcome;
  * no text contains an offer word.
* **Explanation.** `make placement-study-explain` builds the serving cell's explainer; see
  [explain.md](explain.md).
* **Promotion.** Nothing is promoted automatically. An admin promotes with
  `POST /api/v1/admin/models/{id}/promote`.
  * Only the serving cell can be promoted.
  * Its promotion checklist must pass: data gate, calibration, leakage audit and explanation
    fidelity.

## Hyper-parameters

* **Search.** Grids are searched on validation PR-AUC.
* **Grid edges.** A selection on the edge of a grid is logged, and the grid is widened in that
  direction (`widening.max_rounds` times, at most). The cell's search is then re-run. Every
  remaining edge selection is listed in the report under "Grid-edge warnings".
