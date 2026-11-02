# Explanations (ml/explain)

> SIMULATION: the registered models are trained on synthetic data. Every explanation of them
> carries data_provenance "synthetic", the banner, and ends with "Learned from simulated
> outcomes."

The serving model is tfidf_bert + Random Forest. It has no readable coefficients, and it works
on SVD and BERT features. So it is explained in two ways, and no explanation ever names an
embedding, SVD or PCA dimension.

## 1. Primary: SHAP over résumé sections (faithful to the real model)

* **Players.** The players are the sections present in the résumé, at most 8 (`ml/explain/sections.py`):
  * education, when present;
  * skills;
  * projects;
  * internships (with experience);
  * certifications;
  * achievements (with positions of responsibility);
  * coding profiles;
  * other: the masked header, summary, hobbies, languages, declaration and similar.

  A heading line starts a section and every line belongs to exactly one player. So all players
  together give back `model_text` exactly.
* **Value of a subset.** The record's `model_text` is rebuilt from only those sections, and
  the **full serving pipeline** gives its calibrated probability:
  * TF-IDF → SVD → L2;
  * BERT → PCA → L2;
  * Random Forest;
  * sigmoid calibration.

  A removed section is absent from the text the model sees. The pipeline reads nothing but
  `model_text`.
* **Baseline.** The output for an empty résumé.
* **Algorithm.**
  * Exact Shapley values (`shap.ExactExplainer`, 2^n evaluations) for 6 or fewer sections;
  * otherwise `shap.PermutationExplainer` with `max_evals` (default 64).

  Both are additive: baseline + contributions = the model's output (tested to 1e-6).
* **What it does not say.** Contributions are of whole sections. They are not word-level or
  skill-level reasons, and not advice on what would change the result. The response says so.
* **Stability.** The FIXTURE test asserts a Spearman correlation of at least 0.6 between seeds
  for an 8-section résumé. The build measures it on the study and stores it in
  `global.sections.stability`.

## 2. Secondary: a companion model (finer detail, stated limit)

* **Model.** Logistic regression on the structured features: résumé-stated academics,
  counts, branch, graduation year and skill flags.
  * It is fitted on the same train split and labels, with the study's `structured__logreg`
    hyper-parameters.
  * Its threshold maximises F1 on validation.
  * It is explained with `shap.LinearExplainer` (log-odds, background of 100 training rows).
* **Fidelity to the serving model** (validation split):
  * the Spearman correlation of the two models' scores;
  * label agreement at their thresholds, beside the agreement a companion flagging nobody
    would reach;
  * Cohen's kappa.
* **Label.** Every companion explanation is labelled "explained by a companion model,
  fidelity = X", where X is the Spearman correlation.
* **Output.** The five largest positive and five largest negative items, each with the
  student's own value. Academic fields are "as stated on your résumé".

## If the serving cell changes (ml/explain/methods.py)

| Serving model | Explanation |
|---|---|
| structured (`structured__*`) | SHAP on the structured features: LinearExplainer or TreeExplainer; fidelity "exact" |
| TF-IDF with logistic regression or a linear SVC | exact coefficient × TF-IDF value per term (raw score) |
| any other text model (Word2Vec, TF-IDF + Word2Vec, TF-IDF + BERT, hybrid, RBF SVC, forests on text) | method 1, plus the companion |

For a hybrid model, removing a section removes it from the text, but the structured block
(read from the same résumé) stays. Its education contribution is then only the text part.

## Build, cache and serve

* **Build (offline).** `make placement-study-explain` builds the explainer bundle of the
  serving cell (`ml/explain/build.py`). Explanations exist only for the serving cell, the one
  registered model. The bundle holds:
  * the fitted companion and its fidelity;
  * the background;
  * the global section importance: mean |contribution| over `explain.global_n` validation
    résumés (0 = all; each needs up to 64 BERT encodings of sub-résumés);
  * the companion's global mean |SHAP|.

  The bundle is stored by SHA-256 in the registry record (`metrics.explanation`). Re-import
  the records with `make placement-study-register`.
* **Endpoint.** `GET /api/v1/predictions/{id}/explanation`:
  * **On demand.** The first request answers **202** (`status: "pending"`, `job_id`) and
    queues a job on the `explain` queue.
  * **Worker.** The `explain-worker` asks ml-service (`POST /placement/explain`) to explain
    the record with the bundle, then stores the result in `explanations`, with
    data_provenance.
  * **Answer.** Then `status: "ready"`, with:
    * the section contributions and their sentences, and the global importance;
    * the companion explanation and its fidelity;
    * the call's threshold, the precision and recall at it, the placed rate and the
      number of positives.
  * **Cache.** Key: SHA-256 of (model version, `model_text` hash). Another prediction of the
    same text by the same model reuses the stored explanation (`cache_hit: true`, no job).
  * **No explanation** for the readiness score or for a prediction that is not ready (409).
* **Promotion.** The serving cell's checklist (`app/services/model_registry.py`) is: data
  gate, calibration, leakage audit, explanation fidelity.
