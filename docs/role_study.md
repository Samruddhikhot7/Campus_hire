# The 12-combination role study (module M4)

```bash
make role-study      # = python -m ml.role_study.run --config configs/role_study.yaml
                     #   then imports results/role_study/results.json into the experiments table
```

Input: the registered role-label dataset (`make role-labels-export`, docs/annotation.md).
The runner refuses a dataset tagged synthetic (CLAUDE.md rule 1), and refuses a fixture path or
a tampered file (ml/datasets.py). With too few labels it writes `results/role_study/report.md`
saying what is missing and exits with status 2. **No synthetic data stands in for missing
labels.**

## Design (docs/architecture.md, "The 12-combination study on real data")

| | |
|---|---|
| Representations | `tfidf` (1-2 grams, English stop words, 5,000 terms, sublinear tf, L2); `word2vec` (pretrained 300-d, mean of known words, L2); `tfidf_word2vec` ([TF-IDF → TruncatedSVD ≤ 50 → L2] + [IDF-weighted Word2Vec mean → L2]); `tfidf_bert` ([same TF-IDF block] + [frozen bert-base-uncased, mean-pooled, 510-token chunks → PCA ≤ 50 → L2]) |
| Extra arm | `word2vec_fold_trained`: Word2Vec trained on the training fold only, labelled "weak by design", not one of the 12 |
| Classifiers | LogisticRegression (balanced), RandomForest (500 trees), SVC (linear and RBF, probability=True), each with an inner 3-fold grid search |
| Tasks | `multilabel` (role suitability, primary analysis; one-vs-rest for LR and SVC, native multi-output RF) and `primary` (single-label primary-role arm, the only one with accuracy) |
| Outer CV | repeated StratifiedGroupKFold 5 × 5, stratified on the primary role |
| Groups | near-duplicates (MinHash over word 5-shingles, confirmed with exact Jaccard ≥ 0.5) and shared distinctive project names, joined by union-find |
| Inner CV | StratifiedGroupKFold(3) on the outer training part only, passed to GridSearchCV as explicit splits |
| Controls | majority class; keyword rules (configs/role_study.yaml, a draft to review); shuffled labels (TF-IDF + LR on permuted labels; must be at chance) |
| Metrics | macro-F1 (primary), balanced accuracy, MCC, per-role recall, log-loss, fit and predict time; accuracy only for the primary arm |
| Intervals | 95% bootstrap over students on the out-of-fold predictions, averaged over repeats |
| Statistics | Friedman across the 12 cells (blocks = 25 outer folds), Wilcoxon signed-rank for all 66 pairs, Holm-adjusted; "no clear winner" unless the best cell beats every other with adjusted p < 0.05 and a difference interval excluding zero |

Leakage: every fitted part (TF-IDF, SVD, PCA, IDF weights, the fold-trained Word2Vec) is a step
of the Pipeline that GridSearchCV clones and refits on each inner split and once on the outer
training part. A test records every fit and checks there is exactly one fit on each outer
training fold and none that includes an outer-test résumé. Pretrained Word2Vec and frozen BERT
learn nothing from the data; BERT vectors are cached by text hash (`bert.cache_dir`).

Multi-label metrics average over the roles that have a positive in the test fold (an absent
role is undefined there, not 0). Roles with fewer than `min_positives_per_role` (10) positives
are reported and left out of the model.

## Outputs (results/role_study/, gitignored because folds.csv lists résumé ids)

`per_fold.csv` (every outer-fold score with seed and dataset sha256), `folds.csv` (fold
assignments), `best_params.jsonl`, `learning_curve.csv`, `summary.json`, `run.json` (config,
seeds, package and model versions), `results.json` (DB import bundle) and `report.md` (sample
size, annotator κ, all tables, the verdict, the learning curve and the caveats). The admin
screen "Models and experiments" (`GET /api/v1/admin/experiments`) shows the latest imported run.

## Before the first real run

1. **Word2Vec vectors.** The default `gensim:word2vec-google-news-300` downloads 1.6 GB once
   into `~/gensim-data` and needs about 4 GB of RAM to load. Alternatively, point
   `representations.word2vec.source` at a local `.bin`/`.kv`/`.txt` file, and set `limit`
   (for example 500000) to load only the most frequent words.
2. **BERT** is read from `data/models/hf/bert-base-uncased` (already downloaded at revision
   86b5e09). Embeddings are computed once per text and cached.
3. **Keyword rules** in configs/role_study.yaml are a draft: they must use the confirmed role
   names and be reviewed.
4. **Runtime** on the real data has not been measured. On the 36-record FIXTURE with small grids,
   the full study takes about 20 s. The real configuration (25 folds, 500-tree forests, full grids,
   1,000 bootstrap samples) will take much longer; `cv.n_jobs` parallelises the grid search.

## Known deviations and notes

- scikit-learn 1.9 deprecates `SVC(probability=True)` (removal planned for 1.11; the pin is
  ~=1.9.1). Its replacement, `CalibratedClassifierCV(SVC())`, needs at least 3 members of every
  class in every calibration fold, which small folds lack, so the study keeps
  `probability=True` as specified and silences only that warning. Revisit before upgrading.
- The Wilcoxon tests on overlapping repeated-CV folds give optimistic p-values. The winner
  rule therefore also requires the bootstrap interval of the difference to exclude zero.
- The learning curve uses repeat 1 only, for TF-IDF + LR and the best cell (configurable).

## Tests

`tests/test_role_study.py` (fixture, about 30 s): the full study end to end; refit once per
training fold (mock-based, all four representations); the shuffled-label control at chance;
refusal of synthetic and missing datasets; identical scores and folds for a fixed seed; metrics
against scikit-learn; κ, α, consensus and disagreement flags; grouping.
`tests/test_annotations_api.py` (integration): saving, permissions, agreement flags, exports,
college loading, experiments import and listing.
