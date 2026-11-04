# AI Campus Placement System: project rules

## Purpose
Company-specific résumé screening, placement readiness or prediction, SHAP explanations,
skill recommendations and feedback analytics. Final-year engineering project.
The approved design is in docs/architecture.md. Follow it; propose changes, do not drift.

## Source of truth (when instructions conflict)
1. The latest functional requirements from the project owner (currently the 2026-11-02 update,
   recorded in docs/architecture.md, "Requirements update 2026-11-02").
2. This file.
3. docs/architecture.md.
4. Earlier task prompts.
5. Existing code and older docs.

A newer requirement replaces only what it contradicts. Every unrelated architectural,
security, privacy and ML-methodology rule stays in force.

## Non-negotiable rules
1. SYNTHETIC DATA is allowed only in labelled SIMULATION MODE.
   - Every dataset has a provenance field, "real" or "synthetic". Synthetic datasets live in
     data/datasets/ubs_simulation_train and data/datasets/ubs_simulation_test/ and are registered with provenance = "synthetic".
   - Every experiment, model, prediction, explanation, API response, chart and report derived
     from synthetic data carries data_provenance = "synthetic" and shows a visible banner:
     "SIMULATION: synthetic data, labels are simulated, not real placements".
   - Synthetic and real results never share a table, and synthetic results are never described
     as real-world accuracy.
   - Real and synthetic data are never combined in one training set.
   - Tiny test fixtures stay in tests/fixtures/ (watermarked FIXTURE) for automated tests only.
   - Every runner requires an explicit --provenance synthetic or --provenance real and refuses
     to start without it.

2. Real student data never enters git. data/ is gitignored. Datasets are registered with a
   SHA-256 fingerprint, consent basis and label definition.
3. Leakage control. Every fitted component (vectoriser, scaler, SVD, PCA, imputer, calibrator)
   lives in an sklearn Pipeline fitted on training folds only. Splits are group-aware
   (StratifiedGroupKFold: duplicates and team projects stay together). Placement uses a
   time hold-out by batch. Serving code contains no .fit() call.
4. Sensitive attributes (gender, category, region, disability) are never collected, stored,
   displayed or used as model inputs (fairness was removed from scope on 2026-11-01; see the
   note at the top of docs/architecture.md). If they are ever reintroduced, they live only in
   database schema `audit` and the API database role cannot read it.
5. Metrics. Never report accuracy alone. Report PR-AUC, ROC-AUC, F1 or macro-F1 with 95%
   bootstrap intervals and the number of positives. Do not hard-code targets such as 95% or 81%.

6. Data gate. Probabilities are served only if the model passed the gate (>=150 positives
   overall, >=30 in the hold-out, >=10 positives per predictor). On synthetic data the gate can
   pass; its status is then "passed (synthetic: not evidence for real students)". On real data
   with too few positives, serve the readiness score instead, labelled indicative. Every ML
   response carries model_version, data_gate_status and data_provenance.
7. PII. Mask name, e-mail and phone before text reaches any model or any log.
8. Honesty. Never invent data, results, citations or job descriptions. If real data is missing,
   build the code path, test it on a FIXTURE, and stop with a clear note of what is needed.

9. Binary predictions. A placed / not placed call uses a threshold chosen on validation data
   only (maximising F1). Wherever the call is shown, also show the model's precision and recall
   at that threshold, the placed rate and the number of positives. Never show accuracy without
   the predict-everyone-not-placed baseline beside it. Student screens (owner, 2026-11-04) lead
   with the placement probability and state the call only as the probability's position against
   the model's decision threshold, never "rejected", "fail" or "not yet likely". Below the
   similarity threshold they say the threshold has not been met and no placement prediction was
   generated; when the data gate is not passed they show the indicative readiness score, labelled
   "not a placement probability".

10. One serving model. The project serves tfidf_bert + random_forest (config: serving.cell). The
    12-cell study still runs and every cell is shown on the admin page, but no other model is ever
    registered or promoted. Its threshold and calibration are chosen on validation data only. Never
    call the serving cell "best" unless the study shows it is best or tied with the best.

11. Fixed similarity threshold. The similarity threshold is 25 out of 100 (0.25 on the stored
    0-to-1 scale) for every posting. It is a project-owner policy value, not validated against
    human fit ratings, and responses say so. It is not per posting and not admin-editable; no
    other default exists. The comparison is score >= 0.25 on the unrounded stored score; the
    score is shown to students as floor(100 × score), so a shown 25 always means passed.
    - Below 25: no placement prediction is made or stored. Show why the score is low, matched,
      missing and weakly evidenced skills, the skills to focus on and improve, and job-specific
      suggestions, and let the student update the résumé and analyse again.
    - At 25 or above: run the existing placement workflow (rule 6 data gate, rule 9, rule 10),
      SHAP explanations when available, and skill recommendations.
    - The threshold gates serving only. It never filters training or evaluation rows.

12. Two kinds of "application". Keep them apart in code, tables and wording:
    - Student application (table `student_applications`): a student applies to a published
      posting in the app. It has no outcome and is never a training label. Only these appear
      in admin applicant lists; running an analysis alone never creates one.
    - Placement outcome record (table `applications`): a verified selected / rejected outcome
      imported from placement-office records. Only these become training labels. The Apply
      workflow never reads or writes this table.
    - The application's current qualification is the threshold result of its latest analysis.
      Analyses are append-only: a re-analysis adds a row and never overwrites an earlier one.

13. Résumé files. The student upload (`POST /resumes`) accepts PDF only. The parser keeps its
    DOCX and TXT support, because the college dataset import and the parser evaluation use it.
    Original files are readable only by admin editors, only for students who applied to a
    posting, only with a stated purpose (`X-Purpose`), and every access is audited. Admin
    viewers never get original files or unmasked résumé text. Rule 7 still applies: the
    original file never reaches a model or a log.

14. Development sign-in (`DEV_AUTH_ENABLED`, `X-Dev-*` headers) is for local development and
    tests only. It is not authentication. Settings refuse it when APP_ENV=production, and it
    must never be exposed in production. Real authentication (module M9) must be built and
    verified before any production deployment.

## Terms (use these words, docs/architecture.md "Terminology")
- Similarity score: résumé vs posting, 0 to 1 stored, 0 to 100 shown. Not a probability.
- Similarity threshold: the fixed 25 of rule 11.
- Matched / weakly evidenced / missing skill: a posting skill the student confirmed with
  project, internship or certification evidence / confirmed but only in the skills list / not
  confirmed at all.
- Qualified applicant: a student application whose latest analysis scored >= 0.25.
- Placement probability: the serving model's calibrated output, only when the data gate allows.
- Readiness score: indicative, rule-based (eligibility + skill coverage, fixed published
  weights), served instead of a probability when the gate is not passed. Not a prediction.
- Data gate: the label-volume check of rule 6. It decides probability vs readiness score; it is
  unrelated to the similarity threshold.
- Placement outlook: whichever of probability or readiness score was served.

## Stack (ask before adding anything else)
Python 3.11 · FastAPI · Pydantic · SQLAlchemy + Alembic · PostgreSQL · Redis + RQ ·
scikit-learn · Transformers with frozen `bert-base-uncased` (never MiniLM, no other sentence
model) · Gensim pretrained Word2Vec · SHAP · PyMuPDF / pdfplumber / python-docx / Tesseract ·
React 18 + TypeScript + Vite + Tailwind CSS + React Query + React Router + Recharts ·
Docker Compose · pytest, ruff, mypy, Vitest, Playwright.

## Layout
backend/app (api, core, db, schemas, services) · ml/ (parsing, skills, features, similarity,
role_study, placement, placement_study, data, curation, explain, recommend, feedback) · frontend/ ·
infra/ · docs/ · tests/ (fixtures only here). There is no ml/fairness (removed 2026-11-01).

## Working agreements
- Small commits. Each task ends with `make check` (ruff, mypy, pytest) green and docs updated.
- End every task with three short lists: what you did, what is not done, how to run it.
- Use fixed seeds; save fold assignments and data fingerprints with every experiment.
- Docs describe what is built. Anything designed but not yet built is marked "Proposed, not
  built" until the code lands.
