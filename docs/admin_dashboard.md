# Admin dashboard

The placement office's side of the web app (`frontend/src/App.tsx`, `frontend/src/admin/`), at
`/admin`. It is loaded on demand, so students never download it. Design:
[architecture.md, Admin dashboard design](architecture.md#admin-dashboard-design). The fairness
screen in that design was removed on 2026-11-01 and is not built. Stack: the student dashboard's
stack plus Recharts 3.10.1 for charts. Every call goes through the generated client
(`frontend/src/api/schema.ts`, `make client`) in `frontend/src/admin/client.ts`.

## Roles

| | admin_viewer | admin_editor |
| --- | --- | --- |
| Every screen below | reads | reads |
| Companies, postings, thresholds, skill weights | – | create, edit, archive |
| Shortlist overrides (a reason is required) | – | records |
| Model approve and promote, study run | – | yes |
| Real-data check run, feedback import | – | yes |
| Masked résumé text, profile items, feedback sample comments | not shown | shown |

The API enforces this (`require_admin`, `require_admin_editor`). The interface only hides
controls a role cannot use (`frontend/src/admin/roles.ts`). Students get 403 on every admin
route. `tests/test_admin_roles.py` checks every route in the OpenAPI document for both roles.

## Screens

> **Navigation change approved 2026-11-02 (not built yet).** The screens below will be regrouped
> into five main tabs, reusing every component listed here. See
> [architecture.md, Navigation](architecture.md#navigation-approved-2026-11-02-proposed-not-built).


| Route | Screen | API |
| --- | --- | --- |
| `/admin/overview` | Students, résumés uploaded and parsed, parse-failure rate, analyses, share below each posting's threshold, outlook counts by label, match histograms. Filters: batch (graduation year as stated on the résumé) and company | `GET /admin/overview?batch=&company_id=` |
| `/admin/companies` | Companies (create, edit, archive); postings (title, description, role family, similarity threshold, closing date, visible on or off, status). After each save, the extracted skills: keep, mandatory or preferred, weight, saved as a new version. Version history. A banner says thresholds and weights are unvalidated until the similarity validation has run, and links to its result | `GET/POST/PUT /companies`, `GET/POST/PUT/DELETE /postings`, `POST /postings/{id}/extract-skills`, `GET /postings/{id}/versions`, `GET /admin/similarity-validation` |
| `/admin/shortlist` | Applicants (since step 5, students who applied; the applicant API is `/admin/postings/{posting_id}/applicants`, see [workflow.md](workflow.md#governance-and-conventions)) ranked by match and then outlook, with the breakdown, a reason built from the stored match, the outlook with its interval and its precision and recall at the threshold, the CSV export, and the override log | `GET /admin/shortlist`, `GET/POST /admin/shortlist/overrides` |
| `/admin/students/:id` | Asks for a purpose first (`X-Purpose`, audited). Only students who applied (a `student_applications` row) open; others answer 404. Then the profile (academics "as stated on the résumé"), résumés, matches, outlooks, explanations and the record's audit trail | `GET /admin/students/{id}` |
| `/admin/models` | The 16 panels below | `/admin/placement-study*`, `/admin/models/candidates`, approve, promote, study run |
| `/admin/real-data` | "Run the model on the college dataset" (asks for a purpose). Then counts, vocabulary coverage against the training reference, the score histogram, the number flagged and the rank of each résumé labelled placed. Also the college import report | `POST /admin/real-data-check/run`, `GET /admin/real-data-check`, `GET /admin/college-check` |
| `/admin/feedback` | Aspect-by-sentiment heat map per company or drive, counts, the method and confidence note, sample comments (editors), import form; "no feedback imported" when empty | `GET /admin/feedback/analytics`, `POST /admin/feedback/import` |
| `/admin/governance` | Consent, deletion requests, retention (no job is configured yet: shown as such), annotation progress | `GET /admin/governance` |
| `/admin/operations` | Jobs by type and status, failed jobs, job run and wait times, parser failures by code, weekly drift indicators, audit-log search | `GET /admin/operations`, `GET /admin/jobs/dead-letter`, `GET /admin/audit-log` |
| `/admin/annotate` | The existing annotation, rating, agreement and role-study screens | `/admin/annotations*`, `/admin/experiments` |

## Models and experiments: the 16 panels

All panels read stored study results. Nothing is recomputed in the browser. The one exception
is the threshold explorer, which moves along the saved 101-point sweep and reads the confusion
matrix off it (tp = recall × positives, fp = flagged − tp). All 12 cells and every reference
arm appear in every chart and table. The serving cell is blue (`#2a78d6`); every other arm is
grey. Reference arms are dashed and the control is dotted, so identity never depends on colour
alone.

1. **Serving model** (TF-IDF + BERT + Random Forest, fixed by `serving.cell`): its rank among
   the 12 cells and the reference arms, the report's one-sentence statement, validation PR-AUC
   ± SE, test PR-AUC and ROC-AUC with intervals, the study threshold and the served
   (calibrated) threshold with precision and recall, the paired difference from the best arm,
   and status. The checklist covers data gate, calibration, leakage audit, explanation
   fidelity and a second approver, with approve and promote for editors.
2. **Leaderboard**: sortable; PR-AUC, ROC-AUC, F1, precision, recall, Brier, balanced accuracy,
   MCC (each with its 95% interval), accuracy beside the all-not-placed baseline, and positives.
   It has the scenario selector (a, b, c) and a CSV export that starts with "SIMULATION:
   synthetic data".
3. **Heat map**: 4 representations × 3 classifiers for a chosen metric; value, interval and
   positives are printed in each cell.
4. **Forest plot**: test PR-AUC and ROC-AUC with intervals, scenario selector, chance lines,
   and the optional ceiling from the study config (`ceiling`, with its `source`) only.
5. **ROC curves** and 6. **precision-recall curves** (with the placed-rate line): overlays with
   an arm picker; all arms are on by default.
7. **Threshold explorer**: precision, recall and F1, with the number flagged on its own axis;
   the chosen threshold and a marker moved by slider or keyboard; the confusion matrix updates.
8. **Confusion matrices** of every arm at its chosen threshold.
9. **Calibration curves** and Brier scores with intervals.
10. **Paired comparisons**: row minus column, interval and Holm-adjusted p; * marks p < 0.05.
11. **Learning curves**: validation PR-AUC against training size. The study stores no interval
    for these points, and the panel says so.
12. **Cost**: fit time, inference per 1,000 résumés and model size, each against test PR-AUC.
13. **Representation diagnostics**: TF-IDF vocabulary, SVD and PCA explained variance,
    embedding coverage and feature dimension. Arms run before these were recorded show "not
    recorded" until they are re-run.
14. **Error analysis**: the stored ids of the top false positives and false negatives. Each
    opens the drill-down, which asks for a purpose. Study ids are simulated records, not
    students, so the drill-down says so and fetches nothing.
15. **Reproducibility**: dataset fingerprints, seed, config hash, configuration, library
    versions, run time; "Run again" for editors (`POST /admin/placement-study/run`).
16. **Provenance**: the banner, each dataset's provenance, and rows and positives per split.

With no stored study the page shows "Run the study to see results." Grid-edge warnings stored
with a cell show as a "grid edge" badge beside the arm and as a collapsible list above the
charts.

## Rules

* **Synthetic results** carry the API's banner at the top and a "simulation" badge on each
  chart title. Real-data-check results carry the DEMONSTRATION banner. They never share a chart
  or a page.
* **Every metric** is rendered by `Metric`, which shows its 95% interval or says that none is
  stored. Accuracy is rendered only by `AccuracyCell`, beside the baseline.
* **Every chart** has "View as table" with the same numbers, a text summary for screen readers,
  and a keyboard-reachable plot (Recharts' accessibility layer). Value text on coloured cells
  takes black or white, whichever contrasts more.
* **CSV** exports of synthetic tables start with the line "SIMULATION: synthetic data". The
  shortlist export does this when outlooks are synthetic.
* **Personal data.** The drill-down is not cached after leaving the page (`gcTime: 0`).
  Signing out clears the query cache.

## Tests

* `make web-test`: Vitest (`frontend/tests/unit/admin.test.tsx`). Covers sorting, heat-map
  values, threshold explorer, all 16 panels on the FIXTURE study, every metric with an
  interval, accuracy beside its baseline, empty states, the role matrix on every screen, the
  purpose header and the CSV line.
* `make web-e2e`: Playwright (`frontend/tests/e2e/admin.spec.ts`). Covers creating a company
  and posting and seeing it as a student, changing a threshold, the models page from the
  FIXTURE study with the threshold explorer, an admin viewer having no write or promote
  control, and the real-data check with its banner.
* `pytest tests/test_admin_roles.py tests/test_admin_reports.py`: the role matrix and the
  study report on the FIXTURE results.
* The FIXTURE study results are `tests/fixtures/FIXTURE_study_results/` and
  `FIXTURE_study_api.json`, written by `tests/fixtures/make_study_results_fixture.py` with the
  study's own metric code.

Lighthouse accessibility (12.8.2, run by hand, not in CI): 100 on overview, companies,
shortlist, models (with the real stored study), real-data check, feedback, governance and
operations.
