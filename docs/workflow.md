# The application workflow

How the seven steps of the app map to screens and endpoints. All paths are under `/api/v1`.

| Step | Who | Screen | Endpoints |
| --- | --- | --- | --- |
| 1. Add or update a company and its job description | Admin editor | Admin › Companies and postings | `POST /postings`, `PUT /postings/{id}` (new version), `POST /postings/{id}/extract-skills` |
| 2. Upload or update a résumé (PDF only), confirm the profile | Student | Student › 1 and 2 | `POST /resumes`, `GET /jobs/{id}`, `GET`/`PATCH /resumes/{id}/profile` |
| 2a. Apply to a published posting; the analysis runs | Student | Companies → Apply; My Applications | `POST /applications`, `GET /applications`, `GET /applications/{id}`, `POST /applications/{id}/reanalyse` |
| 3. Compare the résumé with the job description | Student | Student › 3 | `POST /matches`, `GET /matches/{id}` |
| 4. Screen on the posting's threshold, then the outlook | Student | Student › 4 | `POST /predictions`, `GET /predictions/{id}` |
| 5. Explain the outlook | Student | Student › 5 | `GET /predictions/{id}/explanation` |
| 6. Skills to focus on and to improve | Student | Student › 6 | `GET /recommendations?resume_id=&posting_id=`, `POST /recommendations/{id}/progress` |
| 7. Admin analysis | Admin | Admin › Placement models, College dataset | `GET /admin/placement-study`, `GET /admin/models/candidates`, `GET /admin/college-check` |

A new posting starts **unpublished**; an admin editor publishes it (`POST /postings/{id}/publish`)
and can unpublish it (`/unpublish`). Postings are entered as the company supplied them; the
app never writes job descriptions.

## Student applications

`app/services/applications.py`, table `student_applications` (CLAUDE.md rule 12). It is never
the `applications` table, which holds verified placement outcomes (training labels).

* **Apply** (`POST /applications {posting_id}`): student role, active consent, a published
  posting (unpublished, closed, archived or unknown: 404, so nothing hidden is revealed), the
  student's latest parsed résumé with a fully confirmed profile. One application per student
  and posting (409 `already_applied`). The application and its first analysis are committed
  together; if the analysis cannot start (for example 409 `profile_not_confirmed`) nothing is
  stored. A stored analysis of the same résumé and posting version that no application holds
  yet is linked rather than repeated. 201, `Location: /api/v1/applications/{id}`.
* **A plain `POST /analyses`** never creates or links an application.
* **Re-analyse** (`POST /applications/{id}/reanalyse`): the latest parsed résumé against the
  posting's current version, which must still be published (else 409 `posting_not_open`). It
  adds a new analysis and moves `latest_analysis_id` (202). If nothing changed since the latest
  analysis (same résumé version, same posting version, not failed), there is nothing new to
  compute: 409 `analysis_unchanged` with that `analysis_id`. After a failure the same inputs
  give a new analysis.
* **History** (`GET /applications/{id}`): the latest analysis in full (the bundle below) and
  `history[]`, every linked analysis newest first, failed ones included, each with its status,
  similarity, outlook kind (`probability` or `readiness`; none below the threshold) and error
  code. Analyses are never rewritten; only the application's pointer moves.
* **Qualification** comes from the latest analysis: `pending`, `qualified` (raw score ≥ 0.25),
  `below_threshold` or `analysis_failed`.
* **Isolation.** A student reads only their own applications; another student's id answers
  404. Admins get 403 on these routes (their applicant views are step 5).
* **Unpublishing** a posting keeps every application made to it.
* **Audit.** `application.create` and `application.reanalyse`; `posting.publish` and
  `posting.unpublish`. `/me/export` includes the applications.

## Step 3: the match

One combined score from 0 to 1 from three signals: skill coverage, TF-IDF cosine and BERT
cosine ([similarity.md](similarity.md)). Every response lists the signals used and says
whether the combination weights are validated.

## Step 4: screening

The similarity threshold is **fixed at 0.25 (25 out of 100) for every posting**
(`app/core/threshold.py`, CLAUDE.md rule 11). It is a project-owner policy value, not
validated against fit ratings; responses say so in `threshold_source`. No setting, environment
variable or admin screen changes it. Posting writes with any other `match_threshold` are refused
with 422 `threshold_fixed`; posting responses return `match_threshold: 0.25` read-only. The
decision compares the **raw** score; `score_100` (rounded down) is for display only, so a shown
25 always means passed. `POST /predictions` makes a prediction only when the résumé's latest
match against the posting's current version is at or above it:

| Situation | Answer |
| --- | --- |
| No match for the current version (none yet, or the posting was edited since) | 409 `match_required` |
| Score below the threshold | 409 `below_match_threshold` with `score`, `score_100`, `threshold`, `threshold_source`, `threshold_policy`, `match_id` and `recommendations_url`. Nothing is stored |
| Score at or above the threshold | The outlook: 200, or 202 while BERT runs ([placement_study.md](placement_study.md#serving)) |

Below the threshold, the student sees the match breakdown and the recommendations instead.

The outlook is the promoted serving cell (`tfidf_bert__random_forest`) when it is in
production. Otherwise it is the indicative readiness score ([placement.md](placement.md)).

**Scope note.** The serving model was trained on a simulated outcome for one company
(UBS-style) and has no company features. Every answer it gives carries `scope_note`, which
names the posting's company. The note says the output means overall profile strength learned
from simulated outcomes, not that company's decision. The student screen shows the note under
the simulation banner, and the explanation response repeats it.

## Step 6: recommendations

Method 1 (posting gap) and Method 2 (model what-if, asynchronous): see
[recommend.md](recommend.md). Below the fixed threshold the response has status
`below_threshold` and still lists the skills to focus on. Every response with a posting also
has `skill_categories` (matched, weak, missing) and `job_suggestions`.

## Step 7: admin analysis

The admin dashboard's screens, roles and the 16 panels of the models page are described in
[admin_dashboard.md](admin_dashboard.md).

* **Placement models.** This screen shows:
  * the serving model's registry record, gate and promotion checklist;
  * every arm of the placement study, read from `results/placement_study/summary.json`
    (mounted read-only into the api container). This covers the 12 cells, the reference arms
    and the shuffled-label control.

  For each arm it shows:
  * validation PR-AUC ± bootstrap SE;
  * test PR-AUC, ROC-AUC and F1 with 95% intervals;
  * precision and recall at the validation-chosen threshold;
  * accuracy beside the all-not-placed baseline;
  * the number of positives and the ranks.

  Every panel carries the simulation banner. The serving cell is described only by the
  study's own statement (tied with the best arm, in the current results).
* **College dataset.** This screen shows the import quality report of the real college export
  (`make college-import`, `data/results/college_2026_import/quality_report.json`):
  * record count;
  * the label definition and its positives;
  * the data gate;
  * branch and year counts;
  * quality flags.

  Record ids are left out. It is `data_provenance: "real"`, shown on its own, and never
  combined with the simulated results.

## The analysis bundle (POST /analyses)

One analysis covers one résumé version and one posting version (`app/services/analyses.py`,
table `analyses`).

* **Requirements.** It needs the student role, active consent (`POST /me/consents` for policy
  `draft-2`, which adds sharing with the placement office when applying) and a confirmed profile: every item and every skill. Otherwise the answer is 409
  "confirm your profile first".
* **Threshold policy.** Analyses made before 2026-11-02 keep `threshold_policy: legacy` and
  their stored gate (the per-posting or 0.5 threshold of the time). They are never reused or
  rewritten: the same résumé and posting version now get a new `fixed_0.25` analysis.
* **Idempotent.** The same masked text with the same confirmed profile, against the same posting
  version, returns the stored analysis (200). A new analysis answers 202 with a Location header.
* **Failed analyses are kept** (migration 0013). A failed run keeps `status: failed` and a short
  error code in `error` (for example `ml_unavailable`; never a trace or a message). A retry adds
  a new row beside it; the unique key leaves failed rows out.
* **The job** runs on the `predict` queue:

  | Stage | What it does | Statuses |
  | --- | --- | --- |
  | S1 profile | The confirmed profile | ready |
  | S2 match | The three signals, the combined score, matched and missing skills; weights flagged "unvalidated" | ready |
  | S3 gate | The raw score against the fixed 0.25, with `score_100`, `threshold_source` and `threshold_policy: fixed_0.25` | ready |
  | S4 predict | The serving model (BERT on the embeddings queue) | pending, ready, failed, skipped_below_threshold |
  | S5 explain | `POST /analyses/{id}/explain`, or automatic with `EXPLAIN_AUTO=true` | waiting, available, pending, ready, not_available, skipped_below_threshold |
  | S6 recommend | Method 1 at once, Method 2 on the recommend queue | ready, pending, below_threshold |

* **Below the threshold** the bundle has `below_threshold: true` and the message "Not a close
  match for this role yet…". It shows the match breakdown and Method 1 recommendations. The S3
  gate payload also stores `reasons` (`app/services/skill_report.py`), so the explanation stays
  with the analysis:
  * `summary`: the score out of 100, the threshold and how many points short;
  * `signals[]`: for skill coverage, wording (TF-IDF) and meaning (BERT), the score, the weight,
    the exact `contribution` (weight × score) and what it did not add (weight × (1 − score)).
    The contributions add up to the combined score; the weakest signal comes first;
  * `reasons[]`: one sentence per signal that lost points, and the mandatory and preferred
    skills the similarity score did not find, with their share of the posting's skill weight;
  * `basis`: the stored similarity result they come from.

  The 409 `below_match_threshold` from `POST /predictions` carries the same `reasons`.
* **Reading the result.** `GET /analyses/{id}` reads the live state of S4 to S6.
  `GET /analyses/{id}/events` streams the stage statuses (server-sent events).
* **scope_note.** "This outlook was trained on simulated outcomes for one company. For this
  company it describes overall profile strength, not this company's decision." It is given
  whenever the posting's company is not the registry's `trained_for_company` ("ubs_simulated").

## Governance and conventions

* **Visibility.** Students see a posting only when it is open, `visible_to_students`, not past
  `valid_until`, and its company is active. New postings start unpublished; a `PUT` that leaves
  out `visible_to_students` keeps the current value. Publish and unpublish (admin editors only)
  change the current version in place, so its matches stay current; an archived or closed
  posting cannot be published (409). It is read fresh on every request
  (`Cache-Control: no-store`).
* **Audit log.** Every company, posting, consent, model, override, import and real-data-check
  write goes to `audit_log`. So does every view of one student, which also needs a stated
  purpose (`X-Purpose`). Read it at `GET /admin/audit-log`.
* **Promotion.** It needs the passing checklist and a second admin editor's
  `POST /admin/models/{id}/approve`.
* **Admin routes:**
  * `/admin/overview` and `/admin/governance`;
  * `/admin/students/{id}` (purpose required): only students with at least one student
    application; anyone else, an unknown id included, answers 404;
  * `/admin/shortlist`: applicants only, ranked by match then outlook, with a formula-safe CSV
    export. Overrides at `POST /admin/shortlist/overrides` need a reason;
  * `/admin/postings/{posting_id}/applicants`: the applicants (from `student_applications`; never a student who only ran an
    analysis, never the `applications` outcome table), filtered by `qualification` (`all`,
    `qualified`, `below_threshold`, `pending`, `analysis_failed`; qualified is a raw score of at
    least 0.25), with counts. `format=csv` needs `X-Purpose`, is audited (`applicants.export`)
    and holds ids, statuses, scores and the outlook kind only; every text cell is made
    formula-safe (`app/core/csv_safe.py`);
  * `/admin/postings/{posting_id}/applicants/{application_id}` (purpose, audited `application.view`): the application, the
    student's profile as the role allows, the latest analysis (match, gate with the reasons),
    the skill categories and job suggestions (read only: nothing is stored or started), the
    outlook, which carries `placement_probability` only for a ready prediction whose data gate
    passed (with its precision and recall at the threshold) and otherwise the indicative
    readiness score, the SHAP explanation when one is ready, and the history of every analysis;
  * `.../resume` (purpose, audited `application.resume_view`, the student's consent active):
    editors get the masked text and profile items, viewers academics and skills;
  * `.../resume/file` (admin editors only): the original PDF, only from a file store that
    encrypts at rest. The local store does not, so it answers 409 `original_download_disabled`
    (audited `application.resume_download_refused`). An application is reached only through its
    own posting; another posting's id answers 404;
  * `/admin/jobs/dead-letter`.
* **Conventions:**
  * pagination with `limit` and `offset`, and the total in `X-Total-Count`;
  * problem+json errors (RFC 9457);
  * `Idempotency-Key` on uploads;
  * a per-user rate limit (`RATE_LIMIT_PER_MINUTE`, Redis);
  * CORS limited to `CORS_ORIGINS`;
  * request ids.
* **Contract.** `make client` writes `docs/openapi.json` and `frontend/src/api/schema.ts`.
* **ml-service.** It is internal only, and requires `X-Service-Key` (`ML_SERVICE_API_KEY`). The
  serving model is pinned and warm-started (`SERVING_MODEL_URI`, `SERVING_MODEL_SHA256`). The
  canonical routes are `/embed`, `/match`, `/predict`, `/explain` and `/recommend`.

## Development sign-in

Until authentication exists (module M9), the web app's development sign-in picks a role:
`student`, `admin_editor` or `admin_viewer`. It sends the `X-Dev-*` headers and needs
`DEV_AUTH_ENABLED=true`.
