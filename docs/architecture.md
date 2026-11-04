> **Scope change (2026-11-01): fairness is removed.** No sensitive attribute (gender, category,
> region, disability) is collected, stored or used by any model or screen. Removed from this
> design:
> * FR10;
> * the fairness part of M6 (M6 is now explainability only);
> * the `fairness_audits` table and the `audit.student_sensitive_attributes` table;
> * the admin Fairness audit screen and `GET /admin/fairness`;
> * problem 9;
> * decision D5.
>
> The model-promotion checklist is now: data gate, calibration, leakage audit, explanation
> fidelity. Mentions of fairness below are kept as the record of the original design and are
> superseded by this note. No code builds them (`tests/test_scope_no_fairness.py`).

## Requirements update 2026-11-02

The project owner's functional requirements of 2026-11-02 take priority over the rest of this
document where they conflict (CLAUDE.md, "Source of truth"). Passages below that they replace
carry a **Superseded 2026-11-02** marker and point here. Everything else stays as approved:
Python 3.11, FastAPI, React 18 with TypeScript, PostgreSQL, Redis and RQ, the authentication
and role model, the parsing pipeline, frozen `bert-base-uncased` (never MiniLM), the 12-cell
study, TF-IDF + BERT + Random Forest as the one serving model, the SHAP method, the leakage
controls, privacy and consent, the data gate and the real/synthetic separation.

**Status.** This section is the approved target; the owner approved the direction and the
decisions below on 2026-11-02. Items marked *Proposed, not built* have no code yet; code
starts only after the owner approves the implementation plan.

**Decisions approved 2026-11-02**

| # | Decision |
| --- | --- |
| A1 | Student résumé upload is PDF only, enforced by `POST /resumes` and the upload screen. The parser keeps DOCX and TXT, which the college dataset import (TXT) and the parser evaluation use |
| A2 | Admin editors may view and download original PDF résumés, only of students who applied to a posting they manage, with a stated purpose, every access audited. Admin viewers get no original file and no unmasked text |
| A3 | A skill only in the résumé's skills list, with no project, internship or certification evidence, is **weakly evidenced**, never missing |
| A4 | The latest analysis decides an application's qualification. Every earlier analysis stays, unchanged, in the history |
| A5 | The Apply workflow is developed and tested with the existing development sign-in. It is not production authentication; it stays refused in production, and real authentication (M9) is required before any production deployment |
| A6 | A separate `student_applications` table. The `applications` table (verified outcomes, training labels) is never reused, read or written by the Apply workflow |
| A7 | The threshold is fixed at 0.25 for all postings; admins cannot change it. Decisions compare the unrounded score; the 0-to-100 display never decides anything |
| A8 | Only real student applications appear in applicant lists; an analysis alone never creates one |

### Terminology

| Term | Meaning | Scale | Where it comes from | Not to be confused with |
| --- | --- | --- | --- | --- |
| Similarity score | How well one résumé version matches one posting version: the combined score of skill coverage, TF-IDF cosine and BERT cosine ([similarity.md](similarity.md)) | Stored 0 to 1; shown as floor(100 × score) out of 100 | `similarity_results.score`, analysis stage S2 | A probability of anything. Older docs call it "match" or "match score" |
| Similarity threshold | The fixed cut-off on the similarity score that decides whether the placement workflow runs | 25 out of 100 (0.25) for every posting | A project-owner policy constant, not validated against fit ratings | The model's decision threshold (rule 9) and the data gate |
| Placement probability | The serving model's calibrated probability of being placed, with interval, band and the call at the validation-chosen threshold (shown to students as "at or above / below the model's decision threshold", 2026-11-04) | 0 to 1 | Serving cell `tfidf_bert__random_forest`, only when the data gate allows | The similarity score |
| Readiness score | Indicative score from hard eligibility rules plus skill coverage with fixed published weights, labelled "indicative, not a prediction" | 0 to 1 | `ml/placement/readiness.py` | A prediction. It is not learned from outcomes |
| Data gate | The label-volume check (≥150 positives, ≥30 in the hold-out, ≥10 per predictor) that decides whether probabilities may be served at all | passed, passed (synthetic: not evidence for real students), failed | `ml/placement/gate.py`, `data_gate_status` on every ML response | The similarity threshold. The gate is about the model's training data; the threshold is about one student's résumé |
| Placement outlook | Whichever of placement probability or readiness score was served | | Analysis stage S4 | |
| Model decision threshold | The probability cut-off for the binary call, chosen on validation data by maximising F1 | 0 to 1 | Placement study, stored with the model | The similarity threshold |
| Student application | A student applying in the app to a published posting | status, never an outcome | Table `student_applications` (built, migration 0012) | Placement outcome record |
| Matched skill | A posting skill the student confirmed, with project, internship or certification evidence (Method 1 evidence 1 or 2) | | Derived from Method 1 | |
| Weakly evidenced skill | A posting skill the student confirmed that appears only in the skills list (evidence 0) | | Derived from Method 1 | Missing skill |
| Missing skill | A posting skill the student has not confirmed | | Derived from Method 1 | Weakly evidenced skill |
| Placement outcome record | A verified selected / rejected / withdrawn / unknown outcome from placement-office records; only selected and rejected rows become training labels | | Existing table `applications`, imported by `make applications-import` | Student application |
| Analysis | One run of the workflow (S1 profile to S6 recommend) for one résumé version and one posting version | | Existing table `analyses`, `POST /analyses` | Student application (an application can have several analyses) |
| Published posting | A posting students can see and apply to: `status = open`, `visible_to_students = true`, not past `valid_until`, company active | | Existing columns on `job_postings` | |
| Qualified applicant | A student application whose latest analysis has a similarity score ≥ 0.25 against the posting version applied to | | Derived | "Shortlisted" or "selected": qualifying makes no hiring decision |

Order of the two checks: first the similarity threshold (one résumé against one posting), then,
only if it is passed, the data gate decides between placement probability and readiness score.

### Student workflow

Login → upload or update a PDF résumé → confirm the profile → view companies → view a
company's job description → select it and **Apply** → similarity analysis → threshold
evaluation → placement outlook or recommendations.

1. **Résumé.** Upload a PDF; `POST /resumes` refuses other types with 415 (A1). A new
   upload is a new résumé version; the student confirms the parsed profile before any
   analysis.
2. **Companies and postings.** Only published postings are listed, with the job description,
   mandatory and preferred skills and closing date.
3. **Apply.** *Built (step 4); screen built (step 6): Companies → Apply.* Creates one student application for (student, posting)
   and starts an analysis of the student's latest confirmed résumé against the posting's
   current version. Applying needs active consent, including the purpose of sharing the
   résumé with the placement office.
4. **Similarity.** Stage S2: the score out of 100 with its three sub-scores, matched and
   missing skills. Weights stay flagged "unvalidated" until the similarity validation runs.
5. **Threshold evaluation.** Stage S3 compares the unrounded score with the fixed 0.25.
   The response carries `threshold: 0.25`, `threshold_source: "fixed policy (2026-11-02), not
   validated"` and `passed`.
6. **Below 25.** S4 predict and S5 explain are `skipped_below_threshold`; nothing is predicted
   or stored. The screen shows:
   * why the score is low: the sub-scores against their contribution, the mandatory skills
     missing and the share of posting weight they carry, built only from stored numbers;
   * matched skills, missing skills, and weakly evidenced skills;
   * skills to focus on and to improve (Method 1, in learning order, with curated resources);
   * job-specific suggestions from fixed templates filled with the posting's own skills and
     the résumé's own sections ("Show SQL in a project description"). No text is generated
     by a model and no resource or job content is invented (rule 8);
   * "Update résumé and analyse again". A re-analysis is a new analysis on the same
     application, against the posting's current version; the earlier analyses stay (A4).
7. **At 25 or above.** S4 runs the existing workflow: the serving model's probability when it
   is promoted and the gate allows (synthetic: banner and `scope_note`), otherwise the
   readiness score. S5 SHAP section explanation when available. S6 recommendations
   (Method 1, and Method 2 what-if only when a probability was served).
8. **Application history.** *Built (steps 4 and 6): My Applications.* Every application with its posting,
   date, status, latest similarity score, passed or not, and the outlook if any, linked to
   every analysis behind it.

Skill categories on screen (A3), from Method 1's evidence levels (the gap and priority maths
are unchanged): **matched** = a confirmed posting skill with evidence 1 (project) or 2
(internship or certification); **weakly evidenced** = a confirmed posting skill with evidence 0
(skills list only); **missing** = a posting skill the student has not confirmed. Method 1
gains an `evidence_category` field per skill; its ranking stays as it is. **Superseded
2026-11-02 (owner decision, final):** the lists map missing → FOCUS, listed only (weak) and
project only → IMPROVE, internship or certification → neither (`recommend-4`,
[recommend.md](recommend.md#method-1-posting-based-mlrecommendplanpy-version-recommend-4)). The evidence sources stay the three Method 1 already reads (projects, internships,
certifications). **Built (step 3):** the categories, the below-threshold `reasons` and the
`job_suggestions` are in the API ([recommend.md](recommend.md#response),
[workflow.md](workflow.md#the-analysis-bundle-post-analyses)); **built (step 6)** on the student screens (application detail and Skill Development).

### Admin workflow

Login → add or update a company → add or update a job description → define mandatory and
preferred skills and weights → publish → (students apply) → view applications → view
qualified applicants → review résumés.

* **Companies and postings.** As built (`/companies`, `/postings`, extract skills, versions).
  The per-posting similarity-threshold field is removed from the form; the threshold is shown
  read-only as "fixed at 25 (project policy, not validated)".
* **Publish and unpublish.** *Built (step 4); Publish / Unpublish buttons in the posting editor (step 7).* Publish sets
  `visible_to_students = true` on an open posting (archived or closed: 409); unpublish sets it
  false. Both change the current version in place. A new posting starts unpublished, and an
  edit without the field keeps the current state. Unpublishing stops new applications and
  keeps existing ones.
* **Applicants.** *Built (step 5); screen Applicants › Applications (step 7).* Per posting, filters: all,
  qualified (latest raw score ≥ 0.25), below threshold, pending and analysis failed, ranked by
  similarity. Each row has the similarity breakdown, the outlook with its
  precision and recall at the threshold (rule 9) and the explanation when one exists. The
  existing shortlist and its override log stay, restricted to students who applied (built,
  step 5).
* **Résumé review (A2).** Only for students who applied to that posting, after a stated
  purpose (`X-Purpose`, audited per access). Admin editors see the masked text and the parsed
  profile, and can view or download the original PDF of the résumé version the analysis used.
  **Built (step 5) with downloads off:** the download answers only from a file store that
  encrypts at rest (`FileStore.encrypted_at_rest`); the current local store does not, so it is
  refused with 409 `original_download_disabled` and the refusal is audited. The student's
  consent must be active for any résumé access.
  Admin viewers see academics and skills only, as today: no original file, no unmasked text.
  "Postings they manage": under the current role model every admin editor manages every
  posting. A per-posting assignment would need a new table and is not planned unless the owner
  asks for it.
* **Authentication (A5).** Built and tested with the development sign-in. It is refused when
  `APP_ENV=production` (settings validation). Production needs M9 first.

### API changes (built, steps 2 to 5)

| Change | Endpoint | Notes |
| --- | --- | --- |
| New | `POST /applications` `{posting_id}` | Student. 201 with the application and its analysis link. 404 if the posting is not published; 409 `already_applied`, `consent_required`, `resume_required` or `profile_not_confirmed` (**built**, step 4) |
| New | `GET /applications`, `GET /applications/{id}` | Student: own application history with each analysis, failed ones included (**built**, step 4) |
| New | `POST /applications/{id}/reanalyse` | Student: new analysis with the latest résumé, same application; 409 `analysis_unchanged` or `posting_not_open` (**built**, step 4) |
| New | `POST /postings/{id}/publish`, `POST /postings/{id}/unpublish` | Admin editor, audited (**built**, step 4) |
| New | `GET /admin/postings/{posting_id}/applicants?qualification=all\|qualified\|below_threshold\|pending\|analysis_failed` | Admin. Applicants only, pagination; `format=csv` needs a purpose, is audited, formula-safe, starts with the SIMULATION line when outlooks are synthetic (**built**, step 5) |
| New | `GET /admin/postings/{posting_id}/applicants/{application_id}` | Admin, purpose required, audited. The application, the latest analysis, skill feedback, outlook (probability only when the gate passed), explanation when ready, history (**built**, step 5) |
| New | `GET /admin/postings/{posting_id}/applicants/{application_id}/resume` | Admin, purpose required, audited, consent active. Editors: masked text and profile; viewers: academics and skills only (**built**, step 5) |
| New | `GET /admin/postings/{posting_id}/applicants/{application_id}/resume/file` | Admin editor only, purpose required, audited, consent active. The original PDF, only from a store that encrypts at rest: until then 409 `original_download_disabled` (**built**, step 5, downloads off) |
| Changed | `POST /resumes` | PDF only: other types answer 415 `unsupported_file_type`. The parser and ml-service `/parse` keep DOCX and TXT (**built**, step 4) |
| Changed | `POST /analyses` | Keeps working and never creates or links an application; failed analyses are kept and a retry adds a row (**built**, step 4). S3 uses the fixed 0.25 (**built**, step 2) |
| Changed | `POST /predictions` | Uses the fixed 0.25. The 409 `match_threshold_not_set` code is retired; `below_match_threshold` stays (**built**, step 2) |
| Changed | `GET /postings`, `PUT /postings/{id}` | `match_threshold` is refused on write unless empty or 0.25 (422 `threshold_fixed`) and returned as the fixed 0.25, read-only, with `threshold_source` (**built**, step 2) |
| Changed | Similarity in responses | Adds `score_100` (floor of 100 × score) beside the 0-to-1 `score` (**built**, step 2) |
| Unchanged | `/matches`, `/recommendations`, `/predictions/{id}/explanation`, every `/admin/models*`, `/admin/placement-study*`, `/me*`, `/resumes*` | |

### Database changes (built: migrations 0012 and 0013; none edited)

* New table `student_applications`: id, student_id, posting_id (stable), posting_version_id
  applied to, resume_id at apply time, latest_analysis_id, status (submitted, withdrawn),
  applied_at. Unique on (student_id, posting_id). Student-row access only; admin reads audited.
  An analysis is linked to an application only when it is started by `POST /applications` or
  `POST /applications/{id}/reanalyse`; a plain `POST /analyses` never links and never creates
  an application. `latest_analysis_id` moves forward only.
* `analyses` gains a nullable `application_id` and a `threshold_policy` column (`fixed_0.25`
  for new rows, `legacy` for rows made under the old per-posting or 0.5 threshold). The unique
  key becomes (student, résumé text hash, posting version, threshold policy), so a legacy
  analysis is never rewritten; the Apply workflow only uses `fixed_0.25` analyses. Analyses
  are append-only. Migration 0013 makes that key a partial unique index that leaves failed
  rows out, so a failed analysis is kept and a retry adds a new row.
* `job_postings.match_threshold` is deprecated: kept for history, no longer read. The
  `visible_to_students` server default changes to false for new postings.
* `applications` (placement outcome records) is unchanged and never written by the Apply
  action. An admin may later link a verified outcome to a student application; only the
  outcome record ever becomes a label.
* The `consents` purposes gain "share my résumé with the placement office when I apply";
  the policy version moves to `draft-2` (a setting, no schema change), so students consent
  again.

### Navigation (approved 2026-11-02; built)

Exactly five main tabs on each dashboard. Everything else is a subtab, a filter, a detail view
or a header link. No functionality is removed; every existing screen component is reused.
Sign-in, consent, profile and detail views are never main tabs, and no new main tab is added
without the owner's approval.

**Student**

| Final main tab | Contents | Existing screens reused (`frontend/src/student/screens/`) |
| --- | --- | --- |
| Dashboard | Résumé status, latest application and its outcome, next three actions | `Home.tsx` (was "Home") |
| My Resume | Upload a PDF, parsing progress, profile review and confirmation; the timeline of résumé versions; delete a résumé | `Resume.tsx` (was "Résumé"); the résumé-version timeline from `History.tsx` |
| Companies | Published companies and postings, job description, mandatory and preferred skills, eligibility criteria, closing date, **Apply** | `Companies.tsx` (was "Companies and jobs"); "Analyse" becomes "Apply" |
| My Applications | Application history; per application its status, the similarity score out of 100 with the fixed threshold and passed or not, the placement probability or indicative readiness score, the SHAP explanation when available, every earlier analysis | The application list from `History.tsx`; the detail view is `Analysis.tsx` (route `/applications/:id`, analyses at `/applications/:id/analyses/:analysisId`) |
| Skill Development | Per application: matched, weakly evidenced and missing skills, job-specific recommendations, the improvement plan with tick-off | `Plan.tsx` (was "Skills plan"); the skill lists and suggestions shared with the analysis view |

Not main tabs: Sign-in (the common login page), Consent (a gate before first use and a header
link), and Privacy (download my data, request account deletion, consent log), which moves to a
"Privacy & consent" link in the header beside Sign out. Its "delete a résumé" action is also in
My Resume.

**Admin**

| Final main tab | Subtabs or sections | Existing screens reused (`frontend/src/admin/screens/`, `frontend/src/screens/`) |
| --- | --- | --- |
| Dashboard | Cohort overview; System health (jobs by type and status, failed jobs, run and wait times, parser failures, drift indicators, dead-letter jobs) | `Overview.tsx` (was "Cohort overview"); `Operations.tsx` without its audit-log search |
| Companies & Job Postings | Companies (create, edit, archive); postings (job description, mandatory and preferred skills, weights, eligibility, closing date, version history, publish and unpublish); threshold shown read-only | `Companies.tsx` (was "Companies and postings") |
| Applicants | Filters: All, Qualified (≥ 25), Below threshold. Application detail: breakdown, outlook with precision and recall, explanation, override log, authorized résumé access with a stated purpose | `Shortlist.tsx` (was "Shortlist") becomes the list; `Student.tsx` (drill-down) becomes the application detail |
| Model Analytics | Placement models (the 16 panels, the 12-cell comparison, the serving model, data gate, promotion checklist); Real-data check; Feedback analytics; Labels & role study (annotate roles, rate fit, agreement, role-study results) | `Models.tsx` and `admin/study/*` (was "Models and experiments"); `RealCheck.tsx` (was "Real-data check"); `Feedback.tsx` (was "Feedback analytics"); the `Annotation` tabs in `App.tsx` with `AnnotateRoles`, `RateFit`, `Agreement`, `Experiments` (was "Annotation") |
| Audit & Privacy | Consent records, deletion requests, retention, annotation progress; admin access log (audit-log search, including every résumé access) | `Governance.tsx` (was "Data governance"); the audit-log search from `Operations.tsx` |

**Rules kept by the regrouping**

* The Real-data check stays a separate subtab and page with its DEMONSTRATION banner. It never
  shares a page or a chart with the synthetic study results (CLAUDE.md rule 1).
* Qualified and below-threshold applicants are filters inside Applicants, not tabs.
* Every role restriction stays: viewers still see every tab but no editor control and no
  personal text, and the API still enforces it.
* The error-analysis links in Model Analytics keep opening the purpose-gated drill-down.

**As built (2026-11-03).** Student: `frontend/src/student/StudentApp.tsx` (`NAV`, five
entries; "Privacy & consent" is a header link). Admin: `frontend/src/admin/roles.ts`
(`SCREENS`, five entries, and `SUBTABS`) and `frontend/src/App.tsx` (`Section`). Admin routes are
`/admin/dashboard/{overview,health}`, `/admin/companies`, `/admin/applicants/{list,shortlist}`,
`/admin/analytics/{models,real-data,feedback,labels}` and `/admin/audit/{governance,access-log}`;
the drill-down stays at `/admin/students/:id`. Student routes are `/`, `/resume`, `/companies`,
`/applications`, `/applications/:id`, `/applications/:id/analyses/:analysisId`, `/skills` and
`/privacy`. Unit tests (`frontend/tests/unit`) assert exactly five tabs on each side and the
redirects; the Playwright journeys (`make acceptance`) assert them on the running stack.

**Old to new routes.** The old routes (`/plan`, `/history`, `/analysis/:id`, `/privacy`,
`/admin/overview`, `/admin/shortlist`, `/admin/students/:id`, `/admin/models`,
`/admin/real-data`, `/admin/feedback`, `/admin/governance`, `/admin/operations`,
`/admin/annotate`) redirect to their new place, so links and tests keep working.

### ML workflow changes

None to models, training, features, selection or the study. The only change is in serving:
stage S3 compares with the fixed 0.25 instead of the posting's threshold or the 0.5 default.
The threshold never filters training or evaluation rows, so problem 2's truncation concern does
not arise. The similarity validation still runs and reports, for information, how 25 relates to
human fit ratings.

## The decision that comes first: what the real data can support

With real data only, your 144 résumés (3 placed at UBS) can support the parsing, similarity and role-classification work once humans label them, but they cannot support placement prediction or a fair comparison of placement models. I need your decision on the label and data source before any coding.

| Work item | Supported by 144 real résumés? | Why |
| --- | --- | --- |
| Placement prediction for UBS | **No** | 3 placed. With about 20 predictors that is 0.15 events per predictor; the usual minimum is 10 to 20. |
| Comparing 12 combinations on placement | **No** | Any split leaves 0 to 2 placed résumés in a test set, so every metric is undefined or luck. |
| Role classification (Module 1) | **Yes, if humans supply the labels** | The data has no role labels. At n = 144 an accuracy of 0.95 has a 95% interval of 0.90 to 0.975; 0.80 has ±0.065. |
| Résumé-to-job-description similarity | **Yes, with human fit ratings** | Needs ratings, not placement labels. |
| Résumé parsing | **Yes, on an annotated subset** | Field-level precision and recall need hand-checked fields. |
| Word2Vec trained from scratch | **Not meaningfully** | The whole corpus is 46,270 tokens; only 1,397 distinct words occur 5 or more times. |
| Feedback sentiment (Module 4) | **No data in the file** | The synopsis plans 150 responses; a 20% test split is 30 examples, so a 95% score has an interval of 0.81 to 0.99. |

How precisely a placement model could be judged depends on the number of placed students. These are Hanley–McNeil standard-error approximations for a model with a true AUC of 0.75:

| Placed | Not placed | 95% interval on AUC |
| --- | --- | --- |
| 3 (today) | 141 | ±0.32 |
| 30 | 114 | ±0.11 |
| 50 | 450 | ±0.08 |
| 100 | 900 | ±0.057 |
| 150 | 350 | ±0.05 |
| 300 | 700 | ±0.035 |

A ±0.05 interval needs about 130 placed students at a 1-in-10 placement rate (1,300 records) or about 150 at a 1-in-3 rate (460 records).

**My recommendation.**

1. **Change the unit and the label.** Model one row per student-and-job-posting application, using real outcomes from your training and placement office, across companies and batches. UBS becomes one posting among many and a case study, not the training target.
2. **Create role labels by annotation.** At least two faculty or placement-cell members label the real résumés with the roles they suit; agreement is measured with Cohen's kappa. This is real data, and it is what Module 1 needs.
3. **Use pretrained word vectors** for the Word2Vec combinations, because 46,270 tokens cannot teach a model anything reliable.
4. **Do not present any accuracy for placement prediction** until the label count passes the gate in the last section.

## Requirement analysis

The synopsis defines four ML modules and one integration layer; your request adds skill recommendation and two role-specific dashboards, and a multi-user app needs accounts and privacy controls the synopsis never mentions. Each item below is marked with where it comes from.

**Functional requirements**

| ID | Requirement | Source |
| --- | --- | --- |
| FR1 | Student and admin accounts with role-based access and recorded consent | Added (a multi-user app with personal data needs it) |
| FR2 | Upload a résumé (PDF, DOCX, TXT) and extract its text. Updated 2026-11-02: students upload PDF only; the parser keeps DOCX and TXT for the college import and parser evaluation | Flowchart: start, parse |
| FR3 | Turn the text into a structured profile (education, skills, projects, internships, certificates) and let the student confirm or correct it | Flowchart: preprocess; confirmation added |
| FR4 | Admin manages company job descriptions with required and preferred skills | Synopsis: "selected company/role" |
| FR5 | Résumé-to-job-description similarity as a numeric feature and as a breakdown | Objective 2 |
| FR6 | Classify résumés into job roles with TF-IDF, Word2Vec and BERT features and RF, SVC and LR classifiers (the 12 combinations) | Objective 1, Module 1 |
| FR7 | Screening result from the similarity score at a threshold. **Superseded 2026-11-02:** a fixed threshold of 25 out of 100; below it no prediction, recommendations instead | Flowchart: decision diamond; owner requirement 2026-11-02 |
| FR8 | Placement probability from academic attributes plus similarity, with RF and XGBoost | Objective 3, Module 2 |
| FR9 | Ablation of the model with and without the similarity feature | Significance of work |
| FR10 | Bias metrics (demographic parity difference, equalized odds, disparate impact) and Exponentiated Gradient mitigation | Objective 4, Module 3 |
| FR11 | SHAP global and local explanation for every prediction | Objective 5 |
| FR12 | Feedback sentiment per aspect (3 sentiments, 10 aspects) | Objective 6, Module 4 |
| FR13 | Skill-gap analysis and learning recommendations | Your request |
| FR14 | Student dashboard and admin dashboard | Objective 7 and your request |
| FR15 | One FastAPI endpoint group per module, PostgreSQL storage, Docker Compose, end-to-end tests | Objective 7, Integration |
| FR16 | Audit log, data export and deletion on request | Added (privacy) |
| FR17 | Students apply to a published posting and keep an application history; admins publish and unpublish postings and see applicants split by the similarity threshold | Owner requirement 2026-11-02 |

**Non-functional requirements** (the measures are my proposals, to be confirmed)

| Area | Requirement | Proposed measure |
| --- | --- | --- |
| Privacy and law | Lawful handling of student personal data under India's Digital Personal Data Protection Act, 2023 | Consent record per student, purpose limitation, deletion on request, no real data in the code repository |
| Security | Protect résumés and predictions | Hashed passwords, short-lived tokens, role checks on every route, encrypted storage, upload scanning |
| Fairness | Sensitive attributes used for auditing only | Never a model input; proxies reviewed; groups below a minimum size are not reported |
| Explainability | Every prediction carries its reasons | Stored SHAP values plus a plain-language summary |
| Reproducibility | Any reported number can be regenerated | Fixed seeds, data fingerprints, model registry with the training-data hash |
| Performance | Responsive interactive use | Parsing under 30 s per résumé as a background job; match and predict under 3 s once models are loaded |
| Quality | Maintainable and tested | Unit, integration and end-to-end tests in CI; coverage target 70% on backend logic |
| Honesty of reporting | No unsupported accuracy claims | Every metric shown with its interval and sample size |

The synopsis targets of at least 95% role-classification accuracy and at least 81% placement accuracy are not adopted as written; the reasons are in the next section.

## Technical problems in the proposed workflow, and the fix for each

Thirteen problems; the first four would stop the project from producing valid results if left as written.

| # | Problem in the proposal | Why it matters | Improvement |
| --- | --- | --- | --- |
| 1 | A company-specific probability is trained on company-agnostic labels (the base data says only "placed"). | Similarity needs a job description. For a placed student the natural one is the hiring company's, so the outcome leaks into the feature; an unplaced student has none. | Make the row a student-and-posting application. Compute similarity to that posting's description for every row; the label is selected or not for that posting. |
| 2 | The flowchart rejects résumés below a similarity threshold and skips prediction. | The threshold is arbitrary. Rejected students get no explanation. Training only on passed résumés truncates the similarity range and biases the model. | Soft screening: always show the match and its breakdown. The threshold becomes an admin filter, calibrated on human fit ratings. **Superseded 2026-11-02:** the threshold is a fixed 25 that gates whether a prediction is served; below it the student gets the breakdown, the reasons and recommendations. It never filters training rows, so the truncation problem does not arise. |
| 3 | The real target has 3 positives. | No metric is meaningful (previous section). | Broaden to real placement outcomes across companies, or collect more records; keep UBS as a case study. |
| 4 | SMOTE-NC on tiny, mixed data; accuracy as the target. | Three students copied into hundreds of near-duplicates produces fake performance. Accuracy is dominated by the majority class. | Class weights and threshold choice inside cross-validation. Report PR-AUC, Brier score and calibration with intervals. State targets as improvement over a baseline, not a fixed percentage. |
| 5 | Random splits and preprocessing fitted before splitting. | Résumés share team projects (I found shared project titles in the real data); outcomes differ by batch year; a vocabulary fitted on all data leaks. | Group-aware cross-validation by duplicate and team clusters, a hold-out by batch year, and every vectoriser inside a scikit-learn Pipeline fitted per fold. |
| 6 | Word2Vec trained on the project's own résumés. | The real corpus is 46,270 tokens. | Use pretrained vectors loaded through Gensim; optionally a variant trained on the training fold for comparison. |
| 7 | Plain BERT embeddings used to compare a résumé with a job description. | Off-the-shelf BERT vectors compare documents poorly (Reimers and Gurevych, 2019), and résumés can exceed 512 tokens. | Make skill coverage and TF-IDF cosine the primary, interpretable signals. Test a sentence-embedding model (not MiniLM, for example `all-mpnet-base-v2`) as an optional upgrade, chosen on human ratings. **Superseded 2026-11-02:** frozen `bert-base-uncased` only; no other sentence model is added. |
| 8 | Single-label role classification. | A student with Python, React and SQL fits several roles. | Multi-label role suitability, annotators ticking every role that fits; macro-F1 and per-role recall. |
| 9 | Fairness target worded as "DPD below 0.8"; no protected attributes in the data. | 0.8 is a ratio threshold (the four-fifths rule, a US guideline). A difference should be near 0. Without gender, category or region there is nothing to measure. | Fix targets in advance (proposal: disparate-impact ratio at least 0.8 and absolute DPD at most 0.1). Collect attributes with consent, for auditing only. Report group sizes and intervals; mitigate only groups above a minimum size. |
| 10 | ABSA fine-tuned on 150 responses (30 test) and placed in the per-résumé flow. | Intervals are very wide, and feedback is not about one résumé. | Run it as offline admin analytics. Start with pretrained or rule-based baselines, collect more labelled responses, report intervals. |
| 11 | SHAP applied to embedding or TF-IDF features. | Individual embedding dimensions mean nothing to a student. | Explain in an interpretable space: structured features, skill-coverage flags and similarity sub-scores. SHAP explains the model, not what would cause a better outcome. |
| 12 | Résumé text can contain the outcome (an offer line, an employer's hackathon; 2 of the 144 mention "UBS Hackathon" and were not placed). | The model could learn the answer from text written after the event. | Use a résumé snapshot dated before the drive, mask employer names, and run a leakage audit on every feature. |
| 13 | Academic fields are parsed out of free text. | Real extraction of CGPA from résumés is error-prone. | Take academic fields from verified college records or a student form; parse only skills, projects and experience. |

## System architecture

Students and admins use the React front end, which calls only the FastAPI backend. The backend reads and writes PostgreSQL and queues slow work; workers call the private ml-service, which loads versioned models. Sensitive attributes sit in a separate database schema that the API cannot read.

&#91;embedded content: system architecture · 9 components, 1 public entry point\]

The ml-service is split from the API so that heavy libraries (PyTorch, Transformers, SHAP) and model versions can change without touching the public interface, and so that no model code is exposed to the internet.

## Module breakdown

Thirteen modules; the critical path runs through data and labels (M0), then parsing and skills (M1, M2), then similarity (M3) and prediction (M5). Owners follow your synopsis roles: P1 NLP, P2 ML and fairness, P3 full-stack and DevOps. Phases are defined in the roadmap.

| ID | Module | What it does | Depends on | Owner | Phase |
| --- | --- | --- | --- | --- | --- |
| M0 | Data governance and curation | Consent forms, anonymisation, label definitions, annotation guidelines and tool, dataset registry with fingerprints | none | All | 0 |
| M1 | Résumé ingestion and parsing | Upload validation, text extraction, section segmentation, entity extraction, student confirmation | M0, M9 | P1 | 1 |
| M2 | Skill taxonomy and extraction | Canonical skill list with aliases, résumé skill matching, job-description requirement extraction | M1 | P1 | 1–2 |
| M3 | Similarity and screening | Skill coverage, TF-IDF cosine, semantic similarity, combined score, validation against human ratings | M2 | P1 | 2 |
| M4 | Role classification study and service | The 12 combinations on real labels; best model served as an API | M0 labels, M1 | P1 | 2 |
| M5 | Placement prediction | Application-level model, calibration, uncertainty, ablation with and without similarity | M0 outcomes, M2, M3 | P2 | 3 |
| M6 | Explainability and fairness audit | SHAP local and global, fairness metrics, mitigation where group sizes allow | M5 | P2 | 3 |
| M7 | Skill recommendation | Skill-gap ranking, learning path, resource catalogue | M2, M3 | P2 | 4 |
| M8 | Feedback analytics (ABSA) | Aspect and sentiment analysis of feedback, admin-only | M0 feedback data | P1 | 4 |
| M9 | Backend and API platform | Authentication, roles, job queue, database access, audit log | none | P3 | 1 onward |
| M10 | Student dashboard | Upload, review, match, readiness, explanation, recommendations, privacy | M1, M3, M5–M7, M9 | P3 | 4 |
| M11 | Admin dashboard | Cohort view, job descriptions, models, fairness, feedback, governance | M3–M9 | P3 | 4 |
| M12 | DevOps, MLOps and QA | Docker Compose, CI/CD, model registry, monitoring, unit, integration and end-to-end tests | all | P3 | all |

The code already written (preprocessing, TF-IDF, Word2Vec and BERT feature pipelines with their leakage tests) is reused in M1 to M4, but must be changed to fit inside cross-validation folds. It was built on synthetic data, so none of its results are evidence.

## Database design

PostgreSQL with 27 tables in nine groups. Two choices carry the design: the unit of prediction is an `applications` row (student and posting), and sensitive attributes live in a separate schema that the API cannot read.

**Updated 2026-11-02.** The table list below is the original design. The built schema is in
`backend/app/db/models.py` and the migrations 0001 to 0011: it adds `analyses`,
`shortlist_overrides`, `model_approvals`, recommendation, feedback, idempotency and real-data-check
tables, and has no `fairness_audits`, `audit.student_sensitive_attributes` or `users` table yet
(users arrive with M9). `applications` holds **placement outcome records** only, never a
student's in-app application; the proposed `student_applications` table holds those (see
"Requirements update 2026-11-02"). `job_postings.match_threshold` is deprecated.

| Group | Table | Key columns and notes |
| --- | --- | --- |
| Identity | `users` | id, email (unique), password\_hash, role (student or admin), is\_active |
| Identity | `consents` | user\_id, purpose, policy\_version, granted\_at, revoked\_at |
| Identity | `students` | user\_id (unique), enrollment\_no (unique), branch, graduation\_year, cgpa, tenth\_pct, twelfth\_pct, backlogs, verified\_by, verified\_at. Academic values come from verified college records |
| Identity | `audit.student_sensitive_attributes` | student\_id, gender, category, region, disability flag, consent\_id. Separate schema; used only by the fairness job |
| Résumés | `resumes` | student\_id, file\_uri, sha256, snapshot\_date, parse\_status, parser\_version. Unique on student and hash |
| Résumés | `resume_text` | resume\_id, text\_raw, text\_masked (name, e-mail, phone removed), language |
| Résumés | `resume_sections` | resume\_id, section\_type, text, span\_start, span\_end, confidence |
| Résumés | `profile_items` | resume\_id, item\_type (education, project, internship, certification, achievement), data JSONB, confidence, confirmed\_by\_student |
| Skills | `skills` | canonical\_name (unique), category, aliases (text array), taxonomy\_ref, prerequisites (skill ids), resources (curated learning links, JSON) |
| Skills | `resume_skills` | (resume\_id, skill\_id) primary key, evidence\_span, confidence, source (parsed or student-added) |
| Jobs | `companies` | name, sector |
| Jobs | `job_postings` | company\_id, title, description, role\_family, version, drive\_date, created\_by |
| Jobs | `posting_skills` | (posting\_id, skill\_id), requirement\_type (mandatory or preferred), weight |
| Similarity | `similarity_results` | resume\_id, posting\_id, method, score, subscores JSONB, model\_version. Unique on all five |
| Ground truth | `applications` | student\_id, posting\_id, resume\_id (the snapshot used), applied\_at, outcome (selected, rejected, withdrawn, unknown), stage, source, verified\_by |
| Ground truth | `annotations` | resume\_id, annotator\_id, task (role labels, fit rating, parsing check), label JSONB |
| Ground truth | `datasets` | name, task, label\_definition, n\_rows, fingerprint, consent\_basis |
| ML | `model_registry` | name, task, representation, algorithm, hyperparams JSONB, artifact\_uri, dataset\_id, data\_fingerprint, metrics JSONB, status (candidate, production, retired) |
| ML | `experiments` | task, representation, algorithm, fold\_scheme, metric, value, ci\_low, ci\_high. Holds the 12-combination results |
| ML | `predictions` | application\_id, model\_id, probability, calibrated\_probability, ci\_low, ci\_high |
| ML | `explanations` | prediction\_id, method, base\_value, contributions JSONB, summary\_text |
| ML | `recommendations` | student\_id, posting\_id, skill\_id, gap\_score, priority, resources JSONB, status |
| ML | `fairness_audits` | model\_id, metric, attribute, group\_value, n, value, ci\_low, ci\_high, run\_at |
| Feedback | `feedback_items` | posting\_id, source, text, consent\_id, collected\_at |
| Feedback | `feedback_aspects` | feedback\_id, aspect, sentiment, confidence, model\_id |
| Operations | `jobs` | type, entity, status, error, queued\_at, finished\_at |
| Operations | `audit_log` | actor\_id, action, entity, entity\_id, at, ip |

**Rules that make it safe and leak-free**

- **Sensitive data apart.** The API's database role has no access to the `audit` schema. The fairness job joins it to predictions in memory and writes only aggregated rows to `fairness_audits`.
- **No outcome leakage.** `applications.resume_id` points at the résumé snapshot dated before the drive, and models are only ever trained on features available at that date.
- **Row-level security.** A student can read only their own rows; admins read through audited views.
- **Indexes.** B-tree on foreign keys and `(resume_id, posting_id)`; GIN on JSONB columns and `skills.aliases`.
- **Retention and deletion.** `text_raw` and files are purged after a configured period or on request; anonymised aggregates and model metrics remain.
- **Schema changes** are versioned migrations (Alembic) run in CI.

## ML pipeline architecture

Training and serving are separate pipelines that share nothing except versioned artifacts in the model registry, which is what stops anything fitted on evaluation data from reaching a student.

&#91;embedded content: ML pipeline · 4 offline stages, 4 online stages, 1 registry\]

- **Offline.** Every vectoriser, reducer and classifier sits inside one scikit-learn Pipeline that is refitted on each training fold, so evaluation rows never influence a vocabulary, an IDF value or a scaler. Frozen BERT and pretrained Word2Vec have nothing fitted to the data. The final model is fitted on all training data and saved with its fingerprint.
- **Online.** The serving path loads saved artifacts and applies them; it contains no `fit` call. Each response records the model version.
- **The same code both ways.** One shared module defines the cleaning and features for training and serving, so the two cannot drift apart.

## Résumé parsing workflow

Parsing runs as a background job, flags what it is unsure of, and hands the result to the student for confirmation before any model uses it.

&#91;embedded content: résumé parsing workflow · 9 steps, 3 decisions\]

- **File safety.** Extension and content-type check, a size cap (proposal: 5 MB), antivirus scan, and rejection of password-protected files.
- **Text extraction.** PyMuPDF or pdfplumber for PDF, python-docx for DOCX. Two-column layouts are put into reading order from block coordinates. Pages with no text layer go to OCR with Tesseract.
- **Sections.** A dictionary of heading names (Education, Skills, Projects, Experience and their common variants) with fuzzy matching and layout cues; a line classifier is the fallback for résumés without headings.
- **Fields.** Regular expressions for dates and links, spaCy named entities for organisations, and a skill matcher built on the taxonomy and its aliases (exact, then fuzzy matching with a high cut-off), keeping the sentence in which each skill was found as evidence. Academic marks are not parsed; they come from verified records.
- **Confidence.** Each field gets a score from the match type and the section's reliability. Fields below the threshold are flagged; the threshold is tuned on the annotated sample.
- **Privacy.** A masked copy of the text (name, e-mail, phone removed) is what models read. The original file is encrypted and follows the retention rule.

**How the parser is judged on real data.** 50 of your real résumés are annotated by hand for sections and fields. Field-level precision, recall and F1 are reported with intervals, per section, together with a list of the failure types seen. Targets are set after the first measurement, not before.

## Résumé–job-description similarity methodology

Similarity is a layered score, not one cosine: an interpretable skill-coverage score, a lexical TF-IDF cosine and a semantic embedding cosine, combined with weights that are validated against human fit ratings.

**Signals**

**Skill coverage (primary, explainable).** Each posting lists mandatory and preferred skills with weights *w*. Coverage is the weighted share of the posting's skills that the résumé evidences:

```latex
C(R,J)=\frac{\sum_{s\in R\cap J} w_s}{\sum_{s\in J} w_s}
```

The matched and missing lists are kept; they drive both the student view and the skill recommendations.

- **Lexical cosine.** TF-IDF vectors for résumé and posting, fitted on résumés only and never on the evaluation fold. With L2-normalised vectors the cosine is their dot product.
- **Semantic cosine.** Embedding of résumé sections (skills, projects, experience) against the posting's responsibilities and requirements. Candidates: pretrained Word2Vec average, frozen `bert-base-uncased` mean-pooled with chunking for texts over 512 tokens, and optionally a sentence-embedding model other than MiniLM. (Superseded 2026-11-02: `bert-base-uncased` only.)
- **Combined score.** A non-negative weighted sum of the three signals, weights summing to 1, fitted on human ratings. With few ratings an equal average is used and stated as such.

**Validation on real data**

- At least three raters from faculty or the placement cell score fit on a 1 to 5 scale for each résumé and posting pair in a sample, for example 144 résumés against 5 real postings.
- Rater agreement is Krippendorff's α; the guidelines are revised until α is at least 0.6.
- Each signal and the combination are compared with the consensus rating by Spearman and Kendall correlation and by NDCG@10 per posting, with bootstrap intervals over résumés.
- The screening threshold is the point on the ROC curve for "suitable" (rating 4 or above) that the placement office chooses, and it stays an admin setting. **Superseded 2026-11-02:** the threshold is fixed at 0.25 (25 out of 100) for every posting, is not an admin setting, and is labelled "not validated". The validation reports the sensitivity and specificity of 0.25 against the ratings for information only.

**Safeguards**

- Boilerplate in postings (company introductions, equal-opportunity text) is stripped before embedding.
- Skills are matched through the taxonomy and its aliases, so "ReactJS" and "React" are one skill.
- Name, e-mail and phone are masked before any text reaches an embedding model.
- Every result stores its method and model version in `similarity_results`.
- The similarity feature given to the placement model is always computed against the posting of that application, at the date of the résumé snapshot.

## Placement prediction methodology

Placement prediction is an application-level, calibrated model that reports uncertainty and is switched on only after a label-volume gate is passed. Until then the system shows a transparent readiness score and no probability.

**As built and as updated 2026-11-02.** The served model is the placement study's
`tfidf_bert__random_forest` cell (CLAUDE.md rule 10), trained on the SIMULATED UBS data, with
the binary call at the validation-chosen threshold (rule 9) and a `scope_note`
for other companies ([placement.md](placement.md), [placement_study.md](placement_study.md)). The
logistic regression, Random Forest and XGBoost models on structured features below remain the
design for real outcome data; none is registered or promoted. Any outlook is served only when
the similarity score is at least 0.25 (see "Requirements update 2026-11-02"). Below the
threshold no prediction is made, whatever the data gate says.

- **Unit and label.** One row per student and posting, built from the résumé snapshot dated before the drive. The label is whether the student was selected for that posting. A student-level label ("placed anywhere by the end of the batch") is kept as a secondary task. Both are defined with the placement office before any modelling.
- **Features, all known before the drive.** Verified academics (CGPA, 10th and 12th percentages, backlogs, branch), experience counts (projects, internship months, certifications), coding evidence, skill coverage, lexical and semantic similarity, and posting attributes such as role family. Excluded: sensitive attributes, name, college, city, and any text written after the drive.
- **Hard eligibility rules** such as a CGPA cut-off are applied as rules, not learned.
- **Models.** Logistic regression (the interpretable baseline), Random Forest and XGBoost as in the synopsis, plus two naive baselines: the prevalence rate and CGPA alone.
- **Imbalance.** Class weights and a threshold chosen on validation data, all inside cross-validation. SMOTE-NC is run only as a separately labelled experiment, always inside training folds.
- **Tuning and splitting.** GridSearchCV nested inside group-aware folds (students from the same team or duplicate résumé cluster stay together), with the latest batch held out in time.
- **Calibration.** Platt or isotonic calibration fitted inside the folds. Each prediction is shown as a probability with an interval and a band (low, medium, high), never as a verdict.
- **Metrics.** PR-AUC against the prevalence baseline, ROC-AUC, Brier score, calibration slope and intercept, each with a bootstrap interval and the number of positives.
- **Ablation.** With and without the similarity features, compared on identical folds by a paired bootstrap; the effect is reported only if the interval of the difference excludes zero.

**The label-volume gate (my proposal, to be confirmed).** Switch on probabilities only when the data has at least 150 positive applications overall, at least 30 in the time hold-out, and at least 10 positives per candidate predictor. Below that, show the readiness score: eligibility against the posting's criteria plus skill coverage, with fixed, published weights and the label "indicative, not a prediction".

**What the output means.** "Among past students with a similar profile applying to similar postings, this share were selected." It is not a guarantee, and it is not advice to give up. Models are recalibrated each batch, monitored for drift, and documented in a model card.

## SHAP explainability architecture

SHAP is computed on the final structured model, in an interpretable feature space, at prediction time; the values are stored with the prediction and drawn in the dashboards with guardrails on how they are worded.

**As built.** The serving model is a text model (TF-IDF + BERT + Random Forest), so it is
explained with SHAP over résumé sections (exact Shapley values for up to 6 sections,
`PermutationExplainer` above that) through the full serving pipeline, never naming an
embedding dimension ([explain.md](explain.md)). That is the approved SHAP method. The
`LinearExplainer` / `TreeExplainer` design below applies to the structured models for real
outcome data. No explanation exists below the similarity threshold, because no prediction does.

- **What is explained.** The structured model (logistic regression, Random Forest or XGBoost) over academics, experience counts, skill coverage and the similarity sub-scores. Raw embedding dimensions are never explained directly, because "dimension 412" means nothing to a student; they enter only through named similarity scores.
- **Explainer by model.** `LinearExplainer` for logistic regression and `TreeExplainer` for Random Forest and XGBoost. Contributions are additive in the model's raw score (log-odds for logistic regression and XGBoost, probability for Random Forest). The dashboard shows direction and relative size, then the calibrated probability, and does not claim the bars add up to percentage points after calibration.
- **Baseline.** A fixed background sample (up to 100 training rows or a k-means summary) stored with the model, so "typical past applicant" is the same every time.
- **Grouping.** One-hot columns and skill flags are summed into named groups (branch, skills, certifications) so the explanation lists a handful of understandable items.
- **Local view.** The five largest positive and five largest negative contributions, each with the student's value, shown as a waterfall and as a sentence such as "Skill coverage of 62% raised the score".
- **Global view (admin).** Mean absolute SHAP bar chart, beeswarm and dependence plots for CGPA and similarity, filtered by role family and batch.
- **Where it runs.** In the worker that serves the prediction: predict, explain, then store `base_value`, per-feature contributions and feature values as JSON in `explanations`. Charts are drawn in the browser from the stored numbers, so no images are generated on the server. Results are cached by model id and input hash.

**Checks before an explanation is trusted**

1. Additivity: base value plus contributions equals the model's raw output within a tolerance.
2. Stability: under small input perturbations and bootstrap refits, the rank correlation of the top-k features stays high.
3. Sanity: a model trained on shuffled labels shows near-zero attributions.
4. Agreement: global SHAP ranking is compared with permutation importance.
5. Human review: faculty read a sample of 20 explanations and judge whether they are plausible.

**Guardrails.** The wording is associational ("is associated with"), never causal advice. No explanation is shown when the prediction is gated off. Features that could proxy a sensitive attribute are reviewed with the fairness audit, which also compares mean contributions across groups as a diagnostic.

## Skill recommendation methodology

Recommendations come from the gap between what a posting needs and what the résumé evidences, ranked by importance and demand and ordered by prerequisites. They do not promise that learning a skill raises anyone's chance of placement.

1. **Evidence level per skill.** A skill gets 0 if only listed, 1 if used in a project, 2 if used in an internship or backed by a certificate. Only skills the student has confirmed are counted.
2. **Gap score.** For each posting skill *s* with weight *w*: gap = w × (1 − evidence/2). Missing skills score the full weight; weakly evidenced skills score part of it.
3. **Priority.** Gap score multiplied by demand, where demand is the share of currently open postings that require the skill. Mandatory skills always rank above preferred ones. Postings the student is ineligible for (for example a CGPA cut-off) are excluded first.
4. **Order.** A prerequisite graph curated by faculty (SQL before PostgreSQL, HTML and CSS and JavaScript before React, Python before Pandas). The learning path is the gap set in topological order, with the top 3 to 5 items shown.
5. **Resources.** A curated catalogue maintained by admins (title, provider, hours, free or paid, link, reviewer), stored on the skill. Links are never generated by a model, so none can be invented.
6. **Optional what-if.** When the placement model has passed its gate, the student can see how the predicted band moves if a skill were added to the profile. It is labelled an association in past data, not a cause, and is hidden otherwise.

**How it is judged on real data**

- Faculty rate the top five recommendations for a sample of 30 real résumés; the measure is precision at 5 and rater agreement.
- A pilot with real students collects a usefulness score and whether they opened a resource.
- No claim of improved placement is made unless a later batch is compared with a control group, which this project does not plan to run.

**Safeguards.** Sensitive attributes are never inputs. Alternatives for other role families are always shown, so a gap in one posting is not read as a verdict on the student.

**Updated 2026-11-02.** Recommendations are shown both below and above the similarity
threshold. Below it they come with the reasons for the low score, the matched, missing and
weakly evidenced skills, and template-based job-specific suggestions (see "Requirements update
2026-11-02"). The what-if (item 6, Method 2) needs a served probability, so it never runs below
the threshold.

**Status 2026-11-02: no curated catalogue is active.**

* The only prerequisite and resource files are unreviewed drafts, kept inactive.
* A catalogue loads only with a verification manifest bound to the file's hash.
* So items 4 and 5 currently fall back to priority order and "no curated resource yet".
* Details: [recommend.md](recommend.md#curated-catalogues).

## Student dashboard design

The student dashboard has eight screens and one rule: every number shows what it is based on and how uncertain it is. Students never see a rejection; they see a match, the reasons, and what to do next.

| Screen | Purpose | Content |
| --- | --- | --- |
| Sign-in and consent | Lawful start | Plain-language purposes, policy version, a withdraw option, kept in the consent log |
| Home | Orientation | Résumé status, latest match, readiness band, next three actions |
| Résumé upload and review | Build a correct profile | Drag-and-drop upload, parsing progress, parsed education, skills, projects and internships with confidence flags the student can edit and confirm. Academic marks come from college records and are read-only |
| Companies | Choose where to apply | Published postings with the job description and skills; **Apply** (built, 2026-11-03) |
| Job match | Understand fit | Choose a posting; overall match 0 to 100 with three sub-scores (skills, wording, meaning); matched and missing skills; section-level highlights. Updated 2026-11-02: reached by applying; shows the fixed threshold of 25 and passed or not; below it, the reasons, weakly evidenced skills, the skill plan and job-specific suggestions, with "update résumé and analyse again" |
| Placement readiness | Understand the outlook | After the data gate: a band with an interval. Before it: the indicative readiness score. A "Why" panel with the SHAP waterfall and plain sentences, a link to the model card, and the statement that it is not a guarantee |
| Skill plan | Act | Prioritised gaps, an ordered learning path with curated resources, tick-off, and alternative role families |
| History | See progress | Timeline of résumé versions with match and readiness side by side. Updated 2026-11-02: the résumé versions moved to My Resume and the application history is My Applications (built 2026-11-03) |
| Privacy | Control | Download my data, delete a résumé or the account, view the consent log |

**Design rules**

- Uncertainty is always visible: intervals, sample sizes and model date.
- The language is associational and encouraging, and avoids words such as "rejected" or "fail".
- Accessibility to WCAG 2.1 AA, a responsive layout that works on a phone, and loading, empty and error states on every screen.
- A student can see only their own data; sensitive attributes are never displayed or editable here.
- Long operations (parsing, embeddings) run as background jobs with a visible status, never a frozen page.

**Stack.** React with Tailwind CSS, a typed API client generated from the OpenAPI document, and SHAP charts drawn in the browser from stored numbers.

## Admin dashboard design

The admin dashboard has nine screens for the placement office and the project team. It supports decisions by people; it does not make them, and every view of a student's data is written to the audit log.

| Screen | Purpose | Content |
| --- | --- | --- |
| Cohort overview | Monitor | Registered students, résumés parsed, parse-failure rate, match distribution by role family, readiness-band counts, filters for batch and branch |
| Postings | Manage jobs | Create or edit a job description, review extracted skills, mark mandatory or preferred, set weights and the screening threshold, version history. Updated 2026-11-02: no threshold field (fixed at 25, shown read-only); publish and unpublish actions (built) |
| Shortlist | Support selection | Students ranked for a posting, eligibility filter, per-student reasons, CSV export, and a log of every manual override with its reason. Updated 2026-11-02: becomes the applicants view (built 2026-11-03: Applicants › Applications, with the ranked shortlist and override log as a subtab): all applicants, qualified applicants (≥ 25) and below-threshold applicants shown separately, each with the similarity breakdown, outlook and explanation; résumé review with a stated purpose |
| Student drill-down | Review one case | Profile, résumé, match, prediction, explanation and audit trail |
| Models and experiments | Govern models | Registry, the 12-combination results with intervals, data fingerprints, model cards, promote and retire actions |
| Fairness audit | Check equity | Metrics by group with group size and interval, before and after mitigation, alerts when a pre-agreed limit is crossed; groups below the minimum size are suppressed |
| Feedback analytics | Learn from drives | Aspect-by-sentiment heat map per drive, consented sample comments, model confidence. **Superseded 2026-11-02:** counts only, no comment text for any role; admin-configured aspects ([feedback.md](feedback.md)) |
| Data governance | Stay compliant | Consent status, deletion requests, retention jobs, annotation progress and rater agreement |
| Operations | Keep it running | Job queue, parser failures, latency, drift monitors, audit-log search |

**As built:** [admin_dashboard.md](admin_dashboard.md) (the fairness screen is not built; see the scope change at the top).

**Access.** Two admin roles: viewer (read-only, no personal text) and editor (can change postings, thresholds and promote models). Student-level views require a stated purpose, which is logged.

**Design rules.** Every chart shows its sample size and interval. Metrics from synthetic or demonstration data are watermarked and cannot be exported. Model promotion needs a passing checklist (data gate, calibration, fairness audit, leakage audit) and a second approver.

## API architecture

A versioned REST API under `/api/v1`, built with FastAPI. Anything slow (parsing, embeddings, SHAP) runs as a background job: the endpoint answers `202 Accepted` with a job id and the client follows the job's status. The synopsis asks for one endpoint group per module; this follows that, with the ML code in a separate internal service the public API calls.

| Group | Method and path | Purpose | Access |
| --- | --- | --- | --- |
| Auth | `POST /auth/login`, `/auth/refresh`, `/auth/logout` | Sign in, rotate tokens | Public, then any |
| Auth | `GET /me`, `POST /me/consents`, `DELETE /me` | Profile, consent changes, deletion request | Student |
| Résumés | `POST /resumes` | Upload (multipart); returns a job id | Student |
| Résumés | `GET /resumes`, `GET /resumes/{id}`, `DELETE /resumes/{id}` | List, read, delete own résumés | Student |
| Résumés | `GET /resumes/{id}/profile`, `PATCH /resumes/{id}/profile` | Read and confirm or correct the parsed profile | Student |
| Jobs | `GET /jobs/{id}`, `GET /jobs/{id}/events` | Background-job status; server-sent events | Owner |
| Postings | `GET /postings`, `GET /postings/{id}` | Browse open postings | Any |
| Postings | `POST /postings`, `PUT /postings/{id}`, `POST /postings/{id}/extract-skills` | Manage descriptions and weights | Admin editor |
| Match | `POST /matches`, `GET /matches/{id}` | Similarity with breakdown for a résumé and posting | Student, admin |
| Roles | `POST /roles/classify` | Role suitability probabilities for a résumé | Student, admin |
| Prediction | `POST /predictions`, `GET /predictions/{id}` | Placement probability or readiness score, with the gate status; refused (409) unless the match reaches the posting's `match_threshold` ([workflow.md](workflow.md#step-4-screening)). Superseded 2026-11-02: refused unless the similarity score is at least the fixed 0.25 | Student, admin |
| Applications | `POST /applications`, `GET /applications`, `GET /applications/{id}`, `POST /applications/{id}/reanalyse` | Apply, application history, re-analysis (**built**, step 4) | Student |
| Postings | `POST /postings/{id}/publish`, `POST /postings/{id}/unpublish` | Publish control (**built**, step 4) | Admin editor |
| Admin | `GET /admin/postings/{posting_id}/applicants`, `GET /admin/postings/{posting_id}/applicants/{application_id}`, `/resume`, `/resume/file` | Applicants by qualification; detail and résumé review with purpose; original file for editors from an encrypted store only (**built**, step 5) | Admin |
| Prediction | `GET /predictions/{id}/explanation` | SHAP contributions and summary | Student, admin |
| Skills | `GET /recommendations`, `POST /recommendations/{id}/progress` | Gap list, learning path, tick-off | Student |
| Admin | `GET /admin/overview`, `GET /admin/students/{id}`, `GET /admin/shortlist` | Cohort, drill-down, ranked shortlist | Admin |
| Admin | `GET/POST /admin/models`, `POST /admin/models/{id}/promote`, `GET /admin/experiments` | Registry, promotion, 12-combination results | Admin editor |
| Admin | `GET /admin/placement-study`, `GET /admin/college-check` | Placement-study arms (SIMULATION), real college dataset check | Admin |
| Admin | `GET /admin/fairness` | Metrics by group with sizes and intervals | Admin |
| Admin | `POST /admin/feedback/import`, `GET /admin/feedback/analytics`, `GET/PUT /admin/feedback/aspects` | Feedback ingestion, aspect-sentiment counts, aspect configuration (import and PUT: admin editor, audited) | Admin |
| Admin | `POST /admin/annotations`, `GET /admin/governance`, `GET /admin/audit-log` | Labels, consents, audit trail | Admin |
| System | `GET /healthz`, `GET /readyz`, `GET /openapi.json` | Health checks and the machine-readable contract | Public |

**Conventions**

- **Auth.** OAuth2 password flow with a 15-minute JWT access token and a rotating refresh token in an HTTP-only cookie. A role check runs on every route and a student can reach only their own rows.
- **Schemas.** Pydantic models for every request and response; the OpenAPI document generates the typed React client.
- **Errors.** `application/problem+json` (RFC 9457) with a stable error code.
- **Responses from ML endpoints** always carry `model_version`, `data_gate_status` and, for predictions, the interval.
- **Safety.** Per-user rate limits, upload size and type checks, request ids in logs, idempotency keys on uploads, and CORS limited to the front-end origin.
- **Internal service.** The `ml-service` exposes parse, embed, match, predict and explain to the API on a private network only.

## The 12-combination study on real data

The 12 combinations (4 representations by 3 classifiers) are compared on real, human-labelled role-suitability data, using repeated, group-aware, nested cross-validation and paired statistics. They are run on placement outcomes too, but only if the label gate is passed. Your list replaces the synopsis's "BERT alone" with "TF-IDF alone"; I follow your list, and BERT alone can be added as an extra arm.

**Representations (all fitted inside each training fold)**

| Representation | Setting |
| --- | --- |
| TF-IDF | Unigrams and bigrams, English stop-words, 5,000-term cap as in the synopsis, sublinear TF, L2 norm |
| Word2Vec | Pretrained 300-dimensional vectors loaded through Gensim, mean of known words, L2 norm. A second arm trained on the training fold alone is run only to show how weak it is at this size |
| TF-IDF + Word2Vec | TF-IDF reduced by SVD (at most 50 components, because there are only about 115 training résumés per fold) concatenated with the IDF-weighted Word2Vec mean; each block L2-normalised |
| TF-IDF + BERT | The same TF-IDF block, plus frozen `bert-base-uncased` mean-pooled with chunking, reduced by PCA to at most 50 components fitted per fold |

**Classifiers.** Logistic regression (L2, balanced class weights), Random Forest (500 trees) and SVC (linear and RBF kernels, with probability outputs). Hyper-parameters come from an inner 3-fold grid search.

**Tasks**

1. **Role suitability (primary).** Each résumé is labelled by at least two annotators with every role family it suits (for example backend, web, data and ML, cloud, embedded, mobile). It is analysed as multi-label, with a single-label "primary role" arm kept so the synopsis's accuracy figure can still be reported.
2. **Placement selection (secondary, gated).** Only if the data gate in the prediction section is passed.

**Protocol**

- **Splitting.** Five repeats of stratified 5-fold cross-validation, with students from the same duplicate or team-project cluster always in the same fold. That gives 25 outer test folds.
- **No leakage by construction.** Every vectoriser, SVD and PCA lives in a scikit-learn Pipeline and is refitted on each training fold. Frozen BERT and pretrained Word2Vec have nothing fitted to the data.
- **Controls.** Majority-class baseline, a keyword-rule baseline, and a shuffled-label run that must score at chance, which would expose any leak.
- **Metrics.** Macro-F1 (primary), balanced accuracy, Matthews correlation, per-role recall, log-loss, and training and inference time.
- **Statistics.** Mean and standard deviation over the 25 folds with bootstrap intervals taken over students. A Friedman test across the 12 cells, then paired Wilcoxon signed-rank tests with Holm correction. A winner is named only if the adjusted p-value is below 0.05 and the interval of the difference excludes zero.
- **Data sufficiency.** A learning curve of score against training size shows whether more labelled résumés would still help.
- **Records.** Folds, seeds, data fingerprints and every score are saved to the `experiments` table.

**What to expect, honestly.** With 144 résumés, an accuracy interval is about ±0.04 to ±0.07, and each role has perhaps 25 to 60 positive examples. Differences smaller than about 0.05 macro-F1 will not be resolvable, so several combinations will be statistically tied. A score of 95% is credible only if the roles are separable almost by keyword, which the data will show. If annotator agreement (Cohen's κ) is below 0.6, the labels themselves limit every combination.

**Annotation effort (my estimate).** 144 résumés, two annotators, about 3 minutes each, is roughly 14 hours in total. Similarity ratings for 60 résumés against 5 postings by 3 raters at about 1 minute a pair is about 15 hours.

## Development roadmap

The plan has six overlapping phases and six gates over 18 weeks. The synopsis allows 10 weeks because it assumes the data and labels already exist; parsing, annotation, privacy work and two dashboards add scope, and the least predictable time is outside engineering: approvals and the placement office's records.

&#91;embedded content: development roadmap · 6 phases, 6 gates, weeks 1 to 18 (assumes three people)\]

| Phase | Main deliverables |
| --- | --- |
| 0 Approvals and data | Decisions D1 to D12, ethics and consent, label definitions, annotation guidelines, real postings and outcome records requested, repository, containers and CI skeleton |
| 1 Platform and parsing | Database and migrations, authentication, upload and job queue, parser first version, hand-annotated sample and the parser's measured accuracy |
| 2 Similarity and role study | Skill taxonomy, similarity signals and human ratings, role annotation, the 12-combination study, best role model served by the API |
| 3 Prediction and fairness | Application-level dataset, baselines, calibrated models, ablation with and without similarity, SHAP, fairness audit |
| 4 Dashboards and advice | Skill recommendations, student and admin dashboards, feedback analytics |
| 5 Testing and report | Unit, integration and end-to-end tests, security review, performance check, deployment, final evaluation and documentation |

**Critical path.** Approvals and labels, then parsing and skills, then similarity, then prediction. Platform work (database, authentication, CI) runs in parallel from week 3 and does not depend on real data.

**If a gate fails.** G2 failing means revising the annotation guidelines and relabelling, which delays the role study but not the platform. G3 failing does not stop the project: the prediction module ships as the readiness score, which is the honest result for the data available.

## Approvals I need before any coding

Twelve decisions. Replying "approve with your recommendations" accepts the right-hand column as written; no code is started until you reply.

| # | Decision | Options | My recommendation |
| --- | --- | --- | --- |
| D1 | Placement label and unit | Application-level outcomes across companies; student-level "placed anywhere"; UBS only | Application-level as primary, student-level as secondary, UBS as a case study. UBS-only cannot be evaluated |
| D2 | Source of real outcome data | Placement-office records of past batches; the 731-record academic dataset the synopsis plans to source, if its licence allows | Placement-office records. I cannot confirm that the 731-record data is available to you, and it has no résumé text, so it supports only an academic-features baseline |
| D3 | Role labels | Faculty annotation of your real résumés; a public labelled résumé corpus | Annotate your real résumés (at least two annotators). A public corpus only as extra training, flagged as a different population |
| D4 | Synthetic data | None at all; or keep the earlier files as watermarked test fixtures | Never used for training, evaluation or any reported number. Keep as fixtures for automated tests and interface demos only, unless you prefer deletion |
| D5 | Sensitive attributes | Collect gender, category and region with consent, audit-only; or skip quantitative fairness | Collect with consent, audit-only. Without them, fairness stays a process description |
| D6 | Job descriptions | Real UBS description plus at least 4 other real postings, supplied by the placement office | Supply them; I will not write or scrape descriptions |
| D7 | Sentence-embedding model for similarity | `bert-base-uncased` only; also evaluate one non-MiniLM sentence model | Evaluate one, chosen on human ratings. **Decided:** `bert-base-uncased` only |
| D8 | Timeline | The synopsis's 10 weeks, or about 18 weeks | 18 weeks for this scope with three people; 10 weeks only if dashboards and ABSA shrink |
| D9 | Feedback analytics | Keep as admin-only exploratory with pretrained baselines; or drop | Keep, small, with intervals reported |
| D10 | Institutional permission and consent | Obtain approval and a student consent process first | Required before any real student data is processed |
| D11 | Deployment | Local Docker Compose as in the synopsis; or hosted | Local Docker Compose for the project, with the same containers deployable later |
| D12 | Acceptance targets | Fixed 95% and 81% accuracy; or the gate with intervals and baseline comparison | The gate with intervals; report whatever the real data supports |

**First actions once approved (Phase 0).** Draft the consent text and ethics request; agree the label definitions; write the annotation guidelines; collect the postings; request the placement outcome records; and set up the repository, containers and continuous integration, which need no real data.
