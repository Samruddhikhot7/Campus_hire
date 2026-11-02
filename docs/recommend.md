# Skill recommendations

`ml/recommend`, `GET /api/v1/recommendations`, `POST /api/v1/recommendations/{id}/progress`.
The recommendations tell a student which skills to **focus on** and which to **improve** for a
chosen posting, in a learning order. They make no claim that learning a skill raises anyone's
chance of placement.

## Inputs

* **Confirmed skills.** These are the skills the student confirmed on the profile.
  `PATCH /resumes/{id}/profile` takes `{"skills": [{"skill": "SQL"}, {"skill": "Go", "remove": true}]}`:
  * listing a skill confirms it;
  * a canonical skill the résumé does not show is added with source `student`.

  Unconfirmed skills count as missing.
* **The posting.** Its current version: skills, `mandatory` or `preferred`, and weights.
* **Taxonomy and catalogues.** The skill taxonomy, plus two curated catalogues (below).
* **Academics.** Only as the résumé states them (unverified). No other academic source is read.
* **The serving model,** for Method 2 only.

## Method 1: posting-based (`ml/recommend/plan.py`)

| Step | Rule |
| --- | --- |
| Evidence | 2 if the skill is named in an internship or a certificate; 1 if in a project; 0 if listed only or missing |
| Gap | weight × (1 − evidence / 2) |
| FOCUS | gap > 0 and evidence 0 |
| IMPROVE | evidence 1 |
| Priority | gap × demand, where demand is the share of currently open postings that list the skill. Mandatory ranks above preferred |
| Order | A topological sort over `skills.prerequisites` (from prerequisites.csv), with the rank breaking ties. At most 5 skills under each heading |
| Eligibility | A posting rule (CGPA cut-off, branch, graduation year) is applied only when both the posting and the résumé state a value. Otherwise the answer is "cannot check" |
| Resources | Only entries from resources.csv. Otherwise `resource: null` and "no curated resource yet" |

* **"Named"** means a whole-word match of the canonical name or an alias in the item's fields,
  so Java is not found in JavaScript.
* **Listed-only skills go to FOCUS.** By the rules above, a confirmed skill with no supporting
  item (evidence 0) is a FOCUS skill. Its `reason` says "listed only", so it can be told apart
  from a missing one.
* **Without prerequisites.csv** the response says "prerequisites.csv has not been loaded:
  ordered by priority only". The taxonomy file's own prerequisite column is not used for
  ordering.

## Curated catalogues

Both are maintained by the placement office and faculty. Neither is ever generated.

| File | Columns |
| --- | --- |
| `data/taxonomy/prerequisites.csv` | `skill,prerequisite` (one edge per row) |
| `data/taxonomy/resources.csv` | `skill,title,provider,url,hours,cost,reviewer` (`cost` is free or paid) |

* **Load:** `make recommend-catalogues-import`. If a file is missing, the target prints so.
* **Refused rows:** a skill outside the taxonomy, a non-http(s) link, a self-edge or a cycle
  refuses the whole file.
* **Each load replaces the column for every skill.** The load is recorded in
  `catalogue_imports` with the file's SHA-256.
* **A taxonomy import** rewrites prerequisites from the taxonomy file. The latest
  prerequisites.csv load is then applied again.

**Current catalogues.** `data/taxonomy/prerequisites.csv` (65 edges) and `resources.csv` (49 official free documentation pages, each link checked) are DRAFTS written by Claude on request and not yet reviewed by faculty. See `data/taxonomy/CATALOGUES_README.md`.

## Method 2: model-based what-if (`ml/recommend/whatif.py`)

This is an optional second opinion. It runs only while the serving cell is in production with
its data gate passed. On the simulated UBS data the gate status is "passed (synthetic: not
evidence for real students)".

* **Candidates:**
  * with a posting: the posting skills the student has not confirmed;
  * without a posting: up to 15 skills from the stored **skill lift**.
* **Skill lift.** This is the placed rate with the skill divided by the overall placed rate,
  on the training split, with a bootstrap interval.
  * It is computed offline at training time: in `select.finalize`, or by
    `make placement-study-lift` for an existing record.
  * It is stored in the registry record as `metrics.skill_lift`. Skills listed in fewer than
    `recommend.lift_min_support` training résumés are left out.
  * Training labels are not read at request time.
* **Scoring.**
  * Each candidate is appended to the skills section of the masked résumé text (and to its
    skill list), and the record is rebuilt with `real_record.build`.
  * The full serving pipeline scores the record and every variant.
  * The answer is the change in calibrated probability. Its interval comes from the model's
    bootstrap Platt fits, applied to the base and to the changed score.
* **Asynchronous.**
  * A job goes on the `recommend` queue, and the `recommend-worker` runs it through
    ml-service `POST /placement/whatif`. BERT never runs inside the request.
  * Results are cached in `what_if_results` by (model version, record hash, skill). Another
    request, or another posting with the same candidate, reuses them.
* **Not run when:**
  * no match has been computed;
  * the posting has no threshold;
  * the match is below the threshold.
* **Label:**
  * synthetic data: "association learned from simulated outcomes, not advice about real
    hiring", plus the simulation banner;
  * real data: "an association in past data, not a cause".

## Response

`GET /recommendations?resume_id=…&posting_id=…`. `posting_id` is optional: without it, only
Method 2 runs.

| Field | Meaning |
| --- | --- |
| `status` | `below_threshold` (Method 1 shown, no what-if), `pending` (what-if running) or `ready` |
| `focus_skills[]`, `improve_skills[]` | Each row has `skill`, `reason`, `evidence_level`, `priority`, `order`, `resource` or null, `resource_note`, `done` and `what_if` (change and interval) or null |
| `what_if` | `status`, `results[]`, `label`, `job_id` while pending, or `reason` when not available |
| `method` | `posting_gap` and/or `model_what_if` |
| Gate and model fields | `data_provenance`, `data_gate_status`, `model_version` |
| `scope_note`, `banner` | The scope note; the banner whenever the data is synthetic |
| Method 1 extras | `eligibility`, `ordering`, `ordering_note`, `rules`, `note` |

`POST /recommendations/{id}/progress` with `{"skill": "Docker", "done": true}` marks a listed
skill done.

## Evaluation: `make recommend-eval`

* **Input.** It reads faculty ratings of the top-5 lists from
  `data/annotations/recommendation_ratings.json`, in the format of
  [recommendation_ratings_schema.json](recommendation_ratings_schema.json).
* **Measure.** It reports precision at 5 with a bootstrap interval over résumés. Each list's
  value is the useful items divided by the items rated, at most 5.
* **Missing file.** If the file is missing, it prints what is needed and exits with status 2.
  It never creates ratings.
* **Provenance.** It needs `--provenance` (`PROVENANCE=real` by default), and the ratings
  file's `synthetic` flag must agree.

No ratings exist yet, so no precision has been measured.
