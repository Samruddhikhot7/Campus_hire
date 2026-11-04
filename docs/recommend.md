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

## Method 1: posting-based (`ml/recommend/plan.py`, version `recommend-4`)

| Step | Rule |
| --- | --- |
| Evidence | 2 if the skill is named in an internship or a certificate; 1 if in a project; 0 if listed only. A skill the student has not confirmed is missing (also evidence 0, kept apart: see below) |
| Gap | weight × (1 − evidence / 2) |
| FOCUS | Missing: a posting skill the student has not confirmed, gap > 0 |
| IMPROVE | Confirmed with limited evidence, gap > 0: listed only (evidence 0) or used in a project only (evidence 1) |
| Neither list | Evidence 2 (internship or certification): already demonstrated |
| Category | `missing`: not confirmed; `weak`: confirmed but only in the skills list (evidence 0); `matched`: named in a project, internship or certification (evidence 1 or 2). Unchanged by the list mapping. Every posting skill is in `skills[]` with its `evidence_category` |
| Priority | gap × demand. Mandatory ranks above preferred, then priority, then name |
| Demand | The share of currently open postings (current version, status `open`) that list the skill, as mandatory or preferred. With no open posting at all, demand is undefined: `demand` and `priority` are null, the lists rank by gap, and `demand_note` says so. No demand value is ever filled in |
| Order | A topological sort over `skills.prerequisites` (only a verified catalogue load, below), with the rank breaking ties. At most 5 skills under each heading |
| Cycles | A prerequisite cycle cannot be loaded. If one reaches the ordering anyway, its skills are not forced into an order: they follow the others in rank order, `prerequisite_cycle` lists them and `ordering_note` says so |
| Eligibility | A posting rule (CGPA cut-off, branch, graduation year) is applied only when both the posting and the résumé state a value. Otherwise the answer is "cannot check". Academics are labelled "as stated on your résumé (unverified)" |
| Resources | Only entries from a verified resources load. Otherwise `resource: null` and "no curated resource yet" |

**The list mapping (decided 2026-11-02, final).**

| Evidence | Category | List |
| --- | --- | --- |
| Not confirmed | `missing` | FOCUS |
| Listed only (0) | `weak` | IMPROVE |
| Project only (1) | `matched` | IMPROVE |
| Internship or certification (2) | `matched` | neither |

`recommend-3` (before 2026-11-02) put listed-only skills in FOCUS and only project-only skills in
IMPROVE. The categories, the gap and priority formulas, the ranking and the job-specific
suggestions are unchanged.

* **"Named"** means a whole-word match of the canonical name or an alias in the item's fields,
  so Java is not found in JavaScript.
* **Missing and listed-only are kept apart.** Both have evidence 0, but a listed-only skill is
  `weak` (`confirmed: true`, reason "listed only", IMPROVE) and a missing one is `missing`
  (`confirmed: false`, reason "not on your confirmed skills", FOCUS). A listed-only skill is
  never shown as demonstrated.
* **Without a verified prerequisites load** the response says "prerequisites.csv has not been
  loaded: ordered by priority only".
* **Only posting skills.** No skill outside the selected posting's list is recommended.

## Curated catalogues

Both are maintained by the placement office and faculty. Neither is ever generated.

| Catalogue | Columns |
| --- | --- |
| prerequisites | `skill,prerequisite` (one edge per row) |
| resources | `skill,title,provider,url,hours,cost,reviewer` (`cost` is free or paid) |

**Loading needs a verification manifest.** Every file must come with a JSON manifest in the
format of [catalogue_verification_schema.json](catalogue_verification_schema.json):

```
make recommend-catalogues-import \
  PREREQUISITES=<file> PREREQUISITES_VERIFICATION=<manifest.json> \
  RESOURCES=<file> RESOURCES_VERIFICATION=<manifest.json>
```

* **The manifest** names `catalogue`, the file's `file_sha256`, `verified_by` (a named person
  and role), `verified_on`, `source` and `statement`.
* **It is bound to the exact file.** Change one byte and its hash no longer matches, so an
  edited copy of any file, including a draft, cannot load without a new manifest naming the
  person who checked it.
* **It is refused** when a field is missing, the hash does not match, the date is in the future
  or not YYYY-MM-DD, or `verified_by` or `source` names an AI system, a draft, generated or
  unreviewed data.
* **It is stored** with the load in `catalogue_imports.content`, beside the file's SHA-256.
* **No workflow or table.** This is an explicit attestation, not a review workflow. The software
  checks form, hash and wording; it cannot prove that a person checked every row.

**Refused files.** The whole file is refused for any of:

* the inactive drafts (by fingerprint, whatever manifest comes with them);
* a resources row whose reviewer says UNREVIEWED;
* a skill outside the taxonomy, or a link that is not http(s);
* a self-edge or a cycle.

**Which load counts.**

* **Each load replaces the column for every skill.**
* **Only the latest load of a kind counts, and only if it is verified.** If the latest load is a
  draft or has no manifest (any load made before 2026-11-02), the catalogue is inactive: no
  prerequisites are used or shown and no resource is shown. An older verified load behind it is
  not used either.

**Taxonomy imports never set prerequisites.** The taxonomy file's own prerequisite column is
validated (unknown names are refused) but never stored. The draft prerequisites were built from
it. So:

* `skills.prerequisites` holds only the latest verified load;
* a taxonomy import applies that load again, or clears the column when there is none;
* `GET /skills` shows prerequisites only from a verified load.

### Inactive drafts in data/taxonomy/

`data/taxonomy/prerequisites.csv` (65 edges) and `data/taxonomy/resources.csv` (49 links) are
**inactive, unreviewed drafts** written by Claude on 2026-11-01. Nobody has reviewed them, and
the application does not load, use or show them.

* **Kept unchanged** as draft data on disk (`data/` is gitignored). Their status is also written
  at the top of `data/taxonomy/CATALOGUES_README.md`.
* **Refused by fingerprint** at load: `INACTIVE_DRAFTS` in `ml/recommend/catalogues.py`. The
  resources draft is also refused by its UNREVIEWED reviewer rows.
* **An edited copy is refused** without a manifest bound to its new bytes (above).
* **An earlier load of either draft** in a database is ignored.
* **No default file.** `make recommend-catalogues-import` loads nothing unless a file and its
  manifest are named.

So today every recommendation is ordered by priority with the note "prerequisites.csv has not
been loaded: ordered by priority only", and every skill shows "no curated resource yet". The
project has no review or approval module. A catalogue becomes active only when an
independently verified file and its manifest are supplied.

## Method 2: model-based what-if (`ml/recommend/whatif.py`)

This is an optional second opinion. It runs only while the serving cell is in production with
its data gate passed. On the simulated UBS data the gate status is "passed (synthetic: not
evidence for real students)".

* **Candidates:**
  * with a posting: the posting skills the student has not confirmed;
  * without a posting: up to 15 skills from the stored **skill lift**, only entries whose lift
    and bootstrap interval are both stored and finite. If the model stores no lift, the what-if
    answers `not_available` and nothing is filled in.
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
  * no serving model is in production with its data gate passed;
  * no match has been computed;
  * the similarity score is below the fixed 0.25 (unrounded). Then no what-if job starts, no
    BERT runs, no prediction is made or stored and no probability is shown; Method 1 still
    answers with `status: below_threshold`.
* **Label:**
  * synthetic data: "association learned from simulated outcomes, not advice about real
    hiring", plus the simulation banner;
  * real data: "an association in past data, not a cause".

  It is a simulation of an association, not a promise that learning a skill raises anyone's
  placement probability. The saved résumé and the confirmed profile are never changed.

## Response

`GET /recommendations?resume_id=…&posting_id=…`. `posting_id` is optional: without it, only
Method 2 runs.

| Field | Meaning |
| --- | --- |
| `status` | `below_threshold` (Method 1 shown, no what-if), `pending` (what-if running) or `ready` |
| `focus_skills[]`, `improve_skills[]` | Each row has `skill`, `requirement_type`, `reason`, `evidence_level`, `evidence_category`, `confirmed`, `gap`, `demand`, `priority` (null when demand is unavailable), `order`, `resource` or null, `resource_note`, `done` and `what_if` (change and interval) or null. Without a posting, each row also has `lift` (the stored training-split lift, interval, support) |
| `what_if` | `status`, `results[]`, `label`, `job_id` while pending, or `reason` when not available |
| `method` | `posting_gap` and/or `model_what_if` |
| Gate and model fields | `data_provenance`, `data_gate_status`, `model_version` |
| `scope_note`, `banner` | The scope note; the banner "SIMULATION: synthetic data, labels are simulated, not real placements" whenever the model's data is synthetic |
| Method 1 extras | `eligibility`, `ordering`, `ordering_note`, `prerequisite_cycle`, `demand_note`, `rules`, `note`, `n_focus`, `n_improve` |
| `skill_categories` | `matched[]`, `weak[]`, `missing[]` (each row: `skill`, `requirement_type`, `weight`, `evidence_level`, `evidence`, `counted_in_similarity`), `counts`, `definitions`, `source` |
| `job_suggestions` | `items[]` (each: `order`, `code`, `skill`, `requirement_type`, `category`, `text`, `basis`, `resource`, `resource_note`), `n`, `note` |

**Two sources, kept apart.** The categories come from the confirmed profile. The similarity
score's own matched and missing lists come from the skills the ml-service finds in the résumé
text. They differ when a student removes a parsed skill or adds one, so each category row says
whether the similarity score counted it (`counted_in_similarity`; null before any match).

**Job-specific suggestions** (`app/services/skill_report.py`) are fixed templates filled with this
posting's title and listed skills and the student's own evidence, plus curated resources only.
Nothing is generated, no skill outside the posting's list is suggested, and the text never tells
a student to claim a skill they do not have. Order, at most 10:

| Code | When | Rank |
| --- | --- | --- |
| `add_or_learn` | A posting skill not on the confirmed skills | mandatory 1, preferred 4 |
| `add_evidence` | Confirmed, listed only (weak) | mandatory 2, preferred 5 |
| `not_in_resume_text` | Confirmed, but the similarity score did not find it in the résumé text | mandatory 3, preferred 6 |
| `strengthen_evidence` | Named in a project only (evidence 1) | 7 |

Ties keep Method 1's rank (mandatory first, then priority).

`POST /recommendations/{id}/progress` with `{"skill": "Docker", "done": true}` marks a listed
skill done. A student can mark only their own recommendations (another student gets 404), and
only a skill the recommendation listed (else 422). Progress is stored apart
(`recommendation_progress`): no analysis and no stored explanation is changed.

## Evaluation: `make recommend-eval`

* **Input.** It reads faculty ratings of the top-5 lists from
  `data/annotations/recommendation_ratings.json`, in the format of
  [recommendation_ratings_schema.json](recommendation_ratings_schema.json).
* **Measure.** It reports precision at 5 with a bootstrap interval over résumés. Each list's
  value is the useful items divided by the items rated, at most 5.
* **Missing file.** If the file is missing, it prints what is needed and exits with status 2.
  It never creates ratings.
* **Provenance.** It needs `PROVENANCE=real` or `PROVENANCE=synthetic` (no default: without it
  the runner refuses, CLAUDE.md rule 1), and the ratings
  file's `synthetic` flag must agree.

No ratings exist yet, so no precision has been measured.
