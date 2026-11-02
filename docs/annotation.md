# Annotation tool (module M0 ground truth)

Admin screens in the web app (http://127.0.0.1:5173) and the API under
`/api/v1/admin/annotations`. Two tasks, both stored in the `annotations` table:

| Task | Item | Label |
|---|---|---|
| `role_labels` | a résumé | every role family it suits (multi-label) and one primary role |
| `fit_rating` | a résumé and a posting (its current version is stored) | 1-5 |

- **Role list:** `ANNOTATION_ROLE_FAMILIES` (JSON list, backend settings). Default:
  backend, web_frontend, data_ml, cloud_devops, embedded_iot, mobile, which is the example in
  docs/architecture.md. **The team must confirm the list before annotation starts**; changing it
  later makes earlier labels incomparable. `ANNOTATION_GUIDELINES_VERSION` (default `draft-1`)
  is stored with every label.
- **Who:** saving needs `admin_editor`. Any admin can read the agreement report. Each annotator
  must always sign in with the same id, because it is their pseudonymous code in every export.
- **Independence:** lists show how many people labelled an item, never their labels. The rating
  screen shows no system score.
- **Text:** annotators see `text_masked` only (name, e-mail and phone removed).

## Getting the college résumés into the tool

```bash
make taxonomy-import          # first: the loader refuses without a taxonomy
make college-resumes-load     # 144 curated records -> resumes (external_ref college_2026:RESxxxx)
```

Each record's masked text is parsed by ml-service like an uploaded .txt. That gives the résumé
sections, project items (used for split groups) and skills, so it can also be matched against
postings. Loading again skips records already present.

## Agreement report

`GET /admin/annotations/agreement`, the Agreement screen (with a JSON export button), or
`make annotation-agreement`:

- **Role labels:** Cohen's κ per role on the binary "suits this role" decision, for every
  annotator pair sharing at least 5 résumés (with two annotators, their κ); κ of the primary
  role per pair. Target κ ≥ 0.6. A résumé is **flagged** when its annotators disagree on any
  role or on the primary role.
- **Fit ratings:** Krippendorff's α (ordinal) over pairs rated by two or more raters. Target
  α ≥ 0.6. A pair is **flagged** when its ratings span 2 or more points.

Flagged items should be discussed and the guidelines revised (bump the guidelines version);
annotators then re-label, which replaces their earlier label.

## Exports

```bash
make role-labels-export   # -> data/datasets/role_labels (records.jsonl + dataset.json)
make fit-ratings-export   # -> data/datasets/fit_ratings (docs/ratings_schema.json format)
```

Only résumés with two or more annotators are exported. Consensus: a role is positive when a
strict majority of annotators chose it (two annotators: both); the primary role is the majority
choice, or null on a tie. The manifest is `synthetic: false`, copies the consent basis of the
college dataset, and carries the role list and the agreement figures that the study report
quotes.

## Annotation guidelines (draft-1, for the faculty to replace)

Judge from the résumé text only, as a placement officer would: "would I put this student
forward for a typical fresher role in this family?". Tick every family that applies, possibly
none. The primary role is the single best fit. A family suits the student when the résumé shows
hands-on work (projects, internships) in it, not only a listed course or skill. The definitions
of each family belong to the faculty, who should write them here before the first round.

Estimated effort (docs/architecture.md): 144 résumés × 2 annotators × about 3 minutes, roughly
14 hours; fit ratings for 60 résumés × 5 postings × 3 raters, about 15 hours.
