# Skills, postings and similarity (modules M2, M3)

Design: docs/architecture.md, "Résumé–job-description similarity methodology". This page
describes what is built, how to run it and what is still missing.

## Skill taxonomy (ml/skills)

- Format: CSV `canonical_name,category,aliases,prerequisites[,case_sensitive]`, lists separated
  by `|`, or JSON `{"skills": [{canonical_name, category, aliases, prerequisites,
  case_sensitive}]}`. The loader refuses duplicate names, an alias claimed by two skills,
  unknown or self prerequisites and prerequisite cycles.
- Version: `tax-<12 hex>`, a hash of the sorted content, so row order does not matter.
- Import: `make taxonomy-import TAXONOMY=file.csv` (running stack) or
  `POST /api/v1/admin/skills/import` (admin_editor, multipart `file`). Upsert by canonical
  name; skills missing from the file are kept and listed in the response (`kept_not_in_file`)
  because postings and résumés may point at them.
- **Draft taxonomy:** `data/taxonomy/draft_taxonomy_2026.csv` (97 skills, gitignored with the
  rest of data/). Its entries come from the most frequent skills in the 144 curated college
  résumés, and its aliases are the spellings students actually used (react.js, reactjs, nodejs,
  dbms, oops, vs code, ...). **It is a draft for faculty review**: the categories,
  prerequisites, the choice of what counts as one skill (is "MERN Stack" a skill?) and the soft
  skills all need a decision by the team.

### Matcher (`TaxonomySkillMatcher`)

Order: exact canonical name (confidence 0.95), then alias (0.9), then RapidFuzz `ratio` ≥ 90
on names and aliases of at least 6 characters (0.8 × ratio/100). Tokens keep `C++`, `C#`,
`Node.js`, `.NET` and `scikit-learn` intact. The longest window wins ("React Native" before
"React"). Short names (C, R) and flagged names (Go) match only as written. Each skill is
returned once per text, with the sentence it was found in as evidence. On the 144 real résumés
the draft taxonomy finds a median of 20 skills per résumé (2,288 exact, 472 alias and 42 fuzzy
sightings); the fuzzy ones are almost all singular and plural forms ("Operating System").

The parse job stores one `resume_skills` row per skill (the most confident sighting). The
backend pushes the taxonomy to ml-service (`PUT /taxonomy`) whenever ml-service answers
`taxonomy_out_of_date`, then retries once.

## Postings

`/api/v1/postings`: list (students see open ones only), get (`?version=n` for admins), versions,
create, PUT (adds a version; send `base_version` to get 409 if someone saved in between), DELETE
(archives). Only admin_editor writes. Skills must be canonical taxonomy names.

`POST /postings/{id}/extract-skills` proposes skills found in the description, with
requirement type and weight: a sentence cue ("must", "required" → mandatory; "preferred",
"a plus", "nice to have" → preferred) wins over the section heading, and the default is
mandatory. Weights default to 1.0 (mandatory) and 0.5 (preferred). Nothing is saved: the editor
reviews the list and saves it with PUT.

Descriptions are entered by the placement office as supplied by the company. The system never
writes, scrapes or generates job descriptions.

## Similarity signals (ml/similarity)

| Signal | Computation | Notes |
|---|---|---|
| coverage | C(R,J) = Σ w over matched skills / Σ w over posting skills | matched (with evidence), missing, mandatory_missing |
| lexical | TF-IDF cosine, whole résumé (minus header) vs posting core text | vocabulary fitted offline on résumés only |
| semantic | frozen bert-base-uncased, mean-pooled, cosine per section (skills, projects, experience) vs posting core text; mean over sections present | texts over 512 tokens are split into 510-token windows plus CLS/SEP and averaged, weighted by token count |
| combined | Σ wᵢ·signalᵢ with wᵢ ≥ 0 and Σ wᵢ = 1, renormalised over available signals | equal by default, flagged `unvalidated` |

- Posting "core text" removes boilerplate sections (about us, benefits, how to apply,
  equal opportunity) and boilerplate sentences before TF-IDF and embedding.
- E-mails and phone numbers are masked again before any model sees résumé text (names were
  masked at parse time). A test sends unmasked contact details and checks that neither model
  receives them.
- `EmbeddingModel` is a Protocol (`model_version`, `embed(texts)`). `SIMILARITY_EMBEDDING_MODEL`
  names a local model directory; MiniLM is refused. Models load with `local_files_only`, and
  ml-service has no outbound network.
- Embeddings are cached by sha256(model_version, text), in memory and on disk
  (`SIMILARITY_EMBEDDING_CACHE`, the `embedding_cache` volume in Compose).
- Every response carries `method`, `model_version` (engine, taxonomy, TF-IDF, embedding and
  weights versions), `weights_validated` and `weights_source`. `GET /matches/{id}` also carries
  `data_gate_status: not_applicable`: a similarity score is not a placement probability.

### Artifacts

- bert-base-uncased (`google-bert/bert-base-uncased`, revision
  `86b5e0934494bd15c9632b12f734a8a67f723594`) is downloaded while the ml-service image is
  built and baked into it at `/srv/models/hf/bert-base-uncased`. No download happens at request
  time (`HF_HUB_OFFLINE=1`).
- TF-IDF: `make similarity-fit-tfidf` fits on `college_2026_curated` and writes
  `data/models/similarity/tfidf/` (vectoriser plus metadata with the dataset fingerprint, the
  hash of the résumé ids and the artifact sha256). Compose mounts it read-only; ml-service
  checks the fingerprint at load. Without it, the lexical signal is reported unavailable and the
  weights are renormalised. When a rated sample is used for validation, refit with
  `--exclude-ids` so the evaluation résumés are not in the vocabulary.

## Matches

`POST /api/v1/matches {resume_id, posting_id}` → 202 with `match_url` and `job_url`; the
worker computes the match against the posting's current version and stores it in
`similarity_results` (method, score, subscores, model_version, weights_validated,
taxonomy_version). Each POST adds a row, so earlier results stay as history. Students can match
only their own parsed résumés against open postings.

## Validation: `make similarity-validate`

Ratings format: docs/ratings_schema.json, registered as `data/datasets/fit_ratings/` with a
manifest (synthetic false). Scores come from `make similarity-export`. The report
(`data/results/similarity_validation/report.json`) gives Krippendorff's α (ordinal), and for
every signal and the combination, Spearman and Kendall against the consensus rating plus mean
NDCG@10 per posting, each with a 95% bootstrap interval over résumés. Weights are fitted by
non-negative least squares only with ≥ 100 pairs rated by ≥ 3 raters and α ≥ 0.6, checked
out-of-fold. The script then writes `weights.json`; set `SIMILARITY_WEIGHTS_FILE` to use it.
With no ratings, it prints these steps and the equal weights stay.

## Decisions to review (differences from docs/architecture.md)

1. The architecture lists `similarity_results` as "unique on all five" columns. The build keeps
   every computation as history (one row per request) instead. A unique key would hide
   reruns after a model or taxonomy change. Please confirm or overrule.
2. Only bert-base-uncased is implemented as the semantic model. Word2Vec averaging (also a
   candidate) is not built; it can be added behind the same `EmbeddingModel` interface if the
   ratings show a reason to compare.

## Tests

`tests/test_skills.py` (aliases ReactJS→React, C++, C#, Node.js, scikit-learn; fuzzy cut-off;
taxonomy errors), `tests/test_similarity.py` (hand-computed coverage, determinism, chunking of a
1,200-token text, cache, masking), `tests/test_similarity_validate.py`,
`tests/test_ml_service.py`, and `tests/test_postings_api.py` (integration: import, CRUD and
versions, extract-skills with the taxonomy push, parse job storing skills, match end to end).
