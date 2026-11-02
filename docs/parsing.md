# Résumé parsing (module M1)

Implements the "Résumé parsing workflow" in docs/architecture.md. Parser version:
`parsing-0.1.0` (`ml/parsing/schemas.py`).

## Flow

```
student ── POST /api/v1/resumes ──> api: extension + magic bytes + 5 MB cap; store file; jobs row
                                     │ 202 {resume_id, job_id}           │ RQ enqueue (2 retries)
                                     ▼                                   ▼
          GET /api/v1/jobs/{id}[/events]                 worker ── POST /parse ──> ml-service
                                                           │        validate again, antivirus,
                                                           │        extract, mask, segment, fields
                                                           ▼
                             resumes, resume_text, resume_sections, profile_items
student ── GET/PATCH /api/v1/resumes/{id}/profile: confirm or edit (confirmed_by_student)
```

| Step | Code | Notes |
| --- | --- | --- |
| Validation | `ml/parsing/validation.py` | Standard library only, so the API can import it. `.pdf`/`.docx`/`.txt`; PDF magic `%PDF-`; DOCX must be a zip containing `word/document.xml` (an OLE file is a password-protected Office file); TXT must be UTF-8 without NUL bytes. 5 MB cap, 50 MB uncompressed cap for DOCX. |
| Password-protected PDF | `extract.py` | `doc.needs_pass` (PyMuPDF). A PDF with only an owner password opens without a password and is accepted. |
| Antivirus | `antivirus.py` | `Scanner` interface; `ClamdScanner` speaks clamd INSTREAM over TCP; `DisabledScanner` for development, refused when `APP_ENV=production`. |
| Extraction | `extract.py`, `layout.py` | PyMuPDF; pdfplumber if PyMuPDF fails; pages without text are OCRed with Tesseract through PyMuPDF (300 dpi, `TESSERACT_LANG`, default `eng`). DOCX body order including tables. Two-column reading order from block coordinates (see `layout.py` docstring). |
| PII masking | `pii.py` | Runs right after extraction. Name found without a model (a `Name:` line or the first short title-case line), plus any `known_names`; all occurrences of the full name, each part and handle forms (`first.last`, `firstlast`) become `[NAME]`; e-mails `[EMAIL]`; 10 to 15 digit phone numbers `[PHONE]` (separators never span a line break, so a PIN code above a phone number cannot hide it). A name on a `Name:` declaration line and a fuller name in the header (with a middle name) are both masked. Everything after this step sees only masked text. |
| Sections | `sections.py` | Heading dictionary (summary, education, skills, projects, experience, internships, certifications, achievements, other) with RapidFuzz (ratio ≥ 88) and layout cues (bold, larger font, ALL CAPS, trailing colon, DOCX heading style). With fewer than 2 headings, a rule-based line classifier labels lines by keywords. |
| Fields | `fields.py` | Dates and links by regex; organisations by keyword rules, then spaCy `en_core_web_sm` NER on masked text; project title + technologies. Skills go through `SkillMatcher` (stub returns `[]` until the taxonomy exists). **Academic marks are not extracted**, and `profile_fields.py` has no field for them, so a PATCH cannot add them either. |
| Confidence | `confidence.py` | field confidence = match-type reliability × section reliability. Both tables are priors, to be re-set after the first measurement. Fields below `PARSE_CONFIDENCE_THRESHOLD` (default 0.6) are flagged. Item confidence is its lowest field. |

## API

All under `/api/v1`; errors are `application/problem+json` with a stable `code`.

| Method and path | Result |
| --- | --- |
| `POST /resumes` (multipart `file`) | 202 `{resume_id, job_id, job_url, events_url}`; 413 `file_too_large`; 415 `unsupported_file_type` / `content_does_not_match_extension`; 409 `duplicate_resume` (same file, same student) |
| `GET /resumes`, `GET /resumes/{id}` | Metadata, masked text and sections. `text_raw` is never served. |
| `GET /resumes/{id}/profile` | Items with per-field `value`, `match_type`, `confidence`, `flagged` |
| `PATCH /resumes/{id}/profile` | `{"items": [{"id", "fields": {name: value or null}, "remove"}, {"item_type", "fields"}]}`. Every listed item becomes `confirmed_by_student = true`; edited fields get `match_type: "student"`, confidence 1.0 |
| `DELETE /resumes/{id}` | 204; deletes rows (cascade) and the stored file |
| `GET /jobs/{id}`, `GET /jobs/{id}/events` | Status; SSE `event: status` on every change until `succeeded` or `failed` |

Job statuses: `queued → running → (retrying → running)* → succeeded | failed`. A rejected file
(password protected, malware, unreadable, no text) fails at once and is not retried; its file is
deleted. Errors are stored as codes only.

## Decisions to review (not settled by the architecture)

1. **Identity is interim.** `X-Dev-Student-Id` stands in for authentication, only when
   `DEV_AUTH_ENABLED=true`, refused in production. `resumes.student_id` has no foreign key until
   the `students` table exists.
2. **Experience entries** are stored as `item_type = "internship"` with `data.kind = "experience"`,
   because the approved item types have no `experience`. Alternative: add `experience` to the list.
3. **Section text is masked** and spans are offsets into `text_masked`, so nothing downstream
   handles raw text.
4. **Files are stored on a local volume** (`uploads`, shared by api and worker, mode 0600) behind
   a `FileStore` interface, not in MinIO, and **not encrypted**. MinIO needs an S3 client library
   (e.g. `boto3` or `minio`), which is outside the approved stack; encryption at rest needs a key
   management decision.
5. **No clamd service in compose.** ClamAV images download signatures from the internet, but the
   data networks are internal-only. Options: a clamd container on its own network with outbound
   access, or a host clamd.
6. **The original file name is not stored**; it often contains the student's name.
7. **Language** is a heuristic (`en` if ≥ 90% of letters are ASCII, otherwise `und`); no language
   detection library is in the stack.

## Evaluating the parser: `make parse-eval`

The architecture plans 50 hand-annotated real résumés. The harness (`ml/parsing/evaluate.py`)
reads `data/datasets/parsing_eval/` (gitignored):

```
data/datasets/parsing_eval/
  dataset.json        manifest: synthetic false, sha256 of annotations.json, consent basis
  annotations.json    valid against docs/annotation_schema.json, "synthetic": false
  files/...           the résumé files the annotations list (sha256 checked)
```

It reports field-level precision, recall and F1 per section and per field, section detection,
95% bootstrap intervals over documents (2,000 resamples, seed 20261031), support counts and
failure types with example document ids. Results go to `data/results/parse_eval/`. Without the
dataset it prints what is needed and exits with status 2. It never creates annotations. No
parser accuracy has been measured yet.

## Tests

Fixtures in `tests/fixtures/` are hand-written by `make_fixtures.py` for an invented
"Ada Fixturova" and carry FIXTURE: text PDF, two-column PDF, scanned PDF, encrypted PDF, DOCX,
TXT, a TXT without headings, and a PNG renamed `.pdf`. The oversized file is padded at test time.
`make test-services && make test-integration` runs the API, worker and retry tests against
throwaway postgres and redis.
