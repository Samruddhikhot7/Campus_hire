# Feedback analytics (admin only)

`ml/feedback`, `app/services/feedback.py`, `app/api/feedback.py`. This is feedback about
placement drives and the recruitment process. It is separate from the student skill
recommendations and never reads résumés, students or applications.

| Endpoint | Who | What |
| --- | --- | --- |
| `POST /api/v1/admin/feedback/import` | admin editor; audited (`feedback.import`); `Idempotency-Key` honoured | Import a consented CSV; answers the import counts |
| `GET /api/v1/admin/feedback/analytics` | admin viewer or editor | Heat-map counts. The same answer for both roles: no text |
| `GET /api/v1/admin/feedback/aspects` | admin viewer or editor | The active aspect configuration |
| `PUT /api/v1/admin/feedback/aspects` | admin editor; audited (`feedback.aspects_update`) | Save a new aspect configuration and re-analyse the stored texts |

A student gets 403 and an unauthenticated caller 401 on every one of them. Sign-in is the
development sign-in (`X-Dev-*`), not production authentication (CLAUDE.md rule 14).

## Import

* **Columns.** A CSV with the columns `drive_or_company,text,date,consent`, where `date` is
  YYYY-MM-DD or empty. Any other column is ignored and never stored, for example a roll number,
  a name or an e-mail.
* **Consent.** Rows whose consent is not yes, y, true or 1 are dropped, and the import reports
  how many.
* **Malformed rows** (no drive or company, no text, a bad date) are dropped and counted.
* **Known companies only.** `drive_or_company` is free text, so it could hold a person's name.
  * A row is kept only when the value matches the name of a company already stored in the
    system (`companies`, active or archived), ignoring case and spacing.
  * It is then stored under the stored name.
  * Any other value is dropped and counted as `rows_dropped_unknown_company`. It is never stored
    or echoed back, and no company name is made up.
  * To import feedback for a company, add the company first (Companies & Job Postings). A drive
    is identified by its company and the `date` column.
* **The answer** has counts only: `rows_total`, `rows_imported`, `rows_dropped_no_consent`,
  `rows_dropped_invalid`, `rows_dropped_unknown_company`, the method and
  `data_provenance: "real"`. No row content. (`feedback_imports.rows_dropped_invalid` stores
  invalid and unknown-company rows together; no schema change.)
* **Masking.** E-mail addresses, phone numbers and labelled names ("Name: …") in the text are
  masked before storage and analysis.
  * A name written into running text cannot be found without a model.
  * So no endpoint ever returns feedback text, for any role, and the analytics output carries
    only counts.
* **Stored.** `feedback_imports` (counts, the file's SHA-256, the importing admin) and
  `feedback_entries` (drive or company, date, masked text, aspect sentiments). No student
  identifier is stored.

## Aspects and sentiments

* **Defaults.** Ten aspects and three sentiments in `configs/feedback.json`.
  * **Aspects:** recruiter response, HR round, technical round, salary, logistics,
    communication, timeline, interview difficulty, information provided, overall.
  * **Sentiments:** positive, neutral, negative.
* **Admin configuration** (`ml/feedback/aspects.py`). An admin editor replaces the aspects and
  their keywords with `PUT /admin/feedback/aspects`:

  ```json
  {"aspects": {"venue": ["venue", "seating"], "overall": []}, "fallback_aspect": "overall"}
  ```

  * **Limits.** 1 to 10 aspects. Names are snake_case. 1 to 50 keywords per aspect; the
    fallback aspect may have none. No keyword may belong to two aspects.
  * **Refused** when an aspect name or keyword contains a sensitive-attribute word
    (`refused_aspect_terms` in `configs/feedback.json`, CLAUDE.md rule 4). Feedback is never
    grouped by a sensitive attribute.
  * **Stored** as an append-only version in `feedback_aspect_configs` (migration 0014). The
    latest version is active; with none, the file defaults apply.
  * **Re-analysis.** Saving re-analyses every stored text with the new aspects. The method
    version becomes `feedback-lexicon-1+aspects-<n>`, so every stored analysis says which
    configuration produced it.
  * **The lexicon** (sentiment words, negations) is edited only in `configs/feedback.json`,
    never through the API.
* **Baseline** (`ml/feedback/lexicon.py`): a hand-written lexicon and rules, standard library
  only.
  1. Sentences are split again at contrastive words such as "but" and "however".
  2. A clause belongs to every aspect whose keyword it contains, or to the fallback aspect if
     none.
  3. Its score is +1 per positive term and −1 per negative term. A negation within three tokens
     before a term flips that term.
  4. The sign of the summed scores per aspect gives the text's sentiment for that aspect.
* **Limitations of the baseline.** It misses:
  * sarcasm;
  * words it does not list;
  * negation further away than the window;
  * aspects that are implied but not named.

  Its accuracy is unknown until `make feedback-eval` runs on labelled rows. No claim of
  human-level accuracy is made.
* **No zero-shot classifier.** None is approved and none is included. The fine-tuned BERT below
  plugs in behind the `AspectSentimentModel` interface.

## Analytics

`GET /admin/feedback/analytics` returns heat-map data and counts only:

| Field | Meaning |
| --- | --- |
| `groups[]` | Per drive or company: `drive_or_company`, `n_feedback` and `cells` (aspect → sentiment → count) |
| `rows[]` | The same counts flat, ready for a heat map: `drive_or_company`, `aspect`, `sentiment`, `count` |
| `aspects`, `sentiments`, `n_feedback` | The active configuration and the total number of texts |
| `n_feedback_unmatched_company` | Stored texts whose drive or company is not a stored company name (for example imported before the check, or a company since renamed). Counted, never named, and left out of `groups` and `rows` |
| `method`, `method_note`, `model_confidence` | The method version and its limits (a label, not a probability) |
| `data_provenance` | `real` |

* **No text.** No feedback text, sample comment or student identifier is returned, to any role.
  The masked sample comments shown to editors before 2026-11-02 were removed.
* **Empty.** With nothing imported it answers
  `{"status": "empty", "message": "no feedback imported", "groups": [], "data_provenance": "real"}`.
* **On the dashboard.** The Feedback analytics subtab sits inside the Model Analytics tab, so
  there is no sixth main tab (docs/architecture.md, Navigation). The screen shows the heat maps,
  the import counts and a "counts only" note; it has no comment text.

## Fine-tuning (optional, offline)

* **Model.** `ml/feedback/finetune.py` fine-tunes `BertForSequenceClassification` on the local
  `bert-base-uncased`, with the existing Transformers dependency. The input is
  `[CLS] sentence [SEP] aspect [SEP]` and there are three labels.
* **Minimum.** It runs only with at least `finetune.min_labelled_rows` labelled rows (500 by
  default, configurable in `configs/feedback.json`). Below that it refuses before any work and
  reports the count, for example "fine-tuning refused: 9 labelled rows, at least 500 are needed
  (491 more)".
* **Labels only.** It never trains on unlabelled feedback and never uses baseline predictions as
  labels. A labels file with a row that lacks a configured aspect or a sentiment is refused
  (exit status 2): nothing is trained.

## Evaluation: `make feedback-eval`

```
make feedback-eval PROVENANCE=real FEEDBACK_LABELS=data/annotations/feedback_labels.jsonl [FINETUNE=1]
```

* **Provenance.** `PROVENANCE` is required (no default); without it the runner refuses
  (CLAUDE.md rule 1).
* **Labels.** Faculty-labelled rows, one JSON object per line:
  `{"sentence", "aspect", "sentiment"}`. The runner never creates labels. Aspects are checked
  against `configs/feedback.json`, not against an aspect configuration saved through the API.
* **Folds.** Stratified k-fold on the sentiment, seeded. k is at most the size of the smallest
  class. The baseline and the fine-tuned model are scored on the same folds. There is never a
  single 80/20 split.
* **Reported.** Measured on the pooled out-of-fold predictions:
  * macro-F1 and per-class F1;
  * accuracy beside the majority-class baseline;
  * 95% bootstrap intervals over rows.
* **Saved.** `data/results/feedback_eval/<time>/metrics.json` holds the labels' SHA-256 and the
  fold assignment.

No feedback and no labels exist yet, so nothing has been measured.
