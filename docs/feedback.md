# Feedback analytics (admin only)

`ml/feedback`, `POST /api/v1/admin/feedback/import` (admin editor) and
`GET /api/v1/admin/feedback/analytics` (admin).

## Import

* **Columns.** A CSV with the columns `drive_or_company,text,date,consent`, where `date` is
  YYYY-MM-DD or empty. Any other column is ignored and never stored, for example a roll number,
  a name or an e-mail.
* **Consent.** Rows whose consent is not yes, y, true or 1 are dropped, and the import reports
  how many.
* **Masking.** E-mail addresses, phone numbers and labelled names ("Name: …") in the text are
  masked before storage and analysis.
  * A name written into running text cannot be found without a model.
  * So no endpoint ever returns feedback text, and the analytics output carries only counts.

## Aspects and sentiments

* **Configuration.** Ten aspects and three sentiments are configured in
  `configs/feedback.json`.
  * **Aspects:** recruiter response, HR round, technical round, salary, logistics,
    communication, timeline, interview difficulty, information provided, overall.
  * **Sentiments:** positive, neutral, negative.
* **Baseline** (`ml/feedback/lexicon.py`): a hand-written lexicon and rules, standard library
  only.
  1. Sentences are split again at contrastive words such as "but" and "however".
  2. A clause belongs to every aspect whose keyword it contains, or to "overall" if none.
  3. Its score is +1 per positive term and −1 per negative term. A negation within three tokens
     before a term flips that term.
  4. The sign of the summed scores per aspect gives the text's sentiment for that aspect.

  Its accuracy is unknown until `make feedback-eval` runs on labelled rows.
* **Other classifiers** plug in behind the `AspectSentimentModel` interface. A pretrained
  zero-shot classifier is not included: one is added only after a specific model is approved.

## Analytics

`GET /admin/feedback/analytics` returns heat-map data: for each drive or company, aspect ×
sentiment counts and the number of feedback texts. With nothing imported it answers
`{"status": "empty", "message": "no feedback imported"}`.

## Fine-tuning (optional, offline)

* **Model.** `ml/feedback/finetune.py` fine-tunes `BertForSequenceClassification` on the local
  `bert-base-uncased`. The input is `[CLS] sentence [SEP] aspect [SEP]` and there are three
  labels.
* **Minimum.** It runs only with at least `finetune.min_labelled_rows` labelled rows (500 by
  default). Below that it refuses and says how many more are needed.

## Evaluation: `make feedback-eval`

```
make feedback-eval PROVENANCE=real FEEDBACK_LABELS=data/annotations/feedback_labels.jsonl [FINETUNE=1]
```

* **Labels.** Faculty-labelled rows, one JSON object per line:
  `{"sentence", "aspect", "sentiment"}`. The runner never creates labels.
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
