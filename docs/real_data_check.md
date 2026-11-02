# Real-data check (admin only)

This check is a DEMONSTRATION. The serving model, trained on simulated data, scores the real
college résumés. It never trains on them and never writes to their folder.

* **Start:** `POST /api/v1/admin/real-data-check/run`. It needs an admin editor and the header
  `X-Purpose`. It queues a job on the `realcheck` queue (the `realcheck-worker` service).
* **Folder:** the worker mounts `data/datasets/college_2026_curated` **read-only**.
* **Loader adapter:** `ml/curation/college_adapter.py`. The curated files differ from what the
  app expects, so the adapter translates them. It never changes the files.
  * The manifest states `synthetic: false` but no `provenance`. `registration()` derives
    provenance "real" and counts the records. Register with `make real-dataset-register`.
  * Records become study records:
    * `cgpa_self_reported`, `field_of_study` and `end_year` become the education item, as the
      résumé states them;
    * projects keep their technologies;
    * skills are mapped to canonical taxonomy names, and unknown ones are dropped;
    * internship, certification and achievement counts become items.
  * Name and handles, e-mail and phone are masked again. Then `real_record.build` masks
    institutions, city and state.
* **Refused when:**
  * there is no `consent_basis` in the manifest or the registry;
  * the dataset is not registered with provenance "real";
  * the data file's SHA-256 differs from the registered fingerprint;
  * the serving model is not in production.
* **Stored:** `real_data_check_results`, one row per résumé, with the dataset fingerprint. A row
  holds the masked text, the probability, whether it is flagged at the serving threshold, the
  dataset's own label, and the vocabulary coverage.
* **Summary:** `GET /api/v1/admin/real-data-check` returns:
  * the number of résumés and of parse failures;
  * vocabulary coverage against the training reference (`make placement-study-vocabulary`; 0.968
    on the simulated validation split);
  * the score histogram and the number flagged at the threshold;
  * the rank and percentile of every résumé labelled placed;
  * the banner "DEMONSTRATION on real résumés: the model was trained on simulated data and this
    dataset has only N placed résumés; this is not a measured accuracy".
* **One résumé:** `GET /api/v1/admin/real-data-check/resumes/{ref}` returns the id and masked
  text only. It needs `X-Purpose`, and the view is written to the audit log.

**Open:** `records.jsonl` is mode 600 on the host, so the container user cannot read it. Either
make the file readable to the container user, or run `realcheck-worker` as your user.
