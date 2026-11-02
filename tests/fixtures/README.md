# Test fixtures

Only tiny, hand-made files live here. Every fixture file name starts with `FIXTURE_` and its
content carries the word FIXTURE. Fixtures are never real or realistic student data and are
never imported or read by code under `ml/` (enforced by `tests/test_no_synthetic_in_ml.py`).

## FIXTURE_study_results and FIXTURE_study_api.json

`make_study_results_fixture.py` writes a tiny placement-study result set in the shape of
`results/placement_study/` (17 arms, three academic scenarios, curves, comparison matrix), and
`FIXTURE_study_api.json`: what the `/admin/placement-study*` routes return for it. The scores are
seeded random draws scored with the study's own metric code: FIXTURE values, not results. They
are used by `tests/test_admin_reports.py` and the admin dashboard's Vitest and Playwright tests.
