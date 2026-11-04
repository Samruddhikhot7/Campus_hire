# Student dashboard

The student side of the web app (`frontend/src/student/`), at `/`. The placement office's
screens are at `/admin`. Design: [architecture.md, Student dashboard design](architecture.md#student-dashboard-design).
Stack: React 18, TypeScript, Vite, Tailwind CSS, React Query, React Router, the generated client
in `frontend/src/api/schema.ts` (`make client`).

## Screens

Five main tabs (approved 2026-11-02, built 2026-11-03; [architecture.md, Navigation](architecture.md#navigation-approved-2026-11-02-built)):
**Dashboard, My Resume, Companies, My Applications, Skill Development.** Privacy & consent is a
header link beside Sign out. Sign-in, consent and detail views are not tabs. The old `/plan` and
`/history` redirect to `/skills` and `/applications`.

| Route | Screen | API |
| --- | --- | --- |
| (signed out) | Sign-in | `POST /auth/login` (M9, not built yet) or the interim dev id |
| `/consent` | Purposes (from `GET /me`), policy version, agree or withdraw | `GET /me`, `POST /me/consents` |
| `/` Dashboard | Résumé status, latest analysis, next three actions | `GET /resumes`, `GET /analyses`, `GET /analyses/{id}` |
| `/resume` My Resume | PDF-only upload (drag and drop or picker; other types are stopped in the browser and refused by the API with 415), parsing progress over SSE, editable profile cards with confidence flags, confirm; the timeline of résumé versions | `POST /resumes`, `GET /jobs/{id}/events`, `GET/PATCH /resumes/{id}/profile`, `GET /skills` |
| `/companies` Companies | Published postings: title, description, skills, closing date; refetched every minute and on focus. **Apply** creates one student application per posting and opens it; an applied posting links to its application | `GET /postings`, `GET /postings/{id}`, `POST /applications`, `GET /applications` |
| `/applications` My Applications | Every application: applied date, the latest similarity score out of 100 against the fixed 25, the result (at or above / below the threshold for now / being analysed), the outlook kind | `GET /applications` |
| `/applications/:id` | The latest analysis in full (below), "Update résumé and analyse again", and every analysis behind the application | `GET /applications/{id}`, `POST /applications/{id}/reanalyse`, `POST /analyses/{id}/explain`, `POST /recommendations/{id}/progress` |
| `/applications/:id/analyses/:analysisId`, `/analysis/:id` | One analysis: step tracker; similarity score (floor of 100 × score) with the fixed threshold; below 25 the stored reasons (`gate.reasons`), no outlook; at 25 or above the placement probability with its interval and its position against the model's decision threshold (gate passed), or the "Indicative readiness score: not a placement probability" (gate not passed); below 25 "The matching threshold (25 / 100) has not been met, so no placement prediction was generated."; Why (SHAP); matched, weakly evidenced and missing skills; job-specific suggestions; skills plan | `GET /analyses/{id}`, `GET /analyses/{id}/events` |
| `/skills` Skill Development | Per analysis: matched, weakly evidenced and missing skills, job-specific suggestions, the plan with tick-off | as above |
| `/privacy` (header link) | Download my data, delete a résumé, request account deletion, consent log | `GET /me/export`, `DELETE /resumes/{id}`, `DELETE /me`, `GET /me/consents` |

Every screen has loading, empty and error states. Until consent is active, only Consent and
Privacy open.

## Rules and where they are enforced

* **Simulation mode.** `provenance.ts` inspects every JSON response. Once any object has
  `data_provenance: "synthetic"`, a persistent banner with the API's `banner` text is shown on
  every screen and `SimBadge` marks every score. It resets on sign-out.
* **Nothing hard-coded.** Scores, intervals, thresholds, precision, recall, placed rate,
  positives, model versions, sentences, scope notes and plan reasons are rendered from the
  response. The track-record sentence is a template filled with `precision_at_threshold` and
  `recall_at_threshold` (`analysis.tsx::trackRecord`).
* **The data gate.** A probability is shown only when `kind` is `probability` and
  `data_gate_status` starts with `passed`. Otherwise the indicative readiness score is shown, or
  nothing.
* **Below the threshold.** "Not a close match for this role yet", the missing skills and the
  plan, with no outlook.
* **409, no model available** (a 409 whose code names a model, or an analysis that stopped with
  `model_unavailable`): the screen shows "No model is available yet" and nothing else.
* **Wording.** `words.ts::soften` rewrites "rejected", "fail…" and "unplaceable" in any API text
  shown; statuses go through `stepState`, `gateWord` and `parseWord`.
* **Academic fields** are labelled "as stated on your résumé (unverified)" and are never shown
  as verified.
* **Tokens.** The access token is held in memory (`session.ts`). The refresh token is the API's
  HttpOnly cookie. Nothing goes to `localStorage` or `sessionStorage`. Server-sent events are
  read with `fetch` (`sse.ts`) because `EventSource` cannot send an Authorization header.

## Authentication status

`/auth/login`, `/auth/refresh` and `/auth/logout` (module M9) do not exist in the API yet. The
token code path is built and is used when `VITE_DEV_AUTH` is not `true`. Until M9 lands, run
with `DEV_AUTH_ENABLED=true`. docker compose passes that value to the web container as
`VITE_DEV_AUTH`, and the sign-in screen then asks for a student id (kept in memory only).

## Tests

```bash
make web-test   # Vitest (Node 22): banner and badge, track record, scope_note, wording,
                # below-threshold view, 409 state, data gate; FIXTURE responses only
make up && make web-e2e   # Playwright: the full journey with tests/fixtures/FIXTURE_resume_text.pdf,
                          # on a desktop and a 360 px viewport
```

The end-to-end test publishes a FIXTURE posting as an admin editor through the API, then
archives it.

Accessibility, checked on 2026-11-01 against the running stack:

* Lighthouse accessibility scored 100 on the sign-in page.
* axe-core 4.10 (WCAG 2.1 A and AA, plus best practice) reported no violations on all nine
  screens.

Lighthouse could not score the signed-in screens: its CLI reloads the page, and a reload drops
the in-memory session.
