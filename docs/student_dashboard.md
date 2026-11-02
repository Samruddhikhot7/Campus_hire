# Student dashboard

The student side of the web app (`frontend/src/student/`), at `/`. The placement office's
screens are at `/admin`. Design: [architecture.md, Student dashboard design](architecture.md#student-dashboard-design).
Stack: React 18, TypeScript, Vite, Tailwind CSS, React Query, React Router, the generated client
in `frontend/src/api/schema.ts` (`make client`).

## Screens

> **Navigation change approved 2026-11-02 (not built yet).** The screens below will be regrouped
> into five main tabs, reusing every component listed here. See
> [architecture.md, Navigation](architecture.md#navigation-approved-2026-11-02-proposed-not-built).


| Route | Screen | API |
| --- | --- | --- |
| (signed out) | Sign-in | `POST /auth/login` (M9, not built yet) or the interim dev id |
| `/consent` | Purposes (from `GET /me`), policy version, agree or withdraw | `GET /me`, `POST /me/consents` |
| `/` | Résumé status, latest analysis, next three actions | `GET /resumes`, `GET /analyses`, `GET /analyses/{id}` |
| `/companies` | Published postings: title, description, skills, closing date (`valid_until`); refetched every minute and on focus | `GET /postings`, `GET /postings/{id}`, `POST /analyses` |
| `/resume` | Drag-and-drop upload (the API accepts PDF only since step 4; the screen's file picker follows in step 6), parsing progress over SSE, editable profile cards with confidence flags, confirm | `POST /resumes`, `GET /jobs/{id}/events`, `GET/PATCH /resumes/{id}/profile`, `GET /skills` |
| `/analysis/:id` | Step tracker; match; below-threshold view or outlook; Why (SHAP waterfall, companion detail); skills plan | `GET /analyses/{id}`, `GET /analyses/{id}/events`, `POST /analyses/{id}/explain`, `POST /recommendations/{id}/progress` |
| `/plan` | The skills plan of an analysis, with tick-off | as above |
| `/history` | Timeline of résumé versions and analyses, match and outlook side by side | `GET /resumes`, `GET /analyses`, `GET /analyses/{id}` |
| `/privacy` | Download my data, delete a résumé, request account deletion, consent log | `GET /me/export`, `DELETE /resumes/{id}`, `DELETE /me`, `GET /me/consents` |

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
