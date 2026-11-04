// The admin dashboard end to end on the running stack (make up, DEV_AUTH_ENABLED=true).
// Companies and postings go through the real API; the similarity threshold is fixed at 25. The models page and the
// real-data check read FIXTURE responses (tests/fixtures/FIXTURE_study_api.json, a FIXTURE
// real-data run) through page.route: the stack in CI has no study results and no registered
// college dataset, and synthetic and real results never come from the same place.
import { randomUUID } from "node:crypto";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { expect, type Page, test } from "@playwright/test";

const here = path.dirname(fileURLToPath(import.meta.url));
const FIXTURE = JSON.parse(readFileSync(path.resolve(here, "../../../tests/fixtures/FIXTURE_study_api.json"), "utf-8")) as {
  study: { banner: string; serving_cell: string };
  cells: Record<string, unknown>;
  compare_matrix: unknown;
  learning_curves: unknown;
};
const EDITOR_ID = randomUUID();

async function signIn(page: Page, role: "admin_editor" | "admin_viewer", adminId = randomUUID()) {
  await page.addInitScript(([id, r]) => localStorage.setItem("campus.devIdentity", JSON.stringify({ adminId: id, role: r })), [adminId, role] as const);
}

async function fixtureStudy(page: Page) {
  const reply = (body: unknown) => ({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
  await page.route(/\/api\/v1\/admin\/placement-study(\/.*)?$/, (route) => {
    const u = new URL(route.request().url()).pathname;
    const cell = /\/cells\/(\w+)$/.exec(u);
    if (cell) return route.fulfill(reply(FIXTURE.cells[cell[1]]));
    if (u.endsWith("/compare-matrix")) return route.fulfill(reply(FIXTURE.compare_matrix));
    if (u.endsWith("/learning-curves")) return route.fulfill(reply(FIXTURE.learning_curves));
    if (u.endsWith("/placement-study")) return route.fulfill(reply(FIXTURE.study));
    return route.continue();
  });
}

test("an editor creates a company and a posting, and a student sees it", async ({ page, browser }) => {
  const tag = randomUUID().slice(0, 8);
  const company = `FIXTURE Admin Corp ${tag}`;
  const title = `FIXTURE admin role ${tag}`;
  await signIn(page, "admin_editor", EDITOR_ID);
  await page.goto("/admin/companies");

  await page.getByRole("button", { name: "New company" }).click();
  await page.getByLabel("Company name").fill(company);
  await page.getByLabel("Sector").fill("FIXTURE");
  await page.getByRole("button", { name: "Save company" }).click();
  await expect(page.getByRole("button", { name: company })).toBeVisible();

  await page.getByRole("button", { name: "New posting" }).click();
  const form = page.getByRole("form", { name: "Posting" });
  await form.getByLabel("Company", { exact: true }).selectOption(company);
  await form.getByLabel("Title", { exact: true }).fill(title);
  await form.getByLabel(/Job description/).fill(`FIXTURE job description ${tag}.\nRequirements: Python and SQL. Docker is a plus.`);
  await expect(form.getByLabel("Similarity threshold")).toHaveText("25 out of 100 (fixed)");
  const closing = new Date(Date.now() + 30 * 86_400_000).toISOString().slice(0, 10);
  await form.getByLabel("Closing date").fill(closing);
  await form.getByRole("button", { name: "Save posting" }).click();
  await expect(page.getByText(/Saved as version 1\. Students see this version/)).toBeVisible();
  await expect(page.getByText(/unvalidated/).first()).toBeVisible(); // the validation banner

  // The extracted skills: mark one preferred and save them as a new version.
  const extracted = page.getByRole("table", { name: "Extracted skills" });
  if (await extracted.isVisible({ timeout: 30_000 }).catch(() => false)) {
    const first = extracted.getByRole("combobox").first();
    await first.selectOption("preferred");
    await page.getByRole("button", { name: "Save these skills (new version)" }).click();
    await expect(page.getByText(/Saved as version 2/)).toBeVisible();
  }

  // The student sees the posting on their next request.
  const student = await browser.newPage();
  await student.goto("/");
  await student.getByLabel("Student id").fill(randomUUID());
  await student.getByRole("button", { name: "Sign in" }).click();
  await student.getByRole("button", { name: /I agree to policy/ }).click();
  await student.getByRole("navigation", { name: "Main" }).getByRole("link", { name: "Companies" }).click();
  await expect(student.getByRole("region", { name: `${company}: ${title}` })).toBeVisible();
  await student.close();
});

test("the threshold is fixed: shown read-only and refused by the API", async ({ page }) => {
  const tag = randomUUID().slice(0, 8);
  const company = `FIXTURE Threshold Corp ${tag}`;
  const headers = { "X-Dev-Admin-Id": EDITOR_ID, "X-Dev-Role": "admin_editor" };
  expect((await page.request.post("/api/v1/companies", { headers, data: { name: company, sector: "FIXTURE" } })).status()).toBe(201);
  const refused = await page.request.post("/api/v1/postings", { headers, data: { company, title: `FIXTURE threshold role ${tag}`, description: "FIXTURE description. Python.", match_threshold: 0.3 } });
  expect(refused.status()).toBe(422);
  const created = await page.request.post("/api/v1/postings", { headers, data: { company, title: `FIXTURE threshold role ${tag}`, description: "FIXTURE description. Python." } });
  expect(created.status()).toBe(201);
  expect(((await created.json()) as { match_threshold: number }).match_threshold).toBe(0.25);

  await signIn(page, "admin_editor", EDITOR_ID);
  await page.goto("/admin/companies");
  await page.getByRole("button", { name: `${company}: FIXTURE threshold role ${tag}` }).click();
  const form = page.getByRole("form", { name: "Posting" });
  await expect(form.getByLabel("Similarity threshold")).toHaveText("25 out of 100 (fixed)");
  await expect(form.getByRole("spinbutton", { name: /threshold/i })).toHaveCount(0);
});

test("the admin dashboard has exactly five main tabs", async ({ page }) => {
  await signIn(page, "admin_viewer");
  await page.goto("/admin");
  const nav = page.getByRole("navigation", { name: "Admin" });
  await expect(nav.getByRole("link")).toHaveText(["Dashboard", "Companies & Job Postings", "Applicants", "Model Analytics", "Audit & Privacy"]);
  await page.goto("/admin/models"); // an old route opens its new place
  await expect(page).toHaveURL(/\/admin\/analytics\/models$/);
});

test("the models page renders the FIXTURE study and the threshold explorer moves", async ({ page }) => {
  await fixtureStudy(page);
  await signIn(page, "admin_viewer");
  await page.goto("/admin/analytics/models");
  await expect(page.getByRole("note", { name: "Simulation mode" }).first()).toHaveText(FIXTURE.study.banner);
  for (let i = 1; i <= 16; i++) await expect(page.getByRole("heading", { level: 2, name: new RegExp(`^${i} · `) })).toBeVisible();
  await expect(page.getByRole("table", { name: "Leaderboard" }).getByRole("row")).toHaveCount(18);

  const slider = page.getByLabel("Move the marker along the saved sweep");
  const matrix = page.getByTestId("confusion-matrix").first();
  const before = await matrix.innerText();
  await slider.focus();
  for (let i = 0; i < 10; i++) await page.keyboard.press("ArrowLeft"); // keyboard only
  await expect(matrix).not.toHaveText(before);
  await expect(page.getByTestId("threshold-readout")).not.toContainText("nearest saved point to the chosen threshold");
  await page.getByRole("button", { name: "Back to chosen" }).click();
  await expect(page.getByTestId("threshold-readout")).toContainText("nearest saved point to the chosen threshold");
});

test("an admin viewer has no write, run or promote control", async ({ page }) => {
  await fixtureStudy(page);
  await signIn(page, "admin_viewer");
  const write = /^(New company|New posting|Edit|Archive|Restore|Save|Publish|Unpublish|Promote|Approve|Run|Import|Override|Record override)/;
  for (const screen of ["dashboard/overview", "dashboard/health", "companies", "applicants/list", "applicants/shortlist", "analytics/models", "analytics/real-data", "analytics/feedback", "audit/governance", "audit/access-log"]) {
    await page.goto(`/admin/${screen}`);
    await expect(page.getByRole("navigation", { name: "Admin" })).toBeVisible();
    await expect(page.getByText("Loading…")).toHaveCount(0);
    const labels = await page.getByRole("button").allInnerTexts();
    expect(labels.filter((l) => write.test(l.trim())), screen).toEqual([]);
  }
  // A write the interface does not offer is refused by the API as well.
  const viewer = { "X-Dev-Admin-Id": randomUUID(), "X-Dev-Role": "admin_viewer" };
  expect((await page.request.post("/api/v1/companies", { headers: viewer, data: { name: "FIXTURE refused" } })).status()).toBe(403);
});

test("the real-data check runs on a FIXTURE dataset and shows the banner", async ({ page }) => {
  const banner = "DEMONSTRATION on real résumés: the model was trained on simulated data and this dataset has only 1 placed résumés; this is not a measured accuracy";
  let ran = false;
  let purpose = "";
  await page.route(/\/api\/v1\/admin\/real-data-check(\/run)?$/, async (route) => {
    const request = route.request();
    if (request.method() === "POST") {
      ran = true;
      purpose = request.headers()["x-purpose"] ?? "";
      return route.fulfill({ status: 202, contentType: "application/json", body: JSON.stringify({ run_id: "FIXTURE-run", job_id: "FIXTURE-job", status: "queued", data_provenance: "real" }) });
    }
    const body = ran
      ? {
          status: "ready",
          run_id: "FIXTURE-run",
          dataset: "FIXTURE_college",
          dataset_sha256: "FIXTURE",
          model_version: "FIXTURE-model",
          data_provenance: "real",
          model_data_provenance: "synthetic",
          created_at: "2026-11-01T00:00:00Z",
          banner,
          n_resumes: 4,
          n_parse_failures: 0,
          vocabulary_coverage: { real_mean: 0.8, training_reference: { mean: 0.95, p10: 0.9, p50: 0.95, p90: 0.98, n: 10, split: "validation" }, note: "FIXTURE note" },
          score_histogram: Array.from({ length: 10 }, (_, i) => ({ from: i / 10, to: (i + 1) / 10, count: i < 4 ? 1 : 0 })),
          threshold: 0.3,
          n_flagged_at_threshold: 1,
          labelled_placed: [{ record_ref: "FIXTURE-0001", rank: 2, of: 4, percentile: 66.7, probability: 0.25 }],
        }
      : { status: "empty", message: "no real-data check has been run", data_provenance: "real" };
    return route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
  });
  await signIn(page, "admin_editor");
  await page.goto("/admin/analytics/real-data");
  await page.getByRole("button", { name: "Run the model on the college dataset" }).click();
  await page.getByPlaceholder(/Purpose/).fill("FIXTURE demonstration for the review");
  await page.getByRole("button", { name: "Run the check" }).click();
  await expect(page.getByRole("note", { name: "Demonstration on real résumés" })).toHaveText(banner);
  expect(purpose).toBe("FIXTURE demonstration for the review");
  await expect(page.getByText("2 of 4")).toBeVisible();
  await expect(page.getByText("simulation", { exact: true })).toHaveCount(0); // never beside the study
});
