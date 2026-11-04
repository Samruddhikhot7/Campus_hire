// The student journey end to end on the running stack, with the FIXTURE PDF. An admin editor
// publishes two FIXTURE postings through the API: one asking for skills the FIXTURE résumé
// shows (similarity at or above the fixed 25) and one asking for none of them (below 25). The
// student signs in, consents, uploads and confirms the résumé, applies to both, reads both
// branches, the skill development tab and the history, then deletes their data.
import { randomUUID } from "node:crypto";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { type APIRequestContext, expect, type Page, test } from "@playwright/test";

const FIXTURE_PDF = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../tests/fixtures/FIXTURE_resume_text.pdf");
const EDITOR = { "X-Dev-Admin-Id": randomUUID(), "X-Dev-Role": "admin_editor" };
const FORBIDDEN = /\b(rejected|fail\w*|unplaceable)\b/i;

async function noForbiddenWords(page: Page) {
  expect(await page.locator("body").innerText()).not.toMatch(FORBIDDEN);
}

async function publish(request: APIRequestContext, tag: string, title: string, skills: string[]): Promise<string> {
  const company = `FIXTURE E2E Corp ${tag}`;
  await request.post("/api/v1/companies", { headers: EDITOR, data: { name: company, sector: "FIXTURE" } });
  const closing = new Date(Date.now() + 30 * 86_400_000).toISOString().slice(0, 10);
  const posting = await request.post("/api/v1/postings", {
    headers: EDITOR,
    data: {
      company,
      title,
      description: `FIXTURE job description ${tag}.\nRequirements: ${skills.join(", ")}.`,
      skills: skills.map((skill, i) => ({ skill, requirement_type: i === 0 ? "mandatory" : "preferred", weight: 1 })),
      visible_to_students: true,
      valid_until: closing,
    },
  });
  expect(posting.status(), await posting.text()).toBe(201);
  return ((await posting.json()) as { posting_id: string }).posting_id;
}

test("student journey @responsive", async ({ page, request }) => {
  const tag = randomUUID().slice(0, 8);
  const company = `FIXTURE E2E Corp ${tag}`;
  const near = `FIXTURE e2e role ${tag}`;
  const far = `FIXTURE e2e far role ${tag}`;

  // --- the placement cell publishes two postings (admin editor, through the API)
  const skills = (await (await request.get("/api/v1/skills", { headers: EDITOR })).json()) as { canonical_name: string }[];
  expect(skills.length, "import a skill taxonomy first (make taxonomy-import)").toBeGreaterThan(0);
  const pick = (names: string[]) => names.filter((s) => skills.some((k) => k.canonical_name === s));
  const matching = pick(["Python", "SQL", "Docker"]);
  const unrelated = pick(["Kubernetes", "TensorFlow", ".NET", "Kotlin", "Swift"]);
  expect(matching.length && unrelated.length, "the taxonomy needs Python/SQL and some unrelated skills").toBeTruthy();
  const ids = [await publish(request, tag, near, matching), await publish(request, tag, far, unrelated)];
  // The threshold is fixed: a posting cannot set its own (CLAUDE.md rule 11).
  const refused = await request.put(`/api/v1/postings/${ids[0]}`, { headers: EDITOR, data: { company, title: near, description: "FIXTURE", match_threshold: 0.1 } });
  expect(refused.status()).toBe(422);
  expect(((await refused.json()) as { code: string }).code).toBe("threshold_fixed");

  // --- sign in and consent
  await page.goto("/");
  const studentId = randomUUID();
  await page.getByLabel("Student id").fill(studentId);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByRole("heading", { name: "Consent" })).toBeVisible();
  await page.getByRole("button", { name: /I agree to policy/ }).click();
  await expect(page.getByRole("heading", { name: "Dashboard" })).toBeVisible();
  const nav = page.getByRole("navigation", { name: "Main" });
  await expect(nav.getByRole("link")).toHaveText(["Dashboard", "My Resume", "Companies", "My Applications", "Skill Development"]);
  await noForbiddenWords(page);

  // --- the new postings are listed, with the closing date
  await nav.getByRole("link", { name: "Companies" }).click();
  const card = page.getByRole("region", { name: `${company}: ${near}` });
  await expect(card).toBeVisible();
  await expect(card).toContainText(matching[0]);

  // --- upload the FIXTURE PDF, watch it parse, confirm the profile
  await nav.getByRole("link", { name: "My Resume" }).click();
  await page.locator("#resume-file").setInputFiles(FIXTURE_PDF);
  await expect(page.getByRole("button", { name: "Confirm my profile" })).toBeVisible({ timeout: 180_000 });
  await expect(page.getByText("as stated on your résumé (unverified)").first()).toBeVisible();
  await page.getByRole("button", { name: "Confirm my profile" }).click();
  await expect(page.getByRole("button", { name: "Profile confirmed" })).toBeVisible();
  await expect(page.getByRole("region", { name: "Résumé versions" })).toContainText("Version 1 (latest)");

  // --- apply to the near posting: at or above 25, the placement workflow runs
  await nav.getByRole("link", { name: "Companies" }).click();
  await page.getByRole("button", { name: `Apply to ${company}: ${near}` }).click();
  await expect(page.getByRole("navigation", { name: "Analysis steps" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Similarity with the job description" })).toBeVisible({ timeout: 300_000 });
  await expect(page.getByText(/threshold 25 \/ 100/)).toBeVisible();
  const outlook = page.getByRole("heading", { name: "Placement outlook" });
  await expect(outlook).toBeVisible({ timeout: 300_000 });
  await expect(page.getByText(/Placement probability \(calibrated\)|Indicative readiness score: not a placement probability/).first()).toBeVisible({ timeout: 300_000 });
  if (await page.getByText("Placement probability (calibrated)").count()) {
    await expect(page.getByTestId("decision")).toContainText("the model's decision threshold");
    await expect(page.getByTestId("track-record")).toContainText("in 100");
  }
  // Why: with a served probability the SHAP explanation must be computed (ml-service container,
  // explain queue) and read back ready; otherwise the screen says why there is none.
  const why = page.getByRole("region", { name: "Why" });
  await expect(why).toBeVisible({ timeout: 300_000 });
  if (await page.getByText("Placement probability (calibrated)").count()) {
    const explain = why.getByRole("button", { name: "Explain this result" });
    if (await explain.isVisible()) await explain.click();
    await expect(why.getByRole("img")).toBeVisible({ timeout: 300_000 });
    const mine = { "X-Dev-Student-Id": studentId };
    const apps = (await (await request.get("/api/v1/applications", { headers: mine })).json()) as { title: string; latest_analysis_id: string }[];
    const latest = apps.find((a) => a.title === near)?.latest_analysis_id;
    const b = (await (await request.get(`/api/v1/analyses/${latest}`, { headers: mine })).json()) as {
      stages: { explain: { status: string; payload?: { status: string; model_version: string; data_provenance: string; method?: string; error?: string | null; explanation?: { contributions?: unknown[] | Record<string, number> } } } };
    };
    const x = b.stages.explain;
    const n = x.payload?.explanation?.contributions ? Object.keys(x.payload.explanation.contributions).length : 0;
    console.log(`SHAP-VERIFY ${JSON.stringify({ stage: x.status, status: x.payload?.status, method: x.payload?.method, model_version: x.payload?.model_version, data_provenance: x.payload?.data_provenance, contributions: n, error: x.payload?.error ?? null })}`);
    expect(x.status).toBe("ready");
    expect(x.payload?.status).toBe("ready");
    expect(x.payload?.data_provenance).toBe("synthetic");
    expect(x.payload?.model_version).toBeTruthy();
    expect(n).toBeGreaterThan(0);
  } else {
    await expect(why).toContainText(/No explanation|becomes available/);
  }
  await expect(page.getByRole("region", { name: "Skills plan" })).toBeVisible({ timeout: 300_000 });
  await noForbiddenWords(page);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);

  // --- apply to the far posting: below 25, no outlook; reasons, skills and suggestions instead
  await nav.getByRole("link", { name: "Companies" }).click();
  await page.getByRole("button", { name: `Apply to ${company}: ${far}` }).click();
  await expect(page.getByRole("heading", { name: "Not a close match for this role yet" })).toBeVisible({ timeout: 300_000 });
  await expect(page.getByLabel("Why the score is low")).toContainText("threshold is 25");
  await expect(page.getByRole("region", { name: "Missing skills" })).toContainText(unrelated[0]);
  await expect(outlook).toHaveCount(0);
  await expect(page.getByText(/has not been met, so no placement prediction was generated/).first()).toBeVisible();
  await expect(page.getByText(/Placement probability|readiness/i)).toHaveCount(0);
  await expect(page.getByRole("region", { name: "Update résumé and analyse again" })).toBeVisible();
  await noForbiddenWords(page);

  // --- my applications: both, each with its result
  await nav.getByRole("link", { name: "My Applications" }).click();
  await expect(page.getByRole("region", { name: `${company}: ${near}` })).toContainText("at or above the threshold");
  await expect(page.getByRole("region", { name: `${company}: ${far}` })).toContainText("matching threshold not met");

  // --- skill development
  await nav.getByRole("link", { name: "Skill Development" }).click();
  await expect(page.getByRole("heading", { name: "Skill Development" })).toBeVisible();
  await expect(page.getByRole("region", { name: "Skills plan" })).toBeVisible({ timeout: 300_000 });

  // --- privacy & consent (a header link, not a tab): consent log, delete, request deletion
  await page.getByRole("link", { name: "Privacy & consent" }).click();
  await expect(page.getByRole("region", { name: "Consent log" })).toContainText("consent given");
  await page.getByRole("button", { name: /Delete the résumé uploaded/ }).click();
  await page.getByRole("button", { name: "Yes, delete this résumé" }).click();
  await expect(page.getByText("The résumé and its profile were deleted.")).toBeVisible();
  await page.getByRole("button", { name: "Request account deletion" }).click();
  await page.getByRole("button", { name: "Yes, request deletion" }).click();
  await expect(page.getByText(/Deletion requested/)).toBeVisible();
  await noForbiddenWords(page);

  // --- the FIXTURE postings are archived again
  for (const pid of ids) await request.delete(`/api/v1/postings/${pid}`, { headers: EDITOR });
});
