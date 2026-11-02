// The student journey end to end on the running stack, with the FIXTURE PDF. An admin editor
// publishes a FIXTURE posting through the API; the student signs in, consents, sees it,
// uploads and confirms the résumé, runs the analysis, reads match, outlook (or the
// below-threshold view), Why and the skills plan, then deletes their data.
import { randomUUID } from "node:crypto";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { expect, type Page, test } from "@playwright/test";

const FIXTURE_PDF = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../tests/fixtures/FIXTURE_resume_text.pdf");
const EDITOR = { "X-Dev-Admin-Id": randomUUID(), "X-Dev-Role": "admin_editor" };
const FORBIDDEN = /\b(rejected|fail\w*|unplaceable)\b/i;

async function noForbiddenWords(page: Page) {
  expect(await page.locator("body").innerText()).not.toMatch(FORBIDDEN);
}

test("student journey @responsive", async ({ page, request }) => {
  const tag = randomUUID().slice(0, 8);
  const company = `FIXTURE E2E Corp ${tag}`;
  const title = `FIXTURE e2e role ${tag}`;

  // --- the placement cell publishes a posting (admin editor, through the API)
  const skills = (await (await request.get("/api/v1/skills", { headers: EDITOR })).json()) as { canonical_name: string }[];
  expect(skills.length, "import a skill taxonomy first (make taxonomy-import)").toBeGreaterThan(0);
  const wanted = ["Python", "SQL", "Docker"].filter((s) => skills.some((k) => k.canonical_name === s));
  const chosen = wanted.length ? wanted : skills.slice(0, 2).map((s) => s.canonical_name);
  expect((await request.post("/api/v1/companies", { headers: EDITOR, data: { name: company, sector: "FIXTURE" } })).status()).toBe(201);
  const closing = new Date(Date.now() + 30 * 86_400_000).toISOString().slice(0, 10);
  const posting = await request.post("/api/v1/postings", {
    headers: EDITOR,
    data: {
      company,
      title,
      description: `FIXTURE job description ${tag}.\nRequirements: ${chosen.join(", ")}.`,
      skills: chosen.map((skill, i) => ({ skill, requirement_type: i === 0 ? "mandatory" : "preferred", weight: 1 })),
      match_threshold: 0,
      visible_to_students: true,
      valid_until: closing,
    },
  });
  expect(posting.status(), await posting.text()).toBe(201);

  // --- sign in and consent
  await page.goto("/");
  await page.getByLabel("Student id").fill(randomUUID());
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByRole("heading", { name: "Consent" })).toBeVisible();
  await expect(page.getByText(/policy draft-1|How your data is used/).first()).toBeVisible();
  await page.getByRole("button", { name: /I agree to policy/ }).click();
  await expect(page.getByRole("heading", { name: "Home" })).toBeVisible();
  await noForbiddenWords(page);

  // --- the new posting is listed, with its closing date
  const nav = page.getByRole("navigation", { name: "Main" });
  await nav.getByRole("link", { name: "Companies and jobs" }).click();
  const card = page.getByRole("region", { name: `${company}: ${title}` });
  await expect(card).toBeVisible();
  await expect(card).toContainText(closing);
  await expect(card).toContainText(chosen[0]);

  // --- upload the FIXTURE PDF, watch it parse, confirm the profile
  await nav.getByRole("link", { name: "Résumé" }).click();
  await page.locator("#resume-file").setInputFiles(FIXTURE_PDF);
  await expect(page.getByRole("button", { name: "Confirm my profile" })).toBeVisible({ timeout: 180_000 });
  await expect(page.getByText("as stated on your résumé (unverified)").first()).toBeVisible();
  await page.getByRole("button", { name: "Confirm my profile" }).click();
  await expect(page.getByRole("button", { name: "Profile confirmed" })).toBeVisible();
  await noForbiddenWords(page);

  // --- run the analysis
  await nav.getByRole("link", { name: "Companies and jobs" }).click();
  await page.getByRole("button", { name: `Analyse my résumé for ${company}: ${title}` }).click();
  await expect(page.getByRole("navigation", { name: "Analysis steps" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Match with the job description" })).toBeVisible({ timeout: 300_000 });
  await expect(page.getByText("Combined match")).toBeVisible();

  const below = page.getByRole("heading", { name: "Not a close match for this role yet" });
  const outlook = page.getByRole("heading", { name: "Placement outlook" });
  await expect(below.or(outlook)).toBeVisible({ timeout: 300_000 });
  if (await outlook.isVisible()) {
    // The outlook settles to a call, or to the indicative readiness score before the data gate.
    await expect(page.getByText(/Likely to be placed|Unlikely to be placed|indicative/).first()).toBeVisible({ timeout: 300_000 });
    if (await page.getByText(/Likely to be placed|Unlikely to be placed/).count()) {
      await expect(page.getByTestId("track-record")).toContainText("in 100");
      await expect(page.getByText("This outlook is a statistical estimate, not a decision or a guarantee.")).toBeVisible();
    }
  }

  // --- Why: computed on request when available, otherwise it says why there is none
  const why = page.getByRole("region", { name: "Why" });
  await expect(why).toBeVisible({ timeout: 300_000 });
  const explain = why.getByRole("button", { name: "Explain this result" });
  if (await explain.isVisible()) {
    await explain.click();
    await expect(why.getByRole("img")).toBeVisible({ timeout: 300_000 });
  } else {
    await expect(why).toContainText(/No explanation|becomes available/);
  }

  // --- the skills plan
  const plan = page.getByRole("region", { name: "Skills plan" });
  await expect(plan).toBeVisible({ timeout: 300_000 });
  await expect(plan.getByText("Skills to focus on")).toBeVisible();
  await expect(plan.getByText("Skills to improve")).toBeVisible();
  await noForbiddenWords(page);
  // No horizontal page scroll, down to a 360 px wide phone.
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);

  // --- history shows the résumé version and the analysis
  await nav.getByRole("link", { name: "History" }).click();
  await expect(page.getByText(/Résumé version 1 uploaded/)).toBeVisible();
  await expect(page.getByText(`Analysis: ${company}: ${title}`, { exact: false })).toBeVisible();

  // --- privacy: consent log, delete the résumé, request account deletion
  await nav.getByRole("link", { name: "Privacy" }).click();
  await expect(page.getByRole("region", { name: "Consent log" })).toContainText("consent given");
  await page.getByRole("button", { name: /Delete the résumé uploaded/ }).click();
  await page.getByRole("button", { name: "Yes, delete this résumé" }).click();
  await expect(page.getByText("The résumé and its profile were deleted.")).toBeVisible();
  await expect(page.getByText("No résumés stored.")).toBeVisible();
  await page.getByRole("button", { name: "Request account deletion" }).click();
  await page.getByRole("button", { name: "Yes, request deletion" }).click();
  await expect(page.getByText(/Deletion requested/)).toBeVisible();
  await noForbiddenWords(page);

  // --- the FIXTURE posting is archived again
  const pid = ((await posting.json()) as { posting_id: string }).posting_id;
  await request.delete(`/api/v1/postings/${pid}`, { headers: EDITOR });
});
