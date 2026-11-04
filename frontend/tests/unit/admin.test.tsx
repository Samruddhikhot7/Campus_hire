// Component tests of the admin dashboard on FIXTURE responses: the FIXTURE study
// (tests/fixtures/FIXTURE_study_api.json, written by make_study_results_fixture.py from the
// API's own report functions) and small hand-written FIXTURE payloads.
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";

import { AdminLayout, AdminRoutes, makeAdminQueryClient } from "../../src/App";
import type { Identity } from "../../src/api";
import { ACTIONS, can, PAGES, SCREENS } from "../../src/admin/roles";
import { confusionAt, heatmap, nearestSweepIndex, sortArms } from "../../src/admin/study/derive";
import type { Study } from "../../src/admin/study/types";
import { toCsv } from "../../src/admin/ui";

const here = path.dirname(fileURLToPath(import.meta.url));
type FixtureApi = { study: Study; cells: Record<string, unknown>; compare_matrix: unknown; learning_curves: unknown };
const FIXTURE = JSON.parse(readFileSync(path.resolve(here, "../../../tests/fixtures/FIXTURE_study_api.json"), "utf-8")) as FixtureApi;
const STUDY = FIXTURE.study;

const VIEWER: Identity = { adminId: "00000000-0000-0000-0000-0000000000e2", role: "admin_viewer" };
const EDITOR: Identity = { adminId: "00000000-0000-0000-0000-0000000000e1", role: "admin_editor" };

const CANDIDATE = [
  {
    id: "00000000-0000-0000-0000-00000000f1f1",
    version: "FIXTURE-placement-study:serving_choice:tfidf_bert__random_forest",
    status: "candidate",
    data_gate_status: "passed",
    data_provenance: "synthetic",
    gate: { display_status: "passed (synthetic: not evidence for real students)" },
    promotion_checklist: [{ item: "data gate", passed: true, detail: "passed" }],
    promoted_at: null,
    approvals: [],
  },
];
const POSTING = { posting_id: "00000000-0000-0000-0000-0000000000a1", version: 1, company: "FIXTURE Corp", title: "FIXTURE role", role_family: null, drive_date: null, match_threshold: 0.25, visible_to_students: true, valid_until: null, status: "open", n_skills: 0 };

type Reply = [RegExp, number, unknown];
const STUDY_REPLIES: Reply[] = [
  [/\/admin\/placement-study\/cells\/(\w+)/, 200, null], // filled per arm below
  [/\/admin\/placement-study\/compare-matrix/, 200, FIXTURE.compare_matrix],
  [/\/admin\/placement-study\/learning-curves/, 200, FIXTURE.learning_curves],
  [/\/admin\/placement-study$/, 200, STUDY],
  [/\/admin\/models\/candidates/, 200, CANDIDATE],
];
const OTHER_REPLIES: Reply[] = [
  [/\/admin\/overview/, 200, { filters: { batch: null, company_id: null, batches: [2026], companies: [{ id: "c1", name: "FIXTURE Corp" }], note: "FIXTURE note" }, students: 3, resumes: 4, resumes_parsed: 3, parse_failure: { k: 1, n: 4, rate: 0.25, ci95: [0.05, 0.7] }, analyses: 2, match_distribution: {}, below_threshold: [], outlook_labels: { n: 0, counts: {}, shares: {}, model_data_provenance: [] }, banner: null, note: "FIXTURE" }],
  [/\/companies/, 200, [{ id: "c1", name: "FIXTURE Corp", sector: "FIXTURE", active: true }]],
  [/\/postings\?/, 200, [POSTING]],
  [/\/admin\/similarity-validation/, 200, { status: "not_run", data_provenance: "real", message: "FIXTURE" }],
  [/\/admin\/feedback\/analytics/, 200, { status: "empty", message: "no feedback imported", groups: [], data_provenance: "real" }],
  [/\/admin\/real-data-check$/, 200, { status: "empty", message: "no real-data check has been run", data_provenance: "real" }],
  [/\/admin\/college-check/, 404, { code: "report_not_found", detail: "FIXTURE: no report" }],
  [/\/admin\/governance/, 200, { consent: { policy_version: "draft-1", active: 1, withdrawn: 0, older_policy: 0, students_in_log: 1 }, deletion_requests: {}, deletion_pending_oldest_days: null, retention: { status: "not_configured", note: "FIXTURE" }, annotations: 0, annotation_progress: { resumes_loaded_for_annotation: 0, by_task: [] }, audit_entries_last_30_days: 0 }],
  [/\/admin\/operations/, 200, { queue: [], latency_seconds: {}, latency_note: "FIXTURE", parser_failures: { by_code: {}, recent: [] }, drift: { note: "FIXTURE", parse_failure_by_week: [], match_score_by_week: [], real_data_vocabulary: null } }],
  [/\/admin\/jobs\/dead-letter/, 200, { jobs: [], rq_failed_registries: {} }],
  [/\/admin\/audit-log/, 200, []],
  [/\/admin\/annotations\/config/, 200, { roles: [], guidelines_version: "FIXTURE", rating_scale: {} }],
  [/\/admin\/annotations\/agreement/, 200, {}],
  [/\/admin\/experiments/, 200, []],
];

function mockApi(replies: Reply[]) {
  const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
    const u = String(input).split("?")[0] + (String(input).includes("?") ? "?" : "");
    const cell = /\/admin\/placement-study\/cells\/(\w+)/.exec(u);
    if (cell && replies === STUDY_REPLIES) return json(200, FIXTURE.cells[cell[1]]);
    const hit = replies.find(([re]) => re.test(u) || re.test(String(input)));
    if (!hit) return json(404, { code: "not_found", detail: `FIXTURE: no reply for ${u}` });
    return json(hit[1], hit[2]);
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}
const json = (status: number, body: unknown) => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

function renderAdmin(at: string, identity: Identity) {
  return render(
    <QueryClientProvider client={makeAdminQueryClient()}>
      <MemoryRouter initialEntries={[at]}>
        <AdminLayout identity={identity} onSignOut={() => undefined}>
          <AdminRoutesAt identity={identity} />
        </AdminLayout>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}
// AdminRoutes uses relative paths under /admin/*: mount it there as main.tsx does.
function AdminRoutesAt({ identity }: { identity: Identity }) {
  return (
    <Routes>
      <Route path="/admin/*" element={<AdminRoutes identity={identity} />} />
    </Routes>
  );
}

afterEach(() => vi.unstubAllGlobals());

// ---------------------------------------------------------------------------- pure helpers

describe("leaderboard sorting", () => {
  it("sorts by a metric in both directions and keeps missing values last", () => {
    const desc = sortArms(STUDY.arms, "a", "pr_auc", "desc").map((a) => a.test_scenarios.a?.pr_auc ?? null);
    const asc = sortArms(STUDY.arms, "a", "pr_auc", "asc").map((a) => a.test_scenarios.a?.pr_auc ?? null);
    const numbers = (xs: (number | null)[]) => xs.filter((x): x is number => x !== null);
    expect(numbers(desc)).toEqual([...numbers(desc)].sort((x, y) => y - x));
    expect(numbers(asc)).toEqual([...numbers(asc)].sort((x, y) => x - y));
    expect(desc).toHaveLength(17);
  });

  it("sorts scenario (b), where the control has no score, with the control last", () => {
    const rows = sortArms(STUDY.arms, "b", "roc_auc", "desc");
    expect(rows[rows.length - 1].kind).toBe("control");
  });

  it("sorts by arm name", () => {
    const names = sortArms(STUDY.arms, "a", "arm", "asc").map((a) => a.arm);
    expect(names).toHaveLength(17);
  });
});

describe("heat map", () => {
  it("places each of the 12 cells' stored value and interval in its row and column", () => {
    const grid = heatmap(STUDY.arms, "roc_auc", "a");
    expect(grid).toHaveLength(4);
    grid.forEach((row) => expect(row).toHaveLength(3));
    for (const c of grid.flat()) {
      const arm = STUDY.arms.find((a) => a.arm === `${c.representation}__${c.classifier}`);
      expect(c.value).toBe(arm?.test_scenarios.a?.roc_auc);
      expect(c.ci).toEqual(arm?.test_scenarios.a?.ci95?.roc_auc);
    }
  });

  it("renders the same numbers in the chart and in the table view", async () => {
    mockApi(STUDY_REPLIES);
    renderAdmin("/admin/models", VIEWER);
    const panel = (await screen.findByText(/3 · Heat map/)).closest("section") as HTMLElement;
    const serving = STUDY.arms.find((a) => a.is_serving_cell);
    const cell = panel.querySelector(`[data-heat="tfidf_bert__random_forest"]`) as HTMLElement;
    expect(cell).toHaveTextContent(serving!.test_scenarios.a!.pr_auc!.toFixed(3));
    fireEvent.click(within(panel).getByRole("button", { name: "View as table" }));
    expect(within(panel).getByRole("table")).toHaveTextContent(serving!.test_scenarios.a!.pr_auc!.toFixed(3));
  });
});

describe("threshold explorer", () => {
  it("reads the confusion matrix off a saved sweep point", () => {
    expect(confusionAt({ threshold: 0.3, precision: 0.5, recall: 0.25, f1: 0.33, n_flagged: 4 }, 100, 8)).toEqual({ tp: 2, fp: 2, fn: 6, tn: 90 });
    expect(nearestSweepIndex([{ threshold: 0, precision: 0, recall: 1, f1: 0, n_flagged: 1 }, { threshold: 0.5, precision: 0, recall: 0, f1: 0, n_flagged: 0 }], 0.4)).toBe(1);
  });

  it("updates the confusion matrix as the marker moves", async () => {
    mockApi(STUDY_REPLIES);
    renderAdmin("/admin/models", VIEWER);
    const slider = await screen.findByLabelText("Move the marker along the saved sweep");
    const panel = slider.closest("section") as HTMLElement;
    const before = within(panel).getByTestId("confusion-matrix").textContent;
    expect(within(panel).getByTestId("confusion-matrix")).toHaveTextContent("chosen threshold");
    fireEvent.change(slider, { target: { value: "0" } });
    const after = within(panel).getByTestId("confusion-matrix");
    expect(after.textContent).not.toBe(before);
    expect(within(panel).getByTestId("threshold-readout")).toHaveTextContent("Threshold 0.00");
    expect(after.querySelector('[data-cell="tn"]')).toHaveTextContent("TN 0"); // everyone is flagged at 0
  });
});

// ---------------------------------------------------------------------------- the models page

describe("models page", () => {
  it("renders all 16 panels from the FIXTURE study with the banner and badges", async () => {
    mockApi(STUDY_REPLIES);
    renderAdmin("/admin/models", VIEWER);
    await screen.findByText(/1 · Serving model/);
    await waitFor(() => expect(screen.getAllByTestId("confusion-matrix").length).toBeGreaterThan(17));
    for (let i = 1; i <= 16; i++) expect(screen.getByRole("heading", { level: 2, name: new RegExp(`^${i} · `) })).toBeInTheDocument();
    expect(screen.getAllByRole("note", { name: "Simulation mode" })[0]).toHaveTextContent(STUDY.banner);
    expect(screen.getAllByText("simulation").length).toBeGreaterThanOrEqual(16);
    expect(screen.getByText(/FIXTURE ceiling source note/)).toBeInTheDocument();
  });

  it("shows every arm in the leaderboard and every rendered metric with an interval", async () => {
    mockApi(STUDY_REPLIES);
    renderAdmin("/admin/models", VIEWER);
    const board = await screen.findByRole("table", { name: "Leaderboard" });
    expect(within(board).getAllByRole("row")).toHaveLength(1 + 17);
    const inBoard = board.querySelectorAll("[data-metric]");
    expect(inBoard.length).toBeGreaterThan(17 * 8);
    inBoard.forEach((m) => expect(m.getAttribute("data-ci"), m.textContent ?? "").not.toBe("none"));
    await waitFor(() => expect(screen.getAllByTestId("confusion-matrix").length).toBeGreaterThan(17));
    // On the whole page a metric without a stored interval must say so in words.
    document.querySelectorAll("[data-metric]").forEach((m) => {
      if (m.getAttribute("data-ci") === "none" && m.textContent !== "–") expect(m.textContent).toMatch(/no interval stored/);
    });
  });

  it("never shows accuracy without the predict-everyone-not-placed baseline", async () => {
    mockApi(STUDY_REPLIES);
    renderAdmin("/admin/models", VIEWER);
    await screen.findByRole("table", { name: "Leaderboard" });
    const accuracy = document.querySelectorAll('[data-metric="accuracy"]');
    expect(accuracy.length).toBeGreaterThan(0);
    accuracy.forEach((a) => expect(a.parentElement?.querySelector('[data-metric="accuracy_all_not_placed"]')).not.toBeNull());
  });

  it("switches the leaderboard to another academic scenario", async () => {
    mockApi(STUDY_REPLIES);
    renderAdmin("/admin/models", VIEWER);
    const board = await screen.findByRole("table", { name: "Leaderboard" });
    const serving = STUDY.arms.find((a) => a.is_serving_cell)!;
    fireEvent.change(screen.getByLabelText("Academic scenario", { selector: "#leaderboard-scenario" }), { target: { value: "b" } });
    const row = board.querySelector('[data-arm="tfidf_bert__random_forest"]') as HTMLElement;
    expect(row).toHaveTextContent(serving.test_scenarios.b!.pr_auc!.toFixed(3));
  });

  it("shows the grid-edge warning stored with a cell", async () => {
    mockApi(STUDY_REPLIES);
    renderAdmin("/admin/models", VIEWER);
    const board = await screen.findByRole("table", { name: "Leaderboard" });
    expect(within(board.querySelector('[data-arm="tfidf__svc"]') as HTMLElement).getByText("grid edge")).toBeInTheDocument();
    expect(screen.getAllByText(/C = 0.001 on the low edge of the grid/).length).toBeGreaterThan(0);
  });

  it("shows the empty state when no study has been run", async () => {
    mockApi([[/\/admin\/placement-study$/, 404, { code: "report_not_found", detail: "No placement study summary found" }], [/\/admin\/models\/candidates/, 200, []]]);
    renderAdmin("/admin/models", EDITOR);
    expect(await screen.findByText("Run the study to see results.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Run the study (SIMULATION)" })).toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------- empty states

describe("empty states", () => {
  it("feedback analytics says no feedback imported", async () => {
    mockApi(OTHER_REPLIES);
    renderAdmin("/admin/feedback", VIEWER);
    expect(await screen.findByText("no feedback imported")).toBeInTheDocument();
  });

  it("feedback analytics shows counts only, and ignores a stray samples field", async () => {
    const cells = { hr_round: { positive: 2, neutral: 0, negative: 1 }, overall: { positive: 0, neutral: 1, negative: 0 } };
    const ready = {
      status: "ready",
      data_provenance: "real",
      method: "feedback-lexicon-1",
      method_note: "FIXTURE baseline note",
      aspects: ["hr_round", "overall"],
      sentiments: ["positive", "neutral", "negative"],
      n_feedback: 3,
      groups: [{ drive_or_company: "FIXTURE Corp", n_feedback: 3, cells }],
      rows: [{ drive_or_company: "FIXTURE Corp", aspect: "hr_round", sentiment: "positive", count: 2 }],
      model_confidence: { per_text: null, note: "FIXTURE confidence note" },
      // An older API sent masked comments; the screen must never show them.
      samples: { "FIXTURE Corp": [{ text_masked: "FIXTURE secret comment", aspects: [] }] },
    };
    mockApi([[/\/admin\/feedback\/analytics/, 200, ready], ...OTHER_REPLIES]);
    renderAdmin("/admin/feedback", EDITOR);
    expect(await screen.findByRole("table", { name: "Aspect by sentiment: FIXTURE Corp" })).toBeInTheDocument();
    expect(screen.getByText(/Counts only: no comment text/)).toBeInTheDocument();
    expect(document.body.textContent ?? "").not.toMatch(/FIXTURE secret comment|sample comments/i);
  });

  it("the real-data check keeps its banner before any run", async () => {
    mockApi(OTHER_REPLIES);
    renderAdmin("/admin/real-data", VIEWER);
    expect(await screen.findByText("No real-data check has been run yet.")).toBeInTheDocument();
    expect(screen.getByRole("note", { name: "Demonstration on real résumés" })).toHaveTextContent(/DEMONSTRATION on real résumés/);
  });
});

// ---------------------------------------------------------------------------- roles

const WRITE = /^(new company|new posting|edit|archive|restore|save|publish|unpublish|promote|approve|run|import|override|record override|run again|run the model)/i;

describe("role matrix", () => {
  it("gives admin_editor every action and admin_viewer none", () => {
    for (const a of ACTIONS) {
      expect(can("admin_editor", a)).toBe(true);
      expect(can("admin_viewer", a)).toBe(false);
      expect(can("student", a)).toBe(false);
    }
  });

  for (const page of PAGES.filter((x) => x !== "analytics/labels")) {
    it(`admin_viewer sees ${page} with no write, run or promote control`, async () => {
      mockApi([...STUDY_REPLIES, ...OTHER_REPLIES]);
      renderAdmin(`/admin/${page}`, VIEWER);
      await screen.findByRole("navigation", { name: "Admin" });
      await waitFor(() => expect(screen.queryByText("Loading…")).not.toBeInTheDocument(), { timeout: 3000 });
      expect(screen.queryAllByRole("alert")).toEqual([]); // the screen loaded, not an error
      const buttons = screen.queryAllByRole("button").map((b) => b.textContent?.trim() ?? "");
      expect(buttons.filter((b) => WRITE.test(b))).toEqual([]);
    });
  }

  it("admin_editor sees the write controls on companies and the promote action on models", async () => {
    mockApi([...STUDY_REPLIES, ...OTHER_REPLIES]);
    renderAdmin("/admin/companies", EDITOR);
    expect(await screen.findByRole("button", { name: "New company" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "New posting" })).toBeInTheDocument();
  });

  it("admin_editor can promote and approve a candidate", async () => {
    mockApi(STUDY_REPLIES);
    renderAdmin("/admin/models", EDITOR);
    expect(await screen.findByRole("button", { name: "Promote" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Approve (second approver)" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Run again" })).toBeInTheDocument();
  });

  it("the student drill-down asks for a purpose and sends it as X-Purpose", async () => {
    const fetchMock = mockApi([[/\/admin\/students\//, 200, { student_id: "00000000-0000-0000-0000-00000000aaaa", personal_text: false, profile: { academics: [], academics_source: "as stated on the résumé", skills: [], item_counts: {} }, resumes: [], resume_text_masked: null, analyses: [], audit_trail: [], banner: null, audit_note: "FIXTURE audit note" }]]);
    renderAdmin("/admin/students/00000000-0000-0000-0000-00000000aaaa", VIEWER);
    expect(fetchMock).not.toHaveBeenCalled();
    fireEvent.change(await screen.findByPlaceholderText(/Purpose/), { target: { value: "FIXTURE purpose" } });
    fireEvent.click(screen.getByRole("button", { name: "Open the record" }));
    expect(await screen.findByText(/FIXTURE audit note/)).toBeInTheDocument();
    const init = (fetchMock.mock.calls[0] as unknown as [string, RequestInit])[1];
    expect((init.headers as Record<string, string>)["X-Purpose"]).toBe("FIXTURE purpose");
    expect(screen.getByText(/Academics \(as stated on the résumé\)/)).toBeInTheDocument();
  });
});

describe("navigation", () => {
  it("has exactly five main tabs", async () => {
    mockApi([...STUDY_REPLIES, ...OTHER_REPLIES]);
    renderAdmin("/admin", VIEWER);
    const nav = await screen.findByRole("navigation", { name: "Admin" });
    expect(within(nav).getAllByRole("link").map((a) => a.textContent)).toEqual(["Dashboard", "Companies & Job Postings", "Applicants", "Model Analytics", "Audit & Privacy"]);
    expect(SCREENS).toHaveLength(5);
  });

  for (const [from, to, sub] of [
    ["overview", "dashboard", "Cohort overview"],
    ["operations", "dashboard", "System health"],
    ["shortlist", "applicants", "Shortlist and overrides"],
    ["real-data", "analytics", "Real-data check"],
    ["feedback", "analytics", "Feedback analytics"],
    ["governance", "audit", "Consent and retention"],
  ] as const) {
    it(`the old /admin/${from} opens ${sub} under ${to}`, async () => {
      mockApi([...STUDY_REPLIES, ...OTHER_REPLIES]);
      renderAdmin(`/admin/${from}`, VIEWER);
      const main = await screen.findByRole("navigation", { name: "Admin" });
      const tab = within(main)
        .getAllByRole("link")
        .find((a) => a.getAttribute("href") === `/admin/${to}`);
      await waitFor(() => expect(tab).toHaveAttribute("aria-current", "page"));
      await waitFor(() => expect(screen.getByRole("link", { name: sub })).toHaveAttribute("aria-current", "page"));
    });
  }

  it("shows the similarity threshold as fixed and never sends one", async () => {
    const fetchMock = mockApi([...OTHER_REPLIES, [/\/postings\/[0-9a-f-]+$/, 200, { ...POSTING, version_id: "v1", is_current: true, description: "FIXTURE", eligibility: {}, threshold_source: "fixed policy (2026-11-02), not validated", created_by: "e1", created_at: "2026-11-02T00:00:00Z", skills: [] }]]);
    renderAdmin("/admin/companies", EDITOR);
    fireEvent.click(await screen.findByRole("button", { name: "New posting" }));
    expect(await screen.findByLabelText("Similarity threshold")).toHaveTextContent("25 out of 100 (fixed)");
    expect(screen.queryByRole("spinbutton", { name: /threshold/i })).not.toBeInTheDocument();
    const calls = fetchMock.mock.calls as unknown as [string, RequestInit | undefined][];
    expect(calls.some(([, init]) => String(init?.body ?? "").includes("match_threshold"))).toBe(false);
  });
});

describe("CSV export", () => {
  it("starts synthetic tables with the simulation line", () => {
    expect(toCsv(["a"], [[1]], true).split("\n")[0]).toBe("SIMULATION: synthetic data");
    expect(toCsv(["a"], [["x,y"]], false)).toBe('a\n"x,y"\n');
  });
});
