// Component tests of the student dashboard on FIXTURE responses (tests/unit/fixtures.ts).
import { QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";

import { AnalysisView, Outlook, trackRecord } from "../../src/student/analysis";
import AnalysisScreen from "../../src/student/screens/Analysis";
import { ApplicationScreen } from "../../src/student/screens/Applications";
import Companies from "../../src/student/screens/Companies";
import { Layout, makeQueryClient, NAV } from "../../src/student/StudentApp";
import type { AnalysisBundle } from "../../src/student/types";
import { bundle, FIXTURE_BANNER, prediction } from "./fixtures";

const FORBIDDEN = /rejected|fail|unplaceable/i;

type Reply = [RegExp, number, unknown];

function mockApi(replies: Reply[]) {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL) => {
      const u = String(input);
      const hit = replies.find(([re]) => re.test(u));
      if (!hit) return new Response(JSON.stringify({ code: "not_found", detail: "FIXTURE: no reply" }), { status: 404 });
      return new Response(JSON.stringify(hit[2]), { status: hit[1], headers: { "Content-Type": "application/json" } });
    }),
  );
}

// The analysis screen inside the real layout, its data from the mocked API.
function renderAnalysis(b: AnalysisBundle | null, status = 200, problem: unknown = null) {
  mockApi([
    [/\/analyses\/fixture-analysis\/events/, 404, {}],
    [/\/analyses\/fixture-analysis$/, status, b ?? problem],
    [/\/postings\/fixture-posting$/, 200, { posting_id: "fixture-posting", company: "FIXTURE Corp", title: "FIXTURE role", skills: [] }],
  ]);
  return render(
    <QueryClientProvider client={makeQueryClient()}>
      <MemoryRouter initialEntries={["/analysis/fixture-analysis"]}>
        <Layout nav={false}>
          <Routes>
            <Route path="/analysis/:analysisId" element={<AnalysisScreen />} />
          </Routes>
        </Layout>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

afterEach(() => vi.unstubAllGlobals());

describe("simulation banner and badge", () => {
  it("show the API's banner text and a badge beside scores for synthetic provenance", async () => {
    renderAnalysis(bundle({ provenance: "synthetic" }));
    expect(await screen.findByText("Placement probability (calibrated)")).toBeInTheDocument();
    expect(screen.getByRole("note", { name: "Simulation mode" })).toHaveTextContent(FIXTURE_BANNER);
    expect(screen.getAllByText("simulation").length).toBeGreaterThanOrEqual(5); // four match scores and the outlook
  });

  it("are absent when the provenance is real", async () => {
    renderAnalysis(bundle({ provenance: "real" }));
    expect(await screen.findByText("Placement probability (calibrated)")).toBeInTheDocument();
    expect(screen.queryByRole("note", { name: "Simulation mode" })).not.toBeInTheDocument();
    expect(screen.queryByText("simulation")).not.toBeInTheDocument();
  });
});

describe("track record", () => {
  it("is built from the response's precision and recall", () => {
    const a = prediction({ precision_at_threshold: 0.68, recall_at_threshold: 0.74 });
    const b = prediction({ precision_at_threshold: 0.31, recall_at_threshold: 0.9 });
    expect(trackRecord(a)).toBe(
      "When this model says likely, about 68 in 100 such students were actually placed; it finds about 74 in 100 of the students who were placed.",
    );
    expect(trackRecord(b)).toBe(
      "When this model says likely, about 31 in 100 such students were actually placed; it finds about 90 in 100 of the students who were placed.",
    );
    render(<Outlook p={b} />);
    expect(screen.getByTestId("track-record")).toHaveTextContent("about 31 in 100");
    expect(screen.getByText("This outlook is a statistical estimate, not a decision or a guarantee.")).toBeInTheDocument();
  });
});

describe("scope note", () => {
  it("is shown in full when present", () => {
    const note = "FIXTURE scope note: trained on simulated outcomes for one company.";
    render(<Outlook p={prediction({ scope_note: note })} />);
    expect(screen.getByTestId("scope-note")).toHaveTextContent(note);
  });

  it("is not shown when absent", () => {
    render(<Outlook p={prediction({ scope_note: null })} />);
    expect(screen.queryByTestId("scope-note")).not.toBeInTheDocument();
  });
});

describe("wording", () => {
  it("never renders a forbidden word, even when the API's statuses contain one", () => {
    const views = [
      bundle(),
      bundle({ provenance: "real" }),
      bundle({ below: true }),
      bundle({ predict: prediction({ status: "failed", error: "embedding_failed" }) }),
      bundle({ predict: prediction({ data_gate_status: "failed" }) }),
      bundle({ predict: prediction({ kind: "readiness", data_gate_status: "failed", label: "readiness score", readiness: { score: 55, eligibility: "eligible", eligibility_reasons: ["FIXTURE: rejected criteria none"] } }) }),
      bundle({ error: "ml_service_failed" }),
    ];
    for (const b of views) {
      const { container, unmount } = render(<AnalysisView b={b} />);
      expect(container.textContent ?? "").not.toMatch(FORBIDDEN);
      unmount();
    }
  });
});

describe("below the threshold", () => {
  it("shows the gap and the plan, and no outlook", () => {
    render(<AnalysisView b={bundle({ below: true })} />);
    expect(screen.getByRole("heading", { name: "Not a close match for this role yet" })).toBeInTheDocument();
    expect(screen.getAllByText(/Docker \(preferred\)/).length).toBeGreaterThan(0);
    expect(screen.getByText("Skills to focus on")).toBeInTheDocument();
    expect(screen.queryByText(/Placement probability/)).not.toBeInTheDocument();
    expect(screen.getAllByText(/no placement prediction was generated/).length).toBeGreaterThan(0);
    expect(screen.queryByRole("heading", { name: "Placement outlook" })).not.toBeInTheDocument();
    expect(screen.queryByTestId("track-record")).not.toBeInTheDocument();
  });

  it("also shows no outlook if a prediction were present", () => {
    const b = bundle({ below: true });
    b.stages.predict = { status: "ready", payload: prediction() };
    render(<AnalysisView b={b} />);
    expect(screen.queryByText(/Placement probability/)).not.toBeInTheDocument();
  });
});

describe("fixed similarity threshold", () => {
  it("shows a raw 0.249 as 24 / 100, not passed, with the stored reasons, skill groups and suggestions", () => {
    render(<AnalysisView b={bundle({ below: true })} />);
    expect(screen.getByText("24 / 100")).toBeInTheDocument();
    expect(screen.getByText(/threshold 25 \/ 100 .* not passed yet/)).toBeInTheDocument();
    expect(screen.getByLabelText("Why the score is low")).toHaveTextContent("1 point short");
    expect(screen.getByRole("region", { name: "Matched skills" })).toHaveTextContent("Python");
    expect(screen.getByRole("region", { name: "Weakly evidenced skills" })).toHaveTextContent("SQL");
    expect(screen.getByRole("region", { name: "Missing skills" })).toHaveTextContent("Docker");
    expect(screen.getByText("FIXTURE: Show SQL in a project description")).toBeInTheDocument();
  });

  it("at or above 25 with the gate passed: the placement probability, the call only as a threshold position", () => {
    render(<AnalysisView b={bundle({ predict: prediction({ label: "unlikely_placed" }) })} />);
    expect(screen.getByText("Placement probability (calibrated)")).toBeInTheDocument();
    expect(screen.getByText("62.0%")).toBeInTheDocument();
    expect(screen.getByTestId("decision")).toHaveTextContent("Below the model's decision threshold (0.41)");
    expect(document.body.textContent ?? "").not.toMatch(/unlikely|not yet likely/i);
  });

  it("at or above 25 with the gate not passed: indicative readiness, labelled not a probability", () => {
    const p = prediction({ kind: "readiness", data_gate_status: "failed", label: "readiness score", readiness: { score: 55, eligibility: "eligible", eligibility_reasons: [] } });
    render(<AnalysisView b={bundle({ predict: p })} />);
    expect(screen.getByText("Indicative readiness score: not a placement probability")).toBeInTheDocument();
    expect(screen.getByText(/no placement probability was generated/)).toBeInTheDocument();
    expect(screen.queryByText("Placement probability (calibrated)")).not.toBeInTheDocument();
    expect(screen.queryByTestId("decision")).not.toBeInTheDocument();
  });

  it("below 25: the threshold has not been met and no prediction was generated", () => {
    render(<AnalysisView b={bundle({ below: true })} />);
    expect(screen.getByText(/The matching threshold \(25 \/ 100\) has not been met, so no placement prediction was generated\./)).toBeInTheDocument();
    expect(screen.queryByText(/likely|readiness/i)).not.toBeInTheDocument();
  });
});

describe("navigation", () => {
  it("has exactly five main tabs and Privacy & consent as a header link", () => {
    render(
      <QueryClientProvider client={makeQueryClient()}>
        <MemoryRouter>
          <Layout>
            <p>FIXTURE</p>
          </Layout>
        </MemoryRouter>
      </QueryClientProvider>,
    );
    const nav = screen.getByRole("navigation", { name: "Main" });
    expect(Array.from(nav.querySelectorAll("a")).map((a) => a.textContent)).toEqual(["Dashboard", "My Resume", "Companies", "My Applications", "Skill Development"]);
    expect(NAV).toHaveLength(5);
    expect(screen.getByRole("link", { name: "Privacy & consent" })).toHaveAttribute("href", "/privacy");
  });
});

describe("apply", () => {
  it("creates a student application and opens it", async () => {
    const calls: [string, RequestInit | undefined][] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const u = String(input);
        calls.push([u, init]);
        const reply = (status: number, body: unknown) => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
        if (/\/applications$/.test(u) && init?.method === "POST") return reply(201, { application_id: "fixture-app", posting_id: "fixture-posting" });
        if (/\/applications\/fixture-app$/.test(u)) return reply(200, { application_id: "fixture-app", company: "FIXTURE Corp", title: "FIXTURE role", applied_at: null, qualification: "pending", latest_analysis_id: null, analysis: null, history: [] });
        if (/\/applications/.test(u)) return reply(200, []);
        if (/\/resumes/.test(u)) return reply(200, [{ id: "fixture-resume", file_type: "pdf", parse_status: "parsed", parse_error: null, parse_warnings: [], created_at: "2026-11-02T00:00:00Z" }]);
        if (/\/postings\/fixture-posting$/.test(u)) return reply(200, { posting_id: "fixture-posting", company: "FIXTURE Corp", title: "FIXTURE role", description: "FIXTURE", skills: [] });
        if (/\/postings/.test(u)) return reply(200, [{ posting_id: "fixture-posting", version: 1, company: "FIXTURE Corp", title: "FIXTURE role", valid_until: null }]);
        return reply(404, { code: "not_found" });
      }),
    );
    render(
      <QueryClientProvider client={makeQueryClient()}>
        <MemoryRouter initialEntries={["/companies"]}>
          <Routes>
            <Route path="/companies" element={<Companies />} />
            <Route path="/applications/:applicationId" element={<ApplicationScreen />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    );
    const apply = await screen.findByRole("button", { name: "Apply to FIXTURE Corp: FIXTURE role" });
    await waitFor(() => expect(apply).toBeEnabled());
    apply.click();
    expect(await screen.findByRole("link", { name: "Back to My Applications" }, { timeout: 3000 })).toBeInTheDocument();
    const post = calls.find(([u, init]) => u.endsWith("/applications") && init?.method === "POST");
    expect(JSON.parse(String(post?.[1]?.body))).toEqual({ posting_id: "fixture-posting" });
    expect(calls.some(([u, init]) => u.includes("/analyses") && init?.method === "POST")).toBe(false); // Apply, not a bare analysis
  });
});

describe("priority without demand", () => {
  it("renders a plan row whose priority is null without showing null or NaN", () => {
    const b = bundle({ below: true });
    const rec = b.stages.recommend as { payload: { focus_skills: { priority?: number | null }[] } };
    rec.payload.focus_skills = rec.payload.focus_skills.map((r) => ({ ...r, priority: null }));
    const { container } = render(<AnalysisView b={b} />);
    expect(screen.getByText("Skills to focus on")).toBeInTheDocument();
    expect(screen.getAllByText(/Docker/).length).toBeGreaterThan(0);
    expect(container.textContent ?? "").not.toMatch(/\bnull\b|NaN|undefined/);
  });
});

describe("no model available", () => {
  it("shows that sentence and nothing else on a 409", async () => {
    renderAnalysis(null, 409, { code: "no_model_available", title: "No model", status: 409 });
    await waitFor(() => expect(screen.getByText("No model is available yet")).toBeInTheDocument());
    expect(screen.getByRole("main").textContent).toBe("No model is available yet");
  });

  it("shows the same when the analysis stopped for want of a model", async () => {
    renderAnalysis(bundle({ error: "model_unavailable" }));
    await waitFor(() => expect(screen.getByText("No model is available yet")).toBeInTheDocument());
    expect(screen.getByRole("main").textContent).toBe("No model is available yet");
  });
});

describe("data gate", () => {
  it("never shows a probability from a model that has not passed the gate", () => {
    render(<Outlook p={prediction({ data_gate_status: "failed" })} />);
    expect(screen.queryByText("Placement probability (calibrated)")).not.toBeInTheDocument();
    expect(screen.getByText(/No placement probability was generated/)).toBeInTheDocument();
    expect(screen.queryByTestId("track-record")).not.toBeInTheDocument();
  });
});
