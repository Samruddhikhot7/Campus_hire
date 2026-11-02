// Component tests of the student dashboard on FIXTURE responses (tests/unit/fixtures.ts).
import { QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";

import { AnalysisView, Outlook, trackRecord } from "../../src/student/analysis";
import AnalysisScreen from "../../src/student/screens/Analysis";
import { Layout, makeQueryClient } from "../../src/student/StudentApp";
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
    expect(await screen.findByText("Likely to be placed")).toBeInTheDocument();
    expect(screen.getByRole("note", { name: "Simulation mode" })).toHaveTextContent(FIXTURE_BANNER);
    expect(screen.getAllByText("simulation").length).toBeGreaterThanOrEqual(5); // four match scores and the outlook
  });

  it("are absent when the provenance is real", async () => {
    renderAnalysis(bundle({ provenance: "real" }));
    expect(await screen.findByText("Likely to be placed")).toBeInTheDocument();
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
    expect(screen.queryByText(/Likely to be placed|Unlikely to be placed/)).not.toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Placement outlook" })).not.toBeInTheDocument();
    expect(screen.queryByTestId("track-record")).not.toBeInTheDocument();
  });

  it("also shows no outlook if a prediction were present", () => {
    const b = bundle({ below: true });
    b.stages.predict = { status: "ready", payload: prediction() };
    render(<AnalysisView b={b} />);
    expect(screen.queryByText(/Likely to be placed/)).not.toBeInTheDocument();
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
    expect(screen.queryByText(/Likely to be placed/)).not.toBeInTheDocument();
    expect(screen.queryByTestId("track-record")).not.toBeInTheDocument();
  });
});
