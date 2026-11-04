// The analysis for one posting, drawn only from the bundle the API returns
// (GET /api/v1/analyses/{id}). Pure views: the screen (screens/Analysis.tsx) fetches and passes
// the bundle in. No number or result sentence is written here; all come from the response.
import type { AnalysisBundle, Contribution, ExplanationPart, ExplanationPayload, GatePayload, LowScoreReasons, MatchPayload, PlanPayload, PlanRow, PredictionPayload, SkillCategories, Suggestion } from "./types";
import { Card, Notice, NoModel, Score, SimBadge } from "./ui";
import { isNoModelCode } from "./client";
import { day, decisionWord, gateWord, NO_PREDICTION_BELOW, pct, per100, READINESS_LABEL, score100, signed, soften, type StepState, stepState } from "./words";

// ----------------------------------------------------------------------------- steps

export type Steps = { key: string; label: string; state: StepState; note?: string }[];

export function steps(b: AnalysisBundle): Steps {
  const s = b.stages;
  const outlook: StepState = s.predict.status === "skipped_below_threshold" ? "skipped" : stepState(s.predict.status);
  const why: StepState = s.explain.status === "available" || s.explain.status === "waiting" ? "pending" : stepState(s.explain.status);
  return [
    { key: "profile", label: "Résumé read", state: stepState(s.profile.status) },
    { key: "match", label: "Similarity with the job description", state: stepState(s.match.status) },
    { key: "outlook", label: "Placement outlook", state: outlook, note: outlook === "skipped" && b.below_threshold ? "threshold not met: no prediction generated" : undefined },
    { key: "why", label: "Why", state: why, note: s.explain.reason ? soften(s.explain.reason) : undefined },
    { key: "plan", label: "Skills plan", state: stepState(s.recommend.status) },
  ];
}

const STATE_STYLE: Record<StepState, string> = {
  pending: "border-gray-400 bg-white text-gray-800",
  ready: "border-green-700 bg-green-50 text-green-900",
  skipped: "border-gray-400 bg-gray-100 text-gray-800",
};
const STATE_MARK: Record<StepState, string> = { pending: "…", ready: "✓", skipped: "–" };

export function StepTracker({ items }: { items: Steps }) {
  return (
    <nav aria-label="Analysis steps">
      <ol className="grid gap-2 sm:grid-cols-5">
        {items.map((st, i) => (
          <li key={st.key} className={`rounded border px-2 py-1.5 text-sm ${STATE_STYLE[st.state]}`}>
            <span aria-hidden="true" className="mr-1 font-mono">
              {STATE_MARK[st.state]}
            </span>
            <span className="font-medium">
              {i + 1}. {st.label}
            </span>
            <span className="block text-xs">
              {st.state}
              {st.note ? ` (${st.note})` : ""}
            </span>
          </li>
        ))}
      </ol>
    </nav>
  );
}

// ----------------------------------------------------------------------------- match

function skillList(rows: { skill: string; requirement_type?: string }[]): string {
  return rows.map((r) => `${r.skill}${r.requirement_type ? ` (${r.requirement_type})` : ""}`).join(", ");
}

export function MatchPanel({ match, gate, provenance }: { match: MatchPayload; gate?: GatePayload; provenance: string }) {
  const sub: [string, number | null, string][] = [
    ["Skills", match.coverage, "coverage"],
    ["Wording", match.lexical, "lexical"],
    ["Meaning", match.semantic, "semantic"],
  ];
  return (
    <Card title="Similarity with the job description" id="match-title">
      <div className="grid gap-4 sm:grid-cols-4">
        <Score
          label="Similarity score"
          value={score100(match.score)}
          provenance={provenance}
          meta={gate ? `threshold 25 / 100 (${gate.threshold_source}) · ${gate.passed ? "passed" : "not passed yet"} · not a probability` : undefined}
        />
        {sub.map(([label, v, key]) => (
          <Score key={key} label={label} value={pct(v)} provenance={provenance} meta={match.weights?.[key] !== undefined ? `weight ${match.weights[key].toFixed(2)}` : undefined} />
        ))}
      </div>
      {match.weights_status === "unvalidated" && <Notice tone="warn">weights not yet validated</Notice>}
      <p className="mt-3 text-sm">
        <span className="font-medium">Skills matched:</span> {match.matched_skills.length ? skillList(match.matched_skills) : "none"}
      </p>
      <p className="mt-1 text-sm">
        <span className="font-medium">Skills missing:</span> {match.missing_skills.length ? skillList(match.missing_skills) : "none"}
      </p>
      <p className="mt-2 break-all text-xs text-gray-700">match model {match.model_version ?? "–"}</p>
    </Card>
  );
}

// ----------------------------------------------------------------------------- outlook

export function trackRecord(p: Pick<PredictionPayload, "precision_at_threshold" | "recall_at_threshold">): string {
  return `When this model says likely, about ${per100(p.precision_at_threshold)} in 100 such students were actually placed; it finds about ${per100(p.recall_at_threshold)} in 100 of the students who were placed.`;
}

export function Outlook({ p, scopeNote }: { p: PredictionPayload; scopeNote?: string | null }) {
  const note = p.scope_note ?? scopeNote;
  if (p.status === "pending")
    return (
      <Card title="Placement outlook" id="outlook-title">
        <p role="status" aria-live="polite" className="text-sm">
          <span className="mr-2 inline-block h-3 w-3 animate-pulse rounded-full bg-blue-700" aria-hidden="true" />
          Preparing your placement outlook. This can take from a few seconds to a minute.
        </p>
      </Card>
    );
  if (p.status === "failed") {
    if (isNoModelCode(p.error)) return <NoModel />;
    return (
      <Card title="Placement outlook" id="outlook-title">
        <p className="text-sm">The outlook could not be completed ({soften(p.error)}). Try the analysis again later.</p>
      </Card>
    );
  }
  if (p.kind === "readiness" && p.readiness) {
    const r = p.readiness;
    return (
      <Card title="Placement outlook" id="outlook-title">
        <Notice>
          The placement model has not passed the data gate (status: {gateWord(p.data_gate_status)}), so no placement probability was generated. The score below is rule-based and indicative only.
        </Notice>
        <Score label={READINESS_LABEL} value={`${r.score.toFixed(0)} / 100`} provenance={p.data_provenance} meta={`no interval · ${p.model_version} · computed ${day(p.created_at)}`} />
        {r.eligibility_reasons.length > 0 && (
          <ul className="ml-5 mt-2 list-disc text-sm">
            {r.eligibility_reasons.map((x) => (
              <li key={x}>{soften(x)}</li>
            ))}
          </ul>
        )}
        {note && <Notice tone="warn">{note}</Notice>}
      </Card>
    );
  }
  if (!p.data_gate_status?.startsWith("passed"))
    // A probability is shown only from a model that passed the data gate (CLAUDE.md rule 6).
    return (
      <Card title="Placement outlook" id="outlook-title">
        <Notice>No placement probability was generated: the model has not passed the data gate (status: {gateWord(p.data_gate_status)}).</Notice>
      </Card>
    );
  const [lo, hi] = p.interval ?? [null, null];
  return (
    <Card title="Placement outlook" id="outlook-title">
      <p className="text-sm text-gray-700">Placement probability (calibrated)</p>
      <p className="text-2xl font-semibold text-gray-900">
        {pct(p.probability, 1)}
        <SimBadge provenance={p.data_provenance} />
      </p>
      <p className="mt-1 text-sm">95% interval {pct(lo, 1)} to {pct(hi, 1)}</p>
      <p className="mt-1 text-sm" data-testid="decision">
        {decisionWord(p.label, p.threshold)}
      </p>
      {p.interval_note && <p className="text-xs text-gray-700">{soften(p.interval_note)}</p>}
      <p className="mt-2 text-sm" data-testid="track-record">
        {trackRecord(p)}
      </p>
      <p className="mt-1 text-xs text-gray-700">
        Threshold {p.threshold?.toFixed(2)} chosen on validation data · precision {pct(p.precision_at_threshold)} · recall {pct(p.recall_at_threshold)} · placed rate {pct(p.placed_rate, 1)} ·{" "}
        {p.n_positives} positives · model {p.model_version} · computed {day(p.created_at)} · data gate {gateWord(p.data_gate_status)}
      </p>
      <p className="mt-2 text-sm font-medium">This outlook is a statistical estimate, not a decision or a guarantee.</p>
      {note && (
        <Notice tone="warn">
          <span data-testid="scope-note">{note}</span>
        </Notice>
      )}
      {p.academics_source && <p className="mt-1 text-xs text-gray-700">Academic values: {p.academics_source}</p>}
      {p.approximations && p.approximations.length > 0 && <p className="mt-1 text-xs text-gray-700">Approximations: {p.approximations.map(soften).join("; ")}</p>}
    </Card>
  );
}

// ----------------------------------------------------------------------------- why

function items(part: ExplanationPart): Contribution[] {
  const c = part.contributions;
  if (Array.isArray(c)) return c;
  if (c) return Object.entries(c).map(([k, v]) => ({ label: k, contribution: v }));
  return [...(part.top_positive ?? []), ...(part.top_negative ?? [])];
}

// A waterfall: from the baseline, each section's contribution in turn, to the output.
export function Waterfall({ part }: { part: ExplanationPart }) {
  const rows = items(part);
  const base = part.baseline ?? 0;
  let run = base;
  const steps = rows.map((r) => {
    const from = run;
    run += r.contribution;
    return { ...r, from, to: run };
  });
  const out = part.output ?? run;
  const ends = [base, out, ...steps.flatMap((s) => [s.from, s.to])];
  const lo = Math.min(...ends);
  const hi = Math.max(...ends);
  const span = hi - lo || 1;
  const W = 640;
  const L = 170; // label column
  const R = 70; // value column
  const plot = W - L - R;
  const H = 26;
  const x = (v: number) => L + ((v - lo) / span) * plot;
  const all = [{ label: "Starting point (baseline)", from: lo, to: base, total: true }, ...steps.map((s) => ({ ...s, total: false })), { label: "Your estimate", from: lo, to: out, total: true }];
  const height = all.length * H + 8;
  const summary = `Waterfall from ${base.toFixed(3)} to ${out.toFixed(3)} (${part.units ?? ""}).`;
  return (
    <figure>
      <svg viewBox={`0 0 ${W} ${height}`} className="h-auto w-full" role="img" aria-label={summary}>
        {all.map((s, i) => {
          const y = i * H + 4;
          const a = Math.min(x(s.from), x(s.to));
          const w = Math.max(Math.abs(x(s.to) - x(s.from)), 2);
          const delta = s.to - s.from;
          const fill = s.total ? "#6b7280" : delta >= 0 ? "#2a78d6" : "#e34948";
          return (
            <g key={`${s.label}-${i}`}>
              <title>{s.total ? `${s.label}: ${s.to.toFixed(3)}` : `${s.label}: ${signed(delta)}`}</title>
              <text x={L - 8} y={y + 16} textAnchor="end" fontSize="12" fill="#1f2937">
                {s.label.length > 24 ? `${s.label.slice(0, 23)}…` : s.label}
              </text>
              <rect x={a} y={y + 4} width={w} height={H - 10} rx="3" fill={fill} />
              <text x={W - R + 6} y={y + 16} fontSize="12" fill="#1f2937" fontFamily="monospace">
                {s.total ? s.to.toFixed(3) : signed(delta)}
              </text>
            </g>
          );
        })}
      </svg>
      <figcaption className="text-xs text-gray-700">
        Blue raises the estimate, red lowers it ({part.units ?? "model units"}).
      </figcaption>
      <table className="sr-only">
        <caption>Contributions by section</caption>
        <thead>
          <tr>
            <th>Section</th>
            <th>Contribution</th>
          </tr>
        </thead>
        <tbody>
          {steps.map((s) => (
            <tr key={s.label}>
              <td>{s.label}</td>
              <td>{signed(s.contribution)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </figure>
  );
}

export function Why({ stage, onExplain, explaining }: { stage: AnalysisBundle["stages"]["explain"]; onExplain?: () => void; explaining?: boolean }) {
  const x: ExplanationPayload | undefined = stage.payload;
  return (
    <Card title="Why" id="why-title">
      {(stage.status === "skipped_below_threshold" || stage.status === "not_available") && (
        <p className="text-sm">No explanation for this result{stage.reason ? `: ${soften(stage.reason)}` : stage.status === "skipped_below_threshold" ? ": the matching threshold has not been met, so no placement prediction was generated" : ""}.</p>
      )}
      {stage.status === "waiting" && <p className="text-sm">The explanation becomes available once the outlook is ready.</p>}
      {stage.status === "available" && (
        <button className="btn-primary" onClick={onExplain} disabled={explaining}>
          {explaining ? "Starting…" : "Explain this result"}
        </button>
      )}
      {x?.status === "pending" && (
        <p role="status" aria-live="polite" className="text-sm">
          Working out which parts of your résumé moved the estimate. This can take up to a minute.
        </p>
      )}
      {x?.status === "failed" && <p className="text-sm">The explanation could not be completed ({soften(x.error)}).</p>}
      {x?.status === "ready" && x.explanation && (
        <div className="space-y-3">
          <Waterfall part={x.explanation} />
          <ul className="ml-5 list-disc text-sm">
            {(x.explanation.sentences ?? []).map((s) => (
              <li key={s}>{soften(s)}</li>
            ))}
          </ul>
          <p className="text-xs text-gray-700">
            model {x.model_version} · data gate {gateWord(x.data_gate_status)} <SimBadge provenance={x.data_provenance} />
          </p>
          {x.companion && (
            <details className="rounded border border-gray-300 p-2">
              <summary className="cursor-pointer text-sm font-medium">
                Finer detail: {x.companion.label}
                {x.companion.fidelity?.spearman !== undefined && ` (fidelity ${x.companion.fidelity.spearman.toFixed(2)})`}
              </summary>
              {x.companion.model && <p className="mt-1 text-xs text-gray-700">{x.companion.model}</p>}
              <ul className="ml-5 mt-2 list-disc text-sm">
                {(x.companion.sentences ?? []).map((s) => (
                  <li key={s}>{soften(s)}</li>
                ))}
              </ul>
            </details>
          )}
        </div>
      )}
    </Card>
  );
}

// ----------------------------------------------------------------------------- skills plan

function PlanList({ title, rows, modelLabel, onToggle }: { title: string; rows: PlanRow[]; modelLabel?: string | null; onToggle?: (skill: string, done: boolean) => void }) {
  return (
    <div>
      <h3 className="mb-2 font-semibold">{title}</h3>
      {rows.length === 0 ? (
        <p className="text-sm text-gray-700">None for this posting.</p>
      ) : (
        <ol className="space-y-2">
          {[...rows]
            .sort((a, b) => a.order - b.order)
            .map((r) => (
              <li key={r.skill} className="rounded border border-gray-300 p-2 text-sm">
                <label className="flex items-start gap-2">
                  <input type="checkbox" className="mt-1 h-4 w-4" checked={r.done} onChange={(e) => onToggle?.(r.skill, e.target.checked)} disabled={!onToggle} />
                  <span>
                    <span className="font-semibold">
                      {r.order}. {r.skill}
                    </span>{" "}
                    {r.done && <span className="text-green-900">(done)</span>}
                    <span className="block text-gray-800">{soften(r.reason)}</span>
                    {r.what_if && (
                      <span className="block text-gray-800">
                        estimated change {signed(r.what_if.delta * 100, 1)} points (interval {r.what_if.interval.map((v) => (v === null ? "–" : (v * 100).toFixed(1))).join(" to ")})
                        <SimBadge />
                      </span>
                    )}
                    {r.what_if && modelLabel && <span className="block text-xs italic text-amber-950">{modelLabel}</span>}
                  </span>
                </label>
                {r.resource && r.resource.length > 0 ? (
                  <ul className="ml-6 mt-1 list-disc">
                    {r.resource.map((res) => (
                      <li key={res.url}>
                        <a className="text-blue-800 underline" href={res.url} target="_blank" rel="noreferrer">
                          {res.title}
                        </a>{" "}
                        <span className="text-gray-700">
                          ({res.provider}, {res.cost}
                          {res.hours !== null ? `, about ${res.hours} h` : ""})
                        </span>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="ml-6 mt-1 text-xs text-gray-700">{r.resource_note ?? "no curated resource yet"}</p>
                )}
              </li>
            ))}
        </ol>
      )}
    </div>
  );
}

export function SkillsPlan({ plan, onToggle }: { plan: PlanPayload; onToggle?: (skill: string, done: boolean) => void }) {
  const simulated = plan.data_provenance === "synthetic";
  const modelLabel = simulated ? plan.what_if.label : null;
  return (
    <Card title="Skills plan" id="plan-title">
      {plan.note && <p className="mb-2 text-sm text-gray-800">{soften(plan.note)}</p>}
      {plan.what_if.label && !simulated && <Notice>{plan.what_if.label}</Notice>}
      <div className="grid gap-4 md:grid-cols-2">
        <PlanList title="Skills to focus on" rows={plan.focus_skills} modelLabel={modelLabel} onToggle={onToggle} />
        <PlanList title="Skills to improve" rows={plan.improve_skills} modelLabel={modelLabel} onToggle={onToggle} />
      </div>
      {plan.ordering_note && <p className="mt-2 text-xs text-gray-700">{plan.ordering_note}</p>}
      {plan.status === "pending" && (
        <p role="status" className="mt-2 text-xs text-gray-700">
          The model-based part of the plan is still being computed.
        </p>
      )}
      <p className="mt-2 text-xs text-gray-700">
        {plan.scope_note} · plan {plan.model_version ?? "–"}
      </p>
    </Card>
  );
}

// ----------------------------------------------------------------------------- below the threshold

// Why the score is low: every sentence and number comes from the stored gate payload.
export function LowScore({ r }: { r: LowScoreReasons }) {
  return (
    <div className="mt-3 space-y-2 text-sm" aria-label="Why the score is low">
      <p className="font-medium">{r.summary}</p>
      <ul className="ml-5 list-disc space-y-1">
        {r.reasons.map((x) => (
          <li key={x.code}>
            {x.text}
            {x.skills && x.skills.length > 0 && ` (${x.skills.join(", ")})`}
          </li>
        ))}
      </ul>
      <p className="text-xs text-gray-700">From {r.basis}.</p>
    </div>
  );
}

const GROUPS = [
  ["matched", "Matched skills"],
  ["weak", "Weakly evidenced skills"],
  ["missing", "Missing skills"],
] as const;

export function SkillGroups({ c }: { c: SkillCategories }) {
  return (
    <Card title="This job's skills on your résumé" id="skill-groups">
      <div className="grid gap-3 sm:grid-cols-3">
        {GROUPS.map(([key, title]) => (
          <section key={key} aria-label={title}>
            <h4 className="font-medium">
              {title} ({c.counts[key]})
            </h4>
            <p className="text-xs text-gray-700">{c.definitions[key]}</p>
            <ul className="mt-1 text-sm">
              {c[key].length === 0 && <li className="text-gray-700">none</li>}
              {c[key].map((row) => (
                <li key={row.skill}>
                  {row.skill} ({row.requirement_type}){row.evidence ? `: ${row.evidence}` : ""}
                </li>
              ))}
            </ul>
          </section>
        ))}
      </div>
    </Card>
  );
}

export function JobSuggestions({ s }: { s: { items: Suggestion[]; note: string } }) {
  return (
    <Card title="Suggestions for this job" id="job-suggestions">
      <ol className="ml-5 list-decimal space-y-1 text-sm">
        {s.items.map((x) => (
          <li key={`${x.code}-${x.skill}`}>
            {x.text}
            {x.resource?.[0] ? (
              <>
                {" "}
                <a className="text-blue-800 underline" href={x.resource[0].url} target="_blank" rel="noreferrer">
                  {x.resource[0].title}
                </a>
              </>
            ) : x.resource_note ? (
              <span className="text-gray-700"> ({x.resource_note})</span>
            ) : null}
          </li>
        ))}
      </ol>
      <p className="mt-2 text-xs text-gray-700">{s.note}</p>
    </Card>
  );
}

// ----------------------------------------------------------------------------- the whole view

export function AnalysisView({ b, onExplain, explaining, onToggle }: { b: AnalysisBundle; onExplain?: () => void; explaining?: boolean; onToggle?: (skill: string, done: boolean) => void }) {
  if (isNoModelCode(b.error)) return <NoModel />;
  const s = b.stages;
  const match = s.match.payload;
  const gate = s.gate.payload;
  const prediction = s.predict.payload;
  const plan = s.recommend.payload;
  const below = b.below_threshold;
  return (
    <div className="space-y-4">
      <StepTracker items={steps(b)} />
      {b.status === "failed" && <Notice tone="warn">This analysis could not be completed ({soften(b.error)}). Start it again from My Applications.</Notice>}
      {(b.status === "queued" || b.status === "running") && (
        <p role="status" aria-live="polite" className="text-sm">
          Reading your profile and comparing it with the job description…
        </p>
      )}
      {match && <MatchPanel match={match} gate={gate} provenance={b.data_provenance} />}
      {below && (
        <Card title="Not a close match for this role yet" id="below-title">
          {b.message && <p className="text-sm">{b.message}</p>}
          <p className="mt-2 text-sm">
            {NO_PREDICTION_BELOW} Your similarity score is {score100(gate?.score)}. The skills below show what to work on; then update your résumé and analyse again.
          </p>
          {gate?.reasons && <LowScore r={gate.reasons} />}
        </Card>
      )}
      {plan?.skill_categories && <SkillGroups c={plan.skill_categories} />}
      {plan?.job_suggestions && plan.job_suggestions.items.length > 0 && <JobSuggestions s={plan.job_suggestions} />}
      {!below && prediction && <Outlook p={prediction} scopeNote={b.scope_note} />}
      {!below && !prediction && s.predict.status === "pending" && b.status === "ready" && <Outlook p={{ status: "pending" } as PredictionPayload} />}
      {(s.explain.status !== "pending" || s.explain.payload) && <Why stage={s.explain} onExplain={onExplain} explaining={explaining} />}
      {plan && <SkillsPlan plan={plan} onToggle={onToggle} />}
    </div>
  );
}
