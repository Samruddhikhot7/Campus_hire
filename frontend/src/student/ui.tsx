// Shared pieces of the student dashboard: states (loading, empty, error, no model), the
// simulation banner and badge, a score with what it is based on, and the page heading.
import { type ReactNode, useEffect, useRef } from "react";

import { ApiError } from "../api";
import { isNoModel } from "./client";
import { FALLBACK_BANNER, useSimulation } from "./provenance";
import { soften } from "./words";

export function PageTitle({ children }: { children: ReactNode }) {
  const ref = useRef<HTMLHeadingElement>(null);
  useEffect(() => ref.current?.focus(), []); // focus moves to the new screen's heading
  return (
    <h1 ref={ref} tabIndex={-1} className="mb-4 text-2xl font-semibold text-gray-900 focus:outline-none">
      {children}
    </h1>
  );
}

export function Card({ title, children, id }: { title?: ReactNode; children: ReactNode; id?: string }) {
  return (
    <section aria-labelledby={id} className="rounded-lg border border-gray-300 bg-white p-4 shadow-sm">
      {title && (
        <h2 id={id} className="mb-3 text-lg font-semibold text-gray-900">
          {title}
        </h2>
      )}
      {children}
    </section>
  );
}

export function Loading({ what }: { what: string }) {
  return (
    <p role="status" className="text-sm text-gray-700">
      Loading {what}…
    </p>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <p className="rounded border border-dashed border-gray-400 p-4 text-sm text-gray-700">{children}</p>;
}

export function NoModel() {
  return (
    <p role="status" className="rounded border border-gray-300 bg-gray-50 p-4 text-base text-gray-900">
      No model is available yet
    </p>
  );
}

export function ErrorState({ error, retry }: { error: unknown; retry?: () => void }) {
  if (isNoModel(error)) return <NoModel />;
  const text = error instanceof ApiError ? `${error.message} (${error.code})` : error instanceof Error ? error.message : String(error);
  return (
    <div role="alert" className="rounded border border-red-300 bg-red-50 p-3 text-sm text-red-900">
      <p>Something went wrong: {soften(text)}</p>
      {retry && (
        <button className="btn-secondary mt-2" onClick={retry}>
          Try again
        </button>
      )}
    </div>
  );
}

// The persistent banner; it renders nothing unless a response had data_provenance "synthetic".
export function SimulationBanner() {
  const sim = useSimulation();
  if (!sim.active) return null;
  return (
    <div role="note" aria-label="Simulation mode" className="border-b-2 border-amber-500 bg-amber-100 px-4 py-2 text-center text-sm font-semibold text-amber-950">
      {sim.banner ?? FALLBACK_BANNER}
    </div>
  );
}

export function SimBadge({ provenance }: { provenance?: string | null }) {
  const sim = useSimulation();
  if (!sim.active && provenance !== "synthetic") return null;
  return <span className="ml-2 inline-block rounded border border-amber-600 bg-amber-50 px-1.5 py-0.5 align-middle text-xs font-semibold text-amber-950">simulation</span>;
}

// A number with its badge and the line saying what it rests on (interval, sample size, model).
export function Score({ label, value, provenance, meta }: { label: string; value: string; provenance?: string | null; meta?: ReactNode }) {
  return (
    <div>
      <p className="text-sm text-gray-700">{label}</p>
      <p className="text-2xl font-semibold text-gray-900">
        {value}
        <SimBadge provenance={provenance} />
      </p>
      {meta && <p className="text-xs text-gray-700">{meta}</p>}
    </div>
  );
}

export function Notice({ children, tone = "info" }: { children: ReactNode; tone?: "info" | "warn" }) {
  const cls = tone === "warn" ? "border-amber-400 bg-amber-50 text-amber-950" : "border-blue-300 bg-blue-50 text-blue-950";
  return <p className={`my-2 rounded border p-2 text-sm ${cls}`}>{children}</p>;
}
