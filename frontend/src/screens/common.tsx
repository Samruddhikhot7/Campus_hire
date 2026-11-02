import type { ReactNode } from "react";

export function ErrorNote({ error }: { error: string | null }) {
  if (!error) return null;
  return <p className="my-2 rounded border border-red-300 bg-red-50 p-2 text-sm text-red-800">{error}</p>;
}

export function Panel({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="rounded border border-gray-200 bg-white p-4">
      <h2 className="mb-3 text-lg font-semibold">{title}</h2>
      {children}
    </section>
  );
}

export const message = (e: unknown): string => (e instanceof Error ? e.message : String(e));

// Everything derived from synthetic data shows this (CLAUDE.md rule 1); the text comes from the API.
export function SimulationBanner({ banner }: { banner?: string | null }) {
  if (!banner) return null;
  return (
    <p role="note" className="my-2 rounded border border-amber-400 bg-amber-50 p-2 text-sm font-semibold text-amber-900">
      {banner}
    </p>
  );
}

export function Note({ children }: { children: ReactNode }) {
  return <p className="my-2 rounded border border-blue-200 bg-blue-50 p-2 text-sm text-blue-900">{children}</p>;
}
