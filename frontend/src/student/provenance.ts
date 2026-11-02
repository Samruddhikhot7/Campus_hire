// Simulation mode (CLAUDE.md rule 1). Every API response passes through observe(): once any
// object in it has data_provenance "synthetic", the session is in simulation mode and every
// screen shows the API's banner text and a "simulation" badge beside every score.
import { useSyncExternalStore } from "react";

export type Simulation = { active: boolean; banner: string | null };

// Used only if a synthetic response arrives without its banner: the wording of CLAUDE.md rule 1.
export const FALLBACK_BANNER = "SIMULATION: synthetic data, labels are simulated, not real placements";

let state: Simulation = { active: false, banner: null };
const listeners = new Set<() => void>();

function scan(value: unknown, found: { synthetic: boolean; banner: string | null }, depth = 0): void {
  if (depth > 8 || value === null || typeof value !== "object") return;
  if (Array.isArray(value)) {
    value.forEach((v) => scan(v, found, depth + 1));
    return;
  }
  const obj = value as Record<string, unknown>;
  if (obj.data_provenance === "synthetic") {
    found.synthetic = true;
    if (typeof obj.banner === "string" && obj.banner && !found.banner) found.banner = obj.banner;
  }
  Object.values(obj).forEach((v) => scan(v, found, depth + 1));
}

export function isSynthetic(value: unknown): boolean {
  const found = { synthetic: false, banner: null };
  scan(value, found);
  return found.synthetic;
}

export function observe(value: unknown): void {
  const found: { synthetic: boolean; banner: string | null } = { synthetic: false, banner: null };
  scan(value, found);
  if (!found.synthetic) return;
  const banner = found.banner ?? state.banner;
  if (state.active && banner === state.banner) return;
  state = { active: true, banner };
  listeners.forEach((fn) => fn());
}

export function resetSimulation(): void {
  state = { active: false, banner: null };
  listeners.forEach((fn) => fn());
}

export function useSimulation(): Simulation {
  return useSyncExternalStore(
    (fn) => {
      listeners.add(fn);
      return () => listeners.delete(fn);
    },
    () => state,
  );
}
