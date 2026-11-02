// Display helpers. The dashboard never shows "rejected", "fail" or "unplaceable" (docs/architecture.md,
// Student dashboard design); soften() rewrites any such word inside API-supplied text and
// statusWord() maps raw status values to the words students see.

export const pct = (x: number | null | undefined, digits = 0): string =>
  x === null || x === undefined || Number.isNaN(x) ? "–" : `${(100 * x).toFixed(digits)}%`;

export const per100 = (x: number | null | undefined): string => (x === null || x === undefined ? "–" : String(Math.round(100 * x)));

export const signed = (x: number, digits = 3): string => `${x >= 0 ? "+" : "−"}${Math.abs(x).toFixed(digits)}`;

export const day = (iso: string | null | undefined): string => (iso ? iso.slice(0, 10) : "–");

export function soften(text: string | null | undefined): string {
  if (!text) return "";
  return text
    .replace(/\bunplaceable\b/gi, "not yet matched")
    .replace(/\brejected\b/gi, "not selected")
    .replace(/\bfail(ed|s|ure|ing)?\b/gi, "did not complete")
    .replace(/fail/gi, "stop");
}

// The data gate as stated by the API ("passed", "passed (synthetic: …)"), never "failed".
export function gateWord(status: string | null | undefined): string {
  if (!status) return "–";
  if (status.startsWith("passed")) return status;
  return "not passed";
}

export type StepState = "pending" | "ready" | "skipped";

export function stepState(status: string | undefined): StepState {
  switch (status) {
    case "ready":
    case "below_threshold":
      return "ready";
    case "skipped_below_threshold":
    case "not_available":
    case "failed":
      return "skipped";
    default:
      return "pending";
  }
}

export function parseWord(status: string): string {
  switch (status) {
    case "queued":
    case "pending":
      return "waiting to be read";
    case "running":
    case "processing":
      return "being read";
    case "parsed":
    case "succeeded":
      return "read";
    default:
      return status.includes("fail") || status === "rejected" ? "could not be read" : soften(status);
  }
}
