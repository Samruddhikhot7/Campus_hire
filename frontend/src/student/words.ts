// Display helpers. The dashboard never shows "rejected", "fail" or "unplaceable" (docs/architecture.md,
// Student dashboard design); soften() rewrites any such word inside API-supplied text and
// statusWord() maps raw status values to the words students see.

export const pct = (x: number | null | undefined, digits = 0): string =>
  x === null || x === undefined || Number.isNaN(x) ? "–" : `${(100 * x).toFixed(digits)}%`;

export const per100 = (x: number | null | undefined): string => (x === null || x === undefined ? "–" : String(Math.round(100 * x)));

export const signed = (x: number, digits = 3): string => `${x >= 0 ? "+" : "−"}${Math.abs(x).toFixed(digits)}`;

// CLAUDE.md rule 9: the binary call, stated as where the probability falls against the model's
// validation-chosen decision threshold. It is shown only beside a served probability.
export const decisionWord = (label: string | null | undefined, threshold: number | null | undefined): string =>
  `${label === "likely_placed" ? "At or above" : "Below"} the model's decision threshold${threshold === null || threshold === undefined ? "" : ` (${threshold.toFixed(2)})`}`;

export const NO_PREDICTION_BELOW = "The matching threshold (25 / 100) has not been met, so no placement prediction was generated.";
export const READINESS_LABEL = "Indicative readiness score: not a placement probability";

// The similarity score as shown: floor(100 × score), so a shown 25 always means passed (rule 11).
export const score100 = (x: number | null | undefined): string => (x === null || x === undefined || Number.isNaN(x) ? "–" : `${Math.floor(100 * x + 1e-9)} / 100`);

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
