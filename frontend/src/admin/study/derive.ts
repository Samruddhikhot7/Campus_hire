// Pure helpers over stored study results. Nothing is recomputed: rows are picked, sorted and
// arranged; the threshold explorer reads the confusion matrix off a saved sweep point
// (tp = recall x positives, fp = flagged - tp), which is arithmetic on stored counts.
import type { Arm, ComparisonMatrix, PairStat, Scores, SweepPoint } from "./types";

export const REPRESENTATIONS = ["tfidf", "word2vec", "tfidf_word2vec", "tfidf_bert"] as const;
export const CLASSIFIERS = ["logreg", "random_forest", "svc"] as const;

const REP_LABEL: Record<string, string> = {
  tfidf: "TF-IDF",
  word2vec: "Word2Vec",
  tfidf_word2vec: "TF-IDF + Word2Vec",
  tfidf_bert: "TF-IDF + BERT",
  structured: "Structured features",
  none: "None",
};
const CLF_LABEL: Record<string, string> = {
  logreg: "Logistic regression",
  random_forest: "Random Forest",
  svc: "SVC",
  gradient_boosting: "Gradient boosting",
  majority: "Predict everyone not placed",
};

export const repLabel = (r: string | null | undefined): string => (r ? (REP_LABEL[r] ?? r.replace(/^hybrid\((.*)\)$/, "Hybrid (structured + $1)")) : "–");
export const clfLabel = (c: string | null | undefined): string => (c ? (CLF_LABEL[c] ?? c) : "–");
export const armLabel = (a: Pick<Arm, "arm" | "kind" | "representation" | "classifier">): string => {
  if (a.kind === "control") return "Shuffled-label control (TF-IDF · Logistic regression)";
  if (a.classifier === "majority") return "Majority baseline";
  return `${repLabel(a.representation)} · ${clfLabel(a.classifier)}`;
};

export type MetricKey = "pr_auc" | "roc_auc" | "f1" | "precision" | "recall" | "brier" | "balanced_accuracy" | "mcc" | "accuracy";
export const METRICS: { key: MetricKey; label: string; higherIsBetter: boolean }[] = [
  { key: "pr_auc", label: "PR-AUC", higherIsBetter: true },
  { key: "roc_auc", label: "ROC-AUC", higherIsBetter: true },
  { key: "f1", label: "F1", higherIsBetter: true },
  { key: "precision", label: "Precision", higherIsBetter: true },
  { key: "recall", label: "Recall", higherIsBetter: true },
  { key: "brier", label: "Brier", higherIsBetter: false },
  { key: "balanced_accuracy", label: "Balanced accuracy", higherIsBetter: true },
  { key: "mcc", label: "MCC", higherIsBetter: true },
  { key: "accuracy", label: "Accuracy", higherIsBetter: true },
];

export const scoresFor = (a: Arm, scenario: string): Scores | null => a.test_scenarios?.[scenario] ?? (scenario === "a" ? a.test : null);

export type SortKey = MetricKey | "arm" | "n_positives";
export type SortDir = "asc" | "desc";

// Missing values sort last in either direction.
export function sortArms(arms: Arm[], scenario: string, key: SortKey, dir: SortDir): Arm[] {
  const value = (a: Arm): number | string | null => {
    if (key === "arm") return armLabel(a);
    const s = scoresFor(a, scenario);
    return s ? ((s[key as keyof Scores] as number | null | undefined) ?? null) : null;
  };
  const sign = dir === "asc" ? 1 : -1;
  return [...arms].sort((x, y) => {
    const vx = value(x);
    const vy = value(y);
    if (vx === null && vy === null) return 0;
    if (vx === null) return 1;
    if (vy === null) return -1;
    if (typeof vx === "string" || typeof vy === "string") return sign * String(vx).localeCompare(String(vy));
    return sign * (vx - vy);
  });
}

export type HeatCell = { representation: string; classifier: string; arm: Arm | null; value: number | null; ci: [number | null, number | null] | null; n_positives: number | null };

// The 4 x 3 grid of the 12 text cells for one metric and scenario (rows: representations).
export function heatmap(arms: Arm[], metric: MetricKey, scenario: string): HeatCell[][] {
  return REPRESENTATIONS.map((r) =>
    CLASSIFIERS.map((c) => {
      const arm = arms.find((a) => a.kind === "cell" && a.representation === r && a.classifier === c) ?? null;
      const s = arm ? scoresFor(arm, scenario) : null;
      return { representation: r, classifier: c, arm, value: s?.[metric] ?? null, ci: s?.ci95?.[metric] ?? null, n_positives: s?.n_positives ?? null };
    }),
  );
}

export function nearestSweepIndex(sweep: SweepPoint[], threshold: number | null | undefined): number {
  if (!sweep.length || threshold === null || threshold === undefined) return 0;
  let best = 0;
  sweep.forEach((p, i) => {
    if (Math.abs(p.threshold - threshold) < Math.abs(sweep[best].threshold - threshold)) best = i;
  });
  return best;
}

export function confusionAt(point: SweepPoint, n: number, positives: number) {
  const tp = Math.round((point.recall ?? 0) * positives);
  const fp = point.n_flagged - tp;
  return { tp, fp, fn: positives - tp, tn: n - positives - fp };
}

// The paired difference a - b (the stored row is a - b; the reverse is flipped).
export function pairStat(matrix: ComparisonMatrix | null | undefined, a: string, b: string, metric: "pr_auc" | "roc_auc"): PairStat | null {
  for (const row of matrix?.pairs ?? []) {
    if (row.a === a && row.b === b) return row[metric];
    if (row.a === b && row.b === a) {
      const s = row[metric];
      return { ...s, difference: -s.difference, ci95: [s.ci95[1] === null ? null : -s.ci95[1], s.ci95[0] === null ? null : -s.ci95[0]] };
    }
  }
  return null;
}

// Colour scales from the reference palette: one-hue blue for magnitude; blue <-> red with a
// grey midpoint for signed differences. The value is always printed in the cell as well.
// #2a78d6 is left out of both blue ramps: neither black nor white text reaches 4.5:1 on it.
const BLUES = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"];
const REDS = ["#fbe0df", "#f5c2c1", "#eda3a2", "#e48483", "#e36665", "#e34948", "#c93a39", "#a92f2e"];
const DIVERGING_BLUES = ["#dce9fa", "#b7d3f6", "#86b6ef", "#5598e7", "#3987e5", "#1c5cab", "#184f95", "#104281"];
export const SERVING_COLOUR = "#2a78d6";
export const NEUTRAL_COLOUR = "#767570";

// Black or white text, whichever contrasts more with the fill (WCAG relative luminance).
export function ink(fill: string): string {
  const lin = (c: number) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
  const [r, g, b] = [1, 3, 5].map((i) => lin(parseInt(fill.slice(i, i + 2), 16) / 255));
  const l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  return (l + 0.05) / 0.05 >= 1.05 / (l + 0.05) ? "#0b0b0b" : "#ffffff";
}

export function sequential(value: number | null, lo: number, hi: number): { fill: string; ink: string } {
  if (value === null || hi <= lo) return { fill: "#f0efec", ink: "#0b0b0b" };
  const t = Math.min(1, Math.max(0, (value - lo) / (hi - lo)));
  const i = Math.round(t * (BLUES.length - 1));
  return { fill: BLUES[i], ink: ink(BLUES[i]) };
}

export function diverging(value: number | null, limit: number): { fill: string; ink: string } {
  if (value === null || limit <= 0 || Math.abs(value) < limit / 16) return { fill: "#f0efec", ink: "#0b0b0b" };
  const t = Math.min(1, Math.abs(value) / limit);
  const ramp = value > 0 ? DIVERGING_BLUES : REDS;
  const i = Math.min(ramp.length - 1, Math.round(t * (ramp.length - 1)));
  return { fill: ramp[i], ink: ink(ramp[i]) };
}
