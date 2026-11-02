// The admin role matrix: which screens each role sees and which actions it may take. The API
// enforces the same rules (require_admin, require_admin_editor); this only hides controls a
// role cannot use. admin_viewer is read-only and sees no personal text.
import type { Role } from "../api";

export type AdminRole = Exclude<Role, "student">;

export const ACTIONS = [
  "edit_companies", // create, edit and archive companies and postings, set thresholds and weights
  "override_shortlist",
  "promote_model", // promote and approve (the second approver)
  "run_study",
  "run_real_data_check",
  "import_feedback",
  "read_personal_text", // masked résumé text and profile items in the drill-down
] as const;
export type Action = (typeof ACTIONS)[number];

const EDITOR_ONLY: ReadonlySet<Action> = new Set(ACTIONS);

export function can(role: Role, action: Action): boolean {
  if (role === "admin_editor") return true;
  return !EDITOR_ONLY.has(action);
}

export const SCREENS = [
  { path: "overview", label: "Cohort overview" },
  { path: "companies", label: "Companies and postings" },
  { path: "shortlist", label: "Shortlist" },
  { path: "models", label: "Models and experiments" },
  { path: "real-data", label: "Real-data check" },
  { path: "feedback", label: "Feedback analytics" },
  { path: "governance", label: "Data governance" },
  { path: "operations", label: "Operations" },
  { path: "annotate", label: "Annotation" },
] as const;
export type ScreenPath = (typeof SCREENS)[number]["path"] | "students";

// Every admin screen is open to both admin roles; students see none of them.
export const canSee = (role: Role, _screen: ScreenPath): boolean => role === "admin_viewer" || role === "admin_editor";
