// The admin role matrix: which screens each role sees and which actions it may take. The API
// enforces the same rules (require_admin, require_admin_editor); this only hides controls a
// role cannot use. admin_viewer is read-only and sees no personal text.
import type { Role } from "../api";

export type AdminRole = Exclude<Role, "student">;

export const ACTIONS = [
  "edit_companies", // create, edit and archive companies and postings, set skill weights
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

// Exactly five main tabs (docs/architecture.md, "Navigation"); everything else is a subtab.
export const SCREENS = [
  { path: "dashboard", label: "Dashboard" },
  { path: "companies", label: "Companies & Job Postings" },
  { path: "applicants", label: "Applicants" },
  { path: "analytics", label: "Model Analytics" },
  { path: "audit", label: "Audit & Privacy" },
] as const;

export const SUBTABS = {
  dashboard: [
    { path: "overview", label: "Cohort overview" },
    { path: "health", label: "System health" },
  ],
  applicants: [
    { path: "list", label: "Applications" },
    { path: "shortlist", label: "Shortlist and overrides" },
  ],
  analytics: [
    { path: "models", label: "Placement models" },
    { path: "real-data", label: "Real-data check" },
    { path: "feedback", label: "Feedback analytics" },
    { path: "labels", label: "Labels & role study" },
  ],
  audit: [
    { path: "governance", label: "Consent and retention" },
    { path: "access-log", label: "Admin access log" },
  ],
} as const;

// Every page a role can open, main tab or subtab, as a path under /admin.
export const PAGES: string[] = SCREENS.flatMap((s) =>
  s.path in SUBTABS ? SUBTABS[s.path as keyof typeof SUBTABS].map((t) => `${s.path}/${t.path}`) : [s.path],
);

export type ScreenPath = (typeof SCREENS)[number]["path"] | "students";

// Every admin screen is open to both admin roles; students see none of them.
export const canSee = (role: Role, _screen: ScreenPath): boolean => role === "admin_viewer" || role === "admin_editor";
