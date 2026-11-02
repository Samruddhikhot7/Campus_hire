"""results/role_study/report.md from the study summary. No number here is typed by hand."""

from typing import Any

from ml.role_study.representations import WEAK_BY_DESIGN

SHOWN = ("macro_f1", "balanced_accuracy", "mcc", "log_loss", "fit_seconds", "predict_seconds")
TASK_TITLE = {
    "multilabel": "Role suitability (multi-label, primary analysis)",
    "primary": "Primary role (single-label arm)",
}


def _f(x: Any, digits: int = 3) -> str:
    return "–" if x is None else f"{x:.{digits}f}"


def _cell_value(c: dict[str, Any] | None) -> str:
    if c is None:
        return "–"
    if c["metric"].endswith("_seconds"):
        return f"{c['mean']:.2f}"
    ci = f" [{_f(c['ci_low'])}, {_f(c['ci_high'])}]" if c["ci_low"] is not None else ""
    return f"{_f(c['mean'])} ± {_f(c['sd'])}{ci}"


def _table(task: dict[str, Any], arm: str) -> list[str]:
    metric_names = list(SHOWN)
    if task["task"] == "primary":
        metric_names.insert(4, "accuracy")
    by_cell: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for c in task["cells"]:
        if c["arm"] == arm:
            by_cell.setdefault((c["representation"], c["algorithm"]), {})[c["metric"]] = c
    if not by_cell:
        return []
    header = "| Representation | Classifier | " + " | ".join(metric_names) + " |"
    lines = [header, "|" + "---|" * (len(metric_names) + 2)]
    for (rep, alg), cells in sorted(by_cell.items()):
        values = " | ".join(_cell_value(cells.get(m)) for m in metric_names)
        lines.append(f"| {rep} | {alg} | {values} |")
    return lines


def _recall_table(task: dict[str, Any]) -> list[str]:
    roles = task["labels"]
    by_cell: dict[tuple[str, str], dict[str, float | None]] = {}
    for c in task["cells"]:
        if c["arm"] == "main" and c["metric"].startswith("recall:"):
            by_cell.setdefault((c["representation"], c["algorithm"]), {})[
                c["metric"].removeprefix("recall:")
            ] = c["mean"]
    lines = ["| Cell | " + " | ".join(roles) + " |", "|" + "---|" * (len(roles) + 1)]
    for (rep, alg), vals in sorted(by_cell.items()):
        lines.append(f"| {rep}+{alg} | " + " | ".join(_f(vals.get(r), 2) for r in roles) + " |")
    return lines


def _verdict(task: dict[str, Any]) -> list[str]:
    comp = task["comparison"]
    lines = []
    if comp.get("friedman"):
        fr = comp["friedman"]
        lines.append(
            f"Friedman test across the {len(comp['cells'])} cells (blocks = outer folds, "
            f"macro-F1): χ² = {fr['statistic']:.2f}, p = {fr['p']:.4f}."
        )
    if comp.get("best"):
        lines.append(
            f"Highest mean macro-F1: **{comp['best']}** ({comp['means'][comp['best']]:.3f})."
        )
        lines += [
            "",
            "| Best vs | Mean difference | 95% interval (bootstrap over students) "
            "| Wilcoxon p (Holm) | Separated |",
            "|---|---|---|---|---|",
        ]
        for c in sorted(comp.get("best_vs_others", []), key=lambda c: -c["mean_diff"]):
            lines.append(
                f"| {c['other']} | {c['mean_diff']:+.3f} | [{_f(c['ci'][0])}, {_f(c['ci'][1])}] "
                f"| {c['p_holm']:.4f} | {'yes' if c['separated'] else 'no'} |"
            )
    lines.append("")
    if comp.get("winner"):
        lines.append(
            f"**Verdict: {comp['winner']} is better than every other cell** (Friedman p < 0.05, "
            "every Holm-adjusted p < 0.05 and every interval of the difference excludes zero)."
        )
    else:
        tied = ", ".join(comp.get("tied_with_best", [])) or "–"
        lines.append(
            "**Verdict: no clear winner.** A winner is named only if the Holm-adjusted p-value is "
            "below 0.05 and the interval of the difference excludes zero against every other "
            f"cell. Not separated from the best cell: {tied}."
        )
    return lines


def render(summary: dict[str, Any], run: dict[str, Any]) -> str:
    agree = summary["annotator_agreement"]
    kappa = agree.get("kappa_per_role") or {}
    out = [
        "# Role study: 4 representations × 3 classifiers",
        "",
        f"Run `{summary['run_id']}`, {run['finished_at'][:10]}. Dataset "
        f"`{summary['dataset']['name']}` (sha256 `{summary['dataset']['sha256'][:16]}…`, "
        "synthetic: false). Seed "
        f"{summary['seed']}. Scheme: {summary['fold_scheme']}.",
        "",
        "## Data",
        "",
        f"- **Sample size: {summary['n_records']} résumés** "
        f"({summary['n_with_primary']} with an agreed primary role).",
        "- Positives per role: "
        + ", ".join(f"{r} {n}" for r, n in summary["positives_per_role"].items())
        + ".",
    ]
    if summary["excluded_roles"]:
        out.append(
            "- Not modelled (too few positives): "
            + ", ".join(f"{r} {n}" for r, n in summary["excluded_roles"].items())
            + "."
        )
    g = summary["groups"]
    out += [
        f"- Split groups: {g['n_groups']} groups ({g['near_duplicate_links']} near-duplicate and "
        f"{g['shared_project_links']} shared-project links; largest group {g['largest_group']}).",
        "",
        "## Annotator agreement",
        "",
    ]
    if kappa:
        out.append("| Role | Cohen's κ |")
        out.append("|---|---|")
        out += [f"| {r} | {_f(k, 2)} |" for r, k in kappa.items()]
        low = [r for r, k in kappa.items() if k is not None and k < 0.6]
        out.append("")
        if low:
            out.append(
                f"κ is below 0.6 for {', '.join(low)}: the labels themselves limit every "
                "combination on these roles."
            )
    else:
        out.append("No agreement figures in the dataset manifest.")
    out += [
        "",
        "Scores are mean ± sd over outer folds, with a 95% bootstrap interval over students "
        "in brackets. Macro-F1 is the primary metric. Times are seconds per outer fold "
        "(fit includes the inner grid search).",
    ]
    for task in summary["tasks"]:
        out += ["", f"## {TASK_TITLE.get(task['task'], task['task'])} (n = {task['n']})", ""]
        out += _table(task, "main")
        out += ["", "### Controls", ""]
        out += _table(task, "control")
        if summary.get("keyword_rules_missing"):
            out.append("")
            out.append(
                "Keyword rules are not configured for: "
                + ", ".join(summary["keyword_rules_missing"])
                + " (configs/role_study.yaml, controls.keyword_rules)."
            )
        sc = task["shuffled_check"]
        out.append("")
        out.append(
            f"Shuffled-label control: balanced accuracy {_f(sc['mean'])} "
            f"[{_f(sc['ci'][0])}, {_f(sc['ci'][1])}] against chance {sc['chance']:.3f}: "
            + (
                "at chance, as it must be."
                if sc["at_chance"]
                else "**NOT at chance: look for leakage before trusting any result.**"
            )
        )
        extra = _table(task, "extra")
        if extra:
            out += ["", f"### Extra arm ({WEAK_BY_DESIGN})", "", *extra]
        out += ["", "### Per-role recall (mean over folds)", "", *_recall_table(task)]
        out += ["", "### Statistics", "", *_verdict(task)]
    out += [
        "",
        "## Learning curve",
        "",
        "Macro-F1 on the outer test folds when each training fold is cut to a share of its "
        "groups. A curve still rising at 100% means more labelled résumés would help.",
        "",
        "| Cell | Share of training fold | Mean training résumés | Macro-F1 mean ± sd |",
        "|---|---|---|---|",
    ]
    for row in summary["learning_curve"]:
        out.append(
            f"| {row['cell']} | {row['fraction']:.0%} | {row['mean_n_train']:.0f} | "
            f"{row['macro_f1_mean']:.3f} ± {row['macro_f1_sd']:.3f} |"
        )
    out += [
        "",
        "## Caveats",
        "",
        "- The folds of repeated cross-validation overlap, so the Wilcoxon p-values are "
        "optimistic; a winner also needs the bootstrap interval of the difference to exclude zero.",
        "- With a sample of this size, differences of a few points of macro-F1 are not resolvable.",
        "- Word2Vec and BERT are pretrained and frozen; TF-IDF, SVD, PCA and the IDF weights are "
        "refitted inside every training fold.",
        "",
        f"Versions: {', '.join(f'{k} {v}' for k, v in run['versions'].items())}. "
        f"Models: {', '.join(f'{k} {v}' for k, v in run['model_versions'].items()) or 'none'}.",
        "",
    ]
    return "\n".join(out)


def refusal(cfg: dict[str, Any], reason: str) -> str:
    return "\n".join(
        [
            "# Role study: not run",
            "",
            f"Dataset: `{cfg['dataset']}`.",
            "",
            f"**Reason:** {reason}",
            "",
            "What is needed: résumés labelled by at least two annotators in the annotation tool "
            "(Admin → Annotate roles), exported with `make role-labels-export`, with at least "
            f"{cfg['min_records']} résumés and at least {cfg['min_positives_per_role']} positives "
            "for at least two role families. Then run `make role-study` again. "
            "No synthetic data is used in place of real labels (CLAUDE.md rule 1).",
            "",
        ]
    )
