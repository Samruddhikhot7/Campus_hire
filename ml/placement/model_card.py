"""Model cards (Markdown) for the placement model, generated with every training run."""

from typing import Any

INTENDED_USE = (
    "Estimate, for one student and one posting, the share of past students with a similar "
    "profile applying to similar postings who were selected. Shown with its interval and a "
    "band, never as a verdict, a guarantee or advice to give up."
)


def _f(x: Any, digits: int = 3) -> str:
    return "–" if x is None else f"{x:.{digits}f}"


def _ci(m: dict[str, Any], key: str) -> str:
    lo, hi = (m.get("ci95") or {}).get(key, [None, None])
    return f"{_f(m.get(key))} [{_f(lo)}, {_f(hi)}]"


def gate_failed(record: dict[str, Any], cfg: dict[str, Any]) -> str:
    g = record["metrics"]["gate"]
    lines = [
        "# Placement model: not trained (data gate not passed)",
        "",
        f"Dataset `{record['dataset_name']}` (sha256 `{record['data_fingerprint'][:16]}…`), "
        f"{record['metrics']['n_rows']} labelled applications, hold-out batch "
        f"{record['metrics']['holdout_batch']}.",
        "",
        f"**{g['more_positives_needed']} more positive applications are needed** before a "
        "placement probability can be trained and served.",
        "",
        "| Criterion | Have | Required | More needed |",
        "|---|---|---|---|",
        f"| Positives overall | {g['positives_overall']} | "
        f"{g['thresholds']['min_positives_overall']} "
        f"| {g['needed_by_criterion']['overall']} |",
        f"| Positives in the hold-out batch | {g['positives_holdout']} | "
        f"{g['thresholds']['min_positives_holdout']} | {g['needed_by_criterion']['holdout']} |",
        f"| Training positives for {g['n_predictors']} predictors | {g['positives_training']} | "
        f"{g['thresholds']['min_positives_per_predictor']} per predictor | "
        f"{g['needed_by_criterion']['per_predictor']} |",
        "",
        "Until then the system serves the readiness score (eligibility rules plus skill coverage, "
        'fixed published weights), labelled "indicative, not a prediction".',
        "",
    ]
    return "\n".join(lines)


def render(record: dict[str, Any], cfg: dict[str, Any]) -> str:
    m = record["metrics"]
    chosen = m["chosen"]
    hold = m["models"][chosen]["holdout"]
    g = m["gate"]
    out = [
        f"# Model card: {record['name']} {record['version']}",
        "",
        f"- **Status:** {record['status']} (an admin promotes it to production).",
        f"- **Algorithm:** {chosen}, calibrated ({m['calibration']}) inside the folds; "
        f"hyper-parameters {record.get('hyperparams')}.",
        f"- **Data:** `{record['dataset_name']}` (sha256 `{record['data_fingerprint']}`), "
        f"synthetic: {record['synthetic']}. {m['n_dev']} development applications (batches "
        f"{', '.join(map(str, m['batches'][:-1]))}), {m['n_holdout']} in the hold-out batch "
        f"{m['holdout_batch']}.",
        f"- **Data gate:** passed ({g['positives_overall']} positives, {g['positives_holdout']} in "
        f"the hold-out, {g['positives_training']} training positives for {g['n_predictors']} "
        "predictors).",
        f"- **Threshold:** {m['threshold']:.3f}, maximising F1 on out-of-fold validation "
        "predictions.",
        f"- **Bands:** low below {cfg['bands']['low_below']}, "
        f"high from {cfg['bands']['high_from']}.",
        "",
        "## Intended use",
        "",
        INTENDED_USE,
        "",
        "## Features (all available before the drive)",
        "",
        "Numeric: " + ", ".join(m["features"]["numeric"]) + ".  ",
        "Categorical: " + ", ".join(m["features"]["categorical"]) + ".  ",
        "Never used: " + ", ".join(cfg.get("excluded_features", [])) + ".",
        "",
        "## Hold-out results (95% bootstrap intervals over students)",
        "",
        "| Model | Kind | n (positives) | PR-AUC (prevalence) | ROC-AUC | Brier | "
        "Calibration slope | "
        "Calibration intercept | F1 at threshold |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in m["models"].items():
        h = r["holdout"]
        out.append(
            f"| {name}{' (chosen)' if name == chosen else ''} | {r['kind']} | {h['n']} "
            f"({h['n_positives']}) | {_ci(h, 'pr_auc')} ({_f(h['prevalence'])}) | "
            f"{_ci(h, 'roc_auc')} | {_ci(h, 'brier')} | {_ci(h, 'calibration_slope')} | "
            f"{_ci(h, 'calibration_intercept')} | {_ci(h, 'f1')} |"
        )
    ab = m["ablation"]
    out += [
        "",
        "PR-AUC must be read against the prevalence (the PR-AUC of a random ranking). "
        "The SMOTE-NC arm is experimental and is never chosen.",
        "",
        f"## Ablation: without the {ab['dropped_group']} features "
        f"({', '.join(ab['dropped_features'])})",
        "",
    ]
    for metric, d in ab["holdout"].items():
        verdict = (
            "an effect (the interval excludes zero)"
            if d["effect"]
            else "no demonstrated effect (the interval includes zero)"
        )
        out.append(
            f"- Hold-out {metric}: with minus without = {_f(d['difference'])} "
            f"[{_f(d['ci'][0])}, {_f(d['ci'][1])}]: {verdict}."
        )
    out += [
        "",
        "## Limitations",
        "",
        "- One college; results may not transfer to other colleges or later batches without "
        "recalibration. Recalibrate every batch and monitor drift.",
        f"- The hold-out has {hold['n_positives']} positives: intervals are wide.",
        f"- Per-prediction intervals come from {m['n_prediction_replicates']} bootstrap "
        "replicates of the chosen model.",
        "",
    ]
    return "\n".join(out)
