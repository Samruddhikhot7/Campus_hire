"""The arms of the placement study: 12 text cells (4 representations x 3 classifiers), the
reference arms, and the shuffled-label control.

Every representation reads model_text and is an sklearn Pipeline (selector -> vectoriser ...).
It is fitted once, on the training rows only, and shared by the three classifiers of that
representation (fitting it per classifier would give the same result three times).
"""

from dataclasses import dataclass, field
from typing import Any

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import Normalizer
from sklearn.svm import SVC

from ml.placement_study.features import StructuredFeatures, TextSelector
from ml.role_study import representations as rs

REPRESENTATIONS = ("tfidf", "word2vec", "tfidf_word2vec", "tfidf_bert")
CLASSIFIERS = ("logreg", "random_forest", "svc")
TEXT_CELLS = tuple(f"{r}__{c}" for r in REPRESENTATIONS for c in CLASSIFIERS)
REFERENCE_ARMS = (
    "majority",
    "structured__logreg",
    "structured__gradient_boosting",
    "hybrid__logreg",
)
CONTROL_ARMS = ("shuffled__tfidf__logreg",)
ALL_ARMS = TEXT_CELLS + REFERENCE_ARMS + CONTROL_ARMS


@dataclass(frozen=True)
class Arm:
    name: str
    kind: str  # cell | reference | control
    representation: str  # a REPRESENTATION, "structured", "hybrid" or "none"
    classifier: str  # logreg | random_forest | svc | gradient_boosting | majority
    extra: dict[str, Any] = field(default_factory=dict)


def arm(name: str) -> Arm:
    if name in TEXT_CELLS:
        rep, clf = name.split("__")
        return Arm(name, "cell", rep, clf)
    if name == "majority":
        return Arm(name, "reference", "none", "majority")
    if name == "structured__logreg":
        return Arm(name, "reference", "structured", "logreg")
    if name == "structured__gradient_boosting":
        return Arm(name, "reference", "structured", "gradient_boosting")
    if name == "hybrid__logreg":
        return Arm(name, "reference", "hybrid", "logreg")
    if name == "shuffled__tfidf__logreg":
        return Arm(name, "control", "tfidf", "logreg", {"shuffled": True})
    raise ValueError(f"unknown arm {name!r}")


def _tfidf_svd(cfg: dict[str, Any], seed: int) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", rs.tfidf(cfg["tfidf"])),
            ("svd", rs.CappedTruncatedSVD(cfg["svd_components"], random_state=seed)),
            ("l2", Normalizer()),
        ]
    )


def text_representation(name: str, cfg: dict[str, Any], seed: int) -> Pipeline:
    """A new, unfitted text Pipeline (TextSelector first)."""
    if name == "tfidf":
        body: Any = rs.tfidf(cfg["tfidf"])  # L2-normalised by the vectoriser
    elif name == "word2vec":
        body = Pipeline([("w2v", rs.Word2VecMean("word2vec")), ("l2", Normalizer())])
    elif name == "tfidf_word2vec":
        body = FeatureUnion(
            [
                ("tfidf_svd", _tfidf_svd(cfg, seed)),
                (
                    "w2v_idf",
                    Pipeline([("w2v", rs.IdfWeightedWord2Vec("word2vec")), ("l2", Normalizer())]),
                ),
            ]
        )
    elif name == "tfidf_bert":
        body = FeatureUnion(
            [
                ("tfidf_svd", _tfidf_svd(cfg, seed)),
                (
                    "bert",
                    Pipeline(
                        [
                            ("bert", rs.BertFeatures("bert")),
                            ("pca", rs.CappedPCA(cfg["pca_components"], random_state=seed)),
                            ("l2", Normalizer()),
                        ]
                    ),
                ),
            ]
        )
    else:
        raise ValueError(f"unknown representation {name!r}")
    return Pipeline([("text", TextSelector()), ("features", body)])


def representation(a: Arm, cfg: dict[str, Any], seed: int, best_text: str | None = None) -> Any:
    reps = cfg["representations"]
    if a.representation in REPRESENTATIONS:
        return text_representation(a.representation, reps, seed)
    if a.representation == "structured":
        return Pipeline([("structured", StructuredFeatures(cfg["skills_min_df"]))])
    if a.representation == "hybrid":
        if best_text is None:
            raise ValueError("the hybrid arm needs the best text representation (run the cells)")
        return FeatureUnion(
            [
                ("structured", StructuredFeatures(cfg["skills_min_df"])),
                ("text", text_representation(best_text, reps, seed)),
            ]
        )
    return Pipeline([("structured", StructuredFeatures(cfg["skills_min_df"]))])  # majority


def classifier(
    name: str, params: dict[str, Any], cfg: dict[str, Any], seed: int, *, final: bool
) -> Any:
    """`final=False` during the search: SVC ranks by decision_function (Platt scaling is
    monotone, so the ranking and PR-AUC are the same); the final SVC has probability=True."""
    if name == "logreg":
        return LogisticRegression(
            class_weight="balanced", max_iter=5000, random_state=seed, **params
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=cfg["random_forest"]["n_estimators"],
            class_weight=cfg["random_forest"].get("class_weight", "balanced"),
            random_state=seed,
            n_jobs=-1,
            **params,
        )
    if name == "svc":
        return SVC(
            class_weight="balanced", probability=final, random_state=seed, cache_size=2000, **params
        )
    if name == "gradient_boosting":
        return HistGradientBoostingClassifier(class_weight="balanced", random_state=seed, **params)
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    raise ValueError(name)


def grid(name: str, cfg: dict[str, Any]) -> list[dict[str, list[Any]]]:
    if name == "majority":
        return [{}]
    raw = cfg["grids"][name]
    return [{k: list(v) for k, v in g.items()} for g in (raw if isinstance(raw, list) else [raw])]


def needs(arms: list[str], best_text: str | None) -> set[str]:
    reps = {arm(a).representation for a in arms}
    if "hybrid" in reps and best_text:
        reps.add(best_text)
    return rs.needs(sorted(reps))
