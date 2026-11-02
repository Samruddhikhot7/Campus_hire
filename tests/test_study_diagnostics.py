"""Representation diagnostics and the config hash (ml/placement_study). FIXTURE text only."""

from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import Normalizer

from ml.placement_study import diagnostics, run
from ml.role_study import representations as rs

TEXTS = [f"FIXTURE résumé {i} python sql docker kubernetes {'react ' * (i % 3)}" for i in range(12)]


def test_diagnostics_read_the_fitted_pipeline() -> None:
    rep = FeatureUnion(
        [
            (
                "tfidf_svd",
                Pipeline(
                    [
                        ("tfidf", rs.tfidf({"ngram_range": [1, 1]})),
                        ("svd", rs.CappedTruncatedSVD(3, random_state=0)),
                        ("l2", Normalizer()),
                    ]
                ),
            ),
        ]
    )
    features = rep.fit_transform(TEXTS)
    out = diagnostics.representation(rep, TEXTS, features.shape[1])
    assert out["feature_dimension"] == features.shape[1]
    assert next(iter(out["tfidf_vocabulary"].values())) > 0
    svd = out["svd_explained_variance"]["tfidf_svd/svd"]
    assert 0 < svd["explained_variance"] <= 1
    assert svd["components"] == 3


def test_environment_names_the_libraries() -> None:
    env = diagnostics.environment()
    assert env["python"]
    assert env["libraries"]["scikit-learn"]


def test_the_ceiling_does_not_change_any_arm_hash() -> None:
    cfg = {"seed": 1, "representations": {}, "random_forest": {"n_estimators": 5}}
    with_ceiling = {**cfg, "ceiling": {"pr_auc": 0.5, "source": "FIXTURE"}}
    assert run.config_hash(cfg, "tfidf__logreg") == run.config_hash(with_ceiling, "tfidf__logreg")
