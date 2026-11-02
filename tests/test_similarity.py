"""Similarity signals on FIXTURE text, with a deterministic stand-in for the embedding model."""

import hashlib
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from ml.similarity.combine import EQUAL, Weights, WeightsError, combine
from ml.similarity.coverage import PostingSkill, coverage
from ml.similarity.embedding import (
    CachedEmbedding,
    EmbeddingConfigError,
    HfMeanPoolEmbedding,
    chunk_token_ids,
)
from ml.similarity.engine import ResumeSectionText, propose_posting_skills, similarity
from ml.similarity.lexical import TfidfLexical
from ml.similarity.posting_text import core_text, split_posting
from ml.skills.matcher import TaxonomySkillMatcher
from ml.skills.taxonomy import load_taxonomy

FIXTURES = Path(__file__).parent / "fixtures"
DIM = 32


class HashEmbedding:
    """Deterministic bag-of-words vectors; records every text it is given."""

    model_version = "fixture-hash-embedding"

    def __init__(self) -> None:
        self.seen: list[str] = []

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        self.seen.extend(texts)
        out = np.zeros((len(texts), DIM))
        for i, text in enumerate(texts):
            for word in text.lower().split():
                out[i, int(hashlib.sha256(word.encode()).hexdigest(), 16) % DIM] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


POSTING = """FIXTURE Backend Engineer
About us:
FIXTURE Corp is a great place to work. We are an equal opportunity employer.
Responsibilities:
Build REST services in Python and maintain SQL databases.
Requirements:
Must have strong Python and SQL.
Experience with Docker is a plus.
Preferred qualifications:
Kubernetes.
Benefits:
Free FIXTURE snacks.
"""

RESUME = [
    ResumeSectionText("header", "[NAME]\n[EMAIL]"),
    ResumeSectionText("skills", "Skills: Python, SQL, React"),
    ResumeSectionText("projects", "FIXTURE tracker: REST service in Python with PostgreSQL."),
    ResumeSectionText("experience", "Intern at FIXTURE Labs: maintained SQL reports."),
]
POSTING_SKILLS = [
    PostingSkill("Python", 1.0, "mandatory"),
    PostingSkill("SQL", 1.0, "mandatory"),
    PostingSkill("Docker", 0.5, "preferred"),
    PostingSkill("Kubernetes", 0.5, "preferred"),
]


@pytest.fixture(scope="module")
def matcher() -> TaxonomySkillMatcher:
    return TaxonomySkillMatcher(load_taxonomy(FIXTURES / "FIXTURE_taxonomy.csv"))


@pytest.fixture(scope="module")
def lexical() -> TfidfLexical:
    corpus = [
        "FIXTURE résumé one Python SQL REST services",
        "FIXTURE résumé two React JavaScript frontend",
        "FIXTURE résumé three Docker Kubernetes Python",
    ]
    pipeline = Pipeline([("tfidf", TfidfVectorizer())]).fit(corpus)
    return TfidfLexical(pipeline=pipeline, version="tfidf-fixture")


def run(matcher: TaxonomySkillMatcher, lexical: TfidfLexical | None, **kw: Any) -> dict[str, Any]:
    return similarity(
        kw.pop("sections", RESUME),
        kw.pop("posting", POSTING),
        kw.pop("skills", POSTING_SKILLS),
        matcher=matcher,
        lexical=lexical,
        embedder=kw.pop("embedder", HashEmbedding()),
        weights=kw.pop("weights", EQUAL),
    )


# ------------------------------------------------------------------ coverage, by hand


def test_coverage_hand_computed() -> None:
    result = coverage({"Python", "Docker"}, POSTING_SKILLS)
    # (1.0 + 0.5) / (1.0 + 1.0 + 0.5 + 0.5) = 0.5
    assert result.score == pytest.approx(0.5)
    assert [r["skill"] for r in result.matched] == ["Python", "Docker"]
    assert [r["skill"] for r in result.missing] == ["SQL", "Kubernetes"]
    assert result.mandatory_missing == 1


@pytest.mark.parametrize(
    ("have", "expected"),
    [
        (set(), 0.0),
        ({"Python", "SQL", "Docker", "Kubernetes"}, 1.0),
        ({"Kubernetes"}, 0.5 / 3.0),
        ({"Python", "SQL"}, 2.0 / 3.0),
        ({"React"}, 0.0),  # skills outside the posting do not count
    ],
)
def test_coverage_cases(have: set[str], expected: float) -> None:
    assert coverage(have, POSTING_SKILLS).score == pytest.approx(expected)


def test_coverage_undefined_without_weights() -> None:
    assert coverage({"Python"}, []).score is None
    assert coverage({"Python"}, [PostingSkill("Python", 0.0)]).score is None
    with pytest.raises(ValueError, match="non-negative"):
        PostingSkill("Python", -1.0)


# ------------------------------------------------------------------ embedding


def test_chunking_of_1200_tokens() -> None:
    chunks = chunk_token_ids(list(range(1200)), max_tokens=512)
    assert [len(c) for c in chunks] == [510, 510, 180]
    assert [i for chunk in chunks for i in chunk] == list(range(1200))
    assert chunk_token_ids([], 512) == [[]]


class FakeTokenizer:
    cls_token_id, sep_token_id, pad_token_id = 101, 102, 0

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": [1000 + len(w) for w in text.split()]}


class FakeModel:
    def __init__(self) -> None:
        self.batches: list[list[int]] = []

    def eval(self) -> "FakeModel":
        return self

    def parameters(self) -> list[Any]:
        return []

    def __call__(self, input_ids: Any, attention_mask: Any) -> Any:
        import torch

        self.batches.append(attention_mask.sum(dim=1).tolist())
        hidden = torch.ones((*input_ids.shape, 4)) * input_ids.unsqueeze(-1).float()
        return SimpleNamespace(last_hidden_state=hidden)


def test_1200_token_text_is_embedded_in_three_windows() -> None:
    model = FakeModel()
    embedder = HfMeanPoolEmbedding("fake-bert", tokenizer=FakeTokenizer(), model=model)
    vector = embedder.embed([" ".join(["word"] * 1200)])
    assert sorted(n for batch in model.batches for n in batch) == [182, 512, 512]
    assert vector.shape == (1, 4)
    assert np.linalg.norm(vector[0]) == pytest.approx(1.0)


def test_minilm_is_refused() -> None:
    with pytest.raises(EmbeddingConfigError, match="MiniLM"):
        HfMeanPoolEmbedding("/srv/models/all-MiniLM-L6-v2")


def test_embeddings_are_cached_by_text_hash(tmp_path: Path) -> None:
    inner = HashEmbedding()
    cached = CachedEmbedding(inner, tmp_path)
    first = cached.embed(["FIXTURE alpha", "FIXTURE beta", "FIXTURE alpha"])
    again = cached.embed(["FIXTURE beta"])
    assert inner.seen == ["FIXTURE alpha", "FIXTURE beta"]
    assert np.allclose(first[1], again[0])
    assert len(list(tmp_path.glob("*.npy"))) == 2
    # A new process (new instance) reads the disk cache instead of the model.
    fresh_inner = HashEmbedding()
    CachedEmbedding(fresh_inner, tmp_path).embed(["FIXTURE alpha"])
    assert fresh_inner.seen == []


# ------------------------------------------------------------------ posting text


def test_boilerplate_is_stripped() -> None:
    kinds = [s.kind for s in split_posting(POSTING)]
    assert kinds == [
        "other",
        "boilerplate",
        "responsibilities",
        "requirements",
        "preferred",
        "boilerplate",
    ]
    core = core_text(POSTING)
    assert "snacks" not in core
    assert "equal opportunity" not in core
    assert "Build REST services" in core


def test_skill_proposals(matcher: TaxonomySkillMatcher) -> None:
    proposals = {p["skill"]: p for p in propose_posting_skills(POSTING, matcher)}
    assert proposals["Python"]["requirement_type"] == "mandatory"
    assert proposals["SQL"]["requirement_type"] == "mandatory"
    assert proposals["Docker"]["requirement_type"] == "preferred"  # "a plus"
    assert proposals["Kubernetes"]["requirement_type"] == "preferred"  # preferred section
    assert proposals["Python"]["weight"] == 1.0
    assert proposals["Docker"]["weight"] == 0.5
    assert proposals["Docker"]["evidence"] == "Experience with Docker is a plus."


# ------------------------------------------------------------------ the full signal set


def test_scores_are_deterministic(matcher: TaxonomySkillMatcher, lexical: TfidfLexical) -> None:
    a, b = run(matcher, lexical), run(matcher, lexical)
    assert a == b
    assert a["signals"]["coverage"]["score"] == pytest.approx(2.0 / 3.0)
    assert set(a["signals"]["semantic"]["by_section"]) == {"skills", "projects", "experience"}
    assert 0 <= a["score"] <= 1


def test_every_result_states_method_version_and_validation(
    matcher: TaxonomySkillMatcher, lexical: TfidfLexical
) -> None:
    result = run(matcher, lexical)
    assert result["method"] == "layered:coverage+tfidf+semantic"
    assert "fixture-hash-embedding" in result["model_version"]
    assert "tfidf-fixture" in result["model_version"]
    assert result["weights_validated"] is False
    assert result["weights_source"] == "default-equal"


def test_missing_lexical_rescales_weights(matcher: TaxonomySkillMatcher) -> None:
    result = run(matcher, None)
    assert result["signals"]["lexical"]["available"] is False
    assert result["weights_used"] == {"coverage": 0.5, "semantic": 0.5}


def test_only_masked_text_reaches_models(matcher: TaxonomySkillMatcher) -> None:
    embedder = HashEmbedding()
    seen_by_tfidf: list[str] = []

    class RecordingLexical(TfidfLexical):
        def cosine(self, resume_text: str, posting_text: str) -> float:
            seen_by_tfidf.extend([resume_text, posting_text])
            return 0.5

    leaky = [
        ResumeSectionText("skills", "Python, SQL. Contact fixture.person@example.invalid"),
        ResumeSectionText("projects", "Call +91 98765 43210 about the FIXTURE project in Python"),
    ]
    run(
        matcher,
        RecordingLexical(pipeline=None, version="rec"),  # type: ignore[arg-type]
        sections=leaky,
        embedder=embedder,
    )
    everything = " ".join(embedder.seen + seen_by_tfidf)
    assert "example.invalid" not in everything
    assert "98765" not in everything
    assert "[EMAIL]" in everything
    assert "[PHONE]" in everything


def test_weights_must_be_valid() -> None:
    with pytest.raises(WeightsError, match="sum to 1"):
        Weights({"coverage": 0.5, "lexical": 0.5, "semantic": 0.5}, validated=False, source="t")
    with pytest.raises(WeightsError, match="non-negative"):
        Weights({"coverage": 1.5, "lexical": -0.5, "semantic": 0.0}, validated=False, source="t")
    score, used = combine({"coverage": 1.0, "lexical": None, "semantic": 0.0}, EQUAL)
    assert score == pytest.approx(0.5)
    assert used == pytest.approx({"coverage": 0.5, "semantic": 0.5})
