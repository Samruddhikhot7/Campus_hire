"""Similarity of one résumé to one posting, and skill proposals for a posting.

Inputs are the résumé's masked sections (resume_sections.text) and the posting's description
and weighted skills. Before any model sees résumé text, e-mails and phone numbers are masked
again (names are masked at parse time and cannot be recovered here), so a stored section that
somehow kept a contact detail still never reaches TF-IDF or the embedding model.

Signals (docs/architecture.md):
  coverage  C(R,J) over taxonomy skills found in the résumé text
  lexical   TF-IDF cosine, whole résumé vs the posting's core text
  semantic  embedding cosine per résumé section (skills, projects, experience) vs the posting's
            core text; the signal is the mean over sections present
  combined  weighted sum (combine.py), flagged unvalidated unless fitted on human ratings
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ml.parsing.pii import mask_contacts
from ml.similarity.combine import Weights, combine
from ml.similarity.coverage import PostingSkill, coverage
from ml.similarity.embedding import EmbeddingModel
from ml.similarity.lexical import TfidfLexical
from ml.similarity.posting_text import BOILERPLATE, core_text, requirement_hint, split_posting
from ml.skills.matcher import TaxonomySkillMatcher, sentences

ENGINE_VERSION = "sim-1"
METHOD = "layered:coverage+tfidf+semantic"
SEMANTIC_SECTIONS: dict[str, tuple[str, ...]] = {
    "skills": ("skills",),
    "projects": ("projects",),
    "experience": ("experience", "internships"),
}
LEXICAL_EXCLUDED_SECTIONS = frozenset({"header"})
DEFAULT_WEIGHT = {"mandatory": 1.0, "preferred": 0.5}


@dataclass(frozen=True)
class ResumeSectionText:
    section_type: str
    text: str


def _safe(text: str) -> str:
    return mask_contacts(text)


def model_version(
    matcher: TaxonomySkillMatcher,
    lexical: TfidfLexical | None,
    embedder: EmbeddingModel,
    weights: Weights,
) -> str:
    return "|".join(
        (
            ENGINE_VERSION,
            matcher.version,
            lexical.version if lexical else "tfidf-none",
            embedder.model_version,
            weights.version,
        )
    )


def similarity(
    sections: Sequence[ResumeSectionText],
    posting_text: str,
    posting_skills: Sequence[PostingSkill],
    *,
    matcher: TaxonomySkillMatcher,
    lexical: TfidfLexical | None,
    embedder: EmbeddingModel,
    weights: Weights,
) -> dict[str, Any]:
    safe_sections = [ResumeSectionText(s.section_type, _safe(s.text)) for s in sections]
    resume_text = "\n".join(
        s.text for s in safe_sections if s.section_type not in LEXICAL_EXCLUDED_SECTIONS
    )
    posting_core = core_text(posting_text)

    found = {m.canonical_name: m for m in matcher.match(resume_text)}
    cov = coverage(set(found), list(posting_skills))
    evidence = {row["skill"]: found[str(row["skill"])].evidence for row in cov.matched}

    lexical_score = (
        lexical.cosine(resume_text, posting_core)
        if lexical and resume_text and posting_core
        else None
    )

    semantic_by_section: dict[str, float] = {}
    if posting_core:
        texts = {
            name: "\n".join(s.text for s in safe_sections if s.section_type in kinds).strip()
            for name, kinds in SEMANTIC_SECTIONS.items()
        }
        texts = {k: v for k, v in texts.items() if v}
        if texts:
            vectors = embedder.embed([posting_core, *texts.values()])
            semantic_by_section = {
                name: round(float(np.dot(vectors[0], vectors[i + 1])), 6)
                for i, name in enumerate(texts)
            }
    semantic_score = (
        float(np.mean(list(semantic_by_section.values()))) if semantic_by_section else None
    )

    scores = {"coverage": cov.score, "lexical": lexical_score, "semantic": semantic_score}
    combined, used = combine(scores, weights)
    return {
        "method": METHOD,
        "model_version": model_version(matcher, lexical, embedder, weights),
        "score": None if combined is None else round(combined, 6),
        "weights_validated": weights.validated,
        "weights": weights.values,
        "weights_used": {k: round(v, 6) for k, v in used.items()},
        "weights_source": weights.source,
        "signals": {
            "coverage": {
                "score": None if cov.score is None else round(cov.score, 6),
                "matched": [
                    {**row, "evidence": evidence[str(row["skill"])]} for row in cov.matched
                ],
                "missing": cov.missing,
                "mandatory_missing": cov.mandatory_missing,
            },
            "lexical": {
                "score": None if lexical_score is None else round(lexical_score, 6),
                "available": lexical is not None,
                "version": lexical.version if lexical else None,
            },
            "semantic": {
                "score": None if semantic_score is None else round(semantic_score, 6),
                "by_section": semantic_by_section,
                "model_version": embedder.model_version,
            },
        },
        "taxonomy_version": matcher.taxonomy.version,
    }


def propose_posting_skills(text: str, matcher: TaxonomySkillMatcher) -> list[dict[str, Any]]:
    """Skills a posting asks for, with a proposed requirement type and weight, for admin review."""
    proposals: dict[str, dict[str, Any]] = {}
    for section in split_posting(text):
        if section.kind == BOILERPLATE:
            continue
        for sentence in sentences(section.text):
            for m in matcher.match_sentence(sentence):
                requirement = requirement_hint(sentence, section.kind)
                current = proposals.get(m.canonical_name)
                if current and (
                    current["requirement_type"] == "mandatory" or requirement != "mandatory"
                ):
                    continue  # keep the first sighting unless this one upgrades it to mandatory
                proposals[m.canonical_name] = {
                    "skill": m.canonical_name,
                    "requirement_type": requirement,
                    "weight": DEFAULT_WEIGHT[requirement],
                    "evidence": m.evidence,
                    "surface": m.surface,
                    "match_type": m.match_type,
                    "confidence": m.confidence,
                    "section": section.heading or section.kind,
                }
    return sorted(
        proposals.values(), key=lambda p: (p["requirement_type"] != "mandatory", p["skill"])
    )
