"""Method 1, posting-based skill recommendations (docs/architecture.md, Skill recommendation
methodology). Standard library only (the api computes it); nothing is learned.

  evidence   per posting skill, counting only skills the student has confirmed:
               2  named in an internship or a certification on the résumé;
               1  named in a project;
               0  listed only, or missing (a skill the student has not confirmed is missing).
             "Named" is a whole-word match of the canonical name or an alias in that item's
             fields, so "Java" is not found inside "JavaScript".
  gap        weight x (1 - evidence / 2).
  FOCUS      missing: a posting skill the student has not confirmed (gap > 0).
  IMPROVE    confirmed with limited evidence: listed only (evidence 0, category weak) or used in
             a project only (evidence 1). Evidence 2 is demonstrated and in neither list
             (decided 2026-11-02; docs/recommend.md). Both lists need gap > 0.
  category   missing: not confirmed; weak: confirmed but only in the skills list (evidence 0);
             matched: named in a project, internship or certification (evidence 1 or 2).
             Every posting skill is in `skills` with its category; the ranking is unchanged.
  priority   gap x demand; demand = share of currently open postings (current version, status
             open) that list the skill, as mandatory or preferred. With no open posting demand
             is unavailable: demand and priority are null and the gap ranks instead.
             Mandatory skills rank above preferred ones, then priority, then name.
  order      a topological sort over the skills' prerequisites (from prerequisites.csv), with
             the rank above breaking ties; without prerequisites.csv, the rank alone, and the
             response says so. Skills caught in a prerequisite cycle are not forced into an
             order: they follow in rank order and the response names them. At most SHOW skills
             under each heading.
  resources  only the curated entries loaded from resources.csv into skills.resources; a skill
             with none says NO_RESOURCE. Nothing is generated.
  eligibility  the posting's rules against the academics the résumé states (unverified); a rule
             is applied only when both sides state a value, else "cannot check".

It does not claim that learning a skill raises anyone's chance of placement.
"""

import heapq
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from ml.parsing.academics import field_value
from ml.placement.readiness import eligibility
from ml.similarity.coverage import PostingSkill
from ml.skills.taxonomy import Skill, Taxonomy

VERSION = "recommend-4"
METHOD = "posting_gap"
SHOW = 5  # "the top 3 to 5 under each heading": every skill when there are fewer
EVIDENCE_MAX = 2
EVIDENCE_LABELS = {
    0: "listed only",
    1: "used in a project",
    2: "used in an internship or backed by a certificate",
}
# Profile item fields searched for evidence, and the level each item type gives.
EVIDENCE_FIELDS: dict[str, tuple[int, tuple[str, ...]]] = {
    "project": (1, ("title", "technologies", "description")),
    "internship": (2, ("role", "description")),
    "certification": (2, ("title", "issuer")),
}
CATEGORIES = {
    "matched": "named in a project, internship or certification on your résumé",
    "weak": "on your confirmed skills, but no project, internship or certification names it",
    "missing": "not on your confirmed skills",
}
NO_RESOURCE = "no curated resource yet"
PREREQUISITES_MISSING = "prerequisites.csv has not been loaded: ordered by priority only"
PREREQUISITE_CYCLE = (
    "the prerequisites form a cycle among {skills}: these are ordered by priority, not by "
    "prerequisites"
)
NO_OPEN_POSTINGS = (
    "no posting is open, so demand (the share of open postings listing a skill) is unavailable: "
    "priority is not computed and skills are ranked by gap"
)
DEMAND_RULE = (
    "share of currently open postings (current version, status open) that list the skill as "
    "mandatory or preferred"
)
NOTE = (
    "Based on what this posting asks for and the skills you confirmed on your résumé. "
    "Learning a skill is not a promise of selection."
)


def _pattern(skill: Skill) -> re.Pattern[str]:
    names = sorted(skill.names(), key=len, reverse=True)
    body = "|".join(re.escape(n) for n in names)
    flags = 0 if skill.case_sensitive else re.IGNORECASE
    # Word edges that also respect +, # and . so C does not match C++ or C#.
    return re.compile(rf"(?<![\w+#.])(?:{body})(?![\w+#])", flags)


def _item_text(data: dict[str, Any], fields: Iterable[str]) -> str:
    parts: list[str] = []
    for f in fields:
        value = field_value(data, f)  # stored items keep {"fields": {name: {"value": ...}}}
        if isinstance(value, list):
            parts.extend(str(v) for v in value)
        elif value:
            parts.append(str(value))
    return "\n".join(parts)


def evidence_levels(
    names: Iterable[str],
    confirmed_skills: set[str],
    items: Sequence[Mapping[str, Any]],
    taxonomy: Taxonomy,
) -> dict[str, int | None]:
    """Evidence level per skill: 0, 1 or 2 for a confirmed skill; None when the student has not
    confirmed it (it then counts as missing, evidence 0)."""
    by_name = taxonomy.by_name()
    texts = [
        (
            EVIDENCE_FIELDS[i["item_type"]][0],
            _item_text(i["data"] or {}, EVIDENCE_FIELDS[i["item_type"]][1]),
        )
        for i in items
        if i["item_type"] in EVIDENCE_FIELDS
    ]
    out: dict[str, int | None] = {}
    for name in names:
        if name not in confirmed_skills:
            out[name] = None
            continue
        level = 0
        skill = by_name.get(name)
        if skill is not None:
            pattern = _pattern(skill)
            for item_level, text in texts:
                if item_level > level and pattern.search(text):
                    level = item_level
        out[name] = level
    return out


def evidence_category(level: int | None) -> str:
    """missing (not confirmed), weak (listed only) or matched (project, internship or cert)."""
    if level is None:
        return "missing"
    return "weak" if level == 0 else "matched"


def demand(open_postings: Iterable[Iterable[str]]) -> dict[str, float] | None:
    """Share of the given postings (each a set of skill names) that list each skill; None when
    there is no posting (the share is undefined, not zero)."""
    postings = [set(p) for p in open_postings]
    if not postings:
        return None
    counts: dict[str, int] = {}
    for skills in postings:
        for s in skills:
            counts[s] = counts.get(s, 0) + 1
    return {s: n / len(postings) for s, n in counts.items()}


def _rank(row: Mapping[str, Any]) -> tuple[bool, float, str]:
    # Priority when demand is known; the gap when it is not (no open posting).
    value = row["priority"] if row["priority"] is not None else row.get("gap", 0.0)
    return (row["requirement_type"] != "mandatory", -float(value), str(row["skill"]))


def topological_order(
    rows: Sequence[Mapping[str, Any]], prerequisites: Mapping[str, Sequence[str]] | None
) -> list[str]:
    """Skill names of `rows` in prerequisite order: a skill comes after every prerequisite that is
    also among `rows`. Ties (and everything, without prerequisites) go by rank."""
    return ordered_with_cycles(rows, prerequisites)[0]


def ordered_with_cycles(
    rows: Sequence[Mapping[str, Any]], prerequisites: Mapping[str, Sequence[str]] | None
) -> tuple[list[str], list[str]]:
    """(order, skills in or behind a prerequisite cycle). prerequisites.csv is checked for cycles
    when it is loaded, so the second list is normally empty; if one appears, its skills follow
    in rank order and are returned so the response can say so."""
    rank = {str(r["skill"]): _rank(r) for r in rows}
    if not prerequisites:
        return sorted(rank, key=lambda s: rank[s]), []
    before = {s: {p for p in prerequisites.get(s, ()) if p in rank and p != s} for s in rank}
    after: dict[str, set[str]] = {s: set() for s in rank}
    for s, pres in before.items():
        for p in pres:
            after[p].add(s)
    ready = [(rank[s], s) for s, pres in before.items() if not pres]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        _, s = heapq.heappop(ready)
        order.append(s)
        for nxt in after[s]:
            before[nxt].discard(s)
            if not before[nxt]:
                heapq.heappush(ready, (rank[nxt], nxt))
    stuck = sorted(set(rank) - set(order), key=lambda s: rank[s])
    return order + stuck, stuck


def recommend(
    posting_skills: Sequence[PostingSkill],
    confirmed_skills: set[str],
    items: Sequence[Mapping[str, Any]],
    taxonomy: Taxonomy,
    demand_by_skill: Mapping[str, float] | None,
    resources: Mapping[str, list[dict[str, Any]]],
    prerequisites: Mapping[str, Sequence[str]] | None,
    rules: Mapping[str, Any],
    academics: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """`demand_by_skill` is None when no posting is open; `prerequisites` is None when
    prerequisites.csv has not been loaded."""
    levels = evidence_levels(
        [s.canonical_name for s in posting_skills], confirmed_skills, items, taxonomy
    )
    focus: list[dict[str, Any]] = []
    improve: list[dict[str, Any]] = []
    every: list[dict[str, Any]] = []
    for s in posting_skills:
        confirmed = levels[s.canonical_name]
        level = confirmed or 0
        gap = s.weight * (1 - level / EVIDENCE_MAX)
        share = None if demand_by_skill is None else demand_by_skill.get(s.canonical_name, 0.0)
        found = "not on your confirmed skills" if confirmed is None else EVIDENCE_LABELS[level]
        curated = list(resources.get(s.canonical_name) or [])
        row = {
            "skill": s.canonical_name,
            "requirement_type": s.requirement_type,
            "weight": s.weight,
            "reason": f"{s.requirement_type} requirement of this posting; {found}",
            "evidence_level": level,
            "evidence_category": evidence_category(confirmed),
            "confirmed": confirmed is not None,
            "gap": round(gap, 6),
            "demand": None if share is None else round(share, 6),
            "priority": None if share is None else round(gap * share, 6),
            "resource": curated or None,
            "resource_note": None if curated else NO_RESOURCE,
        }
        every.append(row)
        if gap <= 0:
            pass  # a zero-weight posting skill leaves no gap to close
        elif confirmed is None:
            focus.append(row)
        elif level < EVIDENCE_MAX:
            improve.append(row)
    status, reasons = eligibility(rules, academics)
    cycle: list[str] = []

    def ordered(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_name = {r["skill"]: r for r in rows}
        names, stuck = ordered_with_cycles(rows, prerequisites)
        cycle.extend(stuck)
        return [{**by_name[n], "order": i + 1} for i, n in enumerate(names[:SHOW])]

    focus_rows, improve_rows = ordered(focus), ordered(improve)
    if not prerequisites:
        ordering_note: str | None = PREREQUISITES_MISSING
    elif cycle:
        ordering_note = PREREQUISITE_CYCLE.format(skills=", ".join(sorted(cycle)))
    else:
        ordering_note = None
    return {
        "version": VERSION,
        "method": METHOD,
        "taxonomy_version": taxonomy.version,
        "focus_skills": focus_rows,
        "improve_skills": improve_rows,
        "skills": sorted(every, key=_rank),
        "n_focus": len(focus),
        "n_improve": len(improve),
        "ordering": "prerequisites" if prerequisites else "priority",
        "ordering_note": ordering_note,
        "prerequisite_cycle": sorted(cycle) or None,
        "demand_note": NO_OPEN_POSTINGS if demand_by_skill is None else None,
        "eligibility": {
            "status": status,
            "reasons": reasons,
            "academics_source": "as stated on your résumé (unverified)",
        },
        "rules": {
            "evidence": EVIDENCE_LABELS,
            "gap": "weight x (1 - evidence / 2)",
            "focus": "missing: not on your confirmed skills (gap > 0)",
            "improve": "confirmed with limited evidence: listed only (evidence 0) or used in a "
            "project only (evidence 1), gap > 0",
            "categories": CATEGORIES,
            "priority": "gap x demand; mandatory first",
            "demand": DEMAND_RULE,
        },
        "note": NOTE,
    }
