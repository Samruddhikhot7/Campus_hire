"""Aspect-based sentiment of drive feedback: the lexicon-and-rule baseline. Standard library only.

Configuration: configs/feedback.json (aspects with their keywords, the sentiment lexicon,
negations). For each clause:
  * clauses  sentences are split again at contrastive words (clause_breaks: "but", ...);
  * aspects  every configured aspect with a keyword in the sentence (whole words or phrases);
             a sentence with none goes to the fallback aspect ("overall");
  * score    +1 per positive term, -1 per negative term, the sign flipped when a negation is
             within `negation_window` tokens before the term; > 0 positive, < 0 negative,
             0 neutral.
One feedback text gives one sentiment per aspect it mentions: the sign of the summed scores.

Admins may replace the aspects and their keywords (ml/feedback/aspects.py); the lexicon itself
is only edited here. Limits: a hand-written lexicon misses sarcasm, domain words it does not
list, negation further than the window and implicit aspects; its accuracy is unknown until
make feedback-eval runs on faculty-labelled rows, and no claim of human-level accuracy is made.

The fine-tuned BERT of finetune.py plugs in behind AspectSentimentModel. A zero-shot classifier
is not approved and not included.
"""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "feedback.json"
_SENTENCE = re.compile(r"(?<=[.!?;])\s+|\n+")
_TOKEN = re.compile(r"[a-z0-9']+(?:-[a-z0-9']+)*")


def load_config(path: Path | None = None) -> dict[str, Any]:
    cfg: dict[str, Any] = json.loads((path or DEFAULT_CONFIG).read_text(encoding="utf-8"))
    return cfg


class AspectSentimentModel(Protocol):
    version: str

    def sentiment(self, sentence: str, aspect: str) -> str: ...


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.casefold())


def _find(tokens: list[str], phrase: str) -> list[int]:
    """Start indexes of `phrase` (one or more tokens) in `tokens`."""
    words = _tokens(phrase)
    n = len(words)
    return [i for i in range(len(tokens) - n + 1) if tokens[i : i + n] == words] if n else []


def sentences(text: str, clause_breaks: Sequence[str] = ()) -> list[str]:
    """Sentences, each split again at contrastive words ("good but slow" is two clauses)."""
    parts = [s.strip() for s in _SENTENCE.split(text) if s.strip()]
    if not clause_breaks:
        return parts
    breaks = re.compile(
        r",?\s+\b(?:" + "|".join(re.escape(b) for b in clause_breaks) + r")\b\s+", re.IGNORECASE
    )
    return [c.strip() for s in parts for c in breaks.split(s) if c.strip()]


@dataclass
class LexiconModel:
    config: dict[str, Any]

    @property
    def version(self) -> str:
        return str(self.config["version"])

    def aspects(self, sentence: str) -> list[str]:
        tokens = _tokens(sentence)
        found = [
            aspect
            for aspect, keywords in self.config["aspects"].items()
            if aspect != self.config["fallback_aspect"] and any(_find(tokens, k) for k in keywords)
        ]
        return found or [self.config["fallback_aspect"]]

    def score(self, sentence: str) -> int:
        lex = self.config["lexicon"]
        tokens = _tokens(sentence)
        negated: set[int] = set()
        for neg in lex["negations"]:
            for i in _find(tokens, neg):
                end = i + len(_tokens(neg))
                negated.update(range(end, end + int(lex["negation_window"])))
        total = 0
        for polarity, sign in (("positive", 1), ("negative", -1)):
            for term in lex[polarity]:
                for i in _find(tokens, term):
                    total += -sign if i in negated else sign
        return total

    def sentiment(self, sentence: str, aspect: str) -> str:
        return label(self.score(sentence))


def label(score: float) -> str:
    return "positive" if score > 0 else "negative" if score < 0 else "neutral"


def analyse(text: str, model: LexiconModel) -> list[dict[str, str]]:
    """One {aspect, sentiment} per aspect the text mentions, in configuration order."""
    totals: dict[str, int] = {}
    for sentence in sentences(text, model.config.get("clause_breaks", ())):
        s = model.score(sentence)
        for aspect in model.aspects(sentence):
            totals[aspect] = totals.get(aspect, 0) + s
    order = list(model.config["aspects"])
    return [{"aspect": a, "sentiment": label(totals[a])} for a in sorted(totals, key=order.index)]


def heatmap(
    groups: Mapping[str, Sequence[Sequence[dict[str, str]]]], config: dict[str, Any]
) -> list[dict[str, Any]]:
    """Aspect x sentiment counts per drive or company. `groups` maps a drive or company to the
    analysed aspect lists of its feedback texts. Counts only: no text, no identifier."""
    out = []
    for group in sorted(groups):
        cells = {a: dict.fromkeys(config["sentiments"], 0) for a in config["aspects"]}
        for analysed in groups[group]:
            for row in analysed:
                if row["aspect"] in cells:  # an aspect no longer configured is not counted
                    cells[row["aspect"]][row["sentiment"]] += 1
        out.append({"drive_or_company": group, "n_feedback": len(groups[group]), "cells": cells})
    return out


def heatmap_rows(heat: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The heat map as flat rows: one per drive or company, aspect and sentiment, with its count."""
    return [
        {"drive_or_company": g["drive_or_company"], "aspect": a, "sentiment": s, "count": n}
        for g in heat
        for a, by_sentiment in g["cells"].items()
        for s, n in by_sentiment.items()
    ]
