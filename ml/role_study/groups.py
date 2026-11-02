"""Split groups: near-duplicate résumés and shared team projects stay in the same fold.

Near-duplicates: MinHash signatures over word shingles estimate the Jaccard similarity of every
pair; candidate pairs (estimate >= threshold - MINHASH_SLACK) are confirmed with the exact
Jaccard of their shingle sets. Shared projects: résumés naming the same distinctive project
(the college importer's project_keys; phrases shared by many résumés are ignored) are joined.
Both relations go into one union-find, so a group is a connected component.
"""

import hashlib
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ml.curation.college_import import MAX_PROJECT_KEY_RECORDS, project_keys

PRIME = (1 << 31) - 1  # a*x + b < 2**62: exact in uint64
MINHASH_SLACK = 0.1
WORD = re.compile(r"[a-z0-9+#]+")
MASK = re.compile(r"\[[A-Z_]+\]")


@dataclass(frozen=True)
class GroupConfig:
    shingle_size: int = 5
    num_perm: int = 128
    near_duplicate_jaccard: float = 0.5


def shingles(text: str, size: int) -> set[str]:
    words = WORD.findall(MASK.sub(" ", text).lower())
    if len(words) < size:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + size]) for i in range(len(words) - size + 1)}


def minhash_signatures(sets: Sequence[set[str]], num_perm: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.integers(1, PRIME, size=num_perm, dtype=np.uint64)
    b = rng.integers(0, PRIME, size=num_perm, dtype=np.uint64)
    out = np.full((len(sets), num_perm), PRIME, dtype=np.uint64)
    for i, items in enumerate(sets):
        if not items:
            continue
        x = np.array(
            [
                int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest()) % PRIME
                for s in sorted(items)
            ],
            dtype=np.uint64,
        )
        out[i] = ((np.outer(x, a) + b) % np.uint64(PRIME)).min(axis=0)
    return out


def jaccard(x: set[str], y: set[str]) -> float:
    return len(x & y) / len(x | y) if x or y else 0.0


def near_duplicate_pairs(
    texts: Sequence[str], cfg: GroupConfig, seed: int
) -> list[tuple[int, int]]:
    sets = [shingles(t, cfg.shingle_size) for t in texts]
    sig = minhash_signatures(sets, cfg.num_perm, seed)
    estimate = (sig[:, None, :] == sig[None, :, :]).mean(axis=2)
    pairs = []
    for i, j in zip(*np.triu_indices(len(texts), k=1), strict=True):
        if estimate[i, j] >= cfg.near_duplicate_jaccard - MINHASH_SLACK and (
            jaccard(sets[i], sets[j]) >= cfg.near_duplicate_jaccard
        ):
            pairs.append((int(i), int(j)))
    return pairs


def shared_project_pairs(project_names: Sequence[Sequence[str]]) -> list[tuple[int, int]]:
    by_key: dict[str, set[int]] = defaultdict(set)
    for i, names in enumerate(project_names):
        for name in names:
            for key in project_keys(name):
                by_key[key].add(i)
    pairs: list[tuple[int, int]] = []
    for members in by_key.values():
        if 1 < len(members) <= MAX_PROJECT_KEY_RECORDS:
            first, *rest = sorted(members)
            pairs.extend((first, other) for other in rest)
    return pairs


def split_groups(
    texts: Sequence[str], project_names: Sequence[Sequence[str]], cfg: GroupConfig, seed: int
) -> tuple[np.ndarray, dict[str, int]]:
    """Group index per record, and counts of the links that formed the groups."""
    parent = list(range(len(texts)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    dup = near_duplicate_pairs(texts, cfg, seed)
    proj = shared_project_pairs(project_names)
    for i, j in dup + proj:
        parent[find(j)] = find(i)
    roots = {r: g for g, r in enumerate(sorted({find(i) for i in range(len(texts))}))}
    groups = np.array([roots[find(i)] for i in range(len(texts))])
    sizes = np.bincount(groups)
    return groups, {
        "near_duplicate_links": len(dup),
        "shared_project_links": len(proj),
        "n_groups": len(roots),
        "largest_group": int(np.max(sizes)) if len(sizes) else 0,
        "records_in_multi_groups": int((sizes[groups] >= 2).sum()),
    }
