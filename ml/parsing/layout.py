"""Reading order from block coordinates.

A page is read as two columns when some x in the middle half of the page has at least two
blocks entirely on each side, and every block crossing that x is a banner: no column block sits
beside it at the same height (a full-width name or heading). Banners split the page into bands;
within a band the left column is read before the right one.

Single-column pages with right-aligned dates also have "blocks on both sides". They are told
apart because their right-hand blocks sit on the same rows as left-hand ones; a page where most
right-hand blocks align with a left-hand row is kept in top-to-bottom order.
"""

from dataclasses import dataclass

Box = tuple[float, float, float, float]

# The gutter must lie between these fractions of the page width.
GUTTER_MIN, GUTTER_MAX = 0.25, 0.75
GUTTER_STEP = 2.0  # points
MIN_GUTTER_MARGIN = 4.0  # points of clearance on each side of the gutter
MIN_BLOCKS_PER_COLUMN = 2
ROW_TOLERANCE = 2.0  # points
MAX_ALIGNED_SHARE = 0.6


@dataclass(frozen=True)
class Block:
    bbox: Box
    index: int  # position in extraction order; payload is looked up by it


def _overlaps_vertically(a: Block, b: Block) -> bool:
    return a.bbox[1] < b.bbox[3] and b.bbox[1] < a.bbox[3]


def _aligned_share(left: list[Block], right: list[Block]) -> float:
    aligned = sum(
        1 for r in right if any(abs(r.bbox[1] - lb.bbox[1]) <= ROW_TOLERANCE for lb in left)
    )
    return aligned / len(right)


def find_gutter(blocks: list[Block], page_width: float) -> float | None:
    """Return the x coordinate of a column gutter, or None for a single-column page."""
    best: tuple[float, float] | None = None  # (margin, x)
    x = page_width * GUTTER_MIN
    while x <= page_width * GUTTER_MAX:
        left = [b for b in blocks if b.bbox[2] <= x]
        right = [b for b in blocks if b.bbox[0] >= x]
        if len(left) >= MIN_BLOCKS_PER_COLUMN and len(right) >= MIN_BLOCKS_PER_COLUMN:
            columns = left + right
            crossing = [b for b in blocks if b.bbox[0] < x < b.bbox[2]]
            if not any(_overlaps_vertically(c, col) for c in crossing for col in columns):
                margin = min(x - max(b.bbox[2] for b in left), min(b.bbox[0] for b in right) - x)
                if margin >= MIN_GUTTER_MARGIN and (best is None or margin > best[0]):
                    best = (margin, x)
        x += GUTTER_STEP
    if best is None:
        return None
    gutter = best[1]
    left = [b for b in blocks if b.bbox[2] <= gutter]
    right = [b for b in blocks if b.bbox[0] >= gutter]
    if _aligned_share(left, right) >= MAX_ALIGNED_SHARE:
        return None
    return gutter


def reading_order(blocks: list[Block], page_width: float) -> tuple[list[Block], bool]:
    """Return blocks in reading order and whether the page was read as two columns."""
    by_position = sorted(blocks, key=lambda b: (round(b.bbox[1], 1), b.bbox[0]))
    gutter = find_gutter(blocks, page_width)
    if gutter is None:
        return by_position, False

    ordered: list[Block] = []
    left: list[Block] = []
    right: list[Block] = []

    def flush() -> None:
        ordered.extend(sorted(left, key=lambda b: b.bbox[1]))
        ordered.extend(sorted(right, key=lambda b: b.bbox[1]))
        left.clear()
        right.clear()

    for block in by_position:
        x0, _, x1, _ = block.bbox
        if x1 <= gutter:
            left.append(block)
        elif x0 >= gutter:
            right.append(block)
        else:  # spans the gutter: a band separator
            flush()
            ordered.append(block)
    flush()
    return ordered, True
