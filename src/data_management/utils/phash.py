"""图片感知哈希的规范化与距离查询。"""

from __future__ import annotations

from collections import defaultdict

PHASH_BITS = 64


def normalize_hash(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip().lower()


def parse_phash_int(phash: str) -> int | None:
    """Parse a 64-bit hex pHash. Return None when it is not a usable hash."""
    try:
        value = int(phash, 16)
    except ValueError:
        return None
    if value < 0 or value.bit_length() > PHASH_BITS:
        return None
    return value


def phash_bit_blocks(hamming_max: int) -> list[tuple[int, int]]:
    """Split 64-bit hashes into ``hamming_max + 1`` blocks (pigeonhole).

    Two hashes within this Hamming distance share at least one identical block,
    so only hashes in the same block need comparing.
    """
    block_count = hamming_max + 1
    base, remainder = divmod(PHASH_BITS, block_count)
    blocks: list[tuple[int, int]] = []
    shift = 0
    for index in range(block_count):
        width = base + (1 if index < remainder else 0)
        if width <= 0:
            continue
        blocks.append((shift, (1 << width) - 1))
        shift += width
    return blocks


class PhashIndex:
    """Find stored pHash payloads within a Hamming radius.

    Distance 0 matches the hex string. Larger distances compare 64-bit values
    and return matches in insertion order. This index is a lookup, not a
    connected-component clustering: a query hits only hashes already stored.
    """

    def __init__(self, hamming_max: int) -> None:
        if hamming_max < 0 or hamming_max > PHASH_BITS:
            raise ValueError(f"hamming_max must be 0..{PHASH_BITS}")
        self.hamming_max = hamming_max
        self._order = 0
        self._exact: dict[str, list[tuple[int, object]]] = defaultdict(list)
        self._all: list[tuple[int, object]] = []
        self._blocks = phash_bit_blocks(hamming_max) if 0 < hamming_max < PHASH_BITS else []
        self._buckets: list[dict[int, list[tuple[int, int, object]]]] = [
            defaultdict(list) for _ in self._blocks
        ]

    def add(self, phash: str, payload: object) -> None:
        order = self._order
        self._order += 1
        if self.hamming_max <= 0 or self.hamming_max >= PHASH_BITS:
            self._exact[phash].append((order, payload))
            self._all.append((order, payload))
            return
        value = parse_phash_int(phash)
        if value is None:
            return
        item = (order, value, payload)
        for (shift, mask), bucket in zip(self._blocks, self._buckets, strict=True):
            bucket[(value >> shift) & mask].append(item)

    def hits(self, phash: str) -> list[object]:
        if self.hamming_max <= 0:
            return [payload for _order, payload in self._exact.get(phash, [])]
        if self.hamming_max >= PHASH_BITS:
            return [payload for _order, payload in self._all]
        value = parse_phash_int(phash)
        if value is None:
            return []
        found: dict[int, object] = {}
        for (shift, mask), bucket in zip(self._blocks, self._buckets, strict=True):
            for order, kept_value, payload in bucket.get((value >> shift) & mask, []):
                if order in found:
                    continue
                if (value ^ kept_value).bit_count() <= self.hamming_max:
                    found[order] = payload
        return [found[order] for order in sorted(found)]

    def nearest(self, phash: str) -> object | None:
        matched = self.hits(phash)
        return matched[0] if matched else None
