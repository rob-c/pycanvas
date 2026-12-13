"""A picture's colours brought down to a few, as libAfterImage brings them down.

A GIF has 255 colours and an XPM is given 512, so a photograph's have to be chosen. The
library gives each pixel a number that interleaves the top bits of its green, blue and red, so
that near colours have near numbers, carries what a pixel's colour lost on to the pixel right
of it, and counts how many pixels each number has. Walking the numbers in order, it then takes
the commonest colour of each stretch that holds its share of the pixels. A pixel gets the
chosen colour nearest it in that order, within its bucket of numbers or the nearest bucket that
has any.

Which colours come out depends on each of those steps, on ties, and on 32-bit sums that go
round for a large picture: so this is the library's own walk, in its own order.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

__all__ = ["Reduced", "reduced"]

#: By how many bits are dropped from a colour: how many of each level's bits are in its
#: number, how far down the number its bucket is, how many buckets there are, and which bits
#: of what a pixel lost are carried on.
_DITHERS = {
    0: (8, 12, 4096, 0), 1: (7, 12, 4096, 0), 2: (6, 12, 4096, 1), 3: (5, 14, 1024, 3),
    4: (4, 14, 1024, 7), 5: (3, 18, 64, 15), 6: (2, 18, 64, 31), 7: (1, 21, 8, 63),
}  # fmt: skip


class Reduced(NamedTuple):
    """A picture of few colours: their levels, which of them each pixel has - one past the
    last for a pixel that is seen through - and whether any pixel is."""

    colours: np.ndarray[Any, Any]
    pixels: np.ndarray[Any, Any]
    transparent: bool


def reduced(rgba: Any, most: int, dither: int = 4, threshold: int = 127) -> Reduced:
    """The picture in at most ``most`` colours, ``dither`` bits dropped from each level; a
    pixel less opaque than ``threshold`` has none."""
    rgba = np.asarray(rgba)
    bits, shift, buckets, _ = _DITHERS[min(dither, 7)]
    levels = _carried(rgba, threshold, min(dither, 7))
    opaque = rgba[..., 3].astype(np.int64) >= threshold
    numbers, first, inverse, counts = np.unique(
        _interleaved(levels, bits)[opaque], return_index=True, return_inverse=True,
        return_counts=True)  # fmt: skip
    walk = _Walk(numbers.tolist(), counts.tolist(), (numbers >> shift).tolist(), buckets)
    chosen = walk.chosen(most)
    pixels = np.full(opaque.shape, len(chosen), np.int64)
    if chosen:
        pixels[opaque] = _nearest(walk, chosen)[inverse.reshape(-1)]
    transparent = threshold > 0 and bool((rgba[..., 3] != 255).any())
    return Reduced(levels[opaque][first[chosen]].astype(np.uint8), pixels, transparent)


def _carried(rgba: Any, threshold: int, dither: int) -> Any:
    """Each pixel's levels with what the pixel left of it lost added on, up to 255."""
    levels = rgba[..., :3].astype(np.int64)
    kept = _DITHERS[dither][3]
    if not kept:
        return levels
    carry = np.zeros((len(levels), 3), np.int64)
    for x in range(levels.shape[1]):
        levels[:, x] = np.minimum(levels[:, x] + carry, 255)
        carry = (levels[:, x] >> 1) & kept
    return levels


def _interleaved(levels: Any, bits: int) -> Any:
    """Green's top bit, then blue's, then red's, then the next of each."""
    number = np.zeros(levels.shape[:2], np.int64)
    for bit in range(bits):
        for place, channel in enumerate((1, 2, 0)):
            number |= ((levels[..., channel] >> (7 - bit)) & 1) << (23 - 3 * bit - place)
    return number


def _unsigned(number: int) -> int:
    return number & 0xFFFFFFFF


def _signed(number: int) -> int:
    return (number + 0x80000000 & 0xFFFFFFFF) - 0x80000000


class _Walk:
    """The colours in the order of their numbers, with which are chosen so far."""

    def __init__(self, numbers: list[int], counts: list[int], slots: list[int], buckets: int):
        self.numbers, self.counts = numbers, counts
        self.buckets: list[list[int]] = [[] for _ in range(buckets)]
        for at, slot in enumerate(slots):
            self.buckets[slot].append(at)
        #: How many pixels of each bucket have no colour yet.
        self.left = [sum(counts[at] for at in bucket) for bucket in self.buckets]
        self.order: list[int] = []
        self.taken: set[int] = set()

    def chosen(self, most: int) -> list[int]:
        """Which colours are kept, in the order of the table they are put in."""
        if len(self.numbers) <= most:
            return list(range(len(self.numbers)))
        while len(self.order) < most:
            before = len(self.order)
            self._pass(most)
            if len(self.order) == before:
                break
        return self.order

    def _pass(self, most: int) -> None:
        """One walk along the buckets, each stretch of them given its share of the colours."""
        total, quota = sum(self.left), most - len(self.order)
        subtotal = start = 0
        for slot, left in enumerate(list(self.left)):
            subtotal += _unsigned(left * quota)
            if subtotal < total:
                continue
            share = subtotal // total
            if slot == len(self.left) - 1:
                share = max(share, most - len(self.order))
            self._stretch(start, slot, share)
            subtotal, start = subtotal % total, slot + 1

    def _stretch(self, start: int, stop: int, share: int) -> None:
        """The commonest colour of each of ``share`` parts of a stretch of buckets."""
        total, subtotal, best = sum(self.left[start : stop + 1]), 0, -1
        for at in [at for bucket in self.buckets[start : stop + 1] for at in bucket]:
            if at in self.taken:
                continue
            if best < 0 or self._better(at, best, subtotal, total):
                best = at
            subtotal = _signed(subtotal + _unsigned(self.counts[at] * share))
            if subtotal >= total:
                self._take(best)
                subtotal, best = subtotal - total, -1

    def _better(self, at: int, best: int, subtotal: int, total: int) -> bool:
        """A commoner colour, or one as common that is nearer the middle of its part."""
        if self.counts[at] != self.counts[best]:
            return self.counts[at] > self.counts[best]
        return total >> 2 <= subtotal <= (total >> 1) * 3

    def _take(self, at: int) -> None:
        self.order.append(at)
        self.taken.add(at)
        for slot, bucket in enumerate(self.buckets):
            if bucket and bucket[0] <= at <= bucket[-1]:
                self.left[slot] -= self.counts[at]


def _nearest(walk: _Walk, chosen: list[int]) -> Any:
    """For each colour, the place in the table of the one that stands for it."""
    places = {at: place for place, at in enumerate(chosen)}
    kept = [[at for at in bucket if at in places] for bucket in walk.buckets]
    found = np.zeros(len(walk.numbers), np.int64)
    for slot, bucket in enumerate(walk.buckets):
        if bucket:
            other = _bucket_with_any(kept, slot)
            for at in bucket:
                found[at] = places[_stand_in(walk.numbers, kept[other], at, other - slot)]
    return found


def _bucket_with_any(kept: list[list[int]], slot: int) -> int:
    """The bucket itself if a colour of it was kept, or else the nearest that has one: the
    one before it only where that is nearer."""
    before = next((at for at in range(slot, -1, -1) if kept[at]), -1)
    after = next((at for at in range(slot, len(kept)) if kept[at]), before)
    if before < 0 or (slot - before >= after - slot and slot < after):
        return after
    return before


def _stand_in(numbers: list[int], kept: list[int], at: int, offset: int) -> int:
    """The colour of a bucket that stands for another: its last or its first for one from
    outside it, and otherwise the nearer by number, the later of two as near."""
    number = numbers[at]
    if offset < 0 or numbers[kept[-1]] <= number:
        return kept[-1]
    if offset > 0 or numbers[kept[0]] >= number:
        return kept[0]
    later = next(place for place, one in enumerate(kept) if numbers[one] >= number)
    below, above = kept[max(later - 1, 0)], kept[later]
    return below if numbers[above] - number > number - numbers[below] else above
