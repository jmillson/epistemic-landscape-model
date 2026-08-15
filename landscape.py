"""
landscape.py
============
Ring-shaped hypothesis space and the "true accuracy" landscape V*.

Reproduces the substrate in Millson's PSA26 sketch, Section 1.1, which
reuses the landscape construction from Huang (2024), "Landscapes and
Bandits," on a one-dimensional ring rather than Weisberg & Muldoon's
two-dimensional grid.

A landscape is a NumPy array `V` of length `L`. V[h] in [0, Vmax] is the
accuracy hypothesis h would have if fully developed. The space is a RING:
cell L-1 is adjacent to cell 0.

Fidelity note: Huang's own generator lets segment length vary randomly, so
her landscapes are only approximately `length` cells long. Millson's formal
definitions treat L as an exact constant, so this generator keeps the same
idea (random anchor heights, linear interpolation between them, segment
length setting ruggedness) but guarantees exactly `length` cells.
"""

from __future__ import annotations
from typing import Optional
import numpy as np


def generate_landscape(length: int, smoothness: float, vmax: float = 100.0,
                        rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Piecewise-linear true-accuracy profile V* on a ring of `length` cells.

    smoothness: larger -> fewer/longer segments -> smoother; smaller ->
    many short segments -> more rugged.
    """
    if rng is None:
        rng = np.random.default_rng()
    if length < 4:
        raise ValueError("length should be at least 4")
    if smoothness <= 0:
        raise ValueError("smoothness must be positive")

    n_segments = max(1, round(length / smoothness))
    base, remainder = divmod(length, n_segments)
    seg_lengths = [base + 1 if i < remainder else base for i in range(n_segments)]

    heights = np.empty(length, dtype=float)
    anchor = rng.uniform(0.0, vmax)
    idx = 0
    for seg_len in seg_lengths:
        if seg_len == 0:
            continue
        next_anchor = rng.uniform(0.0, vmax)
        fracs = np.arange(1, seg_len + 1) / seg_len
        heights[idx:idx + seg_len] = anchor + fracs * (next_anchor - anchor)
        idx += seg_len
        anchor = next_anchor

    return np.clip(heights, 0.0, vmax)


def ring_distance(x, h, length: int):
    """d(x, h) = min(|x-h|, L-|x-h|), vectorized."""
    x = np.asarray(x)
    h = np.asarray(h)
    raw = np.abs(x - h)
    return np.minimum(raw, length - raw)


def signed_ring_offset(position: int, reference: int, length: int) -> int:
    """Signed offset from `reference` to `position`, going the SHORT way
    around the ring: result is in (-length/2, length/2]. Useful for
    plotting a local window of the ring around a starting position
    without wraparound artifacts (positive = one direction, negative =
    the other)."""
    raw = (position - reference) % length
    if raw > length // 2:
        raw -= length
    return raw


def local_extrema(V: np.ndarray):
    """Local maxima ("peaks") and minima ("valleys") of V on the ring,
    by strict comparison against both ring neighbours."""
    left = np.roll(V, 1)
    right = np.roll(V, -1)
    is_peak = (V > left) & (V > right)
    is_valley = (V < left) & (V < right)
    return np.flatnonzero(is_peak), np.flatnonzero(is_valley)
