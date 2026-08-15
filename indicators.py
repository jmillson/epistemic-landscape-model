"""
indicators.py
=============
The three "promise" indicators (Millson, Sections 1.3-1.4):

  * Fertility        (Definition 1) -- variance-reduction AND target-selection.
  * Non-brittleness   (Definition 2) -- target-selection only (plain noise).
  * Unification       (Definition 3) -- global, merge-tree based. Computed
                                        and validated here for completeness
                                        and for use in figures/reporting,
                                        but NOT wired into the agent's
                                        comparison score -- the sketch is
                                        explicit that it needs multiple
                                        communicating agents, out of scope
                                        for this solitary-searcher model.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Callable
import numpy as np

from landscape import ring_distance, local_extrema


# --------------------------------------------------------------------- #
# Definition 1: Fertility
# --------------------------------------------------------------------- #

def fertility(V: np.ndarray, r: int) -> np.ndarray:
    """F_r(h) = mean true accuracy of h's neighbours within radius r
    (excluding h)."""
    L = len(V)
    if not (1 <= r < L // 2):
        raise ValueError(f"radius r={r} must satisfy 1 <= r < L/2 (L={L})")
    total = np.zeros(L, dtype=float)
    for offset in range(1, r + 1):
        total += np.roll(V, offset) + np.roll(V, -offset)
    return total / (2 * r)


# --------------------------------------------------------------------- #
# Definition 2: Non-brittleness
# --------------------------------------------------------------------- #

def _neighbor_stack(V: np.ndarray, r: int) -> np.ndarray:
    offsets = list(range(1, r + 1)) + list(range(-r, 0))
    return np.stack([np.roll(V, o) for o in offsets], axis=0)


def non_brittleness(V: np.ndarray, r: int) -> np.ndarray:
    """B_r(h) = accuracy of h's worst neighbour within radius r (strict
    minimum -- the paper's primary choice)."""
    L = len(V)
    if not (1 <= r < L // 2):
        raise ValueError(f"radius r={r} must satisfy 1 <= r < L/2 (L={L})")
    return _neighbor_stack(V, r).min(axis=0)


def non_brittleness_quantile(V: np.ndarray, r: int, q: float = 0.10) -> np.ndarray:
    """Sensitivity-check variant: q-th quantile instead of strict min."""
    L = len(V)
    if not (1 <= r < L // 2):
        raise ValueError(f"radius r={r} must satisfy 1 <= r < L/2 (L={L})")
    return np.quantile(_neighbor_stack(V, r), q, axis=0)


def compare_brittleness_variants(V: np.ndarray, r: int, q: float = 0.10) -> dict:
    strict = non_brittleness(V, r)
    quant = non_brittleness_quantile(V, r, q)
    return {
        "strict_min": strict,
        "quantile": quant,
        "correlation": float(np.corrcoef(strict, quant)[0, 1]),
        "mean_abs_difference": float(np.mean(np.abs(strict - quant))),
    }


# --------------------------------------------------------------------- #
# Domains, peaks, and the merge tree behind Unification
# --------------------------------------------------------------------- #

@dataclass
class Domains:
    """One domain per peak, built by cutting the ring at every local
    minimum (peaks and valleys alternate on a ring, so this always gives
    exactly one peak per arc -- the sketch doesn't specify an alternative
    rule, so this choice is made explicit and swappable)."""
    peaks: np.ndarray
    domain_of_peak: np.ndarray


def find_domains(V: np.ndarray) -> Domains:
    peaks, valleys = local_extrema(V)
    if len(peaks) != len(valleys):
        raise ValueError(
            "peaks and valleys don't alternate 1:1 -- likely a flat plateau "
            "from clipping at 0 or vmax. Try a different smoothness/vmax."
        )
    if len(peaks) == 0:
        return Domains(peaks=np.array([], dtype=int), domain_of_peak=np.array([], dtype=int))

    L = len(V)
    global_min = valleys[np.argmin(V[valleys])]
    peaks_sorted = np.sort(peaks)
    rel_position = (peaks_sorted - global_min) % L
    peaks_ordered = peaks_sorted[np.argsort(rel_position)]
    return Domains(peaks=peaks_ordered, domain_of_peak=np.arange(len(peaks_ordered)))


@dataclass
class SaddleMerge:
    cell: int
    height: float
    left_peak_idx: tuple
    right_peak_idx: tuple


def build_merge_tree(V: np.ndarray, domains: Domains) -> list:
    """Merge tree of V* after cutting the ring at its global minimum:
    peaks merge pairwise at the saddle between them, processed from the
    HIGHEST saddle down ("lowering a threshold from the summits")."""
    peaks = domains.peaks
    M = len(peaks)
    if M < 2:
        return []
    L = len(V)

    saddle_positions, saddle_heights = [], []
    for i in range(M - 1):
        lo, hi = int(peaks[i]), int(peaks[i + 1])
        gap = (hi - lo) % L
        span = (lo + 1 + np.arange(gap - 1)) % L
        j = span[np.argmin(V[span])]
        saddle_positions.append(int(j))
        saddle_heights.append(float(V[j]))

    parent = list(range(M))
    members = {i: {i} for i in range(M)}

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        parent[rb] = ra
        members[ra] |= members[rb]
        del members[rb]

    merges = []
    for i in sorted(range(M - 1), key=lambda i: saddle_heights[i], reverse=True):
        left_root, right_root = find(i), find(i + 1)
        merges.append(SaddleMerge(
            cell=saddle_positions[i], height=saddle_heights[i],
            left_peak_idx=tuple(sorted(members[left_root])),
            right_peak_idx=tuple(sorted(members[right_root])),
        ))
        union(left_root, right_root)
    return merges


def _saddle_unification_value(merge: SaddleMerge, tau: float,
                                domain_of_peak: np.ndarray,
                                peak_pair_distance: Callable[[int, int], float]) -> float:
    if merge.height < tau:
        return 0.0
    total = 0.0
    for p in merge.left_peak_idx:
        for q in merge.right_peak_idx:
            if domain_of_peak[p] != domain_of_peak[q]:
                total += peak_pair_distance(p, q)
    return total


def unification_field(V: np.ndarray, tau: Optional[float] = None,
                       tau_percentile: float = 60.0,
                       domains: Optional[Domains] = None) -> np.ndarray:
    """U(h): Definition 3. Sparse -- zero except at interior saddle cells."""
    L = len(V)
    if domains is None:
        domains = find_domains(V)
    merges = build_merge_tree(V, domains)
    U = np.zeros(L, dtype=float)
    if not merges:
        return U
    if tau is None:
        tau = float(np.percentile([m.height for m in merges], tau_percentile))

    def dist(p, q):
        return float(ring_distance(domains.peaks[p], domains.peaks[q], L))

    for m in merges:
        U[m.cell] = _saddle_unification_value(m, tau, domains.domain_of_peak, dist)
    return U


# --------------------------------------------------------------------- #
# Validation: reproduce Millson's worked Example 1 exactly.
# --------------------------------------------------------------------- #

def _validate_example_1() -> None:
    L = 2000
    peak_cells = np.array([0, 1300, 600])          # p1, p2, p3
    domain_of_peak = np.array([0, 1, 2])
    assert ring_distance(peak_cells[0], peak_cells[1], L) == 700
    assert ring_distance(peak_cells[1], peak_cells[2], L) == 700
    assert ring_distance(peak_cells[0], peak_cells[2], L) == 600

    s23 = SaddleMerge(cell=999, height=74.0, left_peak_idx=(1,), right_peak_idx=(2,))
    s12 = SaddleMerge(cell=998, height=58.0, left_peak_idx=(0,), right_peak_idx=(1, 2))
    tau = 65.0

    def dist(p, q):
        return float(ring_distance(peak_cells[p], peak_cells[q], L))

    u_s23 = _saddle_unification_value(s23, tau, domain_of_peak, dist)
    u_s12 = _saddle_unification_value(s12, tau, domain_of_peak, dist)
    assert u_s23 == 700.0, f"expected 700, got {u_s23}"
    assert u_s12 == 0.0, f"expected 0, got {u_s12}"
    print(f"Example 1 reproduced: U(s23)={u_s23}, U(s12)={u_s12} (gated)")


if __name__ == "__main__":
    _validate_example_1()
