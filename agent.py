"""
agent.py
========
The searching agent (Paper's, Sections 1.2 and 1.5): a hill-climber that
samples noisy accuracy -- and, if promise-sensitive, noisy fertility and
non-brittleness -- with NO resampling and NO communication.

One Agent class; baseline vs. promise-sensitive is just wF = wB = 0 vs.
wF, wB >= 0. Unification is not an input here: the sketch is explicit it
"is neither in accuracy units nor available to a solitary agent."
"""

from __future__ import annotations
from typing import Optional, Sequence, Dict, Tuple
import warnings
import numpy as np


class Agent:
    """
    Parameters
    ----------
    V_true, F_true, B_true : true accuracy / fertility / non-brittleness
        fields. F_true/B_true may be supplied even when the matching
        weight is 0 -- see the common-random-numbers note below.
    sigma : accuracy noise std.
    k : fertility variance-reduction constant (1 <= k <= 2r); k=1 is the
        "informative null" where fertility is exactly as noisy as accuracy.
    wV, wF, wB : weights on accuracy / fertility / non-brittleness in
        s(h) = wV*V-hat(h) + wF*F-hat(h) + wB*B-hat(h). The paper's own
        formula fixes wV = 1 implicitly ("all three terms are in accuracy
        units, so the weights are pure relative emphases") -- it's exposed
        here as a real parameter so you can move it directly instead of
        only ever moving wF/wB relative to a fixed accuracy term. Note
        that scaling wV, wF, and wB all by the same positive constant
        never changes an agent's decisions (it just rescales s(h)
        uniformly, which preserves every comparison candidate_score >
        best) -- what actually matters is the RATIO of wF and wB to wV,
        not their absolute sizes. `run_study.py`'s bonus check verifies
        this directly on real landscapes.
    rng : numpy random Generator.

    Common random numbers: if F_true/B_true are supplied, f_hat/b_hat are
    drawn on every new cell regardless of whether wF/wB are currently 0.
    This keeps the random-number stream synchronised across a baseline run
    and a promise-sensitive run on the SAME landscape and SAME rng seed,
    so the difference between conditions reflects promise-sensitivity
    itself rather than incidental draw-order differences -- important for
    the paired comparisons experiment.py relies on.
    """

    def __init__(self, V_true: np.ndarray,
                 F_true: Optional[np.ndarray] = None,
                 B_true: Optional[np.ndarray] = None,
                 sigma: float = 1.0, k: float = 9.0,
                 wV: float = 1.0, wF: float = 0.0, wB: float = 0.0,
                 rng: Optional[np.random.Generator] = None):
        self.V_true = V_true
        self.F_true = F_true
        self.B_true = B_true
        self.L = len(V_true)
        self.sigma = sigma
        self.k = k
        self.wV = wV
        self.wF = wF
        self.wB = wB
        self.rng = rng if rng is not None else np.random.default_rng()

        if wF > 0 and F_true is None:
            raise ValueError("wF > 0 requires F_true to be supplied")
        if wB > 0 and B_true is None:
            raise ValueError("wB > 0 requires B_true to be supplied")
        if wF > 0 and k > 50:
            warnings.warn(f"k={k} is large; make sure r >= k/2 when F_true was computed.")

        self._observed: Dict[int, Tuple[float, float, float]] = {}

    def reset(self) -> None:
        self._observed.clear()

    def _observe(self, h: int) -> Tuple[float, float, float]:
        if h in self._observed:
            return self._observed[h]
        v_hat = float(self.rng.normal(self.V_true[h], self.sigma))
        f_hat = (float(self.rng.normal(self.F_true[h], self.sigma / np.sqrt(self.k)))
                  if self.F_true is not None else 0.0)
        b_hat = (float(self.rng.normal(self.B_true[h], self.sigma))
                  if self.B_true is not None else 0.0)
        self._observed[h] = (v_hat, f_hat, b_hat)
        return self._observed[h]

    def score(self, h: int) -> float:
        """s(h) = wV*V-hat(h) + wF*F-hat(h) + wB*B-hat(h)."""
        v_hat, f_hat, b_hat = self._observe(h)
        return self.wV * v_hat + self.wF * f_hat + self.wB * b_hat

    def search(self, start: int, H: Sequence[int], record_path: bool = False):
        """Huang (2024)'s step-based hill-climb: cycle through H, move on
        improvement (by this agent's own score), stop after a full pass
        through H with no improvement.

        If record_path=False (default), returns just the final position --
        this is what experiment.py's sweeps use. If record_path=True,
        returns (final_position, path), where `path` is the list of
        positions actually settled on, in order (the starting position
        first, then every accepted move) -- what figures.plot_trajectories
        needs to draw "where the agent moved."
        """
        H = list(H)
        if len(H) == 0:
            raise ValueError("H must contain at least one step size")
        loc = start
        best = self.score(loc)
        fails = 0
        step_i = 0
        path = [loc] if record_path else None
        while fails < len(H):
            candidate = (loc + H[step_i % len(H)]) % self.L
            step_i += 1
            candidate_score = self.score(candidate)
            if candidate_score > best:
                loc, best, fails = candidate, candidate_score, 0
                if record_path:
                    path.append(loc)
            else:
                fails += 1
        return (loc, path) if record_path else loc

    def true_accuracy_of(self, h: int) -> float:
        return float(self.V_true[h])
