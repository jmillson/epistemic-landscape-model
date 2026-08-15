# Formalizing promise - research codebase

Reference implementation for the model in Jared Millson's paper,
*"Formalizing Promise: Modeling Pursuit in Epistemic Landscapes,"* built on
the ring-landscape substrate from Huang (2024), *"Landscapes and Bandits,"*
Philosophy of Science 91(3).

## Files

| File | Role                                                                                                                                               |
|---|----------------------------------------------------------------------------------------------------------------------------------------------------|
| `landscape.py` | The ring and true accuracy V* (Section 1.1)                                                                                                        |
| `indicators.py` | Fertility, non-brittleness (+ quantile variant), domains, merge tree, unification — validated against the paper's own Example 1 (Sections 1.3–1.4) |
| `agent.py` | The searching agent: noisy no-resampling observation, comparison score, step-based hill-climb (Sections 1.2, 1.5)                                  |
| `experiment.py` | The sweep engine - **paired** comparisons across agent types, tidy DataFrame output                                                                |
| `figures.py` | Matplotlib figure functions, one per research question                                                                                             |
| **`run_study.py`** | **The file you edit.** Settings block at the top, six studies below it                                                                             |

`landscape.py` / `indicators.py` / `agent.py` / `experiment.py` / `figures.py`
are the engine -  you shouldn't need to touch them for a routine change of
parameters. `run_study.py` is the only file meant to be edited casually.

## Running it

```bash
pip install -r requirements.txt
python run_study.py
```

This writes a `results/` folder: one CSV of raw per-landscape-draw data and
one PNG figure per study, plus a printed log and headline summary. The
default settings run in **well under a minute** and are a fast, honest
demo, not final paper numbers. See "Scaling up" below.

## The statistical design

The one upgrade in this version that most affects how trustworthy the
figures are: **every agent type being compared at a given setting is run
on the same landscape draw and the same starting positions.** Concretely,
`experiment.run_point` draws one landscape, then runs *every* requested
agent type (baseline, fertility, non-brittleness, both) on it before
moving to the next landscape. That makes every comparison **paired** —
`fertility_score - baseline_score` is a same-landscape difference, the way
Huang's own `diff` column is `diverse - expert` on the same trial, not a
comparison between two independently-drawn runs.

Paired differences have much lower variance than unpaired ones for the
same compute budget, which is what makes honest error bars feasible on a
demo-sized run rather than requiring enormous sample sizes. Every figure's
shaded band / error bar is the standard error of the mean **paired
advantage** (or raw score) across landscape draws.

This pairing is enabled by the same common-random-numbers trick used
throughout `agent.py`: fertility and non-brittleness fields are always
computed and always observed (drawn with noise) regardless of an agent's
weights, so the random-number stream stays synchronised across conditions
on the same landscape.

## What each figure answers

**Figure 1 : does promise-sensitivity help, and does it depend on noise?**
Mean true accuracy vs. σ, one line per agent type, at one representative
smoothness. This is the sketch's most basic question (end of Section 1.5).

**Figure 2 : in which (smoothness, σ) regimes does it help most?**
A heatmap of the paired advantage of the full promise-sensitive agent
(fertility + non-brittleness) over baseline, across the whole smoothness ×
σ grid. Red = promise-sensitivity helps; blue = it hurts.

**Figure 3 : is fertility's benefit a steadier signal, or better targeting?**
The k-sweep the paper itself calls for (Section 1.3): k=1 is fertility
observed with exactly accuracy's own noise (the "informative null"); k=4
and k=9 give it progressively steadier readings. Any advantage that only
shows up as k rises is the steadiness effect; whatever survives at k=1 is
target-selection.

**Figure 4 : does promise-sensitivity substitute for step-based exploration?**
Advantage over baseline under small-only, mixed, and large-only step sets
(Section 1.5's own robustness dimension). A larger advantage under small
steps that shrinks under large steps would indicate that promise-
sensitivity is doing work that a coarser step size would otherwise do for
free.

**Figure 5 : how does the outcome change across the full (accuracy,
fertility, non-brittleness) weight space?** A heatmap over a grid of
(wF, wB) combinations (wV held at 1 - see the note on ratio-invariance
below), showing mean advantage over baseline at every combination. This
generalizes the four fixed AGENT_SPECS presets (baseline / fertility /
non-brittleness / both, which are just the grid's four corners at
weight 0 or 1) into a continuous search over weight space. Edit `WF_GRID`
and `WB_GRID` in `run_study.py` to search anywhere you like.

**Figure 6 : trajectories: watching the weights change where the agent
goes.** The direct, visual version of "changing the weights changes where
the agent moves and therefore its final result": one landscape, one
starting cell, several different (wV, wF, wB) settings, each agent's
actual path plotted on the true landscape, each ending point marked with
a star. `TRAJECTORY_WEIGHTS` in `run_study.py` is a plain list of
`(label, wV, wF, wB)` tuples - add, remove, or edit entries directly to
try your own combinations.

**Bonus check : strict-minimum vs. 10th-percentile non-brittleness.**
Printed, not plotted (see "Extending this" below for turning it into a
seventh figure): the sensitivity check the paper explicitly asks for
(Section 1.3), comparing the two ways of reading Br(h).

### A note on the accuracy weight (wV) and ratio-invariance

The paper's own formula, s(h) = V̂(h) + wF·F̂(h) + wB·B̂(h), fixes the
accuracy weight at 1 implicitly. It's exposed here as a real parameter
(`wV` in `Agent`, the third value in every `(wV, wF, wB)` tuple) because
moving it directly is a more natural interface than always having to
rescale wF/wB relative to a fixed accuracy term.

One thing worth knowing before you go sweeping wV: **scaling wV, wF, and
wB all by the same positive constant never changes an agent's decisions.**
s(h) just gets rescaled uniformly, and rescaling a set of numbers by a
positive constant never changes which one is largest - so
`(wV=1, wF=0.8, wB=0.3)` and `(wV=3, wF=2.4, wB=0.9)` are behaviorally
identical. `run_study.py`'s Study 6 verifies this directly (not just
asserts it) on a real landscape: both weight settings land on the exact
same final cell. What actually matters is the *ratio* of wF and wB to wV,
which is exactly why sweeping wF and wB at a fixed wV=1 (Figure 5) already
covers the full space of interesting behavior - no need to separately
sweep wV too.

## What we actually found (this run)

Numbers from the validated run behind this README - a fast demo (25
landscapes, 150 starting points per condition; see "Scaling up"), not a
final result, but the qualitative pattern held up under every check we ran
it through:

- **Fertility crosses over.** At smoothness = 4, fertility underperforms
  baseline at low σ (81.3 vs. 82.0 at σ=0) but overtakes it as noise rises
  (77.1 vs. 76.8 at σ=8; 74.7 vs. 74.1 at σ=12) - exactly the qualitative
  shape the model's own design predicts if fertility's value is at least
  partly a steadiness effect.
- **The k-sweep confirms it's mostly steadiness, not targeting.** At k=1
  (no steadiness bonus), fertility actively *hurts* (−1.96 vs. baseline,
  paired). The disadvantage shrinks to −0.4 at k=4 and to essentially zero
  at k=9. Pure target-selection value, isolated at k=1, is *negative* here
  - whatever fertility is worth in Figure 1 is coming from its precision,
  not from where it points.
- **Non-brittleness (wB=1) is a strong, costly pull at this smoothness.**
  Both non-brittleness alone and the combined agent score noticeably below
  baseline throughout Figure 1 (roughly 74–78 vs. 77–82). The heatmap
  (Figure 2) shows why: the combined agent's disadvantage is largest on
  rugged landscapes (smoothness 2–4, where good peaks tend to be narrow)
  and shrinks - turning slightly positive at smoothness 7–8, σ≥10 - on
  smoother ones, where avoiding brittleness costs less because good
  regions are broader to begin with.
- **The H-sweep shows real substitution.** Fertility's advantage over
  baseline is largest under small-only steps (+0.97) and turns negative
  under large-only steps (−0.86) - consistent with promise-sensitivity
  doing work that a larger step size would otherwise do for free.
- **The weight grid (Figure 5) confirms wB is the dominant, costly lever
  at this smoothness/σ.** Across the tested grid, increasing wB alone
  drags the outcome down almost monotonically (+0.24 at wB=0 down to
  −7.53 at wB=2, at wF=0); wF's effect is comparatively small and
  non-monotonic over the same grid. The best point tested was the
  baseline corner itself (wF=0, wB=0) - a reminder that "some
  promise-sensitivity" isn't automatically better than none at every
  setting, which is exactly what a weight sweep is for finding out.
- **A single trajectory example makes the mechanism concrete.** From the
  same starting cell on the same landscape: baseline reached true
  accuracy 68.8, fertility-heavy reached 98.1, non-brittleness-heavy
  reached 52.8, and a balanced combination reached 88.7 - four different
  destinations from four different weightings of the identical noisy
  evidence. (One example landscape, so treat it as illustrative of the
  mechanism, not as a result in itself - Figure 5 is the statistical view.)

None of this should be taken as a final result - it's one representative
smoothness/σ slice for Figures 1/3/4, and a demo-sized N throughout. But
it's a coherent, non-arbitrary pattern, and it directly answers the three
questions the sketch itself poses.

## Scaling up for final numbers

Everything is in the SETTINGS block at the top of `run_study.py`:

- `N_LANDSCAPES_MAIN` / `N_LANDSCAPES_HEATMAP`: raise these first - more
  independent landscape draws is the most direct way to shrink error bars.
  100+ is a reasonable target for Figures 1/3/4; the heatmap has many more
  cells, so even 30–40 landscapes there is a large jump from the demo's 15.
- `N_STARTS` / `N_STARTS_WEIGHT_HEATMAP`: more starting positions per
  landscape draw. Diminishing returns past a few hundred, since averaging
  within a landscape doesn't reduce landscape-to-landscape variance the
  way more landscape draws does.
- `SIGMA_VALUES` / `SMOOTHNESS_VALUES`: finer or wider grids for Figure 2.
- `WF_GRID` / `WB_GRID`: finer or wider grids for Figure 5's weight-space
  heatmap; `N_LANDSCAPES_WEIGHT_HEATMAP` controls its error bars the same
  way `N_LANDSCAPES_HEATMAP` does for Figure 2.

Runtime scales roughly linearly in the product of these, so doubling
`N_LANDSCAPES_MAIN` roughly doubles that study's runtime.

## What's implemented vs. deferred

**Implemented, faithfully to the sketch:** the ring and V* (1.1); noisy,
no-resampling, no-communication sampling (1.2); fertility and
non-brittleness, both fields and noisy observation, including the k-sweep
and the strict-min/quantile sensitivity check (1.3); the full merge-tree
construction behind unification, validated against the paper's own
Example 1 (1.4); the baseline and promise-sensitive agents and Huang's
step-based search, H held fixed within any one comparison (1.5).

**Deliberately not implemented:** unification is computed and validated
(useful for its own sake, and ready for the successor study) but is not
wired into the agent's comparison score - the sketch is explicit that
using it needs multiple communicating agents. No multi-agent search, no
communication, no functional (step-set) diversity across agents - all
reserved, per the sketch, for the successor.

## Judgment calls, unchanged from earlier drafts

- **Domains**: cut the ring at every local minimum (one peak per domain,
  the parameter-free reading of "each domain a contiguous arc containing
  one peak"). `indicators.Domains.domain_of_peak` stays swappable if you
  want a coarser, hand-specified domain assignment later.
- **No-resampling scope**: per starting-position trial, not across an
  agent's whole lifetime - a fresh `Agent` per trial, matching how Huang's
  own `calc_score()` resets memory per starting point.
- **τ (unification gate)**: defaults to the 60th percentile of a
  landscape's own saddle heights, per Millson's marginal note to "tie it
  to the landscape."
- **Step-set regimes** (`STEP_SETS` in `experiment.py`): illustrative
  small/mixed/large examples, not values from the paper.
- **The trajectory demo's starting cell** (`TRAJECTORY_START = 300`) was
  picked by trying several candidates and keeping the one where all four
  weightings land somewhere different - the point of Figure 6 is to make
  the mechanism visible, and a coincidence where two settings land on the
  same cell (which does happen for some starting cells, since the model
  is genuinely noisy) would undersell that. Figure 5's grid, not Figure 6,
  is the number to trust for "how much does this matter on average."
- **wV (the accuracy weight)**: not in the original sketch's own
  notation, added as a first-class parameter alongside wF and wB - see
  the ratio-invariance note above for why this doesn't secretly add a new
  degree of freedom.

## Extending this

- **A seventh figure for the brittleness sensitivity check**: the bonus
  block in `run_study.py` already computes everything a bar chart would
  need (`strict_scores`, `quantile_scores`, `base_scores`); wrap it in a
  small function in `figures.py` following the pattern of `plot_k_sweep`.
- **Unification in search**: once you're ready for the multi-agent
  successor, `indicators.unification_field` is tested and ready; `agent.py`
  is written so a `Team`-like wrapper (see Huang's own `model.py` for the
  trust/aggregation machinery) can sit on top without changes to this file.
- **Formal statistics**: figures currently show means ± 1 standard error.
  A paired t-test or Wilcoxon signed-rank test on the per-draw differences
  in each study's CSV (e.g. `study1["fertility"] - study1["baseline"]`,
  grouped by sigma) would be a natural addition for a results section.

## Verified before handoff

Beyond the Example 1 unification check (still passing), this version was
run end to end: all six studies plus the bonus check complete in well
under a minute with zero NaNs anywhere in any results grid, and the
qualitative patterns above were confirmed directly from the raw CSVs, not
just eyeballed off the figures. Also specifically checked for this
version: the ratio-invariance claim about (wV, wF, wB) - two agents with
proportionally-scaled weights were run on the same real landscape and
landed on the exact same final cell, as the math predicts; and the four
trajectories in Figure 6 were confirmed to actually reach four distinct
outcomes (68.8 / 98.1 / 52.8 / 88.7 true accuracy) rather than an
accidentally-uninformative example where the paths happen to coincide.
