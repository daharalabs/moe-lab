# Pre-registration: seed wave to resolve the inconclusive two-seed results

Written before any run of this wave. The commit that adds this file and the creation time of its pull request are the
evidence of that order. Part of #7.

## Design

Seeds 2, 3 and 4 are added to the arms below, so every arm and baseline has 5 seeds (0 to 4; seeds 0 and 1 already exist).
Each new run trains from scratch on 30M tokens with the same recipe as its seed-0 original. Only `name`, `seed` and `save`
differ (`save=''`: no checkpoint); hash routing also sets `hash_seed` to the seed, as `rt-hash-s1` does.
`tests/unit/test_seedwave_arms.py` loads every pair and asserts this. New names are `<original-name>-s2`, `-s3`, `-s4`.
The seed sets the initialisation; the training-window order is the fixed order used by every run in the repo.

- Tier A (priority 1, 24 runs): baselines `bal-bias` and `bal-bias-seq`; arms `rt-group-g8-m4`, `rt-hash`, `shared-rs1`,
  `shared-rs2.5`, `df-1`, `df-3`.
- Tier B (priority 2, 12 runs): `df-alt`, `gran-256x32`, `gran-128x64`, `rt-sinkhorn`.

Waves: `seedwave-a` (Tier A), `seedwave-b` (Tier B).

## Pre-registered analysis

Primary measure = the Welch two-sample 95% confidence interval of the mean difference in final validation loss (arm minus
baseline), 5 seeds per arm. Verdicts: 'effect' if the interval excludes 0; 'no effect larger than 0.05' if the whole
interval lies inside [-0.05, +0.05]; otherwise 'inconclusive'.

Which baseline: group-m4, hash and Sinkhorn compare with `bal-bias`; shared experts, dense-first and the granularity arms
compare with `bal-bias-seq`. The earlier two-seed pass rule (|dval|>0.09 and both seeds same sign) is reported alongside
and unchanged.

Expectation stated in advance: at sigma ~0.029 the half-width of the interval at 5 seeds is about 0.04, so only effects of
~0.05 or more can be detected and smaller gaps will probably remain inconclusive; observed two-seed gaps may be inflated by
selection.

No other comparisons, no stopping rule other than the budget guard, analysed once when all runs that fit the budget are
done; runs not completed because of the budget guard are reported as not run.

The analysis is implemented in `tools/seedwave_report.py` (tests in `tests/unit/test_seedwave_report.py`).

## Addendum (after the runs, 2026-12-10)

The pre-registered text above is unchanged. Outcome notes for the completed runs (budget-guard stop, runs not run, seed semantics, observed interval widths) are in `results/seedwave/SUMMARY.md` on the results branch `abl/seedwave-results`.

## Addendum 2 (after the second stage, 2026-12-14)

The pre-registered text and the first addendum above are unchanged. Six more runs were made: seeds 2, 3 and 4 of `shared-rs1` and of `shared-rs2.5`, built by the same `tests/unit/test_seedwave_arms.py` pairs (only `name`, `seed` and `save` differ from the seed-0 originals). With them, `shared-rs1` and `shared-rs2.5` have 5 seeds each, as does their baseline `bal-bias-seq`, and the analysis was applied exactly as written above, by `python tools/seedwave_report.py --tag v2` (Welch 95% interval of arm minus baseline, verdict rule unchanged). This is a second analysis pass over the wave (the first pass, in `results/seedwave/SUMMARY.md`, reported `shared-rs1` and `shared-rs2.5` as not run); it covers these two comparisons only and no other comparison was added.

| arm vs baseline | mean difference | Welch 95% interval | verdict (the rule's words) |
|---|--:|---|---|
| `shared-rs1` vs `bal-bias-seq` | -0.033 | [-0.072, +0.005] | inconclusive |
| `shared-rs2.5` vs `bal-bias-seq` | -0.034 | [-0.074, +0.006] | inconclusive |

Both intervals include 0, so neither is 'effect'; neither lies inside [-0.05, +0.05], so neither is 'no effect larger than 0.05'. The verdict for both is **inconclusive**. The half-widths are 0.039 and 0.040, close to the 0.04 stated in advance. The earlier two-seed pass-rule verdicts are unchanged (does not pass).

Deviations and notes, as the files show them:

- **Launch order.** The second-stage runs of `shared-rs1` and `shared-rs2.5` were launched after the budget-guard stop, once credit was available; they were the next arms in the pre-registered Tier A priority order.
- **Hardware.** The `shared-rs2.5` seeds ran on an H100 80GB; the three `shared-rs1` seeds (2, 3, 4) ran on an H200. The first addendum said all new runs were on an H100; that holds for the first 18 runs only. No same-seed run exists on both cards, so a small card effect on loss is not excluded. The three H200 runs are 3 of the 5 `shared-rs1` seeds; all baseline seeds and all `shared-rs2.5` seeds are H100. An H200 offset of about +0.01 would move the `shared-rs1` interval to [-0.079, -0.000] (so the `shared-rs1` verdict is not robust to a card offset of that size); `shared-rs2.5`, run entirely on H100, gives the same gap (-0.034) and is also inconclusive. The sensitivity table is in the README seed-wave section and in `results/seedwave/card_sensitivity_v2.json` (`tools/seedwave_card_sensitivity.py`). Tokens per second and peak memory differ by card and are not compared.
- **Files.** The published first-stage `results/seedwave/summary.json`, `SUMMARY.md` and `figures/seedwave_forest.png` are not edited. The 24-run analysis is in `results/seedwave/summary_v2.json`, `SUMMARY_v2.md` (with its outcome notes) and `figures/seedwave_forest_v2.png`; every comparison the first files completed has the same numbers in the new ones.
- **Not run.** 24 of the 36 planned runs are now done; the 12 not run are all of Tier B (`df-alt`, `gran-256x32`, `gran-128x64`, `rt-sinkhorn`, seeds 2 to 4 each) and are reported as not run.
- **Cost.** The logged `cost_usd` of the six runs sums to \$2.37; Modal's billing is the source of truth for what was charged.
