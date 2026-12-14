# Seed wave summary

Welch 95% CI of arm minus baseline; effect: excludes 0; no effect larger than 0.05: inside [-0.05, +0.05]; else inconclusive.

GPUs seen: NVIDIA H100 80GB HBM3, NVIDIA H200.

| arm | baseline | seeds (arm/base) | mean delta | 95% CI | verdict | two-seed rule (dval s0, s1) |
|---|---|---|---|---|---|---|
| rt-group-g8-m4 | bal-bias | 5/5 | +0.036 | [-0.005, +0.076] | inconclusive | does not pass (+0.096, +0.057) |
| rt-hash | bal-bias | 5/5 | +0.045 | [+0.010, +0.080] | effect | does not pass (+0.070, +0.045) |
| rt-sinkhorn | bal-bias | 2/5 |  |  | not run | does not pass (+0.109, +0.067) |
| shared-rs1 | bal-bias-seq | 5/5 | -0.033 | [-0.072, +0.005] | inconclusive | does not pass (-0.024, -0.089) |
| shared-rs2.5 | bal-bias-seq | 5/5 | -0.034 | [-0.074, +0.006] | inconclusive | does not pass (-0.055, -0.105) |
| df-1 | bal-bias-seq | 5/5 | -0.088 | [-0.125, -0.051] | effect | does not pass (-0.078, -0.129) |
| df-3 | bal-bias-seq | 5/5 | +0.009 | [-0.087, +0.106] | inconclusive | does not pass (-0.065, -0.088) |
| df-alt | bal-bias-seq | 2/5 |  |  | not run | does not pass (-0.051, -0.075) |
| gran-256x32 | bal-bias-seq | 2/5 |  |  | not run | does not pass (+0.091, +0.022) |
| gran-128x64 | bal-bias-seq | 2/5 |  |  | not run | does not pass (+0.028, +0.067) |

## Outcome notes

This file is written by `python tools/seedwave_report.py --tag v2` over all 24 completed runs; the table above is its output. The first-stage `SUMMARY.md` and `summary.json` (18 runs) are the published snapshot and were not edited. Its outcome notes (budget-guard stop, cancelled batches, seed semantics) still hold for the first stage.

- **Second stage.** Seeds 2 to 4 of `shared-rs1` and `shared-rs2.5` (6 runs). 24 of 36 planned runs are done.
- **Verdicts for the new comparisons (the pre-registered rule's words).** `shared-rs1` vs `bal-bias-seq`: mean difference -0.033, 95% interval [-0.072, +0.005], inconclusive. `shared-rs2.5` vs `bal-bias-seq`: -0.034, [-0.074, +0.006], inconclusive. Each interval includes 0 and neither lies inside [-0.05, +0.05].
- **Not run (12 runs).** All of Tier B: `df-alt`, `gran-256x32`, `gran-128x64` and `rt-sinkhorn`, seeds 2 to 4 each. They are reported as NOT RUN, not as results.
- **Seed semantics.** `seed` changes initialisation only; the data window order is fixed for every run.
- **Half-width vs pre-registration.** Expected about 0.04. Observed (recomputed from the result files): 0.037 (df-1), 0.041 (group-m4), 0.035 (hash), 0.096 (df-3), 0.039 (shared-rs1), 0.040 (shared-rs2.5).
- **Hardware.** The first 18 runs ran on an H100 80GB. Of the six new runs, `shared-rs2.5` seeds 2 to 4 ran on an H100 80GB and `shared-rs1` seeds 2 to 4 ran on an H200 (the seed-0 and seed-1 runs of `shared-rs1` ran on an H100). The granularity arms' seed-0/1 runs (not part of any completed comparison) ran on an H200. No same-seed run exists on both cards, so a small card effect on loss is not excluded. The three H200 runs are 3 of the 5 `shared-rs1` seeds; all baseline seeds and all `shared-rs2.5` seeds are H100. An H200 offset of about +0.01 would move the `shared-rs1` interval to [-0.079, -0.000] (so the `shared-rs1` verdict is not robust to a card offset of that size); `shared-rs2.5`, run entirely on H100, gives the same gap (-0.034) and is also inconclusive. Sensitivity (H200 offset subtracted from the three H200 runs, rule unchanged; `tools/seedwave_card_sensitivity.py`, `card_sensitivity_v2.json`):

| H200 offset subtracted | `shared-rs1` mean difference | Welch 95% interval | verdict |
|--:|--:|---|---|
| -0.02 | -0.021 | [-0.061, +0.018] | inconclusive |
| -0.01 | -0.027 | [-0.066, +0.011] | inconclusive |
| +0.00 | -0.033 | [-0.072, +0.005] | inconclusive |
| +0.01 | -0.039 | [-0.079, -0.000] | effect |
| +0.02 | -0.045 | [-0.086, -0.005] | effect |
- **Throughput.** tok/s is not comparable across these runs, and three of the new runs used a different card. Do not quote throughput from this wave.
- **Cost.** The logged `cost_usd` of the six second-stage runs sums to $2.37 (0.54 GPU-hours); all 24 runs sum to $9.31 (2.29 GPU-hours). The three H200 runs were logged at the H200 table rate of `moelab/train.py`. Modal's billing is the source of truth for what was charged.
