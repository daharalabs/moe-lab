# Expert granularity

*Study [#17](https://github.com/daharalabs/moe-lab/issues/17). Part of the [technique guide](README.md).*

## The idea in one paragraph

Given a budget of total FFN width and active width, you choose between a few big experts or many small ones. Halving the width, doubling the count and doubling top-k keeps parameters and per-token compute identical, but changes how finely the model can combine specialists. Finer experts give the router far more combinations to choose from; they also make matrix multiplies smaller and dispatch heavier.

## How it works

The ladder (E experts × width h, top-k) keeps $E h=8{,}192$ and $k h=1{,}024$:

| arm | E × h | top-k | choices C(E, k) |
|---|---|---|---|
| `gran-8x1024` | 8 × 1024 | 1 | 8 |
| `gran-16x512` | 16 × 512 | 2 | 120 |
| `gran-32x256` | 32 × 256 | 4 | 35,960 |
| `gran-64x128` (existing) | 64 × 128 | 8 | 4,426,165,368 |
| `gran-128x64` | 128 × 64 | 16 | about 9.3 × 10¹⁹ |
| `gran-256x32` | 256 × 32 | 32 | about 5.8 × 10⁴⁰ |

(All counts computed with Python's `math.comb`.) Parameters per layer are identical, $`3\cdot384\cdot8192=9{,}437{,}184`$.

## Why it might help and when it fails

Liew et al. (handbook 3.4, 18 layers, total and active fixed): loss fell with each finer cut up to 128 experts of width d/4 with top-8, 2.334 to 2.297, and finer gave nothing more. The cost side: smaller GEMMs lower TFLOP/s and more token copies are dispatched. The top-1 arm needs `norm_topk=False` (renormalised top-1 starves the router, README), and 256 experts needs a non-loop dispatch backend.

## What moe-lab tests

Arms above × 2 seeds (3 for the headline), about USD 5, all config-only: `n_experts`, `top_k`, `d_expert`. A regression test checks equal parameter counts. Metrics: val, MaxVio, dead experts, tokens/s, peak GiB. Study [#17](https://github.com/daharalabs/moe-lab/issues/17).

## How to read the result

Win: a monotone gain in val of more than 0.09 across a stretch of the ladder on both seeds. Systems verdict: tokens/s and peak GiB are reported next to val because a loss gain below the step-time cost is not a win. Inconclusive: neighbours differ by less than 0.09.

Pass rule (all studies): a loss difference counts only if |Δval| > 0.09 and both seeds agree in sign (seed noise at 30M tokens is 0.03 to 0.09); a mechanism metric (MaxVio, dead experts, GPUs per token, …) counts if it changes at least 2× on both seeds; anything else is reported as *inconclusive*.

## Status

**Results in [PR #46](https://github.com/daharalabs/moe-lab/pull/46)** (open, not merged). Only top-1 8x1024 is clearly worse (+0.39/+0.30); every other granularity is inconclusive. Details are in the PR's results comment.

## Read further

- Scaling Laws for Fine-Grained MoE [2402.07871](https://arxiv.org/abs/2402.07871); Scaling Fine-Grained MoE beyond 50B [2506.02890](https://arxiv.org/abs/2506.02890); DeepSeekMoE [2401.06066](https://arxiv.org/abs/2401.06066); [Hugging Face MoE handbook](https://huggingface.co/spaces/huggingface/moe-blogpost) section 3.4; digest [`03_experts_layout_training.md`](../../references/hf-moe-blogpost-digest/03_experts_layout_training.md).
- Papers: local library in [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
