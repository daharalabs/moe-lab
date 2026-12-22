# Serving studies

*Study [#27](https://github.com/daharalabs/moe-lab/issues/27). Part of the [technique guide](README.md).*

## The idea in one paragraph

Three questions about *using* a trained MoE. (1) Train with $k=8$ but serve with fewer experts per token to save compute: what happens to quality? (2) Quantise only the experts (they hold most parameters) to 4 bits. (3) In reinforcement learning, the rollout engine and the trainer can pick different experts for the same token: does recording and replaying the routing help?

## How it works

Serving $k'<k$: keep the top $k'$ experts and divide their gate by the mass of the top $k_2$ (Chen and Yao): $k_2=k'$ is the usual renormalisation, $k_2=E$ no renormalisation, $k_2=$ trained $`k`$ is the anchored choice. Numbers quoted by the handbook, not reproduced here: Qwen3.6-35B-A3B (256 experts, trained top-8) MMLU 81.65%; top-4 with renormalisation −4.65; dividing by the top-8 mass −3.10; dividing by the top-16 mass −0.35 (not significant).

MXFP4 stores 4 bits plus an 8-bit scale per 32 values: $`4+8/32=4.25`$ bits per parameter (verified). The handbook's gpt-oss-20b figure: 39.0 GiB in bf16 against 12.8 GiB with 4-bit experts, but weight bytes read per decoded token only 6.72 to 3.45 GiB because attention stays bf16.

Routing replay: handbook 4.5 quotes Ma et al. measuring about 10% of routers differing and 94% of tokens differing in at least one layer between SGLang and Megatron on Qwen3-30B-A3B, with replay lowering train-inference KL from 1.5e-3 to 7.5e-4; whether replay helps training is contested.

## Why it might help and when it fails

Compute drops when $`k`$ drops but memory does not; quality depends on router flatness (Qwen's flat router reacts to dropping renormalisation far more than Gemma-4's: +356% against +0.7% perplexity, handbook 4.1). Quantising only experts saves memory but less bandwidth than expected. Replay has mixed evidence: some groups replay, some mask instead.

## What moe-lab tests

Eval-only analyses on saved checkpoints, about USD 1 total: $k'\in\{8,6,4,2\}$ × denominator choices; experts-only int4 / MXFP4 fake quantisation; routing flips across dispatch backends with and without replay. Tests: $k'=k$ reproduces the baseline exactly; quantiser error bound. Study [#27](https://github.com/daharalabs/moe-lab/issues/27).

## How to read the result

Metrics: Δppl against $k'$, Δppl against bits, % of tokens with a changed top-$`k`$. A cell counts when Δ exceeds the seed noise; with one trained model per recipe, report effect sizes against the 0.03 to 0.09 noise range and say so.

Pass rule (all studies): a loss difference counts only if |Δval| > 0.09 and both seeds agree in sign (seed noise at 30M tokens is 0.03 to 0.09); a mechanism metric (MaxVio, dead experts, GPUs per token, …) counts if it changes at least 2× on both seeds; anything else is reported as *inconclusive*.

## Status

**Results in [PR #43](https://github.com/daharalabs/moe-lab/pull/43)** (open, not merged). k'=2 and k'=4 lose more than 0.09 on the same-sign checkpoints; experts-only int8/int4/MXFP4 show no detectable loss; replay removes flips. Details are in the PR's results comment.

## Read further

- Elastic MoE [2509.21892](https://arxiv.org/abs/2509.21892); LExI [2509.02753](https://arxiv.org/abs/2509.02753); training-free halving [2609.04575](https://arxiv.org/abs/2609.04575); routing replay [2510.11370](https://arxiv.org/abs/2510.11370) and [2512.01374](https://arxiv.org/abs/2512.01374); [Hugging Face MoE handbook](https://huggingface.co/spaces/huggingface/moe-blogpost) sections 4.1, 4.2, 4.5; digest [`04_systems_ep_serving.md`](../../references/hf-moe-blogpost-digest/04_systems_ep_serving.md).
- Papers: local library in [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
