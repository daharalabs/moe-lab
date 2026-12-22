# FP8 / FP4 expert matmuls

*Study [#29](https://github.com/daharalabs/moe-lab/issues/29). Part of the [technique guide](README.md).*

## The idea in one paragraph

Experts hold most of an MoE's weights and do most of its multiplies, so lower precision there pays. FP8 halves the bytes of bf16 and FP4 quarters them, but these formats have very little range, so values are stored together with a **scale** (one per block of numbers) that moves them into the representable range.

## How it works

Without a scale, FP8 E4M3 cannot represent small values: in torch, 1e-4 becomes 0 and 1e-3 becomes 0.00195 (verified), so tiny gradients would vanish. Blockwise scaling divides each block by its own scale first. Scaling fixes range, not precision: with the scale set so the largest value maps to 448 (the E4M3 maximum), 127 normal values plus one outlier of 100 come back with a mean per-element relative error of about 2.3% with one scale per tensor and about 2.1% with blocks of 32 (recomputed: 128 values from a standard normal, the first replaced by 100, E4M3 round trip in torch, seeds 0 to 4 give 2.2 to 2.5% and 2.0 to 2.2%; relative error of the whole vector is 0.24 to 0.34%); that remaining error is the 3-bit mantissa, and block scales mainly stop one outlier from setting the scale for everything.

DeepSeek-V3 style: tiles of 1×128 for activations and 128×128 blocks for weights; MXFP8 uses one scale per 32 on Blackwell.

## Why it might help and when it fails

Handbook 3.7.Q: FP8 gives about 10 to 25% end-to-end for large MoE, with under 0.25% relative loss on DeepSeek 16B and 230B over about 1T tokens and about 0.1% for Ling-1T; NVFP4 on Nemotron 3 Ultra stayed within 0.4% of BF16 at 20T tokens. Failure: loss gap above 0.25% or growing means a recipe problem; under NVFP4, exact-zero expert weight gradients reached 7% of parameters in one run. This repo's experts are tiny (d = 128), so the matmuls may be too small for FP8 to speed up at all.

## What moe-lab tests

bf16 against fp8 at 100M tokens, about USD 2: blockwise-scaled FP8 expert GEMMs, router and norms and attention in bf16. Test: the FP8 GEMM is within tolerance of bf16. Metrics: tokens/s, loss gap. Study [#29](https://github.com/daharalabs/moe-lab/issues/29).

## How to read the result

Speed: at least 2x or the result is *no speed benefit at this size*. Loss: gap relative to bf16; the handbook's 0.25% alarm is about 0.011 nats at loss 4.5, far below this repo's noise, so use the pass rule and report both.

Pass rule (all studies): a loss difference counts only if |Δval| > 0.09 and both seeds agree in sign (seed noise at 30M tokens is 0.03 to 0.09); a mechanism metric (MaxVio, dead experts, GPUs per token, …) counts if it changes at least 2× on both seeds; anything else is reported as *inconclusive*.

## Status

**Not run yet ([open issue #29](https://github.com/daharalabs/moe-lab/issues/29); help wanted).** No code or results yet; this page is the pre-registration of what will be tested. To be updated with the results PR.

## Read further

- NVFP4 pretraining [2509.25149](https://arxiv.org/abs/2509.25149); Practical FP4 for MoE [2603.02731](https://arxiv.org/abs/2603.02731); DeepSeek-V3 [2412.19437](https://arxiv.org/abs/2412.19437) (FP8); [Hugging Face MoE handbook](https://huggingface.co/spaces/huggingface/moe-blogpost) section 3.7.Q; digest [`04_systems_ep_serving.md`](../../references/hf-moe-blogpost-digest/04_systems_ep_serving.md).
- Papers: local library in [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
