# Shared experts

*Study [#18](https://github.com/sourav-dhar/moe-lab/issues/18). Part of the [technique guide](README.md).*

## The idea in one paragraph

DeepSeekMoE gives every token one shared expert in addition to the routed ones, so common knowledge lives in the shared expert and the routed experts are free to specialise. The open question is the balance: the shared expert is added at weight 1, while the routed experts' weights sum to the routed scaling factor $f$, so $f$ decides how much of the output the shared expert carries.

## How it works

Shared share $=1/(1+f)$. Worked example (verified): $f=2.5$ gives 28.6% (about 29%); $f=1$ gives exactly 50%. The study replaces one routed slot with a shared expert of the routed width at `route_scale` 2.5 and 1.

Router freedom: with 32 experts, a shared expert plus top-3 of the other 31 gives $\binom{31}{3}=4{,}495$ combinations, against $\binom{32}{4}=35{,}960$ for four routed picks. (The handbook digest writes this as "32 choose 3"; the actual value for 32 choose 3 is 4,960, so the 4,495 matches 31 choose 3, the routed pool with one shared expert.)

## Why it might help and when it fails

Handbook 3.4: DeepSeekMoE reported gains; Pangu Ultra MoE and Sun et al. found −0.01 to −0.02 from-scratch loss with a shared expert; OLMoE and Li et al. found nothing or slightly worse; Mellum2 added one without lowering routed top-k and got no gain but slower inference. So the gain is small, 0 to 0.02, well below this repo's seed noise.

## What moe-lab tests

Six arms × 2 seeds, about USD 5, config only. A test checks the shared weight share against the prediction on synthetic scores. New metric: shared/routed output norm ratio. Study [#18](https://github.com/sourav-dhar/moe-lab/issues/18).

## How to read the result

With an expected effect of 0 to 0.02 and a pass rule of 0.09, the likely verdict is *inconclusive* on loss. The mechanism metric that can pass is the shared share of output (does it match 29% and 50%?) and the shared/routed norm ratio changing at least 2x.

Pass rule (all studies): a loss difference counts only if |Δval| > 0.09 and both seeds agree in sign (seed noise at 30M tokens is 0.03 to 0.09); a mechanism metric (MaxVio, dead experts, GPUs per token, …) counts if it changes at least 2× on both seeds; anything else is reported as *inconclusive*.

## Status

**Results in [PR #46](https://github.com/sourav-dhar/moe-lab/pull/46)** (open, not merged). Inconclusive: lower val on both seeds but below the 0.09 threshold on at least one. Seed wave (pre-registered, 5 seeds, second stage of the wave): `shared-rs1` against `bal-bias-seq` is -0.033 [-0.072, +0.005] and `shared-rs2.5` is -0.034 [-0.074, +0.006]; both are inconclusive under the pre-registered rule (each interval includes 0 and neither lies inside [-0.05, +0.05]). Seeds 2 to 4 of `shared-rs1` ran on an H200, the rest on an H100 80GB; no same-seed run exists on both cards, so a small card effect on loss is not excluded (an H200 offset of about +0.01 would move the `shared-rs1` interval to [-0.079, -0.000], an 'effect' by 0.0001; `shared-rs2.5`, all H100, stays inconclusive). The shared/routed norm ratio was not measured on a shared-expert run (the one monitored run, `mon-ref`, has none). Details are in the PR's results comment.

## Read further

- DeepSeekMoE [2401.06066](https://arxiv.org/abs/2401.06066); [Hugging Face MoE handbook](https://huggingface.co/spaces/huggingface/moe-blogpost) section 3.4 (shared experts); digest [`03_experts_layout_training.md`](../../references/hf-moe-blogpost-digest/03_experts_layout_training.md). Papers: [`papers/deepseek/INDEX.md`](../../papers/deepseek/INDEX.md).
- Papers: local library in [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
