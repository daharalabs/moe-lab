# Group / node-limited routing

*Study [#9](https://github.com/daharalabs/moe-lab/issues/9). Part of the [technique guide](README.md).*

## The idea in one paragraph

Fine-grained MoEs send every token to many experts, and with experts spread over many GPUs one token's copies can land on most of them. Group-limited routing divides the experts into groups (one per device or node) and lets a token pick experts from only the best few groups. The number of devices a token reaches is capped by construction (bytes fall only with a per-node dispatcher, see the caveat below); the price is that the token cannot always use its overall best experts.

## How it works

DeepSeek-V3: score each group by the sum of the token's top-2 expert scores in it (including the balance bias), keep the best `topk_group` groups, mask the rest, then take top-$`k`$ among what is left. Fields: `n_group`, `topk_group` (0 = off); the constraint is $E \bmod n\_group=0$ and $k\le topk\_group\cdot E/n\_group$.

Worked example (verified), 8 experts, 2 groups of 4, keep 1 group, $k=3$. Scores $[0.9,0.1,0.2,0.1\;|\;0.8,0.7,0.6,0.1]$. Group scores (top-2 sums): $`1.1`$ and $`1.5`$, so group 2 wins. Top-3 inside it: experts 4, 5, 6. Unrestricted routing would have picked experts 0, 4, 5: expert 0 (score 0.9) is dropped to stay inside one group.

## Why it might help and when it fails

It caps the devices a token reaches. The handbook (3.7.G) adds a crucial caveat: with a dispatcher that sends one copy per expert, the cap only relocates copies and saves no bytes; a per-node dispatcher (DeepEP, DeepSeek's expert-parallel communication library) sends one copy per node, and then capping nodes caps bytes. DeepSeek V4 dropped the limit, while GLM, Kimi and others allow any expert. One 13B study found only a slightly higher loss with the limit (no number given).

## What moe-lab tests

Arms `rt-group-g8-m1`, `-m2`, `-m4` (8 groups, keep 1, 2, 4) × seeds 0 and 1, sigmoid + bias, 6 runs, about USD 2.5. Fields `n_group`, `topk_group`. Mechanism metric: GPUs per token and modelled all-to-all bytes from `ep_sim`. Study [#9](https://github.com/daharalabs/moe-lab/issues/9); reused by the real-EP benchmark [#25](https://github.com/daharalabs/moe-lab/issues/25).

## How to read the result

Win: GPUs per token falls at least 2x on both seeds with loss within noise. Loss: val worse by more than 0.09 on both seeds. Inconclusive: bytes fall but only under a dispatcher that sends one copy per expert (the simulation reports both).

Pass rule (all studies): a loss difference counts only if |Δval| > 0.09 and both seeds agree in sign (seed noise at 30M tokens is 0.03 to 0.09); a mechanism metric (MaxVio, dead experts, GPUs per token, …) counts if it changes at least 2× on both seeds; anything else is reported as *inconclusive*.

## Status

**Results in [PR #37](https://github.com/daharalabs/moe-lab/pull/37)** (open, not merged). m=1 and m=2 cost clearly more loss (+0.42/+0.38 and +0.24/+0.22) for 5.4x and 2.7x fewer GPUs per token; m=4 is inconclusive. Seed wave (pre-registered, 5 seeds): m=4 is +0.036 [-0.005, +0.076] against bal-bias, still inconclusive. Details are in the PR's results comment.

## Read further

- DeepSeek-V2 [2405.04434](https://arxiv.org/abs/2405.04434) 2.2.3; DeepSeek-V3 [2412.19437](https://arxiv.org/abs/2412.19437) 2.1.2 (see [`papers/deepseek/INDEX.md`](../../papers/deepseek/INDEX.md)); [Hugging Face MoE handbook](https://huggingface.co/spaces/huggingface/moe-blogpost) section 3.7.G; digest [`04_systems_ep_serving.md`](../../references/hf-moe-blogpost-digest/04_systems_ep_serving.md).
- Papers: local library in [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
