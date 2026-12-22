# Sinkhorn / BASE balanced assignment

*Study [#12](https://github.com/daharalabs/moe-lab/issues/12). Part of the [technique guide](README.md).*

## The idea in one paragraph

BASE treats routing as an assignment problem: give tokens to experts so that each expert gets the same number and total affinity is as high as possible. Sinkhorn is a cheap approximation: repeatedly rescale the score matrix so every expert's column and every token's row add up to the right totals. Load is even by construction during training, with no auxiliary loss.

## How it works

Take $K=\exp(\text{scores})$ of shape tokens × experts and alternate: divide each row to sum to 1, then each column to sum to $N/E$ (the proposed `router='sinkhorn'`, `sinkhorn_iters=8`). The result is a soft assignment with uniform column sums. Weights come from the raw scores and evaluation uses plain top-$`k`$, so evaluation is causal.

Worked example (verified), 3 tokens, 2 experts, scores $[[2,0],[1.5,0],[1,0.5]]$. Raw top-1 would send all three tokens to expert 0. After 50 Sinkhorn iterations the assignment is $[[0.659,0.341],[0.540,0.460],[0.301,0.699]]$: column sums are $`1.5`$ and $`1.5`$ (balanced), row sums 1. Token 2 is moved to expert 1 although expert 0 scored it higher.

## Why it might help and when it fails

Balance without a loss term and without a tuning knob like $\gamma$. Failure modes: tokens pushed to experts that do not score them highest teach the router a target it cannot reproduce at inference (training and evaluation selection differ); and the iterations cost step time. S-BASE is the version used in the scaling-laws study of routed language models.

## What moe-lab tests

Arms `rt-sinkhorn`, `rt-sinkhorn-s1`, about USD 0.8. Fields `router='sinkhorn'`, `sinkhorn_iters=8`. Metrics: MaxVio, loss, step-time overhead. Study [#12](https://github.com/daharalabs/moe-lab/issues/12).

## How to read the result

Win: MaxVio falls at least 2x on both seeds at a loss within 0.09 of `bal-bias`. Loss: val worse by more than 0.09 on both seeds. Inconclusive: balance improves but step-time overhead offsets it or seeds disagree.

Pass rule (all studies): a loss difference counts only if |Δval| > 0.09 and both seeds agree in sign (seed noise at 30M tokens is 0.03 to 0.09); a mechanism metric (MaxVio, dead experts, GPUs per token, …) counts if it changes at least 2× on both seeds; anything else is reported as *inconclusive*.

## Status

**Results in Part II of the README.** Loss is inconclusive against both baselines (Δval +0.076 / -0.062 against softmax + aux, signs disagree; +0.109 / +0.067 against sign bias, seed 1 under 0.09, and that comparison also changes the score function). The balance does not carry to inference: the training-time selection is non-causal (it sees the whole batch, future tokens included) and is never used when serving, and the deployed plain top-k router has MaxVio 2.291 / 2.117 with 4 / 2 dead experts, against 0.898 / 0.739 and none for softmax + aux. A same-host A/B measured no slowdown from the 8 iterations (ratio 0.858), on random tokens and an untrained router.

## Read further

- BASE Layers [2103.16716](https://arxiv.org/abs/2103.16716) section 2; Unified scaling laws for routed language models [2202.01169](https://arxiv.org/abs/2202.01169) section 2; Exact Quantile Balancing [2609.28053](https://arxiv.org/abs/2609.28053); digest [`02_router_routing_balancing.md`](../../references/hf-moe-blogpost-digest/02_router_routing_balancing.md). Papers: [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
- Papers: local library in [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
