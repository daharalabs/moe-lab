# Global-batch load balancing

*Study [#8](https://github.com/sourav-dhar/moe-lab/issues/8). Part of the [technique guide](README.md).*

## The idea in one paragraph

The Switch balance loss counts how many tokens each expert gets in the current micro-batch. If one micro-batch is all code, the loss forces code tokens to spread over every expert, which blocks an expert from specialising in code. Global-batch balancing counts the load over a longer window (many micro-batches) while still taking the router probabilities from the current batch, so the loss asks for balance on average instead of in every small slice. The hope (Qwen) is the same balance with more specialised experts.

## How it works

With $f_i$ the share of assignments expert $i$ receives and $P_i$ its mean router probability, the Switch loss is $L=\alpha E\sum_i f_iP_i$. The proposed field `MoECfg.aux_window` sums the load counts over the last $W$ steps for $f_i$ (no gradient through them); $P_i$ stays on the current batch, so gradients flow only through $P$. $W=1$ is today's behaviour.

Three things to know when reading the arms (they follow from the code in `MoE._windowed_loss`). First, `aux_scope` is ignored when `aux_window` is above 1: the window replaces the grouped counting. Second, the window runs over the last $W$ forward passes, which can belong to earlier optimiser steps, so it only approximates the Qwen paper's global batch, which accumulates the counts of the micro-batches of one step; the older passes were routed by older weights. Third, the history buffer is not saved in checkpoints, so a resumed run starts with an empty history and its first $W-1$ passes use a shortened window (the first pass counts the load of one pass only, like $W=1$). The load fractions are formed in float32 even when the router runs in bf16, because bf16 cannot hold a count above 256 exactly; for the default fp32 router nothing changed, and the committed `bal-gb-*` runs used that router.

Worked example (verified with Python), $E=4$, top-1: micro-batch A sends every token to expert 0 with mean probabilities $P=[0.7,0.1,0.1,0.1]$; micro-batch B sends every token to expert 1 with $P=[0.1,0.7,0.1,0.1]$. Counted per micro-batch, each has $f$ one-hot and $E\sum f_iP_i=2.8$, the collapse value. Counted over both micro-batches, $f=[0.5,0.5,0,0]$ and the loss is $`1.6`$ for each batch: the domain split is penalised far less because over the pair the load is half-balanced. Specialising per batch is no longer punished as collapse.

## Why it might help and when it fails

The Qwen paper reports that global-batch balance gives domain-level specialisation and lower perplexity (cited in issue #8; handbook 3.3 quotes a 43B model with a step about 6% slower, mostly from uneven load). It fails when the window is so wide that the loss reacts too late to a real collapse, and it adds a history buffer that must not update at evaluation. This repo already measured the opposite direction: counting per sequence gave the most uniform use inside each sequence (entropy 0.993 against 0.984 for the whole batch) at +0.089 loss, at the edge of the noise.

## What moe-lab tests

Arms `bal-gb-w8` and `bal-gb-w64` (W = 8 and 64) × seeds 0 and 1, softmax with aux α = 1e-3, 30M tokens, 4 runs, about USD 1.6. Config field `aux_window` (1 = current behaviour). Study [#8](https://github.com/sourav-dhar/moe-lab/issues/8).

## How to read the result

Win: within-sequence expert entropy drops and token-class mutual information rises with $W$, and loss is not worse by more than 0.09. Loss: val worse than `bal-aux-1e-3` by more than 0.09 on both seeds. Inconclusive: entropy moves less than 2x, or the seeds disagree.

Pass rule (all studies): a loss difference counts only if |Δval| > 0.09 and both seeds agree in sign (seed noise at 30M tokens is 0.03 to 0.09); a mechanism metric (MaxVio, dead experts, GPUs per token, …) counts if it changes at least 2× on both seeds; anything else is reported as *inconclusive*.

## Status

**Results in [PR #44](https://github.com/sourav-dhar/moe-lab/pull/44)** (open, not merged). Inconclusive on loss and on both mechanism metrics (no loss gap above 0.09, seeds disagree in sign, neither metric moves 2x). Details are in the PR's results comment.

## Read further

- Demons in the Detail [2501.11873](https://arxiv.org/abs/2501.11873) section 3; Switch Transformers [2101.03961](https://arxiv.org/abs/2101.03961); [Hugging Face MoE handbook](https://huggingface.co/spaces/huggingface/moe-blogpost) section 3.3 (scope); digest [`02_router_routing_balancing.md`](../../references/hf-moe-blogpost-digest/02_router_routing_balancing.md). Papers: [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
- Papers: local library in [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
