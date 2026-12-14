# moe-lab technique guide

One page per technique or study, written for a reader who has not met it before. The pages marked **★** below follow one layered layout: **Intuition** (an analogy in plain words), **Mechanism** (what happens, step by step, with a figure), **Math** (every symbol defined), **Worked example** (tiny real tensors, recomputed by a test), **What we measured here** (cite the results files, with the verdict words of the two-seed rule, and say *not run yet* where true), **Common mistakes**, **Where it is in the code** (function names), then a **Glossary links** line. The other pages still use the earlier eight-part layout (the idea in one paragraph, how it works, why it might help and when it fails, what moe-lab tests, how to read the result, status, read further) and are being moved over. The index tracks issue [#4](https://github.com/sourav-dhar/moe-lab/issues/4).

Every worked example is computed by [`tools/learn_examples.py`](../../tools/learn_examples.py) from the repository's own code and checked by `tests/unit/test_learn_examples.py`, which also fails if a page quotes a number that is not in the code or the results files. The figures in [`figures/`](figures/) (a light and a dark SVG each) are written by [`tools/make_learn_figures.py`](../../tools/make_learn_figures.py) and checked by `tests/unit/test_learn_figures.py` (text inside its box and the viewBox, no overlapping labels, a minimum size).

## Suggested reading order

1. The four primers, in order: [what an MoE layer is](00-what-is-an-moe-layer.md), [router scoring](01-router-scoring.md), [load balancing](02-load-balancing.md), [upcycling and growth](03-upcycling-and-growth.md). The main README assumes them.
2. Routing and balancing, starting with the loss you already know and then changing its scope: [global-batch balancing](global-batch-balancing.md), [group-limited routing](group-limited-routing.md), then the three ways to balance by construction ([hash](hash-routing.md), [expert choice](expert-choice.md), [Sinkhorn / BASE](sinkhorn-base.md)), then [differentiable routing](soft-moe-and-remoe.md), the [balancer shootout](balancer-shootout.md) and [router numerics](router-numerics.md).
3. What the experts and blocks look like: [granularity](expert-granularity.md), [shared experts](shared-experts.md), [dense-first layers](dense-first-layers.md), [deletion and masking](deletion-tuning-and-masking.md).
4. Beyond the layer: [Mixture-of-Depths](mixture-of-depths.md), [StableMoE and MTP](stablemoe-and-mtp.md), [Muon](muon.md), [monitoring](monitoring-metrics.md).
5. Systems: [expert parallelism](expert-parallelism.md) first, then [dispatch backends](dispatch-backends.md), [FP8 / FP4](fp8-fp4-experts.md), [serving studies](serving-studies.md) and [public-MoE analyses](public-moe-analyses.md).

## The pass rule

A loss difference counts only if |Δval| > 0.09 and both seeds agree in sign (seed noise at 30M tokens is 0.03 to 0.09); a mechanism metric (MaxVio, dead experts, GPUs per token, …) counts if it changes at least 2× on both seeds; anything else is reported as *inconclusive*.

The rule is stated once here and repeated on every page. Status lines say *not run yet* (nothing built or run; the open issue is linked, and *help wanted* marks ones open to outside contributors), *implemented, not run yet PR #n* (code and tests are merged, no training run has been made, so no result is stated), *in review PR #n* (a PR with code and tests exists) or *results in PR #n* once the study has run, with the one-line verdict from that PR's own results comment.

## Pages

### Primers

| Page | In one line | Issue |
|---|---|---|
| [What is an MoE layer?](00-what-is-an-moe-layer.md) ★ | Many small feed-forward experts and a router that picks a few per token. | – |
| [Router scoring: softmax vs sigmoid](01-router-scoring.md) ★ | Softmax makes experts compete; sigmoid scores each independently, which suits bias balancing. | [#21](https://github.com/sourav-dhar/moe-lab/issues/21) |
| [Load balancing: aux loss vs bias](02-load-balancing.md) ★ | Penalise uneven load in the loss, or nudge a per-expert bias after each step. | [#20](https://github.com/sourav-dhar/moe-lab/issues/20) |
| [Upcycling and growth](03-upcycling-and-growth.md) ★ | Turn a trained dense FFN into experts, or clone experts to grow, and keep training. | – |

### Routing and balancing

| Page | In one line | Issue |
|---|---|---|
| [Global-batch load balancing](global-batch-balancing.md) | Count expert load over many micro-batches instead of one, so balance is enforced on the average and experts may specialise. | [#8](https://github.com/sourav-dhar/moe-lab/issues/8) |
| [Group / node-limited routing](group-limited-routing.md) | Restrict each token to experts in at most M groups (nodes), capping how many devices it reaches (bytes fall only with a per-node dispatcher). | [#9](https://github.com/sourav-dhar/moe-lab/issues/9) |
| [Hash routing](hash-routing.md) | Pick each token's experts from a fixed table indexed by token id; nothing is learned. | [#10](https://github.com/sourav-dhar/moe-lab/issues/10) |
| [Expert-choice routing](expert-choice.md) ★ | Invert the choice: each expert picks its top-c tokens, so load is perfectly even by construction. | [#11](https://github.com/sourav-dhar/moe-lab/issues/11) |
| [Sinkhorn / BASE balanced assignment](sinkhorn-base.md) | Solve routing as a balanced assignment so every expert gets an equal share, then use plain top-k at inference. | [#12](https://github.com/sourav-dhar/moe-lab/issues/12) |
| [Soft MoE and ReMoE](soft-moe-and-remoe.md) ★ | Make routing differentiable: Soft MoE mixes all tokens into slots (and leaks the future); ReMoE uses ReLU gates and stays causal. | [#15](https://github.com/sourav-dhar/moe-lab/issues/15) |
| [Balancer shootout](balancer-shootout.md) | Quantile, linear and sign bias, sigmoid+aux and softmax+z-loss against a forced-even speed ceiling. | [#20](https://github.com/sourav-dhar/moe-lab/issues/20) |
| [Router numerics](router-numerics.md) ★ | Renormalisation, routed scale, soft-capping and bf16 versus fp32 routers: small details that can move loss. | [#21](https://github.com/sourav-dhar/moe-lab/issues/21) |

### Depth and training

| Page | In one line | Issue |
|---|---|---|
| [Mixture-of-Depths](mixture-of-depths.md) ★ | Let only a fraction of tokens go through each block; the rest skip it on the residual path. | [#14](https://github.com/sourav-dhar/moe-lab/issues/14) |
| [StableMoE and multi-token prediction](stablemoe-and-mtp.md) ★ | Freeze the router after a while so routing stops churning; add a head that predicts a further token. | [#16](https://github.com/sourav-dhar/moe-lab/issues/16) |
| [Muon optimizer](muon.md) ★ | Orthogonalise each weight-matrix update so every step has the same size in every direction. | [#22](https://github.com/sourav-dhar/moe-lab/issues/22) |
| [Monitoring metrics](monitoring-metrics.md) ★ | Fourteen cheap signals from the handbook that say whether routing is healthy. | [#23](https://github.com/sourav-dhar/moe-lab/issues/23) |

### Experts and structure

| Page | In one line | Issue |
|---|---|---|
| [Deletion tuning and masking on MoE](deletion-tuning-and-masking.md) | Compare removing whole experts, zeroing weights inside experts, and merging experts at the same parameter budget. | [#13](https://github.com/sourav-dhar/moe-lab/issues/13) |
| [Expert granularity](expert-granularity.md) | Hold total and active FFN width fixed and vary how many experts it is cut into: 8×1024 down to 256×32. | [#17](https://github.com/sourav-dhar/moe-lab/issues/17) |
| [Shared experts](shared-experts.md) ★ | One expert that always runs: how much of the layer's output should it carry? | [#18](https://github.com/sourav-dhar/moe-lab/issues/18) |
| [Dense-first layers and layer placement](dense-first-layers.md) | Should the first layers be ordinary dense FFNs, and where should MoE layers go? | [#19](https://github.com/sourav-dhar/moe-lab/issues/19) |

### Systems and serving

| Page | In one line | Issue |
|---|---|---|
| [Expert parallelism](expert-parallelism.md) | Shard the experts over GPUs and move tokens with an all-to-all; then balance, place, overlap and cap. | [#24](https://github.com/sourav-dhar/moe-lab/issues/24), [#25](https://github.com/sourav-dhar/moe-lab/issues/25), [#26](https://github.com/sourav-dhar/moe-lab/issues/26) |
| [Serving studies](serving-studies.md) | Evaluate trained checkpoints with fewer experts per token, 4-bit experts, and routing replay. | [#27](https://github.com/sourav-dhar/moe-lab/issues/27) |
| [Dispatch backends and capacity](dispatch-backends.md) | How tokens are grouped for the experts: loop, padded bmm or grouped GEMM, and what capacity padding costs. | [#28](https://github.com/sourav-dhar/moe-lab/issues/28) |
| [FP8 / FP4 expert matmuls](fp8-fp4-experts.md) | Run the expert multiplies in 8-bit or 4-bit floating point with block scales; keep router, norms and attention in bf16. | [#29](https://github.com/sourav-dhar/moe-lab/issues/29) |
| [Public-MoE analyses](public-moe-analyses.md) | Run this repo's analyses on released MoEs to see whether what we find at 20M active holds at scale. | [#30](https://github.com/sourav-dhar/moe-lab/issues/30) |

## Sources and honesty

Numbers on these pages are one of three kinds: computed here with Python (marked *verified*), taken from this repo's results (README), or quoted from the Hugging Face MoE handbook digests in [`references/hf-moe-blogpost-digest/`](../../references/hf-moe-blogpost-digest/) or the papers in [`papers/`](../../papers/moe/INDEX.md). Quoted numbers are not re-derived; where a figure could not be checked the page says so. The handbook is the [Hugging Face MoE blog post](https://huggingface.co/spaces/huggingface/moe-blogpost).
