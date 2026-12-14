# Router scoring: softmax versus sigmoid

*Primer. Needs [what an MoE layer is](00-what-is-an-moe-layer.md). Parts: Intuition, Mechanism, Math, Worked example, What we measured here, Common mistakes, Where it is in the code.*

## Intuition

The router is a head waiter rating cooks for each order. **Softmax** rating is a *pie*: the experts share 100% of the credit, so raising one cook's slice shrinks everyone else's. **Sigmoid** rating is a *show of hands*: every cook gets an independent score between 0 and 1, so three cooks can all be "very confident" at the same time.

Two consequences follow. The scores become the **mixing weights** of the experts' outputs, so the choice changes how sharply a token commits to its first choice. And the scores are what a **balancing method** pushes on: DeepSeek-V3's bias method is built for sigmoid scores, while the older auxiliary loss was designed around softmax probabilities.

## Mechanism

For one token the router does five things (`MoE.route` in [`moelab/moe.py`](../../moelab/moe.py)):

1. **Logits.** One number per expert, $`\ell=W_rx`$, computed in fp32 by default.
2. **Scores.** Turn logits into scores with softmax or sigmoid.
3. **Selection.** Keep the top $`k`$ scores, optionally after adding a per-expert *bias* (balancing, [page 02](02-load-balancing.md)).
4. **Weights.** Take the kept scores, optionally renormalise them to sum to one (`norm_topk`).
5. **Scale.** Multiply by the routed scaling factor $`\gamma`$ (`route_scale`).

<picture><source media="(prefers-color-scheme: dark)" srcset="figures/score-functions-dark.svg"><img src="figures/score-functions-light.svg" alt="For logits 2, 1, 0 and minus 1 softmax gives scores that sum to one and sigmoid gives independent scores; after keeping the top two and renormalising the weights are 0.731 and 0.269 for softmax and 0.546 and 0.454 for sigmoid." width="100%"></picture>

**Bias for selection only.** DeepSeek-V3 adds a per-expert bias $`b_i`$ when *choosing* experts (top-$`k`$ of $`s_i+b_i`$) but computes the weights from $`s_i`$ alone. The language-modelling gradient never sees the bias.

**Why renormalise, and why a scaling factor.** Renormalising makes the weights sum to one, which is what makes copy-upcycling exact and keeps the layer's output size independent of the scores. It has a cost: with $`k=1`$ the weight is always exactly 1 and the router gets no gradient from the language loss ([upcycling](03-upcycling-and-growth.md), "Why a renormalised top-1 router cannot learn"). If $`k`$ experts of similar size and uncorrelated outputs are averaged with weights $`1/k`$, the result is $`1/\sqrt k`$ as large as one expert's output; $`\gamma`$ restores the size. Practice varies from 1.0 to 3.0 and there is no settled value (handbook digest 02); upcycling uses $`\gamma=k`$ for an exact slice.

### When it helps, when it fails

Softmax is the classic choice and pairs with auxiliary losses and the z-loss. Sigmoid with a bias gives a balancer that never touches the loss. They interact badly in one measured case: the z-loss, designed for softmax, broke a sigmoid-plus-bias router (below).

## Math

With logits $`\ell\in\mathbb{R}^E`$:

$$\text{softmax: } s_i=\frac{e^{\ell_i}}{\sum_{j=1}^{E}e^{\ell_j}}\qquad\qquad \text{sigmoid: } s_i=\frac{1}{1+e^{-\ell_i}}$$

Softmax scores sum to 1 over all $`E`$ experts; sigmoid scores each lie in $`(0,1)`$ and sum to anything up to $`E`$. Let $`T`$ be the chosen set. Selection and weights are

$$T=\operatorname{TopK}_i\,(s_i+b_i),\qquad w_i=\gamma\,\frac{s_i}{\sum_{j\in T}s_j}\quad(\texttt{norm\_topk}),\qquad w_i=\gamma\,s_i\quad(\text{raw gate})$$

where $`b_i`$ is the selection bias (zero unless the bias balancer is on). The variance argument for $`\gamma`$: with weights $`1/k`$ and independent unit-size outputs the output's standard deviation is $`\sqrt{k\cdot k^{-2}}=1/\sqrt k`$, so $`\gamma\approx\sqrt k`$ restores it ($`\sqrt8=2.83`$, the value of the arm `rn-scale-2p83`).

## Worked example

Logits $`[2,1,0,-1]`$, $`k=2`$ (the figure above; verified by the test).

| | scores | top-2 raw | renormalised |
|---|---|---|---|
| softmax | 0.644, 0.237, 0.087, 0.032 | 0.644, 0.237 | 0.731, 0.269 |
| sigmoid | 0.881, 0.731, 0.500, 0.269 | 0.881, 0.731 | 0.546, 0.454 |

The same logits give a sharper split under softmax (0.73 / 0.27) than under sigmoid (0.55 / 0.45).

**Bias for selection.** Sigmoid scores of the logits above, $`k=2`$. Without bias the chosen pair is experts 0 and 1, with renormalised weights 0.546 and 0.454. Add $`b=0.5`$ to expert 2: its selection score becomes $`0.5+0.5=1.0`$, which beats expert 1 ($`0.731`$), so the chosen pair becomes experts 2 and 0, and the weights are computed from the unbiased scores: $`0.362`$ and $`0.638`$. The bias changed *who* is chosen; the weights still come from $`s`$.

**Scale.** Eight uncorrelated outputs averaged at weight $`1/8`$ have standard deviation $`0.3536`$ of one output: $`1/\sqrt8`$.

## What we measured here

All from `results/full/run_*.json`, 30M tokens, seed 0 unless stated; the pass rule applies (|Δval| above 0.09 on both seeds; mechanism changes 2x on both seeds).

- **Softmax against sigmoid with the same recipe** (bias balancing and sequence loss 1e-4): 4.6623 (`bal-bias-softmax`) against 4.6569 (`bal-bias-seq`), a gap of +0.0054. One seed, below 0.09: *inconclusive*.
- **Without balancing:** 4.6670 (softmax, `bal-none`) against 4.6540 (sigmoid, `bal-none-sigmoid`), and 246 against 112 dead experts on average over the last 10% of training. The loss gap is *inconclusive*; the dead-expert ratio is 2.2x on one seed, so it is reported, not counted.
- **z-loss on a sigmoid router with the bias method** (`bal-zloss`, 4.9426) against `bal-bias-seq` (4.6569): +0.286, one seed (above 0.09, but one seed is not a verdict). The mechanism was visible in the logs: the z-loss pushed every logit strongly negative (z from 17 to 0.2), the scores shrank to about 0.02, and the bias, not the router, chose the experts (README section 3).
- **Softmax with z-loss against sign bias** (the two-seed shootout, README Part II): +0.186 and +0.174, both above 0.09 and the same sign: *loses*.
- **Router in bf16** (`bal-bf16-router`): 4.6248 against 4.6569 (-0.032): *inconclusive*, no divergence at this scale. More router-numerics arms are *not run yet*: see [router numerics](router-numerics.md).
- **Quoted, not re-derived:** a handbook-cited ablation (Krajewski et al.) reports validation loss 2.183 with renormalised top-k against 2.219 without; this repo's `rn-nonorm` arm that tests the same switch is not run yet.

## Common mistakes

1. **Comparing softmax and sigmoid at different recipes.** `bal-bias` has no sequence loss and `bal-bias-seq` has; match the recipe before reading a gap (the 0.0054 above uses the matched pair).
2. **Adding a softmax-era loss to a sigmoid router.** The z-loss broke it here (+0.286, one seed; the whole softmax + aux + z-loss recipe lost in the two-seed shootout).
3. **Reading the bias as part of the output.** It only changes selection; the weights come from the unbiased scores.
4. **Renormalising top-1 and expecting the router to learn.** The weight is always 1 ([upcycling](03-upcycling-and-growth.md)).
5. **Choosing $`\gamma`$ without a reason.** It should restore an output size; there is no universal value.

## Where it is in the code

`MoECfg` fields `score` (`softmax` | `sigmoid`), `norm_topk`, `route_scale`, `router_fp32`, in [`moelab/moe.py`](../../moelab/moe.py); `MoE._router_scores` computes logits and scores, `MoE.route` selects (adding `bias`) and weights. The arms are `bal-bias-seq`, `bal-bias-softmax`, `bal-none`, `bal-none-sigmoid`, `bal-zloss`, `bal-bf16-router` in [`moelab/experiments.py`](../../moelab/experiments.py). Examples: [`tools/learn_examples.py`](../../tools/learn_examples.py) (`router_scores`, `bias_selection`, `scale_variance`), checked by `tests/unit/test_learn_examples.py`; the repo's own router test is in `tests/test_moe.py`.

**Glossary links:** [Softmax vs sigmoid scoring](../GLOSSARY.md#softmax-vs-sigmoid-scoring) · [Normalised top-k and routed scaling factor](../GLOSSARY.md#normalised-top-k-and-routed-scaling-factor) · [Top-k](../GLOSSARY.md#top-k) · [Aux-loss-free bias balancing](../GLOSSARY.md#aux-loss-free-bias-balancing) · [z-loss](../GLOSSARY.md#z-loss) · [Router precision and flip rate](../GLOSSARY.md#router-precision-and-flip-rate) · [Raw vs renormalised gates](../GLOSSARY.md#raw-vs-renormalised-gates)

## Read further

- Switch Transformers [2101.03961](https://arxiv.org/abs/2101.03961); DeepSeek-V3 [2412.19437](https://arxiv.org/abs/2412.19437) (sigmoid scores, bias, scaling factor); ST-MoE [2202.08906](https://arxiv.org/abs/2202.08906) (z-loss).
- Handbook section 3.1 "Router scoring" (digest [`02_router_routing_balancing.md`](../../references/hf-moe-blogpost-digest/02_router_routing_balancing.md)). Papers: [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
