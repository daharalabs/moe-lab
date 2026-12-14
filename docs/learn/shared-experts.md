# Shared experts

*Study [#18](https://github.com/sourav-dhar/moe-lab/issues/18). Part of the [technique guide](README.md). Needs [what an MoE layer is](00-what-is-an-moe-layer.md) and [router scoring](01-router-scoring.md).*

## Intuition

In the kitchen picture, a **shared expert** is the cook who works *every* order: the one who knows the things every dish needs (salt, heat, plating). With him on every plate, the routed specialists no longer each have to re-learn the basics, so they are free to specialise. DeepSeekMoE argues for exactly this.

The open question is the *balance of the plate*. The shared expert is added at weight 1; the routed experts' weights sum to the routed scaling factor $`f`$. So $`f`$ decides how much of the output the always-on cook carries: with $`f=1`$ he carries half, with $`f=2.5`$ under a third.

## Mechanism

1. **Always on.** The shared expert is an ordinary SwiGLU of width `d_shared`; every token goes through it, with no router.
2. **Routed part.** The router picks the top-$`k`$ among the other experts as usual and weights them (renormalised, then times $`f`$).
3. **Add.** $`y=\text{shared}(x)+f\sum_{i\in\mathrm{TopK}}w_iE_i(x)`$ with $`\sum_iw_i=1`$.

<picture><source media="(prefers-color-scheme: dark)" srcset="figures/shared-share-dark.svg"><img src="figures/shared-share-light.svg" alt="With the shared expert at weight 1 and routed weights summing to f, the shared share is 1 over 1 plus f: 28.6 percent at f 2.5 and 50 percent at f 1." width="100%"></picture>

The study replaces one routed slot with a shared expert of the routed width (63 routed experts with top-7, plus one shared expert of width 128, so the active width stays 1,024) at `route_scale` 2.5 and 1. Upcycling also uses a shared expert: `up-shared` ([upcycling](03-upcycling-and-growth.md)).

**Router freedom.** With 32 experts, a shared expert plus top-3 of the other 31 gives $`\binom{31}{3}=4{,}495`$ combinations, against $`\binom{32}{4}=35{,}960`$ for four routed picks: fewer combinations is part of what a shared expert costs. (The handbook digest writes this as "32 choose 3"; the actual value of 32 choose 3 is 4,960, so the 4,495 matches 31 choose 3, the routed pool with one shared expert.)

### When it helps, when it fails

Handbook 3.4: DeepSeekMoE reported gains; Pangu Ultra MoE and Sun et al. found -0.01 to -0.02 from-scratch loss with a shared expert; OLMoE and Li et al. found nothing or slightly worse; Mellum2 added one without lowering routed top-$`k`$ and got no gain but slower inference. So the gain is small, 0 to 0.02, well below this repo's seed noise.

## Math

With the shared output $`S(x)`$ and the routed sum $`R(x)=\sum_{i\in\mathrm{TopK}}w_iE_i(x)`$, $`y=S(x)+fR(x)`$. If both parts are about the same size, the share of the output that is the shared expert is

$$\text{shared share}=\frac{1}{1+f}$$

For $`f=2.5`$ that is $`1/3.5=28.6\%`$; for $`f=1`$ it is exactly 50%. In general the shared-to-routed *norm ratio* of the two branches is the quantity to log ([monitoring item 5](monitoring-metrics.md)).

## Worked example

Take a layer in which the shared expert and all four routed experts compute the *same* function $`F`$ (so any routed weights summing to one give $`F`$ back). The layer output is then $`F+fF=(1+f)F`$, and the shared branch is $`1/(1+f)`$ of the output norm. Run through the repo's `MoE` layer with $`f=2.5`$: the shared norm over the output norm is $`0.2857`$ ($`=1/3.5`$); with $`f=1`$ it is $`0.5000`$ (verified by the test).

## What we measured here

All from `results/full/run_shared-rs*.json` and README Part II ("Shared experts (#18)"), 30M tokens, `bal-bias-seq` recipe as baseline (4.6569 / 4.6852 on the two seeds):

| arm | val seed 0 / seed 1 | Δval | verdict |
|---|---|---|---|
| `shared-rs1` (scale 1) | 4.6334 / 4.5964 | -0.024 / -0.089 | *inconclusive* |
| `shared-rs2.5` (scale 2.5) | 4.6021 / 4.5803 | -0.055 / -0.105 | *inconclusive* |

Both shared variants are lower on both seeds, but not by more than 0.09 on both, so under the pass rule they are inconclusive; a real effect of a few hundredths is possible and cannot be separated from seed noise here. With scale 2.5 the shared expert dominates and MaxVio rises to 1.08 / 0.81 from 0.53 / 0.49: about twice on seed 0 but not on seed 1, so it is not a counted mechanism change. The **pre-registered seed wave** (5 seeds, against `bal-bias-seq`) gives `shared-rs1` -0.033 [-0.072, +0.005] and `shared-rs2.5` -0.034 [-0.074, +0.006]: both *inconclusive* (each interval includes 0 and neither lies inside [-0.05, +0.05]). Seeds 2 to 4 of `shared-rs1` ran on an H200 and the rest on an H100, with no same-seed run on both cards, so a small card effect on loss is not excluded (an H200 offset of about +0.01 would move the `shared-rs1` interval to [-0.079, -0.000]). The shared-to-routed norm ratio has not been measured on a shared-expert run (the one monitored run, `mon-ref`, has none). Results are from [PR #46](https://github.com/sourav-dhar/moe-lab/pull/46); details are in the README.

**How to read the result.** With an expected effect of 0 to 0.02 and a pass rule of 0.09, the likely verdict on loss is *inconclusive*, and it was. The mechanism metric that can pass is the shared share of output (does it match 29% and 50%?) and the shared-to-routed norm ratio changing at least 2x. The pass rule as everywhere: |Δval| above 0.09 on both seeds, otherwise inconclusive.

## Common mistakes

1. **Forgetting that $`f`$ sets the share.** A shared expert at $`f=2.5`$ and at $`f=1`$ are different models.
2. **Counting the shared expert as a routed expert.** It has no router weight; top-$`k`$ is over the *other* experts.
3. **Expecting a loss win from the literature.** Reported gains are 0 to 0.02, below this repo's seed noise.
4. **Reading the shared share from the weights.** Read the output norms; the experts differ in size.
5. **Assuming a shared expert is free.** It adds compute for every token and fewer routed combinations.

## Where it is in the code

`MoECfg.d_shared` (width of the always-on expert, 0 = none) and `MoE.shared` in [`moelab/moe.py`](../../moelab/moe.py) (a `SwiGLU`); `MoE.forward` adds it to the routed sum, and `route_scale` is $`f`$. Arms `shared-rs1`, `shared-rs2.5` (and `-s1`) in [`moelab/arms/sweeps.py`](../../moelab/arms/sweeps.py). The upcycling variant is `up-shared` in [`moelab/experiments.py`](../../moelab/experiments.py). Examples: [`tools/learn_examples.py`](../../tools/learn_examples.py) (`shared_share`), checked by `tests/unit/test_learn_examples.py`.

**Glossary links:** [Shared expert](../GLOSSARY.md#shared-expert) · [Shared upcycling](../GLOSSARY.md#shared-upcycling) · [Shared-to-routed norm ratio](../GLOSSARY.md#shared-to-routed-norm-ratio) · [Normalised top-k and routed scaling factor](../GLOSSARY.md#normalised-top-k-and-routed-scaling-factor) · [Active vs total parameters](../GLOSSARY.md#active-vs-total-parameters) · [Pass rule](../GLOSSARY.md#pass-rule)

## Read further

- DeepSeekMoE [2401.06066](https://arxiv.org/abs/2401.06066); [Hugging Face MoE handbook](https://huggingface.co/spaces/huggingface/moe-blogpost) section 3.4 (shared experts); digest [`03_experts_layout_training.md`](../../references/hf-moe-blogpost-digest/03_experts_layout_training.md). Papers: [`papers/deepseek/INDEX.md`](../../papers/deepseek/INDEX.md).
