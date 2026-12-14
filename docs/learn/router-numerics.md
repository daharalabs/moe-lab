# Router numerics

*Study [#21](https://github.com/sourav-dhar/moe-lab/issues/21). Part of the [technique guide](README.md). Needs [router scoring](01-router-scoring.md).*

## Intuition

The router is a tiny matrix, but it makes a discrete decision that everything downstream depends on, so its *numerical details* are big levers. Four of them are tested here.

- **Renormalise or not.** Do the kept scores get rescaled to sum to one? (Output size and router gradient depend on it.)
- **The routed scale.** How loud is the sum of the chosen experts?
- **Soft-capping.** A loudspeaker limiter: very large logits are squashed so they cannot dominate, small ones pass almost unchanged.
- **Precision.** In bf16 two nearly equal scores can round to the same number, and the router can no longer tell them apart; in fp32 it can. The share of tokens whose chosen experts differ between the two is the *flip rate*.

## Mechanism

The router options apply in a fixed order, each in the router's own precision, before the score function:

1. **Input normalisation** (`router_in_norm`): the router sees $`x/\mathrm{rms}(x)`$; the experts still read $`x`$.
2. **Matmul:** logits $`\ell=W_rx`$.
3. **Logit normalisation** (`logit_norm`): each token's logits are standardised over the experts.
4. **Soft-cap** (`router_softcap`): $`\ell\leftarrow c\tanh(\ell/c)`$.
5. **Score** (softmax or sigmoid), top-$`k`$, optional renormalisation, scale $`\gamma`$.

<picture><source media="(prefers-color-scheme: dark)" srcset="figures/softcap-curve-dark.svg"><img src="figures/softcap-curve-light.svg" alt="The curve c times tanh of l over c for c equal to 30 follows the identity for small logits and flattens towards 30: 5 becomes 4.954, 30 becomes 22.848, 100 becomes 29.924." width="100%"></picture>

With the defaults (`router_softcap=0`, `router_in_norm=False`, `logit_norm=0`) the routing code path and its numbers are bit-identical to before (tested). The options are rejected for `router='hash'` (no logits) and ignored by the forced-even control.

### When it helps, when it fails

The handbook quotes validation loss 2.183 with renormalised top-$`k`$ against 2.219 without (Krajewski et al., granularity 8); Switch Transformer reported bf16 routers diverging, with fp32 at bf16 speed; Skywork's gating-logit normalisation fixes a flat gate. In this repo a bf16 router did not diverge (4.6248 against 4.6569, inside the noise) and router init at the usual scale did not hurt: the large-model instability may simply not appear at 30M tokens.

## Math

**Soft-cap** (Grok style): $`\ell\leftarrow c\tanh(\ell/c)`$. It is odd and bounded in $`(-c,c)`$, its slope at 0 is 1, and its slope shrinks to 0 for $`|\ell|\gg c`$, so a huge logit stops gaining ground. With $`c=30`$ the logits 5, 30 and 100 become 4.954, 22.848 and 29.924.

**Logit normalisation:** $`\ell_i\leftarrow\kappa\,(\ell_i-\bar\ell)/\sqrt{\operatorname{var}(\ell)+\epsilon}`$ with $`\kappa=`$ `logit_norm`.

**Renormalisation:** $`w_i=s_i/\sum_{j\in\mathrm{TopK}}s_j`$ (see [router scoring](01-router-scoring.md)).

**bf16 resolution.** bf16 keeps 8 significant bits. For numbers in $`[2,4)`$ the spacing is $`2^{-6}=0.015625`$, so two logits closer than about half of that can round to the same value. The **flip rate** is the share of tokens whose expert *set* differs between a bf16 and an fp32 router on the same input and weights.

## Worked example

**Soft-cap.** $`c=30`$: logits 5, 30, 100 become 4.954, 22.848, 29.924 (computed by the repo's `MoE._shape_logits`): large logits are bounded by 30 without changing small ones much (5 loses 0.9%).

**bf16 rounding.** The logits 3.1415 and 3.1416 both round to 3.140625 in bf16 (verified with torch), so a bf16 router cannot rank them; fp32 distinguishes them. A constructed test (`tests/unit/test_router_numerics.py`) builds an example where a bf16 router flips the winner of two near-tied experts on about half the tokens while the fp32 router, checked against a float64 reference, never flips.

## What we measured here

**Not run yet ([open issue #21](https://github.com/sourav-dhar/moe-lab/issues/21)).** The options, arms and tests are in the repository; no result exists for the eight arms below. This page is the pre-registration of what will be tested. To be updated with the results PR. The existing runs that bear on it: bf16 router 4.6248 (`bal-bf16-router`) against 4.6569 (`bal-bias-seq`), -0.032, one seed, below 0.09: *inconclusive*; router init at 0.02 (`bal-init-big`) 4.6004, -0.056, same reading.

Eight arms, each changing one option of the baseline recipe `bal-bias` (sigmoid scores, sign-update bias balancing, no auxiliary loss, fp32 router, renormalised top-8, `route_scale` 1), two seeds each, so 16 new runs. The baseline's two seeds (`bal-bias`, `bal-bias-s1`) already have results and are not repeated. Wave `router-numerics`, defined in `moelab/arms/router_numerics.py`.

| Arm | Option | What it asks |
|---|---|---|
| `rn-nonorm` | `norm_topk=False` | Keep the raw sigmoid scores instead of renormalising the kept top-8 to sum 1. |
| `rn-scale-0p5`, `rn-scale-2p83`, `rn-scale-8` | `route_scale` 0.5, 2.83, 8 | Routed scale below 1, near $`\sqrt k`$ (here $`\sqrt8=2.83`$) and at $`k`$. |
| `rn-softcap-3` | `router_softcap=3` | Logits become $`3\tanh(\ell/3)`$. It binds only if the top-$`k`$ logits exceed about 2, so it may come out as a null; Grok's 30 bites far later. |
| `rn-innorm` | `router_in_norm=True` | The router sees $`x/\mathrm{rms}(x)`$; the experts still read $`x`$. Parameter-free (Gemma's learned scale is not included). |
| `rn-lognorm` | `logit_norm=1.0` | Each token's logits are standardised over the 64 experts (Skywork-style). The factor 1.0 is our choice, not a published value. |
| `rn-bf16` | `router_fp32=False` | The router matmul and score run in bf16. |

Tests (`tests/unit/test_router_numerics.py`) cover: soft-cap bounds and gradient, renormalised weights summing to `route_scale`, input-scale invariance of the normalised router, standardised logits, composition order, and the constructed flip example. The fp32-versus-bf16 flip rate as a logged training-time probe is part of the monitoring work ([#23](https://github.com/sourav-dhar/moe-lab/issues/23)), not of this study's code.

Cost: 16 runs at the logged mean of about \$0.34 per 30M-token H100 run is about \$5.4; the repo's cost guard estimates \$5.55 for the wave.

**How to read the result.** Loss: a difference above 0.09 on both seeds. The handbook's 0.036 renormalisation gap is below this pass rule, so expect *inconclusive* unless the effect is larger here. Mechanism: flip rate changing at least 2x on both seeds counts. The pass rule applies as everywhere (|Δval| above 0.09 on both seeds; otherwise *inconclusive*).

## Common mistakes

1. **Soft-capping with a small $`c`$ and expecting a no-op.** With $`c=3`$ logits above about 2 are already compressed; Grok's 30 is far looser.
2. **Calling a bf16 router "fine" from loss alone.** The loss can hide a high flip rate; look at the flip rate.
3. **Changing $`\gamma`$ without renormalisation in mind.** Raw gates and renormalised gates have different output scales.
4. **Combining options with `router='hash'`.** Hash has no logits; the options are rejected.
5. **Reading a null as "no effect".** At 30M tokens the effects of small numerical details can sit below the seed noise (0.03 to 0.09).

## Where it is in the code

[`moelab/moe.py`](../../moelab/moe.py): `MoECfg` fields `router_softcap`, `logit_norm`, `router_in_norm`, `router_fp32`, `norm_topk`, `route_scale`; `MoE._router_input` (input norm), `MoE._shape_logits` (logit norm then soft-cap), `MoE._router_scores` (precision), `MoE.route`. Arms in [`moelab/arms/router_numerics.py`](../../moelab/arms/router_numerics.py). Examples: [`tools/learn_examples.py`](../../tools/learn_examples.py) (`soft_cap_and_bf16`), checked by `tests/unit/test_learn_examples.py`.

**Glossary links:** [Router soft-cap](../GLOSSARY.md#router-soft-cap) · [Router input and logit normalisation](../GLOSSARY.md#router-input-and-logit-normalisation) · [Raw vs renormalised gates](../GLOSSARY.md#raw-vs-renormalised-gates) · [Router precision and flip rate](../GLOSSARY.md#router-precision-and-flip-rate) · [Normalised top-k and routed scaling factor](../GLOSSARY.md#normalised-top-k-and-routed-scaling-factor) · [Softmax vs sigmoid scoring](../GLOSSARY.md#softmax-vs-sigmoid-scoring)

## Read further

- Switch Transformers [2101.03961](https://arxiv.org/abs/2101.03961); ST-MoE [2202.08906](https://arxiv.org/abs/2202.08906); Skywork-MoE [2406.06563](https://arxiv.org/abs/2406.06563); [Hugging Face MoE handbook](https://huggingface.co/spaces/huggingface/moe-blogpost) section 3.1; digest [`02_router_routing_balancing.md`](../../references/hf-moe-blogpost-digest/02_router_routing_balancing.md). Papers: [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
