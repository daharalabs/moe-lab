# Muon optimizer

*Study [#22](https://github.com/sourav-dhar/moe-lab/issues/22). Part of the [technique guide](README.md). Needs [what an MoE layer is](00-what-is-an-moe-layer.md) for the expert matrices.*

## Intuition

Imagine steering a boat with one huge oar and one tiny one. AdamW scales each *individual number* of the update by its own gradient history, but a whole weight matrix can still end up being pushed almost entirely along one dominant direction, while the other directions barely move. **Muon** treats the whole matrix as one object: it takes the momentum matrix and *evens out how hard it pushes in every direction*, so the small oar pulls as hard as the big one.

For an MoE there is a second question. Every expert is its own matrix. In this repo's Muon each expert is orthogonalised separately, so a rarely picked expert moves as far per step as a busy one, but with few tokens in a step its update is noisy, and under AdamW an idle expert keeps drifting on momentum while under Muon it is frozen. That is part of why the study is interesting for MoE.

## Mechanism

For each hidden-layer weight matrix $`W`$ with gradient $`G`$ (`moelab/muon.py`):

1. **Momentum.** $`B\leftarrow\mu B+G`$ with $`\mu=0.95`$, and a Nesterov-style look-ahead $`U=G+\mu B`$.
2. **Orthogonalise.** Replace $`U`$ by a matrix with all singular values pushed towards 1, computed with five **Newton-Schulz** iterations (a few matrix multiplications) instead of an SVD.
3. **Scale.** Multiply by $`0.2\sqrt{\max(\text{fan-in},\text{fan-out})}`$ so the update's RMS matches what AdamW updates have (about 0.2), which makes the AdamW peak learning rate a sensible starting point.
4. **Step.** $`W\leftarrow(1-\eta\lambda)W-\eta\,s\,O`$.

Expert weights are 3-D stacks (one matrix per expert) and are orthogonalised **per expert**. The fused gate|up matrix of an expert is orthogonalised as one matrix, and likewise the fused attention qkv. An expert that received no token this step has an all-zero gradient and is skipped completely (weights, decay and momentum left as they were). The embedding, LM head, router, norms and scalars stay on AdamW.

<picture><source media="(prefers-color-scheme: dark)" srcset="figures/muon-singular-values-dark.svg"><img src="figures/muon-singular-values-light.svg" alt="A momentum matrix has singular values 3.208 and 0.031; the exact orthogonal factor has 1 and 1; five Newton-Schulz steps give 0.696 and 0.688." width="100%"></picture>

### When it helps, when it fails

Moonlight (3B active / 16B total) found Muon significantly better than AdamW at about 1.2T tokens (handbook). Caveats from the same section: experts can collapse, too large a scale diverges, bf16 orthogonalisation is unstable, and one report moved the router back to AdamW after early destabilisation. DeepSeek-V4 orthogonalises each expert separately so a rarely picked expert moves as far as a busy one, but with few tokens per step its update is low-rank and noisy, and it keeps moving by momentum with zero tokens (handbook 3.6).

## Math

If the momentum matrix has the singular value decomposition $`G=USV^\top`$, the ideal Muon direction is the *orthogonal polar factor*

$$O=UV^\top$$

which has all singular values equal to 1. The Newton-Schulz iteration approximates it with a quintic polynomial, $`X\leftarrow aX+b(XX^\top)X+c(XX^\top)^2X`$ with $`(a,b,c)=(3.4445,-4.7750,2.0315)`$, after normalising $`X`$ by its Frobenius norm. The coefficients are chosen for speed and push singular values into a band around 1 rather than exactly to 1. The update RMS scale is $`s=0.2\sqrt{\max(m,n)}`$ for an $`m\times n`$ matrix.

## Worked example

$`G=\begin{bmatrix}3&1\\0.5&0.2\end{bmatrix}`$ has singular values $`3.208`$ and $`0.031`$: one dominant direction, a ratio of 103 between the two. The exact polar factor $`UV^\top=\begin{bmatrix}0.988&0.154\\-0.154&0.988\end{bmatrix}`$ has singular values $`1`$ and $`1`$ (a rotation). The repo's five-step Newton-Schulz gives $`0.696`$ and $`0.688`$ on this matrix: not exactly 1, but a ratio of 1.01 instead of 103. The tiny direction now moves as far as the big one. (Computed in the test with `torch.linalg.svd` and `moelab.muon.newton_schulz`.)

## What we measured here

**Results in Part II of the README.** AdamW and Muon at the same peak learning rate 2e-3, same data and schedule, 30M tokens, two seeds (`opt-muon`, `opt-muon-s1` against the existing `bal-bias-seq`, `bal-bias-seq-s1`); Muon also at 1e-3 (`opt-muon-lr1e-3`, `-s1`):

| Muon peak lr | Δval seed 0 / seed 1 | verdict |
|---|---|---|
| 2e-3 | -0.310 / -0.337 | **wins** |
| 1e-3 | -0.173 / -0.208 | **wins** |

Both are above 0.09 with the two seeds agreeing in sign: **wins** under the pass rule, 6x to 12x the observed seed spread of the AdamW baseline. MaxVio is *inconclusive* (Muon's is higher on both seeds but not by 2x on both) and Muon is slower (6% and 16% lower tokens per second at 2e-3, same GPU model). Caveats from the README: under Muon an idle expert is *frozen*, under AdamW it keeps drifting on momentum, so the dead-expert counts are not like for like; the optimiser also changes the tuned learning rate, so a loss gap needs the LR to be the same or swept (it was run at both 2e-3 and 1e-3, with no other tuning for Muon, while AdamW's 2e-3 was tuned earlier in this repo); the fused-matrix choices are one of several possible.

**How to read the result.** Win: val lower by more than 0.09 on both seeds. Mechanism: dead experts or MaxVio changing at least 2x on both seeds. Otherwise inconclusive. Pass rule as everywhere (|Δval| above 0.09 on both seeds; 2x for mechanism metrics).

## Common mistakes

1. **Comparing optimisers at one learning rate and calling it settled.** The tuned values differ; the study runs Muon at two.
2. **Applying Muon to the router, embeddings or norms.** They stay on AdamW here (Muon is for hidden-layer matrices).
3. **Orthogonalising gate and up separately when the code fuses them.** The fused-matrix choice is part of the recipe.
4. **Reading frozen idle experts as dead experts.** Under Muon an expert with no tokens does not move at all.
5. **Expecting the exact polar factor.** The five-step iteration is approximate by design.

## Where it is in the code

[`moelab/muon.py`](../../moelab/muon.py): `newton_schulz` (the batched iteration, all-zero in gives all-zero out), `muon_step_` (momentum, Nesterov, orthogonalise, scale, step, idle-expert skip), `split_params` (which tensors are Muon, which AdamW). Arms in [`moelab/arms/muon.py`](../../moelab/arms/muon.py). Examples: [`tools/learn_examples.py`](../../tools/learn_examples.py) (`muon_example`), checked by `tests/unit/test_learn_examples.py`; Muon's own tests are `tests/unit/test_muon.py`.

**Glossary links:** [Muon](../GLOSSARY.md#muon) · [Newton-Schulz iteration](../GLOSSARY.md#newton-schulz-iteration) · [AdamW](../GLOSSARY.md#adamw) · [Dead experts](../GLOSSARY.md#dead-experts) · [Pass rule](../GLOSSARY.md#pass-rule) · [Gradient clipping](../GLOSSARY.md#gradient-clipping)

## Read further

- Muon is Scalable [2502.16982](https://arxiv.org/abs/2502.16982); [Hugging Face MoE handbook](https://huggingface.co/spaces/huggingface/moe-blogpost) section 3.6 (optimizer); digest [`03_experts_layout_training.md`](../../references/hf-moe-blogpost-digest/03_experts_layout_training.md). Papers: [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md) (*06_training_stability_and_optimizers*).
