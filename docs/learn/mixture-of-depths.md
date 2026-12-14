# Mixture-of-Depths

*Study [#14](https://github.com/sourav-dhar/moe-lab/issues/14). Part of the [technique guide](README.md). Needs [what an MoE layer is](00-what-is-an-moe-layer.md).*

## Intuition

MoE saves work by sending each token to a *few experts*. Mixture-of-Depths (MoD) saves work along another axis, *depth*: think of the stack of blocks as an assembly line, and let only the tokens that need a station stop there. A small router scores every token at a block; the top few get the full treatment (attention and FFN) and **the rest ride past on the residual stream, untouched**. Hard words get more stops than easy ones, and because the number of tokens that stop is fixed in advance, the FLOPs per sequence are known before you run it. The idea composes with MoE.

## Mechanism

1. **Score.** A linear router gives each token a scalar score $`r`$ from the block's normalised input.
2. **Pick.** The top $`c`$ tokens per sequence (the *capacity*, for example 12.5%, 128 of 1,024) are processed.
3. **Process.** Attention runs among the processed tokens only (with RoPE at their original positions), then the FFN.
4. **Add.** A processed token's block output is added to the residual as $`r\cdot f(x)`$; the score $`r`$ is the only path along which the router receives gradient (the top-$`c`$ itself is not differentiable).
5. **Skip.** Unprocessed tokens are copied through bit for bit.

<picture><source media="(prefers-color-scheme: dark)" srcset="figures/mod-skip-path-dark.svg"><img src="figures/mod-skip-path-light.svg" alt="Four tokens with router scores 0.9, 0.2, 0.6 and 0.1: the top two go through attention and the FFN and are added back as r times f of x, the other two travel along the skip path unchanged." width="100%"></picture>

**Causality.** Picking the top $`c`$ of a sequence needs the whole sequence, so a token's route depends on later tokens. Section 3.5 of the paper adds a way to decide from the token alone; the code has three evaluation paths (`mod_eval`):

- `predictor` (default): a small MLP on the same input (stop-gradient), trained with a binary cross-entropy to say "was this token in the top $`c`$?"; at evaluation a token is processed when its logit is positive.
- `threshold`: a token is processed when its router score exceeds an EMA of the boundary between the $`c`$-th and $`(c+1)`$-th largest score seen in training. No extra parameters.
- `topk`: the training rule, kept as a non-causal reference so the mismatch can be measured.

The tests check that the first two are causal (outputs at positions up to $`t`$ do not change when later tokens do) and that `topk` is not.

**Combinations.** MoD blocks work with a token-choice MoE (the learned and hash routers are tested). They are rejected with a clear error together with `router='expert_choice'` and `router='relu'` (a second whole-batch, non-causal selection; no fixed top-$`k`$) and with `monitor=True` (the monitoring metrics and evaluation probes assume every MoE layer sees every token).

### When it helps, when it fails

Equal quality at lower FLOPs is the claim; the loss is measured at equal FLOPs. Failure modes: the non-causal top-$`c`$ at training time, a predictor mismatch at evaluation, and a speed benefit smaller than the FLOP saving because gathered tokens make irregular shapes.

## Math

With sequence length $`T`$ and capacity fraction $`\rho`$ (`mod_capacity`), the number of processed tokens is $`c=\max(1,\min(T,\lfloor\rho T\rfloor))`$. For a block with attention-plus-FFN function $`f`$ and router score $`r_t`$:

$$y_t=\begin{cases}x_t+r_t\,f(x_t) & t\in\operatorname{top}_c(r)\\ x_t & \text{otherwise}\end{cases}$$

A block is MoD when `i % mod_every == mod_every - 1`, so with `mod_every=2` blocks 1, 3, 5, ... and block 0 stays dense. FLOP accounting: `GPT.counts()['flops_per_token']` charges a MoD block's attention and FFN weights for the fraction $`\rho`$ of tokens it processes, its attention scores for that fraction of queries and keys, and the router and predictor for every token.

## Worked example

**The pick.** Four tokens with scores $`[0.9,0.2,0.6,0.1]`$ and capacity 50% ($`c=2`$) process tokens 0 and 2 (`select_topk` returns the positions in ascending order, so causal attention among the gathered tokens equals causal attention among them in the original sequence); tokens 1 and 3 are copied through. Checked on a real `GPT` block built with `mod_capacity=0.5`: the skipped tokens come out *exactly equal* to their input, the processed ones change.

**The saving.** With capacity 12.5% in every other block, `GPT.counts()` gives 299,925,504 FLOPs per token for the dense model and 217,665,828 with MoD: **27.4% fewer**; for the 64-expert MoE 301,694,976 against 218,661,156: 27.5% fewer.

## What we measured here

**What you can take away today:** skipped tokens pass through exactly unchanged and the FLOP saving is about 27%; whether quality holds at equal FLOPs is not measured yet.

**Implemented, not run yet ([open issue #14](https://github.com/sourav-dhar/moe-lab/issues/14)).** The code, unit tests (capacity counts, skipped tokens copied unchanged, gradient to the router, causality of the evaluation path, bit-identical defaults) and the arms are in. No GPU run has been made, so there is no loss or throughput result. This page is the pre-registration of what will be tested; it will be updated with the results.

Fields `ModelCfg.mod_capacity` (0 = off), `mod_every` and `mod_eval`; code in `moelab/mod.py`, arms in `moelab/arms/mod.py`. With the default `mod_capacity=0` every number is unchanged (checked bit for bit). Arms, 30M tokens, capacity 12.5%, every other block, two seeds each:

| arm | FFN | compared with |
|---|---|---|
| `mod-c125`, `mod-c125-s1` | dense SwiGLU | `bal-dense` (seed 0) and `mod-ref-dense-s1` (seed 1), same tokens |
| `mod-moe-c125`, `mod-moe-c125-s1` | the 64-expert top-8 MoE in every block | `bal-bias-seq`, `bal-bias-seq-s1`, same tokens |

Because a MoD run uses fewer FLOPs per token, equal tokens is not equal FLOPs. The FLOP-matched baselines `mod-fm-dense(-s1)` and `mod-fm-moe(-s1)` run the same recipe without MoD for $`30\text{M}\times\text{FLOPs(MoD)}/\text{FLOPs(baseline)}`$ tokens (`flop_matched_tokens` in the arms file). Every MoD run also evaluates the same validation tokens through all three paths, so the cost of making routing causal is `val(predictor) - val(topk)` from the same weights, with the fraction of tokens processed and the precision and recall of the processed set against the top-$`c`$ set. Run plan and cost: see the pull request for [#14](https://github.com/sourav-dhar/moe-lab/issues/14).

**How to read the result.** The comparison that decides is at equal FLOPs: each MoD run against the FLOP-matched baseline of the same seed, validation loss measured with the causal predictor. **Win**: MoD lower by more than 0.09 on both seeds. **Loss**: higher by more than 0.09 on both seeds. **Inconclusive**: anything else, including gains that appear only with the non-causal top-$`c`$ path. At equal tokens (against `bal-dense`, `bal-bias-seq`) MoD uses about 27% fewer FLOPs per token, so the same loss there is already reportable, stated as "same loss at fewer FLOPs" while the equal-FLOPs verdict decides. Throughput is reported as a ratio to the baseline, not as a pass-rule verdict: the 2x mechanism rule cannot be reached by a 27% saving. Mismatch metrics are reported as they come: `val(predictor) - val(topk)`, the fraction of tokens the predictor processes against the 12.5% of training, and its precision and recall.

*Logging note:* the `aux` curve of a MoD run includes the predictors' binary cross-entropy (summed over MoD blocks, next to any MoE balance loss), and the gradient-norm clip includes the predictors' gradients; the BCE alone is the `mod_bce` curve and `row['mod']` in the step log. The predictor's input is detached, so it cannot change any other weight.

## Common mistakes

1. **Comparing at equal tokens and calling it equal compute.** Use the FLOP-matched baselines.
2. **Evaluating with the non-causal top-$`c`$.** It peeks at later tokens; the headline must use the predictor or the threshold.
3. **Expecting wall-clock speed-up to equal the FLOP saving.** Gathered tokens make irregular shapes.
4. **Forgetting that $`r`$ scales the block output.** It is both the routing score and the only gradient path to the router.
5. **Combining MoD with expert choice or ReMoE.** Both add a second non-causal or non-fixed selection; the model refuses.

## Where it is in the code

[`moelab/mod.py`](../../moelab/mod.py): `mod_k` (capacity to token count), `select_topk` (positions, ascending), `MoDRouting` (router, predictor, threshold EMA, statistics). [`moelab/model.py`](../../moelab/model.py): `mod_layers` (which blocks) and `Block._forward_mod` (gather, process, scatter-add; skipped positions are never written). Arms in [`moelab/arms/mod.py`](../../moelab/arms/mod.py). Examples: [`tools/learn_examples.py`](../../tools/learn_examples.py) (`mixture_of_depths`, `mod_flops`), checked by `tests/unit/test_learn_examples.py`.

**Glossary links:** [Mixture-of-Depths (MoD)](../GLOSSARY.md#mixture-of-depths-mod) · [FLOPs per token](../GLOSSARY.md#flops-per-token) · [Top-k](../GLOSSARY.md#top-k) · [Dense vs sparse](../GLOSSARY.md#dense-vs-sparse) · [Seed noise](../GLOSSARY.md#seed-noise)

## Read further

- Mixture-of-Depths [2404.02258](https://arxiv.org/abs/2404.02258) sections 3.1 to 3.5; Mixture-of-Recursions [2507.10524](https://arxiv.org/abs/2507.10524). Papers: [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md) (*03_architectures_and_model_reports*).
