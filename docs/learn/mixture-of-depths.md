# Mixture-of-Depths

*Study [#14](https://github.com/sourav-dhar/moe-lab/issues/14). Part of the [technique guide](README.md).*

## The idea in one paragraph

MoE saves compute by sending each token to few experts. Mixture-of-Depths saves compute along another axis, depth: in a block, a small router picks a fixed fraction of the tokens to run through attention and the FFN, and the other tokens skip the block entirely (the residual stream carries them unchanged). FLOPs per sequence are fixed and known in advance, and the idea composes with MoE.

## How it works

A router gives each token a score $`r`$ (a linear map of the block's normalised input); the top $`c`$ tokens per sequence (capacity, e.g. 12.5%, 128 of 1,024) go through attention and the FFN and the rest keep their input. A processed token's block output is added as $`r \cdot f(x)`$, which is the only path along which the router receives gradient. Attention inside a MoD block runs among the processed tokens only, with RoPE at their original positions.

Worked example (verified by a test): four tokens with scores $[0.9,0.2,0.6,0.1]$ and capacity 50% ($`c = 2`$) process tokens 0 and 2; tokens 1 and 3 are copied through bit for bit. The block costs about half its FLOPs.

Causality: picking the top $`c`$ of a sequence needs the whole sequence, so a token's route depends on later tokens. Section 3.5 of the paper adds a way to decide from the token alone, and the code has both versions (`mod_eval`):

- `predictor` (default): a small MLP on the same input (stop-gradient), trained with a binary cross-entropy to say "was this token in the top $`c`$?"; at evaluation a token is processed when its logit is positive.
- `threshold`: a token is processed when its router score exceeds an EMA of the boundary between the $`c`$-th and $`(c+1)`$-th largest score seen in training. No extra parameters.
- `topk`: the training rule, kept as a non-causal reference so the mismatch can be measured.

The tests check that the first two are causal (outputs at positions up to $`t`$ do not change when later tokens do) and that `topk` is not.

Combinations: MoD blocks work with a token-choice MoE (the learned and hash routers are tested). They are rejected with a clear error together with `router='expert_choice'` and `router='relu'` (a second whole-batch, non-causal selection; no fixed top-k) and with `monitor=True` (the monitoring metrics and eval probes assume every MoE layer sees every token).

Accounting: `GPT.counts()['flops_per_token']` charges a MoD block's attention and FFN weights for the fraction of tokens it processes, its attention scores for that fraction of queries and keys, and the router and predictor for every token.

## Why it might help and when it fails

Equal quality at lower FLOPs is the claim; the loss is measured at equal FLOPs. Failure modes: the non-causal top-$`c`$ at training time, a predictor mismatch at evaluation, and the speed benefit being smaller than the FLOP saving because gathered tokens make irregular shapes.

## What moe-lab tests

Fields `ModelCfg.mod_capacity` (0 = off), `mod_every` (block $`i`$ is MoD when `i % mod_every == mod_every - 1`, so with 2 the blocks 1, 3, 5, ... and block 0 stays dense) and `mod_eval`; code in `moelab/mod.py`, arms in `moelab/arms/mod.py`. With the default `mod_capacity=0` every number is unchanged (checked bit for bit).

Arms, 30M tokens, capacity 12.5%, every other block, two seeds each:

| arm | FFN | compared with |
|---|---|---|
| `mod-c125`, `mod-c125-s1` | dense SwiGLU | `bal-dense` (seed 0) and `mod-ref-dense-s1` (seed 1), same tokens |
| `mod-moe-c125`, `mod-moe-c125-s1` | the 64-expert top-8 MoE in every block | `bal-bias-seq`, `bal-bias-seq-s1`, same tokens |

Because a MoD run uses fewer FLOPs per token, equal tokens is not equal FLOPs. The FLOP-matched baselines `mod-fm-dense(-s1)` and `mod-fm-moe(-s1)` run the same recipe without MoD for `30M x FLOPs(MoD) / FLOPs(baseline)` tokens (`flop_matched_tokens` in the arms file). Every MoD run also evaluates the same validation tokens through all three paths, so the cost of making routing causal is `val(predictor) - val(topk)` from the same weights, with the fraction of tokens processed and the precision and recall of the processed set against the top-$`c`$ set. Run plan and cost: see the pull request for [#14](https://github.com/sourav-dhar/moe-lab/issues/14).

## How to read the result

The comparison that decides is at equal FLOPs: each MoD run against the FLOP-matched baseline of the same seed (`mod-fm-dense`, `mod-fm-moe`), validation loss measured with the causal predictor.

- **Win**: MoD is lower by more than 0.09 on both seeds. **Loss**: MoD is higher by more than 0.09 on both seeds. **Inconclusive**: anything else, including gains that appear only with the non-causal top-$`c`$ path.
- At equal tokens (against `bal-dense`, `bal-bias-seq`) MoD uses about 27% fewer FLOPs per token, so the same loss there is already a reportable outcome; it is stated as "same loss at fewer FLOPs" and the equal-FLOPs verdict above still decides.
- Throughput is reported as the ratio of tokens per second to the baseline, not as a pass-rule verdict: the mechanism rule asks for a 2x change and a saving of about 27% FLOPs cannot reach it.
- Mismatch metrics are reported as they come: `val(predictor) - val(topk)`, the fraction of tokens the predictor processes against the 12.5% of training, and its precision and recall.

Logging note: the `aux` curve of a MoD run includes the predictors' binary cross-entropy (summed over MoD blocks, next to any MoE balance loss), and the gradient-norm clip includes the predictors' gradients; the BCE alone is the `mod_bce` curve and `row['mod']` in the step log. The predictor's input is detached, so it cannot change any other weight.

Pass rule (all studies): a loss difference counts only if |Δval| > 0.09 and both seeds agree in sign (seed noise at 30M tokens is 0.03 to 0.09); a mechanism metric (MaxVio, dead experts, GPUs per token, …) counts if it changes at least 2× on both seeds; anything else is reported as *inconclusive*.

## Status

**Implemented, not run yet ([open issue #14](https://github.com/sourav-dhar/moe-lab/issues/14)).** The code, unit tests (capacity counts, skipped tokens copied unchanged, gradient to the router, causality of the evaluation path, bit-identical defaults) and the arms are in. No GPU run has been made, so there is no loss or throughput result. This page is the pre-registration of what will be tested; it will be updated with the results.

## Read further

- Mixture-of-Depths [2404.02258](https://arxiv.org/abs/2404.02258) sections 3.1 to 3.5; Mixture-of-Recursions [2507.10524](https://arxiv.org/abs/2507.10524). Papers: [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md) (*03_architectures_and_model_reports*).
- Papers: local library in [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
