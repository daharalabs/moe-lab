# Soft MoE and ReMoE

*Study [#15](https://github.com/sourav-dhar/moe-lab/issues/15). Part of the [technique guide](README.md).*

## The idea in one paragraph

Top-k selection is a hard, non-differentiable choice. Two ways around it. Soft MoE never selects: each expert slot receives a weighted average of all tokens, which is fully smooth but mixes tokens together and so cannot be used for causal language modelling. ReMoE replaces the softmax-then-top-k with a ReLU: an expert is active when its logit is positive and silent otherwise, so the choice is smooth, per-token and causal.

## How it works

**Soft MoE** (reference code in `moelab/softmoe.py`, not wired into the model). With logits $L=X\Phi$ of shape [tokens, slots], every slot input is a softmax-over-*tokens* mixture of the sequence and every token output is a softmax-over-*slots* mixture of the slot outputs:

```
slot input   X~_s = sum_t softmax_t(L[:, s]) x_t        (dispatch: each slot averages ALL tokens)
slot output  Y~_s = expert(X~_s)                        (expert e owns slots e*p .. (e+1)*p - 1)
token output y_t  = sum_s softmax_s(L[t, :]) Y~_s       (combine)
```

**ReMoE** (`router='relu'` in `moelab/moe.py`). The gate of expert $e$ is $g_e=\text{ReLU}(\ell_e)$ and the layer output is $\text{route\_scale}\cdot\sum_e g_e E_e(x)$. An expert is active exactly when its gate is positive, so the number of active experts varies per token and per layer. Sparsity is steered by an extra loss term and an adaptive coefficient:

```
L = L_lm + lambda * L_reg          L_reg = (1/L) sum_layers  mean_t sum_e f_e g_te      (Eq. 10; relu_lb=False: plain L1, Eq. 9)
f_e = E / (k N) * #{tokens with g_e > 0}   (no gradient; N tokens in the batch; > 1 for experts busier than k/E)
lambda <- lambda * alpha ** sign((1 - k/E) - S)       S = share of gates that are zero, averaged over all ReLU layers (Eq. 7-8)
```

`lambda` starts at `relu_lambda0` = 1e-8 and `alpha` = `relu_alpha` = 1.2 (the paper's values). `k` (`top_k`) is only the sparsity *target* $\frac{E-k}{E}$; no token is cut off at $k$ experts.

Worked examples (each checked by a test).

- ReMoE gates: logits $[1.2,-0.4,0.3,-2.0,0.8]$ give gates $[1.2,0,0.3,0,0.8]$, 3 active of 5.
- ReMoE regulariser: two tokens, three experts, $k=1$, gates $[[1,0,2],[0,0,3]]$. Active counts are $[1,0,2]$, so $f=\frac{3}{1\cdot 2}[1,0,2]=[1.5,0,3]$ and $L_{reg}=\frac12(1.5\cdot1+3\cdot2+3\cdot3)=8.25$; the plain L1 value is $(3+3)/2=3$. The gradient on every active gate is $f_e/N$, zero on inactive gates.
- Controller: sparsity below the target multiplies $\lambda$ by $\alpha$, above divides by $\alpha$, exactly on target leaves it, a step with no training tokens leaves it.

## Does Soft MoE work for autoregressive decoding? No, and here is the test

The paper lists this as a limitation (section 6, "Auto-regressive decoding"): learning to merge all tokens makes causality between past and future tokens hard to preserve, and it suggests causal masks as a direction it leaves for future work. `tests/unit/test_soft_moe.py` demonstrates the leak.

Worked example (verified). Two slots whose parameters are the identity, slot 0 scoring tokens by their first coordinate and slot 1 by their second; three tokens $[1,0],[0,1],[1,1]$. The slot inputs are $[0.845,0.578]$ and $[0.578,0.845]$. Change only token 3 from $[1,1]$ to $[5,-3]$: slot 0's input becomes $[4.896,-2.920]$ and slot 1's $[0.331,0.682]$. Every slot depends on every token, later ones included, so the output at position 1 changes although tokens 1 and 2 did not.

What the tests establish:

- **The plain layer leaks.** The standard causality check (perturb only the tokens after position $t$, require identical outputs up to $t$) fails for Soft MoE and passes for a SwiGLU control; the Jacobian of an earlier output with respect to every later input is non-zero for every (earlier, later) pair.
- **The leak survives in a real block.** Replacing only the feed-forward layer of the repo's transformer block (causal attention, residual) by Soft MoE makes the whole block fail the same check.
- **Why it would matter for training (reasoning, not measured).** If the output at position $t$ can carry information about token $t+1$, which is the training target, a language model could in principle lower its training loss by reading the answer instead of predicting it, and generation has no future to read. The paper states that causality between past and future tokens has to be preserved during training. No model was trained here, so no loss effect is shown.
- **A prefix-restricted variant is causal** (`soft_moe_forward(..., causal=True)`, `SoftMoE(..., causal=True)`): position $t$ gets its own slot inputs, a softmax over tokens $j\le t$ only, and uses only those. It passes the same check, matches the plain version exactly at the last position, and with identity experts reproduces its own token at the first position. **The price:** experts run on slot inputs of shape [tokens, slots] instead of [slots], so expert work grows by the sequence length and is slots/k times that of a top-k layer, and the dispatch weights need tokens x tokens x slots memory. It is a diagnostic written to show what causality costs, not an efficient layer, and nothing here says it trains well. I did not search for prior work on it beyond the paper and do not claim it is new. Incremental decoding with it was not implemented or tested.

## Why it might help and when it fails

ReMoE is reported (paper) to be fully differentiable and to scale better than top-k routing. Failure modes: the number of active experts per token varies and must be controlled (the controller above, with `lambda` clamped to [1e-30, 1e6] as a numerical guard only), the regulariser both steers sparsity and balances load, and ReLU gates can all die (an expert whose gate is zero for every token receives no gradient from the language loss). A dead gate cannot be revived by the controller: a ReLU gate that is closed for every token gets no gradient, so if sparsity overshoots badly, lowering `lambda` does not reopen it. In a CPU toy on uniform random tokens (no learnable signal to pull gates back open) the controller overshot to 0.9 to 1.0 sparsity for several seeds and `lambda` ran to its floor; on a learnable Markov source the same toy held the target for every seed tried. So the achieved-sparsity and `lambda` curves of the arms are the thing to watch, and a collapse there is a finding, not noise. At initialisation about half the gates are open (a near-dense start that the paper also describes), so early steps cost several times a top-k layer's expert work.

Deviations from the paper's recipe, so nobody reads more into the arms than is there: one coefficient for the whole network with $L$ the number of ReLU layers (as in the paper's formulas); router weights use the repo's usual `router_init` (0.002) rather than anything tuned for ReLU; fp32 router; `top_k` as the target is the only place $k$ enters; no expert capacity and no shared-expert coupling; the paper's model, data and Megatron-LM implementation are not reproduced.

## What moe-lab tests

Implemented here: `router='relu'` (fields `relu_lambda0`, `relu_alpha`, `relu_lb`), the controller in `GPT.update_bias` (all on the device, no host synchronisation), logging of `sparsity` (share of zero gates), `active_mean` (experts per token) and `relu_lambda` per layer, and the Soft MoE reference with its leakage tests. Soft MoE has no training arm.

Run plan, not run yet. Arms `rt-relu` (seed 0) and `rt-relu-s1` (seed 1), 64 x 128 experts with sparsity target 1 - 8/64 = 0.875, 30M tokens, AdamW 2e-3, the same recipe and data as the `bal-*` arms, `recompute=True` and `ce_chunk=4096` as the k=32 growth arm because the early near-dense phase has about 4x the rows (memory precaution, to be confirmed on the first run). Baselines already on main: `bal-bias` / `bal-bias-s1` (sigmoid + bias update) and `bal-aux-1e-3` / `bal-aux-1e-3-s1` (softmax + Switch loss). Launch: `modal run tools/modal_app.py --task wave --names relu`. Cost: `make ablation NAME=rt-relu` prints \$0.88 per run, but it borrows the throughput of `bal-none-sigmoid` (48,486 tokens/s, a collapsed-routing run), so it is an upper-side figure; the logged mean for a 30M-token H100 run is about \$0.34. The ReMoE throughput itself is unmeasured (early near-dense steps and recompute make it slower than a top-8 arm), so the pair is expected between \$0.7 and \$1.8. Metrics: val, achieved sparsity (`curve['sparsity']`), MaxVio (`curve['maxvio']`, computed from active-gate counts per expert), plus experts per token.

## How to read the result

Win: achieved sparsity averaged over the last third of training within 0.05 of 0.875 (a pre-declared tolerance; a run is only about 915 steps, and a toy CPU check of the controller stayed within about 0.03 of its target, so a tighter bar would mostly measure step noise), and val within 0.09 of `bal-bias` on both seeds, or better by more than 0.09 on both. Loss: val worse by more than 0.09 on both seeds. Inconclusive: sparsity ends outside that 0.05 band (a miss is read as inconclusive, not as a loss for ReMoE), or never settles near the target (then the comparison is not at equal compute), or the seeds disagree. A MaxVio change counts only if it moves at least 2x on both seeds. ReMoE's per-token expert count varies, so equal *average* sparsity is not equal per-token compute; say so when reporting.

Pass rule (all studies): a loss difference counts only if |Δval| > 0.09 and both seeds agree in sign (seed noise at 30M tokens is 0.03 to 0.09); a mechanism metric (MaxVio, dead experts, GPUs per token, …) counts if it changes at least 2× on both seeds; anything else is reported as *inconclusive*.

## Status

**Code and tests done, training arms not run yet ([open issue #15](https://github.com/sourav-dhar/moe-lab/issues/15)).** Soft MoE: leakage demonstrated by test (no training). ReMoE: implemented and tested on CPU (hand-computed gates, regulariser, gradient and controller; causality; sparsity reaches the target on a tiny model fed a learnable Markov source (paper defaults `relu_lambda0`=1e-8 and `relu_alpha`=1.2, four seeds in the test, twelve checked by hand: last-quarter sparsity 0.744 to 0.760 against 0.75, never clamped; this 450-step, 2-layer, 8-expert toy shows the rule can hold a target, not how a 915-step run of the real model behaves); defaults bit-identical); `rt-relu` and `rt-relu-s1` have no results yet.

## Read further

- From Sparse to Soft Mixtures of Experts [2308.00951](https://arxiv.org/abs/2308.00951); ReMoE [2412.14711](https://arxiv.org/abs/2412.14711) section 3; DSelect-k [2106.03760](https://arxiv.org/abs/2106.03760). Papers: [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md) (*02_routing_and_balancing*).
- Papers: local library in [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
