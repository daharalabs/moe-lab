# Soft MoE and ReMoE

*Study [#15](https://github.com/sourav-dhar/moe-lab/issues/15). Part of the [technique guide](README.md). Needs [what an MoE layer is](00-what-is-an-moe-layer.md) and [router scoring](01-router-scoring.md).*

## Intuition

Top-$`k`$ routing is a hard yes/no: the waiter either sends the order to a cook or he does not, and a yes/no has no slope, so the router can only learn through the weights. There are two ways to make the choice smooth.

**Soft MoE** never chooses. Every cook receives a *smoothie* of all the orders, blended with weights, and every order's plate is a smoothie of what the cooks made. Nothing is hard, everything is differentiable. The problem for a language model is that the smoothie contains the orders that come *later in the same sentence*, so a plate can carry information about the word it is supposed to predict.

**ReMoE** gives every cook a switch that is on when the waiter's rating is positive and off otherwise (a ReLU). The choice is smooth in the rating, per-order (so causal), and the number of cooks per order can vary. A thermostat keeps the fraction of switched-off cooks near a target.

## Mechanism

### Soft MoE (reference code, not a training arm)

With token-slot logits $`L=X\Phi`$ of shape [tokens, slots]:

1. **Dispatch.** Each slot's input is a softmax-over-*tokens* mixture of the whole sequence.
2. **Experts.** Expert $`e`$ owns a block of $`p`$ slots and processes those slot inputs.
3. **Combine.** Each token's output is a softmax-over-*slots* mixture of the slot outputs.

Every slot depends on every token, later ones included: this is the leak. The paper lists it as a limitation of auto-regressive use (section 6) and suggests causal masks; the repo ships a prefix-restricted variant as a diagnostic.

### ReMoE (`router='relu'`)

1. **Gates.** The gate of expert $`e`$ is $`g_e=\text{ReLU}(\ell_e)`$; an expert is active exactly when its gate is positive.
2. **Output.** $`\text{route\_scale}\cdot\sum_eg_eE_e(x)`$: the number of active experts varies per token and per layer.
3. **Penalty.** A regulariser $`\lambda L_{reg}`$ is added to the loss to push gates towards zero.
4. **Controller.** After every step the coefficient $`\lambda`$ is multiplied or divided by $`\alpha`$ so that the share of zero gates moves to the target $`1-k/E`$; `top_k` is only the *target*, not a hard limit.

<picture><source media="(prefers-color-scheme: dark)" srcset="figures/relu-controller-loop-dark.svg"><img src="figures/relu-controller-loop-light.svg" alt="The ReMoE sparsity controller as a loop: gates are ReLU outputs, the share of zero gates is measured and compared with the target 0.875, the coefficient lambda is raised or lowered by a factor 1.2, the penalty shrinks open gates and the sparsity changes." width="100%"></picture>

### When it helps, when it fails

ReMoE is reported (paper) to be fully differentiable and to scale better than top-$`k`$ routing. Failure modes: the number of active experts per token varies and must be controlled; the regulariser both steers sparsity and balances load; and ReLU gates can all die (an expert whose gate is zero for every token gets no gradient from the language loss, and lowering $`\lambda`$ cannot reopen it). In a CPU toy on uniform random tokens (no signal to pull gates back open) the controller overshot to 0.9 to 1.0 sparsity for several seeds and $`\lambda`$ ran to its floor; on a learnable Markov source the same toy held the target for every seed tried. So the achieved-sparsity and $`\lambda`$ curves are the thing to watch, and a collapse there is a finding, not noise. At initialisation about half the gates are open (a near-dense start the paper also describes), so early steps cost several times a top-$`k`$ layer's expert work.

## Math

**Soft MoE.** With $`L\in\mathbb{R}^{T\times S}`$:

$$\tilde X_s=\sum_t\operatorname{softmax}_t(L_{:,s})\,x_t,\qquad \tilde Y_s=\text{expert}(\tilde X_s),\qquad y_t=\sum_s\operatorname{softmax}_s(L_{t,:})\,\tilde Y_s$$

**ReMoE.** For $`N`$ tokens, $`E`$ experts and $`L`$ ReLU layers, with the activation count $`f_e=\frac{E}{kN}\#\{t:g_{te}>0\}`$ (no gradient):

$$L=L_{lm}+\lambda L_{reg},\qquad L_{reg}=\frac1L\sum_{\text{layers}}\frac1N\sum_t\sum_ef_e\,g_{te},\qquad \lambda\leftarrow\lambda\,\alpha^{\operatorname{sign}\left((1-k/E)-S\right)}$$

$`S`$ is the share of zero gates averaged over all ReLU layers; $`\lambda`$ starts at `relu_lambda0` $`=10^{-8}`$ and $`\alpha=1.2`$ (the paper's values). `relu_lb=False` gives the plain L1 norm. The gradient of $`L_{reg}`$ on every active gate is $`f_e/N`$ (or $`1/N`$ for plain L1) and zero on inactive gates.

## Worked example

All three examples are recomputed by the test with the repo's functions.

**ReMoE gates.** Logits $`[1.2,-0.4,0.3,-2.0,0.8]`$ give gates $`[1.2,0,0.3,0,0.8]`$: 3 of 5 active.

**ReMoE regulariser.** Two tokens, three experts, $`k=1`$, gates $`[[1,0,2],[0,0,3]]`$. Active counts are $`[1,0,2]`$, so $`f=\frac{3}{1\cdot2}[1,0,2]=[1.5,0,3]`$ and $`L_{reg}=\frac12(1.5\cdot1+3\cdot2+3\cdot3)=8.25`$; the plain L1 value is $`(3+3)/2=3`$.

**The controller.** With the target 0.875: sparsity 0.5 (below) multiplies $`\lambda`$ by 1.2; sparsity 0.95 (above) divides it by 1.2 (to 0.8333); exactly on target leaves it at 1.0; a step with no training tokens leaves it.

**Soft MoE leaks.** Two slots whose parameters are the identity (slot 0 scores tokens by their first coordinate, slot 1 by their second); three tokens $`[1,0],[0,1],[1,1]`$. The slot inputs are $`[0.845,0.578]`$ and $`[0.578,0.845]`$. Change only token 3 from $`[1,1]`$ to $`[5,-3]`$: slot 0's input becomes $`[4.896,-2.920]`$ and slot 1's $`[0.331,0.682]`$. The output at position 1 moves from $`[0.773,0.649]`$ to $`[3.668,-1.951]`$ although tokens 1 and 2 did not change (the largest change in the first two outputs is 2.895). The prefix-restricted variant (`causal=True`) leaves the first two outputs unchanged (change 0.0).

## What we measured here

**What you can take away today:** plain Soft MoE leaks the future (shown by tests). On the real ReMoE runs (two seeds, 30M tokens) the sparsity controller did **not** hold the target on seed 0 (0.929 against 0.875 over the last third) and its coefficient sat at its numerical floor from 13.4M tokens on both seeds, so the loss comparison is *inconclusive* (both gaps are under 0.09; the missed target is a second reason); the expert load is far less even than with sign bias. Soft MoE was not trained.

**Soft MoE: no training arm; the leak is demonstrated by tests** (`tests/unit/test_soft_moe.py`): the plain layer fails the standard causality check (perturb only the tokens after position $`t`$, require identical outputs up to $`t`$) while a SwiGLU control passes; the Jacobian of an earlier output with respect to every later input is non-zero for every pair; the leak survives in a real block (replace only the FFN of the repo's transformer block by Soft MoE and the whole block fails the check). *Why it would matter for training* is reasoning, not measurement: if the output at position $`t`$ can carry information about token $`t+1`$, a language model could lower its training loss by reading the answer instead of predicting it. No model was trained here, so no loss effect is shown. The **prefix-restricted variant is causal** (`soft_moe_forward(..., causal=True)`); the price is that experts run on slot inputs of shape [tokens, slots], so expert work grows by the sequence length and is slots/$`k`$ times that of a top-$`k`$ layer, with tokens x tokens x slots memory for the dispatch weights. It is a diagnostic, nothing says it trains well, I did not search for prior work on it beyond the paper and do not claim it is new, and incremental decoding with it was not implemented or tested.

**ReMoE: implemented and tested on CPU; two training runs have been done, results at the end of this section ([open issue #15](https://github.com/sourav-dhar/moe-lab/issues/15)).** Tests cover hand-computed gates, regulariser, gradient and controller, causality, bit-identical defaults, and that sparsity reaches the target on a tiny model fed a learnable Markov source (paper defaults, four seeds in the test, twelve checked by hand: last-quarter sparsity 0.744 to 0.760 against 0.75, never clamped; this 450-step, 2-layer, 8-expert toy shows the rule can hold a target, not how a 915-step run of the real model behaves).

Run plan, written before the runs. Arms `rt-relu` (seed 0) and `rt-relu-s1` (seed 1), 64 x 128 experts with sparsity target $`1-8/64=0.875`$, 30M tokens, AdamW 2e-3, the same recipe and data as the `bal-*` arms, `recompute=True` and `ce_chunk=4096` as the k=32 growth arm because the early near-dense phase has about 4x the rows (a memory precaution, to be confirmed on the first run). Baselines already on main: `bal-bias` / `bal-bias-s1` (sigmoid and bias update) and `bal-aux-1e-3` / `bal-aux-1e-3-s1` (softmax and Switch loss). Launch: `modal run tools/modal_app.py --task wave --names relu`. Cost: `make ablation NAME=rt-relu` prints \$0.88 per run, but it borrows the throughput of `bal-none-sigmoid` (48,486 tokens/s, a collapsed-routing run), so it is an upper-side figure; the logged mean for a 30M-token H100 run is about \$0.34. The ReMoE throughput itself is unmeasured, so the pair is expected between \$0.7 and \$1.8. Metrics: val, achieved sparsity (`curve['sparsity']`), MaxVio (`curve['maxvio']`, computed from active-gate counts per expert), plus experts per token.

Deviations from the paper's recipe, so nobody reads more into the arms than is there: one coefficient for the whole network with $`L`$ the number of ReLU layers; router weights use the repo's usual `router_init` (0.002); fp32 router; `top_k` as the target is the only place $`k`$ enters; no expert capacity and no shared-expert coupling; the paper's model, data and Megatron-LM implementation are not reproduced.

**How to read the result.** Win: achieved sparsity averaged over the last third of training within 0.05 of 0.875 (a pre-declared tolerance; a run is only about 915 steps, and a toy CPU check stayed within about 0.03 of its target) and val within 0.09 of `bal-bias` on both seeds, or better by more than 0.09 on both. Loss: val worse by more than 0.09 on both seeds. Inconclusive: sparsity ends outside that 0.05 band (a miss is read as inconclusive, not as a loss for ReMoE), never settles near the target (then the comparison is not at equal compute), or the seeds disagree. A MaxVio change counts only if it moves at least 2x on both seeds. Equal *average* sparsity is not equal per-token compute; say so when reporting. The pass rule applies as everywhere (|Δval| above 0.09 on both seeds; 2x for mechanism metrics; otherwise *inconclusive*).

**Result.** The README section [ReMoE: ReLU routing (#15)](../../README.md#remoe-relu-routing-15) has every number; under the rule above:

- **Loss against `bal-bias`: inconclusive.** Δval +0.085 / +0.063: higher on both seeds, neither above 0.09. It would be inconclusive even if seed 0 had hit the target. A second, separate reason: the sparsity target was also missed on seed 0 (0.929 against the 0.875 ± 0.05 band, by 0.004, over the last third: from 19.99M tokens, 32 of the 92 log points; seed 1 is inside at 0.916), and a miss is read as inconclusive. Against `bal-aux-1e-3` (context): +0.053 / -0.066, the seeds disagree in sign: inconclusive.
- **The dead-gate failure mode watched for above happened.** Sparsity crossed the target at 2.3M / 2.6M tokens and peaked at 0.937 / 0.932; $`\lambda`$ fell by 1.2x per step to its floor of 1e-30 by 13.4M tokens on both seeds and stayed there for 52 of 92 logged points, so the controller could not act and sparsity stayed above target. The coefficient floor was never reached in the CPU toy.
- **Load: far less even (mechanism, 2x rule met in the worse direction).** MaxVio 26.033 / 17.178 against 1.215 / 1.707 for `bal-bias`; 370 / 322 dead experts of 768 at the last log against 1 / 1. The controller sees only the all-layer average, so layers differ a lot: on seed 0 layers 4, 5 and 6 have 0.08, 0.01 and 0.21 active experts per token on average and 99% of tokens get no expert in layer 5, while layer 0 stays near dense (28.8 active).
- **Not equal compute.** ReMoE averaged 4.54 / 5.36 active experts per token over the last third against 8 for top-8. Two seeds of one setting (one coefficient for the network, the paper's lambda rule); nothing about other settings. The pair cost \$1.53 as logged. Soft MoE was not trained.

## Common mistakes

1. **Using Soft MoE in a language model.** It leaks the future; only the diagnostic prefix variant is causal, at a large cost.
2. **Reading `top_k` as a limit in ReMoE.** It is the sparsity *target*; individual tokens can use more or fewer experts.
3. **Comparing at equal average sparsity and calling it equal compute.** The per-token expert count varies.
4. **Treating a dead ReLU gate as something the controller can fix.** A gate that is closed for every token gets no gradient.
5. **Starting ReMoE with `router_init=0`.** Zero logits give zero gates and zero gradients (the layer refuses it).

Deviations: see the list above (single coefficient, usual router init, fp32 router, no capacity, no shared-expert coupling).

## Where it is in the code

[`moelab/softmoe.py`](../../moelab/softmoe.py): `soft_moe_forward` and `SoftMoE` (reference, `causal=True` for the prefix variant). [`moelab/moe.py`](../../moelab/moe.py): `MoECfg` fields `router='relu'`, `relu_lambda0`, `relu_alpha`, `relu_lb`; `MoE.route_relu` (gates), `relu_reg` (the regulariser), `relu_lambda_update` (the controller step) and `GPT.update_bias` in [`moelab/model.py`](../../moelab/model.py) (the controller runs on the device, no host synchronisation). Logged per layer: `sparsity`, `active_mean`, `relu_lambda`. Arms in [`moelab/arms/relu.py`](../../moelab/arms/relu.py). Examples: [`tools/learn_examples.py`](../../tools/learn_examples.py) (`relu_routing`, `soft_moe_leak`), checked by `tests/unit/test_learn_examples.py`.

**Glossary links:** [ReMoE (ReLU routing)](../GLOSSARY.md#remoe-relu-routing) · [Soft MoE](../GLOSSARY.md#soft-moe) · [Top-k](../GLOSSARY.md#top-k) · [Dead experts](../GLOSSARY.md#dead-experts) · [MaxVio](../GLOSSARY.md#maxvio) · [Load balancing](../GLOSSARY.md#load-balancing)

## Read further

- From Sparse to Soft Mixtures of Experts [2308.00951](https://arxiv.org/abs/2308.00951); ReMoE [2412.14711](https://arxiv.org/abs/2412.14711) section 3; DSelect-k [2106.03760](https://arxiv.org/abs/2106.03760). Papers: [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md) (*02_routing_and_balancing*).
