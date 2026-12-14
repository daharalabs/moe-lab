# What is an MoE layer?

*Primer. Everything else in this guide assumes this page. Every page follows the same seven parts: Intuition, Mechanism, Math, Worked example, What we measured here, Common mistakes, Where it is in the code.*

## Intuition

Think of a restaurant kitchen. In a **dense** model there is one cook who knows every dish, and every order, whatever it is, goes through him. To be good at everything he has to be big, and he does all of his work for every order.

In a **mixture-of-experts** (MoE) kitchen there are many smaller cooks, the *experts*, and a head waiter, the *router*. For each order (a *token*) the waiter picks a few cooks, and the plate is a weighted mix of what those cooks made. The kitchen as a whole knows far more (it stores many more weights), but a single order only touches a few cooks, so the work per order stays small. A model like the one here has two sizes: the total parameter count (what it stores, 140M) and the active count (what one token uses, 41M).

Two details of the analogy matter later. The cooks are not "the Italian one and the sushi one": in this repo's measurements an expert is tied more to the *kind* of token (punctuation, digits, function words) than to the subject of the document (README section 5). And the waiter learns on the job, from the same loss as everyone else, so it can get lazy and send every order to the same two cooks. That failure is [load balancing](02-load-balancing.md).

## Mechanism

A transformer block has two halves. **Attention** mixes information *between* positions. The **feed-forward network** (FFN) then transforms each token's vector *on its own*, with no communication between positions. An MoE replaces only the second half. The steps below go from the dense FFN to the expert layer.

**Step 1: the dense FFN is a SwiGLU, three matrices.** A token vector $`x`$ of width $`C`$ is widened to $`H`$ numbers twice (the *gate* and the *up* projection), the gate numbers are passed through the smooth activation silu and multiplied one by one with the up numbers, and a *down* projection brings the result back to width $`C`$. In the 12-layer model of this repo $`C=384`$ and $`H=1{,}024`$.

<picture><source media="(prefers-color-scheme: dark)" srcset="figures/dense-ffn-shapes-dark.svg"><img src="figures/dense-ffn-shapes-light.svg" alt="A dense SwiGLU FFN: x of width 384 goes through a gate matrix and an up matrix of 1,024 by 384, silu of the gate is multiplied by up, and a down matrix of 384 by 1,024 returns to width 384." width="100%"></picture>

**Step 2: the FFN is a sum over its hidden units.** Hidden unit $`j`$ is the triple (row $`j`$ of gate, row $`j`$ of up, column $`j`$ of down). Each unit looks at the input, computes one number, and adds *its own* vector to the output. The activation function acts on each unit separately and never mixes units, so the output is simply the sum of the units' contributions. This is the fact the whole upcycling story rests on.

<picture><source media="(prefers-color-scheme: dark)" srcset="figures/sum-over-hidden-units-dark.svg"><img src="figures/sum-over-hidden-units-light.svg" alt="Four hidden units each contribute a vector to the output; units 0 and 1 form expert A, units 2 and 3 expert B, and the two experts add up to the dense FFN output." width="100%"></picture>

**Step 3: any set of hidden units is a smaller FFN.** If you keep only the units in a set $`S`$, you have a SwiGLU of width $`|S|`$. Cut the $`H`$ units into groups, and the groups' outputs add up to the dense output *exactly*. An **expert** is one such group (or an FFN trained from scratch with the same shape).

**Step 4: a router chooses which experts run.** For each token the router scores every expert, keeps the best $`k`$ ("top-$`k`$"), turns the kept scores into weights that sum to one, and the layer's output is the weighted sum of those experts' outputs. A **shared expert**, if present, runs for every token.

**Step 5: same work per token, many more stored weights.** Eight experts of width 128 chosen out of 64 use $`8\times128=1{,}024`$ hidden units, the same as the dense FFN, while 64 experts store $`64\times128=8{,}192`$. The model holds 8x the FFN weights and a token does the same FFN work. The price is the router, the movement of tokens to experts ([expert parallelism](expert-parallelism.md), [dispatch](dispatch-backends.md)) and the balancing problem.

### When it helps, when it fails

More capacity at fixed compute is the whole promise (Shazeer et al. 2017; GShard; Switch Transformer). It fails in three recurring ways: the router sends everything to a few experts ("collapse"); the memory and communication bill is larger than the FLOP count suggests; and the extra capacity only pays when there is enough training data to use it.

## Math

Notation: $`C`$ is the model width, $`H`$ the hidden width of the dense FFN, $`E`$ the number of experts, $`h`$ the hidden width of one expert, $`k`$ the number of experts a token uses.

**The dense FFN.** With $`W_g,W_u\in\mathbb{R}^{H\times C}`$ (gate and up) and $`W_d\in\mathbb{R}^{C\times H}`$ (down),

$$F(x)=W_d\big(\operatorname{silu}(W_g x)\odot(W_u x)\big),\qquad \operatorname{silu}(z)=z\,\sigma(z)$$

where $`\odot`$ multiplies two vectors elementwise and $`\sigma`$ is the logistic function.

**The sum over hidden units.** Write $`g_j^\top`$ and $`u_j^\top`$ for row $`j`$ of $`W_g`$ and $`W_u`$ and $`d_j`$ for column $`j`$ of $`W_d`$. The matrix products split into one term per unit:

$$F(x)=\sum_{j=1}^{H} d_j\;\operatorname{silu}(g_j^\top x)\;(u_j^\top x)$$

**Exact decomposition.** For any partition of $`\{1,\dots,H\}`$ into sets $`S_1,\dots,S_n`$, define $`F_{S}(x)=\sum_{j\in S} d_j\operatorname{silu}(g_j^\top x)(u_j^\top x)`$. Then

$$F(x)=\sum_{i=1}^{n}F_{S_i}(x)$$

because a finite sum can be grouped in any way. Nothing about the weights matters; only the fact that the nonlinearity is applied per unit.

**The MoE layer.** With router scores $`s_i(x)`$, the chosen set $`\mathrm{TopK}(x)`$, weights $`w_i=s_i/\sum_{j\in\mathrm{TopK}}s_j`$ (renormalised so they sum to one), a routed scaling factor $`\gamma`$ and an optional shared expert,

$$y=\text{shared}(x)+\gamma\sum_{i\in\mathrm{TopK}(x)}w_i\,E_i(x),\qquad E_i(x)=F_{S_i}(x)\ \text{with its own weights}$$

**Counting.** One expert holds $`3Ch`$ weights, so a layer stores $`3CEh`$ and a token uses $`3Ckh`$. At $`C=384`$, $`h=128`$, $`E=64`$, $`k=8`$: $`147{,}456`$ per expert, $`9{,}437{,}184`$ stored per layer, and $`kh=1{,}024=H`$ hidden units used per token.

## Worked example

**A. The split, with real numbers.** A toy FFN with $`C=2`$ and $`H=4`$ units, one token $`x=[1,2]`$. The tool [`tools/learn_examples.py`](../../tools/learn_examples.py) builds it with the repo's own `SwiGLU` and the test recomputes every number below.

| unit $`j`$ | gate $`g_j^\top x`$ | up $`u_j^\top x`$ | $`\operatorname{silu}(g)\cdot u`$ | contribution $`d_j\cdot(\ldots)`$ |
|---|---|---|---|---|
| 0 | 1 | 3 | 2.1932 | [2.193, 0.000] |
| 1 | 2 | -1 | -1.7616 | [-0.881, -1.762] |
| 2 | 3 | 0.5 | 1.4289 | [-1.429, 1.429] |
| 3 | 1 | 4 | 2.9242 | [0.000, 5.848] |

Expert A = units 0 and 1 gives $`y_A=[1.312,-1.762]`$; expert B = units 2 and 3 gives $`y_B=[-1.429,7.277]`$. Their sum is $`[-0.116,5.516]`$, and the dense FFN output is $`[-0.116,5.516]`$: they agree to rounding error (below $`10^{-12}`$). Running the two halves as two stand-alone SwiGLU networks gives the same numbers.

**B. The router step.** Four experts, $`k=2`$, router logits $`[2,1,0,-1]`$. Softmax scores are $`[0.644,0.237,0.087,0.032]`$; the top two are experts 0 and 1; renormalised they get weights $`0.731`$ and $`0.269`$. The token's output is $`0.731\,E_0(x)+0.269\,E_1(x)`$; experts 2 and 3 never run for this token. ([Router scoring](01-router-scoring.md) compares softmax with sigmoid.)

**C. The arithmetic of the 12-layer model** (from `GPT.counts` and `SwiGLU`/`MoE` shapes, recomputed by the test):

| | dense | MoE 64 x 128, top-8 |
|---|--:|--:|
| FFN weights stored, all layers | 14,155,776 | 113,246,208 (8x) |
| FFN weights used per token | 14,155,776 | 14,155,776 |
| total parameters | 40,560,000 | 139,945,344 |
| active parameters | 40,560,000 | 40,854,912 |

The active count of the MoE is the dense count plus the routers ($`64\times384\times12=294{,}912`$): the experts add storage, not per-token FFN work.

## What we measured here

- **Sizes** are computed from the code, not measured (table C above); the README's section 1 table has the same numbers rounded (40.6M, 139.9M, 40.9M).
- **From scratch against dense.** The same 64 x 128 top-8 MoE trained from scratch for 100M tokens reached validation loss 4.0022 against 4.0288 for the dense model (`results/full/run_moe-scratch.json`, `run_dense-full.json`), a difference of -0.0266. It is **one seed** (a *seed* is the random starting point of a run; two seeds are two independent runs) and below the 0.09 bar, so under the pass rule it is *inconclusive*: a measured gap, not a verdict.
- **Upcycled against dense.** The best upcycled MoE (`up-shared`) ended +0.0057 and +0.0054 behind the dense model continued for the same tokens, on two seeds (`run_up-shared*.json`, `run_dense-cont*.json`). Both are below 0.09, so *inconclusive* under the rule; the two seeds agree to 0.0003, so I read it as "no visible difference at that budget" ([upcycling](03-upcycling-and-growth.md)).
- **Speed.** A step costs more than the FLOPs suggest: README section 1 reports 72 to 150k tokens/s for the MoE against 350k for the dense model on one H100, because of the dispatch machinery.
- **What experts learn** (README section 5): the information experts carry about the kind of token is 4.5x (upcycled) to 12x (from scratch) larger than about the document's topic.

The pass rule used on every page: a loss difference counts only if $`|\Delta\text{val}|>0.09`$ and both seeds agree in sign (seed noise at 30M tokens is 0.03 to 0.09); a mechanism metric counts if it changes at least 2x on both seeds; anything else is *inconclusive*, which means "cannot tell", not "no effect".

## Common mistakes

1. **"Experts are subject specialists."** They are not, here: kind of token beats topic by 4.5x to 12x (README section 5).
2. **Comparing total parameters when you mean compute.** Memory follows total parameters; FLOPs follow active ones. A 140M-parameter MoE with 41M active costs like a 41M model on paper.
3. **Treating the top-$`k`$ weights as probabilities of being right.** They are mixing weights, renormalised to sum to one.
4. **Cutting a dense FFN into experts and forgetting the scale.** Each chosen expert carries only a fraction of the output; the routed scaling factor must restore it ([upcycling](03-upcycling-and-growth.md)).
5. **Assuming the router will find a good split by itself.** It is trained by the same loss and can collapse onto a few experts ([load balancing](02-load-balancing.md)).
6. **Equating "same FLOPs" with "same speed".** Sorting and moving tokens is not matrix math.

## Where it is in the code

[`moelab/moe.py`](../../moelab/moe.py): `SwiGLU` (the dense FFN and the shared expert), `MoECfg` (every design choice is one field: `n_experts`, `top_k`, `d_expert`, `d_shared`, `score`, `route_scale`, `norm_topk`, `balance`), `MoE.route` (scores, top-k, weights), `MoE.experts` (the per-expert matmuls) and `MoE.forward`. [`moelab/model.py`](../../moelab/model.py): `Block` (attention, then the FFN or MoE) and `GPT.counts` (the parameter table). [`moelab/theory.py`](../../moelab/theory.py): the accounting formulas. Examples on this page: [`tools/learn_examples.py`](../../tools/learn_examples.py), checked by `tests/unit/test_learn_examples.py`.

**Glossary links:** [MoE layer](../GLOSSARY.md#moe-layer) · [Expert](../GLOSSARY.md#expert) · [SwiGLU](../GLOSSARY.md#swiglu) · [Router (gate)](../GLOSSARY.md#router-gate) · [Top-k](../GLOSSARY.md#top-k) · [Shared expert](../GLOSSARY.md#shared-expert) · [Dense vs sparse](../GLOSSARY.md#dense-vs-sparse) · [Active vs total parameters](../GLOSSARY.md#active-vs-total-parameters)

## Read further

- Shazeer et al., *Outrageously Large Neural Networks* ([1701.06538](https://arxiv.org/abs/1701.06538)); GShard ([2006.16668](https://arxiv.org/abs/2006.16668)); Switch Transformers ([2101.03961](https://arxiv.org/abs/2101.03961)). All in [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md) under *01_foundations*.
- DeepSeekMoE ([2401.06066](https://arxiv.org/abs/2401.06066)); the DeepSeek papers are indexed in [`papers/deepseek/INDEX.md`](../../papers/deepseek/INDEX.md).
- Hugging Face MoE handbook, [section 3 "Training an MoE"](https://huggingface.co/spaces/huggingface/moe-blogpost); digests in [`references/hf-moe-blogpost-digest/`](../../references/hf-moe-blogpost-digest/). Issue [#4](https://github.com/sourav-dhar/moe-lab/issues/4) tracks this guide.
