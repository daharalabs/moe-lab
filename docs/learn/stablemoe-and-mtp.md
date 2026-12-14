# StableMoE and multi-token prediction

*Study [#16](https://github.com/sourav-dhar/moe-lab/issues/16). Part of the [technique guide](README.md). Needs [what an MoE layer is](00-what-is-an-moe-layer.md) and [load balancing](02-load-balancing.md).*

## Intuition

Two cheap additions, bundled in one study because neither changes the experts themselves.

**StableMoE.** Early in training the waiter keeps changing his mind about which cook gets which order, so a cook never gets to practise one kind of dish. StableMoE has the waiter **stop updating his rules after a while**: the router is frozen, and the experts settle against a fixed assignment.

**Multi-token prediction (MTP).** A reader who only has to guess the next word learns from one answer per position. Ask them to *also* guess the word after next, with a small extra head, and every position gives more to learn from. The extra head is used for training only and is thrown away at evaluation. It costs extra compute during training.

## Mechanism

### StableMoE (the freeze; `moelab/stablemoe.py`)

StableMoE (Dai et al.) has two stages: stage 1 learns routing with a balance loss and distils it into a lightweight router that reads the word embedding only; stage 2 freezes that router. **moe-lab implements the freeze only, not the distillation stage.**

1. `router_freeze_tokens` $`N`$: the router weights of every MoE layer train for the first $`\lceil N/\text{tokens per step}\rceil`$ steps and never again. The weights get no gradient, so no optimiser step, momentum or weight decay reaches them.
2. `router_freeze_bias` (default on) freezes the selection bias with them, so the whole routing function is fixed.
3. Measure the effect with the **routing fluctuation**: route a fixed probe batch at two checkpoints and count how much changed.

One consequence to keep in mind: the router reads the hidden state, and the hidden state keeps changing while the trunk trains. Frozen router weights therefore do not make the chosen experts constant; the fluctuation falls, but need not reach zero. The paper gets exactly zero in stage 2 because its distilled router depends on the token alone.

### Multi-token prediction (`moelab/mtp.py`, DeepSeek-V3)

`mtp_depth` $`D`$ heads (0 = off, nothing is built). Head $`k`$ takes the hidden state of depth $`k-1`$ at position $`i`$ and the embedding of token $`t_{i+k}`$, concatenates their RMS-normalised forms, projects back to the model width, runs one causal transformer block (dense SwiGLU), applies its own final RMSNorm, and predicts $`t_{i+k+1}`$ with the tied output head. The heads are training-only: `GPT.forward`, the evaluation loss and the logged train loss never run them, and the trunk initialises bit for bit the same with and without heads.

<picture><source media="(prefers-color-scheme: dark)" srcset="figures/mtp-shifted-targets-dark.svg"><img src="figures/mtp-shifted-targets-light.svg" alt="At each position the main head predicts the next token and the extra head, which also reads the next token embedding, predicts the token after it; the extra head's targets are the main targets shifted left by one." width="100%"></picture>

**How the options combine** (each pair is a test): the freeze works with token-choice, expert-choice and ReLU routing; for ReLU routing it also holds the L1 coefficient (`router_freeze_bias` must stay on, otherwise the controller would run away and the run is rejected); it freezes only the MoE routers, so Mixture-of-Depths routers keep training. `track_churn` is rejected for expert choice (no per-token top-$`k`$) and for ReLU routing (the number of experts per token varies). MTP heads are plain dense blocks whatever the trunk uses, work next to MoD blocks and all routers, and are not observed by the monitoring metrics.

**Two cautions.** The logged and clipped gradient norm is taken over all parameters, so the heads' gradients are in it. And the frozen state of the router freeze is not saved in checkpoints (a saved checkpoint holds the frozen weights but loads as an ordinary trainable model).

### When it helps, when it fails

StableMoE targets routing churn; MTP is reported to improve most benchmarks in DeepSeek-V3 at both scales. Costs: the handbook quotes about 37% longer early steps for one MTP layer on large runs and 7% for Mellum2 on a 14B MoE. A frozen router cannot adapt to a data shift.

## Math

**Routing fluctuation** between two checkpoints, with $`A_t`$ and $`B_t`$ the sets of $`k`$ experts token $`t`$ used at each:

$$\text{set}=\frac1N\sum_t\mathbb 1[A_t\neq B_t],\qquad \text{slot}=\frac1N\sum_t\Big(1-\frac{|A_t\cap B_t|}{k}\Big)$$

**MTP loss.** With main loss $`L_{main}`$, auxiliary (balance) loss, and head losses $`L_{mtp,k}`$ for $`k=1..D`$:

$$L=L_{main}+L_{aux}+\lambda\,\frac1D\sum_{k=1}^{D}L_{mtp,k}$$

with `mtp_weight` $`\lambda`$ (0.3 for the first 10T tokens then 0.1 in DeepSeek-V3, 0.1 in Mellum2, handbook 3.6). The head's targets are the main targets shifted left: `mtp.shift(y, k)` embeds $`y_{i+k-1}`$ and predicts $`y_{i+k}`$, where $`y_i=t_{i+1}`$.

## Worked example

**Fluctuation**, $`k=2`$: tokens with expert pairs $`\{0,1\}\to\{1,0\}`$, $`\{2,3\}\to\{2,6\}`$, $`\{4,5\}\to\{7,8\}`$. Set fluctuation $`2/3`$ (the first pair is the same set); slot fluctuation $`(0+0.5+1)/3=0.5`$.

**The freeze, on a real layer.** One SGD step on a one-layer MoE model with 8 experts: the router moves by up to $`1.3\times10^{-6}`$ when it is trainable and by exactly $`0`$ when `freeze_routers` has been applied.

**MTP targets.** Token ids $`t_i=100+i`$ for $`i=0..7`$, so the main targets are $`y=[101,\dots,107]`$. Head 1 embeds $`[101,\dots,106]`$ and predicts $`[102,\dots,107]`$; head 2 embeds $`[102,\dots,106]`$ and predicts $`[103,\dots,107]`$ (see the figure).

**MTP loss.** With $`L_{main}=4.00`$ and $`L_{mtp}=4.60`$: $`\lambda=0.3`$ gives a total of $`4.00+0.3\cdot4.60=5.38`$; $`\lambda=0.1`$ gives $`4.46`$. The MTP term is a training aid; only $`L_{main}`$ is compared.

## What we measured here

**Not run yet ([open issue #16](https://github.com/sourav-dhar/moe-lab/issues/16)).** The code, tests and arms exist; no arm has been trained. Not implemented: StableMoE's distillation of a word-embedding router (stage 1) and its distilled-router stage 2. This page is the pre-registration of what will be tested; it is updated with the results PR.

Waves `stablemoe` and `mtp`, each arm the `bal-bias` recipe (30M tokens) plus one switch, two seeds (`-s1`):

| Arm | Switch |
|---|---|
| `stable-ctl` | none; `track_churn` on (reruns the `bal-bias` recipe, so it also checks reproducibility) |
| `stable-f6m`, `stable-f15m` | router frozen after 6M / 15M tokens (20% / 50% of the run) |
| `mtp-d1`, `mtp-d2` | 1 / 2 heads, weight 0.3, heads' loss chunked (`mtp_ce_chunk` 4,096) |
| `mtp-d1-w01` | 1 head, weight 0.1, heads' loss chunked |

Metrics: val, and for the freeze arms the routing fluctuation between consecutive evaluations (`evals.churn`, `evals.churn_slot` in the run file). Tests check that the frozen weights do not move and that a run frozen at step 8 holds exactly the router a run stopped at step 8 holds.

**Cost.** In this small model the output head (vocabulary 50,304 x width 384) is larger than the trunk's active non-embedding weights, so each MTP head adds about 44% to the analytic training FLOPs per token (`counts()['flops_per_token_train']`), 57% for one head and 114% for two once the heads' loss is chunked (the chunk recomputes the logits in backward); the handbook's 7% to 37% are for much larger models. Wall time is not measured yet. Each head's fp32 logits are 32 x 1,024 x 50,304 x 4 B = 6.15 GiB, against a 55.2 GiB peak for the control on an 80 GiB card, which is why the head loss is chunked; the peak is estimated, not measured.

**How to read the result.** Freeze: the fluctuation after the switch should be clearly below the control's at the same checkpoint. Win: val within 0.09 of the control or better. Loss: worse by more than 0.09 on both seeds. MTP: compare $`L_{main}`$ only (the logged `loss` and the evaluation loss), never the weighted total; the extra cost is compute, so also state the tokens per second. The pass rule applies as everywhere (|Δval| above 0.09 on both seeds; 2x for mechanism metrics; otherwise *inconclusive*).

## Common mistakes

1. **Expecting the freeze to zero the fluctuation.** The router's input still moves with the trunk.
2. **Comparing the weighted MTP total with the baseline loss.** Only the main loss is comparable.
3. **Forgetting the heads' memory.** Each head adds a batch x sequence x vocabulary fp32 tensor unless the loss is chunked.
4. **Resuming a frozen run without setting `router_freeze_tokens` again.** The frozen state is not in the checkpoint.
5. **Reading the heads' gradient as trunk gradient.** The clipped norm includes them.

## Where it is in the code

[`moelab/stablemoe.py`](../../moelab/stablemoe.py): `freeze_step`, `freeze_routers`, `routing_fluctuation` (set and slot modes), `churn_series`; `MoE.freeze_routing` in [`moelab/moe.py`](../../moelab/moe.py). [`moelab/mtp.py`](../../moelab/mtp.py): `shift` (inputs and targets of depth $`k`$), `combine` (the weighted total), `MTPHead`; `GPT.forward_mtp` in [`moelab/model.py`](../../moelab/model.py). Arms in [`moelab/arms/stable.py`](../../moelab/arms/stable.py). Examples: [`tools/learn_examples.py`](../../tools/learn_examples.py) (`stable_freeze`, `mtp_shift`), checked by `tests/unit/test_learn_examples.py`.

**Glossary links:** [StableMoE router freeze](../GLOSSARY.md#stablemoe-router-freeze) · [Routing fluctuation](../GLOSSARY.md#routing-fluctuation) · [Multi-token prediction (MTP)](../GLOSSARY.md#multi-token-prediction-mtp) · [Router (gate)](../GLOSSARY.md#router-gate) · [FLOPs per token](../GLOSSARY.md#flops-per-token) · [Pass rule](../GLOSSARY.md#pass-rule)

## Read further

- StableMoE [2204.08396](https://arxiv.org/abs/2204.08396); DeepSeek-V3 [2412.19437](https://arxiv.org/abs/2412.19437) section 2.2; [Hugging Face MoE handbook](https://huggingface.co/spaces/huggingface/moe-blogpost) section 3.6 (MTP); digest [`03_experts_layout_training.md`](../../references/hf-moe-blogpost-digest/03_experts_layout_training.md). Papers: [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md), [`papers/deepseek/INDEX.md`](../../papers/deepseek/INDEX.md).
