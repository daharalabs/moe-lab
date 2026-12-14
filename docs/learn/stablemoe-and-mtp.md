# StableMoE and multi-token prediction

*Study [#16](https://github.com/sourav-dhar/moe-lab/issues/16). Part of the [technique guide](README.md).*

## The idea in one paragraph

Two cheap additions bundled in one study. StableMoE observes that a token's expert keeps changing early in training, which is wasteful; it freezes the router after some number of tokens so the experts can settle. Multi-token prediction (MTP) adds a small extra head that predicts the token after next, giving the model a denser training signal at an extra training cost (the handbook quotes about 37% longer early steps on large runs and 7% on a 14B MoE, see below).

## How it works

StableMoE (Dai et al.) has two stages: stage 1 learns routing with a balance loss and distils it into a lightweight router that reads the word embedding only; stage 2 freezes that router. moe-lab implements the freeze only, not the distillation stage. `router_freeze_tokens` $`N`$ (`moelab/stablemoe.py`): the router weights of every MoE layer train for the first $`\lceil N/\text{tokens per step}\rceil`$ steps and never again (no gradient, so no optimiser step, momentum or weight decay reaches them); `router_freeze_bias` (default on) freezes the selection bias with them. Tests check that the frozen weights do not move and that a run frozen at step 8 holds exactly the router a run stopped at step 8 holds.

One consequence to keep in mind: the router reads the hidden state, and the hidden state keeps changing while the trunk trains. Frozen router weights therefore do not make the chosen experts constant; the fluctuation falls, but it need not reach zero. The paper gets exactly zero in stage 2 because its distilled router depends on the token alone.

Routing fluctuation (`routing_fluctuation`): route a fixed probe batch at two checkpoints. The set fluctuation is the share of tokens whose set of $`k`$ experts changed; the slot fluctuation is the mean of $`1-|A\cap B|/k`$, the share of a token's experts that were replaced. Worked example, $`k=2`$: tokens with expert pairs $`\{0,1\}\to\{1,0\}`$, $`\{2,3\}\to\{2,6\}`$, $`\{4,5\}\to\{7,8\}`$ give a set fluctuation of $`2/3`$ (the first pair is the same set) and a slot fluctuation of $`(0+0.5+1)/3=0.5`$ (verified by a test).

Multi-token prediction (`moelab/mtp.py`, DeepSeek-V3): `mtp_depth` $`D`$ heads (0 = off, nothing is built). Head $`k`$ takes the hidden state of depth $`k-1`$ at position $`i`$ and the embedding of token $`t_{i+k}`$, concatenates their RMS-normalised forms, projects back to the model width, runs one causal transformer block (dense SwiGLU), applies its own final RMSNorm (the trunk has `ln_f` before the tied output matrix, so each head does too), and predicts $`t_{i+k+1}`$ with the tied output head. Total loss $`=L_{main}+\text{aux}+\lambda\cdot\frac1D\sum_k L_{mtp,k}`$ with `mtp_weight` $`\lambda`$ (0.3 for the first 10T tokens then 0.1 in DeepSeek-V3, 0.1 in Mellum2, handbook 3.6). The heads are training-only: `GPT.forward`, the evaluation loss and the logged train loss never run them, and the trunk initialises bit-for-bit the same with and without heads. Two cautions: the logged and clipped gradient norm is taken over all parameters, so the heads' gradients are in it; and the frozen state of the router freeze is not saved in checkpoints (a saved checkpoint holds the frozen weights but loads as an ordinary trainable model).

Worked example: with $`L_{main}=4.00`$ and $`L_{mtp}=4.60`$, $`\lambda=0.3`$ gives a total of $`4.00+0.3\cdot4.60=5.38`$ and $`\lambda=0.1`$ gives $`4.46`$ (verified by a test). The MTP term is a training aid; only $`L_{main}`$ is compared.

How the options combine with the other routers (each pair is a test): the freeze works with token-choice, expert-choice and ReLU routing; for ReLU routing it also holds the L1 coefficient (`router_freeze_bias` must stay on, otherwise the controller would run away and the run is rejected); it freezes only the MoE routers, so Mixture-of-Depths routers keep training. `track_churn` is rejected for expert choice (its training routing is expert-major, there is no per-token top-k) and for ReLU routing (the number of experts per token varies). MTP heads are plain dense blocks whatever the trunk uses, work next to MoD blocks and all routers, and are not observed by the monitoring metrics (the parameter norm and zero-gradient fraction cover the trunk only).

## Why it might help and when it fails

StableMoE targets routing churn; MTP is reported to improve most benchmarks in DeepSeek-V3 at both scales. Costs: the handbook quotes about 37% longer early steps for one MTP layer on large runs and 7% for Mellum2 on a 14B MoE. A frozen router cannot adapt to a data shift.

## What moe-lab tests

Waves `stablemoe` and `mtp`, each arm the `bal-bias` recipe (30M tokens) plus one switch, two seeds (`-s1`):

| Arm | Switch |
|---|---|
| `stable-ctl` | none; `track_churn` on (reruns the `bal-bias` recipe, so it also checks reproducibility) |
| `stable-f6m`, `stable-f15m` | router frozen after 6M / 15M tokens (20% / 50% of the run) |
| `mtp-d1`, `mtp-d2` | 1 / 2 heads, weight 0.3, heads' loss chunked (`mtp_ce_chunk` 4,096) |
| `mtp-d1-w01` | 1 head, weight 0.1, heads' loss chunked |

Metrics: val, and for the freeze arms the routing fluctuation between consecutive evaluations (`evals.churn`, `evals.churn_slot` in the run file). Cost: in this small model the output head (vocabulary 50,304 x width 384) is larger than the trunk's active non-embedding weights, so each MTP head adds about 44% to the analytic training FLOPs per token (`counts()['flops_per_token_train']`), 57% for one head and 114% for two once the heads' loss is chunked (the chunk recomputes the logits in backward); the handbook's 7% to 37% are for much larger models. Wall time is not measured yet. Each head's fp32 logits are 32 x 1,024 x 50,304 x 4 B = 6.15 GiB, against a 55.2 GiB peak for the control on an 80 GiB card, which is why the head loss is chunked; the peak is estimated, not measured. Study [#16](https://github.com/sourav-dhar/moe-lab/issues/16).

## How to read the result

Freeze: the fluctuation after the switch should be clearly below the control's at the same checkpoint. Win: val within 0.09 of the control or better. Loss: worse by more than 0.09 on both seeds. MTP: compare $`L_{main}`$ only (the logged `loss` and the evaluation loss), never the weighted total; the extra cost is compute, so also state the tokens per second.

Pass rule (all studies): a loss difference counts only if |Δval| > 0.09 and both seeds agree in sign (seed noise at 30M tokens is 0.03 to 0.09); a mechanism metric (MaxVio, dead experts, GPUs per token, …) counts if it changes at least 2× on both seeds; anything else is reported as *inconclusive*.

## Status

**Not run yet ([open issue #16](https://github.com/sourav-dhar/moe-lab/issues/16)).** The code, tests and arms exist; no arm has been trained. Not implemented: StableMoE's distillation of a word-embedding router (stage 1) and its distilled-router stage 2. This page is the pre-registration of what will be tested; it is updated with the results PR.

## Read further

- StableMoE [2204.08396](https://arxiv.org/abs/2204.08396); DeepSeek-V3 [2412.19437](https://arxiv.org/abs/2412.19437) section 2.2; [Hugging Face MoE handbook](https://huggingface.co/spaces/huggingface/moe-blogpost) section 3.6 (MTP); digest [`03_experts_layout_training.md`](../../references/hf-moe-blogpost-digest/03_experts_layout_training.md). Papers: [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md), [`papers/deepseek/INDEX.md`](../../papers/deepseek/INDEX.md).
- Papers: local library in [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
