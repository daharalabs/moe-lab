# Balancer shootout

*Study [#20](https://github.com/daharalabs/moe-lab/issues/20). Part of the [technique guide](README.md).*

## The idea in one paragraph

Several balancers exist besides the auxiliary loss and the sign-update bias. **Quantile balancing** solves for each expert's bias directly from the batch so that exactly its share of tokens beats the threshold. A **linear** update moves the bias in proportion to the load error rather than by a fixed step. A **forced-even** control sets the logits to random noise so load is perfectly even: it is never trained with, it only measures how fast the hardware could go with perfect balance.

## How it works

Sign update (existing): $b_i\leftarrow b_i+u\,\text{sign}(\bar T-T_i)$. Linear update: step proportional to $(\bar T-T_i)$. Quantile (digest 02, 3.3): per micro-batch, a token's threshold $\alpha_t$ is the $(k+1)$-th largest of $s_t-\beta$; each expert's $\beta_i$ is the $(N k/E+1)$-th largest over tokens of $s_{t,i}-\alpha_t$; average $\beta$ over micro-batches, optionally with an EMA, recentre, and select by top-$`k`$ of $s-\beta$.

Worked example (verified, my one-pass reading of that recipe, not a published number): 6 tokens, 3 experts, $k=1$, scores [[.9,.05,.05],[.8,.1,.1],[.7,.2,.1],[.6,.3,.1],[.2,.5,.3],[.1,.2,.7]]. Plain top-1 loads: $[4,1,1]$ (MaxVio 1.0). One quantile pass gives $\beta=[0.333,-0.167,-0.167]$ and loads $[3,2,1]$; the real method iterates and averages and aims at $[2,2,2]$.

With loads $[40,30,20,10]$ and $u=0.001$: sign steps $[-0.001,-0.001,+0.001,+0.001]$, linear (relative error times $u$) $[-0.0006,-0.0002,+0.0002,+0.0006]$.

## Why it might help and when it fails

Jin et al. (19B, 768 experts) report quantile balancing balances sooner than sign update at about the same loss, with average MaxVio halved; Neitemeier et al. (7.5B, one seed) report 139 TFLOP/s for quantile against 125 aux and 99 bias-only, while quantile had the highest training loss, so a speed lead is not quality. Megatron constraints: no aux loss, no router fusion, no group-limited routing. Caveat: the handbook's hidden local imbalance (global MaxVio 0.92 but worst-layer local 5.96).

## What moe-lab tests

About 10 arms × 2 seeds (about USD 8): `balance='quantile'` (lagged single Eq. 2 update, applied at the next step; causal) and `balance='quantile_oracle'` (same-batch solve, non-causal ceiling), each with optional EMA, `bias_update='linear'` (at gamma 3e-3 and at the baseline's 1e-3), a forced-even control (random logits), sigmoid+aux and softmax+z-loss (the repo's z-loss result is only on sigmoid+bias). Metrics: MaxVio, dead experts, tokens/s against the forced-even ceiling, val. Study [#20](https://github.com/daharalabs/moe-lab/issues/20).

## How to read the result

Mechanism win: MaxVio falls at least 2x on both seeds against `bal-bias`. Speed: report tokens/s as a fraction of the forced-even ceiling. Loss: only a difference above 0.09 on both seeds counts; the digest's own runs show speed without quality.

Pass rule (all studies): a loss difference counts only if |Δval| > 0.09 and both seeds agree in sign (seed noise at 30M tokens is 0.03 to 0.09); a mechanism metric (MaxVio, dead experts, GPUs per token, …) counts if it changes at least 2× on both seeds; anything else is reported as *inconclusive*.

## Status

**Results in Part II of the README.** The lagged (causal) quantile balancer is inconclusive on loss against sign bias (Δval +0.040 / +0.032) but cuts MaxVio 9.5× and 11.3×; the same-batch oracle is a non-causal ceiling, not a method; softmax + aux + z-loss loses to sign bias.

## Read further

- Exact Quantile Balancing [2609.28053](https://arxiv.org/abs/2609.28053); ID Balancing / PID [2609.39137](https://arxiv.org/abs/2609.39137); DeepSeek aux-loss-free [2408.15664](https://arxiv.org/abs/2408.15664); ST-MoE [2202.08906](https://arxiv.org/abs/2202.08906); [Hugging Face MoE handbook](https://huggingface.co/spaces/huggingface/moe-blogpost) section 3.3; digest [`02_router_routing_balancing.md`](../../references/hf-moe-blogpost-digest/02_router_routing_balancing.md).
- Papers: local library in [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
