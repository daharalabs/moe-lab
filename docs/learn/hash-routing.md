# Hash routing

*Study [#10](https://github.com/daharalabs/moe-lab/issues/10). Part of the [technique guide](README.md).*

## The idea in one paragraph

A router that learns nothing: the expert for a token is decided by a fixed hash of its token id, the same every time. It is a surprisingly strong baseline and it answers how much of an MoE's benefit comes from having *different parameters for different tokens* rather than from *learning which tokens go where*.

## How it works

The proposed router (`router='hash'`, `hash_seed`) holds a table of shape [vocabulary, k] of distinct experts and gives each chosen expert the weight `route_scale/k`; balance is forced to none because no bias can rebalance a table. Megatron's placeholder table is round-robin, $\text{table}[t][j]=(t+j)\bmod E$.

Worked example (verified), $E=8$, $k=2$: token ids 5, 6, 7 map to experts $[5,6]$, $[6,7]$, $[7,0]$. The same token always gets the same experts, in every layer that uses the table. Load follows token frequency: common tokens (Zipf) overload their experts, so a high MaxVio is expected.

## Why it might help and when it fails

Hash Layers matched Switch and BASE up to 4.5B parameters (Roller et al.); Clark et al. found hash best with a single MoE layer but it stopped improving as more layers became MoE while the learned router kept improving (handbook 3.2). A random table matched a frequency-balanced one on perplexity, and clustering embeddings was clearly worse. DeepSeek-V4 hashes its first 3 MoE layers. It cannot adapt to context, so it should plateau.

## What moe-lab tests

Arms `rt-hash`, `rt-hash-s1` (seed 1), 30M tokens, about USD 0.8. Fields `router='hash'`, `hash_seed`; `GPT.hidden` passes token ids. Compared with `bal-bias`. Study [#10](https://github.com/daharalabs/moe-lab/issues/10).

## How to read the result

Win for hash: val within 0.09 of `bal-bias` on both seeds (publishable either way). Loss: hash worse by more than 0.09 on both seeds, showing that learned routing matters. Mechanism: MaxVio will be large; topic mutual information near zero by construction, so it is not a metric to compare.

Pass rule (all studies): a loss difference counts only if |Δval| > 0.09 and both seeds agree in sign (seed noise at 30M tokens is 0.03 to 0.09); a mechanism metric (MaxVio, dead experts, GPUs per token, …) counts if it changes at least 2× on both seeds; anything else is reported as *inconclusive*.

## Status

**Results in [PR #38](https://github.com/daharalabs/moe-lab/pull/38)** (open, not merged). Inconclusive on loss (+0.070, +0.045 vs bal-bias) and on MaxVio; 2.8x and 2.4x faster, a mechanism change. Seed wave (pre-registered, 5 seeds): hash is slightly worse than bal-bias, +0.045 [+0.010, +0.080], an effect. Details are in the PR's results comment.

## Read further

- Hash Layers [2106.04426](https://arxiv.org/abs/2106.04426) section 3; [Hugging Face MoE handbook](https://huggingface.co/spaces/huggingface/moe-blogpost) section 3.2; digest [`02_router_routing_balancing.md`](../../references/hf-moe-blogpost-digest/02_router_routing_balancing.md). Papers: [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
- Papers: local library in [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
