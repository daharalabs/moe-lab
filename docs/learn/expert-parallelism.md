# Expert parallelism

*Study [#24](https://github.com/daharalabs/moe-lab/issues/24), [#25](https://github.com/daharalabs/moe-lab/issues/25), [#26](https://github.com/daharalabs/moe-lab/issues/26). Part of the [technique guide](README.md).*

## The idea in one paragraph

With many experts the weights do not fit on one GPU, so each GPU keeps a slice of the experts (**expert parallelism**, EP). Every token still needs its chosen experts, wherever they live, so each layer does an **all-to-all**: every GPU sends each of its tokens to the GPUs holding that token's experts (dispatch), the experts compute, and a second all-to-all returns the results (combine). The slowest GPU decides the speed, which is why balance, placement, overlap and communication volume all matter.

## How it works

Bytes moved (`moelab.theory.all_to_all_bytes`): $`2\,(k\,d\,b)\,N\,\frac{G-1}{G}\,L\cdot2`$ for dispatch and combine, forward and backward. For this repo's model, $k=8$, $d=384$, $b=2$ bytes, $N=1024$, $G=8$ GPUs, $L=12$ layers: 264,241,152 bytes ≈ 264 MB per 1,024-token sequence, i.e. 0.59 ms at 450 GB/s and 5.3 ms at 50 GB/s (the README's NVLink and network-card figures; computed here as a check).

Placement (verified example): 8 experts with loads $[90,80,70,60,30,20,10,5]$ on 4 GPUs, 2 each. In order, GPUs get $[170,130,50,15]$, busiest/mean $=1.86$. Pairing heavy with light (90+5, 80+10, 70+20, 60+30) gives $[95,90,90,90]$, busiest/mean $=1.04$. That is the greedy, EPLB-style idea (EPLB is DeepSeek's expert-parallel load balancer, which places heavy experts next to light ones). README measured on the real routing: GPU-level MaxVio 0.042 in order, 0.004 placed by measured load.

Capacity (per expert): $\lfloor Nk/E\cdot CF\rfloor$; for $N=1024$, $k=8$, $E=64$, $CF=1.25$ it is 160 (CF 1.0: 128); tokens beyond it are dropped.

## Why it might help and when it fails

Handbook 3.7: in one traced single-node step half the time was exposed all-to-all while the router was unbalanced, and forced-even routing ran the same step 40% faster; EP16 across two nodes ran 59% below EP8 in one node; the overlap flag alone raised throughput by up to 35% on two nodes at the cost of 5 to 10 GB reserved memory; UltraEP took busiest/mean load from 1.30 to 2.86 down to 1.01 to 1.03. Levers come from separate setups and must be tested as alternatives, not added. Node-limited routing helps bytes only with a per-node dispatcher.

## What moe-lab tests

Three linked studies. [#24](https://github.com/daharalabs/moe-lab/issues/24): a real `torch.distributed` all-to-all layer, gated by equality with the single-device layer to 1e-10 (float64, CPU, gloo, including an expert with zero tokens and capacity drops). [#25](https://github.com/daharalabs/moe-lab/issues/25): a Modal H100 benchmark at EP = 1, 2, 4, 8, overlap on/off, balanced, collapsed and forced-even routing, with measured step time, all-to-all share and tokens/s/GPU (cap \$60). [#26](https://github.com/daharalabs/moe-lab/issues/26): placement on saved checkpoints: in-order, greedy, replicated hot experts, 8 and 16 virtual GPUs, fitted on one domain and tested on another.

## How to read the result

Equality (24) is a gate, not a result. For 25, measured numbers replace the simulated ones and both are shown; a mechanism change counts at 2x on both seeds. For 26 the metric is max/mean rank load per layer; replicas of every expert must give exactly 1.

Pass rule (all studies): a loss difference counts only if |Δval| > 0.09 and both seeds agree in sign (seed noise at 30M tokens is 0.03 to 0.09); a mechanism metric (MaxVio, dead experts, GPUs per token, …) counts if it changes at least 2× on both seeds; anything else is reported as *inconclusive*.

## Status

**Results in [PR #43](https://github.com/daharalabs/moe-lab/pull/43) and [PR #47](https://github.com/daharalabs/moe-lab/pull/47)** (open, not merged). Greedy placement beats in-order on every checkpoint (single seed); replicas inconclusive. Measured on 8 GPUs, EP gave no speed-up on a balanced model and collapsed routing was the dominant cost; overlap did not help. Details are in the PR's results comment.

## Read further

- DeepSeek-V3 [2412.19437](https://arxiv.org/abs/2412.19437) section 3.2; Tutel [2206.03382](https://arxiv.org/abs/2206.03382); DeepSpeed-MoE [2201.05596](https://arxiv.org/abs/2201.05596); MegaBlocks [2211.15841](https://arxiv.org/abs/2211.15841); UltraEP [2606.04101](https://arxiv.org/abs/2606.04101); [Hugging Face MoE handbook](https://huggingface.co/spaces/huggingface/moe-blogpost) sections 3.7 and 4.3; digest [`04_systems_ep_serving.md`](../../references/hf-moe-blogpost-digest/04_systems_ep_serving.md). Papers: [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
- Papers: local library in [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
