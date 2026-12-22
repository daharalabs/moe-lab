# Dispatch backends and capacity

*Study [#28](https://github.com/daharalabs/moe-lab/issues/28). Part of the [technique guide](README.md).*

## The idea in one paragraph

After routing, each expert has a different number of tokens. The code must run a matrix multiply per expert. A **loop** does one multiply per expert; a padded **bmm** pads every expert to one size and runs a single batched multiply; a **grouped GEMM** runs all the uneven multiplies in one kernel. Which is fastest depends on how even the load is and how many experts there are.

## How it works

Capacity: $\lfloor Nk/E\cdot CF\rfloor$ tokens per expert (`moelab.theory.capacity`). Example (verified): $N=1024$, $k=8$, $E=64$: CF 1.0 gives 128 slots per expert, 1.25 gives 160. If the busiest expert has 640 tokens, a bmm padded to the busiest expert computes $`64\times640=40{,}960`$ slots for 8,192 real assignments, 5x the useful work, which is why this repo's padded backend falls back to the loop when load is uneven (README, *what went wrong*).

## Why it might help and when it fails

README: fixed shapes with capacity ran 1.35x faster than dropless on one GPU; collapsed and freshly upcycled runs ran 2 to 3x slower because uneven load defeats padding; the first 25x slowdown was cuBLAS searching an algorithm for every new shape. Handbook 3.7.C: capacity factor 1 raised throughput 18% in one NVIDIA upcycling run (463 against 392 TFLOP/s/GPU), but dropless kept lower loss (Pangu: about 6 to 8% tokens dropped at CF 1.5).

## What moe-lab tests

One benchmark wave, about USD 3: loop vs bmm vs gmm under balanced, collapsed and forced-even routing, capacity factor padding, $E\in\{16,64,256\}$; tokens/s, TFLOP/s, peak GiB; a test that the backends agree numerically. Study [#28](https://github.com/daharalabs/moe-lab/issues/28).

## How to read the result

A speed difference of at least 2x on both seeds counts as a mechanism result. Correctness (all backends equal) is a gate. Loss is not the metric here.

Pass rule (all studies): a loss difference counts only if |Δval| > 0.09 and both seeds agree in sign (seed noise at 30M tokens is 0.03 to 0.09); a mechanism metric (MaxVio, dead experts, GPUs per token, …) counts if it changes at least 2× on both seeds; anything else is reported as *inconclusive*.

## Status

**Results in Part II of the README** (one H100, effect size against repeat ranges). bmm is 1.4× / 3.5× / 10.2× faster than the loop at 16 / 64 / 256 experts; gmm 1.28× to 1.57× faster than bmm where it ran; a capacity factor is cheaper only where it drops tokens; recompute costs step time.

## Read further

- MegaBlocks [2211.15841](https://arxiv.org/abs/2211.15841); [Hugging Face MoE handbook](https://huggingface.co/spaces/huggingface/moe-blogpost) sections 3.7.P and 3.7.C; digest [`04_systems_ep_serving.md`](../../references/hf-moe-blogpost-digest/04_systems_ep_serving.md). Papers: [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
- Papers: local library in [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
