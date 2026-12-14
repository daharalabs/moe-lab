<p align="center"><picture><source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="docs/art/masthead-narrow-dark.svg"><source media="(max-width: 640px)" srcset="docs/art/masthead-narrow-light.svg"><source media="(prefers-color-scheme: dark)" srcset="docs/art/masthead-dark.svg"><img src="docs/art/masthead-light.svg" alt="moe-lab, Issue 01: One Becomes Many. A dense GPT, cut open and rebuilt as experts seven ways, then balanced, grown and dissected." width="100%"></picture></p>

<p align="center">
<a href="https://github.com/sourav-dhar/moe-lab/actions/workflows/ci.yml"><img src="https://github.com/sourav-dhar/moe-lab/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI status"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/licence-MIT-1c1a16" alt="MIT licence"></a>
<a href="https://sourav-dhar.github.io/moe-lab/"><img src="https://img.shields.io/badge/companion%20site-GitHub%20Pages-a8321f" alt="Companion site on GitHub Pages"></a>
<a href="https://github.com/sourav-dhar/moe-lab/actions/workflows/site.yml"><img src="https://github.com/sourav-dhar/moe-lab/actions/workflows/site.yml/badge.svg?branch=main" alt="Site checks status"></a>
</p>

<p align="center"><picture><source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="docs/art/stats-narrow-dark.svg"><source media="(max-width: 640px)" srcset="docs/art/stats-narrow-light.svg"><source media="(prefers-color-scheme: dark)" srcset="docs/art/stats-dark.svg"><img src="docs/art/stats-light.svg" alt="Headline numbers: 4.4555 validation loss of the dense model at 50M tokens; -0.310 for Muon against AdamW at the same learning rate (seed 0); 6.12x imbalance excess cut by greedy placement on Qwen4-35B-A3B; -33% tokens per second per GPU with 8-way expert parallelism on the small shape (H200)." width="100%"></picture></p>

> [!NOTE]
> **How to read this.** Part I follows one dense model through seven conversions, sixteen balancers and eight growths (plus a no-growth control); Part II tests routing, balancing and layout under one pass rule, plus expert parallelism on 8 GPUs. The [companion site](https://sourav-dhar.github.io/moe-lab/) draws every chart from the logs and has the training runs in motion; the sections below keep the full numbers.

> [!IMPORTANT]
> **Caveats that travel with the numbers.** All but 10 of the 139 training runs (115 in the main study, 24 in the [seed wave](#seed-wave-five-seeds-for-the-pre-registered-comparisons)) used an H100 80GB; those 10 (the two softmax + z-loss shootout runs, `df-alt-s1`, the 128×64 and 256×32 granularity arms on both seeds, and `shared-rs1` seeds 2 to 4) and the expert-parallel and Qwen4 measurements used an H200 (the 10 runs of the expert-choice and ReMoE wave all used an H100, spread over three Modal workspaces whose rates differ); the Qwen4-35B-A3B checkpoint is the FP8 one; most Part II comparisons use two seeds with a seed noise of 0.03 to 0.09 at 30M tokens, and a difference only counts under the [pass rule](#part-ii--phase-2-studies).

<details>
<summary><b>Four mechanisms, in motion</b> (animated diagrams: token to router to experts, the bias balancer, all-to-all, quantile balancing)</summary>

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/explainer-router-dark.svg"><img src="docs/media/explainer-router-light.svg" alt="A token enters the router, which scores 64 experts and sends it to the 8 highest." width="100%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/explainer-bias-dark.svg"><img src="docs/media/explainer-bias-light.svg" alt="Eight expert load bars start uneven; the bias balancer nudges them to the even share." width="100%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/explainer-a2a-dark.svg"><img src="docs/media/explainer-a2a-light.svg" alt="Eight GPUs exchange token copies in dispatch and results in combine." width="100%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/explainer-quant-dark.svg"><img src="docs/media/explainer-quant-light.svg" alt="A quantile cut-off admits exactly an even share of the tokens." width="100%"></picture>
</p>

<p align="center"><sub><i>In order: a token meets the router, which keeps the 8 highest of 64 experts; the bias balancer moves each expert's bias against its load; dispatch and combine between 8 GPUs; a quantile cut-off admits exactly an even share.</i></sub></p>
</details>

<details>
<summary><b>Training in motion</b> (expert load, every layer, three balancers on one 30M-token recipe)</summary>

<p align="center"><img src="figures/motion_balancers.gif" width="100%" alt="Expert load in every layer over training for no balancing, the sign-bias balancer and the lagged quantile balancer"></p>
<p align="center"><sub><i>Rows are the 12 layers, columns the 64 experts; pink is overloaded, white an even share, black dead. Source: <code>logs/full</code> (<code>bal-none</code>, <code>sh-linear-bias-g1e-3</code>, <code>sh-quantile-lag</code>); rebuilt by <code>tools/make_motion.py</code>.</i></sub></p>
</details>

<p align="center"><b>moe-lab</b> · a mixture-of-experts research suite · <a href="https://sourav-dhar.github.io/moe-lab/">companion site</a> · <a href="#part-ii--phase-2-studies">Part II results</a></p>

moe-lab is a small, reproducible suite for studying mixture-of-experts language models, where every number comes from a training log or a measurement file in this repository. **Part I** (the original study, starting at the title below) turns a dense 21M-active GPT into an MoE seven ways, then balances, grows and dissects it; **Part II** ([phase-2 studies](#part-ii--phase-2-studies)) tests routing, balancing, expert layout and expert parallelism under one fixed pass rule, including a benchmark on 8 GPUs.

**Contents**

| Part I · the original study | Part II · phase 2 | Everything else |
|---|---|---|
| [At a glance](#at-a-glance) · [Setup](#setup) | [Scoreboard](#scoreboard) | [Technique guide](#technique-guide) |
| [1 · The dense model](#1--the-dense-model-and-the-arithmetic) | [Global-batch balancing](#global-batch-balancing-8) · [Group-limited routing](#group-limited-routing-9) · [Hash routing](#hash-routing-10) | [What it cost](#what-it-cost) |
| [2 · The seam](#2--the-seam-every-conversion-keeps-training) | [Expert granularity](#expert-granularity-17) · [Shared experts](#shared-experts-18) · [Dense-first layers](#dense-first-layers-19) · [Expert-choice routing](#expert-choice-routing-11) · [ReMoE](#remoe-relu-routing-15) | [What went wrong](#what-went-wrong-on-the-way) |
| [3 · Balance](#3--balance-collapse-and-what-stops-it) | [Real expert parallelism: measured vs simulated](#real-expert-parallelism-measured-vs-simulated) | [The MoE layer, in brief](#the-moe-layer-in-brief) |
| [4 · Growing](#4--growing-16-experts-into-64-and-the-clone-families) · [5 · Inside the experts](#5--inside-the-experts) | [Placement and serving studies](#placement-and-serving-studies-26-27) | [Repository](#repository) · [Reproduce](#reproduce) · [References](#references) |
| [6 · Placing the experts](#6--placing-the-experts-expert-parallelism-with-real-routing) · [Published claims](#published-claims-checked) | [Honest limitations](#honest-limitations) | |

<div align="center">

# One Becomes Many

**Dense → sparse** · *A dense GPT, cut open and rebuilt as experts seven ways, then balanced, grown and dissected*

I trained a dense 21M-active GPT on 50M FineWeb-Edu tokens, turned its feed-forward network into a mixture-of-experts seven different ways, and kept every one of them training on the next 50M tokens. Then I made routers collapse and stopped them sixteen ways, grew 16 experts into 64 eight ways (plus a no-growth control), and took the trained experts apart. Every number below comes from a training log in this repo.

[**🕹️ Companion site**](https://sourav-dhar.github.io/moe-lab/) · [**📓 Notebooks**](notebooks/) · [**Training logs**](logs/full/) · [Results JSON](results/full/) · [The MoE layer](moelab/moe.py) · [The conversions](moelab/upcycle.py)

</div>

<p align="center"><img src="figures/02_takeover.gif" width="100%" alt="Animation: expert load in every layer over training for two conversions, exact slicing and drop-upcycling, one frame per logged step."></p>
<p align="center"><sub><i>Expert load in every layer while two conversions (exact slicing and drop-upcycling) train; one frame per logged step. Source: <code>logs/full</code>.</i></sub></p>

---

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/divider-dark.svg"><img src="docs/art/divider-light.svg" alt="" width="100%"></picture></p>

## At a glance

| Research question | What I measured |
|---|---|
| **Train a dense model** | A dense GPT (a pre-norm RoPE GPT whose FFN is a SwiGLU expert: 12 layers × 384, 21.2M non-embedding, 40.6M total), 50M FineWeb-Edu tokens on an H100: validation loss **4.4555**. A second seed: 4.4472. |
| **…and convert it into an MoE** | Seven conversions of the same checkpoint, all with **the same total (139.9M) and active (40.9M) size**: sparse upcycling (copy, top-1), Switch's gate, exact slicing (64 × 128, top-8), slicing without the routed scaling factor, random partition, drop-upcycling (r = 0.5), and shared + routed. Exact conversions reproduce the dense loss **to the fourth decimal** at step 0 (4.4555 → 4.4555). |
| **Show they continue to train and reduce loss** | **Every one of them did.** From 4.4555 at the seam to **4.037–4.140** at 100M tokens ([curves](#2--the-seam-every-conversion-keeps-training)). Even the conversion that jumped to **8.50** at step 0 fell to 4.54 within 100 steps and was back under the dense loss (4.4555) between steps 200 and 400 (4.482, then 4.420). |
| **Your call on model size and data** | FineWeb-Edu `sample-10BT`, GPT-2 BPE, 105M training tokens, every token seen once. Dense 21M active; MoE 21.5M active / 120.6M non-embedding total (5.6× sparse, between Mixtral's 3.6 and Qwen3's 9.1). |
| **Further findings** | (a) Upcycled at 2× the dense budget, the best MoE **ties** the dense model (+0.0057, +0.0054 on two seeds), while the same MoE **from scratch beats it** (−0.027): Skywork-MoE's budget rule in my own runs. (b) **An exact seam did not predict the ranking**: the no-scale conversion (jump +4.04) finished 0.047 ahead of the exact slice, one seed and under the 0.09 bar, so inconclusive; the two exact arms finished fifth and seventh of seven. (c) The renormalised top-1 copy's router got **about 1,000× less gradient** than the Switch-gated copy's (the two arms also differ in score function, routed scale and balancer, so I do not attribute it to renormalisation alone). (d) No balancing: **246 of 768 experts dead** and half the speed, yet within the seed noise (0.03–0.09) on loss; over-steering the balancer costs more. (e) The **z-loss broke a sigmoid router** that uses the bias method (+0.29). (f) Growing 16 → 64 experts with top-8 drops every token to **2.01 distinct families**, exactly as predicted; top-32 keeps the function exact and was the best upcycled run, at 4× compute. (g) Experts carry **4.5–12× more information about the kind of token than about the subject**, and a few of them produce extreme activations that matter 8× more than random ones. |

> The usual account of growing an MoE (Sparse Upcycling, Drop-Upcycling) is that it keeps what the smaller model already learned, and that the hard part is making the copies become different. I found the second half to be the whole story. Keeping what the dense model knew was easy: two of the conversions are exact (`up-copy` and `up-slice`, both ±0.0000 at the seam). Getting 64 identical-looking experts to divide the work took most of the 50M continuation tokens (MaxVio stayed above 1 for 23M to 44M of them); that is my leading explanation for the ranking, and no run isolates it.

---

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/divider-dark.svg"><img src="docs/art/divider-light.svg" alt="" width="100%"></picture></p>

## Setup

| | |
|---|---|
| **Model** | GPT, 12 layers × 384 wide × 6 heads, pre-norm **RMSNorm**, RoPE, no biases, LM head tied to the 50,304 × 384 embedding. The FFN is the standard gated expert, $E(x) = W^{down}(\text{SiLU}(W^{gate}x) \odot W^{up}x)$, **SwiGLU of width 1,024** = 8 slices of 128, the way Qwen3-30B-A3B's 6,144 = 8 × 768. 3 × 384 × 1,024 = 1.18M weights per layer, exactly a standard 4×-wide GELU MLP. |
| **MoE** | 64 experts × 128 wide, top-8 (or 8 × 1,024 top-1, or shared 512 + 60 × 128 top-4): **8× the FFN weights, the same FFN work per token**. Sigmoid scores, top-k rescaled to sum to 1, routed scaling factor where the conversion needs it, auxiliary-loss-free bias balancing (γ = 0.001) + a 1e-4 sequence-level loss, **router in fp32**, **dropless** grouped dispatch. Every choice is a config field in [`moelab/moe.py`](moelab/moe.py). |
| **Data** | FineWeb-Edu `sample-10BT`, GPT-2 BPE: **105M training tokens** and 2M held-out tokens from separate documents, cut into 1,025-token windows and shuffled once with a fixed seed. |
| **The token clock** | Every run lives on one clock from 0 to 100M. Dense: 0 → 50M. Every conversion: 50M → 100M, **on the windows that come next**, so no token is ever seen twice and every arm sees the same tokens. LR: warmup-stable-decay (2M warmup, flat 2e-3, linear decay over 85–100M to 10%); a continuation re-warms over 1M tokens because it starts with a fresh AdamW. The dense control restarts the same way (and `dense-full`, trained straight through, shows the restart costs **0.002**). |
| **Training** | AdamW (0.9, 0.95), clip 1.0, batch 32 × 1,024, bf16 autocast with an fp32 residual stream, weight decay 0, dropout 0. |
| **Evaluation** | 0.5M held-out tokens every 2.5M; 2M held-out tokens at the end and **at the seam before the first update**; and at steps 1, 2, 5, 10, 20, 50, 100, 200, 400 after the seam. |
| **Hardware** | Modal **H100 80GB**, torch 2.8 (10 of the 139 training runs ran on an H200, see [Honest limitations](#honest-limitations)). The fine-grained MoE needs 55–59 GiB at batch 32; an A100-40GB ran out of memory (see [what went wrong](#what-went-wrong-on-the-way)). |
| **Notebooks** | [01 dense and the arithmetic](notebooks/01_dense_and_the_arithmetic.ipynb) · [02 the seam](notebooks/02_the_seam.ipynb) · [03 balance](notebooks/03_balance.ipynb) · [04 growing](notebooks/04_growing.ipynb) · [05 inside the experts](notebooks/05_inside_the_experts.ipynb), executed, with outputs |
| **Training logs** | [`logs/full/`](logs/full/): the console log (`.log`) and one JSON line per 10 steps (`.jsonl`) with the loss, auxiliary loss, LR, grad norm, router grad norm, and **for every MoE layer the load of every expert**, MaxVio, dead experts, router entropy, z and dropped share. |

---

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/divider-dark.svg"><img src="docs/art/divider-light.svg" alt="" width="100%"></picture></p>

## 1 · The dense model, and the arithmetic

The Qwen3-30B-A3B accounting (total vs active parameters, training state, FLOPs, all-to-all), as functions in [`moelab/theory.py`](moelab/theory.py) and checked by the tests (30.53B total, 3.35B active, 455 GiB of training state, 20.1 GFLOP per token, 45.1 GB of all-to-all, 87.4 GiB per B200), and the same arithmetic at this repo's scale:

| | total | active | non-embedding total ÷ active | FLOP / token | training state |
|---|--:|--:|--:|--:|--:|
| dense (SwiGLU 1,024) | 40.6M | 40.6M | 1.0 | 300M | 0.60 GiB |
| **MoE 64 × 128, top-8** | **139.9M** | **40.9M** | **5.6** | 302M | 2.09 GiB |
| MoE 8 × 1,024, top-1 | 139.7M | 40.6M | 5.6 | 300M | 2.08 GiB |
| MoE shared 512 + 60 × 128, top-4 | 139.9M | 40.8M | 5.6 | 302M | 2.09 GiB |
| dense 8× wide (SwiGLU 8,192) | 139.7M | 139.7M | 1.0 | 894M | 2.08 GiB |

<p align="center"><img src="figures/01_accounting.png" width="85%" alt="Stacked bars of parameters per model: the dense model stores and uses 41M; the three MoE variants store 140M and use 41M per token; the 8 times wide dense model stores and uses 140M."></p>

**What a step costs.** On paper the MoE does the dense model's FLOPs. On one H100 it trains at **72–150k tokens/s against the dense model's 350k**. The difference is the dispatch machinery (MegaBlocks-style grouped dispatch, expert-parallel all-to-all) run on one GPU: route 32,768 tokens, sort 262,144 (token, expert) assignments, gather, run 64 small matmuls, scatter back. None of that is matrix math. And when the load is uneven, every padded expert block grows to the busiest expert's size: the collapsed runs ran at **48k**, the capacity-factor runs, whose shapes never change, at **186k**.

<p align="center"><img src="figures/01_dense.png" width="90%" alt="Two panels, training loss (smoothed) and validation loss against tokens up to 100M, for four dense runs: dense, dense seed 1, dense without restart and dense 8 times wide; the cut is marked at 50M tokens."></p>

---

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/divider-dark.svg"><img src="docs/art/divider-light.svg" alt="" width="100%"></picture></p>

## 2 · The seam: every conversion keeps training

At 50M tokens the dense model scores **4.4555**. Each conversion starts from that checkpoint:

| arm | how the experts start | val at the seam | jump | val at 100M | vs dense continued |
|---|---|--:|--:|--:|--:|
| `dense-cont` | no conversion, the control | 4.4555 | — | **4.0308** | — |
| `up-copy` | 8 full copies, top-1, renormalised | 4.4555 | **±0.0000** | 4.1404 | +0.110 |
| `up-copy-switch` | 8 copies, Switch's un-normalised gate | 4.4582 | +0.0026 | 4.1199 | +0.089 |
| `up-slice` | 8 clones of each 128-neuron slice, top-8, scale ×8 | 4.4555 | **±0.0000** | 4.0913 | +0.060 |
| `up-slice-noscale` | the same, **without** the routed scaling factor | 8.4994 | **+4.0439** | 4.0439 | +0.013 |
| `up-partition` | every expert a random 128 of the 1,024 neurons | 4.8430 | +0.3875 | 4.0499 | +0.019 |
| `up-drop` | slice, then half of every expert redrawn (r = 0.5) | 5.4908 | +1.0353 | 4.0681 | +0.037 |
| `up-shared` | random half → shared expert; other half → 60 routed, top-4 | 4.6207 | +0.1651 | **4.0365** | **+0.006** |
| `moe-scratch` | the same 64 × 128 MoE from random weights, 0 → 100M | — | — | **4.0022** | −0.0266 vs `dense-full` |
| `dense-full` | dense, 0 → 100M, no restart | — | — | 4.0288 | |
| `dense-wide` | dense with an 8× wider FFN (= the MoE's total, 3.4× its compute) | — | — | 3.9686 | |

<p align="center"><img src="figures/02_seam.png" width="100%" alt="Two panels. Left: validation loss in the first 400 optimizer steps after each conversion, on a log step axis. Right: the loss jump at the conversion before any update; dense continued, the 8x1024 copy and the slice conversion are exact, slice without the scaling factor jumps by 4.04."></p>
<p align="center"><sub><i>Validation loss in the first 400 optimizer steps after each conversion. Source: <code>logs/full</code>.</i></sub></p>
<p align="center"><img src="figures/02_curves.png" width="100%" alt="Two panels: validation loss on one token clock from 0 to 100M with the dense run up to 50M and every conversion after it, and the same curves zoomed from 50M to 100M, with the LR-decay window shaded."></p>
<p align="center"><sub><i>Validation loss for every conversion on one token clock, from the seam at 50M to 100M tokens. Source: <code>logs/full</code>.</i></sub></p>

**Answer.** Every conversion kept training, and every one reduced the loss: from 4.4555 at the seam to between **4.0365 and 4.1404** at 100M. The conversions that broke the function healed fast: drop-upcycling was back to 4.58 after 100 steps, the no-scale slice from 8.50 to 4.54.

### What I learned at the seam

**1 · Exactness at step 0 did not predict the ranking at 100M.** `up-slice` (exact) ended at 4.0913; the same experts without the scaling factor, starting four nats (loss units) worse, ended at **4.0439**. That is one seed and a gap of 0.047, under the 0.09 bar, so by the pass rule it is inconclusive: I cannot say the no-scale arm is better. What the table does show, on one seed, is that the two exact arms (`up-copy`, `up-slice`) finished seventh and fifth of seven and that the order at 100M is largely the reverse of the order at step 0. The pairs I repeated on a second seed (`up-shared`, `dense-cont`) agreed to within 0.001, so the gap may be real, but this pair needs its own repeat before it counts.

**2 · Why: the clones have to be pulled apart, and the bias balancer is slow at it.** In `up-slice` all 8 clones of a slice are identical and the router starts at zero, so a tie-break sends every token to clone 0 of each slice. 56 of the 64 experts start with no tokens. The bias method raises an idle expert's selection score by 0.001 per step, and the layer-averaged MaxVio first fell below 1 only **23M to 44M tokens into the 50M continuation** for the fine-grained conversions (no-scale slice at 72.9M, drop at 85.1M, partition and exact slice at 86.4M, shared at 94.2M). For most of the continuation the MoE was effectively a dense model with spare parts. One possible reason the no-scale arm did well: its experts start at 1/8 strength, which acts like a smaller expert learning rate; the runs in point 7 are consistent with that for `up-slice` (-0.036 at 1e-3, one seed) but none isolates it.

<p align="center"><img src="figures/02_inside.png" width="100%" alt="Three panels over tokens after the seam: router gradient norm, mean cosine similarity between the clones of one slice, and MaxVio averaged over layers, for the conversions."></p>

**3 · Renormalised top-1 cuts the router off from the language loss.** With one expert per token and weights rescaled to sum to 1, that weight is always exactly 1, so the language loss has no path to the router ([test](tests/test_moe.py)). The `up-copy` router gradient sat at **10⁻⁴, a thousand times below** the Switch-gated copy's 10⁻¹; only the tiny sequence-level balance loss moved it. The two arms also differ in score function, routed scale and balancer (the Switch arm adds an auxiliary loss that feeds the router), so the ratio shows the router was starved but cannot attribute it to renormalisation alone. I do not attribute `up-copy`'s last place (+0.110) to it. Switch Transformer's un-normalised gate gives up exactness (+0.0026 at the seam) and lets the router learn (+0.089).

**4 · Copies diverge on their own.** Even the router-starved copies did not stay identical: their mean cosine similarity fell from 0.96 to **0.71**, because each copy was trained on different tokens. Drop-upcycled clones started at 0.25 and stayed low (0.17).

**5 · The upcycling budget rule, in my runs.** This setup sits exactly on Skywork-MoE's line: the MoE phase costs as much as the whole dense phase, 2×. There the best upcycled MoE only **ties** the dense model trained on the same tokens, while the **same MoE trained from scratch beats the dense model by 0.027** at the same active compute. It is not ahead all the way: it trails the dense model by up to 0.16 for most of the run, draws level at 72.5M tokens, overtakes it at 75M, and widens the lead through the learning-rate decay (−0.012 at 85M, −0.027 at 100M). The MoE's extra capacity pays only once it has seen enough tokens, which is OLMoE's catch-up observation at small scale. The total-parameter-matched dense model, at 3.4× the compute, reaches 3.9686; the from-scratch MoE recovers **44% of that gap at 1× compute**.

<p align="center"><img src="figures/02_scratch.png" width="80%" alt="Validation loss against tokens for dense without restart, the MoE trained from scratch, dense 8 times wide, the shared plus routed upcycle and dense continued; the scratch MoE ends at 4.0022 and the upcycle at 4.0365."></p>

**6 · Is the gap real?** The best conversion and the dense control were repeated from a second dense seed:

| | seed 0 | seed 1 |
|---|--:|--:|
| `up-shared` | 4.0365 | 4.0370 |
| `dense-cont` | 4.0308 | 4.0316 |
| **gap** | **+0.0057** | **+0.0054** |

The dense control differs by 0.0007 between seeds, and the gap is the same to within 0.0003. The tie is real: at this budget the upcycled MoE is 0.005 behind, not ahead.

**7 · Tune both sides.** Every arm above re-warmed to the dense model's peak learning rate, 2e-3. The no-scale slice, whose experts move the output 8× less per update, beat the exact slice, which suggested the upcycled experts want a smaller step. A comparison means nothing until both sides are tuned, so the dense control and two conversions were rerun at 1e-3 and 5e-4:

| arm | lr 2e-3 | lr 1e-3 | lr 5e-4 |
|---|--:|--:|--:|
| `dense-cont` | **4.0308** | 4.0502 | 4.0922 |
| `up-slice` | 4.0913 | **4.0552** | 4.0893 |
| `up-shared` | **4.0365** | 4.0376 | 4.0831 |

The hypothesis was half right. A smaller step helped exactly the arm whose clones were stuck: the exact slice gained **0.036** at 1e-3, and at 5e-4 its MaxVio fell below 1 almost at once and it trained 2.4× faster (169k vs 72k tok/s), because the bias balancer outpaced a slower-learning router. The dense model and the best conversion both wanted 2e-3. **Tuned against tuned, the best upcycled MoE still ties the dense model (+0.0057)**, so the conclusion of point 5 stands.

<p align="center"><img src="figures/02_lr.png" width="60%" alt="Validation loss at 100M tokens against the peak learning rate after the seam, for dense continued, the slice conversion and the shared conversion."></p>

---

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/divider-dark.svg"><img src="docs/art/divider-light.svg" alt="" width="100%"></picture></p>

## 3 · Balance: collapse, and what stops it

Seventeen MoEs trained **from scratch for 30M tokens**, changing one thing at a time.

<p align="center"><img src="figures/03_collapse.gif" width="100%" alt="Animation: expert load over training with no balancing, with a Switch-style auxiliary loss, and with the bias method plus a sequence loss."></p>
<p align="center"><sub><i>Expert load with no balancing, with a Switch-style auxiliary loss, and with the bias method plus a sequence loss. Source: <code>logs/full</code>.</i></sub></p>

| run | val | MaxVio | dead (of 768) | router entropy | dropped | tok/s |
|---|--:|--:|--:|--:|--:|--:|
| no balancing, softmax | 4.6670 | **6.19** | **246** | 2.41 | — | 47,650 |
| no balancing, sigmoid | 4.6540 | 5.75 | 112 | 3.33 | — | 48,486 |
| Switch aux α = 0.1 | 4.7187 | 0.11 | 0 | 3.81 | — | 128,088 |
| Switch aux **α = 0.01** | 4.7074 | 0.21 | 0 | 3.22 | — | 137,185 |
| Switch aux α = 0.001 (Qwen3's value) | 4.6393 | 0.92 | 0 | 3.14 | — | 132,935 |
| aux, counted per sequence | 4.7959 | 0.23 | 0 | 3.48 | — | 139,320 |
| aux, counted per 4 sequences | 4.6699 | 0.27 | 0 | 3.54 | — | 142,246 |
| bias γ = 1e-3 | 4.6067 | 1.07 | 2 | 3.62 | — | 62,802 |
| **bias γ = 1e-3 + seq 1e-4** (DeepSeek-V3 recipe) | 4.6569 | 0.39 | 0 | 3.69 | — | 103,028 |
| bias γ = 1e-2 + seq 1e-4 | 4.7899 | 0.08 | 0 | 3.60 | — | 134,320 |
| bias, softmax scores | 4.6623 | 0.16 | 0 | 2.77 | — | 121,848 |
| capacity factor 1.0 | 4.6748 | 0.23 | 0 | 3.45 | 4.6% | 186,079 |
| capacity factor 1.25 | 4.6556 | 0.22 | 0 | 3.42 | 0.3% | 177,950 |
| + z-loss 1e-3 | **4.9426** | 0.21 | 0 | 2.99 | — | 97,831 |
| router in bf16 | 4.6248 | 0.34 | 0 | 3.71 | — | 123,305 |
| router init at 0.02 (not Switch's ⅒) | 4.6004 | 0.30 | 0 | 3.68 | — | 123,406 |
| *dense, same tokens* | *4.6724* | | | | | *349,330* |

The MaxVio, dead, router-entropy and dropped columns are means over the last 10% of training (the last 9 of the 92 logged values). The Part II tables below use the mean of the last 20 logged values instead, so the same run reads differently there (for example `bal-bias-seq` is 0.39 here and 0.53 in Part II); compare within a table, not across.

**First, the noise floor.** Three recipes were trained again from a second initialisation (same data order):

| recipe | seed 0 | seed 1 | spread |
|---|--:|--:|--:|
| bias γ = 1e-3 | 4.6067 | 4.5974 | 0.009 |
| bias + seq 1e-4 | 4.6569 | 4.6852 | 0.028 |
| aux α = 0.001 | 4.6393 | 4.7265 | **0.087** |

A from-scratch MoE at 30M tokens moves by **0.03–0.09 between seeds alone**, so most of the loss differences in the table above are not evidence, and I only read the large effects from the losses. The routing mechanics (dead experts, MaxVio, entropy, drops, speed) differ by far more than their noise, and they are where this section's findings are.

<p align="center"><img src="figures/03_collapse.png" width="100%" alt="Three panels over 30M tokens for the balancing variants and dense: MaxVio averaged over 12 layers, dead experts out of 768, and validation loss."></p>

**Collapse is real, and it keeps going.** With no balancing the softmax router left **246 of 768 experts dead** (mean of the last 9 logged values, the last 10% of training; the very last log reads 258, the mean of the last twenty 236), and the count was *still rising* at 30M tokens (from about 145 at 13M); the sigmoid router left 112. Their losses sit inside the noise band of the balanced runs. At this budget collapse costs **parameters and throughput** (48k vs 103–137k tokens/s, because the busiest expert sets the size of every padded block), not measurable quality: the 8 experts a token still gets are enough for 30M tokens.

**Balancing too hard costs quality, and it is the one balancing effect above the noise.** A bias step of 1e-2 over-steers: MaxVio 0.08, and **+0.13 to +0.18** against γ = 1e-3. Switch's auxiliary loss at α = 0.01 and 0.1 sits at the bad end of the balanced runs (4.707, 4.719), but α = 0.001's two seeds (4.639, 4.727) straddle it, so Switch's "large α hurts perplexity" is suggested here, not shown.

**The z-loss broke the router.** On a sigmoid router with the bias method, ST-MoE's z-loss (designed for softmax routers) pushed every logit strongly negative (z from 17 to **0.2**). The scores shrank to about 0.02, the bias balancer's fixed 0.001 steps became comparable to the scores themselves, and **the bias, not the router, chose the experts**. Loss **+0.29**, three times the seed spread and the worst run in the study. Two recipes that each work alone do not compose.

**Scope (global-batch balancing, Qwen).** Counting the Switch loss over each sequence forces every sequence to use every expert: within-sequence expert entropy **0.993**, against 0.988 over groups of 4 sequences, 0.984 over the whole batch, and 0.72 with no balancing. That is the mechanism the Qwen team blamed for blocking specialisation, measured directly. Its loss (+0.089 against whole-batch) is at the edge of the noise.

**Capacity (GShard, Switch, MegaBlocks).** Factor 1.0 still dropped 4.6% of (token, expert) assignments at the end of training and factor 1.25 dropped 0.3% (means over the last 10% of training, the last 9 of 92 logged values, the same window as the table's MaxVio, dead-expert and entropy columns; the very last log alone reads 3.9% and 0.2%, the mean of the last twenty 5.4% and 0.5%, and the share was still falling at 30M tokens); neither ended worse than dropless (−0.033, −0.052, inside the noise), so MegaBlocks' quality gain from dropless routing does not show at 30M tokens. What capacity bought was speed: fixed shapes ran **1.35× faster** than dropless on one GPU.

**Router precision (Switch).** A bf16 router did not diverge at this scale (4.6248) and router init at the usual scale did not hurt (4.6004). Switch's instability came from a far larger model; both are within noise here.

---

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/divider-dark.svg"><img src="docs/art/divider-light.svg" alt="" width="100%"></picture></p>

## 4 · Growing: 16 experts into 64, and the clone families

Stage A converts the dense model into **16 experts × 128, top-8** (exact slicing) and trains to 75M (val **4.2894**). Then every expert is cloned 4 times into a **family**, eight ways (the ninth run, `stageA-cont`, is the no-growth control), and trained to 100M.

| run | clones start as | selection for 5M tokens | balancing | val at growth | jump | val at 100M | dead at end |
|---|---|---|---|--:|--:|--:|--:|
| `stageA-cont` | no growth: 16 experts continue | — | bias | 4.2894 | — | **4.0363** | 0 |
| `grow-clone` | exact copies | hard top-8 | bias | 5.8749 | +1.586 | 4.0961 | 0 |
| `grow-clone-prob` | exact copies | **probabilistic** | bias | 5.8749 | +1.586 | 4.1136 | 0 |
| `grow-drop` | clones 1–3 half redrawn | hard | bias | 6.2181 | +1.929 | 4.1462 | 0 |
| `grow-drop-prob` | the same | probabilistic | bias | 6.2181 | +1.929 | 4.1280 | 0.5 |
| `grow-noise` | exact, router rows perturbed | hard | bias | 5.7812 | +1.492 | 4.0899 | 0 |
| `grow-clone-nobal` | exact copies | hard | **none** | 5.8749 | +1.586 | **4.0451** | **105** |
| `grow-clone-prob-nobal` | exact copies | probabilistic | **none** | 5.8749 | +1.586 | 4.0600 | **42** |
| `grow-clone-k32` | exact copies, **top-k 8 → 32** | hard | bias | **4.2894** | **±0.0000** | **4.0238** (4× active) | |

**The prediction, before running.** With identical clones a token's top-8 no longer means "8 different experts". The 4 clones of its favourite family tie at the growth step, so top-8 takes **the 4 clones of each of its 2 best families**. A token that used 8 slices of knowledge now uses 2. Measured on the probe batch right after growth: **2.01 distinct families per token** in every k = 8 run except `grow-noise` (2.18, because its router rows were perturbed), and a jump of +1.5 to +1.9 in loss. Only top-32 (= 8 × 4) keeps every old choice, and it reproduced stage A **exactly**: 4.28943 → 4.28943. (Microsoft's Orthogonal Growth study doubled top-k when it doubled the experts; this is why.)

<p align="center"><img src="figures/04_families.png" width="100%" alt="Two panels over tokens from 75M to 100M for the eight growth arms: distinct families among a token's 8 experts, and dead experts out of 768."></p>

**Families spread out again, but never fully.** Distinct families per token recovered to **5–6 within 5M tokens** and ended at 5.9–6.6, never back to 8.

**Probabilistic selection protects clones from dying, not the loss.** Without balancing, hard top-k left **105 experts dead**; sampling the top-8 from the router's softmax for the first 5M tokens cut that to **42** (both are means of the last 20 logged values; the last log alone reads 176 and 62): the staged-growth effect at small scale. With the bias balancer on, no expert died either way, and probabilistic selection *slowed* the families' recovery during its window (3.3 vs 5.6 families per token at 80M) and ended 0.018 worse.

**Switching probabilistic selection off is a cliff.** With the bias balancer on, the step at which sampling gives way to hard top-k (80M tokens) **killed 70 clones at once**; the balancer revived them within about 5M tokens. Without balancing, dead clones kept climbing to the end (120 hard, 45 probabilistic). A sampling window needs a ramp down, not a switch.

**At equal compute, growing did not pay at this budget.** No top-8 growth beat simply continuing the 16 experts (4.0363), and none beat converting the dense model straight into 64 experts. 25M tokens is not enough to heal a +1.6 jump and then use the new capacity. The best top-8 growth was the one without balancing (4.0451), whose collapse let a few clones per family take the tokens and train as the 16 experts had. **Top-32**, which kept the function exact and let every token spread over 8.85 families, was the best upcycled run of the study (**4.0238**, −0.0125 against no growth), but it pays 4× the active compute for that.

Stage A also says something about the direct conversions: with 16 experts it was **ahead of both 64-expert conversions for the whole 50–75M stretch**. Fewer, bigger experts get going faster after a conversion; the extra experts pay later, if at all.

<p align="center"><img src="figures/04_family_loads.png" width="100%" alt="Load per expert at the end of training as a multiple of the even share, mean over layers, for the eight growth arms; colours are families and shades are clones. Dead experts in the last 200 steps: 0 for six arms, 8 and 9 for the two arms without balancing."></p>

---

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/divider-dark.svg"><img src="docs/art/divider-light.svg" alt="" width="100%"></picture></p>

## 5 · Inside the experts

All on held-out text, from the trained models of section 2 (`up-shared`, the best conversion, and `moe-scratch`).

**Kind of token, not subject (OLMoE).** The mutual information between a token's class (punctuation, digit, newline, function word, capitalised word, word start, word piece) and its experts is **4.5× (upcycled) to 12× (scratch)** the mutual information between its document's topic (math, biology, history, health, computing, physics/chemistry) and its experts. The first layer of the upcycled model carries the most (0.41). **Topic information rises in the last two layers** (to 0.10–0.13), consistent with reports that later layers route by what the model is about to predict.

<p align="center"><img src="figures/05_type_vs_topic.png" width="100%" alt="Two panels, per layer, for the shared upcycle and the MoE from scratch: how much an expert choice tells about the token class (high) and the document topic (low), against a shuffled control."></p>

**Neighbouring tokens share experts.** The first-choice expert of token t+1 equals token t's **3% of the time in layer 1 and 18–19% in layer 12**, against 1.6% by chance; Mixtral's middle layers measured 24–28% against 12.5% for 8 experts. The trend with depth is the same.

**A few experts matter far more than the rest (Super Experts).** In the from-scratch MoE, three experts produce activations up to **2,464**. Masking those three costs **+0.0195**; masking three random experts costs +0.0023 (range +0.0017 to +0.0030): **8×**.

**Pruning (REAP).** Removing the half of every layer's experts with the lowest REAP score (router-weighted output norm) costs the upcycled model **+0.022 (0.5%)**: the REAP report that half the experts can be removed with under 2% loss holds for it. The from-scratch MoE loses **+0.227**: its experts are less redundant. In both, REAP beats random, and in the from-scratch model removing the *least-used* experts first is **worse than random** (+0.600 vs +0.405): rarely chosen experts are not unimportant ones.

<p align="center"><img src="figures/05_pruning.png" width="100%" alt="Two panels of loss increase against the share of experts removed from every layer, for frequency, REAP and random pruning, on the shared upcycle and on the MoE from scratch."></p>

**Where the MoE wins.** Per token against the dense control, the upcycled MoE is better on the **rarest targets** (tokens seen fewer than 10 times in 20M training tokens: −0.064) and on newlines and digits, and worse on common word starts (+0.024): extra capacity spent on memorising the tail.

**Routing settles slowly here.** At the first evaluation (2.5M tokens, 2.5–5% of a run) only 4–22% of the routing (above chance) matches the final routing; it reaches 0.8–0.9 just before the end. OLMoE's "60% after 1%" was 1% of 5T tokens, 50B tokens, 500× this whole run; counted in tokens, the two are consistent.

---

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/divider-dark.svg"><img src="docs/art/divider-light.svg" alt="" width="100%"></picture></p>

## 6 · Placing the experts: expert parallelism with real routing

Qwen3-30B-A3B places 128 experts on 8 GPUs under expert parallelism. The same layout for the 64-expert `up-partition` model, **8 experts per GPU**, with its **real routing** on 131k held-out tokens:

| | measured |
|---|--:|
| (token, expert) copies that stay on their home GPU | **12.5%** (= 1/8: the routing is not GPU-local at all) |
| GPUs one token's 8 experts live on | 5–6 for 77% of tokens |
| GPU-level MaxVio, experts placed in order | 0.042 mean, 0.087 worst layer |
| GPU-level MaxVio, experts placed by measured load (EPLB-style greedy) | **0.004** mean, 0.015 worst |
| all-to-all per 1,024-token sequence (dispatch + combine, fwd + bwd) | 264 MB: **0.59 ms** on NVLink 4, 5.3 ms on one 50 GB/s network card |

Expert-level balance (MaxVio 0.32 here: the mean over the 12 layers of max/mean − 1 of expert load on these 131k held-out tokens; the training log of the same run averages 0.50 over its last 20 logs) mostly averages out across 8 experts per GPU, and placing by measured load removes 90% of what is left. That is DeepSeek's EPLB idea working on a model 10⁴× smaller.

<p align="center"><img src="figures/05_ep_v2.png" width="90%" alt="Two heatmaps of tokens per GPU divided by the mean, by layer and GPU: experts placed in order (MaxVio 0.04) and experts placed by load (MaxVio 0.00)."></p>

<details>
<summary>The first version of this figure (kept; its two titles overprint each other)</summary>

<p align="center"><img src="figures/05_ep.png" width="90%" alt="First version of the two heatmaps of tokens per GPU divided by the mean, with overlapping titles: experts placed in order and experts placed by load."></p>

</details>

---

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/divider-dark.svg"><img src="docs/art/divider-light.svg" alt="" width="100%"></picture></p>

## Published claims, checked

| Source | The literature says | What I measured | |
|---|---|---|:-:|
| Sparse Upcycling | Growing keeps what the smaller model already learned | Exact conversions reproduce the dense loss at step 0 to 4 decimals; every conversion kept training to 4.04–4.14 | ✅ |
| Skywork-MoE | Upcycling pays only below ~2× the dense budget (Skywork) | At exactly 2×: upcycled +0.0057/+0.0054 (two seeds) vs dense; from scratch −0.027 | ✅ |
| Drop-Upcycling | The hard part is making copies different | Fine-grained conversions spent 23–44M of 50M tokens at MaxVio > 1 while clones separated; consistent with load evening out setting the ranking (one seed, not isolated) | ✅ |
| Growth literature | Clones need probabilistic selection early, or they die | Without balancing: 105 → 42 dead. With the bias method nobody died, and it did not help the loss | ⚠️ depends on balancing |
| Orthogonal Growth | Keeping top-k fixed when growing performs worse | Top-8 after ×4 cloning: 2.01 families per token, +1.59 jump. Top-32: exact | ✅ and why |
| Switch · GLaM | An MoE reaches a bigger dense model's quality for a small one's compute | From scratch, after overtaking at 75M: 44% of the way to the 8× FFN dense model at 1× compute (3.4× less) | ✅ partly |
| DeepSeek-V3 | The routed scaling factor restores the layer's output size | Without it: +4.04 at the seam (each slice counts 1/8) | ✅ |
| Switch Transformer | Switch diverged with a bf16 router | No divergence at this scale (4.6248 vs 4.6569 fp32) | ⚠️ scale |
| OLMoE | Experts specialise by kind of token, not subject | Token class MI 4.5–12× topic MI; topic rises only in the last layers | ✅ |
| OLMoE · Mixtral | Consecutive tokens share experts above chance | First choice repeated 3–19% vs 1.6%, rising with depth | ✅ |
| Super Experts | A few experts matter far more (Super Experts) | Top-3 by activation: +0.0195 vs +0.0023 random | ✅ |
| REAP | Half the experts can be removed with <2% loss (REAP) | Upcycled: +0.5%. From scratch: +5.7% | ⚠️ model-dependent |
| OLMoE | Routing is 60% settled after 1% of training (OLMoE) | 4–22% at 2.5–5% here; OLMoE's 1% is 500× this run | ⚠️ scale |
| Shazeer 2017 · Switch | A router left alone favours a few; the rest stop learning | 246 dead of 768, still rising at 30M | ✅ |
| MegaBlocks | Dropping tokens costs quality | Capacity 1.0 (4.6% dropped) and 1.25 ended 0.033 / 0.052 *better* than dropless; 1.35× faster | ❌ not at this scale |
| Switch Transformer | Small α collapses, large α hurts perplexity | α 0.001 → 0.01 → 0.1: 4.639 → 4.707 → 4.719, but α = 0.001's second seed is 4.727: inside the 0.03–0.09 seed spread | ⚠️ within noise |
| ST-MoE | The z-loss keeps the router stable | On a sigmoid + bias router it destroyed routing (+0.29) | ❌ for this recipe |
| DeepSeek-V3 | The bias balances without touching the language gradient | γ = 1e-3: 2 dead, MaxVio 1.07; γ = 1e-2 over-steers (+0.13–0.18, above the noise) | ✅ |
| Qwen global-batch balancing | Balancing small groups blocks specialisation | Per-sequence: the most uniform use inside each sequence (entropy 0.993 vs 0.984); loss +0.089, at the edge of the noise | ✅ mechanism |
| DeepSeek-V3 · Qwen3 | Every token travels; keep EP inside a node | 12.5% of copies stay home; 0.59 ms NVLink vs 5.3 ms network per sequence | ✅ |

---

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/divider-dark.svg"><img src="docs/art/divider-light.svg" alt="" width="100%"></picture></p>

## Part II · Phase-2 studies

> **New to a term here?** MaxVio, dead experts, the pass rule, seed noise, expert parallelism and every other term, metric and benchmark in this README are defined in the [glossary](docs/GLOSSARY.md): what it is, how it is calculated in this repo, how to read it and where it is used. The [companion page](https://sourav-dhar.github.io/moe-lab/#glossary) has it as a searchable list. To go from a technique to the metric that judges it and the arms and results that used it, see the [concept map](docs/CONCEPT_MAP.md) (also a [filterable table](https://sourav-dhar.github.io/moe-lab/#conceptmap) on the companion page).

Part I asked what happens when a dense model becomes an MoE. Part II asks which routing, balancing and layout ideas are worth having once you have one, and what expert parallelism really costs. Every study uses the same 30M-token recipe, two seeds, and one pass rule, stated once here and used everywhere below:

> **Pass rule.** A loss difference (Δval against the baseline of the same seed) counts only if |Δval| > 0.09 and both seeds agree in sign. A mechanism metric (MaxVio, dead experts, GPUs per token) counts only if it changes at least 2× on both seeds. Anything else is **inconclusive**: it may be real, but these runs cannot tell it from seed noise (seed noise at 30M tokens is 0.03 to 0.09).

**Expert-parallel and placement verdicts.** Part of the scoreboard does not use the pass rule above. The expert-parallel verdicts use their own thresholds in `tools/export_phase2.py`: "loses" for EP speed means a throughput drop of more than 10%, "wins" for the collapsed-router comparison means at least a 1.5× slowdown, and "loses" for overlap means slower in every paired run. The +4% for the large shape is inside the ±10% run-to-run noise, so it is not a gain.

**Which numbers come from where.** Training results are `results/full/run_*.json` (new runs since Part I), expert-parallel measurements are `results/ep/*.json`, placement and serving studies are `results/studies/*_v2.json`. `tools/export_phase2.py` rebuilds every number below from those files into `docs/phase2.json`, and `tools/check_numbers.py` checks this page against it. **MaxVio** is the same everywhere: the mean of the last 20 logged values of the layer-averaged MaxVio (max load over mean load, minus 1). Earlier issue comments used the mean of the last fifth of the logged steps; the two differ in the second decimal and no verdict changes.

### Scoreboard

**Pre-registered rows.** Six rows start with 'Pre-registered, 5 seeds'. They come from the [seed wave](#seed-wave-five-seeds-for-the-pre-registered-comparisons) and use a different rule: the Welch 95% interval of arm minus baseline over 5 seeds each, where *wins* or *loses* means the interval excludes 0 (lower loss is a win) and *inconclusive* means it does not. They sit next to the two-seed rows of the same issue, and the two-seed rows stand unchanged.

| Question | Issue | Verdict | Headline |
|---|---|---|---|
| Does balancing over the last W batches beat per-batch balancing? | #8 | inconclusive | Δval W=8 +0.027 / -0.045; W=64 +0.007 / -0.039 (seed 0 / seed 1). Seeds disagree in sign, nothing near 0.09 |
| Limit each token to 4 of 8 expert groups: is the loss cost small? | #9 | inconclusive | Δval +0.096 / +0.057; GPUs per token 3.97 vs 5.40 unlimited |
| Limit each token to 2 of 8 expert groups: is the loss cost small? | #9 | **loses** | Δval +0.236 / +0.219; GPUs per token 2.00 vs 5.40 unlimited |
| Limit each token to 1 of 8 expert groups: is the loss cost small? | #9 | **loses** | Δval +0.415 / +0.384; GPUs per token 1.00 vs 5.40 unlimited |
| Pre-registered, 5 seeds: Limit each token to 4 of 8 expert groups: is the loss cost small? | #9 | inconclusive | Δval +0.036 [-0.005, +0.076] (Welch 95% interval of arm minus bal-bias, 5 seeds each) |
| Does a fixed hash of the token id match a learned router? | #10 | inconclusive | Δval +0.070 / +0.045; 2.8× / 2.4× the tokens per second |
| Pre-registered, 5 seeds: Does a fixed hash of the token id match a learned router? | #10 | **loses** | Δval +0.045 [+0.010, +0.080] (Welch 95% interval of arm minus bal-bias, 5 seeds each) |
| Does expert choice at capacity factor 1 change the loss against the matched raw-gate top-8 token-choice control (ec-ctl-k8), on the causal evaluation? | #11 | inconclusive | Δval -0.032 / -0.076 against ec-ctl-k8 (lower on both seeds, but both under 0.09); the leaky-versus-causal measurement was not run |
| Does expert choice at capacity factor 2 change the loss against the compute-matched raw-gate top-16 token-choice control (ec-ctl-k16), on the causal evaluation? | #11 | inconclusive | Δval -0.067 / -0.018 against ec-ctl-k16 (lower on both seeds, but both under 0.09); the leaky-versus-causal measurement was not run |
| Do raw gates (no renormalisation of the kept scores) change the loss of softmax + aux top-8 token choice? | #11 | **loses** | Δval +0.230 / +0.093 (ec-ctl-k8 against bal-aux-1e-3, one change: norm_topk); seed 1 clears 0.09 by 0.003 |
| Does the expert-choice training path even out expert load at least 2× better than token choice with an aux loss? | #11 | **met (by construction)** | MaxVio 0.000 / 0.000 (cf1) against 0.852 / 0.860 (ec-ctl-k8), 0.000 / 0.000 (cf2) against 0.763 / 0.540 (ec-ctl-k16); zero by construction on the training path; the serving path was not measured |
| Does Sinkhorn (BASE-style) balanced routing match the loss of softmax + aux loss? | #12 | inconclusive | Δval +0.076 / -0.062; seeds disagree in sign |
| Does Sinkhorn (BASE-style) balanced routing match the loss of sign bias? | #12 | inconclusive | Δval +0.109 / +0.067; seed 1 is under 0.09; the comparison also changes the score function (softmax vs sigmoid) |
| Does the training-path balance of Sinkhorn carry to the plain top-k router that serves traffic? | #12 | **loses** | training-path MaxVio 0.533 / 0.519 (selection sees the whole batch, never used at inference); eval-path MaxVio 2.291 / 2.117 with 4 / 2 dead experts, vs 0.898 / 0.739 and 0 dead for softmax + aux |
| Do the 8 Sinkhorn iterations cost step time (same host A/B)? | #12 | inconclusive | iters 8 vs 0 step-time ratio 0.895 / 0.851 / 0.830 (mean 0.858); random tokens, untrained router, one H100 |
| Does one-shot deletion (Wanda or REAP experts, 3.1% of weights) change loss on unseen text? | #13 | inconclusive | largest change in either loss 0.003 (target and off-domain); one seed |
| Does mask-only deletion tuning lower the loss on unseen text? | #13 | inconclusive | Δtarget -0.699 (eta 1/32, mask lr 2e-3) / -0.663 (eta 1/2048); off-domain +0.204 / +0.160; one seed |
| Does training the survivors after REAP expert deletion lower the loss on unseen text? | #13 | inconclusive | Δtarget -0.844; off-domain +0.264; one seed |
| Does full fine-tuning (lr 2e-4) lower the loss on unseen text? | #13 | inconclusive | Δtarget -1.010; off-domain +0.535; one seed |
| Does ReMoE (ReLU routing, sparsity target 0.875) match the loss of sign bias, with the sparsity on target? | #15 | inconclusive | Δval +0.085 / +0.063 against bal-bias; achieved sparsity 0.929 / 0.916 over the last third (inconclusive: both gaps are under 0.09, and the sparsity target was also missed on seed 0, against the 0.875 ± 0.05 band) |
| Does ReMoE keep expert load as even as sign bias? | #15 | **loses** | MaxVio 26.033 / 17.178 against 1.215 / 1.707; dead experts at the last log 370 / 322 against 1 / 1; lambda sat at its floor from 13.4M tokens on both seeds |
| Is top-1 with 8 big experts as good as top-8 of 64 small ones? | #17 | **loses** | Δval +0.387 / +0.304; MaxVio 3.4× / 2.6× lower |
| Does cutting the same width into 16 to 256 experts change loss? | #17 | inconclusive | all four arms within seed noise of 64 × 128: Δval +0.052 / -0.000, -0.021 / -0.015, +0.028 / +0.067, +0.091 / +0.022 |
| Does one always-on shared expert help? | #18 | inconclusive | Δval -0.024 / -0.089 (scale 1), -0.055 / -0.105 (scale 2.5): lower on both seeds, but one seed under 0.09 |
| Pre-registered, 5 seeds: Does one shared expert with routed scale 1 lower the loss? | #18 | inconclusive | Δval -0.033 [-0.072, +0.005] (Welch 95% interval of arm minus bal-bias-seq, 5 seeds each) |
| Pre-registered, 5 seeds: Does one shared expert with routed scale 2.5 lower the loss? | #18 | inconclusive | Δval -0.034 [-0.074, +0.006] (Welch 95% interval of arm minus bal-bias-seq, 5 seeds each) |
| Should the first layers be dense? | #19 | inconclusive | Δval -0.078 / -0.129 (first layer dense), -0.065 / -0.088 (three), -0.051 / -0.075 (alternating) |
| Pre-registered, 5 seeds: Should the first layer be dense? | #19 | **wins** | Δval -0.088 [-0.125, -0.051] (Welch 95% interval of arm minus bal-bias-seq, 5 seeds each) |
| Pre-registered, 5 seeds: Should the first 3 layers be dense? | #19 | inconclusive | Δval +0.009 [-0.087, +0.106] (Welch 95% interval of arm minus bal-bias-seq, 5 seeds each) |
| Lagged (causal) quantile balancer against sign-bias: is the loss difference counted? (MaxVio is the mechanism) | #20 | inconclusive | Δval +0.040 / +0.032; MaxVio 0.128 / 0.151 vs 1.215 / 1.707 (9.5× / 11.3× lower) |
| Lagged (causal) quantile balancer against softmax + aux loss: is the loss difference counted? (MaxVio is the mechanism) | #20 | inconclusive | Δval +0.008 / -0.097; MaxVio 0.128 / 0.151 vs 0.947 / 0.790 (7.4× / 5.2× lower) |
| Same-batch quantile ORACLE (non-causal ceiling) against sign-bias: is the loss difference counted? | #20 | inconclusive | Δval +0.004 / -0.011; MaxVio 0.009 / 0.006 vs 1.215 / 1.707 (136.4× / 278.7× lower) |
| Does Muon (peak lr 2e-3) beat AdamW (peak lr 2e-3) on loss, same data and schedule? | #22 | **wins** | Δval -0.310 / -0.337; MaxVio 1.70× / 1.64× the AdamW value (higher, not a 2× change on both seeds) |
| Does Muon (peak lr 1e-3) beat AdamW (peak lr 2e-3) on loss, same data and schedule? | #22 | **wins** | Δval -0.173 / -0.208; MaxVio 1.78× / 2.21× the AdamW value (higher, not a 2× change on both seeds) |
| Does expert parallelism speed up a model that fits on one GPU? | #24 | **loses** | EP=8 against EP=1 tokens/s/GPU: -33% (small shape), +4% (large shape, inside noise); H200 |
| Does balanced routing make the EP step faster than a collapsed router? | #25 | **wins** | a collapsed router makes the EP=8 step 1.63× / 1.94× slower than a balanced one; H200 |
| Does overlapping all-to-all with compute (2 micro-batches) cut step time? | #25 | **loses** | slower in 12 of 12 paired re-measurements; H200 |
| Greedy (EPLB-style) placement vs in-order, same-domain traffic? | #26 | **wins** | excess imbalance cut 2.5× to 5.7× on all six checkpoints (same-domain traffic, 8 GPUs) |
| Does the greedy placement still hold under a domain shift? | #26 | inconclusive | cut only 1.00× to 1.96× when traffic comes from a different domain |
| Do replicas of the hottest experts cut imbalance a further 2×? | #26 | inconclusive | a further 1.18× to 1.94× (16 GPUs), short of 2× |
| Serve k'=6 of 8 experts without a counted loss? | #27 | inconclusive | k'=6 costs +0.008 to +0.028 (below 0.09) |
| Serve k'=2 of 8 experts without a counted loss? | #27 | **loses** | k'=2 costs +0.18 to +0.72 on all five checkpoints |
| Do 4-bit experts cost counted loss? | #27 | inconclusive | int4 and MXFP4 cost +0.0007 to +0.0054; int8 at most 0.0000: no cost detected, far below 0.09 |
| Do routing flips (bf16 router, batch size) change loss? | #27 | inconclusive | 3.4% to 9.1% of tokens change experts with a bf16 router; loss moves at most 0.00019 |
| Is the padded-bmm dispatch faster than the per-expert loop? | #28 | **wins** | balanced routing: 1.4× / 3.5× / 10.2× faster at 16 / 64 / 256 experts; collapsed routing leaves bmm at loop speed; one H100 |
| Is grouped-GEMM (gmm) faster than padded bmm? | #28 | **wins** | 1.28× to 1.57× faster wherever it ran; hung on collapsed routing at 64 and 256 experts |
| Does a capacity factor make the layer cheaper without dropping tokens? | #28 | **loses** | 63 cells with no drop change step time by -0.9% to +7.3% (median +2.9%); 31 of 37 cells that drop tokens are faster |
| Does activation recompute in the MoE layer save memory at a small step cost? | #28 | **loses** | step time +14% to +37%; peak memory -21% to +25% (raised in 2 of 25 cells) |
| OLMoE-1B-7B: does greedy placement cut the 8-GPU imbalance excess 2×, on held-out text? | #30 | **wins** | max/mean GPU load 1.177 in order → 1.042 greedy; excess cut 4.24× |
| OLMoE-1B-7B: does REAP-style expert pruning beat random pruning? | #30 | **wins** | 12.5%: Δ 0.1039, 25%: Δ 0.2905, 50%: Δ 1.0929 against random means 0.1899, 0.4495, 1.6514 |
| OLMoE-1B-7B: does frequency pruning of 12.5% of experts beat random pruning? | #30 | **wins** | Δ 0.1529 against random 0.1899; a narrow win (2.1× the random spread, under 3×) |
| OLMoE-1B-7B: does frequency pruning of 25% or 50% of experts beat random pruning? | #30 | **loses** | 25%: Δ 0.5391 against random 0.4495; 50%: Δ 2.5212 against random 1.6514 |
| Qwen4-35B-A3B (FP8): does greedy placement cut the 8-GPU imbalance excess 2×, on held-out text? | #30 | **wins** | max/mean GPU load 1.340 in order → 1.056 greedy; excess cut 6.12× |
| Qwen4-35B-A3B (FP8): does REAP-style expert pruning beat random pruning? | #30 | **wins** | 25%: Δ 0.0431 against random mean 0.1941 (3 seeds) |
| Qwen4-35B-A3B (FP8): does frequency expert pruning beat random pruning? | #30 | **wins** | 25%: Δ 0.0061 against random mean 0.1941 (3 seeds) |

Read the verdicts as the pass rule's, not as opinions. **inconclusive** covers two different things: effects too small to see at 30M tokens (global-batch balancing, shared experts, dense-first layers) and costs that are measured but tiny (4-bit experts, k'=6). The two that **lose** on loss for sure are limiting routing to one or two expert groups and using top-1 routing; the first buys a large cut in communication, the second a large cut in imbalance. **Wins** are mechanisms confirmed by measurement: greedy expert placement removes most of the in-distribution imbalance, and balanced routing keeps the all-to-all from dominating the step.

**Phase-2b rows (#20, #22, #28, #30).** The balancer shootout and Muon rows use the pass rule. The dispatch rows (#28) are single-GPU throughput measurements, judged by effect size against the repeat ranges, so "wins" means the ranges do not overlap and "loses" means slower or no cheaper in the measured cells. The public-model rows (#30) are deterministic evaluations of released checkpoints with one calibration set: "wins" means a pruning score is below the lowest of three random seeds by more than their spread, "loses" the mirror, and a placement "wins" if the greedy placement cuts the imbalance excess (max/mean - 1) by at least 2×. The same-batch quantile ORACLE row is a non-causal ceiling, not a method.

**Phase-2c rows (#12, #13).** The Sinkhorn rows use the pass rule on loss; the mechanism row compares the deployed (eval-path) MaxVio with the softmax + aux baseline of the same seed and counts at 2×. The deletion-tuning rows are **one seed per arm**, so by the pass rule every one of them is *inconclusive (one seed)* even though the effect sizes are far above 0.09: the effects are large but unreplicated, and nothing here is a ranking of the arms (they used different learning rates). The deletion study also does not use the 30M-token recipe: it fine-tunes one trained checkpoint for 400 steps.

**Expert-choice and ReMoE rows (#11, #15).** The expert-choice rows use the pass rule against the matched raw-gate controls, plus the gate-convention row (control against the renormalised `bal-aux-1e-3`); the mechanism row is marked *met (by construction)* and not a win, because expert choice gives every expert exactly c tokens on the training path, and it says nothing about the router that serves. The ReMoE loss row applies the rule written down before the runs: the loss is judged by the pass rule against `bal-bias`, and the sparsity over the last third of training (from 19.99M tokens, 32 of the 92 log points) must also be within 0.05 of 0.875 on both seeds, otherwise the row is *inconclusive* (a second, separate reason); its mechanism row compares MaxVio and dead experts with `bal-bias` under the 2× rule. All ten runs are in [Expert-choice routing (#11)](#expert-choice-routing-11) and [ReMoE: ReLU routing (#15)](#remoe-relu-routing-15).

### Why so many results are inconclusive

Most rows of the scoreboard say *inconclusive*. That is not a polite way of saying "no effect": it is what the data allows. This section measures the seed-to-seed noise in the committed runs, and from it estimates how many seeds each headline comparison would need. Everything below is computed by `tools/seed_noise.py` from `results/full/run_*.json` and checked by CI through `docs/phase2.json`.

**(a) The noise.** Every arm that was run twice gives a same-recipe pair (seed 0 and seed 1, same data and schedule, only the seed differs). There are 32 such pairs: 29 at the 30M-token horizon of the studies above and 3 dense or continued runs at 50M tokens. The per-run SD implied by the pairs is `sqrt(mean(d²/2))`, with d the seed-1 minus seed-0 final validation loss: **0.029 at 30M tokens** (n = 29 pairs; the largest pair gap is 0.096, the mean absolute gap 0.034, and 1 of 29 pairs exceeds 0.09). The 3 pairs at 50M tokens give 0.0034 and all 32 pairs 0.028. This is a crude estimate from few pairs: its own relative standard error is about 13% at n = 29 (1/sqrt(2n)), pairs from different arms are pooled as if they had the same noise, and the 50M-token pairs are dense or continued runs with much smaller gaps. The difference between two independent runs has an SD of `sqrt(2)` times the per-run SD, which is 0.041: the 0.09 threshold of the pass rule is about 2.2 of those SDs away. The five pairs of the expert-choice and ReMoE wave ([below](#expert-choice-routing-11)) were added after this estimate and are left out of it; with them the per-run SD at 30M tokens would be 0.030 at n = 34. One pair is not a pure seed change: `rt-hash` and `rt-hash-s1` also differ in `hash_seed` (0 and 1), so the fixed routing table changes along with the training seed.

<details><summary>The same-recipe seed pairs (final validation loss, seed 1 minus seed 0)</summary>

| Run | val seed 0 | val seed 1 | seed 1 − seed 0 | horizon (M tokens) |
|---|---|---|---|---|
| `bal-aux-1e-3` | 4.6393 | 4.7265 | +0.0873 | 30.0 |
| `bal-bias` | 4.6067 | 4.5974 | -0.0092 | 30.0 |
| `bal-bias-seq` | 4.6569 | 4.6852 | +0.0283 | 30.0 |
| `bal-gb-w64` | 4.6459 | 4.6878 | +0.0419 | 30.0 |
| `bal-gb-w8` | 4.6658 | 4.6819 | +0.0160 | 30.0 |
| `dense` | 4.4555 | 4.4472 | -0.0083 | 50.0 |
| `dense-cont` | 4.0308 | 4.0316 | +0.0007 | 50.0 |
| `df-1` | 4.5791 | 4.5558 | -0.0233 | 30.0 |
| `df-3` | 4.5915 | 4.5969 | +0.0053 | 30.0 |
| `df-alt` | 4.6058 | 4.6107 | +0.0049 | 30.0 |
| `gran-128x64` | 4.6847 | 4.7520 | +0.0673 | 30.0 |
| `gran-16x512` | 4.7092 | 4.6849 | -0.0244 | 30.0 |
| `gran-256x32` | 4.7475 | 4.7068 | -0.0407 | 30.0 |
| `gran-32x256` | 4.6360 | 4.6703 | +0.0343 | 30.0 |
| `gran-8x1024` | 5.0438 | 4.9890 | -0.0547 | 30.0 |
| `opt-muon` | 4.3468 | 4.3484 | +0.0016 | 30.0 |
| `opt-muon-lr1e-3` | 4.4835 | 4.4774 | -0.0061 | 30.0 |
| `rt-group-g8-m1` | 5.0222 | 4.9813 | -0.0409 | 30.0 |
| `rt-group-g8-m2` | 4.8425 | 4.8161 | -0.0264 | 30.0 |
| `rt-group-g8-m4` | 4.7032 | 4.6549 | -0.0483 | 30.0 |
| `rt-hash` | 4.6763 | 4.6422 | -0.0341 | 30.0 |
| `rt-sinkhorn` | 4.7156 | 4.6649 | -0.0506 | 30.0 |
| `sh-aux-sigmoid` | 4.6603 | 4.5987 | -0.0616 | 30.0 |
| `sh-linear-bias` | 4.6497 | 4.6170 | -0.0327 | 30.0 |
| `sh-linear-bias-g1e-3` | 4.7544 | 4.6586 | -0.0958 | 30.0 |
| `sh-quantile` | 4.6105 | 4.5868 | -0.0237 | 30.0 |
| `sh-quantile-ema` | 4.6722 | 4.6399 | -0.0323 | 30.0 |
| `sh-quantile-lag` | 4.6469 | 4.6294 | -0.0174 | 30.0 |
| `sh-zloss-softmax` | 4.7925 | 4.7713 | -0.0212 | 30.0 |
| `shared-rs1` | 4.6334 | 4.5964 | -0.0370 | 30.0 |
| `shared-rs2.5` | 4.6021 | 4.5803 | -0.0217 | 30.0 |
| `up-shared` | 4.0365 | 4.0370 | +0.0005 | 50.0 |

</details>

**(b) Seeds needed.** For each headline loss comparison: the observed mean of the two per-seed differences, and the estimated number of seeds **per arm** to resolve a true gap of that size at 80% power and a two-sided 5% level, `n ≈ 2 (2.8 σ / Δ)²` with σ = 0.029 (the 30M-token pooled SD). This is an **estimate under stated assumptions** (independent runs with equal noise, normal errors, the true gap equal to the observed mean difference, which is itself noisy), not a guarantee. 'Runs' counts both arms and 'cost' prices them at \$0.40 per run (the logged cost of a 30M-token H100 run in this repo averages \$0.34, n = 66); the runs already done are not subtracted.

| Comparison | Δval seed 0 / seed 1 | mean Δ | verdict | seeds per arm (estimate) | runs (both arms) | cost |
|---|---|---|---|---|---|---|
| Global-batch W=8 vs W=1 (#8) | +0.027 / -0.045 | -0.009 | inconclusive | 162 (n ≈ 161.3) | 324 | \$129.60 |
| Global-batch W=64 vs W=1 (#8) | +0.007 / -0.039 | -0.016 | inconclusive | 52 (n ≈ 51.1) | 104 | \$41.60 |
| Group-limited m=4 (#9) | +0.096 / +0.057 | +0.077 | inconclusive | 3 (n ≈ 2.2) | 6 | \$2.40 |
| Group-limited m=2 (#9) | +0.236 / +0.219 | +0.227 | **loses** | 1 (n ≈ 0.3) | 2 | \$0.80 |
| Hash routing (#10) | +0.070 / +0.045 | +0.057 | inconclusive | 5 (n ≈ 4.0) | 10 | \$4.00 |
| Top-1, 8 x 1024 (#17) | +0.387 / +0.304 | +0.345 | **loses** | 1 (n ≈ 0.1) | 2 | \$0.80 |
| 16 x 512 (#17) | +0.052 / -0.000 | +0.026 | inconclusive | 20 (n ≈ 19.5) | 40 | \$16.00 |
| 32 x 256 (#17) | -0.021 / -0.015 | -0.018 | inconclusive | 42 (n ≈ 41.0) | 84 | \$33.60 |
| 128 x 64 (#17) | +0.028 / +0.067 | +0.047 | inconclusive | 6 (n ≈ 5.9) | 12 | \$4.80 |
| 256 x 32 (#17) | +0.091 / +0.022 | +0.056 | inconclusive | 5 (n ≈ 4.2) | 10 | \$4.00 |
| Shared expert, scale 1 (#18) | -0.024 / -0.089 | -0.056 | inconclusive | 5 (n ≈ 4.2) | 10 | \$4.00 |
| Shared expert, scale 2.5 (#18) | -0.055 / -0.105 | -0.080 | inconclusive | 3 (n ≈ 2.1) | 6 | \$2.40 |
| First layer dense (#19) | -0.078 / -0.129 | -0.104 | inconclusive | 2 (n ≈ 1.2) | 4 | \$1.60 |
| First 3 layers dense (#19) | -0.065 / -0.088 | -0.077 | inconclusive | 3 (n ≈ 2.2) | 6 | \$2.40 |
| Alternating dense / MoE (#19) | -0.051 / -0.075 | -0.063 | inconclusive | 4 (n ≈ 3.3) | 8 | \$3.20 |
| Lagged quantile vs sign bias (#20) | +0.040 / +0.032 | +0.036 | inconclusive | 11 (n ≈ 10.1) | 22 | \$8.80 |
| Lagged quantile vs softmax + aux (#20) | +0.008 / -0.097 | -0.045 | inconclusive | 7 (n ≈ 6.6) | 14 | \$5.60 |
| Quantile oracle vs sign bias (#20) | +0.004 / -0.011 | -0.003 | inconclusive | 1151 (n ≈ 1150.0) | 2302 | \$920.80 |
| Softmax + z-loss vs sign bias (#20) | +0.186 / +0.174 | +0.180 | **loses** | 1 (n ≈ 0.4) | 2 | \$0.80 |
| Muon lr 2e-3 vs AdamW (#22) | -0.310 / -0.337 | -0.323 | **wins** | 1 (n ≈ 0.1) | 2 | \$0.80 |
| Muon lr 1e-3 vs AdamW (#22) | -0.173 / -0.208 | -0.191 | **wins** | 1 (n ≈ 0.4) | 2 | \$0.80 |
| Sinkhorn vs softmax + aux (#12) | +0.076 / -0.062 | +0.007 | inconclusive | 245 (n ≈ 244.1) | 490 | \$196.00 |
| Sinkhorn vs sign bias (#12) | +0.109 / +0.067 | +0.088 | inconclusive | 2 (n ≈ 1.7) | 4 | \$1.60 |

**What the seeds figures assume.** The sizing formula `n ≈ 2 (2.8 σ / Δ)²` sizes a test on the *mean* difference between the arms. That is not the decision rule of this repo, which is |Δ| > 0.09 on every seed with the same sign; under that rule extra seeds do not resolve a true gap below 0.09. Read the seeds column as "how many seeds a mean-difference test would need", not as "how many seeds make the pass rule decide".

Under a mean-difference test, 7 of the 23 comparisons need no more than two seeds per arm and 16 need more. Of those 7, 5 are already wins or losses under the pass rule; the other 2 (First layer dense, n ≈ 1.2; Sinkhorn vs sign bias, n ≈ 1.7, mean Δ +0.088, just under the 0.09 threshold) are inconclusive under the rule. Across all 23 comparisons, 5 are resolved by the rule today. Several are estimated at hundreds of seeds or more because the observed gap is close to zero (the global-batch W=8 comparison, the quantile oracle against sign bias, Sinkhorn against the aux loss): for those the honest reading is not "run 1,000 seeds" but "any gap is smaller than we could care about", which is an equivalence claim (below).

**Caveats on the estimates.** (1) Sizing from a two-seed observed mean is biased and unstable: n blows up as the observed mean approaches 0 (1151 seeds for a mean of -0.003), and the observed gaps of the comparisons picked out here are likely inflated, so the small counts are optimistic. Margin-based (equivalence) sizing, in the margins bullet below, is the better tool. (2) Several comparisons share a baseline (`bal-aux-1e-3`, `bal-bias`), so a combined plan costs less than the sum of the rows. (3) Two seeds is too few for a z-based approximation to hold: σ itself rests on few pairs, so treat the counts as rough lower bounds.

**(c) Why this happens, in plain English.**

- **The noise is as large as the effects.** One run's validation loss moves by about 0.029 from the seed alone, and the effects of most techniques in this repo are a few hundredths. A difference of 0.05 is a real effect and still hides in noise of this size.
- **The rule is strict on purpose.** A loss difference counts only if |Δ| > 0.09 *and* both seeds agree in sign. If the true gap is 0.05 and each per-seed difference is normal with SD 0.041, the chance that both seeds clear 0.09 is about 3%; at a true gap of 0.09 it is 25%; it only becomes likely at a gap of 0.15 (86%). (A model, not a measurement.) A strict rule keeps false positives rare and pays for it with *inconclusive*.
- **Two seeds, small models.** Two runs per arm estimate a gap with an error comparable to the gap; the runs are 30M tokens on a 21M-active-parameter model, where seed-to-seed spread is large relative to technique effects. Larger or longer runs usually have less relative noise, but that is not measured here.

**What would resolve it.**

- **More seeds.** The table above says how many; at \$0.40 per run a middling case (5 seeds per arm, 10 runs) costs about \$4.00, and a hundred-seed case is not worth buying.
- **Paired runs.** Giving the two arms the same seed, data order and initialisation can cancel part of the shared noise. This repo's per-seed differences are already same-seed pairs, but how much the pairing helps was not measured here; it is a hypothesis, not a result.
- **Bigger models and longer runs.** A technique worth keeping should show a gap that grows past the noise at scale. Untested here.
- **Equivalence margins instead of 'no difference'.** To claim that two methods are within a stated margin, plan for that margin: with the same formula, a margin of 0.09 needs about 1.6 seeds per arm, 0.05 about 5.3, and 0.03 about 14.7. Rough guide only: a formal equivalence test uses a slightly different constant.

### Seed wave: five seeds for the pre-registered comparisons

The two-seed pass rule above leaves most comparisons *inconclusive*. The [pre-registration](docs/PREREGISTRATION_seedwave.md) fixed, before any new run, the plan for ten comparisons: seeds 2 to 4 for each arm and its baseline, and the analysis of [`tools/seedwave_report.py`](tools/seedwave_report.py). The interval is the Welch 95% interval of *arm minus baseline* over 5 seeds each. **effect** means the interval excludes 0; **no effect larger than 0.05** would mean it lies inside [−0.05, +0.05]; anything else is **inconclusive**. The old two-seed pass-rule verdict is kept next to it, unchanged.

**What was run.** 24 of the 36 planned runs, in two stages. First stage, 18 runs: seeds 2 to 4 of `bal-bias`, `bal-bias-seq`, `rt-group-g8-m4`, `rt-hash`, `df-1` and `df-3` (6 arms × 3 seeds), all on an H100 80GB; the budget guard then stopped the wave. Second stage, 6 runs: seeds 2 to 4 of `shared-rs1` and `shared-rs2.5`. The `shared-rs2.5` seeds ran on an H100 80GB; the three `shared-rs1` seeds (2, 3, 4) ran on an **H200**, which changes tokens per second and peak memory; no same-seed run exists on both cards, so a small effect of the card on loss is not excluded (see "Card sensitivity" below). Results: [`results/seedwave/summary_v2.json`](results/seedwave/summary_v2.json) and [`SUMMARY_v2.md`](results/seedwave/SUMMARY_v2.md), written by `python tools/seedwave_report.py --tag v2` over all 24 runs with the analysis unchanged. The first-stage [`summary.json`](results/seedwave/summary.json) and [`SUMMARY.md`](results/seedwave/SUMMARY.md) are the published 18-run snapshot and were not edited; every comparison they completed has the same numbers in the new file.

<p align="center"><img src="figures/seedwave_forest_v2.png" width="80%" alt="Forest plot of the six completed seed-wave comparisons: mean difference in final validation loss with its Welch 95 percent interval. Group-limited m=4 against bal-bias, both shared-expert variants and 3 dense-first layers against bal-bias-seq are inconclusive; hash against bal-bias (+0.045) and 1 dense-first layer against bal-bias-seq (-0.088) exclude zero. The grey band marks -0.05 to +0.05."></p>
<p align="center"><sub><i>Final validation loss, arm minus baseline, 5 seeds each, Welch 95% interval; red: the interval excludes 0; grey band: ±0.05. Source: <code>results/seedwave/summary_v2.json</code>.</i></sub></p>

<p align="center"><img src="figures/seedwave_forest.png" width="60%" alt="Forest plot of the four first-stage seed-wave comparisons: mean difference in final validation loss with its Welch 95 percent interval. Group-limited m=4 against bal-bias and 3 dense-first layers against bal-bias-seq are inconclusive; hash against bal-bias (+0.045) and 1 dense-first layer against bal-bias-seq (-0.088) exclude zero. The grey band marks -0.05 to +0.05."></p>
<p align="center"><sub><i>The same plot as published after the first stage (18 runs, four comparisons); the figure above adds the two shared-expert comparisons. Source: <code>results/seedwave/summary.json</code>.</i></sub></p>

| arm vs baseline | mean difference | Welch 95% interval | seed-wave verdict | two-seed pass rule (seed 0, seed 1) |
|---|--:|---|---|---|
| `df-1` vs `bal-bias-seq` | -0.088 | [-0.125, -0.051] | **effect** (lower loss) | does not pass (-0.078, -0.129) |
| `df-3` vs `bal-bias-seq` | +0.009 | [-0.087, +0.106] | inconclusive | does not pass (-0.065, -0.088) |
| `shared-rs1` vs `bal-bias-seq` | -0.033 | [-0.072, +0.005] | inconclusive | does not pass (-0.024, -0.089) |
| `shared-rs2.5` vs `bal-bias-seq` | -0.034 | [-0.074, +0.006] | inconclusive | does not pass (-0.055, -0.105) |
| `rt-hash` vs `bal-bias` | +0.045 | [+0.010, +0.080] | **effect** (higher loss) | does not pass (+0.070, +0.045) |
| `rt-group-g8-m4` vs `bal-bias` | +0.036 | [-0.005, +0.076] | inconclusive | does not pass (+0.096, +0.057) |

**What it settles.** A fixed hash of the token id costs a small amount of quality against the learned sign-bias router: about +0.045, and the interval stays above 0. Making only the first layer dense helps: −0.088, and all five `df-1` seeds (4.546 to 4.579) end below all five `bal-bias-seq` seeds (4.611 to 4.685). Neither effect passed the two-seed rule, so five seeds decided what two could not.

**Shared experts (#18), the second stage.** Both variants are *inconclusive* under the pre-registered rule: the interval of `shared-rs1` minus `bal-bias-seq` is [-0.072, +0.005] and that of `shared-rs2.5` is [-0.074, +0.006]. Each interval includes 0, so it is not an 'effect', and neither lies inside [-0.05, +0.05], so neither is 'no effect larger than 0.05'. The mean differences are -0.033 and -0.034; the five final validation losses are 4.584 to 4.633 for `shared-rs1` and 4.580 to 4.645 for `shared-rs2.5`, against 4.611 to 4.685 for `bal-bias-seq`, so the ranges overlap. The upper ends are about 0.005 above zero and the lower ends about 0.07 below it: the data neither show a gain nor exclude one larger than 0.05.

**Card sensitivity (shared experts).** No same-seed run exists on both cards, so a small card effect on loss is not excluded. The three H200 runs are 3 of the 5 `shared-rs1` seeds; all baseline seeds and all `shared-rs2.5` seeds are H100. An H200 offset of about +0.01 would move the `shared-rs1` interval to [-0.079, -0.000] (so the `shared-rs1` verdict is not robust to a card offset of that size); `shared-rs2.5`, run entirely on H100, gives the same gap (-0.034) and is also inconclusive. The table is computed by `tools/seedwave_card_sensitivity.py` (output [`results/seedwave/card_sensitivity_v2.json`](results/seedwave/card_sensitivity_v2.json)): it subtracts the stated offset from the final validation loss of the three H200 runs, then applies the pre-registered interval and rule unchanged. The offsets are illustrations; nothing in this repository measures the card effect. At +0.01 the upper end is -0.0001, so the rule would read 'effect' by that margin.

| H200 offset subtracted | `shared-rs1` mean difference | Welch 95% interval | verdict |
|--:|--:|---|---|
| -0.02 | -0.021 | [-0.061, +0.018] | inconclusive |
| -0.01 | -0.027 | [-0.066, +0.011] | inconclusive |
| +0.00 | -0.033 | [-0.072, +0.005] | inconclusive |
| +0.01 | -0.039 | [-0.079, -0.000] | effect |
| +0.02 | -0.045 | [-0.086, -0.005] | effect |

**What it does not settle.**

- **The gaps may be inflated.** The first four comparisons were the ones that looked largest after two seeds, and the five-seed gap is smaller in size than the two-seed mean for `rt-hash` (+0.057 to +0.045), `df-1` (-0.104 to -0.088) and `rt-group-g8-m4` (+0.077 to +0.036), and `df-3` changes sign (-0.077 to +0.009). The two shared-expert arms shrink the same way (`shared-rs1` -0.056 to -0.033, `shared-rs2.5` -0.080 to -0.034). That pattern is what picking the largest apparent gaps produces, so treat the observed sizes as upper estimates.
- **No equivalence was shown.** The margin 'no effect larger than 0.05' was not reached by any completed comparison: no interval lies inside [−0.05, +0.05]. The two effects (`df-1`, `rt-hash`) are effects, not equivalences, and the intervals of `rt-group-g8-m4`, `df-3`, `shared-rs1` and `shared-rs2.5` are too wide to rule out a gap above 0.05. 'Inconclusive' is not 'no effect'.
- **`df-3` is wide because of one seed.** Final validation loss by seed 0 to 4 is 4.592, 4.597, 4.774, 4.619, 4.697; seed 2 (4.774) is the outlier against 4.59 to 4.70 for the rest. The half-width is 0.096 against about 0.04 expected.
- **Half-widths.** The pre-registration expected about 0.04; recomputed from the result files they are 0.037 (`df-1`), 0.041 (`rt-group-g8-m4`), 0.035 (`rt-hash`), 0.096 (`df-3`), 0.039 (`shared-rs1`) and 0.040 (`shared-rs2.5`).
- **Same data order.** `seed` changes the initialisation only; the training windows come in one fixed order, so the five seeds share the data order and the interval treats them as independent initialisations, which they are not for data order.
- **Throughput is not comparable.** tokens per second differ between these runs on the same GPU model (`bal-bias` seed 0 62.8k, `bal-bias-s2` 84.5k), and three of the `shared-rs1` runs used a different card: do not quote speed from this wave.

**Not run: 12 of the 36 planned runs.** All of Tier B: `df-alt`, `gran-256x32`, `gran-128x64` and `rt-sinkhorn` (seeds 2 to 4 each). They have no seed-wave result, and the earlier two-seed verdicts for them stand as they were. As an estimate, at the \$0.34 logged mean of the noise study (30M-token H100 runs) they would cost about \$4.1; at this wave's own logged mean (\$0.388 per run) about \$4.7; and the 8 Tier B runs already in the repository (seeds 0 and 1) cost \$0.11 to \$0.47 each, \$2.40 in total (mean \$0.30), which would put 12 more at about \$3.6. The first stage was stopped by the pre-registered budget guard: credits used 26.18 against the 26.00 stop line, billed cost \$0.00. Two earlier batches (14 runs, about \$5.6 of credit) had been cancelled by local tooling errors (a stray process kill and a tool timeout ended the client, which cancelled the running jobs), and that spend left too little for the rest. The second stage's cost is the logged `cost_usd` of its 6 runs (see [What it cost](#what-it-cost)); Modal's billing is the source of truth for what was charged.

### Global-batch balancing (#8)

**Question.** The usual balance loss is computed per batch. Qwen's variant computes the load fractions over a bigger window. Does counting expert use over the last W batches (W=8, W=64) beat the plain per-batch loss (W=1), and does the per-sequence variant show the opposite end?

**What we ran.** Softmax router, aux-loss α = 0.001, 64 experts, top-8, 30M tokens, seeds 0 and 1. W=1 is the existing `bal-aux-1e-3` baseline. A per-sequence loss (`bal-aux-seq`, seed 0 only) is the reference at the other end. Code: `aux_window` in `moelab/moe.py`; table rebuilt by `tools/gb_report.py`.

| Arm | val s0 / s1 | Δval s0 / s1 | MaxVio s0 / s1 | dead s0 / s1 | in-sequence entropy s0 / s1 | token-class MI s0 / s1 | Verdict (loss) |
|---|---|---|---|---|---|---|---|
| W=1 (baseline) | 4.6393 / 4.7265 | — | 0.95 / 0.79 | 0 / 0 | 0.9648 / 0.9685 | n/a / 0.2270 | — |
| W=8 | 4.6658 / 4.6819 | +0.027 / -0.045 | 0.91 / 0.83 | 0 / 0 | 0.9678 / 0.9651 | 0.2136 / 0.2120 | inconclusive |
| W=64 | 4.6459 / 4.6878 | +0.007 / -0.039 | 1.33 / 1.27 | 0 / 0 | 0.9589 / 0.9586 | 0.2226 / 0.2335 | inconclusive |
| per sequence | 4.7959 | +0.157 | 0.27 | 0 | 0.9926 | n/a | reference (one seed) |

**In plain English.** Counting use over a longer window changes nothing you can measure in the final model. Δval stays between -0.045 and +0.027, and the seeds disagree in sign. The W=1 baseline's own two seeds are 0.087 apart, which is as big as any effect here. W=64 does leave a mark during training: with a window that long the router can sit unbalanced for a while before the loss reacts. Between 3M and 27M tokens the layer-averaged MaxVio peaks at 4.7 / 4.6 for W=64 against 1.9 / 2.3 for W=1, with up to 24 / 20 dead experts in one layer (W=1: 4 / 14); all of it recovered by the end.

**Caveats.** The token-class MI of the baseline `bal-aux-1e-3` seed 0 is n/a: that checkpoint exists and was used in the placement and serving studies, but the MI analysis was not run on it (there is no `results/full/ana_model_bal-aux-1e-3.json`), so the MI comparison rests on seed 1. The per-sequence reference is a single seed. Entropy and MI are means over the 12 layers.

### Group-limited routing (#9)

**Question.** If the 64 experts are split into 8 groups (one group per GPU) and each token may only use experts from m groups, how much communication does that save and what does it cost in loss?

**What we ran.** Sigmoid router with the bias balancer (the `bal-bias` recipe), top-8, groups scored by the sum of their top-2 selection scores, m = 4, 2, 1, seeds 0 and 1, 30M tokens. GPUs per token comes from the 8-GPU simulation with experts in contiguous order (one group = one GPU); the all-to-all MiB per 1,024-token sequence is the `theory.all_to_all_bytes` formula with k replaced by the measured mean number of distinct GPUs, so it is **modelled, not measured**. Table: `tools/group_report.py`.

| Arm | val s0 / s1 | Δval s0 / s1 | MaxVio s0 / s1 | dead s0 / s1 | GPUs / token | modelled all-to-all MiB / seq | Verdict (loss) |
|---|---|---|---|---|---|---|---|
| unlimited (bal-bias) | 4.6067 / 4.5974 | — | 1.22 / 1.71 | 1 / 1 | 5.40 | 170 | — |
| m=4 of 8 groups | 4.7032 / 4.6549 | +0.096 / +0.057 | 0.66 / 1.08 | 0 / 1 | 3.97 | 125 | inconclusive |
| m=2 of 8 groups | 4.8425 / 4.8161 | +0.236 / +0.219 | 0.56 / 0.74 | 0 / 0 | 2.00 | 63 | **loses** |
| m=1 of 8 groups | 5.0222 / 4.9813 | +0.415 / +0.384 | 0.07 / 0.06 | 0 / 0 | 1.00 | 32 | **loses** |

**In plain English.** The trade is steep. Limiting each token to 2 groups cuts GPUs per token 2.7× and the modelled all-to-all by the same factor, MaxVio falls 2.2× / 2.3×, and the loss gets worse by 0.24 / 0.22: far above the noise. One group is 0.42 / 0.38 worse. Only m=4 is near the noise (+0.096 / +0.057; seed 1 is below 0.09), and it saves only 1.36× in GPUs per token, which does not meet the 2× mechanism bar. At this scale the data does not support "limit routing and lose nothing"; with 8 experts per token out of 64 the router has little freedom to give up.

**Caveats.** `bal-bias` seed 0 had no checkpoint when the group-limited analysis ran, and it was not re-run, so its placement row is missing and the seed-1 value (5.40 GPUs per token) stands in for both seeds in the table. One placement only (contiguous, one group per GPU). Dead experts are 0 or 1 for every arm: inconclusive.

### Hash routing (#10)

**Question.** Is a router needed at all? A fixed random table that maps each token id to 8 experts (Hash Layers) has no router, no balance loss and perfectly stable routing. How much worse is it than the learned `bal-bias` router?

**What we ran.** `rt-hash` and `rt-hash-s1`: same recipe and 30M tokens as `bal-bias`, router replaced by the fixed table. The baseline and the hash runs all ran on an H100 80GB.

| Arm | val s0 / s1 | Δval s0 / s1 | MaxVio s0 / s1 | dead s0 / s1 | tokens / s s0 / s1 | topic MI s0 / s1 | Verdict (loss) |
|---|---|---|---|---|---|---|---|
| learned (bal-bias) | 4.6067 / 4.5974 | — | 1.22 / 1.71 | 1 / 1 | 62,802 / 75,012 | not computed | — |
| hash routing | 4.6763 / 4.6422 | +0.070 / +0.045 | 0.77 / 0.77 | 0 / 0 | 176,901 / 176,376 | 0.00096 / 0.00091 | inconclusive |

**In plain English.** Hash routing is worse by +0.070 / +0.045 (both seeds the same sign, both under 0.09: inconclusive), but it is about 2.4-2.8× faster in tokens per second (approximate: the two baseline seeds differ by 19% in speed, 62.8k vs 75.0k), because there is no router and every layer sees the same fixed load. The MaxVio of 0.77 / 0.77 is the Zipf skew of token frequencies (the same in every layer), not something training can fix. MaxVio improves 1.6× / 2.2×, so it does not reach 2× on both seeds. Token identity alone predicts the document topic barely at all (topic MI about 0.0010), as expected for a table.

**Caveats.** The throughput gap is large and the baseline runs may have shared hardware conditions, so read it as a direction, not a measured constant. There is no baseline topic-MI analysis, so no ratio is claimed.

### Expert granularity (#17)

**Question.** Hold total (about 8,192 per layer) and active FFN width fixed and cut it into more, smaller experts: 8 × 1024 (top-1), 16 × 512, 32 × 256, the 64 × 128 baseline, 128 × 64, 256 × 32. Does finer granularity help?

**What we ran.** The `bal-bias-seq` recipe, 30M tokens, seeds 0 and 1; baseline `bal-bias-seq`. Top-k scales so that the active width is the same.

| Arm | val s0 / s1 | Δval s0 / s1 | MaxVio s0 / s1 | dead s0 / s1 | tok/s (s0) | GPU | Verdict (loss) |
|---|---|---|---|---|---|---|---|
| 64 × 128 (bal-bias-seq) | 4.6569 / 4.6852 | — | 0.53 / 0.49 | 0 / 0 | 103,028 | H100 | — |
| 8x1024 (top-1) | 5.0438 / 4.9890 | +0.387 / +0.304 | 0.15 / 0.19 | 0 / 0 | 245,197 | H100 | **loses** |
| 16x512 | 4.7092 / 4.6849 | +0.052 / -0.000 | 0.31 / 0.33 | 0 / 0 | 165,667 | H100 | inconclusive |
| 32x256 | 4.6360 / 4.6703 | -0.021 / -0.015 | 0.42 / 0.54 | 0 / 0 | 143,733 | H100 | inconclusive |
| 128x64 | 4.6847 / 4.7520 | +0.028 / +0.067 | 0.61 / 0.76 | 0 / 0 | 71,760 | H200, recompute | inconclusive |
| 256x32 | 4.7475 / 4.7068 | +0.091 / +0.022 | 0.65 / 0.74 | 0 / 0 | 43,675 | H200, recompute | inconclusive |

**In plain English.** Only top-1 with 8 big experts is clearly worse (+0.387 / +0.304), and its balance is easy (MaxVio 3.4× / 2.6× lower). From 16 to 256 experts the loss is flat within the seed noise (+0.052 / -0.000, -0.021 / -0.015, +0.028 / +0.067, +0.091 / +0.022); the 256 × 32 arm's seed 0 is +0.091 but its seed 1 is +0.022. MaxVio drifts up with granularity (under 2×). What does change is speed: tokens per second fall from 245,197 at 8 × 1024 to 43,675 at 256 × 32.

**Caveats (hardware).** The 128 × 64 and 256 × 32 arms (both seeds) ran on an **H200**, with activation recompute and a chunked LM head, which were chosen to fit 80 GB; all other rows and the baseline ran on an **H100 80GB**. Loss, val and MaxVio are not expected to depend on the card, but no same-seed pair on both cards exists, so a small card effect is not excluded; **tokens per second and peak memory are not comparable across cards**, and these two arms' throughput also includes the recompute cost. The throughput column is a systems observation, not a pass-rule metric.

### Shared experts (#18)

**Question.** Replace one routed expert by an always-on shared expert (63 routed top-7 plus a shared expert of width 128). How much of the layer's output should the shared expert carry (a scale of 1 or 2.5)?

**What we ran.** `bal-bias-seq` recipe, 30M tokens, two seeds, baseline `bal-bias-seq`; the [seed wave](#seed-wave-five-seeds-for-the-pre-registered-comparisons) later added seeds 2 to 4 of both shared arms and of the baseline.

| Arm | val s0 / s1 | Δval s0 / s1 | MaxVio s0 / s1 | dead s0 / s1 | tok/s (s0) | Verdict (loss) |
|---|---|---|---|---|---|---|
| 64 × 128 (bal-bias-seq) | 4.6569 / 4.6852 | — | 0.53 / 0.49 | 0 / 0 | 103,028 | — |
| shared, scale 1 | 4.6334 / 4.5964 | -0.024 / -0.089 | 0.56 / 0.44 | 0 / 0 | 116,507 | inconclusive |
| shared, scale 2.5 | 4.6021 / 4.5803 | -0.055 / -0.105 | 1.08 / 0.81 | 0 / 0 | 97,313 | inconclusive |

**In plain English.** Both shared variants are lower on both seeds, but not by enough: -0.024 / -0.089 (both seeds under 0.09) and -0.055 / -0.105 (seed 0 under 0.09). With scale 2.5 the shared expert dominates and MaxVio rises to 1.08 / 0.81 from 0.53 / 0.49: about twice on seed 0 but not on seed 1. A real effect of a few hundredths is possible; it cannot be separated from seed noise here.

**Five seeds (pre-registered).** Both variants stay *inconclusive* with five seeds each: `shared-rs1` minus `bal-bias-seq` is -0.033 with a Welch 95% interval of [-0.072, +0.005], and `shared-rs2.5` is -0.034 with [-0.074, +0.006]. Each interval includes 0 and neither lies inside [-0.05, +0.05], so by the pre-registered rule neither is an effect nor 'no effect larger than 0.05'. The five-seed gap is smaller than the two-seed mean (-0.056 and -0.080 as means of the two seeds), as for the other comparisons. Seeds 2 to 4 of `shared-rs1` ran on an H200 (the rest on an H100 80GB); no same-seed run exists on both cards, so a card effect on loss is not excluded, and a +0.01 offset would be enough to turn the `shared-rs1` verdict to 'effect' while `shared-rs2.5` (all H100) stays inconclusive. See the [seed wave](#seed-wave-five-seeds-for-the-pre-registered-comparisons) for the table and the caveats. Not measured: the shared/routed output-norm ratio (the monitoring metric of [#23](https://github.com/sourav-dhar/moe-lab/issues/23) was run once, on an arm without a shared expert).

### Dense-first layers (#19)

**Question.** Should the first layer(s) be ordinary dense FFNs, and where should the MoE layers go?

**What we ran.** One dense layer first (`df-1`), three (`df-3`), or alternating dense and MoE (`df-alt`); the dense layer has width 1024 so active FFN parameters match, total parameters shrink as layers go dense. `bal-bias-seq` recipe, 30M tokens, two seeds.

| Arm | val s0 / s1 | Δval s0 / s1 | MaxVio s0 / s1 | dead s0 / s1 | tok/s (s0) | Verdict (loss) |
|---|---|---|---|---|---|---|
| all 12 layers MoE | 4.6569 / 4.6852 | — | 0.53 / 0.49 | 0 / 0 | 103,028 | — |
| first layer dense | 4.5791 / 4.5558 | -0.078 / -0.129 | 0.40 / 0.48 | 0 / 0 | 130,450 | inconclusive |
| first 3 dense | 4.5915 / 4.5969 | -0.065 / -0.088 | 0.53 / 0.75 | 0 / 0 | 146,217 | inconclusive |
| alternating dense / MoE | 4.6058 / 4.6107 | -0.051 / -0.075 | 0.38 / 0.33 | 0 / 0 | 184,125 | inconclusive |

**In plain English.** All three layouts are better on both seeds (-0.078 / -0.129, -0.065 / -0.088, -0.051 / -0.075) with fewer total parameters and more throughput, but each has at least one seed under 0.09. A free improvement is plausible and unproven. MaxVio does not move 2× on both seeds in any arm.

**Does the first MoE layer balance worst?** The handbook reports that the first MoE layers balanced worst in one large run (Motif 3). I could not reproduce that here. Taking the mean of the last 20 logged MaxVio values of each MoE layer in the ten dense-first runs with logs (`df-1` and `df-3`, five seeds each), the first MoE layer has the largest MaxVio in 1 of 10 runs (`df-1-s1`). In the seed-0 runs it is the fifth-largest of 11 layers in `df-1` (0.43, against 0.49 for the largest, the fifth MoE layer) and the second-largest of 9 in `df-3` (0.73, against 0.96 for the last layer). `docs/phase2.json` (`facts.first_moe_layer_maxvio`) lists every run.

**Caveats (hardware).** `df-alt` seed 1 ran on an **H200**; everything else here ran on an H100 80GB. Its val loss (4.6107) is valid, but its tokens per second and peak memory are not comparable with the other dense-first runs. The tokens-per-second column above shows seed 0 only for that reason.

### Real expert parallelism: measured vs simulated

Section 6 above used a **simulation**: real routing from a trained model, experts assigned to 8 virtual GPUs, bytes counted from a formula. Those numbers (12.5% of copies staying home, 0.59 ms on NVLink, 5.3 ms on one network card) stay as they are and are **simulated**. Phase 2 added a real expert-parallel layer (all-to-all dispatch and combine across processes) and ran it on a single node with 8 GPUs. **Hardware: the node was requested as H100 but reports NVIDIA H200 for every run reported here; the numbers are H200 numbers.** No trained checkpoint is used: layers are freshly initialised, tokens are random ids, and routing is `even` (forced balanced), `collapsed` (forced onto 16 experts) or `natural` (the router as initialised). Two shapes: *small* (12 layers, 384 wide; 8 sequences of 1,024 tokens, 8,192 tokens per GPU) and *large* (8 layers, 1,024 wide; 4 sequences of 1,024 tokens, 4,096 tokens per GPU; the file calls them tier0 and large). Weak scaling: every GPU always processes the same local batch, data parallel degree = 8 / EP. GPU correctness check passed: EP output and gradients equal the single-GPU layer (largest relative error 3.5e-07 in fp32, 1.2e-04 in bf16).

<p align="center"><img src="figures/ep_step_breakdown.png" width="92%" alt="Step-time breakdown for EP = 1, 2, 4, 8, balanced and collapsed routing, on two shapes, measured on 8 GPUs"></p>
<p align="center"><sub><i>Measured step-time breakdown with expert parallelism on 8 GPUs (H200). Source: <code>results/ep</code>.</i></sub></p>

**Throughput (tokens per second per GPU, H200).** 'Balanced' is forced-even routing, 'collapsed' forces every token onto 16 experts; at EP = 1 nothing is sent anywhere, so a collapsed router there only shows the cost of the hottest experts' work. The small-shape EP = 4 balanced row is the noisiest (a slow rank in the gradient sync); the v2 re-measurement of the same configuration, below, is 73 ms per step.

| EP degree | small, balanced | large, balanced | small, collapsed | large, collapsed |
|---|---|---|---|---|
| EP = 1 | 138,820 | 54,679 | 13,662 | 7,905 |
| EP = 2 | 103,405 | 52,829 | 76,412 | 34,298 |
| EP = 4 | 73,431 | 56,413 | 61,297 | 30,809 |
| EP = 8 | 93,340 | 57,019 | 57,237 | 29,382 |

**All-to-all share of the step (balanced / collapsed):**

| EP degree | small shape | large shape |
|---|---|---|
| EP = 2 | 8% / 29% | 7% / 30% |
| EP = 4 | 16% / 50% | 10% / 52% |
| EP = 8 | 11% / 53% | 11% / 54% |

- **EP did not speed this model up.** Both shapes fit on one GPU, so plain data parallelism wins when nothing forces EP: from EP=1 to EP=8 the small shape goes from 138,820 to 93,340 tokens/s/GPU (-33%), the large shape from 54,679 to 57,019 (+4%, inside the ±10% run-to-run noise). What EP buys is memory: peak per GPU for the large shape, balanced, falls from 23.4 GiB at EP=1 to 14.7 GiB at EP=8.
- **Imbalance is the dominant cost.** With a balanced router the all-to-all takes 11% of the EP=8 step. When the router collapses onto 16 experts (rank load max/mean 4.0), the share becomes 53% and the step is 1.63× (small) / 1.94× (large) slower than the balanced step. This is the practical case for the balancing in section 3: it decides whether the all-to-all is a tenth of the step or half of it. The measured share includes waiting for the busiest rank.
- **Measured bytes match the formula.** Off-rank bytes measured over the model's `all_to_all_bytes` is 1.00 for every balanced configuration at EP=2, 4, 8. The simulation's byte counts were right. Effective all-to-all bandwidth at balanced load is 194 to 234 GB/s per GPU (EP=2 and EP=8).

**Overlapping the all-to-all with compute (two micro-batches).** The standard trick is to split the batch and run one half's all-to-all while the other half computes. It did **not** help in this implementation, before or after a review fix:

<p align="center"><img src="figures/ep_overlap_v2.png" width="80%" alt="Step time with overlap off and on, version 1 and the re-measurement version 2"></p>

| shape | EP | v1 on / off (1 run) | v2 on / off (median of 3 interleaved repeats) |
|---|---|---|---|
| small | 4 | 1.07 | 1.24 |
| small | 8 | 1.54 | 1.26 |
| large | 4 | 1.24 | 1.16 |
| large | 8 | 1.40 | 1.15 |

v1 was slower in 24 of 24 paired comparisons (overlap-on step time was 1.07× to 1.97× the overlap-off time). A review then found that the v1 code was not rank-uniform and made one micro-batch wait for all side-stream work, so v1 could have been an artefact. The fixed code was **re-measured** (v2): 12 of 12 paired runs are still slower, by 1.15× to 1.26× (median), with under 10% spread between repeats. The honest reading: overlap does not pay off here, and the reason is visible in the breakdown. With overlap on, the forward pass grows because the permute stage (with its host syncs) runs once per micro-batch (small shape, EP=8: 8.3 → 16.1 ms) and the expert kernels run on half-size inputs (6.9 → 9.5 ms), while the forward all-to-all that could be hidden is only 4.9 ms. The **backward all-to-alls are issued by autograd on the compute stream and are not overlapped at all.** This says nothing about a fused schedule on two nodes, and a version that removes the host syncs and overlaps the backward is not built.

**Not measured:** more than one node, group-limited routing on real hardware, the grouped-GEMM backend (it stalled in a first attempt, so `bmm` is used), an end-to-end loss curve with EP.

### Placement and serving studies (#26, #27)

These are evaluation-only studies on trained checkpoints (original checkpoints, corrected code; an earlier run on substitute checkpoints is kept in `results/studies/` for the record and labelled v1). **Hardware: NVIDIA L4**, so nothing here is a speed measurement. Domains are keyword-labelled documents of the held-out text (40% of tokens get a label), so "cross-domain" is a coarse test.

**EP placement (#26).** Which GPU should hold which expert? *In-order* is experts 0-7 on GPU 0 and so on; *greedy* is the EPLB idea (heaviest expert first onto the lightest GPU, fitted on a sample of traffic); *replicas* adds copies of the hottest experts. "Same" means fitted and evaluated on the same domain, "cross" fitted on one domain and evaluated on another. Number = max GPU load over mean (1.00 is perfect), 8 GPUs, mean over layers:

| checkpoint | in-order | greedy, same | greedy, cross | replicas (16 GPUs), same / cross | excess cut, same / cross |
|---|---|---|---|---|---|
| bal-bias | 1.180 | 1.059 | 1.141 | 1.087 / 1.262 (greedy 1.104 / 1.258) | 3.0× / 1.3× |
| bal-bias-s1 | 1.253 | 1.062 | 1.139 | 1.091 / 1.262 (greedy 1.176 / 1.299) | 4.1× / 1.8× |
| bal-aux-1e-3 | 1.226 | 1.046 | 1.127 | 1.073 / 1.242 (greedy 1.100 / 1.245) | 4.9× / 1.8× |
| bal-aux-1e-3-s1 | 1.226 | 1.039 | 1.115 | 1.062 / 1.205 (greedy 1.073 / 1.216) | 5.7× / 2.0× |
| bal-bias-seq | 1.107 | 1.040 | 1.103 | 1.065 / 1.206 (greedy 1.081 / 1.180) | 2.7× / 1.0× |
| bal-bias-seq-s1 | 1.095 | 1.037 | 1.095 | 1.057 / 1.198 (greedy 1.074 / 1.174) | 2.5× / 1.0× |

Greedy placement removes most of the imbalance when traffic looks like what it was fitted on (every one of the six checkpoints improves by 2.5× or more: it **wins**), but under a domain shift the cut is only 1.00× to 1.96×, so it does not meet the 2× bar on both seeds. Replicating the hottest experts adds only 1.18× to 1.94× on top of greedy (same domain) and nothing under shift. Replicas pay off only for a router that never learned to balance (`bal-none`, a single seed): on 16 GPUs greedy leaves it at 1.811 (same domain) and replicas bring that to 1.068. Excess cut in the last column is (in-order − 1) / (greedy − 1) on 8 GPUs; all numbers are in `results/studies/SUMMARY.md`.

<p align="center"><img src="figures/studies_ep_placement_cross_domain_v2.png" width="92%" alt="Max over mean GPU load by placement method when the placement is fitted on a different domain, 8 and 16 GPUs"></p>

**Fewer experts at serving time (#27a).** A model trained with top-8 is run with k' = 6, 4, 2 experts per token (weights renormalised). Δ val loss against k' = 8 on 2M held-out tokens:

| checkpoint | k' = 6 | k' = 4 | k' = 2 |
|---|---|---|---|
| bal-bias | +0.028 | +0.206 | +0.722 |
| bal-bias-s1 | +0.025 | +0.141 | +0.723 |
| bal-aux-1e-3 | +0.009 | +0.046 | +0.200 |
| bal-aux-1e-3-s1 | +0.008 | +0.038 | +0.175 |
| bal-bias-seq-s1 | +0.020 | +0.107 | +0.485 |

Dropping to k'=6 is cheap (+0.008 to +0.028); k'=2 is not (+0.18 to +0.72, a counted loss on every checkpoint). k'=4 depends on how the model was balanced: the bias-balanced models lose more (+0.206 and +0.141) than the aux-loss ones (+0.046 and +0.038). The choice of weight denominator (renormalise, keep the original mass, or none) has no consistent winner; using no denominator at all is far worse.

<p align="center"><img src="figures/studies_k_at_serving_v3.png" width="92%" alt="Five panels, one per checkpoint, of the change in validation loss against serving k' = 8, 6, 4 and 2 on a symmetric-log axis, for three weight denominators: renormalised and original-mass rise from 0 at k' = 8 to 0.18 to 0.72 at k' = 2, while no normalisation is already 0.2 to 1.2 above the baseline at every k'."></p>

<details>
<summary>The same five panels in one row (first version, small text)</summary>

<p align="center"><img src="figures/studies_k_at_serving_v2.png" width="92%" alt="The same five panels in one row: validation loss change against serving k for each checkpoint and weight denominator."></p>

</details>

**More experts than trained (analysis, `ana_model_*.json`).** The same question in the other direction: a model trained with top-8 is asked for k' = 16 or 24 experts per token (the layer's own routing rule with only `top_k` changed, kept scores renormalised). On six from-scratch checkpoints with learned routers (`moe-scratch`, `bal-aux-1e-3-s1`, `bal-gb-w8`, `bal-gb-w8-s1`, `bal-gb-w64`, `bal-gb-w64-s1`) the loss goes **up**, by +0.016 to +0.035 at k' = 16 and +0.043 to +0.087 at k' = 24 against k' = 8 (262,144 held-out tokens, one evaluation per checkpoint). More experts is not free quality, plausibly because the extra experts were never trained to be mixed in. (`up-shared`, trained with top-4 plus a shared expert and tested only up to k' = 12, is not included.) The upcycled `up-partition` rises more (+0.074 and +0.270) and the two hash-routed runs far more (+0.32 at k' = 16, +0.95 and +0.98 at k' = 24; a fixed table has no scores to rank the extra experts). The curves are in the "Top-k at inference" cell of [notebook 05](notebooks/05_inside_the_experts.ipynb); `docs/phase2.json` (`facts.more_experts_at_serving`) holds every value.

**Low-bit experts (#27b).** Fake-quantised weights (group size 32), Δ val loss against the unquantised model; "+ attn" also quantises attention:

| checkpoint | int8 experts | int4 experts | int4 + attn | MXFP4 experts | MXFP4 + attn |
|---|---|---|---|---|---|
| bal-bias | +0.0000 | +0.0011 | +0.0033 | +0.0032 | +0.0051 |
| bal-bias-s1 | -0.0000 | +0.0011 | +0.0027 | +0.0028 | +0.0031 |
| bal-aux-1e-3 | -0.0000 | +0.0009 | +0.0030 | +0.0034 | +0.0054 |
| bal-aux-1e-3-s1 | +0.0000 | +0.0008 | +0.0032 | +0.0025 | +0.0050 |
| bal-bias-seq-s1 | -0.0000 | +0.0007 | +0.0032 | +0.0028 | +0.0049 |

int8 changes the loss by at most 0.0000; int4 and MXFP4 by +0.0007 to +0.0054. Far below 0.09, so no cost is detected at group size 32. That is not a claim of zero cost: it is 2M held-out tokens and loss only, and fake quantisation (rounding the weights, running bf16 kernels) is not a real low-bit kernel.

<p align="center"><img src="figures/studies_expert_quantisation_v2.png" width="92%" alt="Validation loss change after fake quantisation of expert weights, by scheme and checkpoint"></p>

**Routing flips (#27c).** Does the set of chosen experts change if the router runs in bf16 or the batch size differs? Fraction of tokens whose top-8 set differs from the fp32-router, batch-16 reference (mean over the 12 layers, so cascades are included):

| checkpoint | bf16 router | batch 1 | batch 4 | other dispatch backend | loss change, bf16 router |
|---|---|---|---|---|---|
| bal-bias | 9.1% | 0.22% | 0.20% | 0.0% | -0.00002 |
| bal-bias-s1 | 6.8% | 0.20% | 0.17% | 0.0% | +0.00019 |
| bal-aux-1e-3 | 3.7% | 0.38% | 0.37% | 0.0% | -0.00004 |
| bal-aux-1e-3-s1 | 3.4% | 0.37% | 0.38% | 0.0% | -0.00002 |
| bal-bias-seq-s1 | 4.2% | 0.12% | 0.11% | 0.0% | -0.00011 |

Flips are real (3.4% to 9.1% of tokens change at least one expert with a bf16 router) but they cost nothing measurable: held-out loss moves at most 0.00019. The other dispatch backend flips 0% of tokens. Replaying the reference routing is a useful determinism tool; its "zero flips" is true by construction and is not reported as a result.

<p align="center"><img src="figures/studies_routing_flips_v2.png" width="92%" alt="Fraction of tokens whose chosen experts change under router precision, batch size and dispatch backend"></p>

### Balancer shootout (#20)

**Question.** Which way of keeping the experts balanced gives the lowest MaxVio at the same loss, and at what speed? Seven balancers (two seeds each, the same 30M-token recipe, 64 experts, top-8) against the two baselines already above (sign bias and softmax with an auxiliary loss), plus one forced-even control (15 runs in all, \$5.37 as logged).

**The balancers.** *Quantile, lagged* solves each expert's bias from the previous step's scores (a single update applied at the next step, so it is causal: this is the cited method and **the headline arm**). *Quantile ORACLE* solves the bias from the same batch it then routes, so it sees the tokens it is balancing and is **not causal**: it is a ceiling for what quantile balancing can reach, not a method you can train with. The ORACLE + EMA arm is the same non-causal solve with an exponential average (0.9) that started from zero. *Linear bias* moves the bias in proportion to the load error (gamma 3e-3, and gamma 1e-3 matched to the sign baseline); *sigmoid + aux* adds the auxiliary loss to a sigmoid router; *softmax + aux + z-loss* adds a z-loss of 1e-3. *Forced-even* routes on random logits: its loss is not a quality result (val 5.0854); it only gives a throughput ceiling. MaxVio is the mean of the last 20 logged values of the layer-averaged MaxVio, dead experts are the most seen in the last 20 logs.

| Arm | val (seed 0 / 1) | MaxVio | dead (max, last 20 logs) | Δval vs sign bias | Δval vs softmax + aux | tok/s vs forced-even |
|---|---|---|---|---|---|---|
| sign bias (baseline) | 4.607 / 4.597 | 1.215 / 1.707 | 6 / 17 | n/a | n/a | 0.33 / 0.40 |
| softmax + aux 1e-3 (baseline) | 4.639 / 4.727 | 0.947 / 0.790 | 0 / 1 | n/a | n/a | 0.70 / 0.65 |
| quantile, lagged single update (causal; the cited method) | 4.647 / 4.629 | 0.128 / 0.151 | 0 / 0 | +0.040 / +0.032 (inconclusive) | +0.008 / -0.097 (inconclusive) | 0.70 / 0.70 |
| quantile ORACLE, same-batch solve (non-causal ceiling) | 4.611 / 4.587 | 0.009 / 0.006 | 0 / 0 | +0.004 / -0.011 (inconclusive) | -0.029 / -0.140 (inconclusive) | 0.59 / 0.59 |
| quantile ORACLE + EMA 0.9 (non-causal; EMA started from zero) | 4.672 / 4.640 | 0.173 / 0.181 | 0 / 0 | +0.066 / +0.043 (inconclusive) | +0.033 / -0.087 (inconclusive) | 0.47 / 0.45 |
| linear bias (gamma 3e-3) | 4.650 / 4.617 | 0.380 / 0.393 | 0 / 0 | +0.043 / +0.020 (inconclusive) | +0.010 / -0.110 (inconclusive) | 0.64 / 0.65 |
| linear bias (gamma 1e-3, matched to baseline) | 4.754 / 4.659 | 0.930 / 0.874 | 11 / 15 | +0.148 / +0.061 (inconclusive) | +0.115 / -0.068 (inconclusive) | 0.54 / 0.58 |
| sigmoid + aux 1e-3 | 4.660 / 4.599 | 0.783 / 0.736 | 0 / 0 | +0.054 / +0.001 (inconclusive) | +0.021 / -0.128 (inconclusive) | 0.66 / 0.68 |
| softmax + aux 1e-3 + z-loss 1e-3 | 4.793 / 4.771 | 1.494 / 1.630 | 6 / 5 | +0.186 / +0.174 (loses) | +0.153 / +0.045 (inconclusive) | n/a (H200) |

**Verdicts (the pass rule above).**

- **Lagged quantile against sign bias: inconclusive on loss** (Δval +0.040 / +0.032), **mechanism passes**: MaxVio 0.128 / 0.151 against 1.215 / 1.707, 9.5× and 11.3× lower. Against softmax + aux it is also **inconclusive on loss** (Δval +0.008 / -0.097: the seeds disagree in sign, so the -0.097 does not count) and the mechanism passes again (0.947 / 0.790 to 0.128 / 0.151, 7.4× and 5.2× lower). So the causal method keeps loss where the baselines have it and balances several times better; it does not beat them on loss.
- **The same-batch quantile ORACLE is a non-causal ceiling, not a result about a trainable balancer.** It reaches MaxVio 0.009 / 0.006 (136.4× and 278.7× lower than sign bias) at a loss inside the noise (Δval +0.004 / -0.011 against sign bias, -0.029 / -0.140 against softmax + aux, **inconclusive**). The gap between 0.128 and 0.009 is what the one-step lag costs in balance, not in loss.
- **Softmax + aux + z-loss loses to sign bias** (Δval +0.186 / +0.174) and is inconclusive against softmax + aux. Linear bias at gamma 3e-3 balances well (MaxVio 0.380 / 0.393) with no dead experts; at the matched gamma 1e-3 it leaves 11 and 15 dead experts in the last 20 logs (sign bias: 6 and 17) and no mechanism win. Sigmoid + aux is inconclusive on both measures.

**Speed.** Tokens per second are a fraction of the forced-even control (189,653 tok/s on its own run). The lagged quantile runs at 0.70 and 0.70 of it, the same as softmax + aux, while the oracle (0.59) is slower. Each arm is a different job on a different node: the two sign-bias runs differ from each other by 75,012 against 62,802 tok/s, so a throughput difference of that size is node noise and not a property of the balancer. The two softmax + z-loss runs landed on an H200 (not comparable with the H100 ceiling, shown as n/a).

**What this does not show.** One recipe, 30M tokens, two seeds; the loss gaps are all below or inside the seed noise, so "same loss" means "not distinguishable here". Sources: `results/full/run_sh-*.json`, `results/studies/shootout.{json,md}` (built by `tools/shootout_report.py`).

### Muon against AdamW (#22)

**Question.** Does the Muon optimizer (each weight-matrix update orthogonalised, so every step has the same size in every direction) train this MoE to a lower loss than AdamW in the same 30M tokens? Four runs: Muon at peak learning rate 2e-3 (the AdamW value) and at 1e-3, two seeds each, \$1.65 in total as logged. The AdamW arms are the existing `bal-bias-seq` runs (val 4.657 / 4.685), not re-run; they came from an earlier commit, and the AdamW code path is unchanged (a unit test checks the new `make_opt` returns a bit-identical optimizer for AdamW). Muon got two learning rates and no other tuning; AdamW's 2e-3 was tuned earlier in this repo.

| Arm | val (seed 0 / 1) | Δval vs AdamW | MaxVio (seed 0 / 1) | dead (max, last 20 logs) | tok/s slower than AdamW |
|---|---|---|---|---|---|
| AdamW, peak lr 2e-3 (baseline) | 4.657 / 4.685 | n/a | 0.526 / 0.495 | 0 / 0 | n/a |
| Muon, peak lr 2e-3 | 4.347 / 4.348 | -0.310 / -0.337 | 0.897 / 0.811 | 6 / 3 | 6% / 16% |
| Muon, peak lr 1e-3 | 4.483 / 4.477 | -0.173 / -0.208 | 0.935 / 1.091 | 7 / 7 | 17% / 14% |

**Verdict: Muon wins on loss, at both learning rates (pass rule).** The loss gain is 0.17 to 0.34. That is 6× to 12× the observed seed spread of the AdamW baseline (0.028, the two seeds' difference) and 1.9× to 3.7× the 0.09 threshold, with both seeds agreeing in sign. **MaxVio is inconclusive**: AdamW's MaxVio divided by Muon's is 0.59 and 0.61 at 2e-3 (0.56 and 0.45 at 1e-3), so Muon's is higher on both seeds, but not by 2× on both seeds. Throughput is lower, by the percentages in the table (same GPU model).

**Things that may affect the MaxVio and dead-expert comparison.** Under Muon an expert that received no token in a step is *frozen*: its weights, weight decay and momentum are left as they were. Under AdamW an idle expert keeps drifting on its momentum. That is a real difference in what "dead" means between the two arms, and the dead-expert counts above (a few experts idle at some log in the last 20 under Muon, none under AdamW) are not a like-for-like measure. Also, the fused gate|up matrix of each expert is orthogonalised as one matrix (not gate and up separately), and the fused qkv attention weight as one matrix: a choice, not the only one; the router, norms, embedding and LM head stay on AdamW.

**What this does not show.** One scale (30M tokens, 21M active parameters), two seeds, two Muon learning rates and an AdamW rate tuned on its own side; Muon's own weight decay, momentum and scale were not tuned. It does not say Muon is better at 1B or at 100B tokens. Sources: `results/full/run_opt-muon*.json`, `results/full/muon_summary.json` (built by `tools/muon_report.py`).

### Dispatch backends and capacity factor (#28)

**Question.** How should the tokens be grouped for the experts: a per-expert Python loop, one padded batched matmul (bmm), or a grouped GEMM (gmm, `torch._grouped_mm`)? What does a capacity factor (dropping the assignments an expert cannot take) and activation recompute cost? One MoE layer on one NVIDIA H100 80GB HBM3 (torch 2.8.0+cu128), 32,768 tokens, width 384, top-8, matched active width, forward + backward, bf16, 10 timed steps per repeat and 3 repeats per configuration, 150 configurations in 281 s of container time. These are throughput measurements, so the verdict is effect size against the repeat ranges (non-overlapping ranges), not the training pass rule. The recorded cost of this job is **not in the result files** (only the container seconds are).

**Routing regimes.** *Balanced* is the router as initialised (near-uniform, an untrained router), *collapsed* sends every token to the same 8 experts, *even* is forced round-robin.

| Layer tok/s (dropless) | E = 16 | E = 64 | E = 256 |
|---|---|---|---|
| balanced, loop | 2.72M | 1.05M | 0.31M |
| balanced, bmm | 3.80M | 3.63M | 3.14M |
| balanced, gmm | 5.07M | 4.97M | 4.37M |
| collapsed, bmm | 3.16M | 1.13M | 1.04M |
| collapsed, gmm | 4.95M | hung (watchdog) | hung (watchdog) |

**Findings.**

1. **loop → bmm: bmm wins.** Balanced bmm is 1.4× / 3.5× / 10.2× faster than the loop at 16 / 64 / 256 experts (ranges do not overlap). The loop's time grows with E; bmm and gmm barely move.
2. **bmm → gmm: gmm wins where it ran.** 1.28× to 1.57× faster than bmm. On the collapsed regime at 64 and 256 experts (experts with no tokens) gmm hit the 40 s watchdog; there bmm itself falls back to the loop (layout `loop`, no padding) and ties it, so a collapsed router leaves bmm at loop speed. A separate verification run (`results/dispatch/verify_gmm.json`) confirmed that the balanced 64-expert gmm rows really ran grouped-mm: step 6.53 ms against 6.60 ms in the main run, output matching the loop to a relative error of 8.57e-09.
3. **Capacity factor: cheaper only because it drops work.** 6 of 100 dropless-versus-cf comparisons are within noise. Where no assignment is dropped (63 cells) the step time changes by -0.9% to +7.3% (median +2.9%): mostly slower, the cap bookkeeping. Where assignments are dropped (37 cells), 31 are faster, which is the dropped work. Balanced routing at cf 1.0 already drops 0.2% / 2.5% / 6.0% of assignments at 16 / 64 / 256 experts; at cf 2.0 no balanced cell drops. Collapsed 64-expert bmm at cf 1.0 drops 73% and pads 3.75×.
4. **Recompute costs time and does not reliably save memory.** In 25 cells the step is +14% to +37% slower, peak memory moves by -21% to +25%, and the peak was *higher* with recompute in 2 of them. This is one layer in isolation, so only that layer's gathered tokens and activations are rebuilt; allocator state also moves the peak.

**Caveat.** The repeats of a configuration run back to back in one container on one card: the spread (0.34% median, 4.9% worst over 150 configurations) is run-to-run on one GPU, a lower bound on real variation across cards and days. "Balanced" is an untrained router. How much a model's step the MoE layer takes decides the end-to-end gain. Sources: `results/dispatch/run1.jsonl`, `results/dispatch/SUMMARY.md` (built by `tools/dispatch_report.py`), figure `figures/dispatch_backends.png`.

### Public models (#30)

OLMoE and Qwen4 side by side (issue #30 stays open).

**Question.** Do the analyses of this repo (router statistics, simulated expert placement, expert pruning) say the same thing on released MoEs as on the 21M-active-parameter models above? Inference only, one checkpoint each, one text sample (FineWeb-Edu, 64 calibration sequences and 512 held-out sequences of 2,048 tokens: 1,048,576 held-out tokens), no weights or text published, statistics only. **OLMoE-1B-7B-0924** (16 layers, 64 experts, top-8, bf16, one A100 80GB, 735 s of job time) and **Qwen4-35B-A3B-FP8** (40 layers, 256 experts, top-8, one H200 141GB, 522 s). **The Qwen4 statistics come from the FP8-quantised checkpoint** (block-wise e4m3 experts, router and attention in bf16), not from the bf16 weights: those (56.8 B parameters) were not tried, the 68 GB FP8 checkpoint was used on a 141 GB card. The two jobs ran on different GPU models and their dollar cost is **not recorded** in the result files.

| | OLMoE-1B-7B | Qwen4-35B-A3B (FP8) |
|---|---|---|
| held-out loss, nats/token (perplexity) | 2.1488 (8.57) | 2.1979 (9.01) |
| MaxVio per layer, mean (range) | 1.20 (0.70 to 2.36) | 6.12 (3.59 to 11.36) |
| dead experts / near-dead (< 10% of mean), all layers | 0 / 0 | 20 / 1,960 (about 49 per layer) |
| router entropy / ln E, mean | 0.901 | 0.966 |
| first-choice repeat, consecutive tokens (chance) | 0.170 (0.0254) | 0.318 (0.0164) |
| 8-GPU simulated max/mean load: in order → greedy | 1.177 → 1.042 | 1.340 → 1.056 |
| imbalance excess (max/mean - 1) cut by greedy | 4.24× | 6.12× |
| greedy + replicas (m = 8 / 16) | 1.038 / 1.038 | 1.056 / 1.051 |
| oracle placement (fitted on the held-out counts) | 1.016 | 1.000 |

Both models are far from the evenly-used regime of the small models trained here: MaxVio of several units, and in Qwen4 a few experts that never fire. Greedy placement fitted on 64 calibration sequences cuts the 8-GPU imbalance excess by 4.24× and 6.12× on held-out text (the pass rule's 2×, applied to the excess). Replicas do not help beyond greedy here: on OLMoE the replica placements use 9 and 10 slots per GPU (64 experts over 8 GPUs is 8 slots plain) and on Qwen4 they use 33 and 34 slots per GPU, **not 32**, which is what plain greedy uses: the 1.056 and 1.051 for Qwen4 are therefore with a bigger memory budget than the 1.056 and buy nothing for it.

**Expert pruning (delta in held-out loss, nats/token; random is the mean of 3 seeds, the three values in brackets).** REAP-style score = mean over calibration tokens routed to an expert of gate weight × the L2 norm of its output; frequency = how many calibration tokens the expert received. A score beats random only if its delta is below the lowest random seed by more than the random seeds' own spread (the training pass rule is for stochastic training and does not apply to a deterministic evaluation of a released checkpoint). OLMoE pruning is measured on all 1,048,576 held-out tokens. **Qwen4's pruning uses the first 128 held-out sequences only (262,144 tokens, unpruned loss 2.1162, not the 2.1979 above): compare those numbers only with each other.**

| Model | Removed per layer | REAP-style Δ | Frequency Δ | Random Δ |
|---|---|---|---|---|
| OLMoE | 12.5% | 0.1039 (better than random (clear win)) | 0.1529 (better than random (narrow win, under 3×)) | 0.1899 (0.1842, 0.1990, 0.1865) |
| OLMoE | 25% | 0.2905 (better than random (narrow win, under 3×)) | 0.5391 (worse than random) | 0.4495 (0.4224, 0.4694, 0.4566) |
| OLMoE | 50% | 1.0929 (better than random (clear win)) | 2.5212 (worse than random) | 1.6514 (1.6022, 1.6559, 1.6959) |
| Qwen4 | 25% | 0.0431 (better than random (clear win)) | 0.0061 (better than random (clear win)) | 0.1941 (0.2090, 0.1913, 0.1821) |

**An observation, not a finding: the ordering reverses between the two models.** On OLMoE the REAP-style score is best at every share and frequency pruning is a narrow win at 12.5% (about 2.1× the random spread, under 3×) and worse than random at 25% and 50%. On Qwen4, at 25%, frequency is the best of the three and REAP-style second. This is one checkpoint each, one calibration set, and one removal share on Qwen4, so "the simplest score is the best" holds for **this checkpoint, this calibration set and this 25% share**, and is not a general statement. The random seeds measure selection noise only; calibration-set noise was not measured.

**What each rule removes on Qwen4 at 25%** (recomputed from the study file: the calibration counts, the held-out counts and the REAP scores). The frequency rule removes 1.8% of a layer's calibration assignments on average (worst layer 3.2%; on the held-out counts 1.8%, worst 3.3%) and 71% of the experts it removes are near-dead on the held-out counts (45% to 100% by layer). The REAP-style rule removes 9.2% of the routing mass on the calibration counts (worst layer 19.0%; held-out 10.0%, worst 20.5%) and only 28% of its removals are near-dead (9% to 69% by layer). The two removal sets overlap by 44% on average. **Confound:** the REAP-style score is a per-token mean of gate weight × output norm, so it ignores how often an expert is used; it removes about five times more routing mass than the frequency rule. That alone could explain the worse loss and has to be ruled out before the ordering is put down to FP8 noise.

**Hypotheses (none tested here).** (1) With about 49 near-dead experts per layer, removing the least-used 25% costs little: frequency pruning is almost free on Qwen4. (2) The REAP-style score goes through FP8 dequantisation (one checked expert shows a 3.25% relative difference between the dequantised and the FP8-linear output, norm ratio 1.001): a noisy score could scramble the ranking; given the confound above this is the weaker explanation. (3) Gate weight × output norm may simply be a worse ranking than count for this model. On OLMoE the mass argument does not carry over: its frequency rule removes 14.5% of the held-out routing mass at 25% against 17.9% for REAP-style (no near-dead experts: none of OLMoE's experts is near-dead), yet frequency loses there; the removal sets overlap by 61%.

**What this does not show.** Nothing about training, about bf16 Qwen4, about other calibration sets, other shares on Qwen4 (12.5% and 50% were not run), or other models of issue #30 (which stays open). Sources: `results/public/{olmoe,qwen4}/` (`*_study.json`, `SUMMARY.md`, `NOTES.md` for Qwen4), figures `figures/public_*`, built by `tools/public_report.py`.

### Sinkhorn routing (#12)

**Question.** Does Sinkhorn balanced assignment (BASE-style: 8 row/column rescaling iterations on softmax scores) keep experts even without an auxiliary loss, and does that survive at inference, where only plain top-k is used? Two training runs (seeds 0 and 1, the usual 30M-token recipe, \$0.56 as logged for both) plus two follow-up measurements: the balance of the router that actually serves tokens, and a same-host step-time A/B.

**Two routers behind one name.** During training the Sinkhorn selection looks at the whole batch to even out the columns, so a token's experts depend on **other tokens in the batch, future tokens included: it is non-causal**. It is never used at inference, which uses plain top-k on the raw scores. The MaxVio logged during training is therefore the *training-path* MaxVio, of a router that cannot be deployed. The *eval-path* MaxVio measures the deployed router on 196,608 held-out tokens (eval mode, mean over the 12 layers, NVIDIA L4).

| Checkpoint | training-path MaxVio | eval-path MaxVio (mean over layers) | eval-path worst layer | dead experts, all 12 layers (eval path) | val | val − train |
|---|---|---|---|---|---|---|
| `rt-sinkhorn` | 0.533 | 2.291 | 4.41 | 4 | 4.716 | 0.099 |
| `rt-sinkhorn-s1` | 0.519 | 2.117 | 3.42 | 2 | 4.665 | 0.085 |
| `bal-aux-1e-3` | 0.947 | 0.898 | 3.65 | 0 | 4.639 | 0.054 |
| `bal-aux-1e-3-s1` | 0.790 | 0.739 | 2.52 | 0 | 4.727 | 0.055 |
| `bal-bias` | 1.215 | not measured | not measured | not measured | 4.607 | 0.056 |
| `bal-bias-s1` | 1.707 | not measured | not measured | not measured | 4.597 | 0.054 |

For the aux-loss baselines the two paths are the same router, so their training and eval figures agree up to batch size (32,768 tokens in training, 196,608 here). Training-path MaxVio is the mean of the last 20 logs of the layer-averaged value, as everywhere in Part II.

**Verdicts (pass rule).**

- **The mechanism does not carry to inference (headline): loses.** The deployed router is 2.6× and 2.9× *less* balanced than softmax + aux (eval-path MaxVio 2.291 / 2.117 against 0.898 / 0.739, worse by 2× or more on both seeds) and it leaves 4 and 2 experts dead, against 0 for the baseline. The training-path MaxVio of 0.533 / 0.519 is 2.28× and 3.29× lower than sign bias (1.215 / 1.707) and would pass the 2× rule, but it belongs to a non-causal router that is not deployed, and that comparison also changes the score function (softmax against sigmoid). It is not a statement about serving.
- **Loss against softmax + aux: inconclusive** (Δval +0.076 / -0.062; the seeds disagree in sign).
- **Loss against sign bias: inconclusive** (Δval +0.109 / +0.067; seed 1 is under 0.09).
- **Train/eval mismatch.** Validation minus final training loss is 0.099 / 0.085 for Sinkhorn against 0.054 to 0.056 for the aux and sign-bias baselines on both seeds: the model is validated with a router it was not trained with. Training losses are therefore not comparable across these arms.
- **Step time: no slowdown measured, with limits.** The earlier "no overhead visible" statement compared runs that had different throughputs and is replaced by one same-host A/B: one NVIDIA H100 80GB HBM3 container, one model, 100 steps each alternating 8 iterations and 0, 3 repeats, step-time ratio (8 iterations / 0) **0.895, 0.851, 0.830**, mean 0.858. It used random tokens and an untrained router, so it says nothing about a trained router, and the cause of the faster 8-iteration steps was not investigated (one untested idea: more even loads shorten the batched expert matmuls).

**What this does not show.** One recipe, 30M tokens, two seeds; the loss gaps are inside the seed noise (see *Why so many results are inconclusive*). Nothing here says Sinkhorn is a bad training-time balancer; it says its balance is a property of a router the model cannot use at inference, and that the model does not learn to balance without it. The eval-path and A/B jobs record no dollar cost. Sources: `results/full/run_rt-sinkhorn*.json`, `results/sinkhorn/` (`SUMMARY.md`, `sinkhorn_evalpath.json`, `sinkhorn_ab.json`); code `tools/modal_sinkhorn.py`.

### Deletion tuning on an MoE (#13)

**Question.** Deletion tuning learns which weights to delete (a trainable mask on the expert weights) instead of fine-tuning them. On an MoE, does it adapt the model to new text while deleting a small fraction of the expert weights, and how does it compare with one-shot deletion (Wanda, whole experts) and with training the weights? One trained checkpoint (`moe-scratch`, 12 layers, 64 experts, top-8), one NVIDIA L4, 400 steps of 24 × 1,024 tokens, global grad-norm clip 1.0 on every trained arm. **Every arm is a single seed.**

**v1 is superseded and was a flawed design.** The first run tuned on data the checkpoint had already seen in pretraining (a topic slice of the pretraining data; 3% deletion): deletion tuning moved the target loss by -0.008 and plateaued, one-shot Wanda moved it by +0.0000, and full fine-tuning by -0.053. A model has little left to learn from text it has seen, so "no effect" in v1 said little about deletion tuning. The v1 files stay in `results/deletion/seed0/` for the record and are not used below.

**v2: unseen target text.** WikiText-103 (CC BY-SA 3.0; only statistics and fingerprints are published, no text): train 6,000,000 tokens from 1,588 articles, validation 500,000 tokens from 116 disjoint articles, tokenised with the repo's GPT-2 BPE. Off-domain loss is measured on the repo's FineWeb-Edu held-out set. Base loss: 4.8765 on the target and 3.9649 off-domain, so the shift is real. Δ is the change against the base model on the same windows; negative is better.

| Arm | weights removed | Δ target | Δ off-domain | off-domain cost per unit of target gain | verdict (target) |
|---|---|---|---|---|---|
| One-shot Wanda, eta 1/32 | 3.12% | -0.0000 | +0.0000 | n/a | inconclusive (one seed) |
| One-shot Wanda, eta 1/2048 | 0.049% | -0.0000 | +0.0001 | n/a | inconclusive (one seed) |
| REAP whole-expert deletion, one-shot (24 of 768 experts) | 3.12% | +0.0018 | +0.0030 | n/a | inconclusive (one seed) |
| Deletion tuning, eta 1/32, mask lr 2e-3 | 4.63% | -0.699 | +0.204 | 0.29 | inconclusive (one seed) |
| Deletion tuning, eta 1/2048, mask lr 5e-4 | 1.23% | -0.663 | +0.160 | 0.24 | inconclusive (one seed) |
| REAP deletion, survivors trained, lr 5e-5 | 3.12% | -0.844 | +0.264 | 0.31 | inconclusive (one seed) |
| Full fine-tuning, lr 2e-4 | 0 | -1.010 | +0.535 | 0.53 | inconclusive (one seed) |

**What the numbers say, and what they do not.**

- **One-shot deletion does nothing measurable here.** Wanda at eta 1/32 and 1/2048 and one-shot REAP expert deletion (24 of 768 experts) change either loss by at most 0.003.
- **Learning the mask lowers the target loss.** Mask-only deletion tuning gives -0.699 (eta 1/32, mask lr 2e-3, 4.63% of expert weights deleted at the end, 3.25% at the start) and -0.663 (eta 1/2048, mask lr 5e-4, 1.23% deleted, 0.18% at the start) on the unseen target, while off-domain loss rises by +0.204 and +0.160. This is domain adaptation with forgetting, not a free gain. The comparison arms: trained REAP expert deletion -0.844 / +0.264 off-domain, full fine-tuning (lr 2e-4) -1.010 / +0.535.
- **Effect sizes are large but unreplicated.** The effects are 7 to 11 times the 0.09 threshold, but each arm is one seed, so by the pass rule every arm is *inconclusive (one seed)*. That label is about the evidence, not about the size of the effect.
- **No ranking of deletion tuning against fine-tuning.** The arms used different learning rates (mask 2e-3 and 5e-4, trained experts 5e-5, full fine-tuning 2e-4) and the trained-expert and fine-tuning arms were still improving at the last step, while deletion tuning had stopped moving. The off-domain cost per unit of target gain is lowest for deletion tuning in this table, which is a description of these runs only.
- **The mask freezes early (dynamics log).** The share of mask logits still in the trainable band falls from 1.00 at step 0 to 0.011 at step 100 for eta 1/32 (and 0.035 at step 100 for eta 1/2048); the hard-mask target loss is flat from step 200 (4.178 at step 200 and 4.178 at step 400 for eta 1/32). So the sharpening schedule fixes the mask after roughly 100 to 200 steps. Whether a gentler schedule would reach a lower loss was not tested.
- **Routed and router-blind masks overlap a lot.** The Jaccard overlap of the deleted sets of routed and router-blind Wanda masks is 0.84 (eta 1/32) and 0.83 (eta 1/2048); the router-blind arm was not trained in v2. The deleted fraction per expert correlates with the expert's load on the target text (mean per-layer Spearman 0.47 and 0.42).

**Differences from the paper.** This version masks the gate-and-up and the down projections of each expert (`w_gu` and `w_d`) where the paper masks the gate projection only; masks are unstructured; the eta 1/32 arm uses a sparsity target 64× the paper's 1/2048; and the eta 1/32 arm used mask lr 2e-3 where the paper uses 5e-4. The eta 1/2048 arm did use 5e-4. **The eta 1/32 arm at mask lr 5e-4, the direct test of the learning-rate difference, was not run: the compute budget ran out.** A seed-1 replicate of every arm and a lower-lr full fine-tuning arm (5e-5) were also cut. The logit initialisation puts a few kept weights below zero, so the hard mask starts at 0.18% deleted for eta 1/2048 (nominal 0.05%): at the paper's sparsity the initial noise, not the Wanda quantile, sets the starting mask.

**Cost.** Not recorded: the result files hold per-arm wall-clock seconds (2308 s summed over the v2 arms on one L4) but no dollar amount, and the preparation and any cancelled starts are in no file. Sources: `results/deletion/v2/` (`SUMMARY.md`, per-arm JSON, `corpus_wikitext103.json`), `results/deletion/seed0/` (v1); code `moelab/deletion.py`, `tools/modal_deletion_v2.py`; the table regenerates with `tools/deletion_v2_report.py`.

### Monitoring metrics (#23): the first monitored run

**Question.** Does the monitoring code of [PR #83](https://github.com/sourav-dhar/moe-lab/pull/83) log what it should on a real GPU run, and does switching it on leave training unchanged? This is a check of the logging, not a comparison of techniques: one run, one seed, no pass-rule verdict, and nothing below is a claim beyond the logged numbers.

**What we ran.** `mon-ref`: the `bal-bias-seq` recipe (sigmoid router with the sign bias and the 1e-4 sequence loss, 64 × 128, top-8, 30M tokens, seed 0) with `monitor=True` and 8 simulated ranks, on an H100 80GB. The run config says `backend: bmm`, the default dispatch backend (`bal-bias-seq` ran on the same one), so the per-expert output norms were measured on the `bmm` path; **the `gmm` backend was not run on a GPU, so its segment-norm path is still untested there.** There is no shared expert, no capacity, `nonfinite_guard` is off and `monitor_nodes` is 0, so the shared/routed ratio, the intended demand, the guard count and the node fan-out are not logged (`None`). The second arm, `mon-forced-even` (the forced-uniform run), has **not** been run. Numbers: [`results/full/ana_mon_ref.json`](results/full/ana_mon_ref.json), written by `python tools/monitor_report.py` from `run_mon-ref.json`, `logs/full/mon-ref.jsonl` and the five `bal-bias-seq` runs.

**Does monitoring change training?** The same recipe ran without monitoring as `bal-bias-seq` (seed 0). Final validation loss 4.6625 against 4.6569, a difference of +0.0056; across the 20 evaluation points the difference ranges from -0.033 to +0.028 (mean absolute 0.012, `mon-ref` higher at 13 of 20), and the logged training loss differs by 0.012 on average. The five unmonitored seeds end between 4.6113 and 4.6852 (standard deviation 0.030), so `mon-ref` lies inside that range. GPU non-determinism is expected to move two runs apart, and the run alone cannot separate that from an effect of monitoring. Compared key by key, mean of the last 10 logs against `bal-bias-seq` seed 0 (and the range of its five seeds): window MaxVio 0.367 against 0.402 (0.323 to 0.413) and gradient norm 0.236 against 0.221 (0.215 to 0.244) lie inside the range, dead experts are 0 in both. **Three training-curve keys lie outside the five-seed range: entropy and z below, maxvio_max above.** Router entropy is 3.618 against 3.686 (3.648 to 3.722); the logged mean square of the router log-sum-exp, `z` (what a z-loss would penalise; none was used), is 16.24 against 17.47 (17.23 to 18.99); `maxvio_max`, the largest window MaxVio of any layer, is 0.977 against 0.737 (0.654 to 0.922). The summed balance loss `aux` is above the range by 0.000004 (0.001285 against a maximum of 0.001281), and tokens per second is below it (95,451 against 99,071 to 111,393). With one monitored run it is not known whether that is run-to-run variation or an effect; the CPU tests show identical layer outputs and gradients with monitoring on or off, in float64. Throughput on this pair was 95,451 against 103,028 tokens per second (7.4% lower), 373 against 346 s of wall time and 55.8 against 55.6 GiB peak; one pair of runs, and throughput varies between runs on the same card (see the seed wave), so this is not a measured overhead. Logged cost \$0.41 against \$0.38 (Modal's billing is the source of truth).

**What the monitoring keys read.** Layer values are means over the 12 MoE layers unless a maximum or minimum is named; the last row covers a 5-step window and the first a 10-step window.

| Key | First logged row (step 10) | Final row (step 915) | Reference |
|---|--:|--:|---|
| Window MaxVio (the older metric) | 3.343 | 0.214 | |
| Micro-batch MaxVio: mean, p95 (means over layers) / max (over layers) | 4.761 / 6.331 / 6.984 | 0.289 / 0.379 / 0.986 | |
| Per-sequence MaxVio: mean, p95 (means over layers) / max (over layers) | 5.884 / 6.462 / 7.000 | 1.152 / 2.167 / 6.047 | |
| Max q, entropy of q | 0.127, 2.079 | 0.207, 1.981 | uniform 0.125, 2.079 (ln 8) |
| Max1/Max2, mixture RMS | 1.009, 0.354 | 1.177, 0.386 | uniform 1.000, 0.354 |
| Top-k mass | 0.129 | 0.427 | uniform 0.125 (k/E) |
| Expert output norm: max/median (max over layers), min/median (min over layers) | 1.650, 0.761 | 4.598, 0.056 | even 1, 1 |
| Rank MaxVio, contiguous / greedy placement (8 ranks) | 0.480 / 0.025 | 0.033 / 0.010 | |
| Ranks per token (fan-out, of k = 8) | 5.378 | 5.425 | |
| Parameter norm / expert parameter norm | 224.4 / 175.7 | 653.1 / 543.6 | |
| Zero-gradient fraction, all / experts | 0.113 / 0.139 | 0.000 / 0.000 | |

At the final row the per-layer values (layers numbered from 0) differ a lot: micro-batch MaxVio (mean over calls) runs from 0.141 in layer 0 to 0.556 in layer 10, and layer 10 also has the largest per-sequence mean (2.465) and rank MaxVio (0.092; its busiest simulated rank holds 178,886 of 1,310,720 assignments, the lightest 148,976); the largest expert max/median is in layer 11 (4.598) and the smallest min/median in layer 1 (0.056). The per-sequence maximum reaches 6.047 at its worst layer, against a floor for random routing of 0.238 at the sequence scope.

The eval-time probes run on 4 validation windows (4,096 tokens) at each of the 20 evaluations. At the last evaluation the bf16 router changes a token's expert set in 2.05% of tokens on average over layers (1.29% to 6.10% by layer; 0.256% of expert slots); at the first evaluation (1.5M tokens) it was 9.89% (3.93% to 29.15%). Routing the same windows with the learned router against forced-uniform random logits: micro-batch MaxVio 0.564 against 0.097 and per-sequence mean 0.978 against 0.199 (the noise-floor formula gives 0.119 and 0.238 at these token counts, an upper estimate), max q 0.209 against 0.137 (uniform reference 0.125).

Not covered: the `gmm` backend on a GPU, the forced-uniform monitored run, a shared-expert or capacity run under monitoring, the node fan-out, and items 10 and 11 (not implemented, [#85](https://github.com/sourav-dhar/moe-lab/issues/85)). See the [monitoring guide](docs/learn/monitoring-metrics.md) for each metric.

### Expert-choice routing (#11)

**Question.** Expert choice inverts the routing decision: every expert takes its top-c tokens of the micro-batch, so each expert gets exactly the same number of tokens with no balancing loss. Does that change the validation loss against ordinary token choice, and what does it cost? Eight training runs (seeds 0 and 1, the usual 30M-token recipe, 64 × 128 experts, top-8 on average): `ec-cf1` (capacity factor 1: the same expert compute as top-8) and `ec-cf2` (capacity factor 2: the compute of top-16), and two token-choice controls, `ec-ctl-k8` and `ec-ctl-k16`, that share the expert-choice gate convention. The eight runs cost \$2.73 as logged in `cost_usd` (all H100; Modal billing is the source of truth). The comparisons and their pass rule were written down in [`docs/learn/expert-choice.md`](docs/learn/expert-choice.md) before any of these runs, and the ReMoE runs of the next section ran in the same wave.

**Two things change at once unless you control for them.** (1) The selection: in training the expert-choice router looks at the whole micro-batch, so a token's experts depend on **other tokens of the batch, future tokens included: it is non-causal**. The validation loss reported here is the *evaluation path*, plain token-choice top-k of the same scores, which is causal; the training loss is not comparable with it. (2) The gate convention: expert-choice arms use the raw softmax score of each kept pair as the gate (`norm_topk=False`), while the existing softmax baselines `bal-aux-1e-3` and `bal-bias` renormalise the kept scores to sum to 1. The controls are token choice with softmax and an aux loss of 1e-3 and the raw gates, so that `ec-cf1` against `ec-ctl-k8` changes the selection only (the aux loss is off for expert choice and on at 1e-3 for the control), and `ec-cf2` against `ec-ctl-k16` does so at the same expert compute. The gate convention alone is `ec-ctl-k8` against `bal-aux-1e-3`: their configurations differ in `norm_topk` only.

| Run | val, seed 0 / seed 1 | MaxVio (training path) | dead experts (last log) | tokens with no expert (training path) | val − train | tokens per second | peak GiB | logged cost |
|---|---|---|---|---|---|---|---|---|
| `ec-cf1` | 4.837 / 4.744 | 0.000 / 0.000 | 0 / 0 | 0.013% / 0.085% | 0.071 / 0.081 | 184,083 / 182,679 | 37.75 / 37.75 | \$0.249 / \$0.257 |
| `ec-ctl-k8` | 4.870 / 4.820 | 0.852 / 0.860 | 0 / 0 | 0.000% / 0.000% | 0.056 / 0.055 | 127,334 / 120,893 | 58.53 / 59.54 | \$0.313 / \$0.326 |
| `ec-cf2` | 4.725 / 4.772 | 0.000 / 0.000 | 0 / 0 | 0.000% / 0.000% | 0.138 / 0.135 | 125,464 / 127,083 | 49.89 / 49.89 | \$0.346 / \$0.342 |
| `ec-ctl-k16` | 4.792 / 4.790 | 0.763 / 0.540 | 0 / 0 | 0.000% / 0.000% | 0.055 / 0.054 | 84,849 / 86,715 | 21.78 / 21.78 | \$0.453 / \$0.444 |
| `bal-aux-1e-3` (renormalised gates) | 4.639 / 4.727 | 0.947 / 0.790 | 0 / 0 | not logged | 0.054 / 0.055 | 132,935 / 122,341 | 58.74 / 57.15 | \$0.299 / \$0.327 |
| `bal-bias` (sigmoid, renormalised) | 4.607 / 4.597 | 1.215 / 1.707 | 1 / 1 | not logged | 0.056 / 0.054 | 62,802 / 75,012 | 55.18 / 54.32 | \$0.600 / \$0.508 |

MaxVio is the mean of the last 20 logged values of the layer-averaged value, as everywhere in Part II; for expert choice it is measured on the training path, where every expert takes exactly c tokens. Tokens with no expert is the mean over the last 20 logs of the share of tokens that no expert picked (the layer-averaged `zero_tok`; 0 for token choice by definition). Val − train is the final validation loss minus the final training loss, a descriptive number, not a pre-declared metric. Throughput and peak memory are from different Modal workspaces and hosts and carry the differences in recipe (`ec-ctl-k16` and `ec-ctl-k8` differ in activation recompute and a chunked LM head; `ec-cf2` has neither), so they are facts about these runs, not a clean speed comparison.

| Comparison (seed 0 / seed 1) | Δval | verdict | what it isolates |
|---|---|---|---|
| `ec-cf1` against `ec-ctl-k8` | -0.032 / -0.076 | inconclusive | the selection, same raw gates, same compute |
| `ec-cf2` against `ec-ctl-k16` | -0.067 / -0.018 | inconclusive | the selection at the same expert compute (top-16) |
| `ec-ctl-k8` against `bal-aux-1e-3` | +0.230 / +0.093 | **loses** | the gate convention alone (`norm_topk` False against True) |
| `ec-ctl-k16` against `bal-aux-1e-3` | +0.153 / +0.063 | inconclusive | gate convention and top-16 (context) |
| `ec-cf1` against `bal-aux-1e-3` | +0.198 / +0.018 | inconclusive | selection and gate convention together (context, not matched) |
| `ec-cf1` against `bal-bias` | +0.231 / +0.147 | **loses** | selection, gate convention and the score function (context, not matched) |
| `ec-cf2` against `bal-aux-1e-3` | +0.085 / +0.045 | inconclusive | selection, gate convention and top-16 (context, not matched) |
| `ec-cf2` against `bal-bias` | +0.118 / +0.175 | **loses** | selection, gate convention, score function and top-16 (context, not matched) |

**Verdicts (pass rule).**

- **Selection effect, capacity factor 1: inconclusive.** `ec-cf1` is lower than `ec-ctl-k8` on both seeds (-0.032 / -0.076) but both differences are under 0.09. It is a hint, not a result.
- **Selection effect, capacity factor 2: inconclusive.** `ec-cf2` against the compute-matched `ec-ctl-k16`: -0.067 / -0.018, lower on both seeds, both under 0.09.
- **Gate convention alone: loses.** Raw gates (`ec-ctl-k8`) are worse than renormalised gates (`bal-aux-1e-3`) by +0.230 / +0.093: both above 0.09 with the same sign, so the pass rule counts it, but seed 1 clears the line by only 0.003, and `bal-aux-1e-3` has a seed gap of 0.087 on its own. This is the confound the controls exist for: the unmatched rows above (+0.231 / +0.147 for `ec-cf1` and +0.118 / +0.175 for `ec-cf2` against `bal-bias`, which the pass rule counts as losses) mix the gate convention, the score function and the selection, and say little about expert choice itself.
- **Balance mechanism: met, by construction.** MaxVio on the training path is 0.000 on every run of both capacity factors against 0.852 / 0.860 (`ec-ctl-k8`) and 0.763 / 0.540 (`ec-ctl-k16`), so the 2× rule is met on both seeds against both controls. That is a property of the mechanism (every expert takes exactly c tokens), not a finding. No dead experts at the last log (0 for all eight runs, so no 2× change is possible); the token-choice controls had up to 174 early in training, none at the end. The balance of the *deployed* router (the token-choice evaluation path) was **not measured**.
- **Tokens with no expert are rare.** On the training path the share is 0.013% / 0.085% of tokens for `ec-cf1` (the largest single layer reads 0.82%, seed 1) and about zero for `ec-cf2`; token choice has none by definition.
- **Validation minus training loss grows (descriptive).** 0.071 / 0.081 for `ec-cf1` and 0.138 / 0.135 for `ec-cf2`, against 0.056 / 0.055 and 0.055 / 0.054 for the controls, whose training and evaluation routers are the same. This is what a train/evaluation mismatch would produce, because the expert-choice training loss is measured with a selection that sees later tokens, and it is the same kind of gap as the Sinkhorn arms show. It is not a measurement of the mismatch: that needs the checkpoints.
- **Speed and memory (facts about these runs).** `ec-cf1` ran at 184,083 / 182,679 tokens/s against 127,334 / 120,893 for `ec-ctl-k8` (1.45× / 1.51×) and used 37.7 / 37.7 GiB against 58.5 / 59.5. The reason was not investigated and there is no same-host A/B; the runs were on different Modal workspaces.

**What this does not show.**

- **The train/evaluation measurements were not run.** `route_mismatch`, `loss_gap` and `leak_fraction` of `moelab/ec_study.py` need the checkpoints and a GPU evaluation. The four expert-choice checkpoints exist on a Modal volume but not in this repository, the controls kept none (`save=''`), and the evaluation was not paid for. So there is no number for how much the leaky training selection differs from the causal one, nor for the eval-path MaxVio and dead experts that serving would see.
- **Seed noise is the same size as the effects.** The pooled per-run SD is 0.029 (SD of a difference of two runs about 0.041). `ec-cf1` alone has a seed gap of -0.093 and `bal-aux-1e-3` of +0.087, both near the 0.09 line. Differences of 0.02 to 0.08 between two pairs of runs are within what the seeds alone produce.
- **One recipe, one scale, 30M tokens.** Nothing here speaks to larger models, other capacity factors, or the threshold-based causal variant (Expert Threshold Routing), which is not implemented. The raw-gate convention changes the layer output scale and no routed-scale arm of the router-numerics wave has run, so the best raw-gate setting is unknown.
- **Three Modal workspaces.** The two `ec-ctl-k8` runs, the six `ec-cf1`, `ec-cf2` and `ec-ctl-k16` runs and the ReMoE pair ran in three different workspaces, all on an H100 80GB; workspace rates differ, so the logged costs are a table-rate figure and not a bill. The baselines ran earlier, also on an H100.
- Sources: `results/full/run_ec-*.json` and `logs/full/ec-*.{jsonl,log}`; arms in `moelab/arms/expert_choice.py`; the numbers are rebuilt by `tools/export_phase2.py` (`expert_choice` block of `docs/phase2.json`) and a test recomputes every verdict from the run files.

### ReMoE: ReLU routing (#15)

**Question.** ReMoE replaces softmax and top-k by a ReLU on the router logits: an expert is active when its logit is positive, the number of active experts varies per token, and a controller with an adaptive coefficient holds the share of closed gates at a target, 1 − 8/64 = 0.875. Does it match top-8 sign-bias routing (`bal-bias`) on loss at that sparsity? Two runs (`rt-relu`, `rt-relu-s1`, the usual 30M-token recipe, 64 × 128 experts, one H100 each, \$1.53 as logged), with activation recompute and a chunked LM head as a memory precaution. The rule was written down in [`docs/learn/soft-moe-and-remoe.md`](docs/learn/soft-moe-and-remoe.md) before the runs: the run must hit the target (sparsity averaged over the last third of training, from 19.99M tokens: 32 of the 92 log points, within 0.05 of 0.875) on both seeds, a miss is read as inconclusive and not as a loss, and the loss is then judged by the pass rule against `bal-bias`.

| Run | val | Δval against `bal-bias` | sparsity, last third | hits target | active experts per token | MaxVio | dead experts (last log) | tokens with no expert | tokens per second | peak GiB | logged cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `rt-relu` | 4.692 | +0.085 | 0.929 (+0.054 from target) | no | 4.54 | 26.033 | 370 | 28.1% | 48,456 | 39.23 | \$0.75 |
| `rt-relu-s1` | 4.660 | +0.063 | 0.916 (+0.041 from target) | yes | 5.36 | 17.178 | 322 | 9.8% | 46,532 | 39.00 | \$0.78 |
| `bal-bias` | 4.607 | | | | 8 | 1.215 | 1 | | 62,802 | 55.18 | \$0.60 |
| `bal-bias-s1` | 4.597 | | | | 8 | 1.707 | 1 | | 75,012 | 54.32 | \$0.51 |

Sparsity is the layer-averaged share of closed gates (`curve['sparsity']`), averaged over the log points of the last third of training (from 19.99M tokens, 32 of the 92 log points); active experts per token is 64 × (1 − that sparsity); MaxVio and the other columns are the mean of the last 20 logged values as everywhere in Part II. For ReLU layers MaxVio is computed from the active-gate counts of each expert, and a layer with almost no active gates makes max over mean large, so it is read together with the dead-expert count. Throughput and peak memory include activation recompute and a chunked LM head, which `bal-bias` does not use, so they are not a clean comparison.

**Verdicts (pre-declared rule).**

- **Loss against `bal-bias`: inconclusive.** Δval +0.085 / +0.063: ReMoE ended higher on both seeds, but both gaps are under 0.09, so the pass rule counts no loss; it would be inconclusive even if seed 0 had hit the target. A second, separate reason: the sparsity target was also missed on seed 0 (0.929 against the 0.875 ± 0.05 band, by 0.004; seed 1 is inside it at 0.916), and by the pre-declared rule a miss is read as inconclusive.
- **Against `bal-aux-1e-3` (context): inconclusive.** Δval +0.053 / -0.066, the seeds disagree in sign.
- **The dead-gate failure mode showed up.** Sparsity started near dense (0.41 / 0.42 at the first log), crossed the target at 2.3M / 2.6M tokens (λ peaked at about 5.6e-04 and 3.9e-04, both at 2.0M tokens) and kept rising to a peak of 0.937 / 0.932 at 10.8M / 10.5M tokens. While sparsity is above the target the controller divides λ by 1.2 on every step, so λ fell to its numerical floor of 1e-30 by 13.4M tokens on both seeds and stayed there for the last 52 of 92 logged points. At the floor the controller can no longer act; sparsity stayed above the target to the end, drifting down to 0.925 / 0.909 at the last log. This clamp was never reached in the CPU tests.
- **Load is far less even than with sign bias (mechanism: loses).** MaxVio 26.033 / 17.178 against 1.215 / 1.707, and 370 / 322 dead experts of 768 at the last log against 1 / 1: both change by well over 2× on both seeds, in the worse direction.
- **The layers do very different things (descriptive, last 20 logs).** Layer 0 stays near dense (28.8 / 29.3 active experts per token on average over the 64), while the controller, which sees only the all-layer average, closes others almost completely. On seed 0 layers 4, 5 and 6 average 0.08, 0.01 and 0.21 active experts per token, and 92%, 99% and 80% of tokens get no expert there (layer 5 is effectively a skipped feed-forward). Seed 1 spreads the closed gates more evenly (no layer under half an expert on average; the largest no-expert share of any layer is 44%).
- **Not equal compute.** Averaged over the last third, ReMoE used 4.54 / 5.36 active experts per token against 8 for top-8, so its loss gap of +0.085 / +0.063 came with fewer expert activations per token on average. Equal *target* sparsity was not reached, and equal average sparsity would not be equal per-token compute anyway.

**What this does not show.** Two seeds of one setting (the paper's coefficient rule with `relu_lambda0` 1e-8 and α 1.2, one coefficient for the whole network, the repo's router init, fp32 router); nothing about the other λ settings, a near-dense warm-up or a per-layer target, which might avoid the dead layers. The rule tests whether the controller hits the target at 915 steps, and here it did not on one seed and only just on the other. No checkpoint evaluation was run, so there is no figure for how a ReMoE checkpoint behaves at serving time. The Soft MoE layer has no training arm. The pooled seed SD is 0.029; this pair's own seed gap is -0.032. Sources: `results/full/run_rt-relu*.json`, `logs/full/rt-relu*.{jsonl,log}`; arms in `moelab/arms/relu.py`; the numbers are rebuilt by `tools/export_phase2.py` (`remoe` block of `docs/phase2.json`) and a test recomputes the verdicts.

### Implemented, not run yet (needs GPU time)

The code of four pull requests (router numerics, Mixture-of-Depths, StableMoE with multi-token prediction, and the monitoring metrics) is implemented, tested on the CPU and merged. For three of them **nothing has been trained**, so this README states no result for them; the fourth, the monitoring metrics, has one run (`mon-ref`, reported in the section above) and one arm still to run. Expert choice ([#11](https://github.com/sourav-dhar/moe-lab/issues/11)) and ReMoE ([#15](https://github.com/sourav-dhar/moe-lab/issues/15)) were in this list until their ten runs finished; their results are in the two sections above. Each row is the run plan taken from the arm files (`moelab/arms/`) and the pull request that added it; the costs are estimates, not measurements: the logged mean is about \$0.34 per 30M-token H100 run, and the figure for each row is the pull request's own estimate: its runs times the logged cost of comparable runs (\$0.22 to \$0.60 per run) or a cost-guard figure. The comparisons and the pass rule are written down in the guide page of each study before any run, so they are not picked after the fact.

| Technique | Issue and PR | Arms (waves) | Runs | Estimated cost | Run command |
|---|---|---|--:|---|---|
| Router numerics: raw versus renormalised gates, routed scale, soft-cap, input and logit normalisation, bf16 router | [#21](https://github.com/sourav-dhar/moe-lab/issues/21), [PR #77](https://github.com/sourav-dhar/moe-lab/pull/77) | `rn-nonorm`, `rn-scale-0p5`, `rn-scale-2p83`, `rn-scale-8`, `rn-softcap-3`, `rn-innorm`, `rn-lognorm`, `rn-bf16`, two seeds each (`router-numerics`) | 16 | about \$5.4 to \$5.5 (16 x \$0.34 = \$5.4; the cost guard's \$5.55 is its ceiling) | `modal run --detach tools/modal_app.py --task wave --names router-numerics` |
| Mixture-of-Depths | [#14](https://github.com/sourav-dhar/moe-lab/issues/14), [PR #82](https://github.com/sourav-dhar/moe-lab/pull/82) | `mod-c125`, `mod-moe-c125` (two seeds each) and the references `mod-ref-dense-s1`, `mod-fm-dense`, `mod-fm-moe` (`mod`, `mod-refs`) | 9 | about \$2.3 to \$2.8 (the cost guard says \$1.74 but ignores the capacity) | `modal run tools/modal_app.py --task wave --names mod,mod-refs` |
| StableMoE router freeze and multi-token prediction, minimal slice | [#16](https://github.com/sourav-dhar/moe-lab/issues/16), [PR #81](https://github.com/sourav-dhar/moe-lab/pull/81) | `stable-f6m`, `mtp-d1`, two seeds each | 4 | about \$2.6 to \$3.1 | `modal run tools/modal_app.py --task train --names stable-f6m,stable-f6m-s1,mtp-d1,mtp-d1-s1` |
| The same, full | [#16](https://github.com/sourav-dhar/moe-lab/issues/16), [PR #81](https://github.com/sourav-dhar/moe-lab/pull/81) | adds the control `stable-ctl`, `stable-f15m`, `mtp-d2`, `mtp-d1-w01` (`stablemoe`, `mtp`) | 12 | about \$8.4 to \$9.9 (16.6 run-equivalents of \$0.51 to \$0.60, the cost of the `bal-bias` baseline) | `modal run tools/modal_app.py --task wave --names stablemoe,mtp` |
| Monitoring metrics: partly run (`mon-ref` ran, see above; `mon-forced-even` has not) | [#23](https://github.com/sourav-dhar/moe-lab/issues/23), [PR #83](https://github.com/sourav-dhar/moe-lab/pull/83) | `mon-forced-even` (`monitor`) | 1 | about \$0.34 (one run at the logged mean) | `modal run tools/modal_app.py --task train --names mon-forced-even` |

Everything above together is 38 runs and about \$16 to \$19 (the full StableMoE and MTP row, not the minimal slice, is counted once). Soft MoE has no training arm: only a reference layer and the tests that show it leaks the future ([#15](https://github.com/sourav-dhar/moe-lab/issues/15)); the router-freeze and multi-token-prediction arms of [#16](https://github.com/sourav-dhar/moe-lab/issues/16) have not run either. Two monitoring items are not implemented at all (max attention logit and the routing trace with token ids, [#85](https://github.com/sourav-dhar/moe-lab/issues/85)). Not covered by any of these arms: Mixture-of-Depths with expert parallelism, StableMoE's distilled-router stage, and the `gmm` dispatch backend under monitoring (`mon-ref` ran on `bmm`). Every term used here, and the metric each technique would be judged by, is in the [glossary](docs/GLOSSARY.md) and the [concept map](docs/CONCEPT_MAP.md).

### Honest limitations

- **Small scale, two seeds (five for six comparisons).** 30M tokens, 21M active parameters, seeds 0 and 1; the [seed wave](#seed-wave-five-seeds-for-the-pre-registered-comparisons) added seeds 2 to 4 for six comparisons only, and 12 of its 36 planned runs were never run. The pass rule is deliberately strict because seed noise is 0.087 on the baseline pair above and up to 0.09 elsewhere; a real effect of a few hundredths in shared experts or dense-first layers could be hiding under it (the five-seed shared-expert intervals still include both 0 and a gain of 0.07). (The seed-noise section above finds one pair that exceeds 0.09: `sh-linear-bias-g1e-3`, 0.096.)
- **Mixed GPUs.** Most phase-2 training ran on an H100 80GB. 10 runs landed on an H200: `gran-128x64` and `gran-256x32` on both seeds, `df-alt-s1`, the two softmax + z-loss shootout runs, and `shared-rs1` seeds 2 to 4. No same-seed run exists on both cards, so a small effect of the card on loss is not excluded (see the seed wave's card sensitivity for the one comparison where it matters); tokens per second, peak memory and cost are not comparable across the two cards. The EP benchmark was requested as H100 and ran on H200 nodes except one 2-GPU smoke run, and the placement and serving studies ran on NVIDIA L4.
- **Recompute arms.** The 128- and 256-expert granularity arms, `ec-ctl-k16` and the two ReMoE runs use activation recompute and a chunked LM head, so their throughput and peak memory include that cost.
- **Missing and substitute checkpoints.** `bal-bias` seed 0 had no checkpoint when the group-limited analysis ran (not re-run), so its placement row for group-limited routing is borrowed from seed 1. The global-batch seed-0 token-class MI of the baseline `bal-aux-1e-3` is n/a because the MI analysis was not run on that checkpoint, which exists and was used in the placement and serving studies. Placement and serving studies cover the checkpoints listed in the tables, not every run. The first (v1) placement and serving results used substitute checkpoints; v2 is the original checkpoints, and v1 is kept only for the record.
- **Simulated versus measured.** Section 6 and the group-limited all-to-all MiB are modelled from formulas; only the EP benchmark moved real bytes, and it used freshly initialised layers on random token ids.
- **One node.** No multi-node measurements, so nothing here speaks to the inter-node network that group-limited routing is designed for.
- **The overlap result is about this implementation.** The backward all-to-alls are not overlapped and the permute stage syncs with the host once per micro-batch; a fused schedule could behave differently.
- **Fake quantisation and keyword domains.** Quantisation is simulated by rounding weights; the domains behind "cross" are keyword labels on 40% of the tokens.
- **Public models (#30): FP8 checkpoint, one calibration set, mixed GPUs.** The Qwen4 numbers are from the FP8-quantised checkpoint (the bf16 weights were not tried: the run used a 141 GB H200 with the 68 GB FP8 files), pruning on Qwen4 was run at 25% only, on a reduced 128-sequence evaluation, with one calibration set of 64 sequences; calibration-set noise was not measured. OLMoE ran on an A100 and Qwen4 on an H200; the single-GPU dispatch benchmark ran on an H100 and the two softmax + z-loss shootout runs on an H200 (their tokens per second are not compared with the H100 ceiling). The pruning ordering reversal between the two models is an observation with untested hypotheses, not a finding.
- **Phase-2b costs.** The dispatch, OLMoE and Qwen4 jobs record seconds but no dollar cost in their result files, and launches that were lost or relaunched are in no file at all: the real spend is higher than the figures in "What it cost".
- **Shootout and Muon scale.** Both are 30M-token, two-seed results. In the shootout the loss gaps are inside the seed noise, so "same loss" means "not distinguishable here", and the tokens-per-second ratios mix nodes. Muon is compared at two learning rates against an AdamW rate tuned on its own side, and idle experts are frozen under Muon but keep drifting on momentum under AdamW, so the dead-expert counts are not like for like.
- **Sinkhorn (#12): the training-path MaxVio is not a serving number.** It comes from a non-causal selection that sees the whole batch and is never used at inference; the eval-path MaxVio (plain top-k, the deployed router) is the one to read, and it is worse than the aux baseline. The comparison with sign bias also changes the score function (softmax against sigmoid). The step-time A/B used random tokens and an untrained router on one host, so it does not speak to trained-router speed.
- **Deletion tuning (#13): one seed per arm, different learning rates.** Every arm is a single seed, so none carries a pass-rule verdict although the effects are far above 0.09; the arms used different learning rates, so there is no deletion-tuning-against-fine-tuning ranking; the paper's mask learning rate was run only at eta 1/2048 (the eta 1/32 arm at 5e-4 was not run for lack of budget); v2 masks two projections, unstructured, at a sparsity 64× the paper's. v1 (seen data) is superseded. WikiText-103 text is not redistributed (CC BY-SA 3.0, statistics only).
- **Expert choice (#11) and ReMoE (#15): two seeds, one recipe, mixed workspaces.** Every verdict is two seeds at 30M tokens against a seed noise of 0.029 per run; the only counted loss in the expert-choice wave is the gate convention (`ec-ctl-k8` against `bal-aux-1e-3`), and its second seed clears 0.09 by 0.003. The selection effect of expert choice is inconclusive at both capacity factors. The train/evaluation measurements (`route_mismatch`, `loss_gap`) were not run, so the leaky-versus-causal gap and the deployed router's balance are unmeasured; the descriptive val − train gap is not a substitute. The ten runs ran on an H100 80GB in three different Modal workspaces (the `ec-ctl-k8` pair in one, the six `ec-cf1`, `ec-cf2` and `ec-ctl-k16` runs in a second, the ReMoE pair in a third), so tokens per second, peak memory and logged cost are not same-host comparisons. The ReMoE loss row is inconclusive because both gaps are under 0.09, and its pre-declared sparsity target was also missed on seed 0; its controller's coefficient reached the numerical floor on both seeds, which is a property of this one setting, not of the method.
- **Seed noise (new section).** The pooled seed SD is estimated from 29 pairs at 30M tokens and 3 pairs at 50M, so it is itself uncertain by about 13%; the seeds-needed figures assume equal, normal noise and a true gap equal to the observed one. They are estimates, not guarantees.

---

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/divider-dark.svg"><img src="docs/art/divider-light.svg" alt="" width="100%"></picture></p>

## Technique guide

Each technique and study in this repo has a plain-English page in [`docs/learn/`](docs/learn/README.md): the idea, how it works with a small worked example (computed and checked with Python), why it might help and when it fails, what moe-lab tests, and how to read the result. The [companion page](https://sourav-dhar.github.io/moe-lab/#guide) has the same entries with an animated diagram each. For the terms and metrics those pages use, see the [glossary](docs/GLOSSARY.md). Statuses are updated as studies move from queued to results, and nothing above is removed when they do.

**How to read this repo.** The sections above are finished results: every number comes from a training log in `logs/` or a JSON in `results/`. The table below is the roadmap for what comes next ([epic #7](https://github.com/sourav-dhar/moe-lab/issues/7)): each row is a study that is queued, in review or finished, and will add its result to a section of this README when it lands. A loss difference counts only if |Δval| > 0.09 and both seeds agree in sign (seed noise at 30M tokens is 0.03 to 0.09); a mechanism metric (MaxVio, dead experts, GPUs per token) counts if it changes at least 2× on both seeds; anything else is reported as *inconclusive*.

| Technique | In one line | Issue | Status | Guide |
|---|---|---|---|---|
| **What is an MoE layer?** | Many small feed-forward experts and a router that picks a few per token. | – | primer (arms in this README) | [`00-what-is-an-moe-layer.md`](docs/learn/00-what-is-an-moe-layer.md) |
| **Router scoring: softmax vs sigmoid** | Softmax makes experts compete; sigmoid scores each independently, which suits bias balancing. | [#21](https://github.com/sourav-dhar/moe-lab/issues/21) | primer (arms in this README) | [`01-router-scoring.md`](docs/learn/01-router-scoring.md) |
| **Load balancing: aux loss vs bias** | Penalise uneven load in the loss, or nudge a per-expert bias after each step. | [#20](https://github.com/sourav-dhar/moe-lab/issues/20) | primer (arms in this README) | [`02-load-balancing.md`](docs/learn/02-load-balancing.md) |
| **Upcycling and growth** | Turn a trained dense FFN into experts, or clone experts to grow, and keep training. | – | primer (arms in this README) | [`03-upcycling-and-growth.md`](docs/learn/03-upcycling-and-growth.md) |
| **Global-batch load balancing** | Count expert load over many micro-batches instead of one, so balance is enforced on the average and experts may specialise. | [#8](https://github.com/sourav-dhar/moe-lab/issues/8) | results in [PR #44](https://github.com/sourav-dhar/moe-lab/pull/44): inconclusive | [`global-batch-balancing.md`](docs/learn/global-batch-balancing.md) |
| **Group / node-limited routing** | Restrict each token to experts in at most M groups (nodes), capping how many devices it reaches (bytes fall only with a per-node dispatcher). | [#9](https://github.com/sourav-dhar/moe-lab/issues/9) | results in [PR #37](https://github.com/sourav-dhar/moe-lab/pull/37): m=1, m=2 cost loss; m=4 inconclusive, also with 5 seeds (seed wave) | [`group-limited-routing.md`](docs/learn/group-limited-routing.md) |
| **Hash routing** | Pick each token's experts from a fixed table indexed by token id; nothing is learned. | [#10](https://github.com/sourav-dhar/moe-lab/issues/10) | results in [PR #38](https://github.com/sourav-dhar/moe-lab/pull/38): inconclusive on loss with 2 seeds, 2.4-2.8x faster; with 5 seeds (seed wave) slightly worse than bal-bias | [`hash-routing.md`](docs/learn/hash-routing.md) |
| **Expert-choice routing** | Invert the choice: each expert picks its top-c tokens, so load is perfectly even by construction. | [#11](https://github.com/sourav-dhar/moe-lab/issues/11) | results in Part II (code in [PR #79](https://github.com/sourav-dhar/moe-lab/pull/79)): the selection effect is inconclusive at both capacity factors; the raw-gate convention alone loses against renormalised gates; balance is perfect by construction; the train/evaluation measurements were not run (open issue [#11](https://github.com/sourav-dhar/moe-lab/issues/11)) | [`expert-choice.md`](docs/learn/expert-choice.md) |
| **Sinkhorn / BASE balanced assignment** | Solve routing as a balanced assignment so every expert gets an equal share, then use plain top-k at inference. | [#12](https://github.com/sourav-dhar/moe-lab/issues/12) | results in Part II: loss inconclusive; the balance does not carry to the deployed top-k router | [`sinkhorn-base.md`](docs/learn/sinkhorn-base.md) |
| **Soft MoE and ReMoE** | Make routing differentiable: Soft MoE mixes all tokens into slots (and leaks the future); ReMoE uses ReLU gates and stays causal. | [#15](https://github.com/sourav-dhar/moe-lab/issues/15) | ReMoE: results in Part II (code in [PR #80](https://github.com/sourav-dhar/moe-lab/pull/80)): loss inconclusive (both gaps under 0.09, and the sparsity target was also missed on seed 0), and the load is far less even than with sign bias; Soft MoE has no training arm (open issue [#15](https://github.com/sourav-dhar/moe-lab/issues/15)) | [`soft-moe-and-remoe.md`](docs/learn/soft-moe-and-remoe.md) |
| **Mixture-of-Depths** | Let only a fraction of tokens go through each block; the rest skip it on the residual path. | [#14](https://github.com/sourav-dhar/moe-lab/issues/14) | Implemented, not run yet: code and tests in [PR #82](https://github.com/sourav-dhar/moe-lab/pull/82); about \$2.3 to \$2.8 of GPU (open issue [#14](https://github.com/sourav-dhar/moe-lab/issues/14)) | [`mixture-of-depths.md`](docs/learn/mixture-of-depths.md) |
| **StableMoE and multi-token prediction** | Freeze the router after a while so routing stops churning; add a head that predicts a further token. | [#16](https://github.com/sourav-dhar/moe-lab/issues/16) | Implemented, not run yet: code and tests in [PR #81](https://github.com/sourav-dhar/moe-lab/pull/81); about \$2.6 to \$3.1 of GPU for the minimal slice, \$8.4 to \$9.9 for all 12 runs (open issue [#16](https://github.com/sourav-dhar/moe-lab/issues/16); help wanted) | [`stablemoe-and-mtp.md`](docs/learn/stablemoe-and-mtp.md) |
| **Deletion tuning and masking on MoE** | Compare removing whole experts, zeroing weights inside experts, and merging experts at the same parameter budget. | [#13](https://github.com/sourav-dhar/moe-lab/issues/13) | results in Part II (one seed per arm): deletion tuning lowers loss on unseen text, effects large but unreplicated | [`deletion-tuning-and-masking.md`](docs/learn/deletion-tuning-and-masking.md) |
| **Expert granularity** | Hold total and active FFN width fixed and vary how many experts it is cut into: 8×1024 down to 256×32. | [#17](https://github.com/sourav-dhar/moe-lab/issues/17) | results in [PR #46](https://github.com/sourav-dhar/moe-lab/pull/46): only top-1 worse; rest inconclusive | [`expert-granularity.md`](docs/learn/expert-granularity.md) |
| **Shared experts** | One expert that always runs: how much of the layer's output should it carry? | [#18](https://github.com/sourav-dhar/moe-lab/issues/18) | results in [PR #46](https://github.com/sourav-dhar/moe-lab/pull/46): inconclusive with 2 seeds; with 5 seeds (seed wave) both variants are still inconclusive (-0.033 [-0.072, +0.005] and -0.034 [-0.074, +0.006]) | [`shared-experts.md`](docs/learn/shared-experts.md) |
| **Dense-first layers and layer placement** | Should the first layers be ordinary dense FFNs, and where should MoE layers go? | [#19](https://github.com/sourav-dhar/moe-lab/issues/19) | results in [PR #46](https://github.com/sourav-dhar/moe-lab/pull/46): inconclusive with 2 seeds; first layer dense is better with 5 seeds (seed wave) | [`dense-first-layers.md`](docs/learn/dense-first-layers.md) |
| **Balancer shootout** | Quantile, linear and sign bias, sigmoid+aux and softmax+z-loss against a forced-even speed ceiling. | [#20](https://github.com/sourav-dhar/moe-lab/issues/20) | results in Part II: lagged quantile inconclusive on loss, MaxVio several times lower; oracle is a non-causal ceiling | [`balancer-shootout.md`](docs/learn/balancer-shootout.md) |
| **Router numerics** | Renormalisation, routed scale, soft-capping and bf16 versus fp32 routers: small details that can move loss. | [#21](https://github.com/sourav-dhar/moe-lab/issues/21) | Implemented, not run yet: code and tests in [PR #77](https://github.com/sourav-dhar/moe-lab/pull/77); about \$5.4 to \$5.5 of GPU for 16 runs (open issue [#21](https://github.com/sourav-dhar/moe-lab/issues/21); help wanted) | [`router-numerics.md`](docs/learn/router-numerics.md) |
| **Muon optimizer** | Orthogonalise each weight-matrix update so every step has the same size in every direction. | [#22](https://github.com/sourav-dhar/moe-lab/issues/22) | results in Part II: Muon beats AdamW on loss at both learning rates | [`muon.md`](docs/learn/muon.md) |
| **Monitoring metrics** | Fourteen cheap signals from the handbook that say whether routing is healthy. | [#23](https://github.com/sourav-dhar/moe-lab/issues/23) | Partly run: 12 of the 14 metrics in [PR #83](https://github.com/sourav-dhar/moe-lab/pull/83), one monitored run (`mon-ref`, descriptive only, no verdict), the forced-uniform run `mon-forced-even` not run; items 10 and 11 are not implemented, follow-up [#85](https://github.com/sourav-dhar/moe-lab/issues/85) (study [#23](https://github.com/sourav-dhar/moe-lab/issues/23)) | [`monitoring-metrics.md`](docs/learn/monitoring-metrics.md) |
| **Expert parallelism** | Shard the experts over GPUs and move tokens with an all-to-all; then balance, place, overlap and cap. | [#24](https://github.com/sourav-dhar/moe-lab/issues/24), [#25](https://github.com/sourav-dhar/moe-lab/issues/25), [#26](https://github.com/sourav-dhar/moe-lab/issues/26) | results in [PR #43](https://github.com/sourav-dhar/moe-lab/pull/43) and [PR #47](https://github.com/sourav-dhar/moe-lab/pull/47) | [`expert-parallelism.md`](docs/learn/expert-parallelism.md) |
| **Serving studies** | Evaluate trained checkpoints with fewer experts per token, 4-bit experts, and routing replay. | [#27](https://github.com/sourav-dhar/moe-lab/issues/27) | results in [PR #43](https://github.com/sourav-dhar/moe-lab/pull/43) | [`serving-studies.md`](docs/learn/serving-studies.md) |
| **Dispatch backends and capacity** | How tokens are grouped for the experts: loop, padded bmm or grouped GEMM, and what capacity padding costs. | [#28](https://github.com/sourav-dhar/moe-lab/issues/28) | results in Part II: bmm and gmm faster than the loop; capacity factor cheaper only by dropping tokens | [`dispatch-backends.md`](docs/learn/dispatch-backends.md) |
| **FP8 / FP4 expert matmuls** | Run the expert multiplies in 8-bit or 4-bit floating point with block scales; keep router, norms and attention in bf16. | [#29](https://github.com/sourav-dhar/moe-lab/issues/29) | Not run yet ([open issue #29](https://github.com/sourav-dhar/moe-lab/issues/29); help wanted) | [`fp8-fp4-experts.md`](docs/learn/fp8-fp4-experts.md) |
| **Public-MoE analyses** | Run this repo's analyses on released MoEs to see whether what we find at 20M active holds at scale. | [#30](https://github.com/sourav-dhar/moe-lab/issues/30) | partial results in Part II (OLMoE and Qwen4); issue stays open | [`public-moe-analyses.md`](docs/learn/public-moe-analyses.md) |

**Reading order for newcomers.**

1. [What is an MoE layer?](docs/learn/00-what-is-an-moe-layer.md), then [router scoring](docs/learn/01-router-scoring.md), [load balancing](docs/learn/02-load-balancing.md) and [upcycling and growth](docs/learn/03-upcycling-and-growth.md): the four primers the sections above assume.
2. Sections 1 to 3 of this README (the arithmetic, the seam, balance), now that the vocabulary is familiar.
3. [Global-batch balancing](docs/learn/global-batch-balancing.md), [group-limited routing](docs/learn/group-limited-routing.md) and [hash routing](docs/learn/hash-routing.md): the first three studies.
4. [Expert parallelism](docs/learn/expert-parallelism.md), then section 6 of this README (placing the experts).
5. Everything else in any order; the [guide index](docs/learn/README.md) groups the pages.

---

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/divider-dark.svg"><img src="docs/art/divider-light.svg" alt="" width="100%"></picture></p>

## What it cost

All on Modal H100 80GB at \$3.95/GPU-hour, including evaluation: ****\$20.73 for 51 training runs, 5.2 GPU-hours**, plus about \$1 of analysis, benchmarks and failed attempts**. Per run: [`results/full/run_*.json`](results/full/) (`cost_usd`, `wall_s`). The MoE runs cost 2–5× the dense runs per token for the reasons in section 1.

**Phase-2 cost.** The runs added after the original study, from the same files:

- **Training (phase 2a):** 32 new runs, \$10.14 as logged in `cost_usd` (2.9 GPU-hours). 5 of them ran on an H200 (2777 s) and were logged at a \$2.10/hour fallback, \$1.62 in total, because the price table had no H200 entry at the time; pricing those seconds at the \$4.99/hour H200 rate now in the table gives \$3.85 and a 32-run total of about \$12.37. The \$20.73 above is the original 51 runs only.
- **8-GPU expert-parallel benchmark** (`results/ep`): \$11.55 for all seven benchmark and smoke files, computed as container seconds × GPUs × the \$3.95/GPU-hour table rate (the main 8-GPU run \$4.10, its repeat \$4.05, the 4-GPU run \$1.36, the overlap re-measurement \$1.71). The nodes were H200 cards: at the \$4.99/hour H200 rate the same seconds cost about \$14.60. The `est_cost_usd` field in the overlap re-measurement file (\$10.23) counts queueing time and is not a bill.
- **Placement and serving studies:** run on a single NVIDIA L4; their cost is not recorded in the results files.
- **Phase-2b training (balancer shootout and Muon):** the 15 shootout runs cost \$5.37 as logged (the 2 softmax + z-loss runs ran on an H200 and were logged at the H200 table rate, so pricing them again changes nothing) and the 4 Muon runs \$1.65. All 51 runs outside the original study: \$17.16 as logged (4.7 GPU-hours), about \$19.39 with the H200 seconds priced at the table rate.
- **Single-GPU dispatch benchmark, OLMoE and Qwen4 analyses:** the result files record container seconds (281 s on an H100, 735 s on an A100, 522 s on an H200) but no dollar amount, so **no cost is stated for them**. Launches that were lost or relaunched are not in any result file either, so the real spend is higher than the sum of the lines above.
- **Sinkhorn routing (#12):** the 2 training runs cost \$0.56 as logged (0.14 GPU-hours, H100). The eval-path measurement (NVIDIA L4) and the step-time A/B (H100) record no dollar cost or seconds in their result files: **not recorded**. The 51-run total above does not include these 2 runs.
- **Seed wave (follow-up to #9, #10, #18 and #19):** the 24 training runs (seeds 2 to 4) cost \$9.31 as logged in `cost_usd` (2.29 GPU-hours): the 18 runs of the first stage, all H100, \$6.95 (1.76 GPU-hours at the \$3.95/hour list basis), and the 6 runs of the second stage (`shared-rs1` and `shared-rs2.5`) \$2.37 (0.54 GPU-hours; the 3 `shared-rs1` runs ran on an H200 and were logged at the H200 table rate). The 14 runs of two cancelled batches (about \$5.6 of credit) are **not recorded in any result file**. The first stage ran on credits: billed cost \$0.00, credits used 26.18 against a 26.00 stop line. What the second stage was charged is not in any result file; Modal's billing is the source of truth. The totals above do not include these 24 runs.
- **Expert choice (#11) and ReMoE (#15):** the 8 expert-choice runs cost \$2.73 as logged (0.69 GPU-hours, H100; `ec-ctl-k8` \$0.64, `ec-cf1` \$0.51, `ec-cf2` \$0.69, `ec-ctl-k16` \$0.90 for the two seeds of each) and the 2 ReMoE runs \$1.53 (0.39 GPU-hours, H100), together \$2.730 + \$1.533. All ten were logged at the H100 table rate, in three Modal workspaces whose rates differ, so these figures are not a bill: Modal's billing is the source of truth. The 51-run total above does not include them, and neither does the logged mean of about \$0.34 per 30M-token H100 run, which was computed over the 66 such runs that existed before this wave (with the ten included the mean of 76 runs is \$0.352). Nothing was spent on the train/evaluation measurements, which were not run.
- **Monitoring metrics (#23):** the 1 training run `mon-ref` cost \$0.41 as logged (0.10 GPU-hours, H100). The 51-run total above does not include it.
- **Deletion tuning on an MoE (#13):** one NVIDIA L4. The v2 result files record 2308 s of per-arm wall-clock time and no dollar amount: **not recorded**; lost or cancelled launches are in no file. `results/deletion/v2/SUMMARY.md` gives an estimate of about \$0.65-0.70, computed from billed GPU seconds (not read from a bill).

**About the prices used in cost lines.** Modal's rates differ by workspace plan: the CLI command `modal billing rates` shows H100 \$3.95 and H200 \$4.54 per GPU-hour on one workspace, and H100 \$4.29 and H200 \$4.99 on two others. The cost lines in this repo use the H100 \$3.95/hour list basis of the original study and the price table in `moelab/train.py` (H200 \$4.99); Modal's billing summary is the source of truth for totals.


---

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/divider-dark.svg"><img src="docs/art/divider-light.svg" alt="" width="100%"></picture></p>

## What went wrong on the way

* **The A100 ran out of memory.** An earlier baseline ran on an A100-40GB. The fine-grained MoE at batch 32 needs 55–59 GiB: the (token, expert) copies are 8× a dense FFN's input, and the 50k-vocabulary logits alone take 16 GiB. I moved everything to an H100 80GB rather than shrink the batch and break comparability with that baseline.
* **My expert loop was 25× too slow, twice.** The first profile showed 2.4 s per step against the dense model's 0.09. First bug: indexing `w_gu[e]` inside the loop made autograd allocate a full-size zero gradient for all 64 experts in every expert's backward; `unbind` fixed that. That did not help, though: the real culprit, found with `torch.profiler`, was **0.5 ms of CPU time inside every `aten::mm`**, because every expert got a different number of tokens every step and cuBLAS searched for an algorithm on almost every call. A padded batched backend (one `bmm` for all experts, padded to a 256-row bucket) brought the step to 0.26 s. `torch._grouped_mm` would be the real fix, but in torch 2.8 it does not run on the A100.
* **Uneven load makes the padded backend slow.** When one expert takes most tokens, padding every expert to its size wastes too much, so the layer falls back to the loop. The collapsed and freshly upcycled runs therefore ran 2–3× slower: imbalance is a throughput problem before it is a quality problem.
* **The scaling factor I nearly forgot.** My first slice conversion was exact only in the tests' float64 world with the factor set; without it, the jump is +4.04. I kept that mistake as an arm of the study, and it turned out to be one of the most informative.
* **A z-loss that destroyed routing.** I added it as a "stability" control expecting no change. It was the worst run in the study, and the reason (above) is an interaction I had not thought about.
* **Modal caps an account at 10 concurrent GPUs**, my logs were invisible until a job ended (fixed with a thread that commits the volume every minute), a repo folder that was being written broke an image build, warm containers from a previous deployment picked up new jobs and failed on run names they did not know, the k = 32 growth ran out of memory on 80 GB (fixed with expert recomputation and a chunked head), and **the first account ran out of credit** before the last ten runs. Those ran in a second Modal workspace from the same checkpoints and data, uploaded from this machine, on the same GPU type and code.

---

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/divider-dark.svg"><img src="docs/art/divider-light.svg" alt="" width="100%"></picture></p>

## The MoE layer, in brief

[`moelab/moe.py`](moelab/moe.py) is one module; every design choice discussed here is a field of `MoECfg`:

```python
logits = x @ W_router.T                          # fp32 (router_fp32) or bf16
scores = softmax(logits) | sigmoid(logits)       # score
choice = topk(scores + bias, k)                  # bias only for choosing (DeepSeek-V3); Gumbel top-k if probabilistic
w      = scores[choice] / sum(scores[choice]) * route_scale     # norm_topk, routed scaling factor (DeepSeek-V3)
# dispatch: sort the N·k (token, expert) assignments by expert (k-major, so first choices win capacity),
# optionally drop beyond capacity (GShard / Switch), run every expert's SwiGLU, weight, scatter back, + shared expert
y      = shared(x) + Σ w_i · E_i(x)
aux    = α·Switch(f, P) at scope g  +  seq_aux·Switch per sequence  +  z_loss·logsumexp²
after each step:  bias_i += γ · sign(mean load − load_i)
```

**Tests** ([`tests/test_moe.py`](tests/test_moe.py), 24 tests, CPU, float64): a worked router example (0.55 / 0.45 softmax, 0.507 / 0.493 sigmoid) and a bias example; the Qwen3-30B-A3B accounting, capacity, balance-loss and expert-parallel arithmetic (30.53B, 3.35B, 640 slots, 0.01 / 1.28, 45.1 GB, 61.9 / 87.4 GiB); grouped dispatch equal to a token-by-token reference, gradients included, for all backends; copy and slice upcycling exact; growth with k × m exact; renormalised top-1 giving the router exactly zero language gradient; capacity dropping; the bias sign rule; probabilistic selection reaching every expert without duplicates.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/divider-dark.svg"><img src="docs/art/divider-light.svg" alt="" width="100%"></picture></p>

## Repository

```
moelab/                 moe.py (the layer) · model.py (GPT, dense or MoE) · upcycle.py (5 conversion methods behind the 7 `up-*` arms, 3 growth methods)
                     train.py (one run = one dict; writes the logs) · experiments.py (every run of the study)
                     analysis.py (specialisation, pruning, super experts, EP simulation) · theory.py (parameter / FLOP / memory arithmetic)
                     probe.py (step cost) · gif.py (animated loads) · viz.py · data.py · store.py · profiles.py
notebooks/           01 dense · 02 the seam · 03 balance · 04 growing · 05 inside   (executed, with outputs)
logs/full/           <name>.jsonl (per 10 steps, per layer, per expert) for 128 of 139 runs, <name>.log (console) for 106
results/full/        every run (139 files) and analysis as JSON
figures/             every figure and GIF in this README · docs/  the companion site, GLOSSARY.md, CONCEPT_MAP.md and the technique guide
tools/               modal_app.py (all GPU work) · spawn.py · cells/*.md → build_notebooks.py · export_site.py · dryrun.py
tests/               test_moe.py
```

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/divider-dark.svg"><img src="docs/art/divider-light.svg" alt="" width="100%"></picture></p>

## Reproduce

```bash
pip install -r requirements.txt
python -m pytest -q tests                                    # 840 tests collected, CPU (CI's default job runs 838: it skips the 2 marked e2e;
                                                              # tests/test_moe.py, described above, is 24 of them)

MOELAB_GPU=H100 modal deploy tools/modal_app.py
modal run tools/modal_app.py --task prep                     # 105M + 2M FineWeb-Edu tokens
python tools/spawn.py wave:dense                             # then, once dense50 exists:
python tools/spawn.py wave:seam wave:balance wave:stageA     # then, once stageA exists:
python tools/spawn.py wave:growth wave:lr wave:balance-seeds
python tools/spawn.py analyze:model:up-shared analyze:model:moe-scratch analyze:wins:up-shared analyze:ep:up-partition analyze:settle analyze:scope
python tools/spawn.py nb:01 nb:02 nb:03 nb:04 nb:05          # notebooks read the cached results
python tools/export_site.py                                  # docs/data.js for the site
```

`MOELAB_PROFILE=quick` runs every code path on a CPU in minutes; `colab` runs the main comparisons at a fifth of the tokens.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/divider-dark.svg"><img src="docs/art/divider-light.svg" alt="" width="100%"></picture></p>

## References

* N. Shazeer et al. *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*, 2017
* W. Fedus, B. Zoph, N. Shazeer. *Switch Transformers*, 2021 (aux loss, capacity, fp32 router, ⅒ init)
* B. Zoph et al. *ST-MoE*, 2022 (router z-loss)
* A. Komatsuzaki et al. *Sparse Upcycling*, 2022 · T. Nakamura et al. *Drop-Upcycling*, 2025
* D. Dai et al. *DeepSeekMoE*, 2024 (fine-grained and shared experts) · DeepSeek-V3 report, 2024 (bias balancing)
* L. Wang et al. *Auxiliary-Loss-Free Load Balancing*, 2024 · Qwen team, *Global-batch load balancing*, 2025
* N. Muennighoff et al. *OLMoE*, 2024 · Mixtral routing analysis, 2024 · *Super Experts*, 2025 · *REAP*, 2025
* T. Gale et al. *MegaBlocks*, 2022 (dropless) · Komatsuzaki et al. *Sparse Upcycling*, 2022 · Qwen Team, *Qwen1.5-MoE*, 2024 (partitioned upcycling); clone-family collapse and probabilistic selection are examined in this repo
* The papers behind every claim: [`papers/moe/INDEX.md`](papers/moe/INDEX.md) and [`papers/deepseek/INDEX.md`](papers/deepseek/INDEX.md)
