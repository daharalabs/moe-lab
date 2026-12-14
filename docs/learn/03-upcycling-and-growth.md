# Upcycling and growth

*Primer. Needs [what an MoE layer is](00-what-is-an-moe-layer.md), above all its steps 2 and 3 (the FFN is a sum over hidden units, so any set of units is a smaller FFN), and a skim of [router scoring](01-router-scoring.md) and [load balancing](02-load-balancing.md). Parts: Intuition, Mechanism, Math, Worked example, What we measured here, Common mistakes, Where it is in the code.*

## Intuition

You already own a finished textbook: a dense model trained for 50M tokens. **Upcycling** turns it into a kitchen of many cooks without throwing the book away. You either hand every cook a full photocopy of the book (*copy*), or cut the book into chapters and hand each cook a chapter (*slice*), or cut it into random pages (*partition*), and so on. The point is to start the new kitchen **exactly where the old one stopped**, so none of the 50M tokens of training is lost, and then keep cooking.

"Exactly where it stopped" is a bookkeeping promise, not a free gift. The dense answer is the *sum* of many small contributions. If the head waiter hands out every chapter and the plate is rebuilt by adding the results with the right weights, the dish is unchanged. If the weights are off by a factor, the dish is a diluted version of the right one. Most of the interesting results below are about that bookkeeping.

**Growth** is the same trick applied once more to a kitchen that already has cooks: photocopy each cook four times, so 16 cooks become 64. The copies are identical, so for a while they are interchangeable, and the real work is teaching them to differ.

## Mechanism

Every conversion follows the same numbered flow; only step 2 and step 3 differ. The figure shows the seven conversions of this repo (`up-*` arms) side by side. The last column is the jump in validation loss at the seam (the moment the dense model stops and the converted model starts), from the results files.

<picture><source media="(prefers-color-scheme: dark)" srcset="figures/upcycling-variants-dark.svg"><img src="figures/upcycling-variants-light.svg" alt="Seven ways to turn a dense FFN into experts: up-copy and up-slice are exact at the seam, up-copy-switch is nearly exact, up-slice-noscale starts 4.04 worse, partition, drop and shared start 0.39, 1.04 and 0.17 worse." width="100%"></picture>

1. **Copy or cut the weights** (`moelab/upcycle.py: dense_to_moe`). Neuron $`j`$ of the dense FFN is (gate row $`j`$, up row $`j`$, down column $`j`$). An expert is the FFN restricted to some set of neurons.
2. **Set the router and the weights' bookkeeping.** The score function, whether the chosen weights are renormalised to sum to one (`norm_topk`), and the routed scaling factor $`\gamma`$ (`route_scale`) decide what the layer outputs at step 0.
3. **Check at the seam** (the moment the dense model stops and the converted model starts). Evaluate the validation loss *before the first update*. A conversion is exact when it equals the dense loss to four decimals (4.4555 and 4.4555).
4. **Keep training.** The router and the balancer ([load balancing](02-load-balancing.md)) now have to pull the identical or overlapping experts apart.

The seven conversions, in the repo's words (`moelab/experiments.py`):

| arm | what each expert holds | router at step 0 | chosen weights | exact? |
|---|---|---|---|---|
| `up-copy` | all 1,024 units (8 experts) | small random (exact for any router) | renormalised, so $`w=1`$ for top-1 | yes, for any router and any $`k`$ |
| `up-copy-switch` | all 1,024 units (8 experts) | small random | **raw** softmax score, $`\gamma=8`$ | only if the scores are flat |
| `up-slice` | one slice of 128 units (64 experts = 8 slices x 8 clones) | zero | $`1/8`$ each, $`\gamma=8`$ | yes |
| `up-slice-noscale` | the same | zero | $`1/8`$ each, $`\gamma=1`$ | no: output is dense / 8 |
| `up-partition` | a random 128 of the 1,024 units | random | renormalised, $`\gamma=8`$ | only on average over the random sets |
| `up-drop` | a slice, then half its units redrawn at random | zero | $`1/8`$ each, $`\gamma=8`$ | no, on purpose |
| `up-shared` | a shared expert of 512 random units, plus 60 routed experts of 128 random units from the other 512 | random | shared at 1, routed $`\gamma=4`$ | only on average |

### Why the weights must sum to one, and what the scaling factor restores

With renormalisation the $`k`$ chosen weights $`w_i`$ add up to 1. If every chosen expert computes the *same* function, the layer returns that function, whatever the weights are. That is why **copy** upcycling is exact for any router and any $`k`$: all experts are the dense FFN, so $`\sum_i w_iF(x)=F(x)`$.

**Slice** upcycling has $`k=8`$ different pieces, and the pieces must *all* be added with weight 1 to rebuild the sum over units. Renormalised weights over 8 chosen experts are $`1/8`$ each, so the layer returns $`F(x)/8`$ unless $`\gamma=8`$ restores them. The figure uses eight slice outputs for one coordinate:

<picture><source media="(prefers-color-scheme: dark)" srcset="figures/scale-factor-dark.svg"><img src="figures/scale-factor-light.svg" alt="Eight slice outputs sum to 3.5; at weight one eighth each they sum to 0.4375; multiplied by 8 they sum to 3.5 again." width="100%"></picture>

Slicing also needs *all eight different slices* to be chosen. After slicing, a slice has 8 identical clones and a zero router gives every expert the same score, so a tiny tie-break (`bias = -1e-6 x clone index`) makes every token pick **clone 0 of each slice**. Without it the top-8 could pick 8 clones of one slice. The side effect is that 56 of the 64 experts start with no tokens.

### Raw gates: exact only if the scores are flat

Switch Transformer does not renormalise: the top-1 weight is the raw softmax score $`p`$. With $`E=8`$ experts and $`\gamma=8`$ the layer returns $`8p\,F(x)`$, exact only if $`p=1/8`$, that is, if the router scores are all equal. The real arm (`up-copy-switch`, router std 0.002) is nearly flat and lands +0.0026 from exact. The price of renormalisation is on the next figure.

### Why a renormalised top-1 router cannot learn

With $`k=1`$ and renormalisation the chosen weight is $`s/s=1`$ *whatever the score is*. The output does not depend on the router's score at all, so the language loss has no path to the router: only a balance loss can move it. With the raw gate the output is $`s\,E(x)`$ and the router learns.

<picture><source media="(prefers-color-scheme: dark)" srcset="figures/top1-gate-paths-dark.svg"><img src="figures/top1-gate-paths-light.svg" alt="With a renormalised top-1 gate the weight is exactly 1 and the router gradient is zero up to rounding; with the raw gate the router gradient is about a billionth in the toy and the router learns." width="100%"></picture>

### Growth: cloning 16 experts into 64

`grow_experts` (`moelab/upcycle.py`) makes $`q=4`$ clones of every expert: expert $`f\cdot q+c`$ is clone $`c`$ of **family** $`f`$, with the same weights, the same router row and the same selection bias plus $`10^{-4}`$ noise to break ties. A clone is an exact copy, so the 4 clones of a family get the same score at the growth step.

<picture><source media="(prefers-color-scheme: dark)" srcset="figures/growth-cloning-dark.svg"><img src="figures/growth-cloning-light.svg" alt="Sixteen families of four clones. With top-8 a token sees two families, with top-32 it sees eight families and the function is exact." width="100%"></picture>

With top-8 the 4 clones of the best family and the 4 clones of the second family fill the 8 slots: **2 families** instead of the 8 different experts the 16-expert model used. The function changes. With top-32 ($`=8\times4`$) the 4 clones of each of the 8 old picks are all chosen, and the function is exact.

## Math

**Copy.** All experts equal $`F`$. With weights summing to one and $`\gamma=1`$,

$$y=\gamma\sum_{i\in\mathrm{TopK}}w_i\,F(x)=\gamma\,F(x)\sum_{i}w_i=F(x)$$

for any router and any $`k`$.

**Switch gate (raw, top-1).** $`w=p`$ is the softmax score of the chosen expert, $`y=\gamma\,p\,F(x)`$, so $`y=F(x)`$ iff $`p=1/\gamma`$. With $`E`$ experts and $`\gamma=E`$ that means $`p=1/E`$, a flat router.

**Slice.** The dense FFN has $`H`$ units cut into $`m=H/h`$ slices $`A_1,\dots,A_m`$ of $`h`$ units; expert $`e`$ holds slice $`e\bmod m`$. By the exact decomposition, $`F=\sum_{j=1}^{m}F_{A_j}`$. With a zero router, $`k=m`$, and the tie-break making the chosen set one clone of each slice, every chosen weight is $`1/m`$ and

$$y=\gamma\sum_{j=1}^{m}\frac1m\,F_{A_j}(x)=\frac{\gamma}{m}\,F(x)$$

so the layer is exact iff $`\gamma=m`$ ($`m=8`$ here). With $`\gamma=1`$ (`up-slice-noscale`) it returns $`F/m`$: every output is 8 times too small.

**Partition.** Each expert takes a random set $`R`$ of $`h`$ of the $`H`$ units, so $`\Pr[j\in R]=h/H`$ and $`\mathbb{E}[F_R(x)]=\tfrac hH F(x)`$. Hence $`\gamma=H/h`$ gives $`\mathbb{E}[\gamma F_R(x)]=F(x)`$: right *on average over the random sets*, not for any single token or expert.

**Shared.** The always-on expert holds a random half $`S_0`$ of the units, and the routed experts take random $`h`$-subsets $`R`$ of the other half $`S_1`$. Then $`\mathbb{E}[F_R]=\tfrac{h}{H/2}F_{S_1}`$, so $`\gamma=(H/2)/h`$ makes $`F_{S_0}+\gamma\sum_i w_iF_{R_i}`$ equal $`F`$ on average.

**Drop-upcycling.** Slice, then redraw a fraction $`r`$ of every expert's units from a normal distribution with the mean and standard deviation of the dense matrices. The function is no longer $`F`$.

**Growth.** Let the old model pick the set $`T`$ of $`k_0`$ experts with weights $`w_f=s_f/\sum_{f'\in T}s_{f'}`$. After cloning each family has $`q`$ identical clones with equal scores. With $`k=q\,k_0`$ the new model picks all $`q`$ clones of every family in $`T`$, each with weight $`s_f/(q\sum_{f'\in T}s_{f'})`$. The $`q`$ clones of family $`f`$ give $`q\cdot\frac{w_f}{q}E_f=w_fE_f`$, the old output. With $`k=k_0`$ only $`k_0/q`$ families are picked, with new weights.

**Router gradient at top-1.** With renormalisation $`w=s/s=1`$, so $`\partial y/\partial s=0`$: the language loss gives the router zero gradient. With the raw gate $`y=s\,E(x)`$ and $`\partial y/\partial s=E(x)`$.

## Worked example

All numbers come from [`tools/learn_examples.py`](../../tools/learn_examples.py), which runs the repo's own `dense_to_moe`, `MoE` and `grow_experts` in float64; `tests/unit/test_learn_examples.py` recomputes them and checks that each one is in this page.

**A. The scaling factor.** Eight slice outputs for one coordinate: $`0.5,-1,2,0.25,1,-0.5,0.75,0.5`$. Dense output = their sum = 3.5. At weight $`1/8`$ each, without $`\gamma`$: 0.4375. With $`\gamma=8`$: 3.5. This is the +4.04 jump of `up-slice-noscale` in miniature.

**B. Every conversion on the 4-unit toy** of the previous page ($`x=[1,2]`$, dense output $`[-0.1165,5.5157]`$). Here a slice is 2 units, so $`m=2`$ and the exact scale is $`\gamma=2`$. "Output / dense" is the ratio of each coordinate.

| conversion (toy) | output / dense | largest gap |
|---|---|---|
| copy, $`k=1`$, renormalised | 1.0000, 1.0000 | below $`10^{-12}`$ |
| copy, $`k=2`$, random router | 1.0000, 1.0000 | below $`10^{-12}`$ |
| copy, raw softmax gate, $`\gamma=2`$, zero router | 1.0000, 1.0000 | below $`10^{-12}`$ |
| copy, raw softmax gate, $`\gamma=2`$, random router (std 0.5) | 1.5423, 1.5423 | 2.99 |
| slice, $`\gamma=2`$ | 1.0000, 1.0000 | below $`10^{-12}`$ |
| slice, $`\gamma=1`$ (no scale) | 0.5000, 0.5000 | 2.76 |
| drop, $`r=0.5`$ | -91.8, 2.52 | 10.8 |

The slice layout at step 0: experts 0 and 1 are clone 0 of slices 0 and 1, experts 2 and 3 their clones with bias $`-10^{-6}`$; the zero router gives every expert the score 0.5, so the two chosen experts are 0 and 1, each with weight 1.0 (0.5 after renormalisation, times $`\gamma=2`$).

**C. Exact only on average.** Partition: all 6 ways to pick 2 of the 4 units, each expert multiplied by $`\gamma=H/h=2`$. The mean over the 6 subsets is $`[-0.1165,5.5157]`$, the dense output (gap below $`10^{-12}`$), but a *single* subset can be far off (worst: 9.04 away, in a layer whose output is 5.5 large). Shared: always-on units {0, 1} plus one of units {2, 3} times 2: mean $`[-0.1165,5.5157]`$ (gap below $`10^{-12}`$).

**D. Raw against renormalised.** Eight experts, logits $`[0.2,-0.1,0,0.3,-0.2,0.1,0.05,-0.05]`$. The top softmax score is 0.1606. Renormalised top-1 weight: exactly 1. Raw gate times 8: 1.2852 (from the unrounded score), so the layer is 29% too big even though the router is nearly flat.

**E. Starvation.** A 4-expert layer, one batch, top-1, loss $`\sum y^2`$. Largest router gradient: below $`10^{-20}`$ with the renormalised weight (zero in exact arithmetic; what is left is floating-point rounding, whose exact value differs between platforms), about $`10^{-9}`$ with the raw gate (the expert weights still get gradients of order $`10^{-7}`$ in both).

**F. Growth on a tiny layer** (16 experts, top-8, grown to 64 experts by 4 clones): over 64 random tokens the grown top-8 layer sees about **2** distinct families per token (2.00 on the machine that wrote this page), and its output differs from the 16-expert layer by about $`10^{-3}`$ (order of magnitude); the grown top-32 layer sees exactly **8.00** families and matches to below $`10^{-12}`$. (The real run measured 2.01, not 2.00: consistent with a few tokens whose second- and third-best families sit closer together than the $`10^{-4}`$ noise that breaks ties between clones, which I did not isolate.)

## What we measured here

All of these are from `results/full/*.json`; the test recomputes them.

**The seam** (dense checkpoint at 50M tokens: 4.4555; every arm continues to 100M):

| arm | val at the seam | jump | val at 100M | vs `dense-cont` (4.0308) |
|---|--:|--:|--:|--:|
| `up-copy` | 4.4555 | 0.0000 | 4.1404 | +0.110 |
| `up-copy-switch` | 4.4582 | +0.0026 | 4.1199 | +0.089 |
| `up-slice` | 4.4555 | 0.0000 | 4.0913 | +0.060 |
| `up-slice-noscale` | 8.4994 | +4.0439 | 4.0439 | +0.013 |
| `up-partition` | 4.8430 | +0.3875 | 4.0499 | +0.019 |
| `up-drop` | 5.4908 | +1.0353 | 4.0681 | +0.037 |
| `up-shared` | 4.6207 | +0.1651 | 4.0365 | +0.006 |

(It is a coincidence that the no-scale jump, 4.0439 to four decimals, equals its final loss to four decimals; they are different quantities: 8.499383 - 4.455521 = 4.043862 and 4.043931.)

- **Exactness is as predicted.** The two exact conversions sit at 4.4555 (jump 0.0000, up to $`6\times10^{-6}`$); dropping $`\gamma`$ starts about 4 loss units (nats) worse, and recovers: 4.54 after 100 steps (README section 2).
- **Exact at step 0 did not predict the ranking at 100M.** `up-slice` (exact) ended 4.0913, `up-slice-noscale` 4.0439. This is **one seed**, and the gap (0.047) is below the 0.09 bar, so by the pass rule it is *inconclusive*. What the table does show, on one seed, is that the two exact arms finished fifth (`up-slice`) and seventh (`up-copy`) of seven.
- **The two-seed repeat exists only for the best arm:** `up-shared` and `dense-cont` were rerun from a second dense seed (4.0370 and 4.0316): the gap is +0.0057 and +0.0054, below 0.09, *inconclusive*, and equal to within 0.0003 across seeds.
- **Load evens out slowly.** The layer-averaged window MaxVio first fell below 1 at 22.9M (`up-slice-noscale`), 35.1M (`up-drop`), 36.4M (`up-partition` and `up-slice`) and 44.2M (`up-shared`) tokens after the seam, out of 50M. That is the ranking's most likely story (README section 2, point 2), but it is a *hypothesis*: no run isolates it.
- **A smaller step helped the exact slice by 0.036 (one seed, inconclusive).** `up-slice` at learning rate 1e-3 ended 4.0552 against 4.0913 at 2e-3 (-0.036), and 4.0893 at 5e-4; one seed, below 0.09.
- **The router of the renormalised top-1 copy was starved.** The mean router-gradient norm in the logs is 0.000110 for `up-copy` and 0.126 for `up-copy-switch`: 1,152 times smaller. The two arms also differ in score function, routed scale and balancer (the Switch arm adds an auxiliary loss that feeds the router), so the ratio shows the router was starved but cannot attribute it to renormalisation alone. I do not attribute `up-copy`'s last place (+0.110) to it. One seed per arm; a mechanism ratio needs 2x on both seeds, so it is reported, not counted. The clean test of the mechanism is the toy above (worked example E).
- **Copies drift on their own.** Router-starved copies' mean cosine similarity fell from 0.96 to 0.71 (README section 2, point 4).

**Growth** (stage A: 16 experts continued from 50M to 75M, val 4.2894; then 64 experts, 25M more):

| arm | what is cloned | top-k | val at growth | val at 100M |
|---|---|--:|--:|--:|
| `stageA-cont` | no growth | 8 | 4.2894 | 4.0363 |
| `grow-clone` | exact copies | 8 | 5.8749 | 4.0961 |
| `grow-noise` | copies, router rows perturbed | 8 | 5.7812 | 4.0899 |
| `grow-clone-k32` | exact copies | **32** | **4.2894** | **4.0238** (4x active compute) |

- **The prediction held.** Right after growth, distinct families per token: 2.01 for `grow-clone` (2.18 for `grow-noise`, whose router rows differ), 8.00 for `grow-clone-k32` (`ana_families.json`). The top-8 arms jump +1.59 in loss; top-32 reproduces stage A (4.2894 and 4.2894).
- **Growth did not pay at this budget.** No top-8 growth beat simply continuing 16 experts (4.0363); `grow-clone-k32` ended 0.0124 lower but at 4x the active compute. One seed each, all differences below 0.09: *inconclusive*.
- Distinct families per token rose from 2.0 to 5.6 within 5M tokens for `grow-clone` and ended between 5.9 and 6.6 in all top-8 arms; never 8 (`ana_families.json`).

## Common mistakes

1. **"Exact conversion is the best conversion."** Exactness only fixes step 0. In these runs the exact arms finished fifth and seventh of seven at 100M (one seed).
2. **Forgetting the scaling factor when slicing.** Eight slices at weight 1/8 give a layer 8x too small ($`+4.04`$ at the seam).
3. **Using the raw gate and expecting exactness.** Only a flat router makes $`E\,p=1`$.
4. **Renormalised top-1 with a router you want to train.** The router gets no language-loss gradient.
5. **Cloning experts and keeping $`k`$.** Top-8 over four clones per family is 2 families, not 8 experts. Multiply $`k`$ by the clone count to stay exact (at 4x active compute).
6. **Expecting clones to become different by themselves.** Identical clones with a zero router keep the same score; something has to pull them apart (balancer, tie-break noise, redrawn weights, perturbed router rows). Fine-grained conversions spent 23M to 44M of the 50M tokens before the load evened out.
7. **Calling a single-seed ordering a win.** The seam table is one seed except for the best arm.

## Where it is in the code

[`moelab/upcycle.py`](../../moelab/upcycle.py): `dense_to_moe(dense, cfg, method)` with `method` one of `copy`, `slice`, `partition`, `drop`, `shared` (`_neurons` cuts a set of units, `_redraw` is drop-upcycling) and `grow_experts(src, cfg, method)` for `clone`, `drop`, `noise`. [`moelab/experiments.py`](../../moelab/experiments.py): `seam_runs` defines the seven `up-*` arms and `growth_runs` the `grow-*` arms. [`moelab/moe.py`](../../moelab/moe.py): `MoE.route` applies `norm_topk` and `route_scale`. [`moelab/analysis.py`](../../moelab/analysis.py): `families` counts distinct families per token. Checks: `tests/test_moe.py` (exactness and growth) and `tests/unit/test_learn_examples.py` (every number on this page).

**Glossary links:** [Upcycling](../GLOSSARY.md#upcycling) · [Copy upcycling](../GLOSSARY.md#copy-upcycling) · [Slice upcycling](../GLOSSARY.md#slice-upcycling) · [Partition upcycling](../GLOSSARY.md#partition-upcycling) · [Drop-upcycling](../GLOSSARY.md#drop-upcycling) · [Shared upcycling](../GLOSSARY.md#shared-upcycling) · [The seam and the jump](../GLOSSARY.md#the-seam-and-the-jump) · [Exactness at the seam](../GLOSSARY.md#exactness-at-the-seam) · [Clone families](../GLOSSARY.md#clone-families) · [Growth](../GLOSSARY.md#growth) · [Normalised top-k and routed scaling factor](../GLOSSARY.md#normalised-top-k-and-routed-scaling-factor) · [Router gradient norm](../GLOSSARY.md#router-gradient-norm)

## Read further

- Sparse Upcycling [2212.05055](https://arxiv.org/abs/2212.05055), Drop-Upcycling [2502.19261](https://arxiv.org/abs/2502.19261), Skywork-MoE [2406.06563](https://arxiv.org/abs/2406.06563) (see [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md)); Megatron upcycle scaling [2410.07524](https://arxiv.org/abs/2410.07524).
- Handbook section 3.6 "Training: upcycling" (digest [`03_experts_layout_training.md`](../../references/hf-moe-blogpost-digest/03_experts_layout_training.md)); it warns that copies tie under top-2 and lists perturbing, re-initialising and Drop-Upcycling's half re-init as fixes.
- Where the seven conversions sit in the study: README section 2; the study of what comes after (deletion and masking [#13](https://github.com/sourav-dhar/moe-lab/issues/13), expert placement [#26](https://github.com/sourav-dhar/moe-lab/issues/26), serving [#27](https://github.com/sourav-dhar/moe-lab/issues/27)).
