# Monitoring metrics

*Study [#23](https://github.com/sourav-dhar/moe-lab/issues/23), code in [PR #83](https://github.com/sourav-dhar/moe-lab/pull/83), follow-up [#85](https://github.com/sourav-dhar/moe-lab/issues/85). Part of the [technique guide](README.md).*

## Intuition

A pilot does not fly on the speedometer alone. The loss is the speedometer: it says how fast you are learning, and it stays calm while an engine quietly fails. An MoE has quiet failures too: a router can collapse onto a few experts, an expert can die or grow rogue, a bf16 router can start making different choices from an fp32 one, and the loss can look flat through all of it. Monitoring metrics are the other dials on the panel, each one cheap to read and each one aimed at one quiet failure.

The twelve implemented dials (plus two planned) fall into three groups. **Balance gauges** say how evenly work is spread (MaxVio at two scopes, simulated per-rank load, fan-out, dropped assignments under capacity). **Gate and output gauges** say what the router and experts are doing with it (selected-weight statistics, shared-to-routed norm ratio, per-expert output norms, per-layer auxiliary loss, router flip rate). **Health gauges** say whether training itself is sane (parameter norm and zero-gradient fraction, the non-finite gradient guard, and the forced-uniform control that tells you what "random" would read). Every dial needs a reference value to be read against, which is why items 13 and the MaxVio noise floor matter more than they look.

## What this study adds


Loss alone hides MoE failures: routing can collapse or an expert can die while the loss stays flat. The handbook lists fourteen things worth logging instead. Twelve are implemented here as opt-in logging (`monitor=True`, `nonfinite_guard`) that adds no host synchronisation to a training step (except `nonfinite_guard='skip'`, which reads one scalar per step); two (items 10 and 11) are **not implemented** and are tracked in [#85](https://github.com/sourav-dhar/moe-lab/issues/85). One monitored run has been made on a GPU (`mon-ref`, one seed, descriptive only; its numbers are in [`results/full/ana_mon_ref.json`](../../results/full/ana_mon_ref.json) and the [README section](../../README.md#monitoring-metrics-23-the-first-monitored-run)). The items it exercised say what it read under *Where used*; the others are labelled *not run yet*, and where an older, related number exists in the repo it is cited and labelled as related.

## The cheat-sheet

One row per handbook item. "Function" is the formula in [`moelab/metrics.py`](../../moelab/metrics.py) (the collector in [`moelab/monitoring.py`](../../moelab/monitoring.py) decides when it runs). *Implemented, not run yet* means the code and its hand-computed tests are on `main` and no GPU run has used it; *measured once* means the one monitored run `mon-ref` logged it.

| # | Metric | Function | Healthy | Unhealthy | Status |
|---|---|---|---|---|---|
| 1 | MaxVio at micro-batch and per-sequence scope | `maxvio_by_scope`, `summarize` | micro-batch near its noise floor | far above the floor (collapse); sequences far above their own floor | measured once (`mon-ref`) |
| 2 | Selected-weight statistics (max q, entropy of q, Max1/Max2, mixture RMS, top-k mass) | `selected_weight_stats`, `topk_mass` | between the uniform reference and one-expert-takes-all | max q near 1; top-k mass near k/E | measured once (`mon-ref`) |
| 3 | Parameter norm and zero-gradient fraction | `param_norm`, `zero_fraction` | smooth norm; zero fraction near 0 | norm blow-up; zero fraction jumping | measured once (`mon-ref`) |
| 4 | Per-layer auxiliary loss | `LayerMonitor.observe` (reads `MoE.aux`) | near its balanced value | far above it in some layer | measured once (`mon-ref`) |
| 5 | Shared/routed output-norm ratio and zero-denominator count | `shared_routed_ratio` | stable ratio, zero count 0 | one branch drowning the other; zero count above 0 | implemented, not run yet |
| 6 | fp32 versus bf16 router flip rate | `topk_flip_rates` | small | large | measured once (`mon-ref`) |
| 7 | Per-expert output norm: max/median and min/median | `segment_norm_sums`, `expert_norm_ratios` | both near 1 | max/median large (rogue); min/median near 0 (dead) | measured once (`mon-ref`) |
| 8 | Simulated per-rank load | `contiguous_placement`, `greedy_placement`, `rank_loads`, `rank_maxvio` | near 0 | large (the slowest rank sets the step time) | measured once (`mon-ref`) |
| 9 | Non-finite gradient guard | `is_finite_scalar` (guard in `train.run`) | skipped = 0 | skipped above 0 in many windows | implemented, not run yet |
| 10 | Max attention logit | none | | | **not implemented, follow-up [#85](https://github.com/sourav-dhar/moe-lab/issues/85)** |
| 11 | Routing trace with token ids | none | | | **not implemented, follow-up [#85](https://github.com/sourav-dhar/moe-lab/issues/85)** |
| 12 | Fan-out under a simulated rank or node map | `fanout` | low (few units per token) | near k (every expert on another unit) | measured once (`mon-ref`) |
| 13 | Forced-uniform-routing control | `uniform_reference`, `maxvio_noise_floor`; probes in `monitoring.py` | trained router far from the uniform reference | a trained router that looks uniform | measured once (`mon-ref`); `mon-forced-even` not run yet |
| 14 | Dropped assignments and intended demand under capacity | `capacity_overflow` | dropped near 0, demand at most 1 | demand well above 1 | implemented, not run yet |

**Where each key lands.** `L.mon.<key>` is `layers[i]["mon"][key]` in `logs/<profile>/<run>.jsonl`; `curve.<key>` is the key in the result file's `curve` (mean over layers unless stated); `probe.<key>` is in `result["monitor"]["probes"]`. Window MaxVio (`maxvio`, `dead`, `entropy`, `dropped`) was logged before this study and is unchanged. Turning monitoring on does not change training: a monitored run is identical to an unmonitored one within CPU-thread noise (curves to 1e-3, final loss to 1e-5), and the layer outputs and gradients are identical bit for bit in float64 (tested in `tests/unit/test_monitoring.py`).

## How it works

<picture><source media="(prefers-color-scheme: dark)" srcset="figures/maxvio-scopes-dark.svg"><img src="figures/maxvio-scopes-light.svg" alt="Two sequences that each use two of four experts give counts 2, 2, 0, 0 and 0, 0, 2, 2, each with MaxVio 1.0; together they give 2, 2, 2, 2 with MaxVio 0.0." width="100%"></picture>

The figure is item 1 in one picture: the same routing is perfectly even for the batch and lopsided inside every sequence. Each item below follows the same fixed fields (definition, formula as implemented, worked example, healthy or unhealthy, where used, pitfalls), and every worked example is a real function applied to a tiny hand-checkable input.


Notation, as in the docstrings. A layer routes $`N`$ tokens, each to $`k`$ of $`E`$ experts. $`c_e`$ is the number of (token, expert) assignments that went to expert $`e`$, so $`\sum_e c_e = Nk`$, and the even load is $`\bar c = Nk/E`$. $`q_t`$ is the $`k`$ selected gate weights of token $`t`$ divided by their sum. Each worked example below is computed by a test (`tests/unit/test_monitoring_docs.py`) from the function named in its formula line, in float64 on the CPU.

### 1. MaxVio at micro-batch and per-sequence scope

- **Definition.** How far the busiest expert is above the average load, in units of the average. 0 is perfectly even; $`E-1`$ is one expert taking everything. Measured over one forward call (micro-batch scope) and over each sequence separately (per-sequence scope), reported as mean, 95th percentile and maximum next to the older window MaxVio.
- **Formula as implemented.** `metrics.maxvio`: $`(\max_e c_e - \bar c)/\bar c`$, denominator clamped so an empty layer gives 0. `metrics.maxvio_by_scope` counts over the $`B\cdot T`$ tokens of the call (one number) and over each sequence's $`T`$ tokens ($`B`$ numbers). `metrics.summarize` returns (mean, p95, max), p95 by linear interpolation.
- **Worked example.** Loads $`[40,30,20,10]`$ have mean 25 and MaxVio 0.6. Two sequences of two tokens with $`k=2`$, $`E=4`$: sequence 0 picks experts $`\{0,1\}`$ twice, sequence 1 picks $`\{2,3\}`$ twice. Micro-batch counts are $`[2,2,2,2]`$, MaxVio 0.0; per-sequence counts are $`[2,2,0,0]`$ and $`[0,0,2,2]`$, MaxVio 1.0 each. The 11 values 0 to 10 have mean 5.0, p95 9.5 and max 10.0.
- **Healthy or unhealthy.** Compare with the noise floor of random routing at the same scope (item 13): for $`N=1{,}024`$ tokens, $`E=64`$, $`k=8`$ it is 0.238 (the per-sequence scope), for $`N=32{,}768`$ it is 0.042. A micro-batch value far above that is collapse. A micro-batch value near the floor with a per-sequence value far above its own floor means the batch is balanced while single sequences use few experts, which global-batch balancing (#8) allows on purpose.
- **Where used.** The window MaxVio of this metric family is logged by every run, and it is what separates the balancers in README section 3 and the Part II tables: no balancing left 246 of 768 experts dead in `bal-none`, and in the Part II definition `bal-bias` (sign bias) has 1.22 (seed 0), `bal-aux-1e-3` 0.95, `bal-bias-seq` 0.53 and the lagged quantile balancer `sh-quantile-lag` 0.13 (mean of the last 20 logs of the layer-averaged value; the section 3 table averages the last 9 of 92 logs, so its MaxVio column is not comparable). The micro-batch and per-sequence scopes were **measured once**, in `mon-ref`: at the first logged row (step 10) the micro-batch MaxVio (layer mean of the per-call mean) is 4.761 and the per-sequence mean 5.884; at the last row (step 915, a 5-step window) 0.289 and 1.152; the last row's per-sequence 95th percentile is 2.167 and the largest per-sequence value in any layer 6.047, against a random-routing floor of 0.238 at that scope (item 13). By layer the last micro-batch mean runs from 0.141 (layer 0) to 0.556 (layer 10; layers are numbered from 0). The window MaxVio of the same run reads 3.343 then 0.214.
- **Pitfalls.** The window MaxVio sums counts over a 10-step log window, the new one covers a single forward call; the two are not on the same scale. The noise floor is an upper estimate that overstates the sampled maximum by up to about 27% at a few hundred assignments per expert (N = 256, E = 16, k = 4: formula 0.255, simulated about 0.20) and by about 20% at the 32,768-token scale (0.042 against about 0.035). Expert-choice training has no per-token choice, so the micro-batch and per-sequence values are logged as `None`; `enable_monitor` refuses ReLU-routed and Mixture-of-Depths models with a `ValueError`.

### 2. Selected-weight statistics

- **Definition.** What the $`k`$ gate weights of a token look like: how concentrated they are and how much of the router's probability the chosen experts hold.
- **Formula as implemented.** `metrics.selected_weight_stats` renormalises $`q = w/\sum_j w_j`$ and averages over tokens: max q $`=\max_j q_j`$; entropy $`-\sum_j q_j\ln q_j`$; Max1/Max2 $`=q_{(1)}/q_{(2)}`$ (None when $`k=1`$); mixture RMS $`=\sqrt{\sum_j q_j^2}`$. `metrics.topk_mass`: mean over tokens of the router probability (normalised over all $`E`$ experts) held by the chosen $`k`$.
- **Worked example.** Gate weights $`[2,1,1]`$ give $`q=[0.5,0.25,0.25]`$: max q 0.5, entropy 1.0397, Max1/Max2 2.0, RMS 0.6124. For router probabilities $`[0.5,0.3,0.2,0.0]`$ with chosen experts $`\{0,2\}`$ the top-k mass is 0.7; with $`[0.25,0.25,0.25,0.25]`$ and chosen $`\{1,3\}`$ it is 0.5, so over these two tokens it is 0.6.
- **Healthy or unhealthy.** The even mix is the uniform reference (item 13): max q $`=1/k`$, entropy $`=\ln k`$, Max1/Max2 $`=1`$, RMS $`=1/\sqrt k`$, top-k mass $`=k/E`$. A healthy trained router sits between that and one-expert-takes-all (max q 1, entropy 0). A max q near 1 means a single expert does the work of $`k`$; top-k mass near $`k/E`$ means a router that has learned nothing.
- **Where used.** **Measured once**, in `mon-ref`: max q 0.127 at the first logged row (uniform reference 0.125) and 0.207 at the last; entropy of q 2.079 and 1.981 (reference 2.079); Max1/Max2 1.009 and 1.177; mixture RMS 0.354 and 0.386; top-k mass 0.129 and 0.427 (uniform k/E = 0.125). Related, from older runs: with renormalised top-1 routing the single weight is always exactly 1 (max q $`=1`$ by construction), which is why the `up-copy` router gradient sat near $`10^{-4}`$ in README section 2 (point 3).
- **Pitfalls.** The weights are renormalised first, so `route_scale` and `norm_topk` do not change the result (a raw-gate run such as expert choice or `rn-nonorm` is measured on its normalised mix). Sigmoid scores are divided by their sum to get the distribution for top-k mass, the same normalisation as the logged router entropy. Hash routing has no scores (top-k mass is None) and expert-choice training has no per-token choice (every value is None).

### 3. Parameter norm and zero-gradient fraction

- **Definition.** The global size of the weights and the share of gradient entries that are exactly zero, also for the expert weights alone.
- **Formula as implemented.** `metrics.param_norm`: $`\sqrt{\sum \text{sum of squares}}`$ over a list of tensors, in float32 or better. `metrics.zero_fraction`: (number of zero elements) / (total elements), a parameter with no gradient counting as all zeros. `monitoring.grad_health` computes both for all trunk parameters and for the expert weights (`w_gu`, `w_d`), at log steps only.
- **Worked example.** Tensors $`[3,4]`$ and $`[12]`$ have norm 13. Gradients $`[0,1,0,2]`$ and $`[0]`$ have 3 zeros in 5 entries, a zero fraction of 0.6.
- **Healthy or unhealthy.** A parameter norm that grows smoothly is normal; a sudden jump or a steady blow-up precedes divergence. An expert that received no token has an all-zero gradient slice, so each dead expert adds $`1/E`$ of that layer's expert gradient to the expert zero fraction; a non-zero floor there is dead experts, not noise.
- **Where used.** **Measured once**, in `mon-ref`: parameter norm 224.4 at the first logged row and 653.1 at the last, expert parameter norm 175.7 and 543.6, zero-gradient fraction 0.113 and 0.000 (experts only 0.139 and 0.000). Related: the gradient norm `gnorm` and the router gradient norm `rgnorm` are in every log; the Muon study notes that an idle expert is frozen under Muon but keeps drifting on momentum under AdamW (README, "Muon against AdamW"), which this fraction would show directly.
- **Pitfalls.** Zero means exactly zero: a bf16 gradient that underflows counts. The MTP heads are not in the trunk set. It needs the gradients, so it is computed only at log steps, before they are cleared.

### 4. Per-layer auxiliary loss

- **Definition.** The balance loss each MoE layer contributes, logged per layer instead of only as a sum.
- **Formula as implemented.** `LayerMonitor.observe` stores the layer's own `MoE.aux`: with the Switch loss, $`\alpha\,E\sum_e f_e P_e`$ ($`f_e`$ share of assignments, $`P_e`$ mean router probability, `moe._switch_loss`), plus the sequence-level and z-loss terms when set. Averaged over the calls of the window; `curve.mon_aux` is the mean over layers.
- **Worked example.** Two experts, $`k=1`$, four tokens choosing $`[0,0,0,1]`$ with probabilities $`[0.8,0.2],[0.6,0.4],[0.7,0.3],[0.2,0.8]`$: $`f=[0.75,0.25]`$, $`P=[0.575,0.425]`$, so $`E\sum fP=2\times0.5375=1.075`$ (1.0 is even). With $`\alpha=10^{-3}`$ the logged value is 0.001075.
- **Healthy or unhealthy.** Near $`\alpha`$ times 1 when balanced. A layer far above the others is the layer that is not balancing; a total that looks fine can hide it.
- **Where used.** The total `aux` is in the logs of every aux-loss run (`bal-aux`, `bal-aux-1e-3`, `bal-aux-1e-1`, README section 3); the per-layer value was **measured once**, in `mon-ref` (whose recipe adds the sequence loss to the bias balancer): the layer mean is 0.00010 at the first logged row and 0.00011 at the last.
- **Pitfalls.** The value includes the coefficient $`\alpha`$, so runs with different $`\alpha`$ are not comparable raw. For ReLU routing the layer's `aux` is the sparsity regulariser, a different quantity (ReLU models cannot be monitored anyway). In Mixture-of-Depths runs the logged `aux` also includes the predictors' cross-entropy.

### 5. Shared/routed output-norm ratio

- **Definition.** How large the always-on shared expert's output is next to the routed experts' output, per token.
- **Formula as implemented.** `metrics.shared_routed_ratio` returns sums so the collector can accumulate on the device: per-token ratio $`r_t=\lVert s_t\rVert/\lVert y_t\rVert`$ (shared over routed output) for tokens whose routed norm exceeds $`10^{-12}`$, the number of valid and of zero-denominator tokens, and the sums of both norms. Mean ratio is `sum_ratio/n_valid`; ratio of means is `sum_shared/sum_routed`.
- **Worked example.** Shared outputs with norms 5, 5, 10 and routed outputs with norms 2, 0, 5: the middle token has a zero denominator. Mean ratio $`(2.5+2.0)/2=2.25`$, zero-denominator count 1, ratio of means $`20/7=2.857`$.
- **Healthy or unhealthy.** A ratio that is stable and not extreme means the two branches share the work. A ratio far above 1 means the shared expert dominates and the routed experts barely matter; a ratio near 0 means the shared expert is wasted. A zero-denominator count above 0 means tokens whose routed output vanished (all assignments dropped, or an all-zero mix).
- **Where used.** The shared-expert study (#18, README "Shared experts") varied how much of the layer the shared expert carries (`shared-rs1`, `shared-rs2.5`): scale 2.5 raised MaxVio to 1.08 / 0.81 from 0.53 / 0.49 and the loss verdicts were inconclusive (with five seeds still inconclusive: -0.033 and -0.034 against `bal-bias-seq`). The ratio itself was **not measured** there. It is **not run yet** here: the one monitored run, `mon-ref`, has no shared expert (the value is logged as `None`), so a shared-expert arm with `monitor=True` would be needed.
- **Pitfalls.** Only defined when the layer has a shared expert; otherwise every key is None and `mon_shared_ratio` is None for the whole run. A few tiny denominators inflate the mean ratio; read the ratio of means beside it.

### 6. fp32 versus bf16 router flip rate

- **Definition.** How often the experts chosen for the same token change when the router runs in bf16 instead of fp32.
- **Formula as implemented.** `metrics.topk_flip_rates(idx_a, idx_b)`: slot flip $`=1-\operatorname{mean}_t|A_t\cap B_t|/k`$, token flip $`=\operatorname{mean}_t[A_t\ne B_t]`$ as sets, so the order inside a token does not matter. `monitoring.router_flip_probe` routes the same layer inputs of a fixed validation batch both ways, eval mode, no state change.
- **Worked example.** Selections $`\{0,1\},\{2,3\},\{4,5\}`$ against $`\{1,0\},\{2,4\},\{6,7\}`$ with $`k=2`$ overlap in 2, 1 and 0 experts: slot flip $`1-3/6=0.5`$, token flip $`2/3`$.
- **Healthy or unhealthy.** Small is healthy; a rate that grows with training, or large in particular layers, says bf16 rounding is deciding which expert wins.
- **Where used.** A related measurement exists from the serving studies (#27c, README "Routing flips"): 3.4% to 9.1% of tokens change at least one expert with a bf16 router, with a held-out loss change of at most 0.00019. The training-time probe ran once, in `mon-ref` (4 validation windows, 12 layers): at the last evaluation 2.05% of tokens (1.29% to 6.10% by layer) changed their expert set and 0.256% of expert slots; at the first evaluation (1.5M tokens) 9.89% of tokens (3.93% to 29.15%). The router-numerics arm `rn-bf16` (#21, not run yet) trains a bf16 router for comparison.
- **Pitfalls.** It is an eval-time probe on a few validation windows (4 by default), not a training-step metric. Hash and forced-even layers report None. Flips can cascade through later layers in a real forward pass; the probe flips one layer at a time on that layer's own inputs.

### 7. Per-expert output norm: max/median and min/median

- **Definition.** The mean L2 norm of what each expert outputs, and how far the largest and smallest are from the median expert.
- **Formula as implemented.** `metrics.segment_norm_sums` sums the output-row norms per expert (rows grouped by expert, which every dispatch backend returns). `metrics.expert_norm_ratios` takes the per-expert means over experts that received tokens: max/median $`=\max_e n_e/\operatorname{median}_e n_e`$ and min/median likewise (median of the two middle values for an even count; nan if no expert is active).
- **Worked example.** Row norms $`[5,5]`$ for expert 0, none for expert 1, $`[0,10]`$ for expert 2 give per-expert sums 10, 0, 10. Mean norms $`[1,2,4,0]`$ where the last expert got no tokens: median of the active ones 2, so max/median 2.0 and min/median 0.5.
- **Healthy or unhealthy.** Both near 1 is healthy. Max/median large is a rogue expert (an output blow-up, the Super Experts effect); min/median near 0 is a dead or shrunken expert.
- **Where used.** **Measured once**, in `mon-ref` (`bmm` backend): max/median, the maximum over layers, is 1.650 at the first logged row and 4.598 at the last (layer 11); min/median, the minimum over layers, is 0.761 and 0.056 (layer 1). Related: the super-experts analysis (README section 5) found three experts with activations up to 2,464 whose masking cost +0.0195 against +0.0023 for random experts (8x); this metric would show such an expert while training instead of afterwards.
- **Pitfalls.** The norms are taken before the gate weight multiplies them. An expert with no rows is reported as 0 and excluded from the ratios. Item 7 was tested on the `loop` and `bmm` dispatch backends on CPU and, in `mon-ref`, on `bmm` on an H100; `gmm` still needs a GPU smoke run (not run). It adds one norm over the expert output rows per layer per step.

### 8. Simulated per-rank load

- **Definition.** If the experts were spread over a number of GPUs (ranks), how unevenly loaded the busiest rank would be, computed during training from the expert counts.
- **Formula as implemented.** `metrics.contiguous_placement` puts expert $`e`$ on rank $`e/(E/\text{ranks})`$ (the default layout of expert parallelism, the same as `analysis.ep_sim`); `metrics.greedy_placement` is the EPLB-style balanced layout (heaviest expert first onto the least-loaded rank with room); `metrics.rank_loads` sums the counts per rank; `metrics.rank_maxvio` is $`(\max-\text{mean})/\text{mean}`$ over ranks.
- **Worked example.** Counts $`[4,4,1,1]`$ on 2 ranks. Contiguous: ranks hold $`[8,2]`$, MaxVio $`(8-5)/5=0.6`$. Greedy: ranks hold $`[5,5]`$, MaxVio 0.
- **Healthy or unhealthy.** Near 0 is healthy. In expert parallelism the slowest rank sets the step time, so 1 plus this value is the slowdown against perfectly even ranks, all-to-all aside.
- **Where used.** The after-the-fact version is the placement study (#26, README "EP placement"): max GPU load over mean is 1.095 to 1.253 in order and 1.037 to 1.062 with greedy placement on the same domain (mean over layers), which is a rank MaxVio of 0.095 to 0.253 and 0.037 to 0.062. The training-time logging (`mon_rank_maxvio`, `mon_rank_maxvio_greedy`, 8 ranks) was **measured once**, in `mon-ref`: contiguous placement 0.480 at the first logged row and 0.033 at the last (layer mean), greedy placement 0.025 and 0.010; at the last row the largest layer is layer 10 at 0.092, whose busiest simulated rank holds 178,886 of 1,310,720 assignments and the lightest 148,976.
- **Pitfalls.** It is a simulation: counts divided into ranks, no real communication. The rank count must divide the expert count or `enable_monitor` raises a `ValueError`.

### 9. Non-finite gradient guard

- **Definition.** A switch that stops a `nan` or `inf` gradient from poisoning the weights, and counts how often it fired.
- **Formula as implemented.** `metrics.is_finite_scalar` is `torch.isfinite` on the (clipped) gradient norm and stays on the device. In `train.run`, `nonfinite_guard='zero'` zeroes the gradients of a non-finite step on the device (the optimiser still runs, so momentum still moves the weights); `'skip'` does not run the optimiser step. `skipped` counts the events per log window; guarded steps are left out of the logged loss and gradient-norm means.
- **Worked example.** `is_finite_scalar` returns True for 1.0, False for `nan` and False for `inf`. A window of ten steps with one non-finite gradient norm logs `skipped = 1` and averages the other nine.
- **Healthy or unhealthy.** `skipped` is 0 in every window. A non-zero count that keeps recurring says the learning rate, the data or bf16 overflow is the real problem and the guard is only hiding it. With the guard off, a non-finite loss ends the run as `diverged`; with it on, the run is flagged diverged only if every step of a window was guarded.
- **Where used.** **Not run yet.** No run in `results/full` diverged (0 of 129 result files; `mon-ref` ran with the guard off), so there is no event to show; the tests inject a nan gradient and check that the guarded run recovers while the unguarded one is poisoned.
- **Pitfalls.** `'skip'` costs one scalar host read per step (the only mode with a synchronisation, which is why it is off by default); `'zero'` has no host read but still moves the weights on momentum. A guarded step drops that step's data, so it is not free of effect.

### 10. Max attention logit

- **Definition.** The largest pre-softmax attention score in a diagnostic batch, an early warning of attention blow-up.
- **Formula as implemented.** **Not implemented, follow-up ([#85](https://github.com/sourav-dhar/moe-lab/issues/85)).** PyTorch's fused attention does not return the scores, so this needs either a non-fused attention pass on a diagnostic batch or a hook that recomputes the scaled query-key products for a few layers.
- **Worked example.** None (no code).
- **Healthy or unhealthy.** Not applicable until implemented.
- **Where used.** Nowhere yet (not implemented).
- **Pitfalls.** Not applicable.

### 11. Routing trace with token ids

- **Definition.** A sparse stream of (token id, chosen experts) pairs, to see which tokens go to which experts as training goes on.
- **Formula as implemented.** **Not implemented, follow-up ([#85](https://github.com/sourav-dhar/moe-lab/issues/85)).** The repo already records the experts chosen for a fixed probe batch at every evaluation (`trace=True`, used by the routing-settling analysis in README section 5), but without token ids, and not as a sparse stream during training.
- **Worked example.** None (no code).
- **Healthy or unhealthy.** Not applicable until implemented.
- **Where used.** Related only: the probe-batch trace of the settling analysis and the StableMoE routing-fluctuation metric (`routing_fluctuation`, #16, not run yet).
- **Pitfalls.** Not applicable.

### 12. Fan-out under a simulated rank or node map

- **Definition.** How many distinct ranks (or nodes) a token's $`k`$ experts land on, averaged over tokens, and the worst token.
- **Formula as implemented.** `metrics.fanout(idx, unit_of_expert, n_units)`: for each token the number of distinct units among its experts, then (mean, max). With `monitor_nodes > 0` the ranks are split evenly over nodes and the node fan-out is reported as well.
- **Worked example.** Two tokens, $`k=2`$, experts 0 and 1 on unit 0 and experts 2 and 3 on unit 1. Token A picks $`\{0,1\}`$ (one unit), token B picks $`\{0,2\}`$ (two units): mean 1.5, max 2.
- **Healthy or unhealthy.** Lower means less all-to-all traffic; $`k`$ means every expert of every token is on a different unit. The target depends on the system: DeepSeek-V3's node-limited routing caps the node fan-out.
- **Where used.** The same quantity, "GPUs per token", is the headline of the group-limited routing study (#9, README "Group-limited routing"): 5.40 for unlimited routing, 3.97 for m = 4 groups, 2.00 for m = 2 and 1.00 for m = 1 (arms `rt-group-g8-m4`, `rt-group-g8-m2`, `rt-group-g8-m1`). The training-time `fanout` log was **measured once**, in `mon-ref` (rank scope only: `monitor_nodes` is 0 there, so the node fan-out is not run): mean distinct ranks per token 5.378 at the first logged row and 5.425 at the last (layer means, k = 8).
- **Pitfalls.** Contiguous placement only. Not available for expert-choice training (no per-token choice).

### 13. Forced-uniform-routing control

- **Definition.** A yardstick: what each metric reads when routing is random and uniform, so a real value can be judged against chance.
- **Formula as implemented.** `metrics.uniform_reference(E, k)` gives max q $`=1/k`$, entropy of q $`=\ln k`$, Max1/Max2 $`=1`$, RMS $`=1/\sqrt k`$, router entropy $`=\ln E`$ and top-k mass $`=k/E`$. `metrics.maxvio_noise_floor(N, E, k)` is $`\sqrt{2\ln E}\sqrt{(1-k/E)/(Nk/E)}`$, the MaxVio random routing reaches by sampling alone (binomial counts, Gaussian extreme value). `monitoring.uniform_control_probe` routes a fixed validation batch with the learned router and again with random logits (the layers' existing `force_even` switch, restored afterwards) and returns both snapshots next to the references and the floors.
- **Worked example.** For $`E=4`$, $`k=2`$, $`N=100`$: $`p=0.5`$, floor $`=\sqrt{2\ln4}\times\sqrt{0.5/(100\times0.5)}=1.6651\times0.1=0.1665`$. For $`E=64`$, $`k=8`$ the references are max q 0.125, entropy of q $`\ln 8=2.0794`$, RMS 0.3536, router entropy $`\ln 64=4.1589`$, top-k mass 0.125.
- **Healthy or unhealthy.** A trained router reads as healthy when its MaxVio is near the floor and its selected-weight statistics are not those of the uniform reference. A router that has learned nothing looks uniform on every statistic.
- **Where used.** The forced-even control itself already ran: `sh-forced-even` (README, balancer shootout) routes on random logits, so its loss is not a quality result (val 5.0854) and it is the speed ceiling of 189,653 tokens per second; its window MaxVio is 0.013, against 0.013 from the floor formula for a 10-step window of 327,680 tokens (a sampling simulation gives about 0.010: the formula overstates by about a third). Of the monitored pair (wave `monitor`), `mon-ref` ran once: its probe on 4 validation windows (4,096 tokens) at the last evaluation reads micro-batch MaxVio 0.564 for the learned router and 0.097 for forced-uniform routing (layer means; the floor formula gives 0.119), per-sequence mean 0.978 and 0.199 (floor 0.238), and max q 0.209 and 0.137 (uniform reference 0.125). `mon-forced-even` (forced-uniform training, about \$0.34) is **not run yet**.
- **Pitfalls.** The floor is a rough upper estimate, not a prediction. The same-batch quantile solver (`sh-quantile`) reaches 0.009 on this scale, below the floor, which is possible because it balances using the very batch it routes (non-causal); a MaxVio under the floor is therefore not evidence of a bug by itself. The control zeroes the selection bias for the random run because the bias is added to the random scores too.

### 14. Dropped assignments and intended demand under capacity

- **Definition.** What a per-expert capacity limit does to the intended routing: how many assignments are lost, and how far above capacity the busiest expert's demand is.
- **Formula as implemented.** `metrics.capacity_overflow(counts, cap)` on the intended counts before any drop: dropped $`=\sum_e\max(c_e-\text{cap},0)`$, dropped fraction $`=\text{dropped}/\sum_e c_e`$, number of experts over capacity, and demand over capacity $`=\max_e c_e/\text{cap}`$.
- **Worked example.** Counts $`[10,2,0,4]`$ with capacity 4: 6 assignments dropped of 16 (0.375), 1 expert over capacity, demand $`10/4=2.5`$.
- **Healthy or unhealthy.** Dropped near 0 and demand at most 1. A demand well above 1 says the capacity is too tight for the load even when the drops look small because the other experts absorbed them.
- **Where used.** The existing `dropped` share (unchanged) is in the capacity-factor study (README section 3 and #28): capacity factor 1.0 dropped 4.6% and 1.25 dropped 0.3% (means over the last 10% of training, the last 9 of 92 logs; the last log alone reads 3.9% and 0.2%) in `bal-cf1` and `bal-cf125`, and neither ended worse than dropless. The intended demand (`cap_demand_over_cap`) is **not run yet**; no monitored arm sets a capacity.
- **Pitfalls.** The share depends on the window it is averaged over (3.9%, 4.6% or 5.4% for `bal-cf1` under the last log, the last 9 or the last 20 logs), so always state the window. Only meaningful with a capacity set; dropless runs log no demand.

## Why it might help and when it fails

Quiet failures (routing collapse, dead or rogue experts) look like a flat loss, not a spike (handbook 3.6): MaxVio detects collapse, min expert norm over median detects dead experts, max over median detects rogue ones. The cost is bookkeeping and the risk of a metric that forces a GPU-to-host sync. The risks of these metrics specifically: a MaxVio read without its noise floor overstates the problem at small scopes; the shared/routed ratio and the expert norms are meaningless without a shared expert or tokens; and a monitored arm costs one extra norm over the expert outputs per layer per step: on the one pair of runs, `mon-ref` had 7.4% lower tokens per second than `bal-bias-seq` (95,451 against 103,028), which is not a controlled measurement of the overhead.

## What moe-lab tests

Metrics are pure functions in `moelab/metrics.py`, each tested on a hand-computable float64 example (`tests/unit/test_monitoring_metrics.py`); the collector and probes are in `moelab/monitoring.py` (`tests/unit/test_monitoring.py`: collector equals a direct recomputation, training curves identical within CPU-thread noise with monitoring on (layer outputs and gradients bit for bit in float64), no host synchronisation in the collector with `Tensor.item` and friends patched to raise, the guard recovers a poisoned run). Every worked example on this page is recomputed by `tests/unit/test_monitoring_docs.py`.

Two arms in wave `monitor` (`moelab/arms/monitor.py`), 30M tokens each, one seed: `mon-ref` (the `bal-bias-seq` recipe plus `monitor=True`), which has run, and `mon-forced-even` (the `sh-forced-even` recipe plus `monitor=True`), which has not. `mon-ref` ran on an H100 80GB with the default `bmm` dispatch backend and logged \$0.41 (the logged `cost_usd`; Modal's billing is the source of truth); `mon-forced-even` would cost about \$0.34 (the logged mean of a 30M-token H100 run): `modal run tools/modal_app.py --task train --names mon-forced-even`.

## How to read the result

A metric passes its test when it equals a hand-computed value on a synthetic input; that is done. There is no loss verdict. The checks are: the monitored run's loss and window MaxVio equal the unmonitored `bal-bias-seq` run within seed noise (monitoring must not change training), and the micro-batch MaxVio is read against its floor (item 13). For `mon-ref` against `bal-bias-seq` (same seed 0): final validation loss 4.6625 against 4.6569 (+0.0056; the five unmonitored seeds end between 4.6113 and 4.6852); window MaxVio, mean of the last 10 logs, 0.367 against 0.402 (five seeds 0.323 to 0.413). Three training-curve keys lie outside the five-seed range: entropy (3.618 against 3.686; seeds 3.648 to 3.722) and the logged log-sum-exp square `z` (16.24 against 17.47; 17.23 to 18.99) below, `maxvio_max` (the largest window MaxVio of any layer, 0.977 against 0.737; 0.654 to 0.922) above. The summed `aux` is above the range by 0.000004 and tokens per second is below it (99,071 to 111,393). One monitored run cannot say whether that is run-to-run variation. The full comparison is in the [README section](../../README.md#monitoring-metrics-23-the-first-monitored-run). `mon-forced-even` has no result.

Pass rule (all studies): a loss difference counts only if |Δval| > 0.09 and both seeds agree in sign (seed noise at 30M tokens is 0.03 to 0.09); a mechanism metric (MaxVio, dead experts, GPUs per token, …) counts if it changes at least 2× on both seeds; anything else is reported as *inconclusive*.

## Common mistakes

1. **Reading a MaxVio without its noise floor.** At a small scope random routing is already far from 0 (0.238 for a 1,024-token sequence at $`E=64`$, $`k=8`$, item 1).
2. **Comparing window MaxVio with micro-batch MaxVio.** They average over different numbers of assignments and are not on one scale.
3. **Trusting the loss alone.** Collapse, dead experts and rogue experts look like a flat loss (handbook 3.6).
4. **Assuming the metrics cost nothing.** They add no host synchronisation, but a monitored run costs one extra norm over the expert outputs per layer per step, not yet measured on a GPU.
5. **Quoting a metric from a run that has not happened.** One monitored run exists (`mon-ref`, one seed, descriptive only); the items it did not exercise are labelled *not run yet*, and older related numbers are labelled as related.

## Where it is in the code

[`moelab/metrics.py`](../../moelab/metrics.py): the pure functions (`maxvio`, `maxvio_by_scope`, `summarize`, `selected_weight_stats`, `topk_mass`, `param_norm`, `zero_fraction`, `shared_routed_ratio`, `topk_flip_rates`, `segment_norm_sums`, `expert_norm_ratios`, `contiguous_placement`, `greedy_placement`, `rank_loads`, `rank_maxvio`, `is_finite_scalar`, `fanout`, `uniform_reference`, `maxvio_noise_floor`, `capacity_overflow`). [`moelab/monitoring.py`](../../moelab/monitoring.py): the collector `LayerMonitor` and the probes (`enable_monitor`). The `monitor` wave is in [`moelab/arms/monitor.py`](../../moelab/arms/monitor.py). Item 1's example: [`tools/learn_examples.py`](../../tools/learn_examples.py) (`maxvio_scopes`), checked by `tests/unit/test_learn_examples.py`.

**Glossary links:** [MaxVio](../GLOSSARY.md#maxvio) · [MaxVio scopes](../GLOSSARY.md#maxvio-scopes-micro-batch-and-per-sequence) · [MaxVio noise floor](../GLOSSARY.md#maxvio-noise-floor) · [Selected-weight statistics](../GLOSSARY.md#selected-weight-statistics) · [Expert output-norm ratios](../GLOSSARY.md#expert-output-norm-ratios) · [Shared-to-routed norm ratio](../GLOSSARY.md#shared-to-routed-norm-ratio) · [Router precision and flip rate](../GLOSSARY.md#router-precision-and-flip-rate) · [Uniform reference](../GLOSSARY.md#uniform-reference-forced-uniform-comparison) · [Forced-even control](../GLOSSARY.md#forced-even-control) · [Dead experts](../GLOSSARY.md#dead-experts)

## Status

**Implemented, partly run.** Code and tests for items 1 to 9 and 12 to 14 are on `main` ([PR #83](https://github.com/sourav-dhar/moe-lab/pull/83)); `mon-ref` has one result (items 1 to 4, 6 to 8, 12 and 13 logged on a GPU, no verdict), `mon-forced-even` has none. **Items 10 (max attention logit) and 11 (routing trace with token ids) are not implemented**; they are tracked in [#85](https://github.com/sourav-dhar/moe-lab/issues/85) (help wanted, good first issue). Not covered: ReLU-routed and Mixture-of-Depths models (`enable_monitor` refuses them), the MTP heads (not observed), and a GPU run of the `gmm` backend (`mon-ref` used `bmm`).

## Read further

- [Hugging Face MoE handbook](https://huggingface.co/spaces/huggingface/moe-blogpost) section 3.0 and appendix A.1 to A.2; digest [`05_appendix_monitoring_debugging.md`](../../references/hf-moe-blogpost-digest/05_appendix_monitoring_debugging.md).
- Terms used here: [MaxVio](../GLOSSARY.md#maxvio), [forced-even control](../GLOSSARY.md#forced-even-control), [capacity factor](../GLOSSARY.md#capacity-factor-and-dropped-tokens), and the monitoring entries in the [glossary](../GLOSSARY.md). The technique-to-metric table is the [concept map](../CONCEPT_MAP.md).
- Papers: local library in [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
