# Concept map: technique, metric, where it lives

For every technique or term in moe-lab, one entry: what it is, the metrics used to judge it, where it appears in this repository (README section, arm names, result files, issues and pull requests), its status, and one line on why or how. Use it to go from "what is this called" to "which number tells me whether it worked, and where did we run it".

**Status, in three kinds.** *Tested* means a result exists: the entry cites the results file, the key inside it and the value, so the number can be found and rechecked. *Implemented, not run yet* means the code and its tests are on `main` but no training run has been made, so the entry states no result. *Not done* means nothing was built; the entry cites the open issue. Verdict words (wins, loses, inconclusive) are the pass rule's, copied from the README scoreboard: a loss difference counts only if |Δval| > 0.09 and both seeds agree in sign.

**How the map is kept honest.** `tests/unit/test_concept_map.py` fails if a term or metric is not an entry of the [glossary](GLOSSARY.md) (the data of its page section, `docs/glossary.js`), if a cited arm, wave, file or README heading does not exist, if an issue or pull request number is higher than any the repository mentions, if a *tested* value no longer matches its results file, if an arm that an entry calls *not run yet* has a result file, or if the page data `docs/concept_map.js` is stale (`python tools/make_concept_map.py`). `docs/phase2.json` is rebuilt from `results/` by `tools/export_phase2.py` and checked in CI, so a number cited from it traces to a results file as well. Where several values are cited, each is checked.

Each entry below is one block: a heading with the term, then what it is, the metrics that judge it, where it lives, its status, and why or how. The same data as a single wide table is at the end, in a collapsed section (it is the source the blocks and the companion page are built from).

## The terms

<!-- concept-blocks:begin (written by tools/make_concept_map.py) -->

### Auxiliary loss (Switch)

A penalty on uneven load added to the training loss ([glossary entry](GLOSSARY.md#auxiliary-loss-switch))

- **Judged by:** [MaxVio](GLOSSARY.md#maxvio); [Dead experts](GLOSSARY.md#dead-experts); [Router entropy](GLOSSARY.md#router-entropy); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token)
- **Where:** README "3 · Balance: collapse, and what stops it"; arms `bal-aux`, `bal-aux-1e-3`, `bal-aux-1e-1`
- **Status:** tested: `results/full/run_bal-aux-1e-3.json` `final_val` = 4.6393
- **Why / how:** Pushes the router towards equal load; a large coefficient costs loss (`bal-aux`, alpha 0.01, is 4.7074 in the same README table)

### Aux-loss-free bias balancing

A per-expert bias nudged after each step, no loss term ([glossary entry](GLOSSARY.md#aux-loss-free-bias-balancing))

- **Judged by:** [MaxVio](GLOSSARY.md#maxvio); [Dead experts](GLOSSARY.md#dead-experts); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token)
- **Where:** README "3 · Balance: collapse, and what stops it"; arms `bal-bias`, `bal-bias-seq`, `bal-bias-fast`
- **Status:** tested: `results/full/run_bal-bias.json` `final_val` = 4.6067; `results/full/run_bal-bias-fast.json` `final_val` = 4.7899
- **Why / how:** Balances without touching the language gradient; a step of 1e-2 over-steers (4.7899)

### Quantile balancing (lagged vs oracle)

Solve each expert's bias so exactly its share of tokens picks it ([glossary entry](GLOSSARY.md#quantile-balancing-lagged-vs-oracle))

- **Judged by:** [MaxVio](GLOSSARY.md#maxvio); [Dead experts](GLOSSARY.md#dead-experts); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token); [Tokens per second](GLOSSARY.md#tokens-per-second)
- **Where:** README "Balancer shootout (#20)"; arms `sh-quantile-lag`, `sh-quantile`, `sh-quantile-ema`; #20
- **Status:** tested, inconclusive on loss: `docs/phase2.json` `shootout.arms.sh-quantile-lag.seeds.0.maxvio` = 0.128
- **Why / how:** The lagged (causal) version balances far better than sign bias (MaxVio 0.128 against 1.215, seed 0) at a loss the pass rule cannot separate; the same-batch oracle is a non-causal ceiling

### Sinkhorn routing

Iteratively rescale scores into a balanced assignment during training ([glossary entry](GLOSSARY.md#sinkhorn-routing))

- **Judged by:** [MaxVio](GLOSSARY.md#maxvio); [Dead experts](GLOSSARY.md#dead-experts); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token)
- **Where:** README "Sinkhorn routing (#12)"; arm `rt-sinkhorn`; #12; `results/sinkhorn/`
- **Status:** tested, loses on the deployed router: `docs/phase2.json` `sinkhorn.evalpath.models.rt-sinkhorn.maxvio_mean` = 2.291
- **Why / how:** The training-path balance does not carry to the plain top-k router that serves traffic (eval-path MaxVio 2.291, worse than the aux baseline)

### Hash routing

A fixed table maps each token id to its experts; nothing is learned ([glossary entry](GLOSSARY.md#hash-routing))

- **Judged by:** [Validation loss](GLOSSARY.md#validation-loss-nats-per-token); [Tokens per second](GLOSSARY.md#tokens-per-second); [MaxVio](GLOSSARY.md#maxvio)
- **Where:** README "Hash routing (#10)"; arms `rt-hash`, `rt-hash-s1`; #10, PR #38
- **Status:** tested, loses with 5 seeds: `results/full/run_rt-hash.json` `final_val` = 4.6763
- **Why / how:** Shows how much of an MoE's benefit needs a learned router: 2.4x to 2.8x faster and slightly worse

### Group-limited routing and GPUs per token

Each token may only use experts from m of 8 groups ([glossary entry](GLOSSARY.md#group-limited-routing-and-gpus-per-token))

- **Judged by:** [GPUs per token](GLOSSARY.md#gpus-per-token); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token); [MaxVio](GLOSSARY.md#maxvio)
- **Where:** README "Group-limited routing (#9)"; arms `rt-group-g8-m4`, `rt-group-g8-m2`, `rt-group-g8-m1`; #9, PR #37
- **Status:** tested, loses for m = 1 and 2: `results/full/run_rt-group-g8-m2.json` `final_val` = 4.8425
- **Why / how:** Caps how many GPUs a token reaches (5.40 down to 2.00 at m = 2) at a steep loss cost

### Global-batch balancing

Count load over many micro-batches, not one ([glossary entry](GLOSSARY.md#global-batch-balancing))

- **Judged by:** [In-sequence expert entropy](GLOSSARY.md#in-sequence-expert-entropy); [MaxVio](GLOSSARY.md#maxvio); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token)
- **Where:** README "Global-batch balancing (#8)"; arms `bal-gb-w8`, `bal-gb-w64`; #8, PR #44
- **Status:** tested, inconclusive: `results/full/run_bal-gb-w64.json` `final_val` = 4.6459
- **Why / how:** Lets single sequences specialise while the batch stays balanced; the loss effect is inside the noise

### Shared expert

An always-on expert next to the routed ones ([glossary entry](GLOSSARY.md#shared-expert))

- **Judged by:** [Validation loss](GLOSSARY.md#validation-loss-nats-per-token); [MaxVio](GLOSSARY.md#maxvio); [Shared-to-routed norm ratio](GLOSSARY.md#shared-to-routed-norm-ratio)
- **Where:** README "Shared experts (#18)"; README "Seed wave: five seeds for the pre-registered comparisons"; arms `shared-rs1`, `shared-rs2.5`; #18, PR #46
- **Status:** tested, inconclusive with 2 seeds and with 5 (pre-registered): `results/full/run_shared-rs1.json` `final_val` = 4.6334; `docs/phase2.json` `seedwave.comparisons.3.mean_delta` = -0.033 (Welch 95% interval [-0.072, +0.005] against `bal-bias-seq`)
- **Why / how:** Carries the common part so routed experts can specialise; how much of the output it carries is the open question. The norm ratio was logged once (#23) on an arm without a shared expert, so it has not been measured for one

### Dense-first layers

The first layer or layers are ordinary dense FFNs ([glossary entry](GLOSSARY.md#dense-first-layers))

- **Judged by:** [Validation loss](GLOSSARY.md#validation-loss-nats-per-token); [MaxVio](GLOSSARY.md#maxvio); [Tokens per second](GLOSSARY.md#tokens-per-second)
- **Where:** README "Dense-first layers (#19)"; arms `df-1`, `df-3`, `df-alt`; #19, PR #46
- **Status:** tested, inconclusive with 2 seeds and wins with 5 for the first layer: `results/full/run_df-1.json` `final_val` = 4.5791
- **Why / how:** Tests whether the first layer needs routing; with 5 seeds a dense first layer lowers the loss (Δval -0.088, interval [-0.125, -0.051]), and the README records that the first MoE layer is not the worst-balanced one in these runs

### Fine-grained experts

Cut the same FFN width into more, smaller experts ([glossary entry](GLOSSARY.md#fine-grained-experts))

- **Judged by:** [Validation loss](GLOSSARY.md#validation-loss-nats-per-token); [Tokens per second](GLOSSARY.md#tokens-per-second); [Padding factor](GLOSSARY.md#padding-factor)
- **Where:** README "Expert granularity (#17)"; arms `gran-8x1024`, `gran-256x32`; #17, PR #46
- **Status:** tested, top-1 loses and the rest are inconclusive: `results/full/run_gran-256x32.json` `final_val` = 4.7475
- **Why / how:** More, smaller experts give the router more combinations at equal compute; the throughput cost grows with the expert count

### Copy upcycling

Eight full copies of the dense FFN, top-1, renormalised ([glossary entry](GLOSSARY.md#copy-upcycling))

- **Judged by:** [The seam and the jump](GLOSSARY.md#the-seam-and-the-jump); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token); [Router gradient norm](GLOSSARY.md#router-gradient-norm)
- **Where:** README "2 · The seam: every conversion keeps training"; arms `up-copy`, `up-copy-switch`
- **Status:** tested: `results/full/run_up-copy.json` `final_val` = 4.1404
- **Why / how:** Exact at the seam, but renormalised top-1 gives the router almost no gradient

### Slice upcycling

Cut the dense FFN into slices and clone each slice into experts ([glossary entry](GLOSSARY.md#slice-upcycling))

- **Judged by:** [The seam and the jump](GLOSSARY.md#the-seam-and-the-jump); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token)
- **Where:** README "2 · The seam: every conversion keeps training"; arms `up-slice`, `up-slice-noscale`
- **Status:** tested: `results/full/run_up-slice.json` `final_val` = 4.0913; `results/full/run_up-slice-noscale.json` `final_val` = 4.0439
- **Why / how:** Exact at the seam only with the routed scale of 8; without it the seam jumps by 4.04 and then heals

### Partition upcycling

Each expert gets a random subset of the dense neurons ([glossary entry](GLOSSARY.md#partition-upcycling))

- **Judged by:** [The seam and the jump](GLOSSARY.md#the-seam-and-the-jump); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token)
- **Where:** README "2 · The seam: every conversion keeps training"; arm `up-partition`
- **Status:** tested: `results/full/run_up-partition.json` `final_val` = 4.0499
- **Why / how:** Breaks the function at the seam (+0.39) but makes the experts different from the start

### Drop-upcycling

Slice, then redraw half of every expert ([glossary entry](GLOSSARY.md#drop-upcycling))

- **Judged by:** [The seam and the jump](GLOSSARY.md#the-seam-and-the-jump); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token)
- **Where:** README "2 · The seam: every conversion keeps training"; arm `up-drop`
- **Status:** tested: `results/full/run_up-drop.json` `final_val` = 4.0681
- **Why / how:** Pays a large seam jump to break the symmetry between clones

### Shared upcycling

A random half becomes a shared expert, the rest routed experts ([glossary entry](GLOSSARY.md#shared-upcycling))

- **Judged by:** [The seam and the jump](GLOSSARY.md#the-seam-and-the-jump); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token)
- **Where:** README "2 · The seam: every conversion keeps training"; arm `up-shared`
- **Status:** tested: `results/full/run_up-shared.json` `final_val` = 4.0365
- **Why / how:** The best conversion: ties continued dense training at 2x the budget

### Growth

Clone 16 experts into 64 and keep training ([glossary entry](GLOSSARY.md#growth))

- **Judged by:** [Distinct families per token](GLOSSARY.md#distinct-families-per-token); [The seam and the jump](GLOSSARY.md#the-seam-and-the-jump); [Dead experts](GLOSSARY.md#dead-experts)
- **Where:** README "4 · Growing: 16 experts into 64, and the clone families"; arms `grow-clone`, `grow-clone-k32`, `grow-noise`
- **Status:** tested: `results/full/ana_families.json` `grow-clone.families_per_token.0` = 2.01
- **Why / how:** With four clones per family, top-8 picks the clones of only 2 families (2.01 measured), which is why the jump is large; top-32 is exact

### Muon

Orthogonalise each weight matrix's update ([glossary entry](GLOSSARY.md#muon))

- **Judged by:** [Validation loss](GLOSSARY.md#validation-loss-nats-per-token); [Delta val](GLOSSARY.md#delta-val); [MaxVio](GLOSSARY.md#maxvio); [Dead experts](GLOSSARY.md#dead-experts)
- **Where:** README "Muon against AdamW (#22)"; arms `opt-muon`, `opt-muon-lr1e-3`; #22
- **Status:** tested, wins: `results/full/run_opt-muon.json` `final_val` = 4.3468
- **Why / how:** Beats AdamW at both learning rates (the README quotes the paired differences); MaxVio is higher but not 2x on both seeds

### Expert parallelism (EP)

Shard the experts over GPUs and exchange tokens with an all-to-all ([glossary entry](GLOSSARY.md#expert-parallelism-ep))

- **Judged by:** [Tokens per second](GLOSSARY.md#tokens-per-second); [All-to-all](GLOSSARY.md#all-to-all); [Step-time breakdown](GLOSSARY.md#step-time-breakdown)
- **Where:** README "Real expert parallelism: measured vs simulated"; `results/ep/bench_h100x8.json`; #24, #25, PR #43, PR #47
- **Status:** tested, loses for a model that fits on one GPU: `docs/phase2.json` `ep.dp_vs_ep8_even.tier0.pct` = -32.8
- **Why / how:** Needed only when the experts do not fit on one GPU; for the small shape EP=8 is 32.8% slower per GPU than EP=1 because of the all-to-all

### Expert placement

Which GPU holds which expert: in order, greedy by load, or with replicas ([glossary entry](GLOSSARY.md#expert-placement))

- **Judged by:** [Max over mean load and imbalance excess](GLOSSARY.md#max-over-mean-load-and-imbalance-excess); [GPUs per token](GLOSSARY.md#gpus-per-token)
- **Where:** README "Placement and serving studies (#26, #27)"; `results/studies/`; #26, PR #43
- **Status:** tested, wins on same-domain traffic: `docs/phase2.json` `studies.placement.bal-bias.8.greedy.same_mean` = 1.059
- **Why / how:** Greedy placement fitted on traffic removes most of the imbalance (in order 1.180 on the same checkpoint); under a domain shift the cut shrinks

### Simulated per-rank load (rank MaxVio)

The same placement idea logged during training from the expert counts ([glossary entry](GLOSSARY.md#simulated-per-rank-load-rank-maxvio))

- **Judged by:** [Simulated per-rank load (rank MaxVio)](GLOSSARY.md#simulated-per-rank-load-rank-maxvio); [Fan-out (distinct units per token)](GLOSSARY.md#fan-out-distinct-units-per-token)
- **Where:** `moelab/metrics.py`; `docs/learn/monitoring-metrics.md`; README "Monitoring metrics (#23): the first monitored run"; arm `mon-ref`; #23, PR #83
- **Status:** tested in one run, descriptive only (no verdict): `results/full/ana_mon_ref.json` `final_row.mon_rank_maxvio` = 0.033 (8 simulated ranks, last row, layer mean); the node fan-out is not run yet
- **Why / how:** Shows during a run whether a placement would be balanced, without a multi-GPU job

### Expert pruning (REAP-style score, frequency, random)

Remove experts by a score and measure the loss ([glossary entry](GLOSSARY.md#expert-pruning-reap-style-score-frequency-random))

- **Judged by:** [Validation loss](GLOSSARY.md#validation-loss-nats-per-token)
- **Where:** README "5 · Inside the experts"; `results/full/ana_model_up-shared.json`
- **Status:** tested: `results/full/ana_model_up-shared.json` `prune.reap.2` = 4.0411
- **Why / how:** Half the experts removed costs +0.022 on the upcycled model (4.0411 against 4.0195 unpruned) and far more from scratch

### Deletion tuning

Train a mask that deletes weights to fit a new domain ([glossary entry](GLOSSARY.md#deletion-tuning))

- **Judged by:** [Validation loss](GLOSSARY.md#validation-loss-nats-per-token)
- **Where:** README "Deletion tuning on an MoE (#13)"; `results/deletion/v2/`; #13
- **Status:** tested, inconclusive (one seed per arm): `docs/phase2.json` `deletion.arms.dt_e32.dtarget` = -0.699
- **Why / how:** Lowers the loss on the new text by 0.699 and raises it off-domain by 0.204; one seed, so no ranking

### Expert quantisation (int8, int4, MXFP4)

Fake-quantise the expert weights and measure the loss change ([glossary entry](GLOSSARY.md#expert-quantisation-int8-int4-mxfp4))

- **Judged by:** [Validation loss](GLOSSARY.md#validation-loss-nats-per-token)
- **Where:** README "Placement and serving studies (#26, #27)"; `results/studies/`; #27, PR #43
- **Status:** tested, inconclusive: `docs/phase2.json` `studies.quant_summary.lowbit_max` = 0.0054
- **Why / how:** int8 changes the loss by at most 0.0000 and the 4-bit formats by at most 0.0054

### FP8 e4m3 and block scales

Run the expert matmuls in 8-bit or 4-bit floating point ([glossary entry](GLOSSARY.md#fp8-e4m3-and-block-scales))

- **Judged by:** [Validation loss](GLOSSARY.md#validation-loss-nats-per-token); [Tokens per second](GLOSSARY.md#tokens-per-second)
- **Where:** `docs/learn/fp8-fp4-experts.md`; #29
- **Status:** not done: no code and no result (#29)
- **Why / how:** Would cut the memory and bandwidth of the expert matmuls; only the weight fake-quantisation above was measured

### Expert-choice routing

Each expert picks its top-c tokens, so load is even by construction ([glossary entry](GLOSSARY.md#expert-choice-routing))

- **Judged by:** [MaxVio](GLOSSARY.md#maxvio); [Dead experts](GLOSSARY.md#dead-experts); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token); [Tokens per second](GLOSSARY.md#tokens-per-second)
- **Where:** README "Expert-choice routing (#11)"; arms `ec-cf1`, `ec-cf2`, `ec-ctl-k8`, `ec-ctl-k16`; #11, PR #79
- **Status:** tested, inconclusive on loss against the matched raw-gate controls (the gate convention alone loses; balance is perfect by construction; the train-evaluation measurement was not run): `docs/phase2.json` `expert_choice.pairs.cf1_vs_k8.dval.0` = -0.032
- **Why / how:** Removes the need for a balance loss; measured: the selection effect is inconclusive at both capacity factors (lower on both seeds, both under 0.09), and the raw-gate convention it needs costs loss against renormalised gates

### ReMoE (ReLU routing)

ReLU gates, with sparsity steered by an adaptive L1 term ([glossary entry](GLOSSARY.md#remoe-relu-routing))

- **Judged by:** [MaxVio](GLOSSARY.md#maxvio); [Dead experts](GLOSSARY.md#dead-experts); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token)
- **Where:** README "ReMoE: ReLU routing (#15)"; arms `rt-relu`, `rt-relu-s1`; #15, PR #80
- **Status:** tested, inconclusive on loss (both gaps under 0.09, and the sparsity target was also missed on seed 0) and much less even load than sign bias: `docs/phase2.json` `remoe.vs.bias.dval.0` = 0.085
- **Why / how:** Makes the expert choice smooth and per-token while staying causal; in these runs the controller overshot the target, its coefficient reached the floor and whole layers closed

### Soft MoE

Every expert slot averages all tokens, every token averages all slots ([glossary entry](GLOSSARY.md#soft-moe))

- **Judged by:** [Validation loss](GLOSSARY.md#validation-loss-nats-per-token)
- **Where:** `moelab/softmoe.py`; `tests/unit/test_soft_moe.py`; README "Implemented, not run yet (needs GPU time)"; #15, PR #80
- **Status:** implemented, not run yet (reference code and leakage tests only, no training arm)
- **Why / how:** Smooth and balanced by construction, but it leaks the future in a causal language model, which the tests demonstrate

### Mixture-of-Depths (MoD)

Only the top fraction of tokens go through a block ([glossary entry](GLOSSARY.md#mixture-of-depths-mod))

- **Judged by:** [Validation loss](GLOSSARY.md#validation-loss-nats-per-token); [Tokens per second](GLOSSARY.md#tokens-per-second)
- **Where:** README "Implemented, not run yet (needs GPU time)"; arms `mod-c125`, `mod-moe-c125`, `mod-fm-dense`, `mod-fm-moe`; #14, PR #82
- **Status:** implemented, not run yet (about \$2.3 to \$2.8)
- **Why / how:** Saves compute along depth; judged at equal FLOPs against FLOP-matched baselines, with a causal predictor at evaluation

### StableMoE router freeze

Stop training the router after a set number of tokens ([glossary entry](GLOSSARY.md#stablemoe-router-freeze))

- **Judged by:** [Routing fluctuation](GLOSSARY.md#routing-fluctuation); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token)
- **Where:** README "Implemented, not run yet (needs GPU time)"; arms `stable-ctl`, `stable-f6m`, `stable-f15m`; #16, PR #81
- **Status:** implemented, not run yet (about \$2.6 to \$3.1 with `mtp-d1`)
- **Why / how:** Settles routing so experts can specialise; the fluctuation curve would show whether it settled

### Multi-token prediction (MTP)

Extra heads that predict the token after next ([glossary entry](GLOSSARY.md#multi-token-prediction-mtp))

- **Judged by:** [Validation loss](GLOSSARY.md#validation-loss-nats-per-token); [Tokens per second](GLOSSARY.md#tokens-per-second)
- **Where:** README "Implemented, not run yet (needs GPU time)"; arms `mtp-d1`, `mtp-d2`, `mtp-d1-w01`; #16, PR #81
- **Status:** implemented, not run yet (about \$5.4 to \$6.3 for the wave)
- **Why / how:** A denser training signal for an extra training cost; only the main loss is compared

### Router precision and flip rate

Run the router in bf16 instead of fp32 and count the experts that change ([glossary entry](GLOSSARY.md#router-precision-and-flip-rate))

- **Judged by:** [Router precision and flip rate](GLOSSARY.md#router-precision-and-flip-rate); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token)
- **Where:** README "Placement and serving studies (#26, #27)"; arms `bal-bf16-router`, `rn-bf16`; #27, #21
- **Status:** tested, inconclusive: `docs/phase2.json` `studies.flips_summary.bf16_max` = 0.091; `results/full/run_bal-bf16-router.json` `final_val` = 4.6248
- **Why / how:** Up to 9.1% of tokens change an expert with a bf16 router but the loss moves by at most 0.00019; the training-time probe ran once (`mon-ref`, #23: 2.05% of tokens changed an expert at its last evaluation, `results/full/ana_mon_ref.json` `probe_final.flip_token_mean`), and `rn-bf16` is not run yet

### Router soft-cap

Squash the router logits with a tanh ([glossary entry](GLOSSARY.md#router-soft-cap))

- **Judged by:** [Validation loss](GLOSSARY.md#validation-loss-nats-per-token); [Router entropy](GLOSSARY.md#router-entropy)
- **Where:** README "Implemented, not run yet (needs GPU time)"; arm `rn-softcap-3`; #21, PR #77
- **Status:** implemented, not run yet (about \$5.4 to \$5.5 for the 16-run wave)
- **Why / how:** Keeps the softmax from saturating; with a cap of 3 it may come out as a null

### Router input and logit normalisation

Rescale what the router sees, or standardise its logits ([glossary entry](GLOSSARY.md#router-input-and-logit-normalisation))

- **Judged by:** [Validation loss](GLOSSARY.md#validation-loss-nats-per-token); [Router entropy](GLOSSARY.md#router-entropy)
- **Where:** README "Implemented, not run yet (needs GPU time)"; arms `rn-innorm`, `rn-lognorm`; #21, PR #77
- **Status:** implemented, not run yet (about \$5.4 to \$5.5 for the 16-run wave)
- **Why / how:** Makes the router insensitive to the scale of x or fixes a flat gate

### Raw vs renormalised gates

Use the kept scores as they are, or divide them to sum to 1 ([glossary entry](GLOSSARY.md#raw-vs-renormalised-gates))

- **Judged by:** [Validation loss](GLOSSARY.md#validation-loss-nats-per-token); [Router gradient norm](GLOSSARY.md#router-gradient-norm)
- **Where:** README "Expert-choice routing (#11)"; arms `rn-nonorm`, `ec-ctl-k8`; #21, #11, PR #77
- **Status:** tested, raw gates lose to renormalised gates (the `ec-ctl-k8` pair; the `rn-nonorm` arm has not run): `docs/phase2.json` `expert_choice.pairs.gate_k8_vs_aux.dval.0` = 0.230
- **Why / how:** Sets the size of the layer's output and, for top-1, whether the router receives gradient; the older top-1 pair `up-copy` and `up-copy-switch` in the seam table already compared them

### Capacity factor and dropped tokens

A cap on tokens per expert; the rest are dropped ([glossary entry](GLOSSARY.md#capacity-factor-and-dropped-tokens))

- **Judged by:** [Capacity factor and dropped tokens](GLOSSARY.md#capacity-factor-and-dropped-tokens); [Intended demand over capacity](GLOSSARY.md#intended-demand-over-capacity); [Tokens per second](GLOSSARY.md#tokens-per-second)
- **Where:** README "3 · Balance: collapse, and what stops it"; arms `bal-cf1`, `bal-cf125`; #28
- **Status:** tested: `docs/phase2.json` `facts.capacity.bal-cf1.last9` = 0.046
- **Why / how:** Fixed shapes run faster, at 4.6% of assignments dropped for cf 1.0 (mean of the last 10% of training); the intended demand (not run yet) would show a tight cap

### Dispatch backends

How tokens are grouped for the experts: loop, padded bmm, grouped GEMM ([glossary entry](GLOSSARY.md#dispatch-backends))

- **Judged by:** [Tokens per second](GLOSSARY.md#tokens-per-second); [Padding factor](GLOSSARY.md#padding-factor)
- **Where:** README "Dispatch backends and capacity factor (#28)"; `results/dispatch/run1.jsonl`; #28
- **Status:** tested, wins: `docs/phase2.json` `dispatch.loop_over_bmm.64` = 3.47
- **Why / how:** Padded bmm is 3.47x faster than the per-expert loop at 64 experts on balanced routing

### k at serving

Run a model trained with top-k using a different k' at inference ([glossary entry](GLOSSARY.md#k-at-serving))

- **Judged by:** [Validation loss](GLOSSARY.md#validation-loss-nats-per-token)
- **Where:** README "Placement and serving studies (#26, #27)"; `results/full/ana_model_moe-scratch.json`; #27
- **Status:** tested: `docs/phase2.json` `studies.k_summary.6.max` = 0.028; `docs/phase2.json` `facts.more_experts_at_serving.k24.max` = 0.087
- **Why / how:** Fewer experts is cheap down to 6 of 8 (at most +0.028) and costly below; more experts than trained raises the loss (up to +0.087 at k' = 24)

### Super experts

A few experts whose activations are far larger than the rest ([glossary entry](GLOSSARY.md#super-experts))

- **Judged by:** [Expert output-norm ratios](GLOSSARY.md#expert-output-norm-ratios); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token)
- **Where:** README "5 · Inside the experts"; `results/full/ana_model_moe-scratch.json`
- **Status:** tested: `results/full/ana_model_moe-scratch.json` `super.maxabs.0` = 2464
- **Why / how:** Masking the top three by activation costs 8x what masking three random experts does; the output-norm ratio logged during training was measured once (`mon-ref`, #23: max/median 4.598 in its worst layer at the end); whether it flags a super expert is not tested

### Public-model evaluation

Run these analyses on released MoE models ([glossary entry](GLOSSARY.md#public-model-evaluation))

- **Judged by:** [Max over mean load and imbalance excess](GLOSSARY.md#max-over-mean-load-and-imbalance-excess); [Near-dead experts](GLOSSARY.md#near-dead-experts); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token)
- **Where:** README "Public models (#30)"; `results/public/olmoe/`; #30
- **Status:** tested (two models); not run yet for Qwen1.5-MoE and DeepSeek-V2-Lite, which are registered with a CPU rehearsal only (#75): `docs/phase2.json` `public.olmoe.ep.inorder.mean` = 1.177
- **Why / how:** Checks whether what holds at 20M active parameters holds at scale; the placement cut is 4.24x on the released model

### Forced-even control

Route on random logits so load is even in expectation ([glossary entry](GLOSSARY.md#forced-even-control))

- **Judged by:** [Tokens per second](GLOSSARY.md#tokens-per-second); [MaxVio noise floor](GLOSSARY.md#maxvio-noise-floor); [Uniform reference (forced-uniform comparison)](GLOSSARY.md#uniform-reference-forced-uniform-comparison)
- **Where:** README "Balancer shootout (#20)"; arms `sh-forced-even`, `mon-forced-even`; #20, #23
- **Status:** tested for the speed ceiling: `results/full/run_sh-forced-even.json` `tok_per_s` = 189653; the monitored `mon-forced-even` is not run yet (the monitored run `mon-ref` has a forced-uniform probe: micro-batch MaxVio 0.097 against 0.564 for its learned router at the last evaluation)
- **Why / how:** A throughput ceiling and the yardstick for what random routing reads on every metric

### MaxVio scopes (micro-batch and per-sequence)

MaxVio over one forward call and over each sequence ([glossary entry](GLOSSARY.md#maxvio-scopes-micro-batch-and-per-sequence))

- **Judged by:** [MaxVio scopes (micro-batch and per-sequence)](GLOSSARY.md#maxvio-scopes-micro-batch-and-per-sequence); [MaxVio noise floor](GLOSSARY.md#maxvio-noise-floor)
- **Where:** `docs/learn/monitoring-metrics.md`; README "Monitoring metrics (#23): the first monitored run"; arm `mon-ref`; #23, PR #83
- **Status:** tested in one run, descriptive only (no verdict): `results/full/ana_mon_ref.json` `final_row.mon_mv_mb_mean` = 0.289 (micro-batch MaxVio, last row, layer mean; per-sequence mean 1.152)
- **Why / how:** Tells a batch that is balanced from sequences that each use few experts, read against the sampling floor

### Non-finite gradient guard

Zero or skip a step whose gradient is nan or inf ([glossary entry](GLOSSARY.md#non-finite-gradient-guard))

- **Judged by:** [Non-finite gradient guard](GLOSSARY.md#non-finite-gradient-guard); [Parameter norm and zero-gradient fraction](GLOSSARY.md#parameter-norm-and-zero-gradient-fraction)
- **Where:** `moelab/train.py`; `docs/learn/monitoring-metrics.md`; #23, PR #83
- **Status:** implemented, not run yet (no run in `results/full` diverged)
- **Why / how:** Stops one bad step from poisoning a long run and counts how often it fired; `skip` costs one host read per step

<!-- concept-blocks:end -->

## The same map as one table

<details>
<summary>Show the table (six columns, wide)</summary>

| Term | What it is | Metrics used to judge it | Where in moe-lab | Status | Why / how |
|---|---|---|---|---|---|
| [Auxiliary loss (Switch)](GLOSSARY.md#auxiliary-loss-switch) | A penalty on uneven load added to the training loss | [MaxVio](GLOSSARY.md#maxvio); [Dead experts](GLOSSARY.md#dead-experts); [Router entropy](GLOSSARY.md#router-entropy); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token) | README "3 · Balance: collapse, and what stops it"; arms `bal-aux`, `bal-aux-1e-3`, `bal-aux-1e-1` | tested: `results/full/run_bal-aux-1e-3.json` `final_val` = 4.6393 | Pushes the router towards equal load; a large coefficient costs loss (`bal-aux`, alpha 0.01, is 4.7074 in the same README table) |
| [Aux-loss-free bias balancing](GLOSSARY.md#aux-loss-free-bias-balancing) | A per-expert bias nudged after each step, no loss term | [MaxVio](GLOSSARY.md#maxvio); [Dead experts](GLOSSARY.md#dead-experts); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token) | README "3 · Balance: collapse, and what stops it"; arms `bal-bias`, `bal-bias-seq`, `bal-bias-fast` | tested: `results/full/run_bal-bias.json` `final_val` = 4.6067; `results/full/run_bal-bias-fast.json` `final_val` = 4.7899 | Balances without touching the language gradient; a step of 1e-2 over-steers (4.7899) |
| [Quantile balancing (lagged vs oracle)](GLOSSARY.md#quantile-balancing-lagged-vs-oracle) | Solve each expert's bias so exactly its share of tokens picks it | [MaxVio](GLOSSARY.md#maxvio); [Dead experts](GLOSSARY.md#dead-experts); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token); [Tokens per second](GLOSSARY.md#tokens-per-second) | README "Balancer shootout (#20)"; arms `sh-quantile-lag`, `sh-quantile`, `sh-quantile-ema`; #20 | tested, inconclusive on loss: `docs/phase2.json` `shootout.arms.sh-quantile-lag.seeds.0.maxvio` = 0.128 | The lagged (causal) version balances far better than sign bias (MaxVio 0.128 against 1.215, seed 0) at a loss the pass rule cannot separate; the same-batch oracle is a non-causal ceiling |
| [Sinkhorn routing](GLOSSARY.md#sinkhorn-routing) | Iteratively rescale scores into a balanced assignment during training | [MaxVio](GLOSSARY.md#maxvio); [Dead experts](GLOSSARY.md#dead-experts); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token) | README "Sinkhorn routing (#12)"; arm `rt-sinkhorn`; #12; `results/sinkhorn/` | tested, loses on the deployed router: `docs/phase2.json` `sinkhorn.evalpath.models.rt-sinkhorn.maxvio_mean` = 2.291 | The training-path balance does not carry to the plain top-k router that serves traffic (eval-path MaxVio 2.291, worse than the aux baseline) |
| [Hash routing](GLOSSARY.md#hash-routing) | A fixed table maps each token id to its experts; nothing is learned | [Validation loss](GLOSSARY.md#validation-loss-nats-per-token); [Tokens per second](GLOSSARY.md#tokens-per-second); [MaxVio](GLOSSARY.md#maxvio) | README "Hash routing (#10)"; arms `rt-hash`, `rt-hash-s1`; #10, PR #38 | tested, loses with 5 seeds: `results/full/run_rt-hash.json` `final_val` = 4.6763 | Shows how much of an MoE's benefit needs a learned router: 2.4x to 2.8x faster and slightly worse |
| [Group-limited routing and GPUs per token](GLOSSARY.md#group-limited-routing-and-gpus-per-token) | Each token may only use experts from m of 8 groups | [GPUs per token](GLOSSARY.md#gpus-per-token); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token); [MaxVio](GLOSSARY.md#maxvio) | README "Group-limited routing (#9)"; arms `rt-group-g8-m4`, `rt-group-g8-m2`, `rt-group-g8-m1`; #9, PR #37 | tested, loses for m = 1 and 2: `results/full/run_rt-group-g8-m2.json` `final_val` = 4.8425 | Caps how many GPUs a token reaches (5.40 down to 2.00 at m = 2) at a steep loss cost |
| [Global-batch balancing](GLOSSARY.md#global-batch-balancing) | Count load over many micro-batches, not one | [In-sequence expert entropy](GLOSSARY.md#in-sequence-expert-entropy); [MaxVio](GLOSSARY.md#maxvio); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token) | README "Global-batch balancing (#8)"; arms `bal-gb-w8`, `bal-gb-w64`; #8, PR #44 | tested, inconclusive: `results/full/run_bal-gb-w64.json` `final_val` = 4.6459 | Lets single sequences specialise while the batch stays balanced; the loss effect is inside the noise |
| [Shared expert](GLOSSARY.md#shared-expert) | An always-on expert next to the routed ones | [Validation loss](GLOSSARY.md#validation-loss-nats-per-token); [MaxVio](GLOSSARY.md#maxvio); [Shared-to-routed norm ratio](GLOSSARY.md#shared-to-routed-norm-ratio) | README "Shared experts (#18)"; README "Seed wave: five seeds for the pre-registered comparisons"; arms `shared-rs1`, `shared-rs2.5`; #18, PR #46 | tested, inconclusive with 2 seeds and with 5 (pre-registered): `results/full/run_shared-rs1.json` `final_val` = 4.6334; `docs/phase2.json` `seedwave.comparisons.3.mean_delta` = -0.033 (Welch 95% interval [-0.072, +0.005] against `bal-bias-seq`) | Carries the common part so routed experts can specialise; how much of the output it carries is the open question. The norm ratio was logged once (#23) on an arm without a shared expert, so it has not been measured for one |
| [Dense-first layers](GLOSSARY.md#dense-first-layers) | The first layer or layers are ordinary dense FFNs | [Validation loss](GLOSSARY.md#validation-loss-nats-per-token); [MaxVio](GLOSSARY.md#maxvio); [Tokens per second](GLOSSARY.md#tokens-per-second) | README "Dense-first layers (#19)"; arms `df-1`, `df-3`, `df-alt`; #19, PR #46 | tested, inconclusive with 2 seeds and wins with 5 for the first layer: `results/full/run_df-1.json` `final_val` = 4.5791 | Tests whether the first layer needs routing; with 5 seeds a dense first layer lowers the loss (Δval -0.088, interval [-0.125, -0.051]), and the README records that the first MoE layer is not the worst-balanced one in these runs |
| [Fine-grained experts](GLOSSARY.md#fine-grained-experts) | Cut the same FFN width into more, smaller experts | [Validation loss](GLOSSARY.md#validation-loss-nats-per-token); [Tokens per second](GLOSSARY.md#tokens-per-second); [Padding factor](GLOSSARY.md#padding-factor) | README "Expert granularity (#17)"; arms `gran-8x1024`, `gran-256x32`; #17, PR #46 | tested, top-1 loses and the rest are inconclusive: `results/full/run_gran-256x32.json` `final_val` = 4.7475 | More, smaller experts give the router more combinations at equal compute; the throughput cost grows with the expert count |
| [Copy upcycling](GLOSSARY.md#copy-upcycling) | Eight full copies of the dense FFN, top-1, renormalised | [The seam and the jump](GLOSSARY.md#the-seam-and-the-jump); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token); [Router gradient norm](GLOSSARY.md#router-gradient-norm) | README "2 · The seam: every conversion keeps training"; arms `up-copy`, `up-copy-switch` | tested: `results/full/run_up-copy.json` `final_val` = 4.1404 | Exact at the seam, but renormalised top-1 gives the router almost no gradient |
| [Slice upcycling](GLOSSARY.md#slice-upcycling) | Cut the dense FFN into slices and clone each slice into experts | [The seam and the jump](GLOSSARY.md#the-seam-and-the-jump); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token) | README "2 · The seam: every conversion keeps training"; arms `up-slice`, `up-slice-noscale` | tested: `results/full/run_up-slice.json` `final_val` = 4.0913; `results/full/run_up-slice-noscale.json` `final_val` = 4.0439 | Exact at the seam only with the routed scale of 8; without it the seam jumps by 4.04 and then heals |
| [Partition upcycling](GLOSSARY.md#partition-upcycling) | Each expert gets a random subset of the dense neurons | [The seam and the jump](GLOSSARY.md#the-seam-and-the-jump); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token) | README "2 · The seam: every conversion keeps training"; arm `up-partition` | tested: `results/full/run_up-partition.json` `final_val` = 4.0499 | Breaks the function at the seam (+0.39) but makes the experts different from the start |
| [Drop-upcycling](GLOSSARY.md#drop-upcycling) | Slice, then redraw half of every expert | [The seam and the jump](GLOSSARY.md#the-seam-and-the-jump); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token) | README "2 · The seam: every conversion keeps training"; arm `up-drop` | tested: `results/full/run_up-drop.json` `final_val` = 4.0681 | Pays a large seam jump to break the symmetry between clones |
| [Shared upcycling](GLOSSARY.md#shared-upcycling) | A random half becomes a shared expert, the rest routed experts | [The seam and the jump](GLOSSARY.md#the-seam-and-the-jump); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token) | README "2 · The seam: every conversion keeps training"; arm `up-shared` | tested: `results/full/run_up-shared.json` `final_val` = 4.0365 | The best conversion: ties continued dense training at 2x the budget |
| [Growth](GLOSSARY.md#growth) | Clone 16 experts into 64 and keep training | [Distinct families per token](GLOSSARY.md#distinct-families-per-token); [The seam and the jump](GLOSSARY.md#the-seam-and-the-jump); [Dead experts](GLOSSARY.md#dead-experts) | README "4 · Growing: 16 experts into 64, and the clone families"; arms `grow-clone`, `grow-clone-k32`, `grow-noise` | tested: `results/full/ana_families.json` `grow-clone.families_per_token.0` = 2.01 | With four clones per family, top-8 picks the clones of only 2 families (2.01 measured), which is why the jump is large; top-32 is exact |
| [Muon](GLOSSARY.md#muon) | Orthogonalise each weight matrix's update | [Validation loss](GLOSSARY.md#validation-loss-nats-per-token); [Delta val](GLOSSARY.md#delta-val); [MaxVio](GLOSSARY.md#maxvio); [Dead experts](GLOSSARY.md#dead-experts) | README "Muon against AdamW (#22)"; arms `opt-muon`, `opt-muon-lr1e-3`; #22 | tested, wins: `results/full/run_opt-muon.json` `final_val` = 4.3468 | Beats AdamW at both learning rates (the README quotes the paired differences); MaxVio is higher but not 2x on both seeds |
| [Expert parallelism (EP)](GLOSSARY.md#expert-parallelism-ep) | Shard the experts over GPUs and exchange tokens with an all-to-all | [Tokens per second](GLOSSARY.md#tokens-per-second); [All-to-all](GLOSSARY.md#all-to-all); [Step-time breakdown](GLOSSARY.md#step-time-breakdown) | README "Real expert parallelism: measured vs simulated"; `results/ep/bench_h100x8.json`; #24, #25, PR #43, PR #47 | tested, loses for a model that fits on one GPU: `docs/phase2.json` `ep.dp_vs_ep8_even.tier0.pct` = -32.8 | Needed only when the experts do not fit on one GPU; for the small shape EP=8 is 32.8% slower per GPU than EP=1 because of the all-to-all |
| [Expert placement](GLOSSARY.md#expert-placement) | Which GPU holds which expert: in order, greedy by load, or with replicas | [Max over mean load and imbalance excess](GLOSSARY.md#max-over-mean-load-and-imbalance-excess); [GPUs per token](GLOSSARY.md#gpus-per-token) | README "Placement and serving studies (#26, #27)"; `results/studies/`; #26, PR #43 | tested, wins on same-domain traffic: `docs/phase2.json` `studies.placement.bal-bias.8.greedy.same_mean` = 1.059 | Greedy placement fitted on traffic removes most of the imbalance (in order 1.180 on the same checkpoint); under a domain shift the cut shrinks |
| [Simulated per-rank load (rank MaxVio)](GLOSSARY.md#simulated-per-rank-load-rank-maxvio) | The same placement idea logged during training from the expert counts | [Simulated per-rank load (rank MaxVio)](GLOSSARY.md#simulated-per-rank-load-rank-maxvio); [Fan-out (distinct units per token)](GLOSSARY.md#fan-out-distinct-units-per-token) | `moelab/metrics.py`; `docs/learn/monitoring-metrics.md`; README "Monitoring metrics (#23): the first monitored run"; arm `mon-ref`; #23, PR #83 | tested in one run, descriptive only (no verdict): `results/full/ana_mon_ref.json` `final_row.mon_rank_maxvio` = 0.033 (8 simulated ranks, last row, layer mean); the node fan-out is not run yet | Shows during a run whether a placement would be balanced, without a multi-GPU job |
| [Expert pruning (REAP-style score, frequency, random)](GLOSSARY.md#expert-pruning-reap-style-score-frequency-random) | Remove experts by a score and measure the loss | [Validation loss](GLOSSARY.md#validation-loss-nats-per-token) | README "5 · Inside the experts"; `results/full/ana_model_up-shared.json` | tested: `results/full/ana_model_up-shared.json` `prune.reap.2` = 4.0411 | Half the experts removed costs +0.022 on the upcycled model (4.0411 against 4.0195 unpruned) and far more from scratch |
| [Deletion tuning](GLOSSARY.md#deletion-tuning) | Train a mask that deletes weights to fit a new domain | [Validation loss](GLOSSARY.md#validation-loss-nats-per-token) | README "Deletion tuning on an MoE (#13)"; `results/deletion/v2/`; #13 | tested, inconclusive (one seed per arm): `docs/phase2.json` `deletion.arms.dt_e32.dtarget` = -0.699 | Lowers the loss on the new text by 0.699 and raises it off-domain by 0.204; one seed, so no ranking |
| [Expert quantisation (int8, int4, MXFP4)](GLOSSARY.md#expert-quantisation-int8-int4-mxfp4) | Fake-quantise the expert weights and measure the loss change | [Validation loss](GLOSSARY.md#validation-loss-nats-per-token) | README "Placement and serving studies (#26, #27)"; `results/studies/`; #27, PR #43 | tested, inconclusive: `docs/phase2.json` `studies.quant_summary.lowbit_max` = 0.0054 | int8 changes the loss by at most 0.0000 and the 4-bit formats by at most 0.0054 |
| [FP8 e4m3 and block scales](GLOSSARY.md#fp8-e4m3-and-block-scales) | Run the expert matmuls in 8-bit or 4-bit floating point | [Validation loss](GLOSSARY.md#validation-loss-nats-per-token); [Tokens per second](GLOSSARY.md#tokens-per-second) | `docs/learn/fp8-fp4-experts.md`; #29 | not done: no code and no result (#29) | Would cut the memory and bandwidth of the expert matmuls; only the weight fake-quantisation above was measured |
| [Expert-choice routing](GLOSSARY.md#expert-choice-routing) | Each expert picks its top-c tokens, so load is even by construction | [MaxVio](GLOSSARY.md#maxvio); [Dead experts](GLOSSARY.md#dead-experts); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token); [Tokens per second](GLOSSARY.md#tokens-per-second) | README "Expert-choice routing (#11)"; arms `ec-cf1`, `ec-cf2`, `ec-ctl-k8`, `ec-ctl-k16`; #11, PR #79 | tested, inconclusive on loss against the matched raw-gate controls (the gate convention alone loses; balance is perfect by construction; the train-evaluation measurement was not run): `docs/phase2.json` `expert_choice.pairs.cf1_vs_k8.dval.0` = -0.032 | Removes the need for a balance loss; measured: the selection effect is inconclusive at both capacity factors (lower on both seeds, both under 0.09), and the raw-gate convention it needs costs loss against renormalised gates |
| [ReMoE (ReLU routing)](GLOSSARY.md#remoe-relu-routing) | ReLU gates, with sparsity steered by an adaptive L1 term | [MaxVio](GLOSSARY.md#maxvio); [Dead experts](GLOSSARY.md#dead-experts); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token) | README "ReMoE: ReLU routing (#15)"; arms `rt-relu`, `rt-relu-s1`; #15, PR #80 | tested, inconclusive on loss (both gaps under 0.09, and the sparsity target was also missed on seed 0) and much less even load than sign bias: `docs/phase2.json` `remoe.vs.bias.dval.0` = 0.085 | Makes the expert choice smooth and per-token while staying causal; in these runs the controller overshot the target, its coefficient reached the floor and whole layers closed |
| [Soft MoE](GLOSSARY.md#soft-moe) | Every expert slot averages all tokens, every token averages all slots | [Validation loss](GLOSSARY.md#validation-loss-nats-per-token) | `moelab/softmoe.py`; `tests/unit/test_soft_moe.py`; README "Implemented, not run yet (needs GPU time)"; #15, PR #80 | implemented, not run yet (reference code and leakage tests only, no training arm) | Smooth and balanced by construction, but it leaks the future in a causal language model, which the tests demonstrate |
| [Mixture-of-Depths (MoD)](GLOSSARY.md#mixture-of-depths-mod) | Only the top fraction of tokens go through a block | [Validation loss](GLOSSARY.md#validation-loss-nats-per-token); [Tokens per second](GLOSSARY.md#tokens-per-second) | README "Implemented, not run yet (needs GPU time)"; arms `mod-c125`, `mod-moe-c125`, `mod-fm-dense`, `mod-fm-moe`; #14, PR #82 | implemented, not run yet (about \$2.3 to \$2.8) | Saves compute along depth; judged at equal FLOPs against FLOP-matched baselines, with a causal predictor at evaluation |
| [StableMoE router freeze](GLOSSARY.md#stablemoe-router-freeze) | Stop training the router after a set number of tokens | [Routing fluctuation](GLOSSARY.md#routing-fluctuation); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token) | README "Implemented, not run yet (needs GPU time)"; arms `stable-ctl`, `stable-f6m`, `stable-f15m`; #16, PR #81 | implemented, not run yet (about \$2.6 to \$3.1 with `mtp-d1`) | Settles routing so experts can specialise; the fluctuation curve would show whether it settled |
| [Multi-token prediction (MTP)](GLOSSARY.md#multi-token-prediction-mtp) | Extra heads that predict the token after next | [Validation loss](GLOSSARY.md#validation-loss-nats-per-token); [Tokens per second](GLOSSARY.md#tokens-per-second) | README "Implemented, not run yet (needs GPU time)"; arms `mtp-d1`, `mtp-d2`, `mtp-d1-w01`; #16, PR #81 | implemented, not run yet (about \$5.4 to \$6.3 for the wave) | A denser training signal for an extra training cost; only the main loss is compared |
| [Router precision and flip rate](GLOSSARY.md#router-precision-and-flip-rate) | Run the router in bf16 instead of fp32 and count the experts that change | [Router precision and flip rate](GLOSSARY.md#router-precision-and-flip-rate); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token) | README "Placement and serving studies (#26, #27)"; arms `bal-bf16-router`, `rn-bf16`; #27, #21 | tested, inconclusive: `docs/phase2.json` `studies.flips_summary.bf16_max` = 0.091; `results/full/run_bal-bf16-router.json` `final_val` = 4.6248 | Up to 9.1% of tokens change an expert with a bf16 router but the loss moves by at most 0.00019; the training-time probe ran once (`mon-ref`, #23: 2.05% of tokens changed an expert at its last evaluation, `results/full/ana_mon_ref.json` `probe_final.flip_token_mean`), and `rn-bf16` is not run yet |
| [Router soft-cap](GLOSSARY.md#router-soft-cap) | Squash the router logits with a tanh | [Validation loss](GLOSSARY.md#validation-loss-nats-per-token); [Router entropy](GLOSSARY.md#router-entropy) | README "Implemented, not run yet (needs GPU time)"; arm `rn-softcap-3`; #21, PR #77 | implemented, not run yet (about \$5.4 to \$5.5 for the 16-run wave) | Keeps the softmax from saturating; with a cap of 3 it may come out as a null |
| [Router input and logit normalisation](GLOSSARY.md#router-input-and-logit-normalisation) | Rescale what the router sees, or standardise its logits | [Validation loss](GLOSSARY.md#validation-loss-nats-per-token); [Router entropy](GLOSSARY.md#router-entropy) | README "Implemented, not run yet (needs GPU time)"; arms `rn-innorm`, `rn-lognorm`; #21, PR #77 | implemented, not run yet (about \$5.4 to \$5.5 for the 16-run wave) | Makes the router insensitive to the scale of x or fixes a flat gate |
| [Raw vs renormalised gates](GLOSSARY.md#raw-vs-renormalised-gates) | Use the kept scores as they are, or divide them to sum to 1 | [Validation loss](GLOSSARY.md#validation-loss-nats-per-token); [Router gradient norm](GLOSSARY.md#router-gradient-norm) | README "Expert-choice routing (#11)"; arms `rn-nonorm`, `ec-ctl-k8`; #21, #11, PR #77 | tested, raw gates lose to renormalised gates (the `ec-ctl-k8` pair; the `rn-nonorm` arm has not run): `docs/phase2.json` `expert_choice.pairs.gate_k8_vs_aux.dval.0` = 0.230 | Sets the size of the layer's output and, for top-1, whether the router receives gradient; the older top-1 pair `up-copy` and `up-copy-switch` in the seam table already compared them |
| [Capacity factor and dropped tokens](GLOSSARY.md#capacity-factor-and-dropped-tokens) | A cap on tokens per expert; the rest are dropped | [Capacity factor and dropped tokens](GLOSSARY.md#capacity-factor-and-dropped-tokens); [Intended demand over capacity](GLOSSARY.md#intended-demand-over-capacity); [Tokens per second](GLOSSARY.md#tokens-per-second) | README "3 · Balance: collapse, and what stops it"; arms `bal-cf1`, `bal-cf125`; #28 | tested: `docs/phase2.json` `facts.capacity.bal-cf1.last9` = 0.046 | Fixed shapes run faster, at 4.6% of assignments dropped for cf 1.0 (mean of the last 10% of training); the intended demand (not run yet) would show a tight cap |
| [Dispatch backends](GLOSSARY.md#dispatch-backends) | How tokens are grouped for the experts: loop, padded bmm, grouped GEMM | [Tokens per second](GLOSSARY.md#tokens-per-second); [Padding factor](GLOSSARY.md#padding-factor) | README "Dispatch backends and capacity factor (#28)"; `results/dispatch/run1.jsonl`; #28 | tested, wins: `docs/phase2.json` `dispatch.loop_over_bmm.64` = 3.47 | Padded bmm is 3.47x faster than the per-expert loop at 64 experts on balanced routing |
| [k at serving](GLOSSARY.md#k-at-serving) | Run a model trained with top-k using a different k' at inference | [Validation loss](GLOSSARY.md#validation-loss-nats-per-token) | README "Placement and serving studies (#26, #27)"; `results/full/ana_model_moe-scratch.json`; #27 | tested: `docs/phase2.json` `studies.k_summary.6.max` = 0.028; `docs/phase2.json` `facts.more_experts_at_serving.k24.max` = 0.087 | Fewer experts is cheap down to 6 of 8 (at most +0.028) and costly below; more experts than trained raises the loss (up to +0.087 at k' = 24) |
| [Super experts](GLOSSARY.md#super-experts) | A few experts whose activations are far larger than the rest | [Expert output-norm ratios](GLOSSARY.md#expert-output-norm-ratios); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token) | README "5 · Inside the experts"; `results/full/ana_model_moe-scratch.json` | tested: `results/full/ana_model_moe-scratch.json` `super.maxabs.0` = 2464 | Masking the top three by activation costs 8x what masking three random experts does; the output-norm ratio logged during training was measured once (`mon-ref`, #23: max/median 4.598 in its worst layer at the end); whether it flags a super expert is not tested |
| [Public-model evaluation](GLOSSARY.md#public-model-evaluation) | Run these analyses on released MoE models | [Max over mean load and imbalance excess](GLOSSARY.md#max-over-mean-load-and-imbalance-excess); [Near-dead experts](GLOSSARY.md#near-dead-experts); [Validation loss](GLOSSARY.md#validation-loss-nats-per-token) | README "Public models (#30)"; `results/public/olmoe/`; #30 | tested (two models); not run yet for Qwen1.5-MoE and DeepSeek-V2-Lite, which are registered with a CPU rehearsal only (#75): `docs/phase2.json` `public.olmoe.ep.inorder.mean` = 1.177 | Checks whether what holds at 20M active parameters holds at scale; the placement cut is 4.24x on the released model |
| [Forced-even control](GLOSSARY.md#forced-even-control) | Route on random logits so load is even in expectation | [Tokens per second](GLOSSARY.md#tokens-per-second); [MaxVio noise floor](GLOSSARY.md#maxvio-noise-floor); [Uniform reference (forced-uniform comparison)](GLOSSARY.md#uniform-reference-forced-uniform-comparison) | README "Balancer shootout (#20)"; arms `sh-forced-even`, `mon-forced-even`; #20, #23 | tested for the speed ceiling: `results/full/run_sh-forced-even.json` `tok_per_s` = 189653; the monitored `mon-forced-even` is not run yet (the monitored run `mon-ref` has a forced-uniform probe: micro-batch MaxVio 0.097 against 0.564 for its learned router at the last evaluation) | A throughput ceiling and the yardstick for what random routing reads on every metric |
| [MaxVio scopes (micro-batch and per-sequence)](GLOSSARY.md#maxvio-scopes-micro-batch-and-per-sequence) | MaxVio over one forward call and over each sequence | [MaxVio scopes (micro-batch and per-sequence)](GLOSSARY.md#maxvio-scopes-micro-batch-and-per-sequence); [MaxVio noise floor](GLOSSARY.md#maxvio-noise-floor) | `docs/learn/monitoring-metrics.md`; README "Monitoring metrics (#23): the first monitored run"; arm `mon-ref`; #23, PR #83 | tested in one run, descriptive only (no verdict): `results/full/ana_mon_ref.json` `final_row.mon_mv_mb_mean` = 0.289 (micro-batch MaxVio, last row, layer mean; per-sequence mean 1.152) | Tells a batch that is balanced from sequences that each use few experts, read against the sampling floor |
| [Non-finite gradient guard](GLOSSARY.md#non-finite-gradient-guard) | Zero or skip a step whose gradient is nan or inf | [Non-finite gradient guard](GLOSSARY.md#non-finite-gradient-guard); [Parameter norm and zero-gradient fraction](GLOSSARY.md#parameter-norm-and-zero-gradient-fraction) | `moelab/train.py`; `docs/learn/monitoring-metrics.md`; #23, PR #83 | implemented, not run yet (no run in `results/full` diverged) | Stops one bad step from poisoning a long run and counts how often it fired; `skip` costs one host read per step |

</details>
