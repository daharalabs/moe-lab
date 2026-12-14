# Glossary of terms, metrics and benchmarks

Every technical term, metric and benchmark used in the results and guides of moe-lab, in plain English, with how it is calculated **in this repository**, a small worked example, how to read it and where it is used. 141 entries. Each formula was checked against the code it cites, and each worked example is recomputed by `tests/unit/test_glossary.py` (a CI check) from the functions named in the entry's **Code** field. This page is also on the [companion site](https://sourav-dhar.github.io/moe-lab/#glossary), where it has a search box. The [concept map](CONCEPT_MAP.md) connects each technique here to the metrics that judge it and to where it was used.

**Reading an entry.** Eight fixed parts: *In plain English* (one or two sentences, no unexplained jargon); *How it is calculated* (the formula or procedure as implemented here); *Worked example* (computed with Python); *What it tells you* (and what healthy or unhealthy looks like); *Where we use it* (README section, arm names, result files, issue numbers); *Pitfalls*; *Code* (file and function; "none" if the item is planned or not implemented); *Further reading* (arXiv ids from [`papers/moe/INDEX.md`](../papers/moe/INDEX.md), the handbook section, or a repo page). Items that are planned or not run are labelled as such. "README section N" means the heading with that number in [`README.md`](../README.md).

**Conventions.** Losses are in nats per token (natural log) on held-out text. "Seed 0 / seed 1" are the two seeds of every Part II arm. Costs are in USD, written as "USD" to keep this file free of math markup. The loss and its noise are explained in [Validation loss](#validation-loss-nats-per-token), [Seed noise](#seed-noise) and [Pass rule](#pass-rule); read those three first if the numbers in the README are new to you.

## Metrics cheat-sheet

| Metric | One-line meaning | Better | Where reported |
|---|---|---|---|
| [Validation loss](#validation-loss-nats-per-token) | Average next-token cross-entropy on held-out text, natural log | lower | every README table; `final_val` in `results/full/run_*.json` |
| [Perplexity](#perplexity) | e to the power of the loss: effective number of equally likely tokens | lower | public-model table |
| [Δval](#delta-val) | Arm loss minus baseline loss of the same seed | negative | Part II tables, scoreboard |
| [Pass-rule verdict](#pass-rule) | Counts only if the absolute Δval exceeds 0.09 and both seeds agree in sign | wins: both below -0.09 | scoreboard |
| [Seed noise (SD)](#seed-noise) | Run-to-run SD of the loss from the seed alone (0.029 at 30M tokens) | smaller | "Why so many results are inconclusive" |
| [Seeds needed](#seeds-needed-formula) | 2 (2.8 SD / gap)^2 seeds per arm to resolve a true gap | fewer | seeds-needed table |
| [MaxVio](#maxvio) | (max load - mean load) / mean load, per layer | lower (0 = even) | logs, section 3, Part II |
| [Dead experts](#dead-experts) | Experts that received no token in the window | lower (0) | section 3, Part II |
| [Near-dead experts](#near-dead-experts) | Experts under 10% of the mean load | lower | public models |
| [Router entropy (and / ln E)](#router-entropy) | Spread of the router scores; max ln E | context | section 3, public models |
| [In-sequence entropy](#in-sequence-expert-entropy) | Evenness of expert use inside one sequence, divided by ln E | higher = more uniform use | section 3, global-batch study |
| [First-choice repeat](#first-choice-repeat-rate) | Share of neighbouring tokens with the same first expert | compare with chance | section 5, public models |
| [Dropped share](#capacity-factor-and-dropped-tokens) | Assignments over capacity / all assignments | lower | section 3, dispatch study |
| [Flip rate](#router-precision-and-flip-rate) | Share of tokens whose expert set changes between two settings | lower | serving study |
| [Router gradient norm](#router-gradient-norm) | Size of the language-loss gradient reaching the router | not tiny | `rgnorm` in the logs |
| [Tokens/s](#tokens-per-second) | Training speed after warm-up steps | higher | README tables, `tok_per_s` |
| [Peak GiB](#peak-gib) | Most GPU memory allocated during the run | lower | `peak_mem_bytes` |
| [All-to-all share](#all-to-all) | Share of the step spent in the token exchange; bytes per sequence | lower | EP benchmark |
| [Max/mean GPU load](#max-over-mean-load-and-imbalance-excess) | Busiest GPU load over the average GPU load (1.0 = perfect) | lower (1.0) | section 6, placement studies |
| [GPUs per token](#gpus-per-token) | Distinct GPUs holding one token's experts | lower | group-limited study |
| [Padding factor](#padding-factor) | Rows the padded multiply processes / real rows | lower (1.0) | dispatch study |
| [Token-class / topic MI](#mutual-information-token-class-and-topic) | Information between a token label and its expert, divided by label entropy | higher = more specific | section 5 |
| [Pruning delta loss](#expert-pruning-reap-style-score-frequency-random) | Loss increase after removing a share of experts per layer | lower | section 5, public models |
| [Jump at the seam](#the-seam-and-the-jump) | Loss right after conversion minus the dense loss | smaller | section 2 |
| [Cost (USD)](#modal-and-cost-accounting) | Wall seconds / 3600 x price per GPU hour | lower | `cost_usd`, "What it cost" |
| [FLOPs per token](#flops-per-token) | Training operations per token (6 x active weights + attention) | lower for the same loss | section 1 |
| [MaxVio at two scopes](#maxvio-scopes-micro-batch-and-per-sequence) | MaxVio over one forward call and over each sequence (mean, p95, max); measured once (`mon-ref`) | lower, near its noise floor | `mon_mv_*` (monitor=True) |
| [MaxVio noise floor](#maxvio-noise-floor) | MaxVio that random routing reaches by sampling alone | context for MaxVio | `metrics.maxvio_noise_floor` |
| [Selected-weight statistics](#selected-weight-statistics) | Concentration of the k gate weights: max q, entropy, Max1/Max2, RMS; measured once (`mon-ref`) | between uniform and one-expert | `mon_q_*` (monitor=True) |
| [Top-k mass](#top-k-mass) | Router probability held by the chosen k experts (k/E = uniform); measured once (`mon-ref`) | high = confident router | `mon_topk_mass` (monitor=True) |
| [Zero-gradient fraction](#parameter-norm-and-zero-gradient-fraction) | Share of gradient entries that are exactly 0, also expert-only; measured once (`mon-ref`) | low (dead experts raise it) | `mon_grad_zero` (monitor=True) |
| [Shared-to-routed norm ratio](#shared-to-routed-norm-ratio) | Norm of the shared expert's output over the routed output; not run yet | stable, not extreme | `mon_shared_ratio` (monitor=True) |
| [Expert output-norm ratios](#expert-output-norm-ratios) | Largest and smallest mean expert output norm over the median; measured once (`mon-ref`) | both near 1 | `mon_en_max_med`, `mon_en_min_med` |
| [Rank MaxVio](#simulated-per-rank-load-rank-maxvio) | MaxVio of simulated per-GPU load during training; measured once (`mon-ref`) | lower (0 = even) | `mon_rank_maxvio` (monitor=True) |
| [Fan-out](#fan-out-distinct-units-per-token) | Distinct GPUs or nodes a token's experts land on; measured once (`mon-ref`) | lower | `mon_fan_rank_mean` (monitor=True) |
| [Routing fluctuation](#routing-fluctuation) | Share of tokens whose experts changed between two probes; not run yet | falls after a freeze | `evals.churn` (track_churn) |
| [Intended demand over capacity](#intended-demand-over-capacity) | Busiest expert's demand over its cap, before drops; not run yet | at most 1 | `mon_cap_demand` (monitor=True) |

## Index by where it is used

Each row is a README heading; the terms listed are the ones that heading uses or depends on. Every term is listed at least once.

| README section | Terms |
|---|---|
| At a glance | [Dense vs sparse](#dense-vs-sparse), [Active vs total parameters](#active-vs-total-parameters), [Non-embedding parameters](#non-embedding-parameters), [Upcycling](#upcycling), [Exactness at the seam](#exactness-at-the-seam), [Validation loss (nats per token)](#validation-loss-nats-per-token) |
| Setup | [RoPE (rotary position embedding)](#rope-rotary-position-embedding), [RMSNorm](#rmsnorm), [FineWeb-Edu and the GPT-2 BPE tokenizer](#fineweb-edu-and-the-gpt-2-bpe-tokenizer), [MoE layer](#moe-layer), [SwiGLU](#swiglu), [Router (gate)](#router-gate), [Softmax vs sigmoid scoring](#softmax-vs-sigmoid-scoring), [Normalised top-k and routed scaling factor](#normalised-top-k-and-routed-scaling-factor), [Aux-loss-free bias balancing](#aux-loss-free-bias-balancing), [Dropless](#dropless), [Token clock](#token-clock), [Warmup-stable-decay schedule](#warmup-stable-decay-schedule), [AdamW](#adamw), [Mixed precision (bf16 autocast)](#mixed-precision-bf16-autocast), [Training tokens](#training-tokens), [GPU model (H100 and H200)](#gpu-model-h100-and-h200) |
| 1 · The dense model, and the arithmetic | [B200](#b200), [FLOPs per token](#flops-per-token), [Training state](#training-state), [Dispatch backends](#dispatch-backends), [Tokens per second](#tokens-per-second), [All-to-all](#all-to-all), [Top-k](#top-k), [Expert](#expert), [Fine-grained experts](#fine-grained-experts), [Shared expert](#shared-expert) |
| 2 · The seam: every conversion keeps training | [Copy upcycling](#copy-upcycling), [Slice upcycling](#slice-upcycling), [Partition upcycling](#partition-upcycling), [Drop-upcycling](#drop-upcycling), [Shared upcycling](#shared-upcycling), [The seam and the jump](#the-seam-and-the-jump), [Clone families](#clone-families), [Router gradient norm](#router-gradient-norm), [Dense control](#dense-control), [Seed](#seed), [Paired vs unpaired comparison](#paired-vs-unpaired-comparison) |
| 3 · Balance: collapse, and what stops it | [Expert load](#expert-load), [MaxVio](#maxvio), [Dead experts](#dead-experts), [Router entropy](#router-entropy), [Collapse (routing collapse)](#collapse-routing-collapse), [Load balancing](#load-balancing), [Auxiliary loss (Switch)](#auxiliary-loss-switch), [Sequence-level balance loss](#sequence-level-balance-loss), [z-loss](#z-loss), [Global-batch balancing](#global-batch-balancing), [In-sequence expert entropy](#in-sequence-expert-entropy), [Capacity factor and dropped tokens](#capacity-factor-and-dropped-tokens), [Router precision and flip rate](#router-precision-and-flip-rate), [Seed noise](#seed-noise) |
| 4 · Growing: 16 experts into 64, and the clone families | [Growth](#growth), [Distinct families per token](#distinct-families-per-token), [Probabilistic selection](#probabilistic-selection) |
| 5 · Inside the experts | [Specialisation](#specialisation), [Mutual information (token class and topic)](#mutual-information-token-class-and-topic), [First-choice repeat rate](#first-choice-repeat-rate), [Super experts](#super-experts), [Expert pruning (REAP-style score, frequency, random)](#expert-pruning-reap-style-score-frequency-random), [Routing settling](#routing-settling) |
| 6 · Placing the experts: expert parallelism with real routing | [Expert placement](#expert-placement), [Max over mean load and imbalance excess](#max-over-mean-load-and-imbalance-excess), [GPUs per token](#gpus-per-token) |
| Part II · Phase-2 studies | [Mechanism metric 2x rule](#mechanism-metric-2x-rule), [Delta val](#delta-val), [Scoreboard verdicts for non-loss studies](#scoreboard-verdicts-for-non-loss-studies), [Arm](#arm), [Calibration set and held-out set](#calibration-set-and-held-out-set), [Pass rule](#pass-rule), [Seed](#seed), [MaxVio](#maxvio), [Dead experts](#dead-experts), [Claims checker](#claims-checker), [Results immutability](#results-immutability) |
| Scoreboard | [Pass rule](#pass-rule), [Inconclusive](#inconclusive) |
| Why so many results are inconclusive | [Power](#power), [Seeds-needed formula](#seeds-needed-formula), [Welch 95 percent interval](#welch-95-percent-interval), [Pre-registered equivalence margin](#pre-registered-equivalence-margin), [Pre-registered seed wave](#pre-registered-seed-wave) |
| Global-batch balancing (#8) | [Global-batch balancing](#global-batch-balancing), [In-sequence expert entropy](#in-sequence-expert-entropy), [Mutual information (token class and topic)](#mutual-information-token-class-and-topic) |
| Group-limited routing (#9) | [Group-limited routing and GPUs per token](#group-limited-routing-and-gpus-per-token) |
| Hash routing (#10) | [Hash routing](#hash-routing), [Mutual information (token class and topic)](#mutual-information-token-class-and-topic) |
| Expert granularity (#17) | [Recompute (activation checkpointing)](#recompute-activation-checkpointing), [Chunked LM head](#chunked-lm-head), [Fine-grained experts](#fine-grained-experts), [GPU model (H100 and H200)](#gpu-model-h100-and-h200) |
| Shared experts (#18) | [Shared expert](#shared-expert) |
| Dense-first layers (#19) | [Dense-first layers](#dense-first-layers) |
| Real expert parallelism: measured vs simulated | [Expert parallelism (EP)](#expert-parallelism-ep), [Data parallel (DP)](#data-parallel-dp), [EP size](#ep-size), [Overlap (all-to-all and compute)](#overlap-all-to-all-and-compute), [Step-time breakdown](#step-time-breakdown), [Peak GiB](#peak-gib), [All-to-all](#all-to-all), [Collapse (routing collapse)](#collapse-routing-collapse) |
| Placement and serving studies (#26, #27) | [k at serving](#k-at-serving), [Expert quantisation (int8, int4, MXFP4)](#expert-quantisation-int8-int4-mxfp4), [Routing replay](#routing-replay), [Router precision and flip rate](#router-precision-and-flip-rate), [Calibration set and held-out set](#calibration-set-and-held-out-set) |
| Balancer shootout (#20) | [Quantile balancing (lagged vs oracle)](#quantile-balancing-lagged-vs-oracle), [Forced-even control](#forced-even-control), [Aux-loss-free bias balancing](#aux-loss-free-bias-balancing), [z-loss](#z-loss), [Auxiliary loss (Switch)](#auxiliary-loss-switch) |
| Muon against AdamW (#22) | [Muon](#muon), [Newton-Schulz iteration](#newton-schulz-iteration), [Gradient clipping](#gradient-clipping), [Dead experts](#dead-experts), [AdamW](#adamw) |
| Dispatch backends and capacity factor (#28) | [Padding factor](#padding-factor), [Dispatch backends](#dispatch-backends), [Capacity factor and dropped tokens](#capacity-factor-and-dropped-tokens), [Dropless](#dropless), [Recompute (activation checkpointing)](#recompute-activation-checkpointing) |
| Public models (#30) | [Public-model evaluation](#public-model-evaluation), [Near-dead experts](#near-dead-experts), [Perplexity](#perplexity), [FP8 e4m3 and block scales](#fp8-e4m3-and-block-scales), [Router entropy](#router-entropy), [First-choice repeat rate](#first-choice-repeat-rate), [Expert pruning (REAP-style score, frequency, random)](#expert-pruning-reap-style-score-frequency-random), [Expert placement](#expert-placement), [Calibration set and held-out set](#calibration-set-and-held-out-set) |
| Sinkhorn routing (#12) | [Sinkhorn routing](#sinkhorn-routing), [MaxVio](#maxvio) |
| Deletion tuning on an MoE (#13) | [Deletion tuning](#deletion-tuning), [Wanda score](#wanda-score), [Eta (deletion fraction)](#eta-deletion-fraction), [One-shot vs trained](#one-shot-vs-trained), [Full fine-tuning](#full-fine-tuning), [Jaccard overlap](#jaccard-overlap), [Spearman correlation](#spearman-correlation) |
| Technique guide | [Expert-choice routing](#expert-choice-routing) |
| Monitoring metrics (#23): the first monitored run | [MaxVio scopes (micro-batch and per-sequence)](#maxvio-scopes-micro-batch-and-per-sequence), [MaxVio noise floor](#maxvio-noise-floor), [Selected-weight statistics](#selected-weight-statistics), [Top-k mass](#top-k-mass), [Parameter norm and zero-gradient fraction](#parameter-norm-and-zero-gradient-fraction), [Per-layer auxiliary loss](#per-layer-auxiliary-loss), [Expert output-norm ratios](#expert-output-norm-ratios), [Simulated per-rank load (rank MaxVio)](#simulated-per-rank-load-rank-maxvio), [Fan-out (distinct units per token)](#fan-out-distinct-units-per-token), [Uniform reference (forced-uniform comparison)](#uniform-reference-forced-uniform-comparison) |
| Expert-choice routing (#11) | [Expert-choice routing](#expert-choice-routing), [Raw vs renormalised gates](#raw-vs-renormalised-gates), [MaxVio](#maxvio), [Dead experts](#dead-experts) |
| ReMoE: ReLU routing (#15) | [ReMoE (ReLU routing)](#remoe-relu-routing), [MaxVio](#maxvio), [Dead experts](#dead-experts) |
| Implemented, not run yet (needs GPU time) | [Soft MoE](#soft-moe), [Mixture-of-Depths (MoD)](#mixture-of-depths-mod), [StableMoE router freeze](#stablemoe-router-freeze), [Routing fluctuation](#routing-fluctuation), [Multi-token prediction (MTP)](#multi-token-prediction-mtp), [Router soft-cap](#router-soft-cap), [Router input and logit normalisation](#router-input-and-logit-normalisation), [Raw vs renormalised gates](#raw-vs-renormalised-gates), [Shared-to-routed norm ratio](#shared-to-routed-norm-ratio), [Non-finite gradient guard](#non-finite-gradient-guard), [Intended demand over capacity](#intended-demand-over-capacity), [Max attention logit and routing trace (not implemented)](#max-attention-logit-and-routing-trace-not-implemented) |
| What it cost | [Modal and cost accounting](#modal-and-cost-accounting) |
| The MoE layer, in brief | [MoE layer](#moe-layer), [Router (gate)](#router-gate), [Top-k](#top-k), [Normalised top-k and routed scaling factor](#normalised-top-k-and-routed-scaling-factor), [Shared expert](#shared-expert), [Auxiliary loss (Switch)](#auxiliary-loss-switch), [z-loss](#z-loss), [Capacity factor and dropped tokens](#capacity-factor-and-dropped-tokens) |
| Reproduce | [Claims checker](#claims-checker), [Results immutability](#results-immutability) |
| Honest limitations | [GPU model (H100 and H200)](#gpu-model-h100-and-h200), [Seed noise](#seed-noise), [Expert quantisation (int8, int4, MXFP4)](#expert-quantisation-int8-int4-mxfp4) |
| What went wrong on the way | [HBM / GPU memory](#hbm--gpu-memory), [Dispatch backends](#dispatch-backends), [Peak GiB](#peak-gib), [Chunked LM head](#chunked-lm-head) |

## 1. The MoE layer and its size

### MoE layer

**In plain English.** A mixture-of-experts (MoE) layer replaces the single feed-forward block of a transformer with many small feed-forward blocks (experts) and a small router that sends each token to only a few of them. The model keeps many more parameters than it uses for any one token.

**How it is calculated.** For a token vector x: router logits = x · Wrouter, scores = softmax or sigmoid of the logits, the k highest scores (plus any selection bias) pick the experts, and the output is y = shared(x) + route_scale · Σ over the chosen experts of wᵢ · Eᵢ(x), where Eᵢ is a SwiGLU network and wᵢ is the gate weight. Tokens are sorted by expert so each expert runs one matrix multiply over its own block of rows.

**Worked example.** One token, 4 experts, k = 2, softmax, logits [2, 1, 0, -1]: scores [0.6439, 0.2369, 0.0871, 0.0321]; experts 0 and 1 are chosen; the output is 0.7311 · E0(x) + 0.2689 · E1(x) (weights renormalised, see [Normalised top-k](#normalised-top-k-and-routed-scaling-factor)).

**What it tells you.** Nothing by itself; it is the object every other term describes. Healthy means every expert receives work, the router is not saturated, and the loss falls at least as fast as a dense layer of the same active size.

**Where we use it.** Every MoE arm in the README: 12 layers, 64 experts of width 128, top-8 (README "Setup" and "The MoE layer, in brief"); `docs/learn/00-what-is-an-moe-layer.md`.

**Pitfalls.** The code is a training layer: dispatch is dropless by default and everything runs on one device unless the expert-parallel path (`moelab/ep.py`) is used.

**Code.** `moelab/moe.py::MoE`, `moelab/moe.py::MoE.route`, `moelab/moe.py::MoE.forward`

**Further reading.** Shazeer et al. 2017 (arXiv 1701.06538); Switch Transformers (2101.03961); DeepSeekMoE (2401.06066).

### Expert

**In plain English.** One of the small feed-forward networks inside an MoE layer. Each expert sees only the tokens the router sends to it.

**How it is calculated.** Every expert is a SwiGLU: E(x) = Wdown · (SiLU(Wgate · x) ⊙ Wup · x). In this repo expert e stores one matrix `w_gu[e]` of shape [width, 2h] (gate and up side by side) and one matrix `w_d[e]` of shape [h, width]; with width 384 and h = 128 that is 3 · 384 · 128 = 147,456 weights per expert.

**Worked example.** 64 experts × 147,456 = 9,437,184 expert weights in one layer, of which 8 experts × 147,456 = 1,179,648 are used by any one token.

**What it tells you.** Expert size (h) and count (E) set how fine-grained the layer is. See [Fine-grained experts](#fine-grained-experts).

**Where we use it.** All MoE arms; the size of an expert changes in the granularity study (README "Expert granularity (#17)").

**Pitfalls.** Experts are not separate models: they share the attention and embeddings, and a single expert is rarely a clean topic specialist (see [Specialisation](#specialisation)).

**Code.** `moelab/moe.py::MoE.experts`, `moelab/moe.py::SwiGLU`

**Further reading.** Shazeer et al. 2017 (1701.06538); HF MoE handbook section 3.4 (experts).

### SwiGLU

**In plain English.** The gated feed-forward block used by modern language models: one projection decides how much of another projection to let through.

**How it is calculated.** SwiGLU(x) = Wdown · (SiLU(Wgate · x) ⊙ (Wup · x)), with SiLU(z) = z · sigmoid(z). Neuron j of the block is (gate row j, up row j, down column j), so any subset of neurons is itself a smaller SwiGLU; this is what makes slicing a dense layer into experts possible.

**Worked example.** Dense width 1,024 with model width 384: 3 · 384 · 1,024 = 1,179,648 weights per layer, the same as a standard 4×-wide GELU MLP (2 · 384 · 1,536 = 1,179,648).

**What it tells you.** It fixes how many weights a "neuron" costs (3 · width), which is what the parameter counts in this glossary are built from.

**Where we use it.** The dense model and every expert (README "Setup").

**Pitfalls.** Gate and up are stored fused (`gate_up.weight` is [2H, C]), so tools that treat them separately must split the matrix first.

**Code.** `moelab/moe.py::SwiGLU`

**Further reading.** The README "Setup" table; Qwen3 (2505.09388) for the expert-width arithmetic the README follows.

### Router (gate)

**In plain English.** The small learned layer that decides which experts each token goes to. It is one matrix with one row per expert.

**How it is calculated.** logits = x · Wrouterᵀ (Wrouter has shape [E, width]); the scores come from softmax or sigmoid of the logits; the top-k experts are chosen from the scores (plus a selection bias, if any). Router weights start near zero (std 0.002, or exactly zero for exact upcycling).

**Worked example.** E = 64, width 384: the router has 64 · 384 = 24,576 weights per layer, 0.26% of the layer's expert weights (24,576 / 9,437,184).

**What it tells you.** A router that is healthy keeps its entropy well above zero, sends work to every expert and still receives gradient from the language loss (see [Router gradient norm](#router-gradient-norm)).

**Where we use it.** Every learned-routing arm; replaced by a fixed table in Hash routing and bypassed (random logits) in the forced-even control.

**Pitfalls.** The router is kept in fp32 by default; running it in bf16 changes which experts some tokens pick (see [Router precision and flip rate](#router-precision-and-flip-rate)). It is trained with AdamW even when the experts use Muon.

**Code.** `moelab/moe.py::MoE.route`

**Further reading.** Switch Transformers (2101.03961); HF MoE handbook section 3.1.

### Top-k

**In plain English.** Each token uses its k best-scoring experts and ignores the rest. In this repo k is usually 8 out of 64.

**How it is calculated.** idx = the k largest entries of (scores + bias) per token. The bias is used only to choose; the gate weights are gathered from the raw scores.

**Worked example.** Scores [0.64, 0.24, 0.09, 0.03], k = 2 → experts [0, 1]. With a selection bias of [-0.6, 0, 0, 0] the choice becomes experts [1, 2], but the weights still come from the raw scores 0.24 and 0.09.

**What it tells you.** k fixes the active compute per token: a larger k costs proportionally more in the experts. Top-1 is a special case with a known problem (see [Normalised top-k](#normalised-top-k-and-routed-scaling-factor)).

**Where we use it.** All arms (k = 8 mostly; k = 1 for `up-copy` and the 8 × 1,024 granularity arm; k = 4 for `up-shared`; k = 32 for `grow-clone-k32`).

**Pitfalls.** "Top-k" in sampling language (top-k tokens of the vocabulary) is a different thing; here it always means experts per token.

**Code.** `moelab/moe.py::MoE.route`

**Further reading.** Shazeer et al. 2017 (1701.06538); Mixtral (2401.04088).

### Softmax vs sigmoid scoring

**In plain English.** Two ways to turn router logits into scores. Softmax makes experts compete (scores add up to 1); sigmoid scores each expert on its own between 0 and 1.

**How it is calculated.** softmax: sᵢ = exp(zᵢ) / Σⱼ exp(zⱼ). sigmoid: sᵢ = 1 / (1 + exp(−zᵢ)). The default in this repo is sigmoid; softmax is used in the arms that reproduce Switch and Qwen3 (for example `bal-aux-1e-3`, `bal-none` softmax).

**Worked example.** Logits [2, 1, 0, −1]: softmax → [0.6439, 0.2369, 0.0871, 0.0321] (sums to 1); sigmoid → [0.8808, 0.7311, 0.5000, 0.2689] (sums to 2.381). Top-2 is experts 0 and 1 in both; after renormalising the weights are [0.7311, 0.2689] (softmax) and [0.5464, 0.4536] (sigmoid).

**What it tells you.** Sigmoid scores suit bias balancing, because nudging one expert's selection bias does not change the others' scores. Softmax couples all experts.

**Where we use it.** README section 3 (balance): "no balancing, softmax" 246 dead experts against sigmoid 112; "bias, softmax scores" row; `docs/learn/01-router-scoring.md`.

**Pitfalls.** For the auxiliary loss, sigmoid scores are first normalised to sum to 1 (see [Auxiliary loss](#auxiliary-loss-switch)). Sigmoid scores with a z-loss collapsed to near zero in one study (README section 3, z-loss).

**Code.** `moelab/moe.py::MoE.route`, `moelab/moe.py::MoE.balance_loss`

**Further reading.** DeepSeek-V3 (2412.19437); Qwen3 (2505.09388); HF MoE handbook section 3.1.

### Normalised top-k and routed scaling factor

**In plain English.** After choosing k experts, their scores are rescaled to add up to 1 ("normalised top-k") and then multiplied by a constant, the routed scaling factor, so the layer's output has a controlled size.

**How it is calculated.** wᵢ = sᵢ / Σ over the chosen of sⱼ (if `norm_topk`), then wᵢ ← wᵢ · route_scale. With `norm_topk` off the raw scores are kept (Switch Transformer for top-1).

**Worked example.** Softmax logits [2, 1, 0, −1], k = 2: weights [0.7311, 0.2689]; with route_scale 8 they become [5.8485, 2.1515]; without normalisation they stay [0.6439, 0.2369].

**What it tells you.** With normalisation and k = 1 the single weight is exactly 1 whatever the router says, so the language loss sends no gradient to the router. The routed scale restores a sliced layer's size: slice conversion needs scale 8, and without it the loss at the seam is 4.04 nats higher.

**Where we use it.** README section 2 (`up-copy` router gradient about 1,000× smaller than `up-copy-switch`, though the two arms also differ in score function, routed scale and balancer, so not attributable to renormalisation alone; `up-slice` against `up-slice-noscale`); `route_scale` and `norm_topk` fields of `MoECfg`.

**Pitfalls.** The scale changes the effective learning rate of the experts (the no-scale arm moves the output 8× less per update), so a comparison across scales also changes training dynamics.

**Code.** `moelab/moe.py::MoE.route`; the zero-gradient claim is tested in `tests/test_moe.py`

**Further reading.** DeepSeek-V3 (2412.19437); Switch Transformers (2101.03961); HF MoE handbook section 3.1.

### Shared expert

**In plain English.** An expert that every token uses, next to the routed ones. It holds common knowledge so the routed experts can specialise.

**How it is calculated.** y = shared(x) + route_scale · Σ wᵢ Eᵢ(x). `d_shared` is its width (0 = none). The share of the output the shared expert carries is 1 / (1 + route_scale) when the routed weights sum to 1.

**Worked example.** route_scale 1 → the shared expert carries 50% of the combined weight; route_scale 2.5 → 1 / 3.5 = 28.6%.

**What it tells you.** Whether common features are better learned once than in every routed expert. In this repo the loss effect was not distinguishable from seed noise.

**Where we use it.** `up-shared` (a shared 512 plus 60 routed, top-4) in README section 2; the `shared-rs1` and `shared-rs2.5` arms (63 routed top-7 plus a shared 128) in README "Shared experts (#18)".

**Pitfalls.** The shared expert adds always-on compute, so the active parameter count rises slightly (40.8M vs 40.6M for `up-shared`).

**Code.** `moelab/moe.py::MoE.forward`, `moelab/arms/sweeps.py::runs`

**Further reading.** DeepSeekMoE (2401.06066); `docs/learn/shared-experts.md`.

### Fine-grained experts

**In plain English.** Cutting the same total feed-forward width into more, smaller experts and choosing more of them per token, instead of a few big experts.

**How it is calculated.** Hold total width E · h and active width k · h fixed, and vary E. The number of different expert sets a token can pick is the binomial coefficient C(E, k).

**Worked example.** 8 experts of 1,024, top-1: C(8, 1) = 8 combinations. 64 experts of 128, top-8: C(64, 8) = 4,426,165,368.

**What it tells you.** More combinations give the router more freedom, but small experts cost more dispatch work. In this repo only the top-1 end was clearly worse.

**Where we use it.** README "Expert granularity (#17)": arms `gran-8x1024` to `gran-256x32`; `docs/learn/expert-granularity.md`.

**Pitfalls.** Tokens per second fall as experts get smaller (245,197 at 8 × 1,024 to 43,675 at 256 × 32), partly from recompute and a different GPU on two arms.

**Code.** `moelab/theory.py::combinations`, `moelab/arms/sweeps.py::runs`

**Further reading.** Scaling laws for fine-grained MoE (2402.07871); DeepSeekMoE (2401.06066).

### Dense vs sparse

**In plain English.** A dense model uses all its parameters for every token. A sparse (MoE) model has more parameters in total but uses only a few experts per token.

**How it is calculated.** Compare active parameters and FLOPs per token (dense: all of them; MoE: attention, embeddings, router and k of E experts per layer) against the total.

**Worked example.** This repo's dense model: 40.56M total and active parameters. The 64 × 128 top-8 MoE: 139.95M total, 40.85M active, so each token touches about 29% of the weights.

**What it tells you.** Whether extra capacity was bought without extra per-token compute. A sparse model can match a bigger dense model's quality at a smaller dense model's cost, but needs more memory and a dispatch step.

**Where we use it.** README section 1 (the arithmetic table) and every dense-against-MoE comparison (`dense-cont`, `dense-full`, `dense-wide`).

**Pitfalls.** "Same compute" is on paper. On one GPU the MoE trained at 72–150k tokens/s against the dense model's 350k (README section 1).

**Code.** `moelab/model.py::GPT.counts`

**Further reading.** Switch Transformers (2101.03961); GLaM (2112.06905).

### Active vs total parameters

**In plain English.** Total parameters are everything stored; active parameters are the ones a single token actually uses. In an MoE the active count is much smaller.

**How it is calculated.** total = embedding + attention + norms + all experts (+ shared) + routers; active = the same with k experts per layer instead of E. Per layer: expert weights 3 · width · h each; router width · E.

**Worked example.** One layer at width 384, h = 128, E = 64, k = 8: experts 9,437,184 total, 1,179,648 active; with the 24,576-weight router, `MoE.n_params` gives total 9,461,760 and active 1,204,224. Whole model: 139,945,344 total, 40,854,912 active. Qwen3-30B-A3B: 30,531,911,680 total, 3,352,821,760 active.

**What it tells you.** Memory scales with total; compute per token scales with active. The ratio total ÷ active shows how sparse the model is.

**Where we use it.** README section 1; the names "30B-A3B" and "21M active" in the README are active counts.

**Pitfalls.** "21M active" in the README excludes the embedding (see [Non-embedding parameters](#non-embedding-parameters)); 40.6M including it. Be sure which one a number uses.

**Code.** `moelab/moe.py::MoE.n_params`, `moelab/model.py::GPT.counts`, `moelab/theory.py::counts`

**Further reading.** Qwen3 technical report (2505.09388); the README "At a glance" and section 1 tables.

### Non-embedding parameters

**In plain English.** The parameters that are not the word-embedding table. The embedding is large for a small model and does little per token, so scaling comparisons usually exclude it.

**How it is calculated.** non-embedding = total − embedding, where the embedding is vocab × width = 50,304 · 384 = 19,316,736 here (shared with the output head, which is tied).

**Worked example.** Dense: 40,560,000 − 19,316,736 = 21,243,264 (the "21M active"). MoE: total 120,628,608, active 21,538,176, ratio 5.6 (README: "5.6× sparse").

**What it tells you.** The fair size of the model's "thinking" part. The README's 5.6× compares this ratio with Mixtral (3.6) and Qwen3 (9.1).

**Where we use it.** README "At a glance" and sections 1; `GPT.counts` returns `non_embedding_total` and `non_embedding_active`.

**Pitfalls.** The attention weights are counted as non-embedding, so the number is not the feed-forward size alone.

**Code.** `moelab/model.py::GPT.counts`

**Further reading.** Qwen3 technical report (2505.09388); Mixtral (2401.04088).

### FLOPs per token

**In plain English.** The number of arithmetic operations to train on one token: forward plus backward.

**How it is calculated.** `GPT.counts` returns 6 · (active parameters − norm weights) + 12 · layers · width · 1,024, where 6 = 2 (forward) + 4 (backward) per weight and the second term is the attention scores for a 1,024-token window. `theory.counts` uses the simpler 6 · active.

**Worked example.** Dense: 299,925,504 (the README's 300M). The 64 × 128 top-8 MoE: 301,694,976 (302M): almost identical because the active size is almost identical. Qwen3-30B-A3B: 6 · 3,352,821,760 = 20.1 GFLOP.

**What it tells you.** Compute cost on paper. It does not include the dispatch work (sorting, gathering), which is why measured throughput differs from the FLOP ratio.

**Where we use it.** README section 1 table; `moelab/probe.py` step-cost probe.

**Pitfalls.** The window length 1,024 is fixed in the formula. The repo reports no MFU (model FLOPs utilisation), so FLOPs and tokens/s are not combined into a utilisation number.

**Code.** `moelab/model.py::GPT.counts`, `moelab/theory.py::counts`

**Further reading.** Qwen3 technical report (2505.09388) for the 30B-A3B accounting; README section 1.

### Training state

**In plain English.** The memory needed to hold the weights plus everything the optimiser keeps for them while training, as opposed to the activations.

**How it is calculated.** `theory.counts` takes 16 bytes per parameter: train_state_gib = total · 16 / 2³⁰.

**Worked example.** 139,945,344 · 16 / 2³⁰ = 2.085 GiB (README: 2.09 GiB). Qwen3-30B-A3B: 454.96 GiB.

**What it tells you.** Whether a model fits in memory before any activation is counted; with expert parallelism the expert part is split across GPUs.

**Where we use it.** README section 1 table (0.60 GiB dense, 2.09 GiB MoE).

**Pitfalls.** It is a formula, not a measurement; measured peak memory (see [Peak GiB](#peak-gib)) is higher because of activations and logits.

**Code.** `moelab/theory.py::counts`, `moelab/theory.py::ep_memory`

**Further reading.** The README section 1 and `tests/test_moe.py` for the Qwen3 arithmetic.

### RoPE (rotary position embedding)

**In plain English.** A way to tell attention where each token sits in the sequence by rotating the query and key vectors by an angle that grows with position. It adds no learned position parameters.

**How it is calculated.** Each head's vector is split into two halves (x1, x2); for position t and frequency index j the pair is rotated: (x1·cos − x2·sin, x1·sin + x2·cos) with angle t · base^(−2j/head_dim) and base 10,000 (`rope_base`). Applied to queries and keys, not values.

**Worked example.** Head dimension 384 / 6 = 64, so 32 frequencies per head. At position 0 every angle is 0 and the vector is unchanged; at position 1 the fastest pair (j = 0) turns by 1 radian.

**What it tells you.** Attention scores then depend on the distance between two tokens, not on absolute position, and nothing has to be learned or stored per position.

**Where we use it.** README "Setup" (Model row); every model in the repo.

**Pitfalls.** Computed in fp32 and cast back. Unlike a learned position table it adds no weights, so it is not counted in the parameter totals.

**Code.** `moelab/model.py::Rotary`, `moelab/model.py::_rope`

**Further reading.** RoFormer (2104.09864).

### RMSNorm

**In plain English.** A normalisation layer that rescales a vector so its root-mean-square is 1, then multiplies by a learned per-channel weight. It is LayerNorm without the mean subtraction and without a bias.

**How it is calculated.** y = x / sqrt(mean(x²) + ε) · g, with learned g of one value per channel. This repo uses `torch.nn.RMSNorm` before attention, before the feed-forward block and at the end of the stack (pre-norm).

**Worked example.** x = (3, 4): mean(x²) = 12.5, root = 3.536, so the output is (0.849, 1.131) before the weight g (initially 1).

**What it tells you.** It keeps activations at a stable scale from layer to layer so deep stacks train; the choice follows Qwen3.

**Where we use it.** README "Setup" (Model row); each block has two, plus one final norm.

**Pitfalls.** The router's input is the normalised stream, so a change to the norm changes routing. The ε here is the library default, not a tuned value.

**Code.** `moelab/model.py::Block`, `moelab/model.py::GPT`

**Further reading.** Root Mean Square Layer Normalization (1910.07467).

## 2. Upcycling, the seam and growth

### Upcycling

**In plain English.** Turning an already-trained dense model into an MoE and continuing to train it, instead of training the MoE from random weights.

**How it is calculated.** The dense feed-forward network is cut or copied into experts, everything else (attention, embeddings, norms) is copied unchanged, and training continues on new data. Five conversions are tested (copy, slice, partition, drop-upcycling, shared) and listed below.

**Worked example.** `up-slice`: the dense network has 1,024 neurons; it is cut into 8 slices of 128; the MoE has 64 experts, so each slice exists as 8 clones (64 / 8).

**What it tells you.** Whether the dense model's training is worth keeping. In this repo's budget (the MoE phase costs as much as the dense phase) the best upcycled MoE only tied the dense control (+0.0057, +0.0054 on two seeds), while the same MoE from scratch beat it by 0.027.

**Where we use it.** README section 2, "The seam", and Published claims (Sparse Upcycling, Skywork-MoE rows); `moelab/upcycle.py`.

**Pitfalls.** Results depend on the budget: Skywork-MoE reports upcycling pays only below about 2× the dense budget, and this setup sits exactly on that line.

**Code.** `moelab/upcycle.py::dense_to_moe`

**Further reading.** Sparse Upcycling (2212.05055); Drop-Upcycling (2502.19261); Skywork-MoE (2406.06563).

### Copy upcycling

**In plain English.** Every expert is a full copy of the dense feed-forward network; the router chooses among copies.

**How it is calculated.** `up-copy`: 8 experts of width 1,024 (the whole dense network), top-1, weights renormalised, route scale 1. The chosen weights sum to 1, so the MoE computes exactly the dense function for any router. `up-copy-switch`: softmax scores, Switch's un-normalised gate and route scale 8.

**Worked example.** With k = 1 and renormalisation the weight is always 1.0 and the output equals the dense output. With the Switch gate the weight is the raw softmax score; at a near-zero router that is about 1/8 for each of the 8 copies, times the route scale 8 gives about 1, so the output is almost the dense output (jump +0.0026).

**What it tells you.** Exactness is cheap here, but the renormalised version cuts the router off from the language loss (gradient 10⁻⁴ against 10⁻¹), and it finished worst (+0.110 against the dense control).

**Where we use it.** README section 2 table: `up-copy`, `up-copy-switch`.

**Pitfalls.** Needs d_expert equal to the dense width, so it has no fine-grained structure.

**Code.** `moelab/upcycle.py::dense_to_moe` (method `'copy'`)

**Further reading.** Sparse Upcycling (2212.05055); Switch Transformers (2101.03961).

### Slice upcycling

**In plain English.** Cut the dense network into equal slices of neurons and make each slice an expert; clone the slices to reach the target number of experts.

**How it is calculated.** H = 1,024 neurons, expert width h = 128, S = H / h = 8 slices; expert e is slice (e mod S), so there are E / S clones of each slice. The router is zero, so all scores tie, each chosen weight is 1/k, and route_scale = k restores weight 1 for each slice. A tie-break bias of −1e−6 × clone index makes every token pick clone 0 of each slice; with k = S = 8 the MoE equals the dense network exactly.

**Worked example.** 64 experts, 8 slices: expert 19 is slice 19 mod 8 = 3, clone 19 // 8 = 2. A token picks experts 0 to 7 (clone 0 of every slice), each with weight 1/8 × 8 = 1.

**What it tells you.** At the seam the loss is exact (±0.0000), but 56 of 64 experts receive nothing at first; the layer-averaged MaxVio first falls below 1 only 23M to 44M tokens into the 50M continuation (README section 2).

**Where we use it.** `up-slice` (route scale 8), `up-slice-noscale` (scale 1, +4.0439 at the seam).

**Pitfalls.** Exactness at step 0 did not predict the ranking at 100M tokens (one seed): the two exact arms finished fifth and seventh of seven.

**Code.** `moelab/upcycle.py::dense_to_moe` (method `'slice'`)

**Further reading.** Qwen3 and DeepSeekMoE use experts that are slices of the dense width (2505.09388, 2401.06066); README section 2.

### Partition upcycling

**In plain English.** Every expert takes a random subset of the dense network's neurons, so experts overlap and cover the network several times over.

**How it is calculated.** Each expert draws h random neurons of the H dense neurons (`randperm`, first h, sorted). route_scale = H / h, so the expected output matches the dense output but not each token's exact output.

**Worked example.** H = 1,024, h = 128: scale 8. Each neuron lands in an expert with probability 128 / 1,024 = 1/8, so across 64 experts it is in 8 of them on average.

**What it tells you.** Not exact (the seam jump is +0.3875) but diverse from the start, so every expert gets work. It finished at 4.0499, +0.019 against the dense control.

**Where we use it.** `up-partition` in README section 2; the expert-parallel study in section 6 uses its routing.

**Pitfalls.** Random, so the result depends on the draw (`seed` of the conversion).

**Code.** `moelab/upcycle.py::dense_to_moe` (method `'partition'`)

**Further reading.** Qwen1.5-MoE-style partition as cited in `moelab/upcycle.py`; Upcycling Large Language Models into MoE (2410.07524).

### Drop-upcycling

**In plain English.** Slice the dense network, then re-draw a fraction of each expert's neurons at random so the clones become different from each other.

**How it is calculated.** After slicing, a fraction r (here 0.5) of every expert's neurons is re-initialised from a normal with the mean and standard deviation of the dense matrices; the router is zero and the scale is 8. It is deliberately not exact.

**Worked example.** h = 128, r = 0.5: round(0.5 · 128) = 64 neurons are redrawn in each expert.

**What it tells you.** The seam jump is +1.0353, yet it recovers quickly (back to 4.58 after 100 steps) and ends at 4.0681 (+0.037). It tests the claim that the hard part is making copies different.

**Where we use it.** `up-drop` (README section 2); `grow-drop` for growth; `docs/learn/03-upcycling-and-growth.md`.

**Pitfalls.** r = 0.5 is the value the paper found best at its scale, not tuned here.

**Code.** `moelab/upcycle.py::_redraw`

**Further reading.** Drop-Upcycling (2502.19261).

### Shared upcycling

**In plain English.** Split the dense network at random: half becomes an always-on shared expert, the other half is shared out among routed experts.

**How it is calculated.** A random half (512 neurons) becomes the shared expert; the routed experts (60) each take a random 128 of the other half; top-4; route_scale = 512 / 128 = 4.

**Worked example.** 512 shared + 60 × 128 routed with top-4: active width 512 + 4 · 128 = 1,024, the dense width.

**What it tells you.** Best of the seven conversions: 4.0365, only +0.0057 behind the dense control, and a second dense seed gave +0.0054.

**Where we use it.** `up-shared` (README section 2, "Is the gap real?", the lr table).

**Pitfalls.** Not exact at the seam (+0.1651).

**Code.** `moelab/upcycle.py::dense_to_moe` (method `'shared'`)

**Further reading.** DeepSeekMoE (2401.06066); README section 2.

### The seam and the jump

**In plain English.** The seam is the moment the dense model is converted and training continues. The jump is how much worse (or better) the converted model's loss is right then, before any update.

**How it is calculated.** jump = validation loss of the converted model at step 0 − validation loss of the dense checkpoint, both on 2,097,152 held-out tokens. Later points are evaluated at steps 1, 2, 5, 10, 20, 50, 100, 200 and 400 after the seam.

**Worked example.** `up-slice-noscale`: 8.4994 − 4.4555 = +4.0439. `up-partition`: 4.8430 − 4.4555 = +0.3875.

**What it tells you.** How much of the dense model's function the conversion kept. A large jump heals quickly (drop-upcycling was at 4.58 after 100 steps), and the size of the jump did not predict the final ranking.

**Where we use it.** README section 2 table (columns "val at the seam", "jump"); section 4 for growth jumps (+1.586 etc.); `results/full/run_*.json` field `seam`.

**Pitfalls.** The seam is on the token clock at 50M tokens for conversions and 75M for growth; do not compare jumps across the two.

**Code.** `moelab/train.py::run` (the `seam` record), `SEAM` constant

**Further reading.** README section 2 "What I learned at the seam".

### Exactness at the seam

**In plain English.** A conversion is exact when the converted model computes the same function as the dense model, so the loss at the seam is unchanged.

**How it is calculated.** `up-copy` is exact for any router because the chosen weights sum to 1. `up-slice` is exact when the router is zero, the scale is k, the tie-break picks clone 0, and k equals the number of slices (8). Exactness is checked in float64 tests and read off as |jump| < 0.00005 in the logs (shown as ±0.0000).

**Worked example.** `up-copy` and `up-slice` both show 4.4555 → 4.4555. Growing 16 → 64 experts with top-k 8 → 32 also keeps the function exact: 4.28943 → 4.28943.

**What it tells you.** That no information was lost at the conversion. It does not tell you the final loss.

**Where we use it.** README section 2 (point 1), section 4 (top-32 growth), Published claims (Sparse Upcycling row).

**Pitfalls.** Exactness in float64 is not exactness in bf16 training, where the README reports ±0.0000 to four decimals.

**Code.** `moelab/upcycle.py::dense_to_moe`; tests in `tests/test_moe.py`

**Further reading.** Sparse Upcycling (2212.05055).

### Clone families

**In plain English.** When experts are copied, the copies of one parent form a family. A family starts out identical and has to drift apart.

**How it is calculated.** Growing E → m·E experts: expert f·m + c is clone c of parent f (family f). The family id is stored per expert (`family` buffer, also used for slice conversion). Similarity inside a family is the mean pairwise cosine similarity of the experts' flattened weights.

**Worked example.** 16 → 64 (m = 4): expert 5 = 1 · 4 + 1, clone 1 of family 1. Mean cosine similarity of an exact-copy family at the start is 1.0; in the README it fell from 0.96 to 0.71 for router-starved copies.

**What it tells you.** How far clones have diversified. Drop-upcycled clones started at 0.25 and stayed low (0.17).

**Where we use it.** README sections 2 (point 4) and 4; `family_sim` in `results/full/run_*.json`.

**Pitfalls.** Cosine similarity of weights is a proxy; it does not say the experts compute different things.

**Code.** `moelab/train.py::family_similarity`, `moelab/upcycle.py::grow_experts`

**Further reading.** Drop-Upcycling (2502.19261); README section 4.

### Growth

**In plain English.** Increasing the number of experts of a trained MoE by cloning them (here 16 → 64), then continuing to train.

**How it is calculated.** `grow_experts` copies each expert m times (router rows and selection bias copied, plus 1e-4 noise on the bias to break ties). Variants: `clone` (exact), `drop` (clones 1–3 redraw half their neurons), `noise` (router rows of clones perturbed). Selection may be probabilistic for the first 5M tokens.

**Worked example.** 16 experts × 4 clones = 64; with top-8 unchanged, a token's 4 tied clones of a favourite family take 4 of its 8 slots, so it uses 2 families instead of 8 (measured 2.01).

**What it tells you.** Growth did not pay at this budget: no top-8 growth beat continuing the 16 experts (4.0363); top-32 kept the function exact and was the best upcycled run (4.0238) at 4× the active compute.

**Where we use it.** README section 4 (eight growth runs plus the no-growth control `stageA-cont`: `grow-clone`, `grow-clone-prob`, `grow-drop`, `grow-drop-prob`, `grow-noise`, `grow-clone-nobal`, `grow-clone-prob-nobal`, `grow-clone-k32`, and the `stageA-cont` control).

**Pitfalls.** Keeping top-k fixed after growing silently reduces the number of distinct experts per token.

**Code.** `moelab/upcycle.py::grow_experts`

**Further reading.** Orthogonal Growth and related growth work are cited in README section 4; Sparse Upcycling (2212.05055).

### Distinct families per token

**In plain English.** How many different parent experts a token's k chosen experts come from, after growth.

**How it is calculated.** For each token, the number of distinct `family` ids among its k chosen experts, averaged over a probe batch, tracked at each evaluation.

**Worked example.** Top-8 over 4-clone families with exact ties: the 4 clones of each of the best 2 families are chosen, so 8 / 4 = 2 distinct families (measured 2.01). Top-32 spreads over 8.85.

**What it tells you.** Whether growth kept the token's use of different knowledge. It recovered to 5–6 within 5M tokens and never fully to 8.

**Where we use it.** README section 4; `results/full/ana_families.json`.

**Pitfalls.** Measured on a fixed probe batch, so it is a snapshot, not a training average.

**Code.** `moelab/analysis.py::families`, `moelab/train.py::route_probe`

**Further reading.** README section 4 "The prediction, before running".

### Probabilistic selection

**In plain English.** Early in growth, pick experts by sampling from the router's probabilities rather than always taking the top ones, so clones that would never win still get tokens.

**How it is calculated.** Gumbel top-k: selection score = logits / τ − log(−log u) with u uniform in (0, 1); active during training only, for the first `prob_tokens` (5M) tokens, then switched to hard top-k.

**Worked example.** With τ = 1 and equal logits, the Gumbel noise alone decides, so every expert is chosen about equally often.

**What it tells you.** It protected clones from dying without balancing (105 → 42 dead) but not the loss, and switching it off abruptly killed 70 clones at once.

**Where we use it.** `grow-clone-prob`, `grow-drop-prob`, `grow-clone-prob-nobal` (README section 4).

**Pitfalls.** Needs a ramp down rather than a switch (README section 4).

**Code.** `moelab/moe.py::MoE.route` (the `prob_tau` branch), `moelab/train.py::run`

**Further reading.** Growth literature as cited in README section 4; HF MoE handbook section 3.6.

## 3. Training, evaluation and statistics

### Token clock

**In plain English.** One shared timeline, counted in training tokens from 0 to 100M, that every run lives on, so runs started at different times still see the same data at the same point.

**How it is calculated.** The dense model trains 0 → 50M tokens and saves a checkpoint. Every conversion continues 50M → 100M on the windows that come next in a fixed order, so no token is seen twice and all arms see the same tokens. Growth continues from a stage-A checkpoint at 75M. The learning rate is a function of the clock position `t`.

**Worked example.** A 50M-token continuation at 32 × 1,024 = 32,768 tokens per step is int(50,000,000 / 32,768) = 1,525 steps.

**What it tells you.** Whether two arms are comparable: same clock position means the same data and the same learning-rate phase.

**Where we use it.** README "Setup" (the token clock row), sections 2 and 4; `t0`, `tokens`, `horizon` in `moelab/train.py`.

**Pitfalls.** The Part II studies are different: they train from scratch for 30M tokens on a 30M horizon.

**Code.** `moelab/train.py::run`, `moelab/train.py::lr_at`

**Further reading.** README "Setup".

### Warmup-stable-decay schedule

**In plain English.** A learning-rate schedule with three phases: ramp up, hold flat, then ramp down over the last part of the run.

**How it is calculated.** With horizon H, peak lr, warmup W, decay fraction f (0.15) and floor m (0.1): t < W: lr · (t+1) / W; W ≤ t < H(1−f): lr; after that: lr · (1 − (1−m) · p) with p = (t − H(1−f)) / (H − H(1−f)). A continuation (t0 > 0) is additionally multiplied by min(1, (t − t0 + 1) / rewarm) with rewarm = 1M tokens.

**Worked example.** H = 100M, lr = 2e-3, W = 2M: at t = 1M the rate is 1e-3; at 50M it is 2e-3; at 92.5M (halfway through the decay) it is 2e-3 · (1 − 0.9 · 0.5) = 1.1e-3; at 100M it is 2e-4. A continuation starting at 50M is at 1e-3 at 50.5M.

**What it tells you.** Why final-phase losses fall sharply (the decay) and why a restart costs something (the re-warm): `dense-full`, trained straight through, shows the restart costs 0.002.

**Where we use it.** All runs (`lr`, `warmup`, `decay_frac`, `min_lr_frac`, `rewarm` in the defaults); README "Setup".

**Pitfalls.** The tuned peak rate 2e-3 was shared by all arms; the lr sweep in README section 2 (point 7) shows one arm preferring 1e-3.

**Code.** `moelab/train.py::lr_at`

**Further reading.** Power Scheduler (2408.13359) discusses token-count-agnostic schedules; HF MoE handbook section 3.6.

### Validation loss (nats per token)

**In plain English.** The average cross-entropy of the model's next-token predictions on text it was not trained on. Lower is better; "nats" means natural-log units.

**How it is calculated.** The mean over held-out windows of the cross-entropy loss, −ln p(true next token), in natural log. Evaluated on 0.5M held-out tokens every 2.5M training tokens, and on 2,097,152 tokens at the end and at the seam.

**Worked example.** A model that guessed uniformly over the 50,304-token vocabulary would score ln(50,304) = 10.826. The dense model's 4.4555 means the geometric mean probability of the true token is e^(−4.4555) = 1.16%.

**What it tells you.** The main quality number of this repo. Differences smaller than the seed noise (0.03–0.09 at 30M tokens) are not evidence.

**Where we use it.** Everywhere; `final_val` in `results/full/run_*.json`; "val" columns of every README table.

**Pitfalls.** Losses of different tokenisers or different held-out sets are not comparable. The Qwen4 pruning numbers use a reduced 128-sequence set (unpruned 2.1162, not 2.1979).

**Code.** `moelab/train.py::evaluate`, `moelab/analysis.py::val_loss`

**Further reading.** Any language-modelling reference; README "Setup" (Evaluation row).

### Perplexity

**In plain English.** The validation loss written as an "effective number of equally likely choices" per token: perplexity = e^(loss).

**How it is calculated.** exp(mean cross-entropy in nats).

**Worked example.** OLMoE-1B-7B: exp(2.1488) = 8.57. Dense checkpoint of this repo: exp(4.4555) = 86.1.

**What it tells you.** The same ordering as the loss in a more intuitive scale. A drop of 0.1 nats is about 10% lower perplexity.

**Where we use it.** Only the public-model table (README "Public models (#30)"); the repo's own results are in nats.

**Pitfalls.** Because of the exponent, equal loss differences are not equal perplexity differences.

**Code.** none (derived from the loss)

**Further reading.** Any language-modelling reference.

### Training tokens

**In plain English.** How many tokens the model has been trained on: the unit of progress and of budget in this repo, instead of steps.

**How it is calculated.** tokens = steps × batch × sequence length = steps × 32 × 1,024. A 30M-token run therefore takes int(30,000,000 / 32,768) = 915 steps.

**Worked example.** 105M training tokens are available; the dense phase uses the first 50M, conversions the next 50M, each token once.

**What it tells you.** A budget comparable across batch sizes. Note that some papers quote the number of tokens in a different unit (OLMoE's "1% of 5T" is 50B tokens, 500× this whole run).

**Where we use it.** README "Setup" and "Part II" (30M-token recipe).

**Pitfalls.** The README's "every token seen once" holds for the continuation runs; a from-scratch 30M-token run uses the first 30M of the same fixed order.

**Code.** `moelab/train.py::run`, `moelab/data.py::Windows`

**Further reading.** README "Setup".

### FineWeb-Edu and the GPT-2 BPE tokenizer

**In plain English.** FineWeb-Edu is the web-text corpus every model here trains and is evaluated on; the GPT-2 byte-pair-encoding (BPE) tokenizer cuts that text into the integer tokens the model reads.

**How it is calculated.** `moelab/data.py` streams FineWeb-Edu `sample-10BT`, tokenises it with tiktoken's `gpt2` encoding (vocabulary padded to 50,304 in the model), appends an end-of-text token per document and stores flat uint16 files: 105M training and 2M held-out tokens from separate documents. They are cut into non-overlapping windows of 1,025 tokens (1,024 inputs plus the shifted targets) and visited in one fixed shuffled order.

**Worked example.** 2M held-out tokens / 1,024 per window is about 1,953 validation windows; a token ID below 65,536 fits in 16 bits, hence uint16.

**What it tells you.** Why a loss in nats per token is not comparable with other corpora or other tokenizers: the unit is one GPT-2 BPE token of this text.

**Where we use it.** README "Setup" (Data row); every validation loss in the repo; the public-model analysis reuses the same text.

**Pitfalls.** Losses are specific to this text and this tokenizer. Perplexity of a model with another tokenizer cannot be compared directly.

**Code.** `moelab/data.py::prepare`, `moelab/data.py::Windows`

**Further reading.** FineWeb-Edu dataset card (Hugging Face); Language Models are Unsupervised Multitask Learners (GPT-2).

### Seed

**In plain English.** The number that fixes the random choices of a run. Two runs with the same recipe and different seeds differ only by chance.

**How it is calculated.** `seed` (0 or 1 here) sets `torch.manual_seed` before the model is built, so it sets the weight initialisation. In this repo `seed` changes the initialisation only: the training windows are visited in one fixed order for every run (`Windows(..., seed=1234)` in `train.py`, a fixed permutation made in `data.py`), so seeds are not independent draws of the data order.

**Worked example.** `bal-bias` seed 0 ends at 4.6067 and seed 1 (`bal-bias-s1`) at 4.5974: same recipe, same data order, a 0.0092 gap from initialisation alone.

**What it tells you.** How much of any difference is luck. See [Seed noise](#seed-noise).

**Where we use it.** All of Part II: two seeds per arm (suffix `-s1` for seed 1).

**Pitfalls.** Because the data order never changes, seed noise here measures initialisation only, and a different data order could add more. For `rt-hash` and `rt-hash-s1` the `hash_seed` also changes, so the fixed routing table changes with the seed.

**Code.** `moelab/train.py::build`, `moelab/train.py::run`, `moelab/data.py::Windows`, `moelab/arms/sweeps.py::SEEDS`

**Further reading.** README "Why so many results are inconclusive".

### Seed noise

**In plain English.** How much the final validation loss changes between two runs that differ only in their seed. It sets how large a difference must be before it means anything.

**How it is calculated.** For every same-recipe pair (seed 0, seed 1), d = val(seed 1) − val(seed 0). The pooled per-run standard deviation is σ = sqrt(mean(d² / 2)) over the pairs. The difference of two independent runs has SD √2 · σ.

**Worked example.** Three real pairs, d = +0.0873 (`bal-aux-1e-3`), −0.0092 (`bal-bias`), +0.0283 (`bal-bias-seq`): σ = sqrt((0.0873² + 0.0092² + 0.0283²) / 6) = 0.0377. The repo's figure uses 29 pairs at 30M tokens and gives 0.029; the 3 pairs at 50M give 0.0034.

**What it tells you.** The 0.09 threshold of the pass rule is about 2.2 SDs of a two-run difference (0.041). Most technique effects here are of the order of the noise.

**Where we use it.** README "Why so many results are inconclusive" (32 pairs, largest gap 0.096); `tools/seed_noise.py`; `docs/phase2.json` (`noise`).

**Pitfalls.** The estimate is crude: its relative standard error is about 13% at n = 29, pairs from different arms are pooled, and 50M-token dense pairs have far smaller gaps.

**Code.** `tools/seed_noise.py::pooled_sd`, `tools/seed_noise.py::pairs`

**Further reading.** README "Why so many results are inconclusive".

### Paired vs unpaired comparison

**In plain English.** Paired: compare two arms run with the same seed (same initialisation and data order) and look at the difference per seed. Unpaired: compare averages of independent runs.

**How it is calculated.** The pass rule uses paired differences, Δ(seed s) = val(arm, seed s) − val(baseline, seed s). The seeds-needed formula treats the two arms as independent (unpaired) with equal noise σ, so the difference has SD √2 · σ.

**Worked example.** Global-batch W = 8 against the W = 1 baseline: seed 0: 4.6658 − 4.6393 = +0.0265; seed 1: 4.6819 − 4.7265 = −0.0446. The signs disagree, so the pass rule does not count it.

**What it tells you.** Pairing could cancel part of the shared noise, but how much it helps was not measured here; it is a hypothesis, not a result.

**Where we use it.** README Part II (the Δval columns) and "What would resolve it".

**Pitfalls.** Same seed does not make the runs identical: different architecture means different random draws for the same seed.

**Code.** `tools/export_phase2.py::loss_verdict`

**Further reading.** README "Why so many results are inconclusive".

### Delta val

**In plain English.** The change in validation loss of an arm against the baseline of the same seed. Negative means the arm is better.

**How it is calculated.** Δval = val(arm) − val(baseline), per seed, on the final 2M-token evaluation.

**Worked example.** `opt-muon` seed 0: 4.347 against AdamW's 4.657 gives −0.310; seed 1: −0.337.

**What it tells you.** The effect of the technique in nats per token, to be read against the pass rule and the seed noise.

**Where we use it.** Every Part II table and the scoreboard.

**Pitfalls.** Baselines differ by study (`bal-bias`, `bal-bias-seq`, `bal-aux-1e-3`); check which one a table uses.

**Code.** `tools/export_phase2.py::sweep`

**Further reading.** README "Scoreboard".

### Pass rule

**In plain English.** The single rule that decides whether a loss difference counts: it must be larger than 0.09 and have the same sign on both seeds.

**How it is calculated.** loss_verdict(Δ₀, Δ₁): "loses" if both > 0.09; "wins" if both < −0.09; otherwise "inconclusive".

**Worked example.** Muon (lr 2e-3) against AdamW: −0.310 and −0.337 → wins. Global-batch W = 8: +0.027 and −0.045 → inconclusive. Group-limited m = 2: +0.236 and +0.219 → loses.

**What it tells you.** Whether an effect is bigger than the noise on two independent looks. It is strict on purpose: for a true gap of 0.05 the chance both seeds pass is about 3%.

**Where we use it.** README "Part II", the Scoreboard, and every study page; the threshold is `THRESH = 0.09` in `tools/export_phase2.py`.

**Pitfalls.** Inconclusive is not "no effect". Some studies do not use the loss rule (see [Scoreboard verdicts for non-loss studies](#scoreboard-verdicts-for-non-loss-studies)).

**Code.** `tools/export_phase2.py::loss_verdict`

**Further reading.** README "Part II · Phase-2 studies"; `docs/learn/README.md`.

### Mechanism metric 2x rule

**In plain English.** For a mechanism metric such as MaxVio or dead experts, a change counts only if it is at least a factor of 2 on both seeds.

**How it is calculated.** For each seed, ratio = baseline value / arm value (lower is better). It counts if the ratios are ≥ 2 on both seeds, or ≤ 0.5 on both seeds.

**Worked example.** Lagged quantile balancer against sign bias: MaxVio 0.128 / 0.151 against 1.215 / 1.707 gives ratios 9.5 / 11.3 → counts. Muon (0.897 / 0.811) against AdamW (0.526 / 0.495): ratio baseline / arm = 0.59 / 0.61, so Muon's MaxVio is higher, and not 2× on both seeds, so it does not count.

**What it tells you.** Whether a balance or communication change is big enough to matter regardless of noise on the loss.

**Where we use it.** Part II rows for MaxVio, dead experts and GPUs per token.

**Pitfalls.** A "counted" mechanism win is not a loss win; the two verdicts are reported separately.

**Code.** `tools/export_phase2.py::mech`

**Further reading.** README "Pass rule" box in Part II.

### Inconclusive

**In plain English.** The verdict when the data cannot tell a real effect from seed noise. It is not a polite word for "no effect".

**How it is calculated.** Anything that fails the pass rule: |Δ| ≤ 0.09 on at least one seed, or the seeds disagree in sign. One-seed arms are always inconclusive by the rule.

**Worked example.** Shared expert scale 2.5: Δval −0.055 / −0.105, lower on both seeds but seed 0 is under 0.09 → inconclusive.

**What it tells you.** Two situations hide behind it: effects too small to see at 30M tokens, and costs that were measured but tiny (4-bit experts, k' = 6). The label is about the evidence.

**Where we use it.** Most rows of the README Scoreboard; "Why so many results are inconclusive".

**Pitfalls.** An inconclusive row can still be a real effect: shared experts, dense-first layers and deletion tuning are all possibly real.

**Code.** `tools/export_phase2.py::loss_verdict`

**Further reading.** README "Why so many results are inconclusive".

### Power

**In plain English.** The chance that a real effect of a given size is detected. Here: the chance that both seeds pass the pass rule for a true gap δ.

**How it is calculated.** rule_power(σ, δ) = P(d > 0.09)², with d ~ Normal(δ, 2σ²) for each seed's paired difference. (The seeds-needed formula uses the standard 80% power.)

**Worked example.** σ = 0.029: δ = 0.05 → 2.7%; δ = 0.09 → 25%; δ = 0.15 → 86%.

**What it tells you.** How strict the pass rule is: effects of 0.05 almost never pass; only gaps near 0.15 are likely to.

**Where we use it.** README "Why so many results are inconclusive" (c).

**Pitfalls.** A model (normal noise, equal SD), not a measurement.

**Code.** `tools/seed_noise.py::rule_power`

**Further reading.** README "Why so many results are inconclusive".

### Seeds-needed formula

**In plain English.** An estimate of how many seeds per arm would be needed to resolve a given true gap Δ.

**How it is calculated.** n ≈ 2 · (2.8 · σ / Δ)², with 2.8 = 1.96 + 0.84 (two-sided 5%, 80% power), σ the per-run SD (0.029 at 30M tokens), Δ the true gap. It sizes a test of the mean difference, not the pass rule.

**Worked example.** σ = 0.029: Δ = 0.05 → 5.3 seeds per arm; Δ = 0.09 → 1.6; Δ = 0.03 → 14.7 (margin sizing).

**What it tells you.** The cost of settling a question: at USD 0.40 per run, 5 seeds per arm (10 runs) is about USD 4.

**Where we use it.** The seeds-needed table in README "Why so many results are inconclusive"; `tools/seed_noise.py`.

**Pitfalls.** Sized from an observed two-seed mean, so it blows up near zero (1,151 seeds for a mean of −0.003, from the unrounded gap of about −0.00339); under the pass rule extra seeds do not resolve a gap below 0.09.

**Code.** `tools/seed_noise.py::seeds_needed`

**Further reading.** README "What the seeds figures assume".

### Welch 95 percent interval

**In plain English.** A way to put an error bar on the difference between two arms' average loss when each has several seeds and possibly different noise. Computed by `tools/seedwave_report.py` for the pre-registered seed wave (results in README "Seed wave").

**How it is calculated.** Difference of means D; standard error s = sqrt(s₁²/n₁ + s₂²/n₂); degrees of freedom by Welch–Satterthwaite, ν = (s₁²/n₁ + s₂²/n₂)² / ((s₁²/n₁)²/(n₁−1) + (s₂²/n₂)²/(n₂−1)); interval D ± t(0.975, ν) · s.

**Worked example.** `bal-bias` (4.6067, 4.5974) against `bal-aux-1e-3` (4.6393, 4.7265): D = 0.0808, s = 0.0438, ν = 1.02, t = 12.06, so the interval is −0.448 to +0.610: with two seeds per arm the interval is far too wide to say anything.

**What it tells you.** Whether the whole interval lies inside a margin ("no effect larger than 0.05").

**Where we use it.** The pre-registered seed wave, [`docs/PREREGISTRATION_seedwave.md`](PREREGISTRATION_seedwave.md), analysed by `tools/seedwave_report.py` (see [Pre-registered equivalence margin](#pre-registered-equivalence-margin)).

**Pitfalls.** The t quantile at ν ≈ 1 is 12.06; it falls to about 2.3 only with about 8 degrees of freedom or more.

**Code.** `tools/seedwave_report.py` (`welch`); the worked example is recomputed in `tests/unit/test_glossary.py`

**Further reading.** Welch 1947 (a statistics textbook reference; not in the local library).

### Pre-registered seed wave

**In plain English.** A set of extra seeds whose analysis was written down before the runs, so the result cannot be bent after the fact. It was pre-registered in PR #71 ([`docs/PREREGISTRATION_seedwave.md`](PREREGISTRATION_seedwave.md)). 24 of its 36 planned runs were run (18, then 6 more for the two shared-expert arms); the other 12 were not (README "Seed wave").

**How it is calculated.** For each pair of arms, 5 seeds per arm; the Welch 95% interval of the mean difference (see [Welch 95 percent interval](#welch-95-percent-interval)). Verdicts: "effect" (the interval excludes 0 and the sign is clear), "no effect larger than 0.05" (the whole interval lies inside −0.05 to +0.05) and "inconclusive" (neither).

**Worked example.** Interval −0.02 to +0.03: inside ±0.05, so "no effect larger than 0.05". Interval +0.01 to +0.12: excludes 0, so "effect". Interval −0.04 to +0.08: neither, so "inconclusive".

**What it tells you.** The difference between a difference that is real, one shown to be small, and one the data cannot settle.

**Where we use it.** README "Seed wave: five seeds for the pre-registered comparisons", and "Why so many results are inconclusive" ("What would resolve it").

**Pitfalls.** The three verdicts are not a pass rule: the 0.09 two-seed rule does not apply to this wave. The three intervals in the worked example are illustrative, not results; the real ones are in README "Seed wave".

**Code.** `tools/seedwave_report.py`

**Further reading.** README "Why so many results are inconclusive".

### Pre-registered equivalence margin

**In plain English.** A claim of "no meaningful difference" written down before the runs: the two arms differ by no more than a stated margin, here 0.05 nats. No completed seed-wave comparison reached it (README "Seed wave").

**How it is calculated.** Planned procedure: pick the margin before running, run enough seeds, compute a 95% interval of the difference (see [Welch 95 percent interval](#welch-95-percent-interval)), and claim equivalence only if the whole interval lies inside −0.05 to +0.05. The seed wave that uses it is pre-registered in PR #71 ([`docs/PREREGISTRATION_seedwave.md`](PREREGISTRATION_seedwave.md)); see [Pre-registered seed wave](#pre-registered-seed-wave).

**Worked example.** A margin of 0.05 needs about 5.3 seeds per arm at σ = 0.029 (2 · (2.8 · 0.029 / 0.05)²), and a margin of 0.09 about 1.6.

**What it tells you.** The difference between "we found no difference" (inconclusive) and "we showed the difference is small".

**Where we use it.** README "What would resolve it" (equivalence margins instead of "no difference").

**Pitfalls.** Not reaching the margin is not evidence of a difference: the intervals of the completed comparisons were either too wide or excluded 0.

**Code.** `tools/seedwave_report.py` (`verdict`)

**Further reading.** README "Why so many results are inconclusive".

## 4. Routing health and load balancing

### Expert load

**In plain English.** How many of a layer's (token, expert) assignments each expert received in a stretch of training.

**How it is calculated.** For N tokens and top-k, there are N · k assignments per layer; expert i's load is the count of assignments it received, accumulated since the last log line (every 10 steps). The training logs store the load of every expert in every layer.

**Worked example.** 32,768 tokens per step, k = 8, 64 experts: 262,144 assignments per step, so a perfectly balanced layer gives each expert 4,096 per step.

**What it tells you.** Everything else in this section (MaxVio, dead experts, entropy-like measures) is computed from these counts.

**Where we use it.** `logs/full/*.jsonl` (`layers[].counts`); the load animations in the README.

**Pitfalls.** Counts are accumulated over the logging window, not one step, so short bursts of imbalance average out.

**Code.** `moelab/moe.py::MoE.read_stats`

**Further reading.** HF MoE handbook section 3.0 (monitoring).

### MaxVio

**In plain English.** How far the busiest expert is above the average load, as a fraction of the average. 0 means perfectly even; 1 means the busiest expert has twice its fair share.

**How it is calculated.** MaxVio = (max load − mean load) / mean load over the experts of one layer. Two conventions are used here. (a) Training logs: per layer on the counts accumulated over the log window (10 steps), averaged over the 12 layers; Part II reports the mean of the last 20 logged values of this layer-averaged number (earlier issue comments used the mean of the last fifth of the logged steps; the second decimal differs, no verdict changed). (b) Evaluation studies (eval-path routing, public models, dispatch and EP benchmarks): one value per layer from the counts over the whole evaluated sample, then averaged over layers.

**Worked example.** Loads [40, 30, 20, 10]: mean 25, max 40, MaxVio = (40 − 25) / 25 = 0.6. Convention (a): if the last 20 logged layer-averaged values are all 1.0 except two at 0.0, the Part II figure is 0.9.

**What it tells you.** Values above 1 mean one expert takes more than twice its share, so the step waits on it (with expert parallelism, the slowest GPU). Balanced runs in README section 3 sit between 0.08 and 1.07; no balancing with a softmax router reached 6.19.

**Where we use it.** README sections 3 and 6, every Part II table (MaxVio column); `curve.maxvio` in `results/full/run_*.json`.

**Pitfalls.** The two conventions count different numbers of tokens (a 10-step window is 327,680 tokens per layer; the evaluation samples range from 131k to over 1M), so compare values within one convention. The Sinkhorn training-path MaxVio is of a router that cannot be deployed, so read the eval-path one.

**Code.** `moelab/moe.py::MoE.read_stats`, `moelab/theory.py::maxvio`, `tools/export_phase2.py::run`

**Further reading.** DeepSeek-V3 (2412.19437) defines the max violation; Auxiliary-Loss-Free Load Balancing (2408.15664).

### Dead experts

**In plain English.** Experts that received no tokens at all in the measured window. They are wasted parameters.

**How it is calculated.** Per layer, the number of experts with load exactly 0 in the log window; the training log sums it over layers (so the maximum is 12 × 64 = 768). The shootout table uses "dead (max, last 20 logs)", the largest value among the last 20 logs.

**Worked example.** Loads [0, 5, 3, 0] → 2 dead experts.

**What it tells you.** Collapse. With no balancing the softmax router left 246 of 768 experts dead and the count was still rising at 30M tokens.

**Where we use it.** README section 3 table ("dead (of 768)"), Part II tables, `curve.dead`.

**Pitfalls.** An expert can be dead in one window and alive in the next; the bias balancer revives experts. Under Muon an idle expert is frozen, so dead counts are not like for like with AdamW.

**Code.** `moelab/moe.py::MoE.read_stats`

**Further reading.** Shazeer et al. 2017 (1701.06538); Switch Transformers (2101.03961).

### Near-dead experts

**In plain English.** Experts that still get a few tokens but far below their fair share.

**How it is calculated.** In the public-model evaluation: an expert is near-dead if its held-out load is below 10% of the layer's mean load. This includes experts with exactly 0, which are also counted separately as dead.

**Worked example.** Mean load 100 per expert: an expert with 8 assignments is near-dead; one with 12 is not.

**What it tells you.** How much of a model's expert capacity is effectively unused. Qwen4 has about 49 near-dead experts per layer (1,960 in all), OLMoE none.

**Where we use it.** README "Public models (#30)" and the pruning discussion (71% of the experts the frequency rule removes are near-dead).

**Pitfalls.** The 10% threshold is a convention of this study.

**Code.** `tools/public_report.py` (the `near` computation)

**Further reading.** README "Public models (#30)".

### Router entropy

**In plain English.** How spread out the router's scores are across experts. High means it likes many experts about equally; low means it is peaked on a few.

**How it is calculated.** Per token, H = −Σ pᵢ ln pᵢ over the normalised scores p (softmax scores, or sigmoid scores divided by their sum), averaged over tokens (and over the steps of a log window). The maximum is ln E. Public-model tables report H / ln E.

**Worked example.** 4 experts: uniform p gives ln 4 = 1.3863 (ratio 1.0); p = [0.7, 0.1, 0.1, 0.1] gives 0.9404 (ratio 0.678). For E = 64, ln 64 = 4.159, so the README's 3.69 is a ratio of 0.89.

**What it tells you.** How peaked the router is. Balanced runs in README section 3 sit at 3.1 to 3.8 (0.75–0.91 of ln E); no-balancing softmax fell to 2.41 (0.58). OLMoE 0.901 and Qwen4 0.966 of ln E.

**Where we use it.** README section 3 table, "Public models (#30)", `curve.entropy`.

**Pitfalls.** It is the entropy of the scores, not of the chosen experts; entropy and balance are different things: "bias, softmax scores" had MaxVio 0.16 at entropy 2.77.

**Code.** `moelab/moe.py::MoE.forward`, `moelab/hf_moe.py` (the `entropy` statistic)

**Further reading.** HF MoE handbook section 3.0 and appendix A.1.

### In-sequence expert entropy

**In plain English.** How evenly the experts are used inside a single sequence, as opposed to over the whole batch.

**How it is calculated.** For each 1,024-token sequence, count how often each expert was chosen (all k choices), normalise to shares, take the entropy and divide by ln E; average over sequences, per layer.

**Worked example.** A sequence that uses 2 of 64 experts equally: entropy ln 2 / ln 64 = 1/6 = 0.167; one that uses all 64 equally: 1.0.

**What it tells you.** Whether a balance loss forces every sequence to use every expert (the mechanism Qwen blamed for blocking specialisation). Per-sequence balancing gave 0.993, groups of 4 sequences 0.988, whole batch 0.984, no balancing 0.72.

**Where we use it.** README section 3 "Scope (global-batch balancing, Qwen)"; "Global-batch balancing (#8)" table.

**Pitfalls.** High in-sequence entropy is not by itself good or bad; it only shows the scope of the balance loss.

**Code.** `moelab/analysis.py::scope`

**Further reading.** Demons in the Detail (2501.11873).

### First-choice repeat rate

**In plain English.** How often a token's top expert is the same as the previous token's top expert. It shows whether neighbouring tokens share experts.

**How it is calculated.** Share of consecutive token pairs in the same sequence whose first-choice expert is equal. The chance level is what independent tokens would give: Σₑ (share of tokens whose first choice is e)². For this repo's trained models the chance baseline is reported as 1/E (the same thing when load is even).

**Worked example.** First-choice shares [0.5, 0.25, 0.25]: chance = 0.25 + 0.0625 + 0.0625 = 0.375 (against 1/3 for even shares). A repeat rate of 0.375 would then be no sign of locality.

**What it tells you.** Locality in routing. Trained here: 3% in layer 1 and 18–19% in layer 12 against 1.6% by chance. OLMoE 0.170 (chance 0.0254), Qwen4 0.318 (chance 0.0164).

**Where we use it.** README section 5 and "Public models (#30)".

**Pitfalls.** It rises with load imbalance, because chance rises; always compare with the chance column.

**Code.** `moelab/hf_moe.py` (`first_choice_repeat`, `first_choice_repeat_chance`), `moelab/analysis.py::model_study`

**Further reading.** Mixtral (2401.04088); OLMoE (2409.02060).

### Collapse (routing collapse)

**In plain English.** When the router sends most tokens to a few experts and leaves the rest idle.

**How it is calculated.** There is no single formula; it is read from MaxVio, dead experts and router entropy together. Collapsed: MaxVio well above 1 and a growing dead count.

**Worked example.** With no balancing, softmax: MaxVio 6.19, 246 of 768 experts dead, 47,650 tokens/s; with the bias method and sequence loss: MaxVio 0.39, 0 dead, 103,028 tokens/s.

**What it tells you.** Wasted parameters and slow steps (the busiest expert sets the size of every padded block). At 30M tokens it did not cost measurable loss.

**Where we use it.** README section 3 ("Collapse is real, and it keeps going") and "Real expert parallelism" (collapsed routing makes the EP step 1.63× / 1.94× slower).

**Pitfalls.** "Collapsed" in the EP benchmark is forced: every token sent to 16 experts.

**Code.** `moelab/moe.py::MoE.read_stats`

**Further reading.** Shazeer et al. 2017 (1701.06538); a minimal bifurcation model of imbalance (2605.29121).

### Load balancing

**In plain English.** Techniques that keep every expert busy, so none sits idle and none is overloaded.

**How it is calculated.** Four families are in the repo: an auxiliary loss on the load (Switch), a bias nudged after each step (aux-loss-free), quantile balancing (solve the biases), and Sinkhorn (rebalance the score matrix); plus capacity limits and hard-wired alternatives (hash). Each has its own entry.

**Worked example.** See the entries below for a computed example of each.

**What it tells you.** Balance is a throughput and utilisation concern more than a quality one at this scale: unbalanced runs lost parameters and speed, not measurable loss; over-steering costs quality.

**Where we use it.** README section 3, Part II "Balancer shootout (#20)", `docs/learn/02-load-balancing.md`.

**Pitfalls.** Two techniques that work alone may not compose (z-loss with sigmoid and bias).

**Code.** `moelab/moe.py::MoE.balance_loss`, `moelab/moe.py::MoE.update_bias`

**Further reading.** Switch Transformers (2101.03961); DeepSeek-V3 (2412.19437); HF MoE handbook section 3.3.

### Auxiliary loss (Switch)

**In plain English.** An extra training loss that penalises uneven expert use. The router is pushed to spread tokens out.

**How it is calculated.** L_aux = α · E · Σᵢ fᵢ Pᵢ, where fᵢ is the share of the group's N·k assignments sent to expert i (no gradient) and Pᵢ is the mean router probability of expert i (normalised scores; sigmoid scores are divided by their sum). Perfectly even gives α; everything on one expert gives α · E exactly only for k = 1 (for larger k a token's k choices are spread over k experts, so the collapsed value is lower). α is `aux_alpha` (0.1, 0.01, 0.001 tested).

**Worked example.** 4 tokens, 4 experts, k = 1, choices [0, 0, 1, 2], mean probabilities [0.4, 0.3, 0.2, 0.1]: f = [0.5, 0.25, 0.25, 0], Σ fP = 0.325, E · Σ = 1.3. Even routing gives 1.0, full collapse 4.0. With α = 0.001 the 1.3 adds 0.0013 to the loss.

**What it tells you.** α trades balance against loss: α = 0.1 gave MaxVio 0.11 and loss 4.7187; α = 0.001 (Qwen3's value) gave MaxVio 0.92 and 4.6393 (second seed 4.7265, so within noise).

**Where we use it.** `bal-aux-*` arms (README section 3), the softmax + aux baseline of Part II, `docs/learn/02-load-balancing.md`.

**Pitfalls.** The auxiliary gradient fights the language gradient; Switch's "large α hurts perplexity" is only suggested here, not shown.

**Code.** `moelab/moe.py::_switch_loss`, `moelab/moe.py::MoE.balance_loss`

**Further reading.** Switch Transformers (2101.03961); GShard (2006.16668).

### Global-batch balancing

**In plain English.** Computing the balance loss over many sequences at once instead of over each small batch, so balance is enforced on the average and individual sequences may use experts unevenly (and specialise).

**How it is calculated.** `aux_scope` = 0 counts the load over the whole batch, g counts it over groups of g sequences (g = 1 is per sequence). `aux_window` W > 1 counts fᵢ over the last W forward passes (this one plus W−1 stored, no gradient), with Pᵢ from the current batch.

**Worked example.** A batch of 32 sequences with `aux_scope` 4 forms 32 / 4 = 8 groups, each with its own Σ fP; `aux_scope` 0 forms 1 group.

**What it tells you.** Qwen's claim that small-group balancing blocks specialisation was measured directly in README section 3 (in-sequence entropy 0.993 against 0.984), but the loss effect (+0.089 for per sequence) is at the noise edge; windows W = 8 and 64 changed nothing measurable.

**Where we use it.** README section 3 and "Global-batch balancing (#8)": arms `bal-aux-seq`, `bal-aux-g4`, `bal-gb-w8`, `bal-gb-w64`.

**Pitfalls.** With expert parallelism the batch is per rank, so `aux_scope = 0` becomes per rank.

**Code.** `moelab/moe.py::MoE._windowed_loss`, `moelab/moe.py::MoE.balance_loss`

**Further reading.** Demons in the Detail (2501.11873); `docs/learn/global-batch-balancing.md`.

### Sequence-level balance loss

**In plain English.** A small extra balance loss counted per sequence, used next to the bias method by DeepSeek-V3 to stop a single sequence from piling onto a few experts.

**How it is calculated.** seq_aux · Switch loss over each sequence (reshape the batch to [B, T, E]); `seq_aux` = 1e-4 in the recipe.

**Worked example.** The Switch loss on one sequence is about 1 when even; at 1e-4 the contribution to the loss is about 0.0001.

**What it tells you.** Bias + 1e-4 sequence loss gave MaxVio 0.39 and 0 dead experts at 30M tokens, against MaxVio 1.07 and 2 dead for the bias alone.

**Where we use it.** The `bal-bias-seq` recipe, the baseline of the granularity, shared-expert and dense-first studies.

**Pitfalls.** Its effect on loss was inside the noise (4.6569 against 4.6067, seeds spread 0.028).

**Code.** `moelab/moe.py::MoE.balance_loss`

**Further reading.** DeepSeek-V3 (2412.19437).

### Aux-loss-free bias balancing

**In plain English.** Balance experts without any extra loss: keep a bias for each expert that is added only when choosing experts, and nudge it after every step towards the experts that are underused.

**How it is calculated.** After each optimiser step, bᵢ += γ · sign(mean load − loadᵢ) (the default "sign" update, γ = 1e-3). The "linear" variant uses γ · (mean − loadᵢ) / mean. The bias only affects which experts are selected; gate weights come from the unbiased scores.

**Worked example.** Loads [10, 2, 4, 4]: mean 5. Sign update with γ = 1e-3: [−0.001, +0.001, +0.001, +0.001]. Linear: [−1.0, +0.6, +0.2, +0.2] × 0.001 = [−0.001, +0.0006, +0.0002, +0.0002].

**What it tells you.** γ = 1e-3 balanced well; γ = 1e-2 over-steered (MaxVio 0.08 but +0.13 to +0.18 loss). A fixed small step can be too slow: it took 23M to 44M tokens to bring MaxVio below 1 for the fine-grained conversions.

**Where we use it.** The default recipe (README "Setup"), `bal-bias`, `sh-linear-bias*` arms in the shootout.

**Pitfalls.** The bias step is a fixed size, so it becomes comparable to the scores if the scores shrink (the z-loss failure). At γ 3e-3 the linear update matches the sign update at a relative load error of 1/3.

**Code.** `moelab/moe.py::MoE.update_bias`

**Further reading.** Auxiliary-Loss-Free Load Balancing (2408.15664); DeepSeek-V3 (2412.19437).

### z-loss

**In plain English.** A small penalty on the size of the router's logits, meant to keep the router numerically stable.

**How it is calculated.** L_z = z_loss · mean over tokens of (logsumexp(logits))². The logged `z` is the same mean square.

**Worked example.** Logits [1, 2, 3]: logsumexp = 3.4076, squared 11.612; at z_loss = 1e-3 the loss term is 0.0116.

**What it tells you.** On a sigmoid + bias router it pulled every logit strongly negative (z from 17 to 0.2); the scores shrank to about 0.02, the bias steps became comparable to the scores, and loss rose by 0.29.

**Where we use it.** README section 3 ("The z-loss broke the router"), `sh-zloss-softmax` in the shootout (loses to sign bias: +0.186 / +0.174).

**Pitfalls.** Designed for softmax routers in a far larger model; two recipes that each work alone did not compose.

**Code.** `moelab/moe.py::MoE.balance_loss`

**Further reading.** ST-MoE (2202.08906).

### Router precision and flip rate

**In plain English.** Whether the router runs in 32-bit or 16-bit arithmetic, and how often that changes which experts a token picks (a flip).

**How it is calculated.** `router_fp32` runs logits and scores in fp32; off runs them in bf16. Flip rate = the fraction of tokens whose set of k chosen experts differs between two settings (as sets, order ignored), averaged over the layers.

**Worked example.** Top-2 sets: reference [[0, 1], [2, 3]] and variant [[1, 0], [2, 4]]: row 0 is the same set, row 1 differs, flip rate 0.5.

**What it tells you.** Flips are real (3.4% to 9.1% of tokens with a bf16 router; 0.1–0.4% for a different batch size) but cost nothing measurable in loss (at most 0.00019).

**Where we use it.** README section 3 (bf16 router run) and "Routing flips (#27c)"; `docs/learn/router-numerics.md`.

**Pitfalls.** Flips cascade in later layers, because a changed choice changes the next layer's input.

**Code.** `moelab/serving_study.py::flip_fraction`, `moelab/serving_study.py::study_flips`

**Further reading.** Switch Transformers (2101.03961); HF MoE handbook section 3.1.

### Capacity factor and dropped tokens

**In plain English.** A cap on how many tokens each expert may take. Tokens assigned past the cap are dropped for that expert.

**How it is calculated.** capacity = ceil(N · k / E · cf). Assignments are queued by expert in k-major order (first choices before second choices), and those beyond capacity are dropped. dropped share = dropped assignments / (N · k). `capacity_factor = 0` means no cap (dropless).

**Worked example.** N = 8, k = 2, E = 4, cf = 1.0: capacity ceil(8 · 2 / 4 · 1.0) = 4; if the counts are [6, 4, 3, 3], expert 0 drops 2 of 16 assignments = 12.5%. At the README scale: 32,768 · 8 / 64 · 1.25 = 5,120.

**What it tells you.** Cap 1.0 dropped 4.6% at the end of training, 1.25 dropped 0.3% (means over the last 10% of training, the last 9 of 92 logs; the last log alone reads 3.9% and 0.2%); neither lost loss against dropless, and fixed shapes ran 1.35× faster.

**Where we use it.** README section 3 (capacity rows) and "Dispatch backends and capacity factor (#28)".

**Pitfalls.** `theory.capacity` rounds down (floor), `moe.py` rounds up (ceil); use the layer's rule.

**Code.** `moelab/moe.py::MoE.forward`, `moelab/theory.py::capacity`

**Further reading.** GShard (2006.16668); Switch Transformers (2101.03961); MegaBlocks (2211.15841).

### Dropless

**In plain English.** Processing every (token, expert) assignment, never dropping any, however uneven the load.

**How it is calculated.** `capacity_factor = 0`. Tokens are sorted by expert and every expert runs a matmul over its own block of rows, whatever its size.

**Worked example.** Counts [6, 4, 3, 3] are processed as 4 blocks of 6, 4, 3, 3 rows: no drop. The price: block sizes change every step.

**What it tells you.** Dropless is the default; MegaBlocks' quality gain from it did not show at 30M tokens, and fixed shapes (capacity) were faster.

**Where we use it.** All arms except the capacity rows.

**Pitfalls.** Variable shapes make the padded backends pad to the busiest expert (see [Padding factor](#padding-factor)).

**Code.** `moelab/moe.py::MoE.forward`

**Further reading.** MegaBlocks (2211.15841).

### Quantile balancing (lagged vs oracle)

**In plain English.** Balance by solving for the per-expert thresholds that would give every expert its fair share of tokens. The causal version solves from the previous step's scores; the oracle solves from the batch it then routes.

**How it is calculated.** Thresholds β such that top-k of (scores − β) gives every expert about N·k/E assignments; alternate αₜ = (k+1)-th largest of (sₜ − β) over experts and βᵢ = (N·k/E + 1)-th largest of (sₜᵢ − αₜ) over tokens. Lagged: one alternation per step, starting from the current bias, applied at the next step (causal). Oracle: 20 alternations on the same batch (not causal: a token's route depends on later tokens).

**Worked example.** 4 tokens, 2 experts, k = 1, scores [[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.6, 0.4]]: plain top-1 sends all 4 to expert 0 (counts [4, 0]). The solved thresholds are [0.2, −0.2], so the adjusted scores are [[0.7, 0.3], [0.6, 0.4], [0.5, 0.5], [0.4, 0.6]]: tokens 0 and 1 go to expert 0, token 3 to expert 1, and token 2 sits exactly on the line, so the counts are [2, 2] or [3, 1] depending on the tie, instead of [4, 0].

**What it tells you.** Lagged: MaxVio 0.128 / 0.151 against 1.215 / 1.707 (sign bias) at no counted loss difference. Oracle: MaxVio 0.009 / 0.006, a ceiling that cannot be used in training.

**Where we use it.** README "Balancer shootout (#20)": `sh-quantile-lag` is the lagged method; `sh-quantile` and `sh-quantile-ema` are the same-batch oracle.

**Pitfalls.** The oracle is not a method; the gap between 0.128 and 0.009 is the cost of the one-step lag in balance.

**Code.** `moelab/moe.py::quantile_bias`, `moelab/moe.py::MoE._quantile_update`

**Further reading.** Exact Quantile Balancing (2609.28053).

### Sinkhorn routing

**In plain English.** Rebalance the batch's score matrix so every expert gets an equal share of the column mass, then choose experts from the balanced matrix. It balances well during training but is never available at inference.

**How it is calculated.** On the [N, E] score matrix, alternate: scale each column to sum N/E, then scale each row to sum 1 (8 iterations); the top-k of the balanced matrix picks the experts, while gate weights still come from the raw scores. Evaluation uses plain top-k on the raw scores.

**Worked example.** Scores [[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.6, 0.4]]: raw top-1 sends all 4 tokens to expert 0 (column sums 3.0 / 1.0); after 8 iterations the column sums are 2.0 / 2.0 and the choices are [0, 0, 1, 1].

**What it tells you.** Training-path MaxVio 0.533 / 0.519, but the deployed (eval-path) router had MaxVio 2.291 / 2.117 and 4 / 2 dead experts, against 0.898 / 0.739 and 0 for softmax + aux. The balance does not carry to inference.

**Where we use it.** README "Sinkhorn routing (#12)"; arms `rt-sinkhorn`, `rt-sinkhorn-s1`; `results/sinkhorn/`.

**Pitfalls.** Training is non-causal: a token's experts can depend on later tokens in the batch, and the model is validated with a router it was not trained with (val − train 0.099 / 0.085 against 0.054–0.056).

**Code.** `moelab/moe.py::sinkhorn_balance`, `moelab/moe.py::MoE.route`

**Further reading.** BASE Layers (2103.16716); S-BASE, Unified Scaling Laws for Routed Language Models (2202.01169).

### Hash routing

**In plain English.** A fixed table maps each token id to its experts. Nothing is learned and no balance loss is needed.

**How it is calculated.** A table of shape [vocab, k] holds k distinct experts per token id, built from random scores seeded by `hash_seed` (argsort of random numbers, first k). Every gate weight is route_scale / k.

**Worked example.** With k = 8 and route_scale 1 each of a token's 8 experts has weight 1/8 = 0.125; the same token id always reaches the same experts in every layer's table lookup.

**What it tells you.** Hash was +0.070 / +0.045 worse than the learned router (inconclusive) but 2.4–2.8× faster. Its MaxVio of 0.77 is the Zipf skew of token frequencies, which training cannot fix.

**Where we use it.** README "Hash routing (#10)", arms `rt-hash`, `rt-hash-s1`.

**Pitfalls.** The throughput gap includes hardware conditions: the two baseline seeds differ by 19% in speed.

**Code.** `moelab/moe.py::MoE.route` (the `hash` branch)

**Further reading.** Hash Layers (2106.04426); `docs/learn/hash-routing.md`.

### Expert-choice routing

**In plain English.** Flip the choice: each expert picks its best tokens, so every expert gets the same number of tokens by construction. Implemented here with a causal evaluation path; eight 30M-token runs are reported in the README (the selection effect is inconclusive, the raw-gate convention alone loses, the balance is perfect on the training path by construction).

**How it is calculated.** Each expert takes its top-c tokens of the micro-batch with c = ceil(N · k / E · capacity factor); ties go to the lower token index (a stable sort). Gates are the raw router scores times `route_scale`, with no renormalisation, on both paths. Training looks across the whole micro-batch (non-causal); evaluation and serving use token-choice top-k of the same scores with the same raw gates, so the reported loss is causal.

**Worked example.** 6 tokens, 3 experts, k = 2, c = 4, token scores over experts [0.9, 0.05, 0.05], [0.8, 0.1, 0.1], [0.7, 0.2, 0.1], [0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.1, 0.2, 0.7]: expert 0 takes tokens 0 to 3, expert 1 takes 4, 3, 2, 5, expert 2 takes 5, 4, 1, 2. Experts per token [1, 2, 3, 2, 2, 2]: every expert has exactly 4 tokens, token 0 gets one expert, token 2 gets three.

**What it tells you.** Balance is perfect and no balance loss is needed, but a token may get no expert (`zero_tok` in the log), and the training-time selection peeks at the future, so the train and eval routing differ; `moelab/ec_study.py` measures that gap (leak fraction, route mismatch, leaky versus causal loss).

**Where we use it.** `router='expert_choice'` in `moelab/moe.py`; arms `ec-cf1`, `ec-cf2` (capacity factor 1 and 2) and the raw-gate controls `ec-ctl-k8`, `ec-ctl-k16`, two seeds each (waves `ec`, `ec-ctl`, #11), run once with two seeds each (logged USD 2.73 for the eight; Modal billing is the source of truth): the selection effect is **inconclusive** at both capacity factors (Δval -0.032 / -0.076 for `ec-cf1` against `ec-ctl-k8`, -0.067 / -0.018 for `ec-cf2` against `ec-ctl-k16`), the gate convention alone **loses** (+0.230 / +0.093 for `ec-ctl-k8` against `bal-aux-1e-3`), and MaxVio on the training path is 0 by construction. `route_mismatch` and `loss_gap` were **not run** (they need the checkpoints and a GPU evaluation). README section "Expert-choice routing (#11)"; `docs/learn/expert-choice.md`.

**Pitfalls.** The arms are not the same recipe as the renormalised baselines (see [Raw vs renormalised gates](#raw-vs-renormalised-gates)), which is why the controls exist. Not supported: expert-parallel layers, balance losses, capacity drop and group limits; `serve_route` refuses expert-choice models.

**Code.** `moelab/moe.py::expert_choice_select`, `moelab/moe.py::ec_capacity`, `moelab/ec_study.py::route_mismatch`

**Further reading.** Mixture-of-Experts with Expert Choice Routing (2202.09368) section 3.1; `docs/learn/expert-choice.md`.

### Group-limited routing and GPUs per token

**In plain English.** Split the experts into groups (one group per GPU or node) and let each token use experts from at most m groups, to cap how many devices a token reaches.

**How it is calculated.** Groups are ranked per token by the sum of their top-2 selection scores; only the best m groups stay eligible, then top-k is taken among their experts (`n_group`, `topk_group`). GPUs per token is the number of distinct GPUs hosting a token's chosen experts under in-order placement.

**Worked example.** 8 experts in 4 groups of 2, k = 3, scores [0.9, 0.15, 0.8, 0.1, 0.7, 0.05, 0.2, 0.1]: unlimited top-3 is experts [0, 2, 4] in 3 groups; with m = 2 groups [0, 1] stay (group sums 1.05 and 0.9) and the choice is experts [0, 2, 1] in 2 groups.

**What it tells you.** Communication falls but loss rises: m = 2 of 8 groups cut GPUs per token from 5.40 to 2.00 and cost +0.236 / +0.219 loss (loses); m = 4 was inconclusive.

**Where we use it.** README "Group-limited routing (#9)": arms `rt-group-g8-m4`, `rt-group-g8-m2`, `rt-group-g8-m1`.

**Pitfalls.** The all-to-all bytes there are modelled from a formula, not measured, and the bytes fall only with a per-node dispatcher.

**Code.** `moelab/moe.py::MoE.route` (the `n_group` branch), `moelab/analysis.py::ep_sim`

**Further reading.** DeepSeek-V3 (2412.19437); `docs/learn/group-limited-routing.md`.

### Router gradient norm

**In plain English.** How large the language-loss gradient reaching the router is. If it is tiny, the router cannot learn from the task.

**How it is calculated.** `rgnorm` is the L2 norm of the per-layer router gradient norms (all MoE layers stacked), averaged over the log window.

**Worked example.** Norms [3, 4] across two layers: sqrt(3² + 4²) = 5.

**What it tells you.** `up-copy` (renormalised top-1) had a router gradient of about 10⁻⁴, about a thousand times below the Switch-gated copy's 10⁻¹; the two arms also differ in score function, routed scale and balancer, so this is not attributable to renormalisation alone.

**Where we use it.** README section 2 (point 3); `curve.rgnorm`, `logs/full/*.jsonl`.

**Pitfalls.** Computed before clipping.

**Code.** `moelab/train.py::run`

**Further reading.** README section 2.

### Forced-even control

**In plain English.** A control that routes tokens on random logits so the load is even in expectation. It measures the best possible speed, not a model.

**How it is calculated.** `force_even`: logits drawn from a standard normal every forward pass; scores from them as usual.

**Worked example.** With 64 experts and k = 8 the expected load per expert is 1/8 of tokens; the shootout reports tokens/s as a fraction of the forced-even run (189,653 tokens/s).

**What it tells you.** The throughput ceiling for balanced routing. Its loss (val 5.0854) is not a quality result.

**Where we use it.** README "Balancer shootout (#20)" (speed column), EP "even" routing.

**Pitfalls.** Different jobs ran on different nodes, so a 10–20% throughput difference can be node noise.

**Code.** `moelab/moe.py::MoE.route`

**Further reading.** README "Balancer shootout (#20)".

## 5. Systems: dispatch, parallelism, speed and cost

### Dispatch backends

**In plain English.** The ways to group tokens by expert and run the expert matrix multiplies: a Python loop over experts, one padded batched multiply, or one grouped multiply.

**How it is calculated.** All three first sort the N · k (token, expert) assignments by expert. `loop`: one matmul per expert. `bmm`: pad every expert's rows to a common size and run one batched matmul; falls back to the loop when padding would exceed 6× the rows. `gmm`: one `torch._grouped_mm` call over contiguous blocks (CUDA, bf16, and a start-up check that it works).

**Worked example.** Balanced routing, one H100 layer: bmm is 1.4× / 3.5× / 10.2× faster than the loop at 16 / 64 / 256 experts, and gmm a further 1.28× to 1.57× faster than bmm. Layer tokens per second at 64 experts: loop 1.05M, bmm 3.63M, gmm 4.97M.

**What it tells you.** Dispatch is not matrix math; it often costs more than the FLOPs. A collapsed router leaves bmm at loop speed, and gmm hung on collapsed routing at 64 and 256 experts.

**Where we use it.** README "What a step costs" (section 1), "What went wrong on the way", and "Dispatch backends and capacity factor (#28)"; `backend` in `MoECfg` (default `bmm` in the runs).

**Pitfalls.** The numbers are one layer on one H100 with an untrained router; end-to-end gains depend on the share of the step the MoE layer takes.

**Code.** `moelab/moe.py::MoE.experts`, `moelab/dispatch_bench.py::run_config`

**Further reading.** MegaBlocks (2211.15841); `docs/learn/dispatch-backends.md`.

### Padding factor

**In plain English.** How much extra work the padded batched multiply does because every expert's block is padded to the busiest expert's size.

**How it is calculated.** Padded rows per expert cpad = max(64, ceil(max count / 256) · 256); padding factor = E · cpad / M with M the number of kept rows; 1.0 for the loop and gmm layouts, and 1.0 when bmm falls back to the loop (E · cpad > 6 · M).

**Worked example.** Counts [100, 50, 30, 20]: M = 200, cpad = 256, factor 4 · 256 / 200 = 5.12. Counts [100, 0, 0, 0]: 4 · 256 = 1,024 > 600, so bmm falls back to the loop and the factor is 1.0.

**What it tells you.** The wasted share of the expert matmuls. Collapsed 64-expert bmm at capacity 1.0 pads 3.75×.

**Where we use it.** README "Dispatch backends and capacity factor (#28)"; `results/dispatch/`.

**Pitfalls.** The factor says nothing about fixed per-launch costs.

**Code.** `moelab/dispatch_bench.py::padding_factor`, `moelab/dispatch_bench.py::bmm_effective`

**Further reading.** MegaBlocks (2211.15841).

### Recompute (activation checkpointing)

**In plain English.** Throw away some intermediate results in the forward pass and recompute them in the backward pass, trading time for memory.

**How it is calculated.** With `recompute`, the MoE block (gathered tokens and expert activations) runs under `torch.utils.checkpoint`, so its activations are rebuilt in the backward pass.

**Worked example.** Measured on one layer: step time +14% to +37%, peak memory −21% to +25% (higher in 2 of 25 cells).

**What it tells you.** It saved memory only some of the time in isolation; it was needed to fit the 128- and 256-expert granularity arms and the k = 32 growth run in 80 GB.

**Where we use it.** `gran-128x64`, `gran-256x32`, `grow-clone-k32`; README "Dispatch backends and capacity factor (#28)".

**Pitfalls.** Throughput of recompute arms includes the recompute cost, so it is not comparable with the others.

**Code.** `moelab/moe.py::MoE.forward` (the `recompute` branch)

**Further reading.** Megatron-style recipe cited in `moelab/moe.py`; HF MoE handbook section 3.7.

### Chunked LM head

**In plain English.** Computing the final vocabulary projection and loss in slices so the huge logits tensor is never held all at once.

**How it is calculated.** `ce_chunk` > 0 splits the flattened hidden states into chunks of that many rows; each chunk's logits and summed cross-entropy run under checkpoint; the sum is divided by the token count.

**Worked example.** Batch 32 × 1,024 = 32,768 rows with chunk 4,096 gives 8 chunks; each holds 4,096 × 50,304 logits instead of 32,768 × 50,304.

**What it tells you.** A memory fix, not a change to the maths: the logits for one batch are a large share of the peak (README: the logits alone take 16 GiB).

**Where we use it.** The 128 × 64 and 256 × 32 granularity arms (`ce_chunk=4096`), `grow-clone-k32`.

**Pitfalls.** Adds recompute time to throughput.

**Code.** `moelab/model.py::GPT.forward`

**Further reading.** README "What went wrong on the way".

### Mixed precision (bf16 autocast)

**In plain English.** Doing most arithmetic in 16-bit brain-float (bf16) for speed and memory, while keeping sensitive parts in 32-bit.

**How it is calculated.** Training runs under autocast in bf16 with an fp32 residual stream; the router runs in fp32 (unless `router_fp32` is off); the loss is computed in fp32.

**Worked example.** One value in bf16 has 8 significant bits (about 2–3 decimal digits); this is why a bf16 router can pick a different expert for a token whose competing scores are within roughly half a percent of each other (see [Router precision and flip rate](#router-precision-and-flip-rate)).

**What it tells you.** Why precision is a setting that can change routing but, at this scale, not loss.

**Where we use it.** README "Setup" (Training row).

**Pitfalls.** Fake quantisation (see [Expert quantisation](#expert-quantisation-int8-int4-mxfp4)) is separate: it rounds weights but still runs bf16 kernels.

**Code.** `moelab/train.py::autocast`, `moelab/train.py::amp_dtype`

**Further reading.** HF MoE handbook section 3.7 (precision).

### Tokens per second

**In plain English.** Training speed: how many tokens the run processes per second.

**How it is calculated.** timed tokens / summed synchronised step time. The first 5 steps are excluded; evaluation and logging time are excluded.

**Worked example.** 32,768 tokens per step at 0.26 s per step: 126,031 tokens/s.

**What it tells you.** Dense: about 350k tokens/s. The MoE trained at 72–150k; collapsed runs at 48k; capacity runs at 186k.

**Where we use it.** README sections 1 and 3 and Part II ("tok/s" columns); `tok_per_s` in `results/full/run_*.json`.

**Pitfalls.** Depends on the GPU model and on node noise (the same recipe ran at 62,802 and 75,012 tokens/s on two seeds). The repo does not report MFU.

**Code.** `moelab/train.py::run`

**Further reading.** README section 1 "What a step costs".

### Peak GiB

**In plain English.** The most GPU memory the run held at once.

**How it is calculated.** `torch.cuda.max_memory_allocated()` over the run, divided by 2³⁰.

**Worked example.** 1 GiB = 1,073,741,824 bytes; the fine-grained MoE at batch 32 needs 55–59 GiB, so about 6.3 · 10¹⁰ bytes.

**What it tells you.** Whether a run fits the card. EP at EP = 8 cut the large-shape peak per GPU from 23.4 GiB to 14.7 GiB.

**Where we use it.** README "What went wrong" (A100 40 GB out of memory), EP benchmark, `peak_mem_bytes`.

**Pitfalls.** Allocated, not reserved memory, so allocator behaviour moves it; not comparable across GPU models.

**Code.** `moelab/train.py::run`

**Further reading.** README "What went wrong on the way".

### Step-time breakdown

**In plain English.** How the time of one training step splits into stages: routing, permuting tokens, expert compute, the all-to-all transfers and the rest.

**How it is calculated.** `StageTimer` accumulates CUDA-event times for named stages (`router`, `permute`, `expert`, `combine` and the all-to-all stages) with one synchronisation at the end; share = stage time / step time. The dispatch benchmark classifies GPU kernels as gemm, permute or other.

**Worked example.** EP = 8, balanced routing: the all-to-all takes 11% of the step; collapsed: 53% (small shape).

**What it tells you.** Where an MoE step spends time: the all-to-all is a tenth of the step when balanced and half when collapsed.

**Where we use it.** README "Real expert parallelism: measured vs simulated" and `figures/ep_step_breakdown.png`.

**Pitfalls.** The measured all-to-all share includes waiting for the busiest rank.

**Code.** `moelab/ep.py::StageTimer`, `moelab/dispatch_bench.py::profile_shares`

**Further reading.** HF MoE handbook section 3.7 (profiling).

### All-to-all

**In plain English.** The collective operation where every GPU sends a different piece of data to every other GPU. Expert parallelism uses it to send tokens to the GPU that holds their expert and to bring the results back.

**How it is calculated.** Bytes per sequence = 2 (dispatch and combine) · k · d · bytes per value · tokens · (G−1)/G · layers · 2 (forward and backward).

**Worked example.** This repo: 1,024 tokens, k = 8, d = 384, 8 GPUs, 12 layers, bf16 (2 bytes): 2 · 6,144 · 1,024 · 7/8 · 12 · 2 = 264,241,152 bytes = 264 MB, which is 0.59 ms on NVLink 4 and 5.3 ms on a 50 GB/s network card. Qwen3-30B-A3B: 45.1 GB.

**What it tells you.** The communication cost of expert parallelism. The measured bytes matched this formula to a ratio of 1.00 in balanced configurations.

**Where we use it.** README section 6 and "Real expert parallelism"; `theory.all_to_all_bytes`.

**Pitfalls.** The time conversion is a modelled bandwidth, not a measurement, except in the EP benchmark.

**Code.** `moelab/theory.py::all_to_all_bytes`, `moelab/ep.py::_A2A`

**Further reading.** DeepSeek-V3 (2412.19437); HF MoE handbook section 3.7.

### Expert parallelism (EP)

**In plain English.** Spreading the experts over several GPUs so each holds only some of them, and moving tokens between GPUs with an all-to-all.

**How it is calculated.** Rank r of an EP group owns experts [r · E/EP, (r+1) · E/EP). Per layer: route locally, sort rows by destination rank, exchange counts, all-to-all dispatch, run the local experts, all-to-all combine, weight on the source rank and scatter-add.

**Worked example.** E = 64 on EP = 8: each GPU holds 8 experts; 8 · 147,456 = 1.18M expert weights per layer per GPU instead of 9.4M.

**What it tells you.** EP buys memory, not speed, for a model that fits on one GPU: at EP = 8 the small shape lost 33% tokens/s/GPU and the large shape was +4% (inside the ±10% noise), while peak memory fell.

**Where we use it.** README "Real expert parallelism: measured vs simulated" (issues #24, #25), `results/ep/*.json`; `docs/learn/expert-parallelism.md`.

**Pitfalls.** Single node only; freshly initialised layers on random token ids.

**Code.** `moelab/ep.py::EPMoE`, `moelab/ep.py::shard_model`

**Further reading.** GShard (2006.16668); DeepSeek-V3 (2412.19437).

### Data parallel (DP)

**In plain English.** Every GPU holds a full copy of the replicated weights and processes its own part of the batch; gradients are averaged across GPUs.

**How it is calculated.** In the EP benchmark with 8 GPUs, DP degree = 8 / EP. Replicated parameters (router, attention, norms, embedding, shared expert) are averaged over all ranks; expert shards are averaged over their DP replicas.

**Worked example.** EP = 2 on 8 GPUs: DP = 4, so each expert shard has 4 replicas.

**What it tells you.** How a grid of GPUs is laid out; weak scaling keeps each GPU's local batch fixed while DP changes.

**Where we use it.** README "Real expert parallelism: measured vs simulated" (weak scaling).

**Pitfalls.** The loss is a mean of per-rank means, which equals the global token mean only for equal token counts.

**Code.** `moelab/ep.py::make_grid`, `moelab/ep.py::sync_replicated_grads`

**Further reading.** HF MoE handbook section 3.7.

### EP size

**In plain English.** The number of GPUs that share one copy of the experts.

**How it is calculated.** `ep_size` ranks per EP group; experts per rank = E / EP; ranks = EP × DP.

**Worked example.** EP = 4, E = 64: 16 experts per GPU.

**What it tells you.** Higher EP gives more memory saving and more all-to-all traffic: the all-to-all share of a balanced step went 8% at EP = 2 to 11% at EP = 8 (small shape).

**Where we use it.** EP benchmark tables (EP = 1, 2, 4, 8).

**Pitfalls.** At EP = 1 nothing is sent, so a collapsed router there only shows the cost of the hottest experts.

**Code.** `moelab/ep.py::expert_owner`, `moelab/ep.py::make_grid`

**Further reading.** README "Real expert parallelism".

### Overlap (all-to-all and compute)

**In plain English.** Hiding communication time by sending one half of the batch while the other half computes.

**How it is calculated.** `overlap=True` splits the local tokens into two micro-batches and issues the dispatch and combine of one on a side CUDA stream while the other computes. Each all-to-all records its own event, and only the stage that needs its result waits for it.

**Worked example.** Small shape, EP = 8: step time with overlap on over off was 1.26 (median of 3 repeats); the forward grew because the permute stage ran twice (8.3 → 16.1 ms) while the hideable forward all-to-all was only 4.9 ms.

**What it tells you.** Overlap did not pay here: slower in 12 of 12 paired re-measurements (1.15× to 1.26×); the backward all-to-alls are not overlapped at all.

**Where we use it.** README "Real expert parallelism" (issue #25), `figures/ep_overlap_v2.png`.

**Pitfalls.** About this implementation, not a fused two-node schedule.

**Code.** `moelab/ep.py::EPMoE`

**Further reading.** DeepSeek-V3 (2412.19437) (dual-pipe overlap); HF MoE handbook section 3.7.

### Expert placement

**In plain English.** Deciding which expert lives on which GPU. A good layout puts busy experts apart so every GPU gets a similar load.

**How it is calculated.** In-order: expert e on GPU floor(e · G / E). Greedy (EPLB-style): heaviest expert first, onto the lightest GPU with a free slot, fitted on counts from a sample of traffic. Replicas: the m hottest experts get a second copy and a replicated expert splits its load evenly across copies (a GPU never holds two copies of one expert).

**Worked example.** 4 experts with loads [9, 7, 2, 2] on 2 GPUs: in-order puts {0, 1} and {2, 3} together, loads [16, 4], max/mean 1.6; greedy gives {0, 3} and {1, 2}, loads [11, 9], max/mean 1.1.

**What it tells you.** Greedy removed most of the imbalance on in-distribution traffic (2.5× to 5.7× less excess) but only 1.00× to 1.96× under a domain shift; replicas added at most 1.18× to 1.94× on top.

**Where we use it.** README section 6 and "Placement and serving studies (#26, #27)"; OLMoE and Qwen4 in "Public models (#30)".

**Pitfalls.** The placement is fitted on one sample and evaluated on another; replicas cost extra memory slots (33–34 per GPU on Qwen4 against 32).

**Code.** `moelab/ep_study.py::greedy_placement`, `moelab/ep_study.py::inorder_placement`, `moelab/ep_study.py::gpu_loads`

**Further reading.** DeepSeek's EPLB idea described in README section 6; HF MoE handbook section 3.7.

### Max over mean load and imbalance excess

**In plain English.** How loaded the busiest GPU is compared with the average GPU. 1.0 is perfect. The excess is how far above 1.0 it is.

**How it is calculated.** max/mean = max(GPU loads) / mean(GPU loads); excess = max/mean − 1 (this is the GPU-level MaxVio). The cut achieved by a placement = (in-order max/mean − 1) / (greedy max/mean − 1).

**Worked example.** In-order loads [16, 4]: 16 / 10 = 1.6, excess 0.6. Greedy loads [11, 9]: 1.1, excess 0.1; excess cut = 0.6 / 0.1 = 6.0×.

**What it tells you.** Whether the slowest GPU stalls the others. OLMoE: 1.177 in order → 1.042 greedy, 4.24× cut; Qwen4: 1.340 → 1.056, 6.12×.

**Where we use it.** README section 6 ("GPU-level MaxVio 0.042 → 0.004") and "Public models (#30)".

**Pitfalls.** The 2× bar on the excess is a verdict convention of this repo.

**Code.** `moelab/ep_study.py::max_over_mean`

**Further reading.** README "Placement and serving studies (#26, #27)".

### GPUs per token

**In plain English.** How many different GPUs one token's experts live on. Each extra GPU is an extra destination in the all-to-all.

**How it is calculated.** For each token, the number of distinct GPUs among the placement of its k experts (in-order placement, 8 GPUs); the mean over tokens.

**Worked example.** See the group-limited example: unlimited choice [0, 2, 4] reaches 3 groups; limited to 2 groups reaches 2.

**What it tells you.** A proxy for communication: 5.40 unlimited, 3.97 / 2.00 / 1.00 at m = 4 / 2 / 1; in the simulation 5–6 GPUs for 77% of tokens.

**Where we use it.** README section 6 and "Group-limited routing (#9)".

**Pitfalls.** Modelled from routing, not measured traffic.

**Code.** `moelab/analysis.py::ep_sim`

**Further reading.** DeepSeek-V3 (2412.19437).

### GPU model (H100 and H200)

**In plain English.** The type of GPU a run used. It is recorded in every result file because speed, memory and cost depend on it even though the loss does not.

**How it is calculated.** `gpu` (the device name) is stored in each `results/full/run_*.json`; cost uses the price table by that name.

**Worked example.** Of the 139 training runs in `results/full`, 129 ran on an H100 80GB and 10 on an H200 (README "Setup", Hardware row). At USD 3.95 per hour for H100 and 4.99 for H200, 300 s costs 0.33 and 0.42 USD.

**What it tells you.** Which numbers are comparable: loss, validation loss and MaxVio are not expected to depend on the card (no same-seed pair on both cards exists, so a small card effect is not excluded); tokens/s, peak memory and cost do.

**Where we use it.** README "Honest limitations" (mixed GPUs), granularity and dense-first tables ("GPU" column), the EP benchmark (requested H100, ran on H200).

**Pitfalls.** A requested GPU can be substituted; always read the recorded name.

**Code.** `moelab/train.py::gpu_name`, `moelab/train.py::run`

**Further reading.** README "Honest limitations".

### HBM / GPU memory

**In plain English.** HBM (high-bandwidth memory) is the memory attached to a GPU: all weights, optimiser state, activations and gradients of a run must fit in it, and its speed limits memory-bound steps.

**How it is calculated.** This repo reads it from the device: `torch.cuda.get_device_properties(0).total_memory` for capacity and `torch.cuda.max_memory_allocated()` for use (see [Peak GiB](#peak-gib)). The Qwen3-30B-A3B accounting adds weights, optimiser state and activations in GiB (2³⁰ bytes).

**Worked example.** An H100 80GB holds 80 GB of HBM, about 74.5 GiB, so the 55–59 GiB fine-grained run fits and a 40 GB A100 ran out of memory.

**What it tells you.** Whether a configuration can run at all, and which cards to compare it on.

**Where we use it.** README "What went wrong on the way" (A100 40 GB out of memory); the EP memory table.

**Pitfalls.** GB and GiB differ by 7%; a card's marketed size is not all usable. Memory per card is a different limit from bandwidth.

**Code.** `moelab/train.py::run`, `moelab/theory.py::ep_memory`

**Further reading.** README "What went wrong on the way".

### B200

**In plain English.** An NVIDIA data-centre GPU of the generation after H100/H200. In this repo it appears only in the arithmetic of the Qwen3-30B-A3B accounting, never as a card a run used.

**How it is calculated.** `moelab/theory.py::ep_memory` with expert parallelism 8 and data parallel 8 and an 8,192-token sequence: expert state 16 bytes per parameter / 8, dense state 4 + 12/8 bytes per parameter, plus activations. It gives 61.9 GiB of state and 25.5 GiB of activations, 87.4 GiB per GPU.

**Worked example.** 61.9 + 25.5 = 87.4 GiB; the test checks `round(total_gib, 1) == 87.4`. With EP = 16 and DP = 16 the state falls to 33.8 GiB.

**What it tells you.** That the model's training state, once sharded eight ways, is a per-GPU budget a B200-class card can hold, where one 80 GB card cannot hold the 455 GiB unsharded.

**Where we use it.** README "Setup" (accounting paragraph) and the tests in `tests/test_moe.py`.

**Pitfalls.** Arithmetic only: no B200 was used and no memory was measured on one. The card name is a label for the per-GPU figure, not a measurement.

**Code.** `moelab/theory.py::ep_memory`

**Further reading.** README "Setup".

### Modal and cost accounting

**In plain English.** Modal is the cloud GPU service the runs were launched on. The cost of a run is its wall-clock time times the hourly price of the GPU it landed on.

**How it is calculated.** cost_usd = wall seconds / 3600 × price per hour (H100 80GB 3.95, H200 4.99, A100-40GB 2.10, A100-80GB 2.50, L4 0.80; 2.10 for an unknown GPU). Wall time covers the training loop and evaluation of one run.

**Worked example.** 300 s on an H100: 300 / 3600 × 3.95 = 0.329 USD. A 30M-token H100 run averages about USD 0.34 in this repo (n = 66); the original 51 runs cost USD 20.73.

**What it tells you.** The price of a study, and of resolving it (see [Seeds-needed formula](#seeds-needed-formula)). Not every job records its cost: dispatch, OLMoE, Qwen4, placement and serving studies record seconds only.

**Where we use it.** README "What it cost"; `cost_usd` in `results/full/run_*.json`; `tools/cost_guard.py`.

**Pitfalls.** Five phase-2 H200 runs were logged at a 2.10 fallback before the table had an H200 entry; relaunched or lost jobs are in no file, so the true spend is higher.

**Code.** `moelab/train.py::PRICE_PER_HOUR`, `moelab/train.py::run`

**Further reading.** README "What it cost".

## 6. Optimisers

### AdamW

**In plain English.** The standard optimiser: it adapts the step size of every weight from running averages of its gradient and its square, and applies weight decay separately.

**How it is calculated.** Betas (0.9, 0.95), weight decay 0, global gradient-norm clip 1.0, peak learning rate 2e-3, batch 32 × 1,024 tokens. The learning rate follows the warmup-stable-decay schedule.

**Worked example.** With clip 1.0, a gradient of global norm 4.0 is scaled by 1/4 before the update; a gradient of norm 0.5 is left alone.

**What it tells you.** It is the optimiser of every arm except the four Muon runs; even in those, the router, embeddings, norms and LM head stay on AdamW.

**Where we use it.** README "Setup" (Training row) and "Muon against AdamW (#22)".

**Pitfalls.** An idle expert keeps moving on its momentum under AdamW, which differs from Muon.

**Code.** `moelab/train.py::make_opt`

**Further reading.** AdamW is standard; HF MoE handbook section 3.6.

### Muon

**In plain English.** An optimiser that makes every weight-matrix update "equally strong in every direction" by orthogonalising it, instead of scaling each weight separately.

**How it is calculated.** For a weight matrix W with gradient G: buf = μ · buf + G; U = G + μ · buf (Nesterov, μ = 0.95); O = NewtonSchulz5(U); W ← (1 − lr · wd) · W − lr · s · O with s = 0.2 · sqrt(max(fan_in, fan_out)), which makes the update RMS about 0.2, like AdamW's. Expert matrices are orthogonalised per expert; the fused gate|up matrix as one matrix. Idle experts (all-zero gradient) are skipped.

**Worked example.** A per-expert gate|up matrix [384, 256] has scale s = 0.2 · sqrt(384) = 3.919.

**What it tells you.** Muon beat AdamW on loss at both learning rates (Δval −0.310 / −0.337 at 2e-3; −0.173 / −0.208 at 1e-3), 6–12× the baseline's seed spread; MaxVio was higher but not 2× on both seeds, and it was 6–17% slower.

**Where we use it.** README "Muon against AdamW (#22)": arms `opt-muon`, `opt-muon-lr1e-3`; `docs/learn/muon.md`.

**Pitfalls.** One scale, two seeds; AdamW's rate was tuned on its own side and Muon's other hyper-parameters were not tuned. Idle-expert freezing makes dead-expert counts not like for like.

**Code.** `moelab/muon.py::muon_step_`, `moelab/muon.py::HybridMuon`

**Further reading.** Muon is Scalable for LLM Training (2502.16982).

### Newton-Schulz iteration

**In plain English.** A short repeated matrix multiplication that pushes a matrix's singular values towards 1 without computing an expensive decomposition. Muon uses it to orthogonalise updates.

**How it is calculated.** Normalise x = G / ‖G‖ (Frobenius), then 5 times: A = x xᵀ; x ← a · x + (b · A + c · A²) x with (a, b, c) = (3.4445, −4.7750, 2.0315). Tall matrices are transposed first; an all-zero input stays all-zero.

**Worked example.** G = diag(3, 1): singular values 3 and 1 become 1.1337 and 0.7530, much closer to 1 and no longer in the ratio 3 : 1.

**What it tells you.** The update has near-uniform strength in every direction; the iteration is approximate (values land around 0.7–1.2, not exactly 1).

**Where we use it.** Inside Muon.

**Pitfalls.** Runs in bf16 on GPU for speed.

**Code.** `moelab/muon.py::newton_schulz`

**Further reading.** Muon is Scalable for LLM Training (2502.16982).

### Gradient clipping

**In plain English.** Rescaling the gradient when its overall size is too large, so one bad batch cannot throw the weights far.

**How it is calculated.** If the global gradient norm exceeds `clip` (1.0), multiply all gradients by clip / norm. The logged `gnorm` is the norm before clipping.

**Worked example.** Norm 2.5 → scaled by 0.4 to norm 1.0.

**What it tells you.** Spikes in `gnorm` flag instability.

**Where we use it.** All runs (clip 1.0); deletion-tuning arms clip the mask logits' gradient by 1.0 too.

**Pitfalls.** The paper that deletion tuning follows does not state a clip, so that is a deviation.

**Code.** `moelab/train.py::run`

**Further reading.** HF MoE handbook section 3.6.

## 7. Looking inside, pruning and deletion

### Specialisation

**In plain English.** The degree to which different experts handle different kinds of input. This repo measures it as information, not by looking at examples.

**How it is calculated.** The mutual information between a token's label (class or topic) and the expert it was sent to, normalised (see [Mutual information](#mutual-information-token-class-and-topic)). Larger means experts depend more on the label.

**Worked example.** See [Mutual information](#mutual-information-token-class-and-topic).

**What it tells you.** Experts here specialise by the kind of token (punctuation, digit, function word) 4.5× (upcycled) to 12× (from scratch) more than by subject.

**Where we use it.** README section 5, "Global-batch balancing (#8)" (token-class MI column).

**Pitfalls.** The topic labels are a keyword lexicon applied per document and cover about 40% of the tokens, so "topic" is a coarse test.

**Code.** `moelab/analysis.py::model_study`

**Further reading.** OLMoE (2409.02060); Mixtral (2401.04088).

### Mutual information (token class and topic)

**In plain English.** How much knowing a token's label tells you about which expert it went to. The label is its class (punctuation, digit, newline, function word, capitalised, word start, word piece, other) or its document's topic.

**How it is calculated.** Count (label, expert) pairs, treating each of a token's k experts as one pair; J = joint frequencies; MI = Σ J · ln(J / (P(label) · P(expert))); divide by the label entropy H(label) so classes and topics share one scale. Topic: a document gets a topic if its keyword count is at least 4 and at least twice the runner-up; others are ignored.

**Worked example.** Labels [0, 0, 1, 1] with experts [0, 0, 1, 1]: MI / H = 1.0 (the label fixes the expert); experts [0, 1, 0, 1]: 0.0 (no information); labels [0, 0, 0, 1] with experts [0, 0, 1, 1]: 0.384.

**What it tells you.** Specificity of routing. The upcycled model's layer-1 class MI is 0.41; topic MI rises in the last two layers (0.10–0.13). Class MI of the global-batch arms is 0.21 to 0.23 on the same measure.

**Where we use it.** README section 5; "Global-batch balancing (#8)" and "Hash routing (#10)" tables (token-class MI, topic MI); `results/full/ana_model_*.json`.

**Pitfalls.** A shuffled-label control is stored (`mi_class_shuffled`) because finite samples give non-zero MI by chance.

**Code.** `moelab/analysis.py::mutual_info`, `moelab/analysis.py::token_classes`, `moelab/analysis.py::doc_topics`

**Further reading.** OLMoE (2409.02060).

### Expert pruning (REAP-style score, frequency, random)

**In plain English.** Removing the experts that matter least and measuring how much the loss rises. Three rules decide which: how much an expert contributes, how often it is used, or at random.

**How it is calculated.** In each layer the round(fraction · E) lowest-scoring experts are masked (their selection score becomes −∞, so tokens take the next best experts); at least k experts remain. REAP-style score = mean over the tokens an expert receives of (gate weight × L2 norm of the expert's output). Frequency = number of tokens received. Random = random scores (3 seeds on public models).

**Worked example.** An expert receives 3 tokens with gate weights [0.5, 0.2, 0.3] and output norms [2, 1, 4]: REAP-style score = (0.5·2 + 0.2·1 + 0.3·4) / 3 = 0.8; frequency 3.

**What it tells you.** Redundancy. Removing 50% of experts by REAP score cost the upcycled model +0.022 (0.5%) and the from-scratch MoE +0.227. On OLMoE REAP-style pruning won at every share; on Qwen4 at 25% frequency pruning won, an observation, not a finding.

**Where we use it.** README section 5 (Pruning), "Public models (#30)", `results/public/`.

**Pitfalls.** The two score definitions differ in how much routing mass they remove (about five times more for REAP-style on Qwen4), a confound; random is measured over seeds, calibration-set noise was not.

**Code.** `moelab/analysis.py::model_study`, `moelab/deletion.py::expert_importance`, `moelab/hf_moe.py`

**Further reading.** REAP (router-weighted expert activation pruning), as described in `docs/learn/deletion-tuning-and-masking.md`; the paper is not in the local library.

### Super experts

**In plain English.** A handful of experts whose outputs reach extreme values and that matter far more than their share of the work suggests.

**How it is calculated.** The maximum absolute output value of each expert over a held-out batch (`maxabs`). Super experts = the 3 largest in the whole model. Their effect is the loss increase when they are masked, against masking 3 random experts (5 draws).

**Worked example.** From-scratch MoE: top-3 activations up to 2,464; masking them +0.0195; masking 3 random +0.0023 (range +0.0017 to +0.0030): about 8×.

**What it tells you.** Whether a few experts are load-bearing.

**Where we use it.** README section 5 "A few experts matter far more".

**Pitfalls.** One model, one batch.

**Code.** `moelab/analysis.py::model_study`

**Further reading.** The Super Experts report as cited in README Published claims (not in the local library).

### Wanda score

**In plain English.** A way to rank individual weights by importance: a weight is important if it is large and meets large inputs.

**How it is calculated.** score(i, j) = |W_ij| · ‖X_j‖₂ where X_j is the input channel j over calibration tokens. For an MoE, the input norm is taken only over the tokens routed to that expert (`routed=True`); a router-blind control uses every token. Per expert matrix, the lowest `round(eta · size)` scores are removed.

**Worked example.** Input norms [4, 0.4, 1, 3] and weights (input-major) rows [0.2, 0.9], [−1.0, 0.3], [0.5, −0.2], [0.1, 0.6]: scores [[0.8, 3.6], [0.4, 0.12], [0.5, 0.2], [0.3, 1.8]]; deleting the lowest 4 of 8 removes 0.12, 0.2, 0.3, 0.4.

**What it tells you.** Which weights can be zeroed with the least effect; here it also seeds deletion tuning's masks.

**Where we use it.** README "Deletion tuning on an MoE (#13)" (one-shot Wanda arms: no measurable change, at most 0.003).

**Pitfalls.** An expert with no calibration token falls back to weight magnitude alone.

**Code.** `moelab/deletion.py::wanda_score`, `moelab/deletion.py::keep_mask`

**Further reading.** `docs/learn/deletion-tuning-and-masking.md`; Deleting Weights in LLM Post-Training (2611.10866).

### Deletion tuning

**In plain English.** Instead of changing weights to fit new text, learn which weights to switch off. A trainable on/off score per weight is the only thing trained.

**How it is calculated.** Every targeted weight W (expert `w_gu` and `w_d`) gets a trainable logit G. In training the layer uses W · sigmoid(α · G), with α rising linearly from 1e2 to 1e3; at evaluation it uses the hard mask W · [G > 0]. G starts at ±0.03 (plus N(0, 0.01²)) according to the Wanda quantile η (so about a fraction η starts deleted). The loss is the language loss minus λ · ‖W̃‖² (λ = 1e-5); AdamW trains the logits only (mask lr 2e-3 or 5e-4).

**Worked example.** At α = 100 a kept weight (G = +0.03) is multiplied by sigmoid(3) = 0.953 and a deleted one (G = −0.03) by sigmoid(−3) = 0.047; at α = 1,000 these are about 1 and about 0.

**What it tells you.** Mask-only deletion tuning lowered the unseen-target loss by 0.699 (η = 1/32, 4.63% of expert weights deleted) and 0.663 (η = 1/2048, 1.23%) while off-domain loss rose by 0.204 and 0.160. One seed per arm, so inconclusive by the rule.

**Where we use it.** README "Deletion tuning on an MoE (#13)"; `results/deletion/v2/`.

**Pitfalls.** The mask freezes after about 100–200 steps; masks both gate|up and down, unstructured; an arm of the paper's recipe was not run.

**Code.** `moelab/deletion.py::DeletionTuner`, `moelab/deletion.py::train_deletion`

**Further reading.** The Surprising Effectiveness of Deleting Weights in LLM Post-Training (2611.10866).

### Eta (deletion fraction)

**In plain English.** The share of weights that start out deleted in deletion tuning (and that one-shot Wanda removes).

**How it is calculated.** η = 1/32 (3.125%) or 1/2048 (0.049%); per expert matrix, round(η · size) weights are removed.

**Worked example.** A gate|up expert matrix has 384 × 256 = 98,304 weights: η = 1/32 removes round(98,304 / 32) = 3,072.

**What it tells you.** The sparsity target. Training decides the final share (4.63% at η = 1/32; the paper's η is 64× smaller).

**Where we use it.** "Deletion tuning on an MoE (#13)".

**Pitfalls.** The logit noise puts some kept weights below zero, so η = 1/2048 started at 0.18% deleted.

**Code.** `moelab/deletion.py::keep_mask`

**Further reading.** 2611.10866.

### One-shot vs trained

**In plain English.** One-shot: remove weights or experts using a score and stop. Trained: remove them and then train something (survivors, or a mask).

**How it is calculated.** One-shot Wanda and one-shot REAP expert deletion apply a score and measure loss. Trained: REAP deletion followed by training the survivors (lr 5e-5), deletion tuning (mask), or full fine-tuning (lr 2e-4), 400 steps.

**Worked example.** One-shot arms changed either loss by at most 0.003; trained REAP survivors changed the target by −0.844.

**What it tells you.** Whether a removal rule hurts by itself (no) and whether training can then exploit the freed capacity (yes, with forgetting).

**Where we use it.** "Deletion tuning on an MoE (#13)" table.

**Pitfalls.** Different learning rates per arm, so no ranking.

**Code.** `moelab/deletion_exp.py`

**Further reading.** `docs/learn/deletion-tuning-and-masking.md`.

### Full fine-tuning

**In plain English.** Training every weight of the model on new data, as opposed to training a mask or a few weights.

**How it is calculated.** All weights trained with AdamW at lr 2e-4 for 400 steps of 24 × 1,024 tokens, global clip 1.0.

**Worked example.** 400 steps × 24 × 1,024 tokens = 9,830,400 tokens.

**What it tells you.** The upper reference for adaptation here: Δtarget −1.010 and off-domain +0.535.

**Where we use it.** "Deletion tuning on an MoE (#13)".

**Pitfalls.** Still improving at the last step; one seed.

**Code.** `moelab/deletion.py::full_finetune`

**Further reading.** 2611.10866.

### Jaccard overlap

**In plain English.** How similar two sets are: shared members divided by all members.

**How it is calculated.** |A ∩ B| / |A ∪ B| of the deleted-weight sets of two masks (1.0 if both delete nothing).

**Worked example.** A = {1, 2, 3}, B = {2, 3, 4}: 2 / 4 = 0.5.

**What it tells you.** Routed and router-blind Wanda masks overlap 0.84 and 0.83: calibration on routed tokens changes only a few weights.

**Where we use it.** "Deletion tuning on an MoE (#13)".

**Pitfalls.** Depends on the deletion fraction.

**Code.** `moelab/deletion.py::deleted_jaccard`

**Further reading.** Any statistics reference.

### Spearman correlation

**In plain English.** How well two lists agree in ranking, from −1 (opposite) to 1 (same order).

**How it is calculated.** The Pearson correlation of the ranks. In deletion tuning: per layer, between each expert's deleted fraction and its load on the target text, then the mean over layers.

**Worked example.** Ranks [1, 2, 3, 4] against [1, 3, 2, 4]: 0.8.

**What it tells you.** Experts that see more target tokens lose more weights (mean 0.47 and 0.42).

**Where we use it.** "Deletion tuning on an MoE (#13)".

**Pitfalls.** Rank-based: ignores magnitudes.

**Code.** `moelab/deletion.py::spearman`

**Further reading.** Any statistics reference.

## 8. Serving studies

### k at serving

**In plain English.** Running a model trained with top-k = K using fewer experts k' per token at inference, to save compute.

**How it is calculated.** Take the first k' of the K chosen experts and reweight: `renorm` w = g / Σ of the k' scores; `orig_mass` w = g / S_K (the sum of the original K scores); `none` w = g; all times route_scale. Δ val loss is measured against k' = K on 2M held-out tokens.

**Worked example.** K = 3, scores g = [0.5, 0.3, 0.1], k' = 2: renorm [0.625, 0.375]; orig_mass [0.556, 0.333]; none [0.5, 0.3].

**What it tells you.** k' = 6 of 8 costs +0.008 to +0.028; k' = 2 costs +0.18 to +0.72 (a counted loss). k' = 4 depends on how the model was balanced.

**Where we use it.** README "Placement and serving studies (#26, #27)" (#27a).

**Pitfalls.** `none` was far worse; the denominator choice has no consistent winner among the other two.

**Code.** `moelab/serving_study.py::serve_route`

**Further reading.** HF MoE handbook section 4.1.

### Expert quantisation (int8, int4, MXFP4)

**In plain English.** Storing expert weights with fewer bits and measuring how much loss that costs. Here the rounding is simulated ("fake" quantisation): weights are rounded, then the normal bf16 kernels run.

**How it is calculated.** Groups of 32 consecutive weights share a scale. int8: scale = absmax / 127, round, clip to ±127. int4: scale = absmax / 7, round, clip to −8 … 7. MXFP4: values from the E2M1 grid {0, 0.5, 1, 1.5, 2, 3, 4, 6} with a shared power-of-two scale 2^(floor(log2 absmax) − 2), nearest grid point, clipped at 6.

**Worked example.** One group of 4: [0.9, −0.3, 0.1, 0.5]. int8 → [0.9, −0.2976, 0.0992, 0.5031]; int4 → [0.9, −0.2571, 0.1286, 0.5143]; MXFP4 (scale 0.125) → [0.75, −0.25, 0.125, 0.5] (the maximum 0.9 is clipped to 6 × 0.125 = 0.75).

**What it tells you.** int8 changed loss by at most 0.0000; int4 and MXFP4 by +0.0007 to +0.0054, far below the 0.09 threshold. No cost detected is not zero cost.

**Where we use it.** README "Low-bit experts (#27b)".

**Pitfalls.** Fake quantisation is not a real low-bit kernel; 2M held-out tokens and loss only.

**Code.** `moelab/serving_study.py::fake_quant`, `moelab/serving_study.py::quantise_model`

**Further reading.** HF MoE handbook section 4.2; `docs/learn/fp8-fp4-experts.md`.

### FP8 e4m3 and block scales

**In plain English.** An 8-bit floating-point format (4 exponent bits, 3 mantissa bits) used by some released models, with a separate scale for each block of weights to bring them into range.

**How it is calculated.** e4m3 has a largest finite value of 448. A weight is stored as a fp8 value times a per-block scale: dequantised = w_fp8 · scale_inv(block), applied per block (e.g. a 2 × 2 block here, larger in real models). Qwen4-35B-A3B-FP8 stores its experts this way, with router and attention in bf16.

**Worked example.** w = [[1, 2, 3, 4], [5, 6, 7, 8]] in e4m3 with block (2, 2) and scales [0.5, 2.0] → [[0.5, 1, 6, 8], [2.5, 3, 14, 16]].

**What it tells you.** Dequantisation adds error (about 0.4% per block when the scales are cast to bf16; one checked expert showed 3.25% relative difference in output), which can matter for scores computed from the outputs.

**Where we use it.** README "Public models (#30)" (Qwen4-35B-A3B-FP8); `docs/learn/fp8-fp4-experts.md`.

**Pitfalls.** The bf16 version of Qwen4 was not tried.

**Code.** `moelab/hf_moe.py::dequantize_block_fp8`

**Further reading.** HF MoE handbook section 4.2.

### Routing replay

**In plain English.** Forcing the model to use experts recorded from an earlier pass, so any change in the loss is due to something other than the routing.

**How it is calculated.** A `Replay` object holds per-layer queues of expert indices; each routed batch consumes the next N rows, and the weights still come from the current router scores.

**Worked example.** Record the top-8 of a fp32 router at batch 16; replay it under a bf16 router: the sets are identical by construction, so zero flips (not reported as a result).

**What it tells you.** A determinism tool: it isolates how much of a loss change comes from routing flips.

**Where we use it.** "Routing flips (#27c)" in README.

**Pitfalls.** "Zero flips" under replay is true by construction.

**Code.** `moelab/serving_study.py::Replay`

**Further reading.** HF MoE handbook section 4.5 (RL routing).

## 9. Experiments, controls and reproducibility

### Arm

**In plain English.** One named configuration of a run: the unit that appears as a row in the README tables.

**How it is calculated.** A dict of settings (`cfg`) in `moelab/experiments.py` or `moelab/arms/*.py`, run by `moelab/train.py::run`. Suffix `-s1` means seed 1.

**Worked example.** `up-slice` = conversion by slicing; `bal-bias-s1` = the `bal-bias` recipe with seed 1.

**What it tells you.** Names are stable keys for results (`results/full/run_<name>.json`) and logs.

**Where we use it.** Everywhere.

**Pitfalls.** The same arm name may appear under more than one section.

**Code.** `moelab/experiments.py`, `moelab/arms/sweeps.py::runs`

**Further reading.** README "Repository".

### Dense control

**In plain English.** The dense model that the MoE is compared against, trained in the same way.

**How it is calculated.** `dense-cont`: the 50M dense checkpoint continued 50 → 100M with the same restart (re-warm) as every conversion. `dense-full`: trained 0 → 100M straight through, no restart. `dense-wide`: dense with an 8× wider FFN (equal to the MoE's total parameters, 3.4× its compute).

**Worked example.** `dense-cont` 4.0308 and `dense-full` 4.0288: the restart costs 0.002.

**What it tells you.** Whether a conversion beats just continuing the dense model on the same tokens (best: `up-shared`, +0.0057 behind).

**Where we use it.** README section 2 table.

**Pitfalls.** A comparison is meaningless until both sides are tuned (README section 2, point 7).

**Code.** `moelab/experiments.py::seam_runs`

**Further reading.** README section 2.

### Calibration set and held-out set

**In plain English.** The calibration set is the text used to fit a score or a placement; the held-out set is separate text used to evaluate it. Mixing the two would inflate the result.

**How it is calculated.** Own models: held-out = 2M tokens from documents separate from the training windows. Public models: 64 calibration sequences and 512 held-out sequences of 2,048 tokens (1,048,576 held-out tokens). Deletion tuning: WikiText-103 train for tuning, disjoint articles for validation.

**Worked example.** 512 × 2,048 = 1,048,576 held-out tokens.

**What it tells you.** Whether a method generalises: greedy placement fitted on 64 calibration sequences cut the excess 4.24× on held-out text.

**Where we use it.** README "Public models (#30)", "Placement and serving studies (#26, #27)", "Deletion tuning on an MoE (#13)".

**Pitfalls.** Calibration-set noise was not measured; "cross-domain" uses coarse keyword labels.

**Code.** `moelab/hf_moe.py`, `moelab/ep_study.py::domain_counts`

**Further reading.** README "Public models (#30)".

### Scoreboard verdicts for non-loss studies

**In plain English.** Not every study can use the loss rule. Systems and evaluation-only studies have their own thresholds for wins, loses and inconclusive.

**How it is calculated.** Expert parallelism: "loses" for EP speed means more than 10% throughput drop; "wins" for collapsed against balanced means at least 1.5× slower collapsed; "loses" for overlap means slower in every paired run. Dispatch: effect size against repeat ranges (non-overlapping ranges). Public models: a pruning score "wins" if below the lowest of 3 random seeds by more than their spread; placement "wins" if greedy cuts the excess (max/mean − 1) by at least 2×.

**Worked example.** EP = 8 against EP = 1 on the small shape: 93,340 vs 138,820 tokens/s/GPU is −33% → loses. Large shape: +4% → inside ±10% noise, not a gain.

**What it tells you.** Which rule produced a chip in the scoreboard.

**Where we use it.** README "Part II" paragraph on verdicts, "Phase-2b rows", `tools/export_phase2.py`.

**Pitfalls.** The thresholds are conventions of this repo, not statistical tests.

**Code.** `tools/export_phase2.py::build_scoreboard`

**Further reading.** README "Part II · Phase-2 studies".

### Claims checker

**In plain English.** A test that every number quoted in the README equals the number in the result file behind it.

**How it is calculated.** `docs/claims.yaml` lists claims: text, results file and key (or a glob and an aggregate), a format, optional scale, prefix and suffix. The README must contain the text, and prefix + format(value × scale) + suffix must equal that text. Short texts (under 4 characters) must name a context (a README heading or a quoted anchor).

**Worked example.** Claim `val100-dense-cont`: file `results/full/run_dense-cont.json`, key `final_val`, format `.4f` → "4.0308".

**What it tells you.** That the README prose cannot drift from the data.

**Where we use it.** CI (`python tools/check_numbers.py`).

**Pitfalls.** It checks quoted numbers only; a new number must be added to `docs/claims.yaml` first.

**Code.** `tools/check_numbers.py`

**Further reading.** `CONTRIBUTING.md`.

### Results immutability

**In plain English.** Published results, logs, figures and papers are never edited; they can only be added to.

**How it is calculated.** `results/MANIFEST.sha256` lists the sha256 of every file in `results/full`, `logs/full` and `figures`; `python tools/make_manifest.py --check` fails if a listed file changed or disappeared. In pull requests the guards fail on any modified, deleted or renamed file under `results/`, `logs/`, `figures/` or `papers/`, and on a deleted notebook. `tools/check_no_removal.py` fails if a README heading, README image or a section id of the companion page is removed.

**Worked example.** Adding `results/studies/new.json` passes; editing a byte of `results/full/run_dense-cont.json` fails the manifest check.

**What it tells you.** That a number you saw before still reads the same.

**Where we use it.** `.github/workflows/guards.yml`.

**Pitfalls.** Superseded work is kept and labelled (deletion tuning v1, placement v1) rather than removed.

**Code.** `tools/make_manifest.py`, `tools/check_no_removal.py`

**Further reading.** `CONTRIBUTING.md`.

### Dense-first layers

**In plain English.** Making the first layer (or a few layers) an ordinary dense feed-forward block and only the later layers MoE.

**How it is calculated.** `moe_layers` lists which layers are MoE; the others use a dense SwiGLU of width 1,024 so the active size matches. `df-1`: layers 1–11 MoE; `df-3`: layers 3–11; `df-alt`: layers 1, 3, 5, 7, 9, 11.

**Worked example.** `df-1`: 11 MoE layers + 1 dense; total parameters fall because the dense layer replaces 64 experts with one.

**What it tells you.** All three layouts were lower than the all-MoE baseline on both seeds (−0.078 / −0.129, −0.065 / −0.088, −0.051 / −0.075) with fewer parameters and more throughput, but each had a seed under 0.09: inconclusive.

**Where we use it.** README "Dense-first layers (#19)".

**Pitfalls.** `df-alt` seed 1 ran on an H200, so its speed and memory are not comparable.

**Code.** `moelab/arms/sweeps.py::DENSE_FIRST`, `moelab/model.py::Block`

**Further reading.** `docs/learn/dense-first-layers.md`; HF MoE handbook section 3.5.

### Public-model evaluation

**In plain English.** Running this repo's analyses on released MoE models (OLMoE-1B-7B, Qwen4-35B-A3B) without training them, to check whether findings at 21M active parameters hold at scale.

**How it is calculated.** Hooks on each MoE block record the router's top-k experts, gate weights and entropy over 64 calibration sequences and 512 held-out sequences of 2,048 tokens; pruning, placement and statistics are computed from them. Only statistics are published, no weights or text.

**Worked example.** OLMoE: 16 layers × 64 experts, top-8, loss 2.1488 nats (perplexity 8.57); Qwen4: 40 layers × 256 experts, top-8, loss 2.1979.

**What it tells you.** Both are far from the evenly-used regime of the small models: MaxVio 1.20 (OLMoE) and 6.12 (Qwen4).

**Where we use it.** README "Public models (#30)"; `results/public/`.

**Pitfalls.** One checkpoint, one calibration set; Qwen4 uses the FP8 checkpoint; the issue stays open.

**Code.** `moelab/hf_moe.py`, `tools/public_report.py`

**Further reading.** OLMoE (2409.02060); `docs/learn/public-moe-analyses.md`.

### Routing settling

**In plain English.** How early in training the experts a token uses reach the choices they will make at the end.

**How it is calculated.** At each saved evaluation, the share of a token's chosen experts that are also in its final choice set (any match); chance = k / E; settled = (agree − chance) / (1 − chance).

**Worked example.** k = 8, E = 64: chance 0.125. At agree = 0.30: settled = (0.30 − 0.125) / 0.875 = 0.2.

**What it tells you.** At the first evaluation (2.5–5% of a run) only 4–22% of the routing above chance matched the final routing; 0.8–0.9 just before the end.

**Where we use it.** README section 5 "Routing settles slowly here" (OLMoE reports 60% after 1% of 5T tokens).

**Pitfalls.** Counted in tokens, not in fraction of training, the two are consistent.

**Code.** `moelab/analysis.py::settle`

**Further reading.** OLMoE (2409.02060).

## 10. Newer techniques (implemented; ReMoE run, the rest not run yet)

### ReMoE (ReLU routing)

**In plain English.** Replace softmax-then-top-k by a ReLU: an expert is active for a token when its logit is positive, so the number of active experts varies per token and the choice is smooth. Implemented here; the two training runs have been done, and the loss is inconclusive (both gaps are under 0.09, and the sparsity target was also missed on one seed; README, "ReMoE: ReLU routing (#15)").

**How it is calculated.** Gate g_e = ReLU(logit_e) and layer output = route_scale · Σ_e g_e · expert_e(x). Sparsity is steered towards 1 − k/E by the loss term λ · L_reg, with L_reg = mean over tokens of Σ_e f_e g_e and f_e = E / (k · N) · (number of tokens with g_e > 0), which carries no gradient (`relu_lb`; plain L1 with `relu_lb=False`). The coefficient adapts: λ ← λ · α^sign(target − sparsity), with λ starting at `relu_lambda0` = 1e-8 and α = `relu_alpha` = 1.2.

**Worked example.** Logits [1.2, −0.4, 0.3, −2.0, 0.8] give gates [1.2, 0, 0.3, 0, 0.8]: 3 of 5 active. Two tokens, three experts, k = 1, gates [[1, 0, 2], [0, 0, 3]]: active counts [1, 0, 2], f = [1.5, 0, 3], L_reg = (1.5 · 1 + 3 · 2 + 3 · 3) / 2 = 8.25; the plain L1 value is 3.0.

**What it tells you.** A run is on target when the achieved sparsity (`curve['sparsity']`) sits within 0.05 of 0.875 over the last third of training, from 19.99M tokens (32 of the 92 log points; a pre-declared tolerance, not a published one); the loss is then compared at roughly equal average compute. A gate that is closed for every token gets no gradient and cannot be reopened by lowering λ. In the two runs the last-third sparsity was 0.929 and 0.916, λ sat at its floor of 1e-30 from 13.4M tokens, and 370 and 322 of 768 experts were dead at the last log.

**Where we use it.** `router='relu'` in `moelab/moe.py`; arms `rt-relu` and `rt-relu-s1` (wave `relu`, #15), run once (logged USD 1.53 for the pair): Δval +0.085 / +0.063 against `bal-bias`, **inconclusive**: both gaps are under 0.09, and the sparsity target was also missed on seed 0 (0.929 against the 0.875 ± 0.05 band); MaxVio 26.033 / 17.178 against 1.215 / 1.707, a mechanism change of more than 2x in the worse direction; README section "ReMoE: ReLU routing (#15)"; `docs/learn/soft-moe-and-remoe.md`.

**Pitfalls.** The achieved sparsity of a 915-step run is not guaranteed: on a CPU toy with random tokens the controller overshot for several seeds. Equal average sparsity is not equal per-token compute. `router='relu'` does not support capacity, groups, force_even, z-loss, bias or aux balancing, `capture`, or `monitor=True`.

**Code.** `moelab/moe.py::relu_reg`, `moelab/moe.py::relu_lambda_update`

**Further reading.** ReMoE (2412.14711) section 3; `docs/learn/soft-moe-and-remoe.md`.

### Soft MoE

**In plain English.** Instead of choosing experts, every expert slot receives a weighted average of all tokens and every token receives a weighted average of all slot outputs, so nothing is selected and everything is smooth. It mixes tokens across positions, so it leaks the future in a causal language model.

**How it is calculated.** With logits L of shape [tokens, slots]: slot input X~_s = Σ_t softmax over tokens of L[:, s] · x_t; slot output Y~_s = expert(X~_s); token output y_t = Σ_s softmax over slots of L[t, :] · Y~_s. The reference `soft_moe_forward(..., causal=True)` restricts the token softmax to positions j ≤ t, at the price of running every expert on [tokens, slots] inputs.

**Worked example.** Tokens [1, 0], [0, 1], [1, 1] with logits equal to the tokens give slot inputs [0.8446, 0.5777] and [0.5777, 0.8446]. Change only the third token to [5, −3]: slot 0 becomes [4.8957, −2.9201], and the output at the first position moves from [0.7728, 0.6495] to [3.6682, −1.9514] although no earlier token changed.

**What it tells you.** The leak is the finding: perturbing only later tokens changes earlier outputs, which a standard causality check catches. No model was trained, so no loss effect is claimed.

**Where we use it.** `moelab/softmoe.py` and `tests/unit/test_soft_moe.py` (reference code and leakage tests only, **no training arm**, #15); `docs/learn/soft-moe-and-remoe.md`.

**Pitfalls.** The prefix-restricted variant is causal but its expert work grows with the sequence length; it is a diagnostic, not an efficient layer, and nothing here says it trains well.

**Code.** `moelab/softmoe.py::soft_moe_forward`

**Further reading.** From Sparse to Soft Mixtures of Experts (2308.00951) section 6; `docs/learn/soft-moe-and-remoe.md`.

### Mixture-of-Depths (MoD)

**In plain English.** In a MoD block only the top fraction of tokens of each sequence go through attention and the feed-forward network; the rest skip the block along the residual path. It saves compute along depth, where an MoE saves it along width.

**How it is calculated.** A router scores each token; the top c = floor(capacity · T) tokens (at least 1) are processed and added as r · f(x) with r the router score, so the router gets gradient only through r. Evaluation cannot use the top-c of a whole sequence (it looks ahead), so the arms use a causal predictor (a small MLP trained with a binary cross-entropy) or a score threshold (`mod_eval`); the non-causal top-c is kept as a reference to measure the mismatch.

**Worked example.** Scores [0.9, 0.2, 0.6, 0.1] with capacity 50% give c = 2: tokens 0 and 2 are processed, tokens 1 and 3 are copied through unchanged. At 12.5% capacity a 1,024-token sequence processes 128 tokens.

**What it tells you.** The claim is equal loss at fewer FLOPs, so the deciding comparison is loss at equal FLOPs against a FLOP-matched baseline of the same seed; at equal tokens a same-loss result means about 27% fewer FLOPs per token.

**Where we use it.** `moelab/mod.py`; arms `mod-c125`, `mod-c125-s1`, `mod-moe-c125`, `mod-moe-c125-s1` and the references `mod-ref-dense-s1`, `mod-fm-dense`, `mod-fm-moe` (waves `mod`, `mod-refs`, USD 2.3 to 2.8 in total, **not run yet**, #14); `docs/learn/mixture-of-depths.md`.

**Pitfalls.** The router gate is the raw score (not near 1 at initialisation), so early training may differ from a plain block. The speed gain is smaller than the FLOP saving because gathered tokens make irregular shapes. MoD cannot be combined with expert choice, ReLU routing or `monitor=True`.

**Code.** `moelab/mod.py::select_topk`, `moelab/mod.py::mod_k`

**Further reading.** Mixture-of-Depths (2404.02258); `docs/learn/mixture-of-depths.md`.

### StableMoE router freeze

**In plain English.** Stop training the router after a set number of tokens so routing stops changing and the experts can settle. Only the freeze is implemented here, not the paper's distilled-router stage.

**How it is calculated.** `router_freeze_tokens` = N: every MoE router (and, by default, its selection bias) trains for the first ceil(N / tokens per step) steps and never again; it gets no gradient, so no optimiser step, momentum or weight decay reaches it.

**Worked example.** At 32,768 tokens per step, freezing at 6M tokens happens at step ceil(6,000,000 / 32,768) = 184; at 15M tokens at step 458; 0 means never.

**What it tells you.** The effect is read as a fall in routing fluctuation after the freeze, next to the loss. The router reads the hidden state, which keeps changing, so frozen router weights do not make the chosen experts constant: the fluctuation falls but need not reach zero.

**Where we use it.** `moelab/stablemoe.py`; arms `stable-ctl`, `stable-f6m`, `stable-f15m` (each with `-s1`, wave `stablemoe`; the minimal slice `stable-f6m` plus `mtp-d1` is USD 2.6 to 3.1, **not run yet**, #16); `docs/learn/stablemoe-and-mtp.md`.

**Pitfalls.** A frozen router cannot adapt to a data shift. With ReLU routing the freeze also holds the λ controller, and `router_freeze_bias=False` is rejected there.

**Code.** `moelab/stablemoe.py::freeze_step`, `moelab/stablemoe.py::freeze_routers`

**Further reading.** StableMoE (2204.08396); `docs/learn/stablemoe-and-mtp.md`.

### Routing fluctuation

**In plain English.** The share of tokens whose experts changed between two moments of training, measured on the same fixed batch of tokens. It says how much routing is still churning.

**How it is calculated.** `routing_fluctuation(a, b, mode)` on chosen-expert arrays [..., N, k]. Set mode: the share of tokens whose set of k experts differs. Slot mode: the mean of 1 − |A ∩ B| / k, the share of a token's experts that were replaced. Order inside a token does not matter.

**Worked example.** k = 2, expert pairs {0, 1} → {1, 0}, {2, 3} → {2, 6}, {4, 5} → {7, 8}: set fluctuation 2/3 (the first pair is the same set), slot fluctuation (0 + 0.5 + 1) / 3 = 0.5.

**What it tells you.** A falling curve means routing is settling. For the StableMoE arms it is the mechanism metric: it counts only if it changes at least 2x on both seeds.

**Where we use it.** `track_churn=True` logs it between consecutive probes (`evals.churn`, `evals.churn_slot`); the `bal-bias` and `bal-bias-s1` traces can serve as the control. Not run yet (#16). Related and already measured: the routing-settling analysis (README section 5).

**Pitfalls.** It is rejected for expert choice and ReLU routing (no fixed top-k per token). It needs a probe batch; it measures routing, not quality.

**Code.** `moelab/stablemoe.py::routing_fluctuation`, `moelab/stablemoe.py::churn_series`

**Further reading.** StableMoE (2204.08396); `docs/learn/stablemoe-and-mtp.md`.

### Multi-token prediction (MTP)

**In plain English.** Add small extra heads that predict the token after next (and further), giving each position a denser training signal at an extra training cost. Only the main loss is compared across runs.

**How it is calculated.** `mtp_depth` = D heads; head k takes the depth k − 1 hidden state at position i and the embedding of token t_(i+k), concatenates their RMS-normalised forms, projects to the model width, runs one causal block, applies its own final norm and predicts t_(i+k+1) with the tied output matrix. Total loss = main + aux + λ · mean over heads of the head losses (`mtp_weight` = λ).

**Worked example.** Main loss 4.00 and head loss 4.60: λ = 0.3 gives 4.00 + 0.3 · 4.60 = 5.38; λ = 0.1 gives 4.46.

**What it tells you.** If it works, the main loss is lower at equal tokens; the price here is about +44% training FLOPs per head in this small model (the output head is as large as the trunk's non-embedding weights), and +57% for one head and +114% for two for the arms as configured, because their chunked head loss recomputes the logits in backward (see `docs/learn/stablemoe-and-mtp.md`), against the handbook's 7% to 37% for much larger models.

**Where we use it.** `moelab/mtp.py`; arms `mtp-d1`, `mtp-d2`, `mtp-d1-w01` (each with `-s1`, wave `mtp`, USD 5.4 to 6.3; with the freeze arms all 12 runs are USD 8.4 to 9.9; **not run yet**, #16).

**Pitfalls.** The cost is analytic, not measured. The logged `loss` is the main loss only. The heads' loss is chunked (`mtp_ce_chunk`) to limit memory.

**Code.** `moelab/mtp.py::combine`, `moelab/mtp.py::shift`

**Further reading.** DeepSeek-V3 (2412.19437); `docs/learn/stablemoe-and-mtp.md`.

### Router soft-cap

**In plain English.** Squash the router logits with a tanh so none can exceed a chosen size, which keeps the softmax from saturating. Implemented here as an option; not run.

**How it is calculated.** logit ← cap · tanh(logit / cap) (`router_softcap` = cap, 0 = off), applied after any logit normalisation and before the score function, in the router's own precision.

**Worked example.** With cap 30, logits 5, 30 and 100 become 4.954, 22.848 and 29.924: large values are bounded, small ones barely move.

**What it tells you.** It matters only if logits reach the cap: the arm `rn-softcap-3` (cap 3) binds once the top logits exceed about 2, whereas Grok's 30 acts far later, so it may come out as a null result.

**Where we use it.** `router_softcap` in `moelab/moe.py`; arm `rn-softcap-3` (wave `router-numerics`: 16 runs, about USD 5.4 to 5.5 for the wave, **not run yet**, #21); `docs/learn/router-numerics.md`.

**Pitfalls.** Rejected for hash routing and ignored by the forced-even control; `serving_study.serve_route` refuses it.

**Code.** `moelab/moe.py::MoE._shape_logits`

**Further reading.** Grok-style soft-capping (see `docs/learn/router-numerics.md`).

### Router input and logit normalisation

**In plain English.** Two ways to make the router's inputs better behaved: rescale the token vector the router sees, or standardise each token's logits over the experts. The experts still read the unmodified token.

**How it is calculated.** Input normalisation (`router_in_norm`): x / sqrt(mean(x²) + 1e-6), parameter-free. Logit normalisation (`logit_norm` = s): s · (l − mean over experts) / sqrt(variance + 1e-6) per token (Skywork-style gating-logit normalisation; the factor 1.0 is this repo's choice, not a published value).

**Worked example.** Input [3, 4] has mean square 12.5, so the router sees [0.8485, 1.1314]. Logits [1, 2, 3, 4] with s = 1 become [−1.3416, −0.4472, 0.4472, 1.3416].

**What it tells you.** Input normalisation makes the router insensitive to the scale of x; logit normalisation fixes a flat gate by giving every token the same logit spread. Whether either changes the loss is what the arms test.

**Where we use it.** `router_in_norm`, `logit_norm` in `moelab/moe.py`; arms `rn-innorm` and `rn-lognorm` (wave `router-numerics`, **not run yet**, #21); `docs/learn/router-numerics.md`.

**Pitfalls.** Gemma's learned input scale is not included. Both are rejected for hash routing and ignored by the forced-even control.

**Code.** `moelab/moe.py::MoE._router_input`, `moelab/moe.py::MoE._shape_logits`

**Further reading.** Skywork-MoE (2406.06563); `docs/learn/router-numerics.md`.

### Raw vs renormalised gates

**In plain English.** After the router picks k experts, either use their scores as they are (raw) or divide them by their sum so they add up to 1 (renormalised). The choice sets how large the layer's output is.

**How it is calculated.** Renormalised: w_i = s_i / Σ over the chosen of s_j (`norm_topk=True`, the default); raw: w_i = s_i (`norm_topk=False`); both are then multiplied by `route_scale`. Expert-choice arms always use raw gates.

**Worked example.** Softmax over logits [2, 1, 0, −1], top-2: raw gates [0.6439, 0.2369] add up to 0.8808; renormalised gates are [0.7311, 0.2689], adding up to 1.

**What it tells you.** Over 64 experts the raw top-8 softmax weights add up to much less than 1, so a raw-gate model's layer output is several times smaller than a renormalised one's. A comparison of expert choice against a renormalised token-choice baseline therefore mixes two effects, which is why the control arms `ec-ctl-k8` and `ec-ctl-k16` use raw gates.

**Where we use it.** `norm_topk` in `moelab/moe.py`; arms `rn-nonorm` (#21, **not run yet**) and `ec-ctl-k8`, `ec-ctl-k16`, `ec-cf1`, `ec-cf2` (#11, run: the gate convention alone, `ec-ctl-k8` against `bal-aux-1e-3`, **loses** by +0.230 / +0.093). See also [Normalised top-k and routed scaling factor](#normalised-top-k-and-routed-scaling-factor).

**Pitfalls.** With renormalisation and k = 1 the single weight is exactly 1 and the router gets no language-loss gradient. The monitoring statistics renormalise first, so they do not see the difference.

**Code.** `moelab/moe.py::MoE.route`

**Further reading.** `docs/learn/router-numerics.md`, `docs/learn/expert-choice.md`.

## 11. Monitoring metrics (issue #23, partly run)

### MaxVio scopes (micro-batch and per-sequence)

**In plain English.** MaxVio counted over one forward call (micro-batch scope) and over each sequence separately (per-sequence scope), reported as mean, 95th percentile and maximum. It shows whether a batch that looks balanced hides sequences that use few experts.

**How it is calculated.** `maxvio_by_scope(idx, B, T, E)`: micro-batch = MaxVio of the counts over all B · T tokens; per sequence = MaxVio of the counts over each sequence's T tokens (B numbers). `summarize` returns (mean, p95, max) with linear interpolation for p95.

**Worked example.** Two sequences of two tokens, k = 2, E = 4: sequence 0 picks {0, 1} twice, sequence 1 picks {2, 3} twice. Micro-batch counts [2, 2, 2, 2] give MaxVio 0.0; per-sequence counts [2, 2, 0, 0] and [0, 0, 2, 2] give 1.0 each. For the values 0 to 10: mean 5.0, p95 9.5, max 10.0.

**What it tells you.** Read each against its own noise floor. Global-batch balancing (#8) allows a low micro-batch value with a high per-sequence value on purpose.

**Where we use it.** Logged as `mon_mv_mb_*` and `mon_mv_seq_*` when `monitor=True`. Measured once, in `mon-ref` (30M tokens, seed 0, #23; numbers in `results/full/ana_mon_ref.json`): micro-batch MaxVio (layer mean of the per-call mean) 4.761 at the first logged row and 0.289 at the last, per-sequence mean 5.884 and 1.152, and the worst layer's per-sequence maximum 7.000 and 6.047. The window MaxVio of the same run is 3.343 and 0.214 (not the same scale; see [MaxVio](#maxvio)).

**Pitfalls.** Not on the same scale as the 10-step window MaxVio. Logged as None for expert-choice training; `enable_monitor` refuses ReLU and MoD models.

**Code.** `moelab/metrics.py::maxvio_by_scope`, `moelab/metrics.py::summarize`

**Further reading.** `docs/learn/monitoring-metrics.md`, item 1.

### MaxVio noise floor

**In plain English.** The MaxVio that perfectly random routing reaches by sampling alone. A measured MaxVio means little until it is compared with this.

**How it is calculated.** `maxvio_noise_floor(N, E, k)` = sqrt(2 ln E) · sqrt((1 − k/E) / (N k / E)): each expert's count is binomial, and the maximum of E roughly Gaussian counts exceeds the mean by about sqrt(2 ln E) standard deviations.

**Worked example.** E = 4, k = 2, N = 100: p = k / E = 0.5, relative deviation sqrt((1 − p) / (N p)) = sqrt(0.5 / 50) = 0.1, sqrt(2 ln 4) = 1.6651, so the floor is 0.1665. For E = 64, k = 8: 0.238 for the 1,024 tokens of one sequence, 0.042 for 32,768 tokens.

**What it tells you.** A router near the floor is as balanced as chance allows. The forced-even control `sh-forced-even` logged 0.013 where the formula gives 0.013 for a 10-step window of 327,680 tokens.

**Where we use it.** `monitoring.uniform_control_probe` returns the floors for both scopes. In `mon-ref`'s last evaluation probe (4 validation windows, 4,096 tokens) the formula gives 0.119 at the micro-batch scope and 0.238 per sequence; forced-uniform routing on the same windows read 0.097 and 0.199 (layer means) and the learned router 0.564 and 0.978. The monitored forced-uniform training run `mon-forced-even` is **not run yet** (#23).

**Pitfalls.** A rough upper estimate: the Gaussian extreme-value step overstates the sampled maximum by up to about 27% at a few hundred assignments per expert (N = 256, E = 16, k = 4: formula 0.255, simulated about 0.20) and by about 20% at 32,768 tokens. A balancer that uses the batch it routes (the same-batch quantile solver) can go below it.

**Code.** `moelab/metrics.py::maxvio_noise_floor`

**Further reading.** `docs/learn/monitoring-metrics.md`, item 13.

### Selected-weight statistics

**In plain English.** What the k gate weights of a token look like: how concentrated they are across the chosen experts (largest weight, entropy, largest over second-largest, root-mean-square).

**How it is calculated.** With q = w / Σ w (renormalised), averaged over tokens: max q = max_j q_j; entropy = −Σ q_j ln q_j; Max1/Max2 = q_(1) / q_(2) (None for k = 1); RMS = sqrt(Σ q_j²). The even mix gives max q = 1/k, entropy ln k, Max1/Max2 = 1, RMS = 1/sqrt(k).

**Worked example.** Weights [2, 1, 1] give q = [0.5, 0.25, 0.25]: max q 0.5, entropy 1.0397, Max1/Max2 2.0, RMS 0.6124.

**What it tells you.** Max q near 1 means one expert does the work of k; near 1/k means an even mix. A trained router should sit between the uniform reference and one-expert-takes-all.

**Where we use it.** `mon_q_max`, `mon_q_ent`, `mon_q_max1_max2`, `mon_q_rms` with `monitor=True`. Measured once, in `mon-ref`: max q 0.127 at the first logged row (uniform reference 0.125) and 0.207 at the last; entropy of q 2.079 and 1.981 (reference 2.079); Max1/Max2 1.009 and 1.177; RMS 0.354 and 0.386.

**Pitfalls.** Renormalised first, so `route_scale` and `norm_topk` do not change it. None for hash routing and expert choice.

**Code.** `moelab/metrics.py::selected_weight_stats`

**Further reading.** `docs/learn/monitoring-metrics.md`, item 2.

### Top-k mass

**In plain English.** How much of the router's probability the k chosen experts hold. 1 means the router is sure; k/E means it is uniform and has learned nothing.

**How it is calculated.** Mean over tokens of the sum, over the chosen experts, of the router distribution normalised to sum to 1 over all E experts (softmax scores as they are; sigmoid scores divided by their sum).

**Worked example.** Probabilities [0.5, 0.3, 0.2, 0.0] with chosen experts {0, 2} hold 0.7; [0.25, 0.25, 0.25, 0.25] with {1, 3} hold 0.5; the mean over the two tokens is 0.6.

**What it tells you.** Near k/E is an untrained router (for 64 experts and k = 8, 0.125); near 1 is a confident one.

**Where we use it.** `mon_topk_mass` with `monitor=True`. Measured once, in `mon-ref`: 0.129 at the first logged row and 0.427 at the last (uniform reference k/E = 0.125).

**Pitfalls.** Not available for hash routing (no scores) or expert choice. It uses the same normalisation as the logged router entropy.

**Code.** `moelab/metrics.py::topk_mass`

**Further reading.** `docs/learn/monitoring-metrics.md`, item 2.

### Parameter norm and zero-gradient fraction

**In plain English.** The global size of the weights, and the share of gradient entries that are exactly zero, also for the expert weights alone. A sudden jump in the first, or a non-zero floor in the second, flags trouble.

**How it is calculated.** `param_norm` = sqrt(Σ over tensors of the sum of squares) in float32 or better. `zero_fraction` = (number of zero elements) / (total elements), a parameter with no gradient counting as all zeros. `grad_health` computes both for the trunk and for the expert weights, at log steps only.

**Worked example.** Tensors [3, 4] and [12] have norm 13. Gradients [0, 1, 0, 2] and [0] have 3 zeros in 5 entries: 0.6.

**What it tells you.** A dead expert has an all-zero gradient slice and so adds 1/E of that layer's expert gradient to the expert zero fraction. A norm that blows up precedes divergence.

**Where we use it.** `param_norm`, `grad_zero`, `expert_param_norm`, `expert_grad_zero` (curve keys) with `monitor=True`. Measured once, in `mon-ref`: parameter norm 224.4 at the first logged row and 653.1 at the last, expert parameter norm 175.7 and 543.6, zero-gradient fraction 0.113 and 0.000 (experts only 0.139 and 0.000).

**Pitfalls.** Exactly zero: a bf16 gradient that underflows counts. MTP heads are not in the trunk set. It needs the gradients, so it runs only at log steps.

**Code.** `moelab/metrics.py::param_norm`, `moelab/metrics.py::zero_fraction`, `moelab/monitoring.py::grad_health`

**Further reading.** `docs/learn/monitoring-metrics.md`, item 3.

### Per-layer auxiliary loss

**In plain English.** The balance loss each MoE layer contributes, logged per layer instead of only as a sum, so one layer that is not balancing cannot hide in a healthy total.

**How it is calculated.** The layer's own `MoE.aux`: the Switch loss α · E · Σ_e f_e P_e (f_e share of assignments, P_e mean router probability) plus the sequence-level and z-loss terms when set, averaged over the calls of a window.

**Worked example.** Two experts, k = 1, four tokens choosing [0, 0, 0, 1] with probabilities [0.8, 0.2], [0.6, 0.4], [0.7, 0.3], [0.2, 0.8]: f = [0.75, 0.25], P = [0.575, 0.425], loss 2 · 0.5375 = 1.075 (1.0 is even); with α = 0.001 the logged value is 0.001075.

**What it tells you.** Near α when balanced; a layer far above the others is the one not balancing.

**Where we use it.** `mon_aux` with `monitor=True`; the total `aux` is in every aux-loss run (`bal-aux`, `bal-aux-1e-3`, `bal-aux-1e-1`). Measured once, in `mon-ref`: the per-layer value (layer mean) is 0.00010 at the first logged row and 0.00011 at the last (recipe `bal-bias-seq`, sequence loss weight 1e-4).

**Pitfalls.** Includes the coefficient α. For ReLU routing `aux` is the sparsity regulariser, and in MoD runs it includes the predictors' cross-entropy.

**Code.** `moelab/moe.py::_switch_loss`, `moelab/monitoring.py::LayerMonitor.observe`

**Further reading.** Switch Transformers (2101.03961); `docs/learn/monitoring-metrics.md`, item 4.

### Shared-to-routed norm ratio

**In plain English.** How large the always-on shared expert's output is compared with the routed experts' output, per token. It says whether the shared expert dominates or is wasted.

**How it is calculated.** For tokens whose routed output norm exceeds 1e-12: ratio = ‖shared‖ / ‖routed‖; the function returns sums (valid count, zero-denominator count, sum of ratios, sum of each norm) so they can accumulate on the device. Mean ratio = sum of ratios / valid; ratio of means = sum of shared norms / sum of routed norms.

**Worked example.** Shared norms 5, 5, 10 and routed norms 2, 0, 5: the middle token has a zero denominator. Mean ratio (2.5 + 2.0) / 2 = 2.25, zero-denominator count 1, ratio of means 20 / 7 = 2.857.

**What it tells you.** A stable ratio of moderate size means the branches share the work; far above 1 the routed experts barely matter; near 0 the shared expert is wasted.

**Where we use it.** `mon_shared_ratio`, `mon_shared_zero_den` with `monitor=True` on a run with a shared expert. The one monitored run, `mon-ref`, has no shared expert (the value is logged as `None`), so it is **not run yet** (#23); the shared-expert study (#18) did not measure it.

**Pitfalls.** None for the whole run without a shared expert. A few tiny denominators inflate the mean ratio: read the ratio of means too.

**Code.** `moelab/metrics.py::shared_routed_ratio`

**Further reading.** `docs/learn/monitoring-metrics.md`, item 5.

### Expert output-norm ratios

**In plain English.** The mean size of each expert's output, and how far the largest and smallest are from the median expert. A huge one is a rogue expert; a near-zero one is dead or shrunken.

**How it is calculated.** `segment_norm_sums` sums the output-row norms per expert (rows grouped by expert, as every dispatch backend returns them); mean norm n_e = sum / rows. `expert_norm_ratios`: max/median = max_e n_e / median_e n_e and min/median likewise, over experts that received tokens (median of the two middle values for an even count).

**Worked example.** Row norms [5, 5] (expert 0), none (expert 1), [0, 10] (expert 2) give sums 10, 0, 10. Mean norms [1, 2, 4, 0] where the last expert got no tokens: median of the active three 2, so max/median 2.0 and min/median 0.5.

**What it tells you.** Both near 1 is healthy. Max/median large is an output blow-up (compare Super experts); min/median near 0 is a dead expert.

**Where we use it.** `mon_en_max_med`, `mon_en_min_med` with `monitor=True`. Measured once, in `mon-ref` on the `bmm` dispatch backend: max/median (maximum over layers) 1.650 at the first logged row and 4.598 at the last (layer 11); min/median (minimum over layers) 0.761 and 0.056 (layer 1). The `gmm` backend has not been run on a GPU. Related: [Super experts](#super-experts), found after training.

**Pitfalls.** Taken before the gate weight multiplies the output. Tested on the loop and bmm backends on CPU; gmm needs a GPU smoke run.

**Code.** `moelab/metrics.py::segment_norm_sums`, `moelab/metrics.py::expert_norm_ratios`

**Further reading.** `docs/learn/monitoring-metrics.md`, item 7.

### Simulated per-rank load (rank MaxVio)

**In plain English.** If the experts were spread over a number of GPUs, how unevenly loaded the busiest GPU would be, computed during training from the expert counts. In expert parallelism the slowest rank sets the step time.

**How it is calculated.** `contiguous_placement` puts expert e on rank e / (E / ranks); `greedy_placement` is the EPLB-style layout (heaviest expert first onto the least-loaded rank with room); `rank_loads` sums counts per rank; `rank_maxvio` = (max − mean) / mean over ranks. The slowdown against even ranks is 1 + this value, all-to-all aside.

**Worked example.** Counts [4, 4, 1, 1] on 2 ranks: contiguous loads [8, 2], rank MaxVio (8 − 5) / 5 = 0.6; greedy loads [5, 5], rank MaxVio 0.

**What it tells you.** Near 0 is healthy. The after-the-fact version is the placement study (README "EP placement"), which reports max over mean load instead: see [Max over mean load and imbalance excess](#max-over-mean-load-and-imbalance-excess).

**Where we use it.** `mon_rank_maxvio`, `mon_rank_maxvio_greedy` (8 ranks) with `monitor=True`. Measured once, in `mon-ref`: contiguous placement 0.480 at the first logged row and 0.033 at the last, greedy placement 0.025 and 0.010 (layer means); at the last row the largest is layer 10, 0.092.

**Pitfalls.** A simulation: no communication is modelled. The rank count must divide the expert count.

**Code.** `moelab/metrics.py::rank_maxvio`, `moelab/metrics.py::greedy_placement`, `moelab/metrics.py::contiguous_placement`, `moelab/metrics.py::rank_loads`

**Further reading.** `docs/learn/monitoring-metrics.md`, item 8.

### Fan-out (distinct units per token)

**In plain English.** How many distinct GPUs (or nodes) a token's k experts land on, averaged over tokens, and the worst token. Fewer means less all-to-all traffic.

**How it is calculated.** `fanout(idx, unit_of_expert, n_units)`: per token the number of distinct units among its k experts; returns (mean, max). A token whose experts share one unit scores 1; k experts on k units scores k.

**Worked example.** Experts 0 and 1 on unit 0, experts 2 and 3 on unit 1; token A picks {0, 1} (1 unit), token B picks {0, 2} (2 units): mean 1.5, max 2.

**What it tells you.** The same quantity as [GPUs per token](#gpus-per-token), now available during training. Node-limited routing (DeepSeek-V3) caps the node fan-out.

**Where we use it.** `mon_fan_rank_mean`, `mon_fan_node_*` with `monitor=True` (`monitor_nodes` > 0 for nodes); Measured once, in `mon-ref` (ranks only, `monitor_nodes` is 0): mean distinct ranks per token 5.378 at the first logged row and 5.425 at the last (layer means, k = 8); the node fan-out is **not run yet** (#23). Related and measured: the group-limited study (`rt-group-g8-m4`, `rt-group-g8-m2`, `rt-group-g8-m1`).

**Pitfalls.** Contiguous placement only; not available for expert-choice training.

**Code.** `moelab/metrics.py::fanout`

**Further reading.** `docs/learn/monitoring-metrics.md`, item 12.

### Non-finite gradient guard

**In plain English.** A switch that stops a nan or inf gradient from poisoning the weights and counts how often it fired.

**How it is calculated.** `is_finite_scalar` is `torch.isfinite` on the clipped gradient norm and stays on the device. `nonfinite_guard='zero'` zeroes a non-finite step's gradients on the device (the optimiser still runs, so momentum still moves the weights); `'skip'` does not run the optimiser step, at the cost of one scalar host read per step. `skipped` counts events per log window; guarded steps are left out of the logged loss and gradient-norm means.

**Worked example.** `is_finite_scalar` is True for 1.0, False for nan and False for inf. A 10-step window with one non-finite gradient norm logs `skipped` = 1 and averages the other nine.

**What it tells you.** `skipped` should be 0 in every window; a recurring non-zero count means the learning rate, the data or bf16 overflow is the real problem. With the guard off, a non-finite loss ends the run as diverged.

**Where we use it.** `nonfinite_guard` in `moelab/train.py`; not run yet (#23; `mon-ref` ran with the guard off). No run in `results/full` diverged.

**Pitfalls.** `'skip'` is the only mode with a synchronisation. A guarded step drops that step's data.

**Code.** `moelab/metrics.py::is_finite_scalar`, `moelab/train.py::run`

**Further reading.** `docs/learn/monitoring-metrics.md`, item 9.

### Uniform reference (forced-uniform comparison)

**In plain English.** The values every monitoring metric takes when routing is uniform and random, so a trained router can be judged against chance; plus the probe that routes the same batch both ways.

**How it is calculated.** `uniform_reference(E, k)`: max q = 1/k, entropy of q = ln k, Max1/Max2 = 1, RMS = 1/sqrt(k), router entropy = ln E, top-k mass = k/E. `uniform_control_probe` routes a validation batch with the learned router and again with random logits (the existing `force_even` switch, restored afterwards) and returns both snapshots with the references and the [noise floors](#maxvio-noise-floor).

**Worked example.** E = 64, k = 8: max q 0.125, entropy of q ln 8 = 2.0794, RMS 0.3536, router entropy ln 64 = 4.1589, top-k mass 0.125.

**What it tells you.** A healthy trained router has MaxVio near the floor and weight statistics far from the reference; a router that learned nothing looks uniform on every statistic.

**Where we use it.** The forced-even control already ran as `sh-forced-even` (a speed ceiling, see [Forced-even control](#forced-even-control)); of the monitored pair (wave `monitor`), `mon-ref` ran once (its probe compares the learned router with forced-uniform routing on the same windows, see [MaxVio noise floor](#maxvio-noise-floor)) and `mon-forced-even` is **not run yet** (#23).

**Pitfalls.** The control zeroes the selection bias for the random run, because the bias is added to the random scores too.

**Code.** `moelab/metrics.py::uniform_reference`, `moelab/monitoring.py::uniform_control_probe`

**Further reading.** `docs/learn/monitoring-metrics.md`, item 13.

### Intended demand over capacity

**In plain English.** Under a capacity limit, how far above its cap the busiest expert's demand was before any drop, next to how many assignments were lost. It shows a too-tight cap even when other experts soak up the drops.

**How it is calculated.** `capacity_overflow(counts, cap)` on the intended counts: dropped = Σ_e max(c_e − cap, 0); dropped fraction = dropped / Σ_e c_e; experts over capacity; demand over cap = max_e c_e / cap.

**Worked example.** Counts [10, 2, 0, 4] with capacity 4: 6 of 16 assignments dropped (0.375), 1 expert over capacity, demand 10 / 4 = 2.5.

**What it tells you.** Dropped near 0 and demand at most 1 is healthy. The existing `dropped` share is in the capacity study ([Capacity factor and dropped tokens](#capacity-factor-and-dropped-tokens)).

**Where we use it.** `mon_cap_demand` with `monitor=True` on a run with a capacity; `mon-ref` has no capacity, so it is **not run yet** (#23).

**Pitfalls.** Only meaningful with a capacity set. The dropped share depends on the averaging window (3.9%, 4.6% or 5.4% for `bal-cf1`).

**Code.** `moelab/metrics.py::capacity_overflow`

**Further reading.** `docs/learn/monitoring-metrics.md`, item 14.

### Max attention logit and routing trace (not implemented)

**In plain English.** Two handbook monitoring items that are not built: the largest attention score in a diagnostic batch (item 10) and a sparse stream of token ids with their chosen experts (item 11).

**How it is calculated.** Not implemented. Item 10 needs a non-fused attention pass or a hook, because PyTorch's fused attention does not return the scores; item 11 extends the existing probe-batch trace (`trace=True`) with token ids and a sparse schedule.

**Worked example.** None (no code exists).

**What it tells you.** Nothing yet. Tracked in the follow-up issue #85 (help wanted, good first issue).

**Where we use it.** Nowhere. Related: the routing-settling analysis (README section 5) uses the probe-batch trace.

**Pitfalls.** Anything stated about their results would be unverified.

**Code.** none (not implemented)

**Further reading.** HF MoE handbook appendix A.1 to A.2; `docs/learn/monitoring-metrics.md`, items 10 and 11.
