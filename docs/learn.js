/* Technique guide data: status, one-paragraph idea and formula per technique (source of truth: docs/learn/*.md).
   status: primer | queued | implemented | review | results.  Update `status` and `pr` when a study moves. */
window.MOELAB_LEARN = {
 "groups": [
  "Primers",
  "Routing and balancing",
  "Depth and training",
  "Experts and structure",
  "Systems and serving"
 ],
 "items": [
  {
   "id": "00-what-is-an-moe-layer",
   "title": "What is an MoE layer?",
   "group": "Primers",
   "issues": [],
   "status": "primer",
   "pr": "",
   "one": "Many small feed-forward experts and a router that picks a few per token.",
   "idea": "A dense model is one cook who handles every order. A mixture-of-experts layer is many smaller cooks (**experts**) and a head waiter (the **router**) who sends each order, a *token*, to just a few of them. The feed-forward network is a sum over its hidden units, so cutting it into groups gives experts that add up to exactly the original; the layer then stores many more weights (total parameters) than any one token touches (active parameters). The page goes from the dense SwiGLU, with its three matrices and its shapes for the 12-layer x 384 model, to the expert layer, with a tiny worked example checked by a test.",
   "formula": "y = shared(x) + γ · Σ_{i∈TopK} wᵢ · Eᵢ(x)",
   "viz": "moe"
  },
  {
   "id": "01-router-scoring",
   "title": "Router scoring: softmax vs sigmoid",
   "group": "Primers",
   "issues": [
    21
   ],
   "status": "primer",
   "pr": "",
   "one": "Softmax makes experts compete; sigmoid scores each independently, which suits bias balancing.",
   "idea": "The router rates the experts for each token. **Softmax** is a pie: the experts share 100% of the credit, so raising one lowers the others. **Sigmoid** is a show of hands: each expert gets an independent score between 0 and 1. The scores become the mixing weights, and the balancing method you can use depends on them: the aux-loss-free *bias* method of DeepSeek-V3 is built for sigmoid scores. The page also covers renormalising the kept weights, the routed scaling factor and why a renormalised top-1 router gets no gradient.",
   "formula": "softmax sᵢ = e^ℓᵢ / Σⱼ e^ℓⱼ;  sigmoid sᵢ = 1 / (1 + e^−ℓᵢ)",
   "viz": "score"
  },
  {
   "id": "02-load-balancing",
   "title": "Load balancing: aux loss vs bias",
   "group": "Primers",
   "issues": [
    20
   ],
   "status": "primer",
   "pr": "",
   "one": "Penalise uneven load in the loss, or nudge a per-expert bias after each step.",
   "idea": "A router trained alone drifts toward a few favourite experts: they get more tokens, so they learn faster, so the router likes them more, and the rest starve (\"dead experts\"). Two standard cures: an **auxiliary loss** is a fine added to the training loss whenever load is uneven; the **bias method** (auxiliary-loss-free) is a thumb on the scale, nudging a per-expert bias up for under-used experts and down for over-used ones so that only *who is chosen* changes. The page has a tiny bias loop that evens out a skewed router.",
   "formula": "L_aux = α·E·Σᵢ fᵢPᵢ;   bᵢ ← bᵢ + u·sign(mean T − Tᵢ)",
   "viz": "bias"
  },
  {
   "id": "03-upcycling-and-growth",
   "title": "Upcycling and growth",
   "group": "Primers",
   "issues": [],
   "status": "primer",
   "pr": "",
   "one": "Turn a trained dense FFN into experts, or clone experts to grow, and keep training.",
   "idea": "You own a finished dense model; **upcycling** turns its feed-forward network into experts so training starts exactly where it stopped: full copies, slices, random subsets, slices with half redrawn, or a shared expert plus routed ones. Exactness at step 0 is bookkeeping: the chosen weights must sum to one and the routed scaling factor must restore the output size. **Growth** clones each expert (16 to 64) and keeps training; with top-8 a token then sees 2 families instead of 8, and only top-32 stays exact. The page walks through each variant with a tiny worked example, the measured jump at the seam and the single-seed caveats.",
   "formula": "slice: dense(x) = Σₛ yₛ;  with weights 1/S and γ = S the MoE equals the dense output",
   "viz": "slice"
  },
  {
   "id": "global-batch-balancing",
   "title": "Global-batch load balancing",
   "group": "Routing and balancing",
   "issues": [
    8
   ],
   "status": "results",
   "pr": "PR #44",
   "verdict": "Inconclusive on loss and on both mechanism metrics (no loss gap above 0.09, seeds disagree in sign, neither metric moves 2x).",
   "one": "Count expert load over many micro-batches instead of one, so balance is enforced on the average and experts may specialise.",
   "idea": "The Switch balance loss counts how many tokens each expert gets in the current micro-batch. If one micro-batch is all code, the loss forces code tokens to spread over every expert, which blocks an expert from specialising in code. Global-batch balancing counts the load over a longer window (many micro-batches) while still taking the router probabilities from the current batch, so the loss asks for balance on average instead of in every small slice. The hope (Qwen) is the same balance with more specialised experts.",
   "formula": "L = α·E·Σᵢ fᵢ·Pᵢ, with fᵢ counted over the last W steps",
   "viz": "window"
  },
  {
   "id": "group-limited-routing",
   "title": "Group / node-limited routing",
   "group": "Routing and balancing",
   "issues": [
    9
   ],
   "status": "results",
   "pr": "PR #37",
   "verdict": "m=1 and m=2 cost clearly more loss (+0.42/+0.38 and +0.24/+0.22) for 5.4x and 2.7x fewer GPUs per token; m=4 is inconclusive. Seed wave (pre-registered, 5 seeds): m=4 is +0.036 [-0.005, +0.076] against bal-bias, still inconclusive.",
   "one": "Restrict each token to experts in at most M groups (nodes), capping how many devices it reaches (bytes fall only with a per-node dispatcher).",
   "idea": "Fine-grained MoEs send every token to many experts, and with experts spread over many GPUs one token's copies can land on most of them. Group-limited routing divides the experts into groups (one per device or node) and lets a token pick experts from only the best few groups. The number of devices a token reaches is capped by construction (bytes fall only with a per-node dispatcher); the price is that the token cannot always use its overall best experts.",
   "formula": "group score = Σ top-2 (s+b) in the group; keep best M groups; top-k inside",
   "viz": "group"
  },
  {
   "id": "hash-routing",
   "title": "Hash routing",
   "group": "Routing and balancing",
   "issues": [
    10
   ],
   "status": "results",
   "pr": "PR #38",
   "verdict": "Inconclusive on loss (+0.070, +0.045 vs bal-bias) and on MaxVio; 2.8x and 2.4x faster, a mechanism change. Seed wave (pre-registered, 5 seeds): hash is slightly worse than bal-bias, +0.045 [+0.010, +0.080], an effect.",
   "one": "Pick each token's experts from a fixed table indexed by token id; nothing is learned.",
   "idea": "A router that learns nothing: the expert for a token is decided by a fixed hash of its token id, the same every time. It is a surprisingly strong baseline and it answers how much of an MoE's benefit comes from having *different parameters for different tokens* rather than from *learning which tokens go where*.",
   "formula": "experts(t) = table[token_id(t)];  weights = route_scale / k",
   "viz": "hash"
  },
  {
   "id": "expert-choice",
   "title": "Expert-choice routing",
   "group": "Routing and balancing",
   "issues": [
    11
   ],
   "status": "results",
   "pr": "Part II",
   "verdict": "Selection effect is inconclusive at both capacity factors (-0.032 / -0.076 against the matched raw-gate control at capacity factor 1, -0.067 / -0.018 at capacity factor 2: lower on both seeds, all under 0.09). The raw-gate convention alone loses against renormalised gates (+0.230 / +0.093). Load is exactly even on the training path by construction; the train-evaluation measurements were not run.",
   "one": "Invert the choice: each expert picks its top-c tokens, so load is perfectly even by construction.",
   "idea": "Normal (token-choice) routing lets each token pick its experts, and load can end up uneven. Expert-choice flips it: each expert looks at all tokens in the batch and takes its best few. Every expert gets exactly the same number of tokens, so no balancing loss is needed. The catch is that some tokens may be picked by no expert, some by many, and in a language model an expert choosing among tokens of the same sequence peeks at the future.",
   "formula": "expert e takes the c = N·k/E highest-scoring tokens",
   "viz": "ec"
  },
  {
   "id": "sinkhorn-base",
   "title": "Sinkhorn / BASE balanced assignment",
   "group": "Routing and balancing",
   "issues": [
    12
   ],
   "status": "results",
   "pr": "Part II",
   "verdict": "Loss is inconclusive against both baselines (+0.076 / -0.062 against softmax + aux, +0.109 / +0.067 against sign bias). The training-time balance does not carry to the deployed top-k router: eval-path MaxVio 2.291 / 2.117 against 0.898 / 0.739, with 4 / 2 dead experts.",
   "one": "Solve routing as a balanced assignment so every expert gets an equal share, then use plain top-k at inference.",
   "idea": "BASE treats routing as an assignment problem: give tokens to experts so that each expert gets the same number and total affinity is as high as possible. Sinkhorn is a cheap approximation: repeatedly rescale the score matrix so every expert's column and every token's row add up to the right totals. Load is even by construction during training, with no auxiliary loss.",
   "formula": "alternate: normalise rows (per token) and columns (per expert) of exp(scores)",
   "viz": "sinkhorn"
  },
  {
   "id": "soft-moe-and-remoe",
   "title": "Soft MoE and ReMoE",
   "group": "Routing and balancing",
   "issues": [
    15
   ],
   "status": "results",
   "pr": "Part II",
   "verdict": "Inconclusive on loss: both gaps (+0.085 / +0.063 against sign bias) are under 0.09, and the sparsity target was also missed on seed 0 (0.929 against the 0.875 ± 0.05 band); the controller's coefficient reached its floor on both seeds and the load is far less even than with sign bias (MaxVio 26.0 / 17.2 against 1.2 / 1.7). Soft MoE was not trained.",
   "one": "Make routing differentiable: Soft MoE mixes all tokens into slots (and leaks the future); ReMoE uses ReLU gates and stays causal.",
   "idea": "Top-k selection is a hard, non-differentiable choice. Two ways around it. Soft MoE never selects: each expert slot receives a weighted average of all tokens, which is fully smooth but mixes tokens together and so cannot be used for causal language modelling. ReMoE replaces the softmax-then-top-k with a ReLU: an expert is active when its logit is positive and silent otherwise, so the choice is smooth, per-token and causal.",
   "formula": "ReMoE: gᵢ = ReLU(ℓᵢ); sparsity pushed to a target by an adaptive L1 term",
   "viz": "relu"
  },
  {
   "id": "mixture-of-depths",
   "title": "Mixture-of-Depths",
   "group": "Depth and training",
   "issues": [
    14
   ],
   "status": "implemented",
   "pr": "PR #82",
   "one": "Let only a fraction of tokens go through each block; the rest skip it on the residual path.",
   "idea": "MoE saves compute by sending each token to few experts. Mixture-of-Depths saves compute along another axis, depth: in a block, a small router picks a fixed fraction of the tokens to run through attention and the FFN, and the other tokens skip the block entirely (the residual stream carries them unchanged). FLOPs per sequence are fixed and known in advance, and the idea composes with MoE.",
   "formula": "top-c tokens by router score are processed; others pass through unchanged",
   "viz": "mod"
  },
  {
   "id": "stablemoe-and-mtp",
   "title": "StableMoE and multi-token prediction",
   "group": "Depth and training",
   "issues": [
    16
   ],
   "status": "implemented",
   "pr": "PR #81",
   "one": "Freeze the router after a while so routing stops churning; add a head that predicts a further token.",
   "idea": "Two cheap additions bundled in one study. StableMoE observes that a token's expert keeps changing early in training, which is wasteful; it freezes the router after some number of tokens so the experts can settle. Multi-token prediction (MTP) adds a small extra head that predicts the token after next, giving the model a denser training signal at an extra training cost (the handbook quotes about 37% longer early steps on large runs and 7% on a 14B MoE).",
   "formula": "total loss = L_next + λ · L_next-next, with λ = 0.3 then 0.1 (DeepSeek-V3)",
   "viz": "freeze"
  },
  {
   "id": "deletion-tuning-and-masking",
   "title": "Deletion tuning and masking on MoE",
   "group": "Experts and structure",
   "issues": [
    13
   ],
   "status": "results",
   "pr": "Part II",
   "verdict": "One seed per arm, so every verdict is inconclusive (one seed), though the effects are large: on unseen text deletion tuning lowers the target loss by 0.70 and 0.66 where one-shot deletion does nothing; off-domain loss rises 0.20 and 0.16.",
   "one": "Compare removing whole experts, zeroing weights inside experts, and merging experts at the same parameter budget.",
   "idea": "Pruning shrinks a trained model by deleting parts of it. In an MoE there are two natural places: delete whole experts, or zero out individual weights *inside* experts. A third route merges similar experts. Deletion Tuning goes further and *learns* which weights to zero instead of fine-tuning them. This study asks which kind of deletion hurts least at the same number of removed parameters, and whether the masks follow what the router does.",
   "formula": "Wanda score = |W_ij| · ‖x_j‖ (keep the largest per row)",
   "viz": "prune"
  },
  {
   "id": "expert-granularity",
   "title": "Expert granularity",
   "group": "Experts and structure",
   "issues": [
    17
   ],
   "status": "results",
   "pr": "PR #46",
   "verdict": "Only top-1 8x1024 is clearly worse (+0.39/+0.30); every other granularity is inconclusive.",
   "one": "Hold total and active FFN width fixed and vary how many experts it is cut into: 8×1024 down to 256×32.",
   "idea": "Given a budget of total FFN width and active width, you choose between a few big experts or many small ones. Halving the width, doubling the count and doubling top-k keeps parameters and per-token compute identical, but changes how finely the model can combine specialists. Finer experts give the router far more combinations to choose from; they also make matrix multiplies smaller and dispatch heavier.",
   "formula": "(E, k, h) → (mE, mk, h/m): same total E·h and active k·h",
   "viz": "gran"
  },
  {
   "id": "shared-experts",
   "title": "Shared experts",
   "group": "Experts and structure",
   "issues": [
    18
   ],
   "status": "results",
   "pr": "PR #46",
   "verdict": "Inconclusive: lower val on both seeds but below the 0.09 threshold on at least one. Seed wave: not run (the budget guard stopped the wave before `shared-rs1` and `shared-rs2.5`).",
   "one": "One expert that always runs: how much of the layer's output should it carry?",
   "idea": "DeepSeekMoE gives every token one shared expert in addition to the routed ones, so common knowledge lives in the shared expert and the routed experts are free to specialise. The open question is the balance: the shared expert is added at weight 1, while the routed experts' weights sum to the routed scaling factor *f*, so *f* decides how much of the output the shared expert carries.",
   "formula": "shared weight share = 1 / (1 + f), f = routed scale",
   "viz": "shared"
  },
  {
   "id": "dense-first-layers",
   "title": "Dense-first layers and layer placement",
   "group": "Experts and structure",
   "issues": [
    19
   ],
   "status": "results",
   "pr": "PR #46",
   "verdict": "Inconclusive: lower val on both seeds but below the 0.09 threshold on at least one. Seed wave (pre-registered, 5 seeds): first layer dense is -0.088 [-0.125, -0.051] against bal-bias-seq, an effect (lower loss); first 3 dense is +0.009 [-0.087, +0.106], inconclusive; `df-alt` not run.",
   "one": "Should the first layers be ordinary dense FFNs, and where should MoE layers go?",
   "idea": "Models like DeepSeek-V3 (first 3 layers dense) and Kimi (first 1) keep the earliest layers dense and make the rest MoE. The reasons offered are fewer all-to-alls and easier early balance, but the evidence is thin. This study tests it by choosing which layers are MoE.",
   "formula": "moe_layers = (1,2,…) ; dense where a layer index is absent",
   "viz": "layers"
  },
  {
   "id": "balancer-shootout",
   "title": "Balancer shootout",
   "group": "Routing and balancing",
   "issues": [
    20
   ],
   "status": "results",
   "pr": "Part II",
   "verdict": "Inconclusive on loss for the causal (lagged) quantile balancer (Δval +0.040 / +0.032 vs sign bias); MaxVio falls 9.5× and 11.3×. The same-batch oracle is a non-causal ceiling.",
   "one": "Quantile, linear and sign bias, sigmoid+aux and softmax+z-loss against a forced-even speed ceiling.",
   "idea": "Several balancers exist besides the auxiliary loss and the sign-update bias. **Quantile balancing** solves for each expert's bias directly from the batch so that exactly its share of tokens beats the threshold. A **linear** update moves the bias in proportion to the load error rather than by a fixed step. A **forced-even** control sets the logits to random noise so load is perfectly even: it is never trained with, it only measures how fast the hardware could go with perfect balance.",
   "formula": "quantile: bias βᵢ set so only a target share of tokens picks expert i",
   "viz": "quantile"
  },
  {
   "id": "router-numerics",
   "title": "Router numerics",
   "group": "Routing and balancing",
   "issues": [
    21
   ],
   "status": "implemented",
   "pr": "PR #77",
   "one": "Renormalisation, routed scale, soft-capping and bf16 versus fp32 routers: small details that can move loss.",
   "idea": "The router is a small matrix, but its numerical details are big levers: whether the kept top-k scores are renormalised, how large the routed scale is, whether very large logits are squashed by a soft cap, and whether the router runs in bf16 or fp32. In bf16, two nearly equal logits can round to the same value, flipping which expert is chosen compared with fp32.",
   "formula": "soft-cap: ℓ ← cap · tanh(ℓ / cap),  cap = 30",
   "viz": "softcap"
  },
  {
   "id": "muon",
   "title": "Muon optimizer",
   "group": "Depth and training",
   "issues": [
    22
   ],
   "status": "results",
   "pr": "Part II",
   "verdict": "Muon beats AdamW on loss at both learning rates (-0.310 / -0.337 at 2e-3, -0.173 / -0.208 at 1e-3); MaxVio inconclusive.",
   "one": "Orthogonalise each weight-matrix update so every step has the same size in every direction.",
   "idea": "AdamW rescales each parameter by its own gradient history. Muon treats a whole weight matrix as one object: it takes the momentum matrix, makes it *orthogonal* (all its singular values become 1, so no direction dominates), and uses that as the step. For MoE the interesting question is whether per-expert orthogonalisation changes how rarely-picked experts and the router behave.",
   "formula": "update = U·Vᵀ from the SVD of the momentum matrix G = U·S·Vᵀ",
   "viz": "muon"
  },
  {
   "id": "monitoring-metrics",
   "title": "Monitoring metrics",
   "group": "Depth and training",
   "issues": [
    23
   ],
   "status": "implemented",
   "pr": "PR #83",
   "one": "Fourteen cheap signals from the handbook that say whether routing is healthy.",
   "idea": "Loss alone hides MoE failures: routing can collapse or an expert can die while the loss stays flat. The handbook lists what to log instead, and this study adds the missing ones to the training loop without slowing it (no host synchronisation).",
   "formula": "MaxVio = (max Tᵢ − mean T) / mean T",
   "viz": "metrics"
  },
  {
   "id": "expert-parallelism",
   "title": "Expert parallelism",
   "group": "Systems and serving",
   "issues": [
    24,
    25,
    26
   ],
   "status": "results",
   "pr": "PR #43, PR #47",
   "verdict": "Greedy placement beats in-order on every checkpoint (single seed); replicas inconclusive. Measured on 8 GPUs, EP gave no speed-up on a balanced model and collapsed routing was the dominant cost; overlap did not help.",
   "one": "Shard the experts over GPUs and move tokens with an all-to-all; then balance, place, overlap and cap.",
   "idea": "With many experts the weights do not fit on one GPU, so each GPU keeps a slice of the experts (**expert parallelism**, EP). Every token still needs its chosen experts, wherever they live, so each layer does an **all-to-all**: every GPU sends each of its tokens to the GPUs holding that token's experts (dispatch), the experts compute, and a second all-to-all returns the results (combine). The slowest GPU decides the speed, which is why balance, placement, overlap and communication volume all matter.",
   "formula": "all-to-all bytes = 2·(k·d·b)·N·(G−1)/G·L·2",
   "viz": "a2a"
  },
  {
   "id": "serving-studies",
   "title": "Serving studies",
   "group": "Systems and serving",
   "issues": [
    27
   ],
   "status": "results",
   "pr": "PR #43",
   "verdict": "k'=2 and k'=4 lose more than 0.09 on the same-sign checkpoints; experts-only int8/int4/MXFP4 show no detectable loss; replay removes flips.",
   "one": "Evaluate trained checkpoints with fewer experts per token, 4-bit experts, and routing replay.",
   "idea": "Three questions about *using* a trained MoE. (1) Train with *k*=8 but serve with fewer experts per token to save compute: what happens to quality? (2) Quantise only the experts (they hold most parameters) to 4 bits. (3) In reinforcement learning, the rollout engine and the trainer can pick different experts for the same token: does recording and replaying the routing help?",
   "formula": "serve k' < k: w_i = g_i / Σ_{j∈top-k2} g_j for i in top-k'",
   "viz": "serve"
  },
  {
   "id": "dispatch-backends",
   "title": "Dispatch backends and capacity",
   "group": "Systems and serving",
   "issues": [
    28
   ],
   "status": "results",
   "pr": "Part II",
   "verdict": "bmm 1.4× / 3.5× / 10.2× faster than the loop; gmm 1.28× to 1.57× faster than bmm; capacity factor cheaper only by dropping tokens.",
   "one": "How tokens are grouped for the experts: loop, padded bmm or grouped GEMM, and what capacity padding costs.",
   "idea": "After routing, each expert has a different number of tokens. The code must run a matrix multiply per expert. A **loop** does one multiply per expert; a padded **bmm** pads every expert to one size and runs a single batched multiply; a **grouped GEMM** runs all the uneven multiplies in one kernel. Which is fastest depends on how even the load is and how many experts there are.",
   "formula": "capacity = ⌊N·k/E · CF⌋",
   "viz": "backend"
  },
  {
   "id": "fp8-fp4-experts",
   "title": "FP8 / FP4 expert matmuls",
   "group": "Systems and serving",
   "issues": [
    29
   ],
   "status": "queued",
   "pr": "",
   "one": "Run the expert multiplies in 8-bit or 4-bit floating point with block scales; keep router, norms and attention in bf16.",
   "idea": "Experts hold most of an MoE's weights and do most of its multiplies, so lower precision there pays. FP8 halves the bytes of bf16 and FP4 quarters them, but these formats have very little range, so values are stored together with a **scale** (one per block of numbers) that moves them into the representable range.",
   "formula": "x_q = round_fp8(x / s) · s, with one scale s per block",
   "viz": "fp8"
  },
  {
   "id": "public-moe-analyses",
   "title": "Public-MoE analyses",
   "group": "Systems and serving",
   "issues": [
    30
   ],
   "status": "results",
   "pr": "Part II",
   "verdict": "OLMoE and Qwen4 (FP8): router statistics, placement and pruning; the pruning ordering reverses between the two models (observation, with a confound). Issue #30 stays open.",
   "one": "Run this repo's analyses on released MoEs to see whether what we find at 20M active holds at scale.",
   "idea": "Everything else in this guide trains small models. This study asks the same questions of real released MoEs, without training: router statistics, specialisation, expert-parallel simulation, REAP / frequency / random pruning, super experts and Wanda masking against expert deletion. The point is to check which small-scale findings survive at scale.",
   "formula": "same metrics: MaxVio, dead experts, routing MI, EP simulation",
   "viz": "public"
  }
 ]
};
