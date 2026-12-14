"""The mixture-of-experts feed-forward layer (Switch, DeepSeekMoE, DeepSeek-V3, MegaBlocks), in one module.

    y = shared(x) + route_scale * sum_{i in TopK} g_i * E_i(x)          E_i(x) = W_d,i ( SiLU(W_g,i x) * W_u,i x )

Every design choice is a field of ``MoECfg``:

    score          'softmax' (Qwen3, Switch) or 'sigmoid' (DeepSeek-V3, Kimi K2) turns the router logits into scores
    top_k          the kept scores are rescaled to sum to one (``norm_topk``), then multiplied by ``route_scale`` (DeepSeek-V3).
                   norm_topk=False keeps the raw scores, as Switch Transformer does for top-1: with renormalisation a
                   top-1 weight is always exactly 1, so the router gets no gradient from the language loss at all
    d_shared       width of an always-on shared expert, 0 = none (DeepSeekMoE)
    balance        'none' | 'aux' (Switch loss) | 'bias' (auxiliary-loss-free, DeepSeek-V3) | 'quantile' (lagged, causal) | 'quantile_oracle' (same-batch solve, NON-causal)
    bias_update    'sign' (DeepSeek-V3, default) | 'linear' (step proportional to the relative load error), balance='bias'
    quantile_ema   balance='quantile'/'quantile_oracle': EMA factor on the thresholds across steps (seeded with the first
                   solve), 0 = use each solve as is
    force_even     control: random router logits, so loads are even in expectation (throughput ceiling, not a model)
    aux_scope      0 = count load over the whole batch, g = over groups of g sequences (Qwen global-batch balancing);
                   IGNORED when aux_window > 1
    aux_window     1 = off; W > 1 counts the load f_i over the last W forward passes (this one and W-1 stored, no gradient)
                   while P_i stays on the current batch.  This approximates the paper's global-batch balancing, which
                   accumulates the counts over the micro-batches of ONE optimiser step: a window over past passes
                   mixes in earlier steps (stale routing), and after a resume it starts empty (the history is not saved),
                   so the first W-1 passes see a shortened window.  f is formed in float32 under a bf16 router
    seq_aux        DeepSeek-V3's small sequence-level loss, used next to the bias
    z_loss         ST-MoE router z-loss
    capacity_factor  0 = dropless; otherwise each expert keeps at most N*k/E*cf tokens and drops the rest (GShard / Switch)
    router_fp32    run the router in fp32 (Switch); False runs logits and softmax in bf16
    router_in_norm   router sees a parameter-free RMS-normalised copy of x (Gemma-style input normalisation); the experts
                   still get x.  Off by default
    logit_norm     > 0: standardise each token's logits over the experts, logit_norm * (l - mean) / std (Skywork-MoE
                   gating-logit normalisation); 0 = off
    router_softcap > 0: logits become cap * tanh(logits / cap) (Grok-style soft-capping, bounded in (-cap, cap)); 0 = off.
                   The three options above apply in that order (input norm, matmul, logit norm, soft-cap), in the router's own
                   precision, before the score function; they are ignored by force_even and rejected for router='hash'
    router         'learned' (default) | 'hash' | 'sinkhorn': in TRAINING the top-k experts are picked from a Sinkhorn-Knopp
                   balanced copy of the batch's softmax scores (BASE Layers 2103.16716, S-BASE 2202.01169): rows -> 1, columns
                   -> N/E for ``sinkhorn_iters`` alternations (0 = plain top-k).  Gate WEIGHTS still come from the raw,
                   unbalanced scores (selection-only, like the bias method).  NON-CAUSAL in training: the balancing mixes
                   information across all tokens of the batch, so which experts a token gets can depend on later tokens (it
                   changes the choice of experts, never the gate weights).  Eval uses plain top-k on the raw scores: causal.
                   Caveats: BASE / S-BASE are top-1 methods; here top-k of a balanced matrix only APPROXIMATES N*k/E slots
                   per expert.  The balancing scope is the whole flattened micro-batch (no padding mask, no packing or
                   document awareness).  Not combinable with force_even, balance='bias' (the bias would be added after
                   balancing, mixing scales) or prob_tau > 0 (which would override the selection).
                   ``sinkhorn_log=True`` (opt-in) runs the iterations on log-scores so underflowed probabilities can still be balanced.
                   'expert_choice' (Expert Choice routing, 2202.09368): in TRAINING every expert takes its top-c tokens of the
                   batch (c = ceil(N*top_k/E*ec_capacity), ties to the lower token index), so every expert gets exactly c
                   tokens, load is perfectly even by construction and a token may get zero, one or many experts (a token with
                   zero experts is carried by the residual only).  Gate weight = the raw router score of the (token, expert)
                   pair times route_scale, no renormalisation (norm_topk is ignored on both paths; token-choice routers with norm_topk=True
                   renormalise to sum 1, so their gate scale differs: compare against a norm_topk=False control).  NON-CAUSAL in training:
                   which experts a token gets depends on every other token of the micro-batch, later ones included.  EVAL uses
                   token-choice top-k of the same scores with the same weights: causal, but it is not what the router was
                   trained on (``ec_study.route_mismatch`` measures the gap).  Needs balance='none', seq_aux=0, no capacity
                   drop, no group limit, no force_even, E < 255 (the trace sentinel); not for expert parallelism (ep.EPMoE).
                   Scope: the whole flattened micro-batch (no padding mask, no packing awareness).
    ec_capacity    router='expert_choice' only: capacity factor, c = ceil(N*top_k/E*ec_capacity) tokens per expert, i.e. ec_capacity
                   * top_k experts per token on average (2.0 doubles the expert compute of top_k)
    router         'relu' (ReMoE, 2412.14711): no softmax and no top-k.  Gates are g = ReLU(router logits), an expert is active
                   when its gate is positive, and y = route_scale * sum_e g_e E_e(x), so the number of active experts varies
                   per token.  It is CAUSAL (per-token) and differentiable.  Sparsity is steered towards 1 - top_k/n_experts
                   (top_k is only the target, not a hard limit) by lambda * L_reg added to the loss: L_reg is the mean over
                   tokens of sum_e f_e g_e with f_e = E/(k N) * #tokens with g_e > 0 (no gradient; the load-balancing
                   refinement, Eq. 10-11; ``relu_lb=False`` gives the plain L1 norm, Eq. 9), divided by the number of ReLU
                   layers.  lambda starts at ``relu_lambda0`` and is multiplied/divided by ``relu_alpha`` after every step by
                   ``GPT.update_bias`` (Eq. 7), using the sparsity averaged over all ReLU layers; it never synchronises with
                   the host.  Needs balance='none', seq_aux=0, z_loss=0, no capacity, no groups, router_init > 0 (zero logits
                   give zero gates and zero gradients), fp32 router, none of the router-numerics options; no capture / keep /
                   prob_tau, and not for expert parallelism, serving_study or monitoring (all raise).
    router_init    std of the router's initial weights; 0 = zeros (needed for exact upcycling, see upcycle.py)

Dispatch is **dropless and grouped**: the N*k (token, expert) assignments are sorted by expert so every expert
runs one matmul over a contiguous block of rows (MegaBlocks).  ``backend='gmm'`` does all experts in
one ``torch._grouped_mm`` call where the GPU supports it; ``'loop'`` runs one matmul per expert.

The layer also keeps running statistics (load per expert, router entropy, z, dropped assignments) in buffers
that never synchronise with the host, so logging them costs nothing until the training loop reads them.
With ``monitor=True`` (``moelab/monitoring.py``, issue #23) a ``LayerMonitor`` in ``MoE.mon`` also collects micro-batch and
per-sequence MaxVio, the selected-weight statistics, the per-layer aux loss, the shared/routed norm ratio, per-expert output
norms, simulated per-rank load and the capacity demand, again on the device; ``mon`` is None by default and nothing changes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MoECfg:
    n_experts: int = 64
    top_k: int = 8
    d_expert: int = 128
    d_shared: int = 0
    score: str = 'sigmoid'
    route_scale: float = 1.0
    norm_topk: bool = True
    balance: str = 'bias'
    aux_alpha: float = 0.01
    aux_scope: int = 0
    aux_window: int = 1             # >1: load fractions f_i counted over the last W forward passes (global-batch balancing)
    seq_aux: float = 1e-4
    bias_gamma: float = 1e-3
    bias_update: str = 'sign'
    quantile_ema: float = 0.0
    quantile_iters: int = 20
    force_even: bool = False
    z_loss: float = 0.0
    capacity_factor: float = 0.0
    router_fp32: bool = True
    router_in_norm: bool = False    # router input: parameter-free RMSNorm of x (experts still read x)
    logit_norm: float = 0.0         # > 0: standardise logits over experts, scaled by this factor
    router_softcap: float = 0.0     # > 0: logits -> cap * tanh(logits / cap)
    router_init: float = 0.002
    backend: str = 'loop'
    n_group: int = 0                # group/node-limited routing (DeepSeek-V2/V3): experts split into n_group groups; 0 = off
    # groups are ranked by the sum of their top-2 selection scores (the V3 rule; V2 ranks by the max per device)
    topk_group: int = 0             # each token may use experts from at most this many groups; needs n_group > 0
    router: str = 'learned'         # 'learned' | 'hash' (fixed token-id -> experts table, Hash Layers; balance forced off) | 'sinkhorn' | 'expert_choice'
    hash_seed: int = 0
    sinkhorn_iters: int = 8         # router='sinkhorn' only: Sinkhorn-Knopp alternations on the selection scores
    sinkhorn_log: bool = False      # router='sinkhorn' only: balance in the log domain (robust to underflowed scores)
    hash_vocab: int = 0             # router='hash': rows of the token-id table; 0 = the model's vocabulary (GPT fills it in)
    ec_capacity: float = 1.0        # router='expert_choice' only: tokens per expert c = ceil(N * top_k / E * ec_capacity)
    relu_lambda0: float = 1e-8      # router='relu' only: initial L1 coefficient (ReMoE: 1e-8)
    relu_alpha: float = 1.2         # router='relu' only: multiplicative step of the coefficient controller (ReMoE: 1.2)
    relu_lb: bool = True            # router='relu' only: load-balancing refined L1 (Eq. 10) instead of the plain L1 (Eq. 9)
    recompute: bool = False         # rebuild the gathered tokens and expert activations in backward (Megatron recipe)

    def asdict(self):
        return asdict(self)


class SwiGLU(nn.Module):
    """The dense feed-forward network: gate and up widen C -> H, down brings it back.  gate_up.weight is
    [2H, C] with the gate rows first, so neuron j of the network is (gate row j, up row H+j, down column j)."""

    def __init__(s, C, H):
        super().__init__()
        s.H = H
        s.gate_up = nn.Linear(C, 2 * H, bias=False)
        s.down = nn.Linear(H, C, bias=False)

    def forward(s, x):
        g, u = s.gate_up(x).chunk(2, dim=-1)
        return s.down(F.silu(g) * u)


def _switch_loss(Pn, idx, E, k):
    """Switch Transformer's balance loss  E * sum_i f_i P_i, averaged over groups.

    Pn: [G, n, E] normalised router probabilities; idx: [G, n, k] chosen experts.
    f_i = share of the group's n*k assignments that went to expert i (no gradient), P_i = mean probability.
    Perfectly even gives 1, everything on one expert gives E (Switch: x alpha = 0.01 and 1.28 for E = 128)."""
    G, n, _ = Pn.shape
    f = torch.zeros(G, E, device=Pn.device, dtype=Pn.dtype)
    f.scatter_add_(1, idx.reshape(G, -1), torch.ones(G, n * k, device=Pn.device, dtype=Pn.dtype))
    f = f / (n * k)
    return E * (f * Pn.mean(1)).sum(-1).mean()


def quantile_bias(scores, k, iters=20, init=None):
    """Quantile balancing update (Exact Quantile Balancing, 2609.28053, Eq. 2): thresholds beta [E] such that top-k of
    (scores - beta) gives every expert about N*k/E assignments.  One iteration, starting from ``init`` (default 0):
        alpha_t = (k+1)-th largest of (s_t - beta) over experts      (token's selection threshold)
        beta_i  = (N*k/E + 1)-th largest of (s_ti - alpha_t) over tokens
    The fixed point is the even-load solution; ``iters`` alternations leave a small residual (measured, not assumed).
    Returns beta centred to mean 0.  N*k/E is rounded down when not integral."""
    N, E = scores.shape
    ct = min(N - 1, (N * k) // E)
    beta = torch.zeros(E, device=scores.device, dtype=scores.dtype) if init is None else init.to(scores.dtype)
    for _ in range(iters):
        alpha = (scores - beta).topk(k + 1, dim=-1).values[:, -1:]
        beta = (scores - alpha).sort(0, descending=True).values[ct]
    return beta - beta.mean()


def sinkhorn_balance(scores, iters=8, eps=1e-20):
    """Sinkhorn-Knopp on a positive [N, E] matrix: alternately scale columns to sum N/E and rows to sum 1 (the last step is
    the row step, so rows are exactly 1 and columns approach N/E).  Top-k of a row is unchanged by row scaling, so the
    row mass of 1 versus k only rescales; every expert then gets about N*k/E top-k slots.  iters=0 returns ``scores``."""
    N, E = scores.shape
    P = scores
    for _ in range(iters):
        P = P * (N / E / P.sum(0, keepdim=True).clamp_min(eps))
        P = P / P.sum(1, keepdim=True).clamp_min(eps)
    return P


def sinkhorn_balance_log(scores, iters=8, eps=1e-30):
    """Log-domain ``sinkhorn_balance``: same fixed point, but works on log(scores) with logsumexp, so rows whose
    probabilities underflowed to 0 still get a finite, rebalanceable score.  Returns probabilities (rows sum to 1)."""
    N, E = scores.shape
    L = scores.clamp_min(eps).log()
    for _ in range(iters):
        L = L - torch.logsumexp(L, 0, keepdim=True) + math.log(N / E)
        L = L - torch.logsumexp(L, 1, keepdim=True)
    return L.exp() if iters else scores


SENTINEL = 255                  # padding value of an expert index in traces and captures (expert-choice assignments are ragged)


def ec_capacity(N, E, k, cf):
    """Tokens per expert under expert choice: ceil(N*k/E*cf), at least 1 and at most N."""
    return min(N, max(1, math.ceil(N * k / E * cf)))


def expert_choice_select(scores, c):
    """Expert choice (2202.09368 sec. 3.1): every expert (column of the [N, E] ``scores``) takes its ``c`` highest-scoring
    tokens.  Returns token indices [E, c], best first.  Ties go to the lower token index (a stable sort), so the result is
    deterministic; ``torch.topk`` makes no such promise.  Non-causal by construction: a token's column rank depends on all N."""
    return scores.t().sort(dim=-1, descending=True, stable=True).indices[:, :c]


def assignments_to_padded(tok, e, w, N, E, sentinel=SENTINEL):
    """Ragged (token, expert, weight) assignments -> per-token rows [N, W] (expert ids, ``sentinel`` in unused slots; weights
    0 there), W = the largest number of experts any token received.  Within a token the experts are in ascending order.
    Reads the data back to size W (one host sync): for analysis, traces and tests, never in the training step."""
    key, order = (tok * E + e).sort()
    t, ee, ww = tok[order], e[order], w[order]
    cnt = torch.bincount(t, minlength=N)
    W = int(cnt.max()) if t.numel() else 1
    pos = torch.arange(t.numel(), device=t.device) - (torch.cumsum(cnt, 0) - cnt)[t]
    idx = torch.full((N, max(W, 1)), sentinel, dtype=torch.long, device=t.device)
    wp = torch.zeros(N, max(W, 1), dtype=w.dtype, device=t.device)
    idx[t, pos] = ee
    wp[t, pos] = ww
    return idx, wp


RELU_LAMBDA_BOUNDS = (1e-30, 1e6)       # numerical guards on the multiplicative controller; never reached in a healthy run


def relu_reg(gates, k, lb=True):
    """ReMoE regulariser of one layer for gates [N, E] (the ReLU outputs): the mean over tokens of sum_e f_e g_e, with
    f_e = E / (k N) * #{tokens with g_e > 0}, which carries no gradient (Eq. 10-11).  lb=False is the plain L1 norm
    mean_t sum_e g_te (Eq. 9).  The gradient on every active output is f_e / N (lb) or 1 / N (plain); inactive ones get 0."""
    N, E = gates.shape
    if not lb:
        return gates.sum() / N
    f = (gates.detach() > 0).sum(0).to(gates.dtype) * (E / (k * N))
    return (gates * f).sum() / N


def relu_lambda_update(lam, sparsity, n_tok, target, alpha):
    """ReMoE Eq. 7:  lambda <- lambda * alpha ** sign(target - sparsity), all on the device (no host sync).  A step with no
    training tokens (n_tok == 0) leaves lambda unchanged; the result is clamped to ``RELU_LAMBDA_BOUNDS``."""
    factor = torch.exp(torch.sign(target - sparsity) * math.log(alpha))
    new = torch.where(n_tok > 0, lam * factor, lam)
    return new.clamp(*RELU_LAMBDA_BOUNDS)


def grouped_mm_ok(device) -> bool:
    if device.type != 'cuda' or not hasattr(torch, '_grouped_mm'):
        return False
    try:
        a = torch.randn(64, 32, device=device, dtype=torch.bfloat16)
        b = torch.randn(2, 32, 16, device=device, dtype=torch.bfloat16)
        offs = torch.tensor([24, 64], device=device, dtype=torch.int32)
        o = torch._grouped_mm(a, b, offs=offs)
        ref = torch.cat([a[:24] @ b[0], a[24:] @ b[1]])
        return bool(torch.allclose(o.float(), ref.float(), atol=1e-1, rtol=1e-2))
    except Exception:
        return False


class MoE(nn.Module):
    def __init__(s, C: int, c: MoECfg, n_layer: int = 12):
        super().__init__()
        s.c, s.C = c, C
        E, h = c.n_experts, c.d_expert
        if c.router not in ('learned', 'hash', 'sinkhorn', 'expert_choice', 'relu'):
            raise ValueError(f'unknown router {c.router!r}')
        if c.router == 'relu':
            bad = [n for n, v in (("balance != 'none'", c.balance != 'none'), ('seq_aux > 0', c.seq_aux > 0), ('z_loss > 0', c.z_loss > 0),
                                  ('capacity_factor > 0', c.capacity_factor > 0), ('force_even', c.force_even), ('n_group > 0', c.n_group > 0),
                                  ('router_init <= 0', c.router_init <= 0), ('router_fp32=False', not c.router_fp32),
                                  ('router_in_norm / logit_norm / router_softcap', c.router_in_norm or c.logit_norm > 0 or c.router_softcap > 0),
                                  ('relu_alpha <= 1', c.relu_alpha <= 1), ('relu_lambda0 <= 0', c.relu_lambda0 <= 0)) if v]
            if bad:
                raise ValueError("router='relu' does not combine with: " + ', '.join(bad))
        if c.router == 'expert_choice':
            if c.force_even or c.balance != 'none' or c.seq_aux > 0 or c.capacity_factor > 0 or c.n_group:
                raise ValueError("router='expert_choice' needs balance='none', seq_aux=0 and no force_even, "
                                 "capacity_factor or group-limited routing (balance is by construction)")
            if not c.ec_capacity > 0:
                raise ValueError('ec_capacity must be positive')
            if E >= SENTINEL:
                raise ValueError(f"router='expert_choice' needs n_experts < {SENTINEL} (the trace sentinel)")
        if c.router == 'sinkhorn' and (c.force_even or c.balance == 'bias'):
            raise ValueError("router='sinkhorn' does not combine with force_even or balance='bias'")
        if c.router == 'sinkhorn' and (c.balance.startswith('quantile') or c.n_group):
            raise ValueError("router='sinkhorn' does not combine with balance='quantile*' or group-limited routing")
        assert c.n_group > 0 or c.topk_group == 0, 'topk_group needs n_group > 0'
        if c.balance not in ('none', 'aux', 'bias', 'quantile', 'quantile_oracle'):
            raise ValueError(f'unknown balance {c.balance!r}')
        if c.balance.startswith('quantile') and c.router == 'hash':
            raise ValueError("balance='quantile' needs a learned router; router='hash' has no scores")
        if c.balance.startswith('quantile') and c.n_group:
            raise ValueError("balance='quantile' does not support group-limited routing (n_group > 0)")
        if c.force_even and c.router == 'hash':
            raise ValueError("force_even replaces the router's scores; it cannot combine with router='hash'")
        if c.router_softcap < 0 or c.logit_norm < 0:
            raise ValueError(f'router_softcap and logit_norm must be >= 0, got {c.router_softcap}, {c.logit_norm}')
        if c.router == 'hash' and (c.router_softcap or c.logit_norm or c.router_in_norm):
            raise ValueError("router='hash' has no router logits: router_softcap, logit_norm and router_in_norm do not apply")
        if c.bias_update not in ('sign', 'linear'):
            raise ValueError(f"bias_update must be 'sign' or 'linear', got {c.bias_update!r}")
        if c.router == 'hash' and c.n_group:
            raise ValueError("router='hash' does not support group-limited routing (n_group > 0)")
        if c.n_group:
            assert E % c.n_group == 0, 'n_experts must be divisible by n_group'
            assert 1 <= c.topk_group <= c.n_group, 'need 1 <= topk_group <= n_group'
            assert c.top_k <= c.topk_group * (E // c.n_group), 'top_k must fit inside topk_group groups'
        s.router = nn.Parameter(torch.zeros(E, C))
        if c.router_init > 0:
            nn.init.normal_(s.router, std=c.router_init)
        s.w_gu = nn.Parameter(torch.empty(E, C, 2 * h).normal_(0, 0.02))
        s.w_d = nn.Parameter(torch.empty(E, h, C).normal_(0, 0.02 / math.sqrt(2 * n_layer)))
        s.shared = SwiGLU(C, c.d_shared) if c.d_shared else None
        if s.shared is not None:
            nn.init.normal_(s.shared.gate_up.weight, std=0.02)
            nn.init.normal_(s.shared.down.weight, std=0.02 / math.sqrt(2 * n_layer))
        if c.router == 'hash':
            if c.hash_vocab < 1:
                raise ValueError("router='hash' needs hash_vocab >= 1: set it, or build the layer inside a GPT, which uses its vocab")
            # float32 on a local generator: the table depends only on hash_seed, not on the global default dtype/seed
            g = torch.Generator().manual_seed(c.hash_seed)
            s.register_buffer('hash_table', torch.rand(c.hash_vocab, E, generator=g, dtype=torch.float32)
                              .argsort(-1)[:, :c.top_k], persistent=False)                         # [vocab, k] distinct experts per token id
        s.register_buffer('bias', torch.zeros(E))                       # selection-only bias (DeepSeek-V3)
        s.register_buffer('family', torch.full((E,), -1, dtype=torch.long))  # which dense slice / parent expert
        for name in ('step_counts', 'log_counts'):
            s.register_buffer(name, torch.zeros(E), persistent=False)
        for name in ('log_dropped', 'log_entropy', 'log_z', 'log_n', 'log_assign', 'log_zero'):
            s.register_buffer(name, torch.zeros(()), persistent=False)
        if c.router == 'relu':
            s.register_buffer('relu_lambda', torch.tensor(float(c.relu_lambda0)))             # persistent: a resumed run keeps it
            for name in ('relu_act', 'relu_tok', 'log_tok'):                                 # active gates / tokens since the last update (train only)
                s.register_buffer(name, torch.zeros(()), persistent=False)
            s.layer_scale = 1.0                                                              # 1 / number of ReLU layers, set by GPT
        s.aux = torch.zeros(())
        s._q_seeded = False       # quantile EMA is seeded with the first solve (not persisted: a resumed run reseeds)
        if c.aux_window > 1:      # per-forward expert counts of the previous W-1 passes, newest last; never saved
            s.register_buffer('hist', torch.zeros(c.aux_window - 1, E), persistent=False)
        s.ec_leaky = False        # router='expert_choice': True makes EVAL use the training (non-causal) selection: a footnote, not a result
        s.router_frozen = False   # StableMoE stage 2 (stablemoe.py): router weights no longer trained
        s.bias_frozen = False     # ... and the selection bias / quantile thresholds no longer updated
        s.prob_tau = 0.0          # > 0: probabilistic selection (Gumbel top-k over softmax(logits / tau))
        s.keep = None             # bool [E] mask of experts allowed to be chosen (pruning studies)
        s.capture = None          # list: append chosen experts and weights for analysis
        s.track = None            # dict: per-expert output statistics (REAP score, max activation)
        s.mon = None              # monitoring.LayerMonitor (issue #23), set by monitoring.enable_monitor; None = off
        s._mon_pending = False
        s._gmm = None

    def _router_scores(s, xf):
        """Router logits and scores [N, E] (fp32 / fp64, or bf16 when router_fp32 is off; force_even draws random logits)."""
        c = s.c
        dt = xf.device.type
        if c.force_even:
            logits = torch.randn(xf.shape[0], c.n_experts, device=xf.device, dtype=torch.float32)
            scores = logits.softmax(-1) if c.score == 'softmax' else torch.sigmoid(logits)
        elif c.router_fp32:
            with torch.autocast(dt, enabled=False):
                logits = F.linear(s._router_input(xf.float() if xf.dtype != torch.float64 else xf), s.router.to(
                    torch.float64 if xf.dtype == torch.float64 else torch.float32))
                logits = s._shape_logits(logits)
                scores = logits.softmax(-1) if c.score == 'softmax' else torch.sigmoid(logits)
        else:
            with torch.autocast(dt, enabled=False):
                lb = s._shape_logits(F.linear(s._router_input(xf.bfloat16()), s.router.bfloat16()))
                sb = lb.softmax(-1) if c.score == 'softmax' else torch.sigmoid(lb)
            logits, scores = lb.float(), sb.float()
        return logits, scores

    def route_relu(s, xf):
        """ReMoE router: logits [N, E] and gates = ReLU(logits), computed in fp32 (float64 for float64 inputs)."""
        if s.prob_tau > 0 or s.keep is not None:
            raise ValueError("router='relu' does not support prob_tau or keep")
        if s.capture is not None:
            raise ValueError("router='relu' does not support capture: the number of experts per token varies")
        with torch.autocast(xf.device.type, enabled=False):
            dt = torch.float64 if xf.dtype == torch.float64 else torch.float32
            logits = F.linear(xf.to(dt), s.router.to(dt))
        return logits, torch.relu(logits)

    def _ec_active(s):
        """Expert choice picks the experts only in training (or in a deliberately leaky eval); otherwise token choice."""
        return s.c.router == 'expert_choice' and (s.training or s.ec_leaky)

    def ec_assign(s, scores):
        """Expert-choice assignments from scores [N, E]: flat (token, expert, weight), expert-major, exactly c per expert.
        The selection is not differentiable; the weight is the raw score of the pair, so the router learns through it."""
        c = s.c
        if s.prob_tau > 0 or s.keep is not None:
            raise ValueError("router='expert_choice' does not support prob_tau or keep")
        N, E = scores.shape
        cap = ec_capacity(N, E, c.top_k, c.ec_capacity)
        tok = expert_choice_select(scores.detach(), cap).reshape(-1)
        e = torch.arange(E, device=scores.device).repeat_interleave(cap)
        return tok, e, scores[tok, e] * c.route_scale

    # ------------------------------------------------------------------ routing
    def _router_input(s, x):
        """Router input normalisation (router_in_norm): x / sqrt(mean(x^2) + 1e-6) in x's own dtype; identity when off."""
        if not s.c.router_in_norm:
            return x
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)

    def _shape_logits(s, l):
        """Router logit shaping, in the logits' own dtype: standardise over the experts (logit_norm), then soft-cap
        (router_softcap).  Identity, and bit-identical, when both are off."""
        c = s.c
        if c.logit_norm > 0:
            mu = l.mean(-1, keepdim=True)
            l = c.logit_norm * (l - mu) * torch.rsqrt((l - mu).pow(2).mean(-1, keepdim=True) + 1e-6)
        if c.router_softcap > 0:
            l = c.router_softcap * torch.tanh(l / c.router_softcap)
        return l

    def route(s, xf, tokens=None):
        c = s.c
        E, k = c.n_experts, c.top_k
        if c.router == 'hash':
            if s.prob_tau > 0 or s.keep is not None:
                raise ValueError("router='hash' does not support prob_tau or keep")
            if tokens is None:
                raise ValueError("router='hash' needs the token ids: call layer(x, tokens)")
            if tokens.numel() != xf.shape[0]:
                raise ValueError('tokens must have one id per position of x')
            if tokens.device.type == 'cpu' and tokens.numel() and not (0 <= int(tokens.min()) and int(tokens.max()) < c.hash_vocab):
                raise ValueError(f'token id outside [0, hash_vocab={c.hash_vocab})')
            idx = s.hash_table[tokens.reshape(-1)]
            z = xf.new_zeros(xf.shape[0], E)
            return z, z, idx, xf.new_full(idx.shape, c.route_scale / k)
        logits, scores = s._router_scores(xf)
        if s._ec_active():
            idx, w = assignments_to_padded(*s.ec_assign(scores), xf.shape[0], E)
            return logits, scores, idx, w
        # the bias only moves under balance='bias'; otherwise it holds the upcycling tie-break (or zeros)
        # Thresholds live in s.bias (= -beta).  'quantile' (lagged, causal) selects with the bias left by the PREVIOUS
        # step, then does ONE Eq. 2 update from this step's scores, starting from that bias, to be used at the next step.
        # 'quantile_oracle' solves on the batch it routes (20 alternations from zero): a token's route then depends on
        # later tokens, so it is non-causal and train/eval route differently.  Eval never updates: thresholds frozen.
        lagged = c.balance == 'quantile'
        oracle = c.balance == 'quantile_oracle' and s.training and not c.force_even and not s.bias_frozen
        if oracle:
            s._quantile_update(scores, k, c.quantile_iters, None)
        sel = scores.detach() + s.bias.to(scores.dtype)
        if lagged and s.training and not c.force_even and not s.bias_frozen:
            s._quantile_update(scores, k, 1, -s.bias)         # `sel` is already built: the new thresholds apply from the next step
        if c.router == 'sinkhorn' and s.training and not c.force_even:
            with torch.no_grad():
                if s.prob_tau > 0:
                    raise ValueError("router='sinkhorn' does not combine with prob_tau > 0")
                bal = sinkhorn_balance_log if c.sinkhorn_log else sinkhorn_balance
                sel = bal(scores.detach(), c.sinkhorn_iters) + s.bias.to(scores.dtype)
        if s.training and s.prob_tau > 0:
            u = torch.rand_like(logits).clamp_(1e-9, 1 - 1e-9)
            sel = logits.detach() / s.prob_tau - torch.log(-torch.log(u))
        if s.keep is not None:
            sel = sel.masked_fill(~s.keep, float('-inf'))
        if c.n_group:                                                       # keep the best topk_group groups per token
            per = E // c.n_group
            g2 = sel.view(-1, c.n_group, per).topk(min(2, per), dim=-1).values.clamp(min=-1e4).sum(-1)
            gi = g2.topk(c.topk_group, dim=-1).indices
            gm = torch.zeros_like(g2, dtype=torch.bool).scatter_(1, gi, True)
            sel = sel.masked_fill(~gm.repeat_interleave(per, dim=1), float('-inf'))
            assert bool((torch.isfinite(sel).sum(-1) >= k).all()), 'chosen groups hold fewer than top_k allowed experts'
        idx = sel.topk(k, dim=-1).indices                                   # [N, k]
        w = scores.gather(1, idx)
        if c.norm_topk and c.router != 'expert_choice':      # expert choice keeps raw gates on both paths
            w = w / w.sum(-1, keepdim=True).clamp_min(1e-20)
        w = w * c.route_scale
        return logits, scores, idx, w

    @torch.no_grad()
    def _quantile_update(s, scores, k, iters, init):
        new = -quantile_bias(scores.detach(), k, iters, init)
        if s.c.quantile_ema > 0 and s._q_seeded:
            new = s.c.quantile_ema * s.bias.to(new.dtype) + (1 - s.c.quantile_ema) * new
        s._q_seeded = True
        s.bias.copy_(new - new.mean())

    def _windowed_loss(s, Pn, idx):
        """E * sum_i f_i P_i with f_i the share of assignments to expert i over the last W passes (this one plus
        W-1 stored, no gradient); P_i is the current batch's mean probability.  History moves only in training.

        f is formed in at least float32 whatever the dtype of the scores: counts above 256 are not exact in bf16 (a
        router_fp32=False run has bf16 scores), and the stored counts are kept in the history's own dtype.  For fp32 and
        fp64 scores nothing changes.  The history is a non-persistent buffer: after a resume it starts empty, so the
        window is shortened (1, 2, ... W-1 passes) until it has filled again."""
        E = s.c.n_experts
        dt = torch.promote_types(Pn.dtype, torch.float32)
        cur = torch.bincount(idx.reshape(-1), minlength=E).to(dt).detach()
        tot = cur.sum() + s.hist.sum().to(dt)
        f = (cur + s.hist.sum(0).to(dt)) / tot
        if s.training:
            with torch.no_grad():
                s.hist = torch.cat([s.hist[1:], cur.to(s.hist.dtype)[None]])
        return E * (f * Pn.mean(0).to(dt)).sum()

    def balance_loss(s, logits, scores, idx, B, T):
        c = s.c
        E, k = c.n_experts, c.top_k
        Pn = scores if c.score == 'softmax' else scores / scores.sum(-1, keepdim=True).clamp_min(1e-20)
        aux = logits.new_zeros(())
        if c.balance == 'aux' and c.aux_alpha > 0:
            if c.aux_window > 1:
                aux = aux + c.aux_alpha * s._windowed_loss(Pn, idx)
            else:
                g = c.aux_scope or B
                G = max(1, B // g)
                aux = aux + c.aux_alpha * _switch_loss(Pn.reshape(G, -1, E), idx.reshape(G, -1, k), E, k)
        if c.seq_aux > 0:
            aux = aux + c.seq_aux * _switch_loss(Pn.reshape(B, T, E), idx.reshape(B, T, k), E, k)
        if c.z_loss > 0:
            aux = aux + c.z_loss * torch.logsumexp(logits, -1).pow(2).mean()
        return aux

    # ------------------------------------------------------------------ experts
    def experts(s, xs, counts_list, kept_counts):
        h = s.c.d_expert
        if s.c.backend == 'gmm' and xs.is_cuda and xs.dtype == torch.bfloat16 and s.track is None:
            if s._gmm is None:
                s._gmm = grouped_mm_ok(xs.device)
            if s._gmm:
                offs = torch.cumsum(kept_counts, 0).to(torch.int32)
                hgu = torch._grouped_mm(xs, s.w_gu.to(xs.dtype), offs=offs)
                a = F.silu(hgu[:, :h]) * hgu[:, h:]
                return torch._grouped_mm(a, s.w_d.to(xs.dtype), offs=offs)
        if s.c.backend == 'bmm' and s.track is None:
            M = xs.shape[0]
            cmax = max(counts_list) if counts_list else 0
            cpad = max(64, -(-cmax // 256) * 256)            # bucketed, so cuBLAS sees few distinct shapes
            E = len(counts_list)
            if E * cpad <= 6 * max(M, 1):                     # padding waste bounded; else fall through to the loop
                e_sorted = torch.repeat_interleave(torch.arange(E, device=xs.device), kept_counts)
                pos = torch.arange(M, device=xs.device) - (torch.cumsum(kept_counts, 0) - kept_counts)[e_sorted]
                buf = xs.new_zeros(E, cpad, xs.shape[1]).index_put((e_sorted, pos), xs)
                hgu = torch.bmm(buf, s.w_gu.to(xs.dtype))
                a = F.silu(hgu[..., :h]) * hgu[..., h:]
                return torch.bmm(a, s.w_d.to(xs.dtype))[e_sorted, pos]
        # loop: one matmul per expert.  unbind once: indexing w_gu[e] per expert would make autograd build a
        # full-size zero gradient for the whole [E, C, 2h] tensor in every expert's backward; unbind stacks once
        wgu, wd = s.w_gu.to(xs.dtype).unbind(0), s.w_d.to(xs.dtype).unbind(0)     # one cast per layer, not per expert
        outs, s0 = [], 0
        for e, n in enumerate(counts_list):
            if n == 0:
                continue
            hgu = xs[s0:s0 + n] @ wgu[e]
            o = (F.silu(hgu[:, :h]) * hgu[:, h:]) @ wd[e]
            if s.track is not None:
                s._track(e, o, s0, n)
            outs.append(o)
            s0 += n
        return torch.cat(outs) if outs else xs.new_zeros(0, s.C)

    def _track(s, e, o, s0, n):
        t = s.track
        with torch.no_grad():
            nrm = o.float().norm(dim=-1)
            wts = t['_w'][s0:s0 + n].float()
            t['reap'][e] += (wts * nrm).sum()
            t['n'][e] += n
            t['maxabs'][e] = torch.maximum(t['maxabs'][e], o.float().abs().max())

    # ------------------------------------------------------------------ forward
    def forward(s, x, tokens=None):
        c = s.c
        B, T, C = x.shape
        N, E, k = B * T, c.n_experts, c.top_k
        xf = x.reshape(N, C)
        ec = s._ec_active()
        relu = c.router == 'relu'
        if ec:      # expert choice (training): ragged (token, expert, weight) assignments, exactly cap tokens per expert
            logits, scores = s._router_scores(xf)
            tok_a, flat_e, flat_w = s.ec_assign(scores)
            ec_cap = tok_a.numel() // E
            counts = torch.full((E,), ec_cap, device=x.device, dtype=s.step_counts.dtype)      # known: no device read-back
        elif relu:  # ReMoE: gates = ReLU(logits); the active (token, expert) pairs are the positive gates
            logits, gates = s.route_relu(xf)
            active = gates > 0
        else:
            logits, scores, idx, w = s.route(xf, tokens) if c.router == 'hash' else s.route(xf)

        with torch.no_grad():
            if relu:
                counts = active.sum(0).to(s.step_counts.dtype)
            elif not ec:
                counts = torch.bincount(idx.reshape(-1), minlength=E).to(s.step_counts.dtype)
            s.step_counts += counts
            s.log_counts += counts
            if c.router not in ('hash', 'relu'):
                Pn = scores if c.score == 'softmax' else scores / scores.sum(-1, keepdim=True).clamp_min(1e-20)
                s.log_entropy += -(Pn * Pn.clamp_min(1e-20).log()).sum(-1).mean().to(s.log_entropy.dtype)
                s.log_z += torch.logsumexp(logits.float(), -1).pow(2).mean().to(s.log_z.dtype)
            s.log_n += 1
            s.log_assign += tok_a.numel() if ec else (counts.sum().to(s.log_assign.dtype) if relu else N * k)   # relu: the number of active gates
            if relu:
                s.log_tok += N
                s.log_zero += (~active.any(-1)).sum().to(s.log_zero.dtype) / N          # share of tokens with no active expert
                if s.training:
                    s.relu_act += counts.sum().to(s.relu_act.dtype)
                    s.relu_tok += N
            if ec:
                hit = torch.zeros(N, device=tok_a.device, dtype=s.log_zero.dtype).index_add_(0, tok_a, torch.ones_like(tok_a, dtype=s.log_zero.dtype))
                s.log_zero += (hit == 0).sum().to(s.log_zero.dtype) / N      # index_add_, not bincount: bincount reads its size back from the device
        if s.capture is not None:
            if ec:
                cidx, cw = assignments_to_padded(tok_a, flat_e, flat_w.detach(), N, E)
                s.capture.append((cidx.to(torch.int16).cpu(), cw.float().cpu()))
            else:
                s.capture.append((idx.detach().to(torch.int16).cpu(), w.detach().float().cpu()))

        if relu:
            s.aux = (s.relu_lambda * s.layer_scale * relu_reg(gates, k, c.relu_lb)) if s.training else logits.new_zeros(())
        elif ec:
            s.aux = c.z_loss * torch.logsumexp(logits, -1).pow(2).mean() if s.training and c.z_loss > 0 else logits.new_zeros(())
        else:
            s.aux = s.balance_loss(logits, scores, idx, B, T) if s.training and c.router != 'hash' else logits.new_zeros(())
        mon = s.mon is not None and s.training

        # dispatch: k-major flattening, so within an expert all first choices come before second choices
        cl = None
        if relu:
            # e-major flattening [E * N]: a stable sort that puts the active entries first keeps them sorted by expert,
            # then by token.  The number of active entries comes from the host copy of the per-expert counts that every
            # backend needs anyway, so this adds no synchronisation.
            kept_counts = counts.long()
            cl = kept_counts.tolist()
            g_flat = gates.t().reshape(-1)
            flat_w = g_flat * c.route_scale
            order = torch.argsort((g_flat == 0).to(torch.uint8), stable=True)[:sum(cl)]
        elif not ec:
            flat_e = idx.t().reshape(-1)
            flat_w = w.t().reshape(-1)
        if not relu:
            order = torch.argsort(flat_e, stable=True)
            kept_counts = counts.long()
        if c.capacity_factor > 0 and not relu:
            cap = math.ceil(N * k / E * c.capacity_factor)
            e_sorted = flat_e[order]
            starts = torch.cumsum(kept_counts, 0) - kept_counts
            pos = torch.arange(order.numel(), device=x.device) - starts[e_sorted]
            keep = pos < cap
            order = order[keep]
            kept_counts = torch.bincount(flat_e[order], minlength=E)
            with torch.no_grad():
                s.log_dropped += (N * k - order.numel())
        tok = tok_a[order] if ec else order % N
        if torch.is_autocast_enabled(x.device.type):
            xc = xf.to(torch.get_autocast_dtype(x.device.type))
        else:
            xc = xf
        wsel = flat_w[order]
        if s.track is not None:
            s.track['_w'] = wsel.detach()
        if cl is None:
            cl = [ec_cap] * E if ec else kept_counts.tolist()
        s._mon_pending = mon
        if c.recompute and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            ys = checkpoint(s._block, xc, tok, wsel, cl, kept_counts, use_reentrant=False)
        else:
            ys = s._block(xc, tok, wsel, cl, kept_counts)
        acc = torch.float64 if x.dtype == torch.float64 else torch.float32
        y = torch.zeros(N, C, device=x.device, dtype=acc).index_add_(0, tok, ys.to(acc))
        y = y.view(B, T, C)
        sh = s.shared(x) if s.shared is not None else None
        if mon:                   # monitoring only reads tensors that exist anyway; see moelab/monitoring.py
            Pn = None if c.router in ('hash', 'relu') else (scores if c.score == 'softmax' else scores / scores.sum(-1, keepdim=True).clamp_min(1e-20))
            cap = math.ceil(N * k / E * c.capacity_factor) if c.capacity_factor > 0 and not ec else None
            if ec or relu:      # no per-token top-k (idx, w are None), so the token-choice-only metrics are skipped
                s.mon.observe(None, None, None, counts, B, T, s.aux, y, sh, None)
            else:
                s.mon.observe(idx, w, Pn, counts, B, T, s.aux, y, sh, cap)
        if sh is not None:
            y = y + sh
        return y

    def _block(s, xc, tok, wsel, counts_list, kept_counts):
        ys = s.experts(xc[tok], counts_list, kept_counts)
        if s._mon_pending:        # once per forward call (a recompute under checkpointing finds it already False)
            s._mon_pending = False
            s.mon.observe_experts(ys.detach(), kept_counts)
        return ys * wsel.to(ys.dtype).unsqueeze(-1)

    # ------------------------------------------------------------------ balancing + logging
    def freeze_routing(s, freeze_bias: bool = True):
        """StableMoE stage 2: stop training the router.  Its weights get no gradient from now on (so no optimiser step,
        momentum or weight decay reaches them); ``freeze_bias`` also stops the selection bias / quantile thresholds
        moving.  Irreversible within a run; not saved in checkpoints."""
        s.router.requires_grad_(False)
        s.router.grad = None
        s.router_frozen = True
        s.bias_frozen = s.bias_frozen or freeze_bias

    @torch.no_grad()
    def update_bias(s):
        """Auxiliary-loss-free balancing (DeepSeek-V3): b_i += gamma * sign(mean load - load_i), after every step.
        bias_update='linear' uses gamma * (mean - load_i) / mean instead: unclamped, so one hot expert gives a relative
        error down to -(E-1); it equals the sign step at |relative error| = 1, e.g. gamma 3e-3 matches the sign
        baseline's 1e-3 at a 1/3 relative error."""
        c = s.c
        if c.balance == 'bias' and c.router != 'hash' and c.bias_gamma > 0 and not s.bias_frozen and s.step_counts.sum() > 0:
            cnt = s.step_counts
            err = cnt.mean() - cnt
            s.bias += c.bias_gamma * (torch.sign(err) if c.bias_update == 'sign' else err / cnt.mean())
        s.step_counts.zero_()
        if c.router == 'relu':       # GPT.update_bias has already read the controller's sparsity from these
            s.relu_act.zero_()
            s.relu_tok.zero_()

    @torch.no_grad()
    def read_stats(s, reset=True):
        n = max(1.0, float(s.log_n))
        cnt = s.log_counts.clone()
        mean = cnt.mean().clamp_min(1e-9)
        out = {
            'counts': cnt.long().tolist(),
            'maxvio': float((cnt.max() - mean) / mean),
            'dead': int((cnt == 0).sum()),
            'entropy': None if s.c.router in ('hash', 'relu') else float(s.log_entropy) / n,   # no router distribution to measure
            'z': None if s.c.router in ('hash', 'relu') else float(s.log_z) / n,
            'dropped': float(s.log_dropped) / max(1.0, float(s.log_assign)),
            'zero_tok': float(s.log_zero) / n,                  # share of tokens with no expert (expert choice only)
            'bias_absmax': float(s.bias.abs().max()),
        }
        if s.c.router == 'relu':
            tok = max(1.0, float(s.log_tok))
            out['active_mean'] = float(s.log_assign) / tok                  # experts per token, averaged over the window
            out['sparsity'] = 1.0 - out['active_mean'] / s.c.n_experts      # the quantity the controller steers to 1 - k/E
            out['relu_lambda'] = float(s.relu_lambda)
        if reset:
            for b in (s.log_counts, s.log_dropped, s.log_entropy, s.log_z, s.log_n, s.log_assign, s.log_zero):
                b.zero_()
            if s.c.router == 'relu':
                s.log_tok.zero_()
        return out

    def n_params(s):
        c = s.c
        per_exp = s.w_gu[0].numel() + s.w_d[0].numel()
        shared = sum(p.numel() for p in s.shared.parameters()) if s.shared is not None else 0
        return {'router': s.router.numel(), 'expert': per_exp, 'experts': per_exp * c.n_experts, 'shared': shared,
                'total': s.router.numel() + per_exp * c.n_experts + shared,
                'active': s.router.numel() + per_exp * c.top_k + shared}
