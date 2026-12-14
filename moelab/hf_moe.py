"""Read-only routing hooks for released Hugging Face MoE models (inference-only studies of public models).

Everything here attaches PyTorch hooks to the router (gate) of each MoE block.  ``Recorder`` and ``ReapScorer`` only observe:
the model's outputs are bit-identical with and without them (tested on a tiny random OLMoE on CPU).  ``Pruner`` is the one
intervention: it deletes experts the way a pruned checkpoint would, by removing their router rows (their logits become -inf
before the softmax), so the remaining experts share the probability mass and the top-k is taken among them.

A model family is one entry in ``FAMILIES``: how to find its MoE blocks, how to read / rebuild its gate's output, how to read
the experts' call arguments and how to compute one routed expert's output (for the REAP score).  Adding a family means adding
one ``Family``; nothing else in this file or in the Modal driver changes.  Layouts that differ (a shared expert, which is not
a routed expert and so is never scored; quantised fused expert tensors; another call signature) are handled inside the
family's own functions.  Registered: ``olmoe``, ``qwen4_moe`` (+ ``qwen4_moe_text``), ``qwen2_moe`` (Qwen1.5-MoE-A2.7B) and
``deepseek_v2`` (DeepSeek-V2-Lite; greedy routing only can be pruned); the last two are covered by tiny-checkpoint CPU tests
only (``tests/unit/test_hf_moe_public_families.py``, ``tests/unit/test_public_study.py``), not yet run on the real weights.

Hook order: ``Pruner`` must be attached before ``Recorder`` (the recorder then sees the pruned routing).  Attaching a Pruner
while a Recorder is already attached raises ``RuntimeError``.

Definitions used by the summaries (counts[l, e] = (token, expert) assignments received by expert e in layer l)
    MaxVio   (max_e count - mean_e count) / mean_e count, over the whole sample (0 = perfectly even)
    dead     experts with zero assignments over the sample;  near-dead = fewer than 10% of the mean
    entropy  mean over tokens of the entropy (nats) of the router's softmax over all experts; max is ln(E)
    repeat   share of consecutive token pairs (same sequence) whose first-choice expert is the same; the baseline is the
             chance rate sum_e share_e^2 of the first-choice marginal, i.e. what independent tokens would give.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F


# ------------------------------------------------------------------ families
@dataclass(frozen=True)
class Family:
    name: str
    block_classes: tuple          # class names of the sparse MoE blocks
    parse: Callable               # (gate_output) -> (logits [N,E], weights [N,k], idx [N,k])
    reroute: Callable             # (gate, logits [N,E], keep [E] bool) -> same triple, with experts where ~keep removed
    expert_out: Callable = None   # (experts_module, x [n,d], e, ctx) -> [n,d]: routed expert e's output, before the gate weight
    expert_prepare: Callable = None  # optional (experts_module) -> ctx, once per layer call (e.g. dequantise all experts in one op)
    expert_args: Callable = None  # (positional args of experts.forward) -> (x [N,d], idx [N,k], w [N,k]); default: first three
    check_prune: Callable = None  # optional (gate) -> None; raises if this gate's routing cannot be pruned (checked when the Pruner attaches)
    gate_of: Callable = None      # (moe block) -> its router module; default block.gate
    experts_of: Callable = None   # (moe block) -> its routed-experts module; default block.experts


def _olmoe_parse(out):
    logits, weights, idx = out
    return logits, weights, idx


def _olmoe_reroute(gate, logits, keep):
    masked = logits.masked_fill(~keep.to(logits.device), float('-inf'))
    probs = F.softmax(masked, dtype=torch.float, dim=-1)
    w, idx = torch.topk(probs, gate.top_k, dim=-1)
    if gate.norm_topk_prob:
        w = w / w.sum(dim=-1, keepdim=True)
    return logits, w.to(logits.dtype), idx


def dequantize_block_fp8(w, scale_inv, block, fp32_scales=False):
    """bf16 copy of block-FP8 weights w [..., N, K] with scales scale_inv [..., N/b0, K/b1] (all experts in one vectorised op).
    Default (``fp32_scales=False``) casts the scales to bf16 before multiplying: this is the path the committed Qwen4 results
    used, kept as the default so they stay reproducible (it adds ~0.4% per-block error).  ``fp32_scales=True`` multiplies in
    fp32 and casts the product to bf16 afterwards (more accurate)."""
    b0, b1 = block
    N, K = w.shape[-2:]
    assert N % b0 == 0 and K % b1 == 0, f'weight {tuple(w.shape)} is not a multiple of the {block} scale block'
    lead = w.shape[:-2]
    if fp32_scales:
        x = w.to(torch.float32).reshape(*lead, N // b0, b0, K // b1, b1)
        return (x * scale_inv.to(torch.float32)[..., :, None, :, None]).reshape(*lead, N, K).to(torch.bfloat16)
    x = w.to(torch.bfloat16).reshape(*lead, N // b0, b0, K // b1, b1)
    return (x * scale_inv.to(torch.bfloat16)[..., :, None, :, None]).reshape(*lead, N, K)


def prefix_nll(per_batch, prune_eval, batch, n_eval):
    """(sum NLL, token count) of the first ``prune_eval`` sequences from per-batch (nll_sum, n_tokens) pairs.  Exact only when the
    prefix ends on a batch boundary, so that is asserted."""
    assert prune_eval % batch == 0 and prune_eval <= n_eval, 'prune_eval must be a multiple of batch and <= n_eval'
    nb = prune_eval // batch
    return sum(a for a, _ in per_batch[:nb]), sum(b for _, b in per_batch[:nb])


def fused_prepare(ex):
    """Per-layer-call context for ``fused_expert_out``: bf16-dequantised expert tensors for a block-FP8 module, else None."""
    if hasattr(ex, 'gate_up_proj_scale_inv'):
        blk = tuple(ex.block_size)
        return (dequantize_block_fp8(ex.gate_up_proj, ex.gate_up_proj_scale_inv, blk),
                dequantize_block_fp8(ex.down_proj, ex.down_proj_scale_inv, blk))
    return None


def fused_expert_out(ex, x, e, ctx=None):
    """Routed expert ``e`` of a fused-tensor experts module (gate_up_proj [E, 2I, d], down_proj [E, d, I], act_fn).  A block-FP8
    module (as in released FP8 checkpoints: ``*_scale_inv`` tensors, ``linear`` and ``_apply_gate`` methods) is computed through
    its own quantised linear, so the score is that of the checkpoint as served."""
    if ctx is not None:        # ctx from fused_prepare: bf16-dequantised weights, bf16 activations (no activation quantisation)
        gu, dn = ctx
        g, u = F.linear(x, gu[e]).chunk(2, dim=-1)
        return F.linear(ex.act_fn(g) * u, dn[e])
    if hasattr(ex, 'gate_up_proj_scale_inv'):
        h = ex._apply_gate(ex.linear(x, ex.gate_up_proj[e], ex.gate_up_proj_scale_inv[e]))
        return ex.linear(h, ex.down_proj[e], ex.down_proj_scale_inv[e])
    g, u = F.linear(x, ex.gate_up_proj[e]).chunk(2, dim=-1)
    return F.linear(ex.act_fn(g) * u, ex.down_proj[e])


FAMILIES = {'olmoe': Family('olmoe', ('OlmoeSparseMoeBlock',), _olmoe_parse, _olmoe_reroute, expert_out=fused_expert_out)}
# Qwen4 MoE: same router contract as OLMoE (softmax over all experts, top-k, optional renormalisation); the block adds a
# shared expert (+ sigmoid gate) outside ``experts``, so scoring the routed experts never touches it.
_QWEN4 = Family('qwen4_moe', ('Qwen4MoeTextSparseMoeBlock',), _olmoe_parse, _olmoe_reroute, expert_out=fused_expert_out,
                expert_prepare=fused_prepare)
FAMILIES['qwen4_moe'] = _QWEN4
FAMILIES['qwen4_moe_text'] = _QWEN4

# Qwen1.5-MoE-A2.7B (``qwen2_moe``): the OLMoE router contract (softmax over all experts, top-k, ``norm_topk_prob`` False in the
# released config).  The shared expert (one MLP, 5632 wide = 4 x 1408, scaled by a sigmoid gate) is a sibling of ``experts`` in the block, so it is never scored or pruned.
FAMILIES['qwen2_moe'] = Family('qwen2_moe', ('Qwen2MoeSparseMoeBlock',), _olmoe_parse, _olmoe_reroute, expert_out=fused_expert_out)


def _dsv2_parse(out):
    """DeepseekV2's router takes its top-k with ``sorted=False``, so column 0 is not the argmax; the observers read column 0 as
    the first choice, so sort each row by descending weight (a reorder of the same (expert, weight) pairs; the model's own
    output is not touched)."""
    logits, weights, idx = out
    weights, order = weights.sort(dim=-1, descending=True)
    return logits, weights, idx.gather(-1, order)


def _dsv2_check_prune(gate):
    if gate.topk_method != 'greedy':
        raise NotImplementedError(f"Pruner supports topk_method='greedy' only (DeepSeek-V2-Lite); got '{gate.topk_method}' "
                                  f"(group_limited_greedy cannot be pruned without redefining the groups)")


def _dsv2_reroute(gate, logits, keep):
    """The model's own greedy routing (softmax in fp32, top-k, times ``routed_scaling_factor``; no renormalisation) over the
    kept experts.  Group-limited routing (``topk_method='group_limited_greedy'``, full DeepSeek-V2) is observed but not
    prunable: the group structure changes when experts are removed, so that would be a different router.  The Pruner refuses
    it when it attaches (``check_prune``), before any forward pass."""
    _dsv2_check_prune(gate)
    masked = logits.masked_fill(~keep.to(logits.device), float('-inf'))
    # sorted=False exactly as the model does: with nothing removed this is the model's own op on the model's own input, so the
    # output is bit-identical (a different column order can change the summation order in a grouped expert kernel)
    w, idx = torch.topk(F.softmax(masked, dtype=torch.float, dim=-1), k=gate.top_k, dim=-1, sorted=False)
    return logits, w * gate.routed_scaling_factor, idx


# DeepSeek-V2-Lite (``deepseek_v2``): 64 routed experts top-6 plus 2 shared experts (``shared_experts``, outside ``experts``);
# the first layer is a dense MLP (``first_k_dense_replace=1``) and has no gate, so ``gates()`` lists the MoE layers only.
FAMILIES['deepseek_v2'] = Family('deepseek_v2', ('DeepseekV2Moe',), _dsv2_parse, _dsv2_reroute, expert_out=fused_expert_out,
                                 check_prune=_dsv2_check_prune)


def _first3(args):
    return args[0], args[1], args[2]


def family_of(model):
    return FAMILIES[model.config.model_type]


def blocks(model):
    fam = family_of(model)
    found = [m for m in model.modules() if type(m).__name__ in fam.block_classes]
    if not found:
        raise RuntimeError(f"no MoE block found in {type(model).__name__}: looked for classes {fam.block_classes} "
                           f"(family '{fam.name}'); check Family.block_classes against the installed transformers version")
    return found


def gates(model):
    of = family_of(model).gate_of or (lambda b: b.gate)
    return [of(b) for b in blocks(model)]


def experts(model):
    of = family_of(model).experts_of or (lambda b: b.experts)
    return [of(b) for b in blocks(model)]


def n_experts_topk(model):
    g = gates(model)[0]
    return int(g.num_experts), int(g.top_k)


class _Hooked:
    """Context manager owning a list of hook handles."""

    def __init__(self, model):
        self.model, self.fam, self.handles = model, family_of(model), []

    def __enter__(self):
        self.attach()
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []


# ------------------------------------------------------------------ observers
class Recorder(_Hooked):
    """Top-k expert ids, gate weights and router entropy of every MoE layer.  ``store=True`` also keeps the raw per-batch
    ``idx[l]`` / ``w[l]`` lists (tests, small samples).  Call ``set_shape(B, T)`` before each forward so that consecutive-token
    statistics stay inside a sequence."""

    def __init__(self, model, store=False):
        super().__init__(model)
        self.store = store
        self.E, self.k = n_experts_topk(model)
        self.L = len(gates(model))
        self.shape = None
        self.counts = [torch.zeros(self.E, dtype=torch.float64) for _ in range(self.L)]
        self.top1 = [torch.zeros(self.E, dtype=torch.float64) for _ in range(self.L)]
        self.ent = [0.0] * self.L
        self.rep = [0] * self.L
        self.pairs = [0] * self.L
        self.tokens = [0] * self.L
        self.idx = [[] for _ in range(self.L)]
        self.w = [[] for _ in range(self.L)]

    def set_shape(self, B, T):
        self.shape = (B, T)

    def attach(self):
        for l, g in enumerate(gates(self.model)):
            self.handles.append(g.register_forward_hook(lambda m, a, out, l=l: self._see(l, out)))
            g._moelab_recorders = getattr(g, '_moelab_recorders', 0) + 1

    def __exit__(self, *exc):
        for g in gates(self.model):
            if getattr(g, '_moelab_recorders', 0):
                g._moelab_recorders -= 1
        super().__exit__(*exc)

    @torch.no_grad()
    def _see(self, l, out):
        logits, w, idx = self.fam.parse(out)
        N = idx.shape[0]
        self.counts[l] += torch.bincount(idx.reshape(-1), minlength=self.E).double().cpu()
        self.top1[l] += torch.bincount(idx[:, 0], minlength=self.E).double().cpu()
        p = F.softmax(logits.float(), dim=-1)
        self.ent[l] += float(-(p * torch.log(p.clamp_min(1e-30))).sum())
        self.tokens[l] += N
        if self.shape is None:                      # no set_shape: the batch is taken as one sequence
            B, T = 1, N
        else:
            B, T = self.shape
            assert B * T == N, f'set_shape{self.shape} does not match the {N} tokens routed in layer {l}'
        t1 = idx[:, 0].reshape(B, T)
        self.rep[l] += int((t1[:, 1:] == t1[:, :-1]).sum())
        self.pairs[l] += B * (T - 1)
        if self.store:
            self.idx[l].append(idx.detach().cpu())
            self.w[l].append(w.detach().cpu())

    def stats(self):
        share = [(t / t.sum()).numpy() for t in self.top1]
        return {'counts': [c.long().tolist() for c in self.counts],
                'tokens': self.tokens[0],
                'entropy': [e / max(n, 1) for e, n in zip(self.ent, self.tokens)],
                'first_choice_repeat': [r / max(p, 1) for r, p in zip(self.rep, self.pairs)],
                'first_choice_repeat_chance': [float((s ** 2).sum()) for s in share],
                'top1_counts': [t.long().tolist() for t in self.top1]}


class ReapScorer(_Hooked):
    """REAP-style expert saliency: the mean over the tokens routed to an expert of  gate weight x ||expert output||_2
    (the expert's own output before it is scaled by the gate weight).  Observes the experts' inputs; recomputes each routed
    expert once more for the norm, so it costs about one extra expert forward."""

    def __init__(self, model):
        super().__init__(model)
        self.E, _ = n_experts_topk(model)
        L = len(gates(model))
        self.sum = torch.zeros(L, self.E, dtype=torch.float64)
        self.n = torch.zeros(L, self.E, dtype=torch.float64)

    def attach(self):
        for l, ex in enumerate(experts(self.model)):
            self.handles.append(ex.register_forward_pre_hook(lambda m, a, l=l: self._see(l, m, a)))

    @torch.no_grad()
    def _see(self, l, ex, args):
        x, idx, w = (self.fam.expert_args or _first3)(args)
        ctx = self.fam.expert_prepare(ex) if self.fam.expert_prepare else None
        for e in torch.unique(idx).tolist():
            tok, pos = torch.where(idx == e)
            out = self.fam.expert_out(ex, x[tok], e, ctx)
            self.sum[l, e] += float((w[tok, pos].float() * out.float().norm(dim=-1)).sum())
            self.n[l, e] += len(tok)

    def result(self):
        return (self.sum / self.n.clamp_min(1)).numpy(), self.n.numpy()


# ------------------------------------------------------------------ intervention
class Pruner(_Hooked):
    """Remove experts: ``keep`` is a bool array [L, E]; a False entry deletes that expert's router row in that layer."""

    def __init__(self, model, keep):
        super().__init__(model)
        self.keep = torch.as_tensor(np.asarray(keep, dtype=bool))
        assert self.keep.shape[0] == len(gates(model))

    def attach(self):
        if self.fam.check_prune:                      # refuse an unprunable router now, not in the first pruned forward
            for g in gates(self.model):
                self.fam.check_prune(g)
        for g in gates(self.model):
            if getattr(g, '_moelab_recorders', 0):
                raise RuntimeError('attach Pruner before Recorder: a Recorder already attached would record the unpruned routing')
        for l, g in enumerate(gates(self.model)):
            self.handles.append(g.register_forward_hook(lambda m, a, out, l=l: self._route(l, m, out)))

    def _route(self, l, gate, out):
        logits, _, _ = self.fam.parse(out)
        return self.fam.reroute(gate, logits, self.keep[l])


# ------------------------------------------------------------------ numpy summaries
def keep_mask(score, frac, min_keep=1):
    """bool [L, E]: per layer drop the round(frac * E) experts with the lowest score (ties: lower index first)."""
    score = np.asarray(score)
    L, E = score.shape
    n_drop = min(int(round(frac * E)), E - min_keep)
    keep = np.ones((L, E), dtype=bool)
    for l in range(L):
        keep[l, np.argsort(score[l], kind='stable')[:n_drop]] = False
    return keep


def load_summary(counts):
    """Per-layer MaxVio, dead and near-dead experts from counts [L, E]."""
    c = np.asarray(counts, dtype=float)
    mean = c.mean(1)
    return {'maxvio': ((c.max(1) - mean) / mean).tolist(), 'dead': (c == 0).sum(1).tolist(),
            'near_dead': (c < 0.1 * mean[:, None]).sum(1).tolist()}


# ------------------------------------------------------------------ running a token sample
@torch.no_grad()
def run_batches(model, seqs, batch=8, rec=None, dev=None):
    """Forward ``seqs`` [S, T] (int token ids) in batches of whole sequences; the hooks do the observing."""
    dev = dev or next(model.parameters()).device
    for i in range(0, len(seqs), batch):
        x = seqs[i:i + batch].to(dev)
        if rec is not None:
            rec.set_shape(*x.shape)
        model(x, use_cache=False)


@torch.no_grad()
def nll(model, seqs, batch=8, dev=None):
    """(sum of next-token negative log-likelihood in nats, number of predicted tokens) over seqs [S, T]."""
    dev = dev or next(model.parameters()).device
    tot, n = 0.0, 0
    for i in range(0, len(seqs), batch):
        x = seqs[i:i + batch].to(dev)
        lg = model(x, use_cache=False).logits[:, :-1].float()
        tot += float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction='sum'))
        n += x[:, 1:].numel()
    return tot, n


def ep_summary(fit_counts, eval_counts, G=8):
    """Expert-parallel balance at G virtual GPUs from per-layer counts [L, E] (max/mean GPU load, 1.0 = perfect), using the
    placements of ``ep_study``.  Placements are fitted on ``fit_counts`` and measured on ``eval_counts``; ``greedy_oracle``
    fits on the evaluation counts themselves (the best the greedy packing can do)."""
    from . import ep_study
    out = {}
    for kind in ep_study.PLACEMENTS:
        v = ep_study.evaluate_layers(fit_counts, eval_counts, G, kind)
        out[kind] = {'layers': v, 'mean': float(np.mean(v)), 'worst': float(np.max(v))}
    v = ep_study.evaluate_layers(eval_counts, eval_counts, G, 'greedy')
    out['greedy_oracle'] = {'layers': v, 'mean': float(np.mean(v)), 'worst': float(np.max(v))}
    return out
