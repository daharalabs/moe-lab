"""A GPT (12 layers x 384, 6 heads, RoPE, tied 50k embedding), with the feed-forward block that
this session is about made swappable:

    ffn = 'dense'   SwiGLU, d_ff = 1,024 wide (= 8 slices of 128, the way Qwen3-30B-A3B's 6,144 = 8 x 768)
    ffn = 'moe'     the MoE layer of moe.py in every layer (or only in ``moe_layers``)

A SwiGLU of width 1,024 has 3 x 384 x 1,024 = 1.18M weights, exactly the 2 x 384 x 1,536 of a 4x-wide GELU MLP,
so the dense model is a standard GPT with a gated expert as its FFN.
Norms are RMSNorm (Qwen3), the residual stream is fp32, the LM head is tied to the embedding.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .mod import EVAL_MODES, MoDRouting, mod_k
from .moe import MoE, MoECfg, SwiGLU, relu_lambda_update
from .mtp import MTPHead, shift as mtp_shift


@dataclass
class ModelCfg:
    vocab: int = 50304
    n_layer: int = 12
    width: int = 384
    n_head: int = 6
    ffn: str = 'dense'
    d_ff: int = 1024
    moe: MoECfg = field(default_factory=MoECfg)
    moe_layers: tuple = ()          # empty = every layer
    ce_chunk: int = 0
    rope_base: float = 10000.0
    mod_capacity: float = 0.0       # Mixture-of-Depths (moelab/mod.py): fraction of tokens a MoD block processes; 0 = off
    mod_every: int = 2              # block i is a MoD block when mod_capacity > 0 and i % mod_every == mod_every - 1
    mod_eval: str = 'predictor'     # causal evaluation path: 'predictor' | 'threshold' ('topk' = non-causal oracle)
    mtp_ce_chunk: int = 0           # rows per checkpointed slice of the MTP heads' loss (0 = use ce_chunk); saves their logits memory
    mtp_depth: int = 0              # auxiliary multi-token-prediction heads (training only, see mtp.py); 0 = none built

    def asdict(self):
        d = asdict(self)
        d['moe'] = self.moe.asdict()
        return d


def mod_layers(c: ModelCfg):
    """Indices of the Mixture-of-Depths blocks: none when mod_capacity == 0, else every ``mod_every``-th (the first of each
    group stays dense, as in the paper)."""
    if c.mod_capacity <= 0:
        return ()
    return tuple(i for i in range(c.n_layer) if i % c.mod_every == c.mod_every - 1)


class Rotary(nn.Module):
    def __init__(s, head_dim, base):
        super().__init__()
        s.register_buffer('inv', 1.0 / base ** (torch.arange(0, head_dim, 2).float() / head_dim), persistent=False)
        s._cache = (0, None, None)

    def forward(s, T, device, dtype):
        if s._cache[0] < T or s._cache[1].device != device or s._cache[1].dtype != dtype:
            t = torch.arange(max(T, 1024), device=device, dtype=dtype)
            fr = torch.outer(t, s.inv.to(device, dtype))
            s._cache = (len(t), fr.cos()[None, None], fr.sin()[None, None])
        return s._cache[1][:, :, :T], s._cache[2][:, :, :T]


def _rope(x, cos, sin):
    xf = x if x.dtype == torch.float64 else x.float()
    x1, x2 = xf.chunk(2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).type_as(x)


class Block(nn.Module):
    def __init__(s, c: ModelCfg, rotary: Rotary, layer: int):
        super().__init__()
        C = c.width
        s.nh, s.hd = c.n_head, C // c.n_head
        s.ln1, s.ln2 = nn.RMSNorm(C), nn.RMSNorm(C)
        s.qkv, s.proj = nn.Linear(C, 3 * C, bias=False), nn.Linear(C, C, bias=False)
        use_moe = c.ffn == 'moe' and (not c.moe_layers or layer in c.moe_layers)
        s.ffn = MoE(C, c.moe, c.n_layer) if use_moe else SwiGLU(C, c.d_ff)
        s.rotary = [rotary]
        s.mod = MoDRouting(C, c.mod_capacity, c.mod_eval, layer) if layer in mod_layers(c) else None

    def attn_pos(s, x, pos, T, key_mask=None):
        """Attention over a subset of a length-T sequence.  x [B, n, C] holds the subset in ascending position order and pos
        [B, n] their positions (RoPE uses the ORIGINAL positions).  With ``key_mask`` [B, T] (x is then the whole
        sequence, pos ignored) a query attends only to selected keys at or before it; its own row is always allowed so
        that an unselected query row is finite (its output is discarded by the caller)."""
        B, n, C = x.shape
        q, k, v = (t.view(B, n, s.nh, s.hd).transpose(1, 2) for t in s.qkv(x).split(C, dim=2))
        cos, sin = s.rotary[0](T, x.device, torch.float64 if x.dtype == torch.float64 else torch.float32)
        if key_mask is None:
            cos, sin = cos[0, 0][pos][:, None], sin[0, 0][pos][:, None]
        q, k = _rope(q, cos, sin), _rope(k, cos, sin)
        if key_mask is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            allow = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))[None] & key_mask[:, None, :]
            allow = allow | torch.eye(T, dtype=torch.bool, device=x.device)[None]
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=allow[:, None])
        return s.proj(y.transpose(1, 2).reshape(B, n, C))

    def attn(s, x):
        B, T, C = x.shape
        q, k, v = (t.view(B, T, s.nh, s.hd).transpose(1, 2) for t in s.qkv(x).split(C, dim=2))
        cos, sin = s.rotary[0](T, x.device, torch.float64 if x.dtype == torch.float64 else torch.float32)
        q, k = _rope(q, cos, sin), _rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return s.proj(y.transpose(1, 2).reshape(B, T, C))

    def _ffn(s, h, tokens=None):
        return s.ffn(h, tokens) if tokens is not None and isinstance(s.ffn, MoE) else s.ffn(h)

    def forward(s, x, tokens=None):
        if s.mod is not None:
            return s._forward_mod(x, tokens)
        x = x + s.attn(s.ln1(x))
        h = s.ln2(x)
        return x + (s.ffn(h, tokens) if tokens is not None and isinstance(s.ffn, MoE) else s.ffn(h))

    def _forward_mod(s, x, tokens=None):
        """x + r * f(x) for the selected tokens, x for the rest.  ``f`` = attention + FFN over the selected tokens only."""
        B, T, C = x.shape
        h = s.ln1(x)
        sc, idx, mask = s.mod.select(h)
        if idx is not None:                                        # fixed capacity: gather k tokens per sequence
            ig = idx[..., None].expand(-1, -1, C)
            xg, hg = x.gather(1, ig), h.gather(1, ig)
            a = s.attn_pos(hg, idx, T)
            f = s._ffn(s.ln2(xg + a), None if tokens is None else tokens.gather(1, idx))
            delta = sc.gather(1, idx)[..., None] * (a + f)
            return x.scatter_add(1, ig, delta.to(x.dtype))         # skipped positions are never written: exact copies
        a = s.attn_pos(h, None, T, key_mask=mask)                  # per-token causal decision: masked, whole sequence
        x2 = x + a
        h2 = s.ln2(x2)
        if isinstance(s.ffn, MoE):                                 # route only the selected tokens (eval only: ragged)
            sel = h2[mask]
            f = torch.zeros_like(x2)
            if sel.shape[0]:
                f[mask] = s.ffn(sel[None], None if tokens is None else tokens[mask][None])[0].to(f.dtype)
        else:
            f = s.ffn(h2)
        delta = sc[..., None] * (a + f)
        return torch.where(mask[..., None], x + delta.to(x.dtype), x)


def _ce_sum(h, W, t):
    return F.cross_entropy((h @ W.t()).float(), t, reduction='sum')


class GPT(nn.Module):
    def __init__(s, c: ModelCfg):
        super().__init__()
        if c.moe.router == 'hash' and c.ffn == 'moe':
            if c.moe.hash_vocab == 0:                     # the default: one table row per token id of THIS model's vocabulary
                c = replace(c, moe=replace(c.moe, hash_vocab=c.vocab))
            elif c.vocab > c.moe.hash_vocab:
                raise ValueError(f'vocab {c.vocab} exceeds moe.hash_vocab {c.moe.hash_vocab}')
        s.cfg = c
        if not 0 <= c.mod_capacity <= 1 or c.mod_every < 1 or c.mod_eval not in EVAL_MODES:
            raise ValueError(f'mod_capacity must be in [0, 1], mod_every >= 1 and mod_eval one of {EVAL_MODES}; got '
                             f'{c.mod_capacity}, {c.mod_every}, {c.mod_eval!r}')
        if c.mtp_depth < 0:
            raise ValueError(f'mtp_depth must be >= 0, got {c.mtp_depth}')
        s.wte = nn.Embedding(c.vocab, c.width)
        s.rotary = Rotary(c.width // c.n_head, c.rope_base)
        s.blocks = nn.ModuleList(Block(c, s.rotary, i) for i in range(c.n_layer))
        s.ln_f = nn.RMSNorm(c.width)
        if any(isinstance(b.ffn, MoE) for b in s.mods()) and c.moe.router in ('expert_choice', 'relu'):
            raise ValueError(f"Mixture-of-Depths does not combine with router={c.moe.router!r} in a MoD block: expert choice "
                             "picks tokens per expert over the whole batch (a second non-causal selection on top of the "
                             "top-k one) and ReMoE's ReLU gates have no fixed top-k; use a token-choice router")
        for n, m in s.named_modules():
            if isinstance(m, (nn.Linear, nn.Embedding)) and '.mod.' not in n:     # MoD routing initialises itself
                nn.init.normal_(m.weight, std=0.02)
        if c.moe.router == 'relu' and s.moes():
            for m in s.moes():
                m.layer_scale = 1.0 / len(s.moes())            # ReMoE's 1/L in L_reg
        for b in s.blocks:
            nn.init.normal_(b.proj.weight, std=0.02 / math.sqrt(2 * c.n_layer))
            if isinstance(b.ffn, SwiGLU):
                nn.init.normal_(b.ffn.down.weight, std=0.02 / math.sqrt(2 * c.n_layer))
            elif b.ffn.shared is not None:
                nn.init.normal_(b.ffn.shared.down.weight, std=0.02 / math.sqrt(2 * c.n_layer))
        # built last, so the trunk's initialisation is bit-identical with and without heads for the same seed
        s.mtp = nn.ModuleList(MTPHead(c, s.rotary) for _ in range(c.mtp_depth)) if c.mtp_depth else None
        if s.mtp is not None:
            for m in s.mtp.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, std=0.02)
            for h in s.mtp:
                nn.init.normal_(h.block.proj.weight, std=0.02 / math.sqrt(2 * c.n_layer))
                nn.init.normal_(h.block.ffn.down.weight, std=0.02 / math.sqrt(2 * c.n_layer))

    # ------------------------------------------------------------------ MoE plumbing
    def moes(s):
        return [b.ffn for b in s.blocks if isinstance(b.ffn, MoE)]

    def aux_loss(s):
        ms = s.moes()
        out = sum(m.aux for m in ms) if ms else torch.zeros(())
        mods = s.mods()
        return out + sum(b.mod.aux for b in mods) if mods else out        # + the predictors' BCE (no gradient to the model)

    def update_bias(s):
        ms = s.moes()
        if ms and s.cfg.moe.router == 'relu' and not ms[0].bias_frozen:     # a router freeze (bias too) holds lambda as well
            s._relu_controller(ms)
        for m in ms:
            m.update_bias()

    @torch.no_grad()
    def _relu_controller(s, ms):
        """ReMoE Eq. 7-8: one lambda for the whole network, steered by the sparsity averaged over all ReLU layers and tokens
        since the last update.  Must run before ``MoE.update_bias`` clears the accumulators.  No host sync."""
        c = s.cfg.moe
        act, tok = sum(m.relu_act for m in ms), sum(m.relu_tok for m in ms)
        sparsity = 1.0 - act / (tok * c.n_experts).clamp_min(1.0)
        new = relu_lambda_update(ms[0].relu_lambda, sparsity, tok, 1.0 - c.top_k / c.n_experts, c.relu_alpha)
        for m in ms:
            m.relu_lambda.copy_(new)

    def set_prob_tau(s, tau):
        for m in s.moes():
            m.prob_tau = tau

    # ------------------------------------------------------------------ Mixture-of-Depths plumbing
    def mods(s):
        return [b for b in s.blocks if b.mod is not None]

    def set_mod_eval(s, mode):
        if mode not in EVAL_MODES:
            raise ValueError(f'mod eval mode must be one of {EVAL_MODES}, got {mode!r}')
        for b in s.mods():
            b.mod.eval_mode = mode

    def mod_stats(s, reset=True, eval_only=False):
        return [b.mod.read_stats(reset, eval_only) for b in s.mods()]

    # ------------------------------------------------------------------ counting
    def counts(s):
        """Total and active parameters, the Qwen3-30B-A3B accounting at this model's scale."""
        c = s.cfg
        emb = s.wte.weight.numel()
        attn = sum(b.qkv.weight.numel() + b.proj.weight.numel() for b in s.blocks)
        norms = sum(p.numel() for n, p in s.named_parameters() if 'ln' in n and not n.startswith('mtp.'))
        ffn_total = ffn_active = router = 0
        for b in s.blocks:
            if isinstance(b.ffn, MoE):
                n = b.ffn.n_params()
                ffn_total += n['experts'] + n['shared']
                ffn_active += n['expert'] * b.ffn.c.top_k + n['shared']
                router += n['router']
            else:
                p = sum(q.numel() for q in b.ffn.parameters())
                ffn_total += p
                ffn_active += p
        total = emb + attn + norms + ffn_total + router
        active = emb + attn + norms + ffn_active + router
        mods = s.mods()
        mod_params = sum(p.numel() for b in mods for p in b.mod.parameters())
        total, active = total + mod_params, active + mod_params
        flops = 6 * (active - norms) + 12 * c.n_layer * c.width * 1024
        if mods:
            # a MoD block runs its attention and FFN weights on a fraction f of the tokens, and its attention scores over
            # f * 1024 keys for those f * 1024 queries; the router and predictor (in `active`) run on every token
            f = mod_k(1024, c.mod_capacity) / 1024
            for b in mods:
                w = b.qkv.weight.numel() + b.proj.weight.numel()
                if isinstance(b.ffn, MoE):
                    n = b.ffn.n_params()
                    w += n['expert'] * b.ffn.c.top_k + n['shared'] + n['router']
                else:
                    w += sum(q.numel() for q in b.ffn.parameters())
                flops -= 6 * (1 - f) * w + 12 * c.width * 1024 * (1 - f * f)
        out = {'embedding': emb, 'attention': attn, 'norms': norms, 'router': router,
               'ffn_total': ffn_total, 'ffn_active': ffn_active,
               'total': total, 'active': active,
               'non_embedding_total': total - emb, 'non_embedding_active': active - emb,
               # training FLOPs per token: 6 x (active weights that do a matmul, LM head included) + attention scores
               'flops_per_token': flops}
        if mods:
            out['mod'] = mod_params
        if s.mtp is not None:
            mp = sum(p.numel() for n, p in s.named_parameters() if n.startswith('mtp.'))
            mg = sum(p.numel() for n, p in s.named_parameters() if n.startswith('mtp.') and p.dim() == 1)   # RMSNorm gains
            # per head: its matmul weights + the tied output matrix (width x vocab) + attention scores, at 6 FLOPs per weight
            # (+ 2 FLOPs per logits weight when the head's loss is chunked: the checkpointed slices recompute their logits in backward)
            hflops = 6 * ((mp - mg) // len(s.mtp) + c.width * c.vocab) + 12 * c.width * 1024
            hflops += 2 * c.width * c.vocab if (c.mtp_ce_chunk or c.ce_chunk) else 0
            out['mtp'] = mp
            out['flops_per_token_train'] = flops + len(s.mtp) * hflops
        return out

    # ------------------------------------------------------------------ forward
    def hidden(s, idx):
        x = s.wte(idx)
        tok = idx if s.cfg.moe.router == 'hash' else None
        for b in s.blocks:
            x = b(x, tok) if tok is not None else b(x)
        return s.ln_f(x)

    def forward(s, idx, targets=None):
        h = s.hidden(idx)
        if targets is None:
            return h @ s.wte.weight.t()
        return s._lm_loss(h, targets)

    def _lm_loss(s, h, targets, chunk=None):
        W = s.wte.weight
        chunk = s.cfg.ce_chunk if chunk is None else chunk
        if chunk:
            hf, tf = h.reshape(-1, h.size(-1)), targets.reshape(-1)
            n, ch, tot = tf.numel(), chunk, 0.0
            for i in range(0, n, ch):
                tot = tot + checkpoint(_ce_sum, hf[i:i + ch], W, tf[i:i + ch], use_reentrant=False)
            return tot / n
        logits = h @ W.t()
        return F.cross_entropy((logits if logits.dtype == torch.float64 else logits.float()).view(-1, logits.size(-1)), targets.reshape(-1))

    def forward_mtp(s, idx, targets):
        """Training forward with the auxiliary heads: ``(main_loss, [mtp_loss_1 .. mtp_loss_D])`` from ONE trunk pass.
        ``main_loss`` is exactly ``forward(idx, targets)``; combine with ``mtp.combine``.  Not used for evaluation."""
        h = s.hidden(idx)
        main = s._lm_loss(h, targets)
        if s.mtp is None:
            return main, []
        T = targets.size(1)
        losses, prev = [], h
        for k, head in enumerate(s.mtp, 1):
            inp, tgt = mtp_shift(targets, k)
            prev = head(prev[:, :T - k], s.wte(inp))
            losses.append(s._lm_loss(prev, tgt, s.cfg.mtp_ce_chunk or s.cfg.ce_chunk))
        return main, losses

    @torch.no_grad()
    def generate(s, idx, n_new, temperature=0.8, top_k=40):
        for _ in range(n_new):
            logits = s(idx[:, -1024:])[:, -1].float() / temperature
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = -float('inf')
            idx = torch.cat([idx, torch.multinomial(F.softmax(logits, -1), 1)], 1)
        return idx
