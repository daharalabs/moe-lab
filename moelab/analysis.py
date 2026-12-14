"""Looking inside trained experts (OLMoE, DeepSeek-V3) — every function reads a saved checkpoint and held-out text.

    run('model:up-drop')        specialisation, co-routing, pruning, super experts, top-k at inference, similarity
    run('wins:up-drop')         per-token loss of the MoE against dense-cont: where the extra parameters pay
    run('ep:up-drop')           expert parallelism simulated with the model's real routing on 8 virtual GPUs
    run('settle')               how fast routing settles (OLMoE: 60% after 1% of training), from the traces

Token classes come from the GPT-2 token strings; topics come from a small keyword lexicon applied per document
(FineWeb-Edu carries no subject labels).  Specialisation is measured as mutual information between the class (or
topic) of a token and the expert it is sent to, normalised by the class entropy, so "token type vs subject" is one
number per layer on the same scale.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from . import store
from .data import Windows, data_dir
from .metrics import greedy_placement
from .train import autocast, device, load_ckpt

N_SEQ = 192            # 196,608 held-out tokens for routing statistics
EVAL_SEQ = 256         # 262,144 tokens for every loss in the pruning / ablation studies

CLASSES = ['punctuation', 'digit', 'newline', 'function word', 'Capitalised', 'word start', 'word piece', 'other']
FUNCTION = set('the a an of to in and or for on at by with from as is are was were be been that this these those it its '
               'not but if then than so which who whom whose what when where why how all any each both can could will '
               'would should may might must do does did has have had'.split())
TOPICS = {
    'math': 'equation theorem algebra fraction integer polynomial geometry triangle calculus derivative integral '
            'multiply divide sum probability variable proof graph angle',
    'biology': 'cell cells protein proteins dna gene genes species organism enzyme tissue bacteria evolution plant '
               'plants animal membrane chromosome',
    'history': 'war century empire king queen revolution ancient army colonial dynasty treaty medieval battle '
               'kingdom emperor president',
    'health': 'patients patient disease symptoms treatment doctor clinical diagnosis medication therapy infection '
              'health hospital cancer diabetes',
    'computing': 'software computer data code program algorithm internet network digital programming user '
                 'database server online technology',
    'physics/chemistry': 'energy atoms atom electron molecules molecule chemical reaction force mass velocity '
                         'temperature pressure physics chemistry particles',
}


# ------------------------------------------------------------------ token classes and topics
def token_classes():
    import tiktoken
    enc = tiktoken.get_encoding('gpt2')
    cls = np.zeros(50304, dtype=np.int8)
    for t in range(50257):
        s = enc.decode([t])
        st = s.strip()
        if '\n' in s:
            c = 2
        elif st and all(not ch.isalnum() for ch in st):
            c = 0
        elif st and any(ch.isdigit() for ch in st) and not any(ch.isalpha() for ch in st):
            c = 1
        elif s.startswith(' ') and st.lower() in FUNCTION:
            c = 3
        elif s.startswith(' ') and st[:1].isupper():
            c = 4
        elif s.startswith(' ') and st[:1].isalpha():
            c = 5
        elif st[:1].isalpha():
            c = 6
        else:
            c = 7
        cls[t] = c
    cls[50256:] = 7
    return cls


def doc_topics(x, eot=50256):
    """Topic per token: the document it belongs to (split by <|endoftext|>) is tagged by keyword counts."""
    import tiktoken
    enc = tiktoken.get_encoding('gpt2')
    names = list(TOPICS)
    lex = {n: set(TOPICS[n].split()) for n in names}
    out = np.full(x.shape, -1, dtype=np.int8)
    for b in range(x.shape[0]):
        row = x[b]
        cuts = [0] + [i + 1 for i in np.nonzero(row == eot)[0]] + [len(row)]
        for s, e in zip(cuts[:-1], cuts[1:]):
            if e - s < 64:
                continue
            words = re.findall(r'[a-z]+', enc.decode(row[s:e].tolist()).lower())
            cnt = Counter(w for w in words if any(w in lex[n] for n in names))
            score = [sum(cnt[w] for w in lex[n]) for n in names]
            if max(score) >= 4 and max(score) >= 2 * sorted(score)[-2]:
                out[b, s:e] = int(np.argmax(score))
    return out, names


def mutual_info(labels, experts, n_lab, E):
    """I(label; expert) / H(label), with each of a token's k experts counted as one (label, expert) pair."""
    k = experts.shape[1]
    lab = np.repeat(labels, k)
    ex = experts.reshape(-1)
    keep = lab >= 0
    lab, ex = lab[keep], ex[keep]
    J = np.zeros((n_lab, E))
    np.add.at(J, (lab, ex), 1)
    J /= J.sum()
    pl, pe = J.sum(1, keepdims=True), J.sum(0, keepdims=True)
    nz = J > 0
    mi = float((J[nz] * np.log(J[nz] / (pl @ pe)[nz])).sum())
    hl = float(-(pl[pl > 0] * np.log(pl[pl > 0])).sum())
    return mi / max(hl, 1e-12), J


# ------------------------------------------------------------------ routing capture
@torch.no_grad()
def capture(model, x, dev, batch=16):
    moes = model.moes()
    for m in moes:
        m.capture = []
    model.eval()
    for i in range(0, len(x), batch):
        with autocast(dev):
            model.hidden(torch.from_numpy(x[i:i + batch]).to(dev))
    idx = np.stack([np.concatenate([c[0].numpy() for c in m.capture]) for m in moes])       # [L, N, k]
    w = np.stack([np.concatenate([c[1].numpy() for c in m.capture]) for m in moes])
    for m in moes:
        m.capture = None
        m.read_stats(reset=True)
    return idx.astype(np.int16), w


@torch.no_grad()
def val_loss(model, xs, ys, dev, batch=16):
    model.eval()
    tot = 0.0
    for i in range(0, len(xs), batch):
        x, y = xs[i:i + batch], ys[i:i + batch]
        with autocast(dev):
            tot += model(x, y).item() * len(x)
    for m in model.moes():
        m.read_stats(reset=True)
    return tot / len(xs)


def _held_out(n, T=1024):
    val = Windows(data_dir() / 'val.bin', T, seed=99)
    x, y = val.get(0, n, torch.device('cpu'))
    return x, y


# ------------------------------------------------------------------ the per-model study
@torch.no_grad()
def model_study(name):
    dev = device()
    model, c = load_ckpt(name, dev)
    moes = model.moes()
    L, E, k = len(moes), moes[0].c.n_experts, moes[0].c.top_k
    T = c['seq']
    x, y = _held_out(max(N_SEQ, EVAL_SEQ), T)
    xr = x[:N_SEQ].numpy()
    idx, w = capture(model, xr, dev)
    flat_tok = xr.reshape(-1)
    cls = token_classes()[flat_tok]
    topic, topic_names = doc_topics(xr)
    topic = topic.reshape(-1)
    out = {'name': name, 'L': L, 'E': E, 'k': k, 'classes': CLASSES, 'topics': topic_names,
           'class_share': np.bincount(cls, minlength=len(CLASSES)).tolist(),
           'topic_share': np.bincount(topic[topic >= 0], minlength=len(topic_names)).tolist()}

    # specialisation: token type vs subject, per layer
    out['mi_class'], out['mi_topic'], out['class_expert'], out['topic_expert'] = [], [], [], []
    for l in range(L):
        mc, J = mutual_info(cls, idx[l], len(CLASSES), E)
        mt, Jt = mutual_info(topic, idx[l], len(topic_names), E)
        out['mi_class'].append(mc); out['mi_topic'].append(mt)
        # P(expert | class), so each row shows where one kind of token goes
        out['class_expert'].append((J / J.sum(1, keepdims=True).clip(1e-12)).round(5).tolist())
        out['topic_expert'].append((Jt / Jt.sum(1, keepdims=True).clip(1e-12)).round(5).tolist())
    # shuffled-label control: how much MI the same marginals give by chance
    rng = np.random.default_rng(0)
    out['mi_class_shuffled'] = [mutual_info(rng.permutation(cls), idx[l], len(CLASSES), E)[0] for l in range(L)]

    # consecutive tokens: does token t+1 reuse token t's experts? (Mixtral: 24-28% vs 12.5% for the first choice)
    first = idx[:, :, 0].reshape(L, -1, T)
    sets = idx.reshape(L, -1, T, k)
    out['first_repeat'] = [float((first[l, :, 1:] == first[l, :, :-1]).mean()) for l in range(L)]
    ov = []
    for l in range(L):
        a, b = sets[l, :, 1:, :, None], sets[l, :, :-1, None, :]
        ov.append(float((a == b).any(-1).mean()))
    out['overlap'] = ov
    out['chance_first'], out['chance_overlap'] = 1 / E, k / E

    # loads and expert-expert similarity in the middle layer (for the site)
    out['load'] = [np.bincount(idx[l].reshape(-1), minlength=E).tolist() for l in range(L)]
    mid = moes[L // 2]
    Wn = F.normalize(torch.cat([mid.w_gu.flatten(1), mid.w_d.flatten(1)], 1).float(), dim=1)
    out['similarity_mid'] = (Wn @ Wn.t()).cpu().numpy().round(3).tolist()
    out['family'] = [m.family.tolist() for m in moes]

    # where tokens of one example sentence go (the token explorer on the site)
    out['example_tokens'] = flat_tok[:256].tolist()
    out['example_idx'] = idx[:, :256, :].tolist()
    out['example_w'] = w[:, :256, :].round(3).tolist()

    # ---------------------------------------------------------- interventions on held-out loss
    xe, ye = x[:EVAL_SEQ].to(dev), y[:EVAL_SEQ].to(dev)
    base = val_loss(model, xe, ye, dev)
    out['base_loss'] = base

    # REAP-style score: router weight x expert output norm, averaged over the tokens an expert receives; and
    # the largest activation each expert ever produces (Super Experts)
    for m in moes:
        m.track = {'reap': torch.zeros(E, device=dev), 'n': torch.zeros(E, device=dev), 'maxabs': torch.zeros(E, device=dev)}
    val_loss(model, xe[:64], ye[:64], dev)
    reap = np.stack([(m.track['reap'] / m.track['n'].clamp_min(1)).cpu().numpy() for m in moes])
    freq = np.stack([m.track['n'].cpu().numpy() for m in moes])
    maxabs = np.stack([m.track['maxabs'].cpu().numpy() for m in moes])
    for m in moes:
        m.track = None
    out['reap'], out['freq'], out['maxabs'] = reap.tolist(), freq.tolist(), maxabs.tolist()

    def masked(keep):
        for l, m in enumerate(moes):
            m.keep = torch.from_numpy(keep[l]).to(dev)
        v = val_loss(model, xe, ye, dev)
        for m in moes:
            m.keep = None
        return v

    fracs = [0.0, 0.25, 0.5, 0.625, 0.75, 0.875]
    prune = {'fracs': fracs}
    for crit, score in (('frequency', freq), ('reap', reap), ('random', rng.random(freq.shape))):
        vals = []
        for f in fracs:
            n_drop = min(int(round(f * E)), E - k)
            keep = np.ones((L, E), dtype=bool)
            for l in range(L):
                keep[l, np.argsort(score[l])[:n_drop]] = False
            vals.append(masked(keep) if n_drop else base)
        prune[crit] = vals
    out['prune'] = prune

    # super experts: remove the 3 experts with the largest activations in the whole model, against 3 random ones
    flat = np.argsort(maxabs.reshape(-1))[::-1][:3]
    keep = np.ones((L, E), dtype=bool)
    keep.reshape(-1)[flat] = False
    sup = masked(keep)
    rnd = []
    for s in range(5):
        keep = np.ones((L, E), dtype=bool)
        keep.reshape(-1)[np.random.default_rng(100 + s).choice(L * E, 3, replace=False)] = False
        rnd.append(masked(keep))
    out['super'] = {'experts': [[int(i // E), int(i % E)] for i in flat], 'maxabs': [float(maxabs.reshape(-1)[i]) for i in flat],
                    'loss_removed': sup, 'loss_random': rnd, 'base': base}

    # top-k at inference (the router keeps the scale it was trained with)
    ks = sorted({1, 2, 4, max(1, k // 2), k, min(E, 2 * k), min(E, 3 * k)})
    tk = []
    for kk in ks:
        for m in moes:
            m.c.top_k = kk
        tk.append(val_loss(model, xe, ye, dev))
    for m in moes:
        m.c.top_k = k
    out['topk_infer'] = {'k': ks, 'loss': tk}
    return store.save(f'ana_model_{name}', out)


# ------------------------------------------------------------------ where does the MoE win?
@torch.no_grad()
def wins(name, dense='dense-cont'):
    dev = device()
    T = load_ckpt(name, torch.device('cpu'))[1]['seq']
    x, y = _held_out(128, T)
    losses = {}
    for n in (name, dense):
        model, _ = load_ckpt(n, dev)
        model.eval()
        per = []
        for i in range(0, len(x), 8):
            with autocast(dev):
                lg = model(x[i:i + 8].to(dev))
            per.append(F.cross_entropy(lg.float().flatten(0, 1), y[i:i + 8].to(dev).flatten(), reduction='none').cpu())
        losses[n] = torch.cat(per).numpy()
        del model
    d = losses[name] - losses[dense]            # negative = the MoE is better on this token
    tgt = y.numpy().reshape(-1)
    cls = token_classes()[tgt]
    freq = np.bincount(np.fromfile(data_dir() / 'train.bin', dtype=np.uint16)[:20_000_000], minlength=50304)
    fb = np.digitize(freq[tgt], [10, 100, 1_000, 10_000, 100_000])
    pos = np.tile(np.arange(T), len(x))
    out = {'moe': name, 'dense': dense, 'mean_delta': float(d.mean()),
           'by_class': {CLASSES[c]: [float(d[cls == c].mean()), int((cls == c).sum())] for c in range(len(CLASSES))},
           'by_freq': {lab: [float(d[fb == i].mean()), int((fb == i).sum())] for i, lab in
                       enumerate(['<10', '10-100', '100-1k', '1k-10k', '10k-100k', '>100k'])},
           'by_pos': [float(d[(pos >= a) & (pos < a + T // 8)].mean()) for a in range(0, T, T // 8)],
           'frac_better': float((d < 0).mean()),
           'hist': np.histogram(d.clip(-3, 3), bins=60, range=(-3, 3))[0].tolist()}
    return store.save(f'ana_wins_{name}', out)


# ------------------------------------------------------------------ expert parallelism, simulated
def ep_sim(name, gpus=8):
    """The model's real routing, placed on 8 virtual GPUs the way Qwen3 is placed on one node."""
    dev = device()
    model, c = load_ckpt(name, dev)
    moes = model.moes()
    L, E, k = len(moes), moes[0].c.n_experts, moes[0].c.top_k
    x, _ = _held_out(128, c['seq'])
    idx, _ = capture(model, x.numpy(), dev)                          # [L, N, k]
    N = idx.shape[1]
    home = np.repeat(np.arange(gpus), N // gpus)                     # each GPU holds 1/8 of the tokens
    per = E // gpus

    def gpu_load(place):                                             # place[e] = GPU (or list of GPUs) holding e
        loads, stay, spans = [], [], []
        for l in range(L):
            g = place[l][idx[l]]                                     # [N, k]
            loads.append(np.bincount(g.reshape(-1), minlength=gpus))
            stay.append(float((g == home[:, None]).mean()))
            spans.append(np.bincount([len(set(r)) for r in g[:4096]], minlength=gpus + 1).tolist())
        loads = np.array(loads)
        mv = (loads.max(1) - loads.mean(1)) / loads.mean(1)
        return {'gpu_load': loads.tolist(), 'maxvio': mv.tolist(), 'stay_home': stay, 'gpus_per_token': spans}

    contiguous = np.array([[e // per for e in range(E)] for _ in range(L)])
    greedy = np.array([greedy_placement(np.bincount(idx[l].reshape(-1), minlength=E), gpus)    # EPLB-style: heaviest expert
                       for l in range(L)])                                                     # to the lightest GPU
    from .theory import all_to_all_bytes
    d = model.cfg.width
    bytes_seq = all_to_all_bytes(c['seq'], k, d, gpus, L)
    counts = model.counts()
    out = {'name': name, 'gpus': gpus, 'experts_per_gpu': per, 'place_balanced': greedy.tolist(), 'contiguous': gpu_load(contiguous),
           'balanced': gpu_load(greedy), 'expert_load': [np.bincount(idx[l].reshape(-1), minlength=E).tolist() for l in range(L)],
           'bytes_per_seq': bytes_seq, 'flops_per_seq': counts['flops_per_token'] * c['seq'],
           'tokens_per_expert_8x1seq': 8 * c['seq'] * k / E}
    return store.save(f'ana_ep_{name}', out)


# ------------------------------------------------------------------ routing settles early
def settle(names=('up-drop', 'up-slice', 'up-partition', 'moe-scratch', 'bal-bias-seq', 'bal-aux', 'grow-drop',
                  'grow-clone-prob')):
    out = {}
    for n in names:
        p = store.traces_dir() / f'{n}.npz'
        if not p.exists():
            continue
        z = np.load(p)
        tok, idx = z['tokens'], z['idx'].astype(np.int16)            # [S, L, N, k]
        S_, L, N, k = idx.shape
        E = int(idx.max()) + 1
        final = idx[-1]
        agree = []
        for s in range(S_):
            a = idx[s][..., :, None] == final[..., None, :]
            agree.append(float(a.any(-1).mean()))
        chance = k / E
        out[n] = {'tokens': tok.tolist(), 'agree': agree, 'chance': chance,
                  'settled': [(a - chance) / (1 - chance) for a in agree]}
    return store.save('ana_settle', out)


def scope(names=('bal-aux-seq', 'bal-aux-g4', 'bal-aux', 'bal-bias-seq', 'bal-none', 'bal-aux-1e-3')):
    """Expert-use entropy inside one sequence, per layer, at the end of training (1 = every expert equally)."""
    out = {}
    for n in names:
        p = store.traces_dir() / f'{n}.npz'
        if not p.exists():
            continue
        idx = np.load(p)['idx'][-1].astype(int)
        L, N, k = idx.shape
        E, T = 64, 1024
        h = []
        for l in range(L):
            hs = []
            for s0 in range(0, N, T):
                c = np.bincount(idx[l, s0:s0 + T].reshape(-1), minlength=E) / (T * k)
                c = c[c > 0]
                hs.append(float(-(c * np.log(c)).sum() / np.log(E)))
            h.append(float(np.mean(hs)))
        out[n] = h
    return store.save('ana_scope', out)


def families(names=('grow-clone', 'grow-clone-prob', 'grow-drop', 'grow-drop-prob', 'grow-noise', 'grow-clone-nobal',
                    'grow-clone-prob-nobal', 'grow-clone-k32'), m=4):
    """After growing E -> m*E experts: how many distinct families (parents) a token's k experts come from, over time."""
    out = {}
    for n in names:
        p = store.traces_dir() / f'{n}.npz'
        if not p.exists():
            continue
        z = np.load(p)
        fpt = []
        for s in range(len(z['tokens'])):
            fam = z['idx'][s].astype(int) // m
            f = fam.reshape(-1, fam.shape[-1])[:20000]
            fpt.append(float(np.mean([len(set(r)) for r in f])))
        out[n] = {'tokens': z['tokens'].tolist(), 'families_per_token': fpt}
    return store.save('ana_families', out)


def run(what):
    if what == 'families':
        return families()
    if what == 'settle':
        return settle()
    if what == 'scope':
        return scope()
    kind, name = what.split(':', 1)
    return {'model': model_study, 'wins': wins, 'ep': ep_sim}[kind](name)
