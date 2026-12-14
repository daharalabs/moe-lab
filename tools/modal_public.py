"""Inference-only study of a public MoE on one GPU (issue #30).  Weights are cached on their own volume.

    MODAL_PROFILE=<profile> modal run tools/modal_public.py --smoke          # 16 sequences, measures speed
    MODAL_PROFILE=<profile> modal run tools/modal_public.py                  # the full study, writes results/public/olmoe/

Another model: set MOELAB_HF_MODEL (Hugging Face id) and MOELAB_PUBLIC_TAG (result folder / file name, default ``olmoe``), e.g.
Qwen1.5-MoE-A2.7B and DeepSeek-V2-Lite (issue #75; the commands and the cost estimate are in that PR):

    MOELAB_HF_MODEL=Qwen/Qwen1.5-MoE-A2.7B MOELAB_PUBLIC_TAG=qwen15moe modal run tools/modal_public.py
    MOELAB_HF_MODEL=deepseek-ai/DeepSeek-V2-Lite MOELAB_PUBLIC_TAG=dsv2lite modal run tools/modal_public.py

The analysis stages live in ``moelab/public_study.py`` (also run on a tiny random checkpoint by ``tests/unit/test_public_study.py``).

Uses `modal run` only (nothing is deployed).  No Hugging Face token is needed or passed: the model and the text sample are
public.  Analyses: A router statistics, C expert-parallel simulation at 8 virtual GPUs, D expert pruning (REAP-style score vs
frequency vs random).  The text is a fixed prefix of the FineWeb-Edu `sample-10BT` stream, tokenised with the model's own
tokenizer (documents joined by the EOS id and cut into sequences of SEQ tokens); the first CALIB_SEQ sequences fit the
placements and the pruning scores, the next EVAL_SEQ sequences are the held-out sample every number is measured on.  An
optional `--gap-seq N` skips N sequences between the two slices (default 0: the slices are adjacent, as in the committed
OLMoE results).  Each stage is written to the volume as soon as it finishes (`/cache/results/<tag>.json`, fetch with
`modal volume get`), so a timeout loses only the stage that was running.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
GPU = os.environ.get('MOELAB_GPU', 'A100-80GB')
MODEL = os.environ.get('MOELAB_HF_MODEL', 'allenai/OLMoE-1B-7B-0924')
TAG = os.environ.get('MOELAB_PUBLIC_TAG', 'olmoe')            # results/public/<TAG>/<TAG>_study.json
RESULT_PREFIX = '' if TAG == 'olmoe' else f'{TAG}_'          # file name on the volume: full.json for OLMoE, <TAG>_full.json otherwise
BATCH = int(os.environ.get('MOELAB_BATCH', 8))                # sequences per forward pass
TIMEOUT = int(os.environ.get('MOELAB_TIMEOUT', 3600))         # seconds; each stage is saved to the volume as it finishes
SEQ, CALIB_SEQ, EVAL_SEQ = 2048, 64, 512            # 131,072 calibration tokens, 1,048,576 evaluation tokens
FRACS = (0.125, 0.25, 0.5)
RANDOM_SEEDS = (0, 1, 2)
DATASET, DATASET_CONFIG = 'HuggingFaceFW/fineweb-edu', 'sample-10BT'

image = (modal.Image.debian_slim(python_version='3.11')
         .pip_install('torch==2.8.0', 'transformers==5.27.0', 'datasets', 'numpy', 'accelerate')
         .add_local_dir(ROOT, '/root/repo', ignore=['.venv', '.git', 'data', 'checkpoints', 'results', 'logs', 'traces', 'docs',
                                                     'figures', 'papers', 'notebooks', 'references', '**/__pycache__']))
# The container re-imports this module, so every setting read from the environment above must be passed on explicitly (without
# this the container would fall back to the defaults, e.g. OLMoE, whatever was asked locally).
REMOTE_ENV = {'HF_HOME': '/cache/hf', 'PYTHONPATH': '/root/repo', 'HF_HUB_DISABLE_TELEMETRY': '1', 'MOELAB_HF_MODEL': MODEL,
              'MOELAB_PUBLIC_TAG': TAG, 'MOELAB_BATCH': str(BATCH), 'MOELAB_TIMEOUT': str(TIMEOUT)}
app = modal.App('moe-lab-public', image=image)
cache = modal.Volume.from_name('moe-lab-hf-cache', create_if_missing=False)


def build_sample(tok, n_seq_total, seq):
    """Fixed prefix of the stream -> int32 array [n_seq_total, seq] and a description of exactly what was taken."""
    import numpy as np
    from datasets import load_dataset
    ds = load_dataset(DATASET, DATASET_CONFIG, split='train', streaming=True)
    eos = tok.eos_token_id
    need = n_seq_total * seq
    buf, docs = [], 0
    for row in ds:
        buf.extend(tok(row['text'], add_special_tokens=False)['input_ids'] + [eos])
        docs += 1
        if len(buf) >= need:
            break
    arr = np.array(buf[:need], dtype=np.int32).reshape(n_seq_total, seq)
    return arr, {'dataset': DATASET, 'config': DATASET_CONFIG, 'split': 'train', 'order': 'stream order from the first document',
                 'documents_read': docs, 'eos_id': int(eos), 'seq_len': seq, 'sequences': int(n_seq_total),
                 'sample_fingerprint_sha256': hashlib.sha256(arr.tobytes()).hexdigest()}


@app.function(gpu=GPU, timeout=TIMEOUT, volumes={'/cache': cache}, env=REMOTE_ENV)
def study(smoke: bool = False, gap_seq: int = 0):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from moelab import public_study

    t0 = time.time()
    n_calib, n_eval = (4, 16) if smoke else (CALIB_SEQ, EVAL_SEQ)
    tag = 'smoke' if smoke else 'full'
    stages = []

    def save(stage):
        """Write what exists so far; a later timeout then loses nothing already measured."""
        stages.append(stage)
        out['stages_done'] = list(stages)
        Path('/cache/results').mkdir(exist_ok=True)
        Path(f'/cache/results/{RESULT_PREFIX}{tag}.json').write_text(json.dumps(json.loads(json.dumps(out))))
        cache.commit()

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, experts_implementation='eager').cuda().eval()
    cache.commit()
    gpu = torch.cuda.get_device_name(0)
    seqs_np, sample = build_sample(tok, n_calib + gap_seq + n_eval, SEQ)
    seqs = torch.from_numpy(seqs_np).long()
    calib, ev = seqs[:n_calib], seqs[n_calib + gap_seq:]
    sample.update({'gap_sequences': gap_seq, 'calibration_sequences': n_calib, 'evaluation_sequences': n_eval,
                   'calibration_tokens': int(calib.numel()),
                   'evaluation_tokens': int(ev.numel())})
    out = public_study.describe(model, MODEL, gpu, 'bfloat16', str(torch.__version__), transformers.__version__, smoke, sample)
    out['timing_s']['setup'] = time.time() - t0
    save('setup')

    public_study.run_stages(model, calib, ev, out, save, fracs=FRACS, seeds=RANDOM_SEEDS, batch=BATCH)
    out['timing_s']['total'] = time.time() - t0
    save('done')
    return json.loads(json.dumps(out))                 # plain JSON types only


@app.local_entrypoint()
def main(smoke: bool = False, gap_seq: int = 0):
    t = time.time()
    r = study.remote(smoke, gap_seq)
    d = ROOT / 'results' / 'public' / (f'{TAG}_smoke' if smoke else TAG)
    d.mkdir(parents=True, exist_ok=True)
    (d / ('smoke.json' if smoke else f'{TAG}_study.json')).write_text(json.dumps(r))
    print(json.dumps({k: r[k] for k in ('gpu', 'base', 'timing_s')}, indent=1), 'wall', round(time.time() - t, 1), file=sys.stderr)
