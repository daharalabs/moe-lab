"""Monitored reference and forced-uniform control (issue #23, item 13).

``mon-ref`` is the ``bal-bias-seq`` recipe (the DeepSeek-V3 aux-free bias plus the 1e-4 sequence loss, 30M tokens) with
``monitor=True``: it logs the extra metrics of ``moelab/monitoring.py`` next to the usual ones and runs the eval-time probes
(fp32-versus-bf16 router flips, actual versus forced-uniform routing).  ``mon-forced-even`` is the same run with
``force_even=True`` (random router logits, no balancer): the control that shows what every metric reads when routing is
uniform by construction.  Its loss is not a quality result.  Monitoring does not change training numerics, so the
validation loss of ``mon-ref`` should equal ``bal-bias-seq`` (same seed 0) up to GPU non-determinism; if a rerun is not
wanted, ``bal-bias-seq`` stays the loss reference.  Cost: 2 runs x about $0.34 (logged mean per 30M-token H100 run)."""
from moelab.experiments import _bal


def runs():
    return {'mon-ref': _bal('mon-ref', balance='bias', seq_aux=1e-4, monitor=True),
            'mon-forced-even': _bal('mon-forced-even', balance='none', seq_aux=0.0, force_even=True, monitor=True)}


def waves():
    return {'monitor': list(runs())}
