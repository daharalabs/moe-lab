"""The benchmark harness runs on CPU/gloo and writes the JSON schema that results/ep/ relies on."""
import os
import socket
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import ep_bench  # noqa: E402

pytestmark = pytest.mark.ep


def _free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def test_bench_schema_and_theory(tmp_path):
    job = dict(device='cpu', shapes=['tiny'], eps=[1, 2], routings=list(ep_bench.ROUTINGS), steps=2, warm=1,
               port=_free_port())
    res = ep_bench.launch(2, job, str(tmp_path / 'o.json'))
    assert res['correctness']['pass']
    assert len(res['runs']) == 3 + 3 * 2
    for r in res['runs']:
        for k in ep_bench.SCHEMA_RUN:
            assert k in r, k
        assert r['step_ms'] > 0 and r['tokens_per_s_per_gpu'] > 0
    even = [r for r in res['runs'] if r['ep'] == 2 and r['routing'] == 'even' and not r['overlap']][0]
    assert abs(even['rows_max_over_mean'] - 1.0) < 1e-6
    col = [r for r in res['runs'] if r['ep'] == 2 and r['routing'] == 'collapsed'][0]
    assert col['rows_max_over_mean'] > 1.5
    assert even['bytes_measured'] > 0 and even['bytes_theory'] > 0
