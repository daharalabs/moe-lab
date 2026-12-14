"""ReMoE (2412.14711): ReLU routing.  Gates are ReLU(router logits); an adaptive-coefficient L1 term (load-balancing refined)
steers the achieved sparsity to 1 - top_k/n_experts, so the average number of active experts per token matches the top-8
arms while the count varies per token.  Same recipe as the ``_bal`` arms (64 x 128, k = 8 as the sparsity target, AdamW
2e-3, 30M tokens), no balancing loss or bias (the regulariser does the balancing).  Compare with bal-bias(-s1) (sigmoid +
bias update) and bal-aux-1e-3(-s1) (softmax + Switch aux); see docs/learn/soft-moe-and-remoe.md for the plan and cost.
trace=False: the expert-choice trace stores [tokens, k] indices, which a variable expert count cannot fill.
recompute + ce_chunk (as the k=32 growth arm, a precaution not yet measured for this arm): at initialisation about half the
gates are open, i.e. about 4x the (token, expert) rows of a top-8 layer, so the expert activations are rebuilt in backward
and the LM head is chunked to keep peak memory of the dense early phase inside 80 GB."""
from ..experiments import _bal


def runs():
    h = dict(router='relu', balance='none', seq_aux=0.0, trace=False, recompute=True, ce_chunk=4096)
    return {'rt-relu': _bal('rt-relu', **h), 'rt-relu-s1': _bal('rt-relu-s1', **h, seed=1)}


def waves():
    return {'relu': ['rt-relu', 'rt-relu-s1']}
