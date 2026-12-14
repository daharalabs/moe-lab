"""Shared test helpers."""
import torch


def assert_causal(layer_or_model, x, t, atol=1e-9, seed=0):
    """Outputs at positions <= t must not change when inputs at positions > t are perturbed (eval mode).

    x is [B, T, ...]: float features or integer token ids.  Works for any callable mapping x -> [B, T, ...]."""
    if hasattr(layer_or_model, 'eval'):
        layer_or_model.eval()
    g = torch.Generator().manual_seed(seed)
    x2 = x.clone()
    tail = x[:, t + 1:]
    if x.is_floating_point():
        x2[:, t + 1:] = tail + 1 + torch.randn(tail.shape, generator=g, dtype=x.dtype)
    else:
        lo, hi = int(x.min()), int(x.max())
        span = max(hi - lo + 1, 2)                    # constant inputs still get a different value
        x2[:, t + 1:] = lo + (tail - lo + 1 + torch.randint(0, span - 1, tail.shape, generator=g)) % span
    assert not torch.equal(x, x2) and torch.equal(x[:, :t + 1], x2[:, :t + 1]), 'perturbation must change only the future'
    with torch.no_grad():
        a, b = layer_or_model(x), layer_or_model(x2)
    torch.testing.assert_close(a[:, :t + 1], b[:, :t + 1], atol=atol, rtol=0, msg='causality violated: output at a position <= t depends on the future')
