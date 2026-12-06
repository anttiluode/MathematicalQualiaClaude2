"""coherence.py's finite-difference lag responses must equal the exact Jacobian-vector
product d h_L[t+tau] / d h_l[t] . v, and the coherence factors must lie in [0, 1]."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from coherence import lag_responses, audit  # noqa: E402
from mq.model_io import parts, out_tensor  # noqa: E402
from tiny_qwen import ToyTok, tiny_model  # noqa: E402


def exact_k(model, ids, layer, t, H, v):
    _, layers, _, _, _ = parts(model)
    x = torch.tensor([ids[:t + H + 1]])
    hs = {}
    hk = layers[layer - 1].register_forward_hook(lambda m, i, o: hs.__setitem__("h", out_tensor(o)[0].detach().clone()))
    model.model(input_ids=x, use_cache=False)
    hk.remove()
    base = hs["h"]

    def f(ht):
        def inject(m, i, o):
            h = base.clone()
            h[t] = ht
            return (h[None],) + tuple(o[1:]) if isinstance(o, tuple) else h[None]
        out = {}
        h1 = layers[layer - 1].register_forward_hook(inject)
        h2 = layers[-1].register_forward_hook(lambda m, i, o: out.__setitem__("L", out_tensor(o)[0, t + 1:t + H + 1]))
        model.model(input_ids=x, use_cache=False)
        h1.remove()
        h2.remove()
        return out["L"]

    Jm = torch.autograd.functional.jacobian(f, base[t])        # (H, d, d)
    return torch.einsum("hij,j->hi", Jm, v)


def test_fd_matches_exact():
    tok = ToyTok()
    model = tiny_model(len(tok), hidden=48, layers=6)
    ids = tok.encode(" ".join(["dog water music king red run river bread star"] * 4))
    g = torch.Generator().manual_seed(0)
    v = torch.randn(3, 48, generator=g)
    v = v / v.norm(dim=1, keepdim=True)
    fd = lag_responses(model, ids, layer=2, t=5, H=8, dirs=v, eps_rel=1e-3)
    for b in range(3):
        ex = exact_k(model, ids, 2, 5, 8, v[b])
        rel = float((fd[b] - ex).norm() / ex.norm())
        assert rel < 2e-2, f"direction {b}: relative error {rel:.3g}"


def test_factors_in_range():
    tok = ToyTok()
    model = tiny_model(len(tok), hidden=48, layers=6)
    ctx = [tok.encode(" ".join(["dog water music king red run river bread star"] * 4))] * 2
    g = torch.Generator().manual_seed(1)
    v = torch.randn(5, 48, generator=g)
    v = v / v.norm(dim=1, keepdim=True)
    a, rt, rc = audit(model, None, v, ctx, layer=2, starts=[3, 9], H=6, batch=4, log=lambda *x: None)
    assert np.all(a > 0)
    assert np.all((rt >= 0) & (rt <= 1 + 1e-6)) and np.all((rc >= 0) & (rc <= 1 + 1e-6))


if __name__ == "__main__":
    test_fd_matches_exact()
    test_factors_in_range()
    print("test_coherence: all passed")
