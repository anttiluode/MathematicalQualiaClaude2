"""The batched row-by-row J-lens must equal a brute-force Jacobian."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mq.jlens import compute_jlens  # noqa: E402
from mq.model_io import parts, out_tensor  # noqa: E402
from tiny_qwen import ToyTok, tiny_model  # noqa: E402


def brute_jlens(model, ids, layer, skip):
    """J_l = mean_{p>=skip} sum_{p'} d h_{L,p'} / d h_{l,p} by full autograd.jacobian,
    with h_l injected through a forward hook."""
    base, layers, emb, _, _ = parts(model)
    with torch.no_grad():
        e = emb(torch.tensor([ids]))
        hs = []
        hk = [lay.register_forward_hook(lambda m, i, o: hs.append(out_tensor(o))) for lay in layers]
        base(inputs_embeds=e, use_cache=False)
        for h in hk:
            h.remove()
    h_l0 = e[0] if layer == 0 else hs[layer - 1][0]

    def f(h_l):
        out = {}

        def inject(m, i, o):
            return (h_l[None],) + tuple(o[1:]) if isinstance(o, tuple) else h_l[None]

        def grab(m, i, o):
            out["hL"] = out_tensor(o)[0]
        hooks = [layers[-1].register_forward_hook(grab)]
        if layer > 0:
            hooks.append(layers[layer - 1].register_forward_hook(inject))
            base(inputs_embeds=e, use_cache=False)
        else:
            base(inputs_embeds=h_l[None], use_cache=False)
        for h in hooks:
            h.remove()
        return out["hL"]

    Jfull = torch.autograd.functional.jacobian(f, h_l0)  # (T, d, T, d)
    T = len(ids)
    return Jfull.sum(0)[:, skip:, :].mean(1)  # (d_out, d_in)


def test_jlens_matches_brute_force():
    tok = ToyTok()
    model = tiny_model(len(tok), hidden=24, layers=5)
    ids = tok.encode("the dog ran to the river and drank cold water")
    J = compute_jlens(model, [ids], rows=7, skip=2, log=lambda *a: None)
    for layer in (0, 2, 4):
        Jb = brute_jlens(model, ids, layer, 2)
        err = (J[layer] - Jb).abs().max() / Jb.abs().max()
        assert err < 1e-4, (layer, float(err))


if __name__ == "__main__":
    test_jlens_matches_brute_force()
    print("ok test_jlens_matches_brute_force")
