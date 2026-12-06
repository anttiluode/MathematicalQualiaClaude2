"""The J-lens coordinate swap must (1) exchange the two lens readings exactly at alpha=1,
(2) leave everything orthogonal to the two lens vectors untouched, and (3) inside a
real forward pass, land on h_l (input to block l) with the readings exchanged."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from mq.swap import swap_op, apply_swap, patched  # noqa: E402
from mq.model_io import parts, out_tensor  # noqa: E402
from tiny_qwen import ToyTok, tiny_model  # noqa: E402


def test_exchange_and_orthogonal():
    g = torch.Generator().manual_seed(0)
    d = 32
    va, vb = torch.randn(d, generator=g), torch.randn(d, generator=g) * 3
    V, Ginv = swap_op(va, vb)
    h = torch.randn(5, 7, d, generator=g)
    h1 = apply_swap(h, V, Ginv, 1.0)
    z, z1 = h @ V, h1 @ V
    assert torch.allclose(z1, z.flip(-1), atol=1e-4), "readings not exchanged"
    # orthogonal complement untouched
    Q, _ = torch.linalg.qr(V)
    P = torch.eye(d) - Q @ Q.T
    assert torch.allclose(h1 @ P, h @ P, atol=1e-4), "orthogonal part changed"
    # alpha = 0 is the identity, alpha = 2 pushes past: z_A' = z_A + 2 (z_B - z_A)
    assert torch.allclose(apply_swap(h, V, Ginv, 0.0), h)
    z2 = apply_swap(h, V, Ginv, 2.0) @ V
    assert torch.allclose(z2[..., 0], z[..., 0] + 2 * (z[..., 1] - z[..., 0]), atol=1e-3)
    # minimal norm: the change lies in span{va, vb}
    assert torch.allclose((h1 - h) @ P, torch.zeros_like(h @ P), atol=1e-4)


def test_patch_lands_on_h_l():
    tok = ToyTok()
    model = tiny_model(len(tok), hidden=48, layers=6)
    _, layers, emb, _, _ = parts(model)
    ids = torch.tensor([tok.encode("dog water music king red run")])
    g = torch.Generator().manual_seed(1)
    va, vb = torch.randn(48, generator=g), torch.randn(48, generator=g)
    l = 3  # h_3 = output of block 2

    def grab_into(store):
        def f(m, i, o):
            store.append(out_tensor(o).detach().clone())
        return f

    clean = []
    hk = layers[l - 1].register_forward_hook(grab_into(clean))
    model(input_ids=ids, use_cache=False)
    hk.remove()

    seen = []
    V, Ginv = swap_op(va, vb)
    with patched(model, {l: (V, Ginv)}, 1.0):
        hk = layers[l - 1].register_forward_hook(grab_into(seen))  # runs after the patch hook
        out_p = model(input_ids=ids, use_cache=False).logits
        hk.remove()
    out_c = model(input_ids=ids, use_cache=False).logits
    zc = clean[0] @ V
    zs = seen[0] @ V
    assert torch.allclose(zs, zc.flip(-1), atol=1e-3), "patched h_l does not carry exchanged readings"
    assert not torch.allclose(out_p, out_c), "patch had no effect on the output"
    # hooks removed: clean again
    assert torch.allclose(model(input_ids=ids, use_cache=False).logits, out_c)


if __name__ == "__main__":
    test_exchange_and_orthogonal()
    test_patch_lands_on_h_l()
    print("test_swap: all passed")
