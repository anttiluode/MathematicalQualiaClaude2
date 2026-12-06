"""J-lens coordinate swaps (Gurnee et al. 2026, Sec. 3.3 / Fig. 4C / App. A.24.2).

At layer l, word t has J-lens vector v_t = u_t @ J_l, and the lens "reads" t from an
activation h as the lens logit z_t = v_t . h. A swap of A and B exchanges those two
readings with the smallest possible change to h:

    V = [v_A v_B]  (d x 2),   z = V^T h,   want V^T h' = (z_B, z_A)
    h' = h + alpha * V (V^T V)^{-1} (P z - z),   P = swap of the two entries

Everything orthogonal to span{v_A, v_B} is left untouched. alpha = 2 is Gurnee's
"double strength" swap. The swap is applied at every token position, over a band of
layers, with each layer using its own lens vectors.

h_l here is the residual stream INTO block l (h_0 = embeddings), the same convention
as mq.jlens, so patching h_l means editing the output of block l-1.
"""
import re
from contextlib import contextmanager

import torch

from .model_io import parts, out_tensor, replace_out


def swap_op(va, vb):
    """Precompute (V, Ginv) for one layer. va, vb: (d,) float32."""
    V = torch.stack([va, vb], 1)
    G = V.T @ V
    return V, torch.linalg.inv(G)


def apply_swap(h, V, Ginv, alpha=1.0):
    """h: (..., d). Returns h with the lens readings of the two words exchanged
    (alpha=1) or pushed past each other (alpha=2)."""
    hf = h.float()
    z = hf @ V                      # (..., 2)
    dz = z.flip(-1) - z
    return (hf + alpha * (dz @ Ginv) @ V.T).to(h.dtype)


@contextmanager
def patched(model, ops, alpha=1.0, stats=None):
    """ops: dict layer l (>= 1) -> (V, Ginv) on the model's device.
    Inside the context every forward pass has the swap applied at h_l, all positions.
    stats: optional list; each patched call appends mean ||h' - h|| / ||h|| (edit size)."""
    _, layers, _, _, _ = parts(model)
    hooks = []
    for l, (V, Ginv) in ops.items():
        if l < 1:
            continue

        def hook(m, i, o, V=V, Ginv=Ginv):
            h = out_tensor(o)
            h2 = apply_swap(h, V, Ginv, alpha)
            if stats is not None:
                stats.append(float(((h2.float() - h.float()).norm(dim=-1)
                                    / (h.float().norm(dim=-1) + 1e-6)).mean()))
            return replace_out(o, h2)
        hooks.append(layers[l - 1].register_forward_hook(hook))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


INT = re.compile(r"-?\d+")


@torch.no_grad()
def greedy(model, tok, prompt, max_new=5):
    """Greedy continuation (no KV cache, so hooks see every position every step)."""
    dev = next(model.parameters()).device
    ids = tok.encode(prompt, add_special_tokens=False)
    out = []
    for _ in range(max_new):
        x = torch.tensor([ids + out], device=dev)
        nxt = int(model(input_ids=x, use_cache=False).logits[0, -1].argmax())
        out.append(nxt)
        s = tok.decode(out)
        if re.search(r"\d", s) and not s.strip()[-1:].isdigit():
            break
    return tok.decode(out)


def parse_int(s):
    m = INT.search(s)
    return int(m.group()) if m else None


@torch.no_grad()
def answer_logprob(model, tok, prompt, prefix, ans):
    """log p(prefix + str(ans) | prompt), summed over the answer tokens."""
    dev = next(model.parameters()).device
    p = tok.encode(prompt, add_special_tokens=False)
    a = tok.encode(prompt + prefix + str(ans), add_special_tokens=False)[len(p):]
    if not a:
        return float("nan")
    x = torch.tensor([p + a], device=dev)
    lp = torch.log_softmax(model(input_ids=x, use_cache=False).logits[0].float(), -1)
    return float(sum(lp[len(p) - 1 + k, t] for k, t in enumerate(a)))


@torch.no_grad()
def hidden_at_last(model, tok, prompt, layers_wanted):
    """h_l at the last prompt position for each wanted l (h_0 = embeddings)."""
    base, layers, emb, _, _ = parts(model)
    dev = next(model.parameters()).device
    ids = torch.tensor([tok.encode(prompt, add_special_tokens=False)], device=dev)
    outs = []
    hk = [lay.register_forward_hook(lambda m, i, o: outs.append(out_tensor(o))) for lay in layers]
    try:
        e = emb(ids)
        base(inputs_embeds=e, use_cache=False)
    finally:
        for h in hk:
            h.remove()
    hs = [e] + outs
    return {l: hs[l][0, -1].float() for l in layers_wanted}


@torch.no_grad()
def lens_readout(model, J_l, h):
    """Full-vocabulary J-lens readout of one activation: head(norm(J_l h)).
    J_l: (d, d) on any device; v_t = u_t @ J_l, so the pushed state is h @ J_l^T."""
    _, _, _, norm, head = parts(model)
    dev = next(model.parameters()).device
    y = (J_l.to(dev).float() @ h.to(dev).float())
    w = next(head.parameters())
    return head(norm(y[None].to(w.dtype)))[0].float()
