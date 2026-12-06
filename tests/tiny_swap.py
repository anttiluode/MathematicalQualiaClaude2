"""Tiny random Qwen3 + toy tokenizer + its J-lens, for running swap.py --smoke."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from mq.jlens import compute_jlens  # noqa: E402
from tiny_qwen import ToyTok, tiny_model  # noqa: E402


def smoke_setup():
    tok = ToyTok()
    model = tiny_model(len(tok), hidden=48, layers=10)
    ctx = [tok.encode("dog water music king red run river bread star dog water") for _ in range(2)]
    J = compute_jlens(model, ctx, rows=16, skip=1, log=lambda *x: None)
    return model, tok, J
