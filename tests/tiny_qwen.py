"""A tiny randomly initialised Qwen3 + toy tokenizer, so the pipeline can be
tested without downloading anything."""
import torch


class ToyTok:
    """Word-level tokenizer: ids < 10 are junk, the rest are ' word' tokens."""

    def __init__(self, n_words=600):
        import itertools
        import string
        letters = string.ascii_lowercase
        words = ["".join(p) for p in itertools.product(letters, repeat=3)][:n_words]
        for w in ["dog", "water", "music", "king", "red", "run", "river", "bread", "star"]:
            if w not in words:
                words[len(words) // 2 + len(w)] = w
        self.vocab = [f"<j{i}>" for i in range(10)] + [" " + w for w in words]
        self.index = {t: i for i, t in enumerate(self.vocab)}

    def __len__(self):
        return len(self.vocab)

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids)

    def encode(self, text, add_special_tokens=False):
        out = []
        for w in text.lower().split():
            w = "".join(c for c in w if c.isalpha())
            out.append(self.index.get(" " + w, 10 + (sum(map(ord, w)) % (len(self.vocab) - 10))))
        return out


def tiny_model(vocab, hidden=48, layers=10, seed=0, tied=True):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=vocab, hidden_size=hidden, intermediate_size=hidden * 3,
                      num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
                      head_dim=hidden // 4, max_position_embeddings=256,
                      tie_word_embeddings=tied)
    m = Qwen3ForCausalLM(cfg).float().eval()
    # random init has a near-identity final norm; give it some structure
    with torch.no_grad():
        m.model.norm.weight.uniform_(0.5, 1.5)
    for p in m.parameters():
        p.requires_grad_(False)
    return m
