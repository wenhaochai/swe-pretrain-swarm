"""Reduced fp32 Qwen3-style CPU trunk. No cache or adaptive inference."""
import torch
from torch import nn
from torch.nn import functional as F

EPS = 1e-6
D, HEADS, HD, INTER, DEPTH = 64, 4, 16, 192, 3


def rotate(x, c, s):
    a, b = x.chunk(2, dim=-1)
    return x * c + torch.cat((-b, a), dim=-1) * s


class Block(nn.Module):
    def __init__(self, normalize_output):
        super().__init__()
        self.normalize_output = normalize_output
        self.attn_norm = nn.RMSNorm(D, eps=EPS)
        self.ffn_norm = nn.RMSNorm(D, eps=EPS)
        self.q_norm = nn.RMSNorm(HD, eps=EPS)
        self.k_norm = nn.RMSNorm(HD, eps=EPS)
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.out = nn.Linear(D, D, bias=False)
        self.gate_up = nn.Linear(D, 2 * INTER, bias=False)
        self.down = nn.Linear(INTER, D, bias=False)

    def forward(self, x, c, s):
        b, t, _ = x.shape
        q, k, v = (h.reshape(b, t, HEADS, HD).transpose(1, 2)
                   for h in self.qkv(self.attn_norm(x)).chunk(3, dim=-1))
        a = F.scaled_dot_product_attention(rotate(self.q_norm(q), c, s),
                                           rotate(self.k_norm(k), c, s), v, is_causal=True)
        x = x + self.out(a.transpose(1, 2).reshape(b, t, D))
        gate, up = self.gate_up(self.ffn_norm(x)).chunk(2, dim=-1)
        branch = self.down(F.silu(gate) * up)
        if self.normalize_output:  # sole treatment: after down-projection, before residual add
            branch = F.rms_norm(branch, (D,), eps=EPS)
        return x + branch


class Model(nn.Module):
    context = 96

    def __init__(self, vocab, normalize_output):
        super().__init__()
        self.bos_id = vocab  # outside BPE vocabulary
        self.embed = nn.Embedding(vocab + 1, D)
        self.blocks = nn.ModuleList(Block(normalize_output) for _ in range(DEPTH))
        self.norm = nn.RMSNorm(D, eps=EPS)
        self.head = nn.Linear(D, vocab + 1, bias=False)
        # Reduced direct +2/+3 MTP heads; never consulted by logits().
        self.mtp = nn.ModuleList(nn.Linear(D, vocab + 1, bias=False) for _ in range(2))
        phase = torch.outer(torch.arange(self.context), 10000 ** (-torch.arange(0, HD, 2) / HD))
        phase = torch.cat((phase, phase), dim=-1)
        self.register_buffer('cos', phase.cos())
        self.register_buffer('sin', phase.sin())
        for mod in self.modules():
            if isinstance(mod, (nn.Linear, nn.Embedding)):
                nn.init.normal_(mod.weight, std=0.02)

    def hidden(self, ids):
        t = ids.size(1)
        x = self.embed(ids)
        for layer in self.blocks:
            x = layer(x, self.cos[:t], self.sin[:t])
        return self.norm(x)

    def logits(self, ids):
        return self.head(self.hidden(ids))
