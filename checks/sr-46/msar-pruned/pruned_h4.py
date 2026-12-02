"""Synthetic CPU H4 specializations. No full-width temporal source is constructed.

Parameter correspondence: identical names, with the slices given by full_index.
Use load_full on a screen arm (frozen, exactly-zero omitted taps). Never infer a
structural zero from the current value of a trainable tap, query, or projection.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'msar-block-keyreplay46'))
from block_h4 import KeyReplayH4, stage

import torch
from torch import nn


class LiveWrite(nn.Module):
    def __init__(self, d, s):
        super().__init__()
        self.taps = nn.ParameterList([nn.Parameter(torch.zeros(4, 1, d))] if s == 2 else [])

    def forward(self, raw, seg):
        raw = raw.float()
        if not len(self.taps):
            return raw.unsqueeze(1)  # view, no convolution and no stack
        return torch.stack((raw, stage.causal_conv_eos(raw, self.taps[0], seg)), dim=1)


class LiveRead(nn.Module):
    def __init__(self, d, s):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(s, d))
        self.proj_pre = nn.Parameter(torch.zeros(s*d, s))
        self.alpha_pre = nn.Parameter(torch.tensor([.01]))
        self.bias_pre = nn.Parameter(torch.zeros(s))

    def forward(self, streams):
        flat = streams.float().flatten(-2)
        # Squared norm of [flat, 0] divided by ORIGINAL width. Stage uses a
        # zero-only guard (not an epsilon floor); preserve its derivative too.
        ms = flat.square().sum(-1, keepdim=True) / (4 * streams.size(-1))
        inv = torch.where(ms > 0, ms, torch.ones_like(ms)).rsqrt()
        gate = ((flat @ self.proj_pre.float()) * inv * self.alpha_pre.float() + self.bias_pre.float()).sigmoid()
        return (streams.float() * gate.unsqueeze(-1)).sum(-2)


class PrunedH4(stage.HydraStage5Inkling):
    """Eager screen routing; activate only raw (S=1) or raw and K4 (S=2)."""
    def __init__(self, cfg, arm):
        s = {'raw_only': 1, 'k4_only': 2}[arm]
        # H0 constructs the identical trunk, without allocating ANY MSAR bank.
        super().__init__(cfg, 'H0_unloop_b3_ctrl')
        self.arm, self.stream_count, self.use_msar = arm, s, True
        for blk in self.layers:
            if blk.attn_res_query is not None:
                blk.attn_res_query.requires_grad_(False)
            blk.mlp_res_query.requires_grad_(False)
        self.final_input_query.requires_grad_(False)
        d, l = self.c['hidden'], len(self.layers)
        b = self.msar_block_layers = self.c['n_layers_per_attn_res_block']
        self.msar_block_sizes = tuple(min(b, l-i) for i in range(0, l, b))
        self.msar_reads = nn.ModuleList(LiveRead(d, s) for _ in range(2*l-1))
        self.msar_initial = LiveWrite(d, s)
        self.msar_writes = nn.ModuleList(LiveWrite(d, s) for _ in range(2*l-1))

    def full_index(self, name):
        """Index into the identically named full checkpoint parameter (or gradient)."""
        s = self.stream_count
        if name.startswith('msar_reads.'):
            if name.endswith('.proj_pre'):
                return (slice(s*self.c['hidden']), slice(s))
            if name.endswith(('.query', '.bias_pre')):
                return slice(s)
        return Ellipsis

    @torch.no_grad()
    def load_full(self, full):
        src = dict(full.named_parameters())
        dst = dict(self.named_parameters())
        if full.arm != 'H4_msar_4stream':
            raise ValueError('expected full H4 reference')
        for name in src.keys() - dst.keys():
            p = src[name]
            if '.taps.' not in name or p.requires_grad or p.count_nonzero():
                raise ValueError(f'cannot omit {name}: expected a frozen zero tap bank')
        for name, p in dst.items():
            ref = src[name]
            part = ref[self.full_index(name)]
            if part.shape != p.shape or ref.requires_grad != p.requires_grad:
                raise ValueError(f'incompatible reference: {name}')
            p.copy_(part)
        return self

    @torch.no_grad()
    def init_weights(self, seed):
        # Replay full projection RNG on a transient *parameter* scratch tensor
        # for exact seeded screen initialization; never materialize dead streams.
        super().init_weights(seed)
        d = self.c['hidden']
        scratch = self.embed.weight.new_empty((4*d, 4))
        g = torch.Generator(device=scratch.device).manual_seed(seed + 77777)
        for rd in self.msar_reads:
            scratch.normal_(0, .006, generator=g)
            rd.proj_pre.copy_(scratch[self.full_index('msar_reads.0.proj_pre')])


class PrunedKeyReplayH4(PrunedH4):
    """Same compact modules, retaining only source history at block checkpoints."""
    replay_keys = True
    hidden = KeyReplayH4.hidden
    _depth_block = KeyReplayH4._depth_block
