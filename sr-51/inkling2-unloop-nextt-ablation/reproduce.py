"""One-pass Inkling U0–U7 paired CPU ablation. See README.md for inputs and launch."""
import os
for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'RAYON_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[var] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['OMP_WAIT_POLICY'] = 'PASSIVE'
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
INKLING_DIR = Path('/opt/start/arch/inkling_2_mini')
sys.path[:0] = [str(INKLING_DIR), '/task']

import model as IM
import train as IT
from nanotb import score, bpb
from nanotb.appl import decode_offsets
sys.path.insert(0, str(HERE))
from panel import audit, digest, ROOT

MAX_WORKERS = 4  # 4000 cpu_millis for the entire sandbox; do not overlap the older job.
EXPECTED_BATCH_SHA = {
    0: 'f1d5180ec3fc14be079d47535a3e09177bfc59e3efce85ae6d4edd62914019b0',
    1: '74398c659244efdcf6284e9360847241b53549ea784f1a9b9172bf96973c161a',
}


def sample_pairs(toks, offsets, excluded, vocab, seed, limit=2**22, window=4096):
    """Equal inclusion probability per eligible start, proportional to document length (train-time only)."""
    rng = np.random.default_rng(seed)
    ids = np.array([i for i, (a, b) in enumerate(offsets) if i not in excluded and b - a > 1], dtype=np.int64)
    if not len(ids) or limit <= 0:
        return np.empty(0, dtype=np.int64)
    lens = offsets[ids, 1] - offsets[ids, 0] - 1
    full = int(lens.sum()) <= limit
    if not full:
        ends = np.cumsum(lens)
    out = np.empty(min(limit, int(lens.sum())), dtype=np.int64)
    used = 0
    it = 0
    while used < len(out):
        if full:
            j = it
            it += 1
        else:
            j = np.searchsorted(ends, rng.integers(int(ends[-1])), side='right')
        a = int(offsets[ids[j], 0])
        m = int(lens[j])
        n = m if full else min(window, len(out) - used)
        if full:
            at = np.arange(m, dtype=np.int64)
        else:
            at = (rng.integers(m) + np.arange(n, dtype=np.int64)) % m
        x = toks[a + at].astype(np.int64)
        y = toks[a + at + 1].astype(np.int64)
        if x.min() < 0 or y.min() < 0 or x.max() >= vocab or y.max() >= vocab:
            raise ValueError('token ID outside fitted vocabulary')
        out[used:used + n] = x * vocab + y
        used += n
    return out

INKLING_D64_CFG = dict(
    IM.CONFIG,
    hidden=64,
    inter=84,
    layers=24,
    n_layers_per_attn_res_block=3,
    loop_start=3,
    loop_end=3,
    loop_num_passes=1,
    heads=3,
    kv_heads=1,
    head_dim=16,
    sliding_window_size=64,
    d_rel=8,
    rel_extent=64,
    loop_gate_rank=8,
    seq_len=128,
    checkpoint_loop=False,
)

ARMS = ['U0_ctrl', 'U1_xsa_all', 'U2_xsa_full', 'U3_mhar_g4', 'U4_mhar_g8',
        'U5_canon_emb', 'U6_canon_write', 'U7_head_marg']

def apply_asym23_head(raw: torch.Tensor, bias: torch.Tensor):
    unit = torch.sigmoid((raw + 5.0) * (1.0 / 7.5))
    logits = 23.0 * unit + bias
    jac = (23.0 / 7.5) * unit * (1.0 - unit)
    return logits, jac


def ce_chunk_asym23(h, W, tgt, w, inv_n, out, bias: torch.Tensor):
    raw = (h @ W.t()).float()
    logits, jac = apply_asym23_head(raw, bias)
    lse = torch.logsumexp(logits, -1)
    rows = torch.arange(len(tgt), device=tgt.device)
    loss = ((lse - logits[rows, tgt]) * w).sum()
    p = torch.exp(logits - lse[:, None])
    p[rows, tgt] -= 1.0
    p.mul_(jac)
    out.copy_((p * (w * inv_n)[:, None]).to(out.dtype))
    return loss


def static_sconv_scaled(
    x: torch.Tensor,
    w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gain: float,
) -> torch.Tensor:
    xf = x.float()
    wf = w.squeeze(1).float()
    y = xf * wf[0]
    if xf.shape[0] > 1:
        y1 = F.pad(xf[:-1] * same1, (0, 0, 1, 0))
        y = y + y1 * wf[1]
    if xf.shape[0] > 2:
        y2 = F.pad(xf[:-2] * same2, (0, 0, 2, 0))
        y = y + y2 * wf[2]
    if xf.shape[0] > 3:
        y3 = F.pad(xf[:-3] * same3, (0, 0, 3, 0))
        y = y + y3 * wf[3]
    return ((y + xf) * gain).to(x.dtype)


def depth_read(blocks, partial, query, eps, groups):
    if groups == 1:
        return IM._BLOCK_AR(blocks, partial, query, eps)
    states = torch.stack([*blocks, IM.unweighted_rms_norm_f32(partial, eps)], dim=1).float()
    n, k, d = states.shape
    s = states.reshape(n, k, groups, d // groups)
    q = query.float().reshape(-1, groups, d // groups) * (d // groups) ** -0.5
    w = torch.einsum('nkgc,qgc->nqgk', s, q).softmax(-1)
    y = torch.einsum('nqgk,nkgc->nqgc', w, s).flatten(2)
    return y[:, 0] if query.ndim == 1 else y.unbind(1)


def exclusive(y, v, eps):
    own = v.float().repeat_interleave(y.shape[1] // v.shape[1], dim=1)
    return y.float() - own * ((y.float() * own).sum(-1, keepdim=True) /
                              (own.square().sum(-1, keepdim=True) + eps))


class Block(IM.Block):
    def forward(self, hidden_states, normed_blocks, messages, meta):
        assert messages is None
        _, _, log_scale, same1, same2, same3, cu_seqlens = meta
        dtype = hidden_states.dtype
        def read(blocks, partial, query):
            return depth_read(blocks, partial, query, self.eps, self.groups)
        if self.is_sliding:
            h = hidden_states if self.attn_res_query is None else read(normed_blocks, hidden_states, self.attn_res_query)
            q_in = k_in = v_in = IM.rms_norm_f32(h, self.input_layernorm, self.eps).to(dtype)
            q, k, v, rel_states, sinks = IM._SLIDE_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv,
                self.v_proj.weight, self.v_sconv,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
            )
        else:
            qh, kh, vh = read(normed_blocks, hidden_states, self.attn_res_query)
            q_in = IM.rms_norm_f32(qh, self.q_input_layernorm, self.eps).to(dtype)
            k_in = IM.rms_norm_f32(kh, self.k_input_layernorm, self.eps).to(dtype)
            v_in = IM.rms_norm_f32(vh, self.v_input_layernorm, self.eps).to(dtype)
            q, k, v, rel_states, sinks = IM._FULL_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                log_scale, same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
            )
        y = IM.inkling_attn_ref(q, k, v, rel_states, self.rel_proj.weight, sinks, cu_seqlens,
                                self.is_sliding, self.window, self.rel_ext)
        if self.xsa:
            y = exclusive(y, v, self.eps)
        a = IM._ATTN_POST(y, q_in, self.o_gate_proj.weight, self.o_proj.weight,
                          self.post_attn_sconv, same1, same2, same3)
        if self.is_block_boundary:
            source = hidden_states
            if self.write is not None:
                source = static_sconv_scaled(source, self.write, same1, same2, same3, 1.0)
            nbr = IM.unweighted_rms_norm_f32(source, self.eps).to(dtype)
            blocks, residual = [*normed_blocks, nbr], a
        else:
            nbr = None
            blocks, residual = normed_blocks, hidden_states.float() + a
        h = read(blocks, residual, self.mlp_res_query)
        m = IM._MLP_POST(h, self.post_attention_layernorm, self.gate_proj.weight,
                         self.up_proj.weight, self.down_proj.weight, self.post_mlp_sconv,
                         same1, same2, same3, self.gate_cap, self.up_cap, self.eps)
        return (residual + m).to(dtype), nbr


class Net(IM.Inkling2Mini):
    def __init__(self, c, arm):
        super().__init__(c)
        assert c['loop_num_passes'] == 1 and c['loop_start'] == c['loop_end']
        # No cross-pass matrices or dummy Adam grads in the unlooped optimizer.
        del self.message_queries
        self.register_buffer('message_queries', torch.empty(0))
        # A singleton (original run) or the validated, compatible U8 factors.
        factors = (arm,) if isinstance(arm, str) else arm
        assert set(factors) <= set(ARMS)
        assert sum(a in factors for a in ARMS[1:3]) <= 1
        assert sum(a in factors for a in ARMS[3:5]) <= 1
        self.groups = 4 if ARMS[3] in factors else 8 if ARMS[4] in factors else 1
        def taps():
            return nn.Parameter(torch.zeros(4, 1, c['hidden']))
        self.emb_canon = taps() if 'U5_canon_emb' in factors else None
        self.layers = nn.ModuleList(Block(c, i) for i in range(c['layers']))
        for blk in self.layers:
            blk.groups = self.groups
            blk.xsa = 'U1_xsa_all' in factors or ('U2_xsa_full' in factors and not blk.is_sliding)
            blk.write = taps() if 'U6_canon_write' in factors and blk.layer_idx and blk.is_block_boundary else None

    @torch.no_grad()
    def init_weights(self, seed):
        super().init_weights(seed)
        g = torch.Generator().manual_seed(seed + 10007)
        w = self.lm_head.weight
        w.copy_(nn.init.trunc_normal_(torch.empty_like(w), 0., 1., -3., 3., generator=g) / math.sqrt(self.c['hidden']))

    def hidden(self, ids, cu, max_seqlen=0):
        eps = self.c['eps']
        meta = (*IM.build_doc_meta(cu, len(ids), self.c['log_scaling_n_floor'], self.c['log_scaling_alpha']), cu)
        h = IM.rms_norm(self.embed(ids), self.embed_norm, eps).to(torch.bfloat16)
        if self.emb_canon is not None:
            h = static_sconv_scaled(h, self.emb_canon, *meta[3:6], 1.0)
        blocks = []
        for blk in self.layers:
            h, nbr = blk(h, blocks, None, meta)
            if nbr is not None:
                blocks.append(nbr)
        h = depth_read(blocks, h, self.final_input_query, eps, self.groups)
        return IM.rms_norm_f32(h, self.norm, eps).to(torch.bfloat16)


def optimizer(net):
    opt = IT.MuonH(net)
    taps = [p for n, p in net.named_parameters() if n == 'emb_canon' or n.endswith('.write')]
    if taps:
        ids = {id(p) for p in taps}
        group = opt.adam.param_groups[0]
        group['params'] = [p for p in group['params'] if id(p) not in ids]
        opt.adam.add_param_group({'params': taps, 'weight_decay': 0.0})
        # Parent resets all group LRs just before each Adam.step(). Scale here, not on the grads.
        opt.adam.register_step_pre_hook(lambda adam, *args: adam.param_groups[1].update(lr=3 * adam.param_groups[0]['lr']))
    return opt

def verify():
    torch.manual_seed(731)
    torch.set_num_threads(1)
    c = dict(INKLING_D64_CFG, layers=6, hidden=16, vocab=96, inter=24,
             heads=2, kv_heads=1, head_dim=8, sliding_window_size=4, rel_extent=4)
    ids = torch.randint(96, (13,)); cu = torch.tensor([0, 5, 13], dtype=torch.int32)
    base = Net(c, ARMS[0]); base.init_weights(11)
    ref = IM.Inkling2Mini(c); ref.init_weights(11)
    assert torch.equal(base.hidden(ids, cu), ref.hidden(ids, cu))
    y, v = torch.randn(5, 4, 7), torch.randn(5, 2, 7)
    assert (exclusive(y, v, 1e-6) * v.repeat_interleave(2, 1)).sum(-1).abs().max() < 1e-4
    for arm in ARMS:
        net = Net(c, arm); net.init_weights(11)
        for k, v in base.named_parameters():
            assert torch.equal(net.get_parameter(k), v), (arm, k)
        h = net.hidden(ids, cu)
        if arm in ('U5_canon_emb', 'U6_canon_write', 'U7_head_marg'):
            assert torch.equal(h, base.hidden(ids, cu))
        opt = optimizer(net)
        (h.float() @ net.lm_head.weight.t()).square().mean().backward()
        assert all(p.grad is not None for p in net.parameters())
        opt.step(.01, .004)
        if len(opt.adam.param_groups) == 2:
            group = opt.adam.param_groups[1]
            assert group['lr'] == .012 and all(p.abs().max() > 0 for p in group['params'])
        # Nonzero taps: perturb only the preceding packed document or the future.
        changed = ids.clone(); changed[:5] = (ids[:5]+7) % 96; changed[-1] = (ids[-1]+1) % 96
        assert torch.equal(net.hidden(changed, cu)[5:-1], net.hidden(ids, cu)[5:-1]), arm
    # The judge returns a NumPy float64 vector rather than a Torch tensor.
    bits = bpb._bits_of(torch.zeros(2, 4), torch.tensor([1, 2]))
    assert float(bits.sum(dtype=np.float64)) == 4.
    toy = '<|start_header_id|>assistant<|end_header_id|>\n<tool_call>\n{"name": "x", "arguments": {"a":1}}\n</tool_call><|eot_id|>'
    toy_ids = list(map(ord, toy))
    pos, nbytes = args_targets(SimpleNamespace(detokenize=lambda seq: ''.join(map(chr, seq))), toy_ids, toy)
    assert ''.join(toy[i] for i in pos) == '{"a":1}' and nbytes == len(pos)
    print('VERIFY_OK stock parity, shared init, GQA, all arms step, packed isolation and causality', flush=True)


def verify_composition():
    """Tiny synthetic init and forward parity for the two actual U8 seeds."""
    torch.set_num_threads(1)
    c = dict(INKLING_D64_CFG, layers=6, hidden=16, vocab=96, inter=24,
             heads=2, kv_heads=1, head_dim=8, sliding_window_size=4, rel_extent=4)
    ids = torch.arange(13); cu = torch.tensor([0, 5, 13], dtype=torch.int32)
    for seed in (0, 1):
        base = Net(c, ARMS[0]); base.init_weights(seed)
        for xsa, mhar in ((ARMS[1], ARMS[3]), (ARMS[2], ARMS[4])):
            core = Net(c, (xsa, mhar)); core.init_weights(seed)
            net = Net(c, (xsa, mhar, *ARMS[5:])); net.init_weights(seed)
            for k, v in base.named_parameters():
                assert torch.equal(net.get_parameter(k), v), (seed, k)
            assert net.groups == (4 if mhar == ARMS[3] else 8)
            assert all(b.groups == net.groups and b.xsa == (xsa == ARMS[1] or not b.is_sliding) for b in net.layers)
            assert net.emb_canon is not None and [b.layer_idx for b in net.layers if b.write is not None] == [3]
            h = net.hidden(ids, cu); assert torch.equal(h, core.hidden(ids, cu))
            opt = optimizer(net); (h.float() @ net.lm_head.weight.t()).square().mean().backward()
            opt.step(.01, .004)
            taps = opt.adam.param_groups[1]
            assert taps['lr'] == .012 and len(taps['params']) == 2 and all(p.abs().max() > 0 for p in taps['params'])
    print('COMBO_OK seeds 0/1, shared weights, both XSA/G settings and simultaneous Canon updates', flush=True)


def args_targets(codec, ids, text):
    spans = score.tool_args_spans(text, score.tool_call_spans(text, score.assistant_spans(text)))
    offsets = decode_offsets(codec, ids, text)
    assert offsets is not None
    pos = np.flatnonzero(score.model_output_mask(text, offsets, spans))
    assert not len(pos) or pos[0] > 0
    return pos, score.span_bytes(text, spans)


def fit_args(codec, src, off, vocab):
    counts = np.zeros(vocab, np.int64)
    for i, (a, b) in enumerate(off):
        assert src[b-1] == IM.EOS_ID
        ids = src[a:b-1].tolist()
        pos, _ = args_targets(codec, ids, codec.detokenize(ids))
        np.add.at(counts, np.asarray(ids)[pos], 1)
        if (i+1) % 128 == 0:
            print(f'args fit {i+1}/{len(off)} docs; {counts.sum()} masked targets', flush=True)
    assert counts.sum() > 0
    bias = np.log((counts + 8.) / (counts.sum() + 8. * vocab)).astype(np.float32)
    return bias, dict(targets=int(counts.sum()), count_sha256=hashlib.sha256(counts.tobytes()).hexdigest(),
                      mass_per_token=8., observed_ids=int((counts > 0).sum()))


def _train_arm_worker(task, *, replacement_rows=None):
    seed, arm_name, starts, bias_np, repo_windows = task
    torch.set_num_threads(1)
    root = Path('/data/train')
    src = np.memmap(root / 'tokens.bin', mode='r', dtype=np.uint32)
    bias = torch.from_numpy(bias_np).float()

    IT._ce_chunk_c = lambda h, W, tgt, w, inv_n, out: ce_chunk_asym23(h, W, tgt, w, inv_n, out, bias)

    net = Net(INKLING_D64_CFG, arm_name)
    net.init_weights(seed)
    net.train()

    init_head_fro = float(net.lm_head.weight.float().norm().item())
    init_o0_fro = float(net.layers[0].o_proj.weight.float().norm().item())
    init_d0_fro = float(net.layers[0].down_proj.weight.float().norm().item())

    opt = optimizer(net)
    gw = torch.zeros_like(net.lm_head.weight)
    weights = torch.ones(128, dtype=torch.float32)
    weights[-1] = 0.0
    cu = torch.tensor([0, 128], dtype=torch.int32)
    sha = hashlib.sha256()
    losses = []
    t0 = time.monotonic()

    for step, start in enumerate(starts):
        row = np.asarray(src[start:start + 128], dtype=np.int64)
        if replacement_rows is not None and step in replacement_rows:
            row = replacement_rows[step]
            assert row.dtype == np.int64 and row.shape == (128,)
        assert IM.EOS_ID not in row[:-1]
        sha.update(row.tobytes())
        x = torch.from_numpy(row)
        h = net.hidden(x, cu, 128)
        loss = IT.ChunkedCE.apply(h, net.lm_head.weight, torch.roll(x, -1), weights, 32, gw)
        loss.backward()
        net.lm_head.weight.grad = gw
        factor = IT.lr_factor(step, len(starts))
        opt.step(0.01 * factor, 0.004 * factor)
        net.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
        if (step + 1) % 32 == 0:
            print(f's={seed} {arm_name} step={step + 1} loss16={np.mean(losses[-16:]):.4f}', flush=True)

    assert np.isfinite(losses).all()
    final_head_fro = float(net.lm_head.weight.float().norm().item())
    final_o0_fro = float(net.layers[0].o_proj.weight.float().norm().item())
    final_d0_fro = float(net.layers[0].down_proj.weight.float().norm().item())
    assert abs(final_head_fro - init_head_fro) / init_head_fro < 1e-4
    assert abs(final_o0_fro - init_o0_fro) / init_o0_fro < 1e-4
    assert abs(final_d0_fro - init_d0_fro) / init_d0_fro < 1e-4
    train_s = time.monotonic() - t0

    net.eval()
    t_eval = time.monotonic()
    W_bf16_t = net.lm_head.weight.bfloat16().t().contiguous()
    repo_scaled_bits = []
    with torch.inference_mode():
        for nb, npos, sel_len, windows in repo_windows:
            bits, seen = 0., 0
            for x_np, j_np, y_np in windows:
                x, j, y = map(torch.from_numpy, (x_np, j_np, y_np))
                cu_w = torch.tensor([0, len(x)], dtype=torch.int32)
                h = net.hidden(x, cu_w, len(x))
                lg, _ = apply_asym23_head((h[j] @ W_bf16_t).float(), bias)
                bits += float(bpb._bits_of(lg, y).sum(dtype=np.float64))
                seen += len(y)
            assert seen == sel_len
            repo_scaled_bits.append(bits * npos / seen if seen else 0.)
    eval_s = time.monotonic() - t_eval
    print(f's={seed} {arm_name} eval_done train_s={train_s:.1f} eval_s={eval_s:.1f}', flush=True)

    stats = dict(
        batch_sha256=sha.hexdigest(),
        seconds=train_s,
        eval_seconds=eval_s,
        first16=float(np.mean(losses[:16])),
        last16=float(np.mean(losses[-16:])),
        init_o0_fro=init_o0_fro,
        final_o0_fro=final_o0_fro,
        init_d0_fro=init_d0_fro,
        final_d0_fro=final_d0_fro,
        param_counts=net.param_counts(), init_head_fro=init_head_fro, final_head_fro=final_head_fro,
    )
    return arm_name, repo_scaled_bits, stats


def prepare(fixture, panel, out, *, inspect=None, need_args_prior=True):
    manifest = audit(fixture, panel, inspect=inspect)
    pinned = HERE / 'panel.json'
    if pinned.exists():
        assert manifest == json.loads(pinned.read_text())
    path = out / 'panel.json'
    path.write_text(json.dumps(manifest, indent=2) + '\n')
    panel_sha = digest(path)
    print(f'PANEL_OK {panel_sha} retained={len(manifest["retained_ids"])} repos=48', flush=True)

    tf = fixture / 'tokenizer/tokenizer.json'
    assert digest(tf) == '881c9c36c359e1617afef6f7583403567931b7b4f43f6552d2b2155a131650a2'
    tok = Tokenizer.from_file(str(tf))
    vocab = INKLING_D64_CFG['vocab']
    assert tok.get_vocab_size() <= vocab
    codec = SimpleNamespace(detokenize=lambda ids: tok.decode(ids, skip_special_tokens=False))
    off = np.load(fixture / 'train/offsets.npy', allow_pickle=False)
    alloff = np.load(ROOT / 'offsets.npy', allow_pickle=False)
    src = np.memmap(ROOT / 'tokens.bin', mode='r', dtype=np.uint32)
    offlens = np.maximum(0, off[:, 1] - off[:, 0] - 127)
    ends = offlens.cumsum()
    seed_starts = {}
    for seed in (0, 1):
        g = np.random.default_rng(seed+481).integers(ends[-1], size=128)
        ix = ends.searchsorted(g, side='right')
        starts = (off[ix, 0] + g - (ends[ix] - offlens[ix])).tolist()
        sha = hashlib.sha256()
        for start in starts:
            sha.update(src[start:start+128].astype(np.int64).tobytes())
        assert sha.hexdigest() == EXPECTED_BATCH_SHA[seed]
        seed_starts[seed] = starts
        print('BATCH_OK', seed, sha.hexdigest(), flush=True)
    rng_eval = np.random.default_rng(527)
    repo_windows = []
    for idx in manifest['eval_ids']:
        a, b = alloff[idx]
        assert src[b-1] == IM.EOS_ID
        text = codec.detokenize(src[a:b-1].tolist())
        ids = tok.encode(text, add_special_tokens=False).ids
        assert codec.detokenize(ids) == text and IM.EOS_ID not in ids
        pos, nb = args_targets(codec, ids, text)
        sel = np.sort(rng_eval.choice(pos, min(len(pos), 32), replace=False))
        windows = []
        for lo, hi, s, _ in bpb.plan(len(ids), 128, None, ids[0]):
            at = sel[(sel >= max(s, lo + 1)) & (sel < hi)]
            if len(at):
                windows.append((np.asarray(ids[lo:at[-1]], np.int64), at-lo-1, np.asarray([ids[i] for i in at], np.int64)))
        assert sum(len(y) for _, _, y in windows) == len(sel) and (len(sel) > 0) == (nb > 0)
        repo_windows.append((nb, len(pos), len(sel), windows))
    eval_hash = hashlib.sha256()
    for nb, npos, nsel, windows in repo_windows:
        eval_hash.update(np.array([nb, npos, nsel], np.int64).tobytes())
        for window in windows:
            for arr in window:
                eval_hash.update(np.int64(arr.size).tobytes()); eval_hash.update(arr.tobytes())
    print('EVAL_OK', eval_hash.hexdigest(), flush=True)
    args_bias, args_meta = fit_args(codec, src, off, vocab) if need_args_prior else (None, None)
    print('MARGINAL_OK', args_meta, flush=True)
    return seed_starts, repo_windows, panel_sha, eval_hash.hexdigest(), args_bias, args_meta, src, off


def baseline_prior(src, off, seed):
    vocab = INKLING_D64_CFG['vocab']
    pairs = sample_pairs(src, off, set(), vocab, seed + 8301)
    assert len(pairs) == 2**22
    counts = np.bincount(pairs % vocab, minlength=vocab)
    base_bias = np.log1p(counts).astype(np.float32)
    base_bias -= base_bias.mean()
    return base_bias, hashlib.sha256(counts.tobytes()).hexdigest()


def main():
    verify()
    if sys.argv[1:] == ['--verify-only']:
        return
    fixture, panel, out = map(lambda x: Path(x).resolve(), sys.argv[1:])
    out.mkdir(exist_ok=True)
    seed_starts, repo_windows, panel_sha, eval_sha, args_bias, args_meta, src, off = prepare(fixture, panel, out)
    ctx = mp.get_context('spawn')
    for seed, starts in seed_starts.items():
        base_bias, baseline_sha = baseline_prior(src, off, seed)
        tasks = [(seed, arm, starts, args_bias if arm == 'U7_head_marg' else base_bias, repo_windows) for arm in ARMS]
        per = [[r[0]] for r in repo_windows]; stats = {}
        with ProcessPoolExecutor(max_workers=MAX_WORKERS, mp_context=ctx) as ex:
            for arm, bits, st in ex.map(_train_arm_worker, tasks):
                assert st['batch_sha256'] == EXPECTED_BATCH_SHA[seed] and np.isfinite(bits).all()
                stats[arm] = st
                for row, val in zip(per, bits, strict=True):
                    row.append(val)
        p = np.asarray(per); tot = p.sum(0); vals = tot[1:] / tot[0]
        boot = p[np.random.default_rng(52).integers(len(p), size=(10000, len(p)))].sum(1)
        contrasts = {}
        for i, arm in enumerate(ARMS[1:], 2):
            d = (boot[:, i] - boot[:, 1]) / boot[:, 0]
            contrasts[arm] = dict(delta=float(vals[i-1]-vals[0]), interval=np.quantile(d, [.025,.975]).tolist(),
                                  wins=int((p[:, i] < p[:,1]).sum()))
        res = dict(seed=seed, order=ARMS, steps=128, config=INKLING_D64_CFG, bpb=vals.tolist(),
                   contrasts=contrasts, per_repo_bytes_bits=per, fit=stats, panel_sha256=panel_sha,
                   eval_sha256=eval_sha, args_marginal=args_meta,
                   baseline_counts_sha256=baseline_sha)
        tmp = out / f'{seed}.json.tmp'; tmp.write_text(json.dumps(res, indent=2, allow_nan=False)+'\n'); tmp.replace(out / f'{seed}.json')
        print('SEED_DONE', seed, vals.tolist(), flush=True)

if __name__ == '__main__':
    main()
