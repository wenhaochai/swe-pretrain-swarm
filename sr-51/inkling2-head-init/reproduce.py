"""Inkling 2 Mini (/opt/start/arch/inkling_2_mini) 9-arm two-seed head & init ablation.

Tests:
1. Unbiased +5-shifted softcap collapse under sphere-retracted AdamH (sr-15 #166899d: 7.8026 < ln(V-1)=11.7618 nats)
   and its exact closed-form resolution via pre-bias log-marginal prior b_v = log(count_TRAIN(v)+1) - mean
   (collapsing orthogonal bulk competition from V-1 = 128,255 to sum_{v!=y} pi_v = 1 - pi_y <= 1).
2. Official Inkling-2-Mini tanh(30) softcap (ARCH.md:84) vs asymmetric sigmoid softcap applied pre-bias to PMI.
3. Independent lm_head initialization (breaking Block 0 -> final_h 1/5-weighted self-token echo) and 1/sqrt(D)
   embedding initialization under scale-invariant embed_norm (fixing Adam step-1 angular jump & eps=1e-6 floor).
"""
import os

os.environ.setdefault('OMP_WAIT_POLICY', 'PASSIVE')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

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
DIRECTED_DIR = HERE.parent / 'native32k-directed'
INKLING_DIR = Path('/opt/start/arch/inkling_2_mini')
sys.path[:0] = [str(INKLING_DIR), str(DIRECTED_DIR / 'recipe'), '/task']

import model as IM
import train as IT
from count_init import sample_pairs
from nanotb import score, bpb
from nanotb.appl import decode_offsets

INKLING_D64_CFG = dict(
    IM.CONFIG,
    hidden=64,
    inter=84,
    layers=12,
    n_layers_per_attn_res_block=3,
    loop_start=3,
    loop_end=9,
    loop_num_passes=3,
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

ARMS = [
    ('stock_unbiased', dict(head_mode='linear', use_bias=False, indep_head=False, emb_sqrtD=False)),
    ('unbiased_asym23', dict(head_mode='asym23', use_bias=False, indep_head=False, emb_sqrtD=False)),
    ('biased_uncapped', dict(head_mode='linear', use_bias=True, indep_head=False, emb_sqrtD=False)),
    ('tanh30_prebias', dict(head_mode='tanh30', use_bias=True, indep_head=False, emb_sqrtD=False)),
    ('asym23_prebias', dict(head_mode='asym23', use_bias=True, indep_head=False, emb_sqrtD=False)),
    ('asym23_prebias_indep', dict(head_mode='asym23', use_bias=True, indep_head=True, emb_sqrtD=False)),
    ('asym23_prebias_indep_sD', dict(head_mode='asym23', use_bias=True, indep_head=True, emb_sqrtD=True)),
    ('tanh30_prebias_indep', dict(head_mode='tanh30', use_bias=True, indep_head=True, emb_sqrtD=False)),
    ('tanh30_prebias_indep_sD', dict(head_mode='tanh30', use_bias=True, indep_head=True, emb_sqrtD=True)),
]
ARM_DICT = dict(ARMS)


def apply_head(raw: torch.Tensor, head_mode: str, bias: torch.Tensor | None):
    if head_mode == 'linear':
        logits = raw if bias is None else raw + bias
        return logits, None
    if head_mode == 'tanh30':
        t = torch.tanh(raw * (1.0 / 30.0))
        logits = 30.0 * t
        if bias is not None:
            logits = logits + bias
        return logits, 1.0 - t * t
    if head_mode == 'asym23':
        unit = torch.sigmoid((raw + 5.0) * (1.0 / 7.5))
        logits = 23.0 * unit
        if bias is not None:
            logits = logits + bias
        return logits, (23.0 / 7.5) * unit * (1.0 - unit)
    raise ValueError(head_mode)


def ce_chunk_custom(h, W, tgt, w, inv_n, out, head_mode: str, bias: torch.Tensor | None):
    raw = (h @ W.t()).float()
    logits, jac = apply_head(raw, head_mode, bias)
    lse = torch.logsumexp(logits, -1)
    rows = torch.arange(len(tgt), device=tgt.device)
    loss = ((lse - logits[rows, tgt]) * w).sum()
    p = torch.exp(logits - lse[:, None])
    p[rows, tgt] -= 1.0
    if jac is not None:
        p.mul_(jac)
    out.copy_((p * (w * inv_n)[:, None]).to(out.dtype))
    return loss


def build_inkling_model(cfg: dict, seed: int, indep_head: bool, emb_sqrtD: bool) -> IM.Inkling2Mini:
    net = IM.Inkling2Mini(cfg)
    net.init_weights(seed)
    D = cfg['hidden']
    with torch.no_grad():
        if indep_head:
            g_head = torch.Generator(device=net.lm_head.weight.device).manual_seed(seed + 10007)
            z_h = torch.empty_like(net.lm_head.weight)
            nn.init.trunc_normal_(z_h, 0.0, 1.0, -3.0, 3.0, generator=g_head)
            net.lm_head.weight.copy_(z_h / math.sqrt(D))
        if emb_sqrtD:
            net.embed.weight.mul_(math.sqrt(D))
    return net


@torch.no_grad()
def measure_t0_self_echo(net: IM.Inkling2Mini, probe_ids: torch.Tensor) -> float:
    n = int(probe_ids.numel())
    cu = torch.tensor([0, n], dtype=torch.int32)
    h = net.hidden(probe_ids, cu, n)
    raw = (h @ net.lm_head.weight.bfloat16().t()).float()
    self_lg = raw[torch.arange(n), probe_ids]
    return float((self_lg - raw.mean(dim=-1)).mean().item())


def verify():
    torch.manual_seed(41)
    N, D, V = 13, 16, 43
    h = torch.randn(N, D, dtype=torch.float32)
    W = torch.randn(V, D, dtype=torch.float32)
    bias = torch.linspace(-4.0, 5.0, V, dtype=torch.float32)
    bias -= bias.mean()
    tgt = torch.randint(0, V, (N,))
    w = torch.ones(N, dtype=torch.float32)
    w[-1] = 0.0
    inv_n = 1.0 / w.sum()
    for head_mode in ('linear', 'tanh30', 'asym23'):
        for b in (None, bias):
            out = torch.empty(N, V, dtype=torch.float32)
            loss = ce_chunk_custom(h, W, tgt, w, inv_n, out, head_mode, b)
            raw_ref = (h @ W.t()).detach().requires_grad_(True)
            lg_ref, _ = apply_head(raw_ref, head_mode, b)
            loss_ref = (F.cross_entropy(lg_ref, tgt, reduction='none') * w).sum()
            (g_ref,) = torch.autograd.grad(loss_ref * inv_n, raw_ref)
            assert torch.allclose(loss, loss_ref, atol=1e-5, rtol=1e-5), (head_mode, b is not None)
            assert (out - g_ref).abs().max().item() < 1e-6, (head_mode, b is not None)

    c_tiny = dict(
        INKLING_D64_CFG,
        vocab=96,
        hidden=32,
        inter=48,
        heads=2,
        kv_heads=1,
        head_dim=16,
        sliding_window_size=16,
        d_rel=8,
        rel_extent=16,
        loop_gate_rank=4,
        seq_len=32,
    )
    n5 = build_inkling_model(c_tiny, 7, indep_head=False, emb_sqrtD=False).eval()
    n6 = build_inkling_model(c_tiny, 7, indep_head=True, emb_sqrtD=False).eval()
    n7 = build_inkling_model(c_tiny, 7, indep_head=True, emb_sqrtD=True).eval()
    for (k1, p1), (k2, p2), (k3, p3) in zip(
        n5.layers.named_parameters(), n6.layers.named_parameters(), n7.layers.named_parameters()
    ):
        assert k1 == k2 == k3 and torch.equal(p1, p2) and torch.equal(p2, p3), k1
    assert torch.equal(n5.embed.weight, n6.embed.weight)
    assert torch.equal(n6.lm_head.weight, n7.lm_head.weight)

    probe = torch.randint(0, 96, (24,))
    cu = torch.tensor([0, 24], dtype=torch.int32)
    with torch.inference_mode():
        e6 = IM.rms_norm(n6.embed(probe), n6.embed_norm, c_tiny['eps']).float()
        e7 = IM.rms_norm(n7.embed(probe), n7.embed_norm, c_tiny['eps']).float()
        h6 = n6.hidden(probe, cu, 24).float()
        h7 = n7.hidden(probe, cu, 24).float()
    assert (e6 - e7).abs().max().item() < 5e-3
    assert F.cosine_similarity(h6, h7, dim=-1).min().item() > 0.90
    echo_clone = measure_t0_self_echo(n5, probe)
    echo_indep = measure_t0_self_echo(n6, probe)
    assert echo_clone > 1.0 and abs(echo_indep) < 0.5, (echo_clone, echo_indep)

    # Verify varlen packed repo evaluation matches per-window evaluation
    w1 = torch.randint(0, 96, (19,))
    w2 = torch.randint(0, 96, (27,))
    with torch.inference_mode():
        h_w1 = n6.hidden(w1, torch.tensor([0, 19], dtype=torch.int32), 19).float()
        h_w2 = n6.hidden(w2, torch.tensor([0, 27], dtype=torch.int32), 27).float()
        h_cat = n6.hidden(torch.cat([w1, w2]), torch.tensor([0, 19, 46], dtype=torch.int32), 27).float()
    assert (torch.cat([h_w1, h_w2]) - h_cat).abs().max().item() < 1e-4


def _train_arm_worker(task):
    seed, arm_name, arm_cfg, starts, bias_np, probe_np, repo_windows = task
    torch.set_num_threads(1)
    root = Path('/data/train')
    src = np.memmap(root / 'tokens.bin', mode='r', dtype=np.uint32)
    bias = torch.from_numpy(bias_np).float() if arm_cfg['use_bias'] else None
    head_mode = arm_cfg['head_mode']

    IT._ce_chunk_c = lambda h, W, tgt, w, inv_n, out: ce_chunk_custom(
        h, W, tgt, w, inv_n, out, head_mode, bias
    )

    net = build_inkling_model(INKLING_D64_CFG, seed, arm_cfg['indep_head'], arm_cfg['emb_sqrtD'])
    t0_echo = measure_t0_self_echo(net.eval(), torch.from_numpy(probe_np))
    net.train()
    init_head_fro = float(net.lm_head.weight.float().norm().item())
    init_emb_rms = float(net.embed.weight.float().pow(2).mean().sqrt().item())

    opt = IT.MuonH(net)
    gw = torch.zeros_like(net.lm_head.weight)
    weights = torch.ones(128, dtype=torch.float32)
    weights[-1] = 0.0
    cu = torch.tensor([0, 128], dtype=torch.int32)
    sha = hashlib.sha256()
    losses = []
    t0 = time.monotonic()

    for step, start in enumerate(starts):
        row = np.asarray(src[start:start + 128], dtype=np.int64)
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
    assert abs(final_head_fro - init_head_fro) / init_head_fro < 1e-4
    train_s = time.monotonic() - t0

    net.eval()
    t_eval = time.monotonic()
    W_bf16_t = net.lm_head.weight.bfloat16().t().contiguous()
    repo_scaled_bits = []
    with torch.inference_mode():
        for nb, npos, sel_len, cat_x_np, cu_np, max_n, j_all_np, y_all_np in repo_windows:
            x = torch.from_numpy(cat_x_np)
            cu_w = torch.from_numpy(cu_np)
            j = torch.from_numpy(j_all_np)
            y = torch.from_numpy(y_all_np)
            h = net.hidden(x, cu_w, max_n)
            raw = (h[j] @ W_bf16_t).float()
            lg, _ = apply_head(raw, head_mode, bias)
            s_bits = float(bpb._bits_of(lg, y).sum())
            seen = int(y.numel())
            assert seen == sel_len
            repo_scaled_bits.append(s_bits * npos / seen)
    eval_s = time.monotonic() - t_eval
    print(f's={seed} {arm_name} eval_done train_s={train_s:.1f} eval_s={eval_s:.1f}', flush=True)

    stats = dict(
        batch_sha256=sha.hexdigest(),
        seconds=train_s,
        eval_seconds=eval_s,
        first16=float(np.mean(losses[:16])),
        last16=float(np.mean(losses[-16:])),
        t0_self_logit_adv=t0_echo,
        init_emb_rms=init_emb_rms,
        init_head_fro=init_head_fro,
        final_head_fro=final_head_fro,
    )
    return arm_name, repo_scaled_bits, stats


def main():
    verify()
    if len(sys.argv) == 2 and sys.argv[1] == '--verify-only':
        print('VERIFY_OK', flush=True)
        return

    fixture, panel, out = map(lambda x: Path(x).resolve(), sys.argv[1:])
    out.mkdir()
    torch.set_num_threads(4)

    off = np.load(fixture / 'train/offsets.npy', allow_pickle=False)
    root = Path('/data/train')
    alloff = np.load(root / 'offsets.npy', allow_pickle=False)
    src = np.memmap(root / 'tokens.bin', mode='r', dtype=np.uint32)
    tf = fixture / 'tokenizer/tokenizer.json'
    tok = Tokenizer.from_file(str(tf))
    assert tok.get_vocab_size() <= INKLING_D64_CFG['vocab']

    offlens = np.maximum(0, off[:, 1] - off[:, 0] - 127)
    ends = offlens.cumsum()
    codec = SimpleNamespace(detokenize=lambda ids: tok.decode(ids, skip_special_tokens=False))
    docs = []
    rng_eval = np.random.default_rng(527)
    for idx in np.load(panel / 'eval_ids.npy', allow_pickle=False):
        lo, hi = alloff[idx]
        assert not np.any(off[:, 0] == lo) and src[hi - 1] == IM.EOS_ID
        text = codec.detokenize(src[lo:hi - 1].tolist())
        ids = tok.encode(text, add_special_tokens=False).ids
        assert codec.detokenize(ids) == text and IM.EOS_ID not in ids
        spans = score.tool_args_spans(text, score.tool_call_spans(text, score.assistant_spans(text)))
        offsets = decode_offsets(codec, ids, text)
        assert offsets is not None
        pos = np.flatnonzero(score.model_output_mask(text, offsets, spans))
        assert len(pos) > 0 and pos[0] > 0
        docs.append((
            ids,
            score.span_bytes(text, spans),
            len(pos),
            np.sort(rng_eval.choice(pos, min(len(pos), 32), replace=False)),
        ))

    refs = json.loads((HERE.parent / 'native-softcap-marginal/results.json').read_text())
    probe_np = np.asarray(docs[0][0][:64], dtype=np.int64)
    repo_windows = []
    for (ids, nb, npos, sel), old in zip(docs, refs[0]['per_repo_bytes_bits']):
        assert nb == old[0]
        xs, js, ys = [], [], []
        cu_list = [0]
        max_n = 0
        offset = 0
        for lo, hi, s, _ in bpb.plan(len(ids), 128, None, ids[0]):
            at = sel[(sel >= max(s, lo + 1)) & (sel < hi)]
            if not len(at):
                continue
            x_np = np.asarray(ids[lo:at[-1]], dtype=np.int64)
            j_np = np.asarray(at - lo - 1 + offset, dtype=np.int64)
            y_np = np.asarray([ids[i] for i in at], dtype=np.int64)
            xs.append(x_np)
            js.append(j_np)
            ys.append(y_np)
            offset += len(x_np)
            cu_list.append(offset)
            max_n = max(max_n, len(x_np))
        cat_x_np = np.concatenate(xs)
        cu_np = np.asarray(cu_list, dtype=np.int32)
        j_all_np = np.concatenate(js)
        y_all_np = np.concatenate(ys)
        assert len(y_all_np) == len(sel)
        repo_windows.append((nb, npos, len(sel), cat_x_np, cu_np, max_n, j_all_np, y_all_np))

    order = [name for name, _ in ARMS]
    param_info = IM.Inkling2Mini(INKLING_D64_CFG).param_counts()
    ctx = mp.get_context('spawn')

    for seed in (0, 1):
        rng = np.random.default_rng(seed + 481)
        g = rng.integers(ends[-1], size=128)
        ix = ends.searchsorted(g, side='right')
        starts = (off[ix, 0] + g - (ends[ix] - offlens[ix])).tolist()

        pairs = sample_pairs(src, off, set(), INKLING_D64_CFG['vocab'], seed + 8301)
        counts = np.bincount(pairs % INKLING_D64_CFG['vocab'], minlength=INKLING_D64_CFG['vocab'])
        bias_np = np.log1p(counts).astype(np.float32)
        bias_np -= bias_np.mean()

        expected_sha = refs[seed]['fit']['prebias_softcap']['batch_sha256']
        tasks = [(seed, name, cfg, starts, bias_np, probe_np, repo_windows) for name, cfg in ARMS]
        arm_bits, fit_stats = {}, {}
        with ProcessPoolExecutor(max_workers=len(ARMS), mp_context=ctx) as ex:
            for arm_name, repo_scaled_bits, st in ex.map(_train_arm_worker, tasks):
                assert st['batch_sha256'] == expected_sha, (arm_name, st['batch_sha256'], expected_sha)
                arm_bits[arm_name] = repo_scaled_bits
                fit_stats[arm_name] = st

        per = []
        for r_idx, repo_item in enumerate(repo_windows):
            nb = repo_item[0]
            per.append([nb, *[arm_bits[name][r_idx] for name, _ in ARMS]])

        p = np.array(per, dtype=np.float64)
        tot = p.sum(0)
        vals = tot[1:] / tot[0]
        boot = p[np.random.default_rng(52).integers(len(p), size=(10000, len(p)))].sum(1)
        contrasts = {}
        for cname, a, b in [
            ('unbiased_asym23_vs_stock', 1, 2),
            ('biased_uncapped_vs_stock', 1, 3),
            ('tanh30_prebias_vs_biased', 3, 4),
            ('asym23_prebias_vs_biased', 3, 5),
            ('asym23_prebias_vs_unbiased_asym23', 2, 5),
            ('asym23_prebias_vs_tanh30_prebias', 4, 5),
            ('tanh30_prebias_vs_stock', 1, 4),
            ('asym23_prebias_vs_stock', 1, 5),
            ('asym23_indep_vs_asym23_prebias', 5, 6),
            ('asym23_sqrtD_vs_asym23_indep', 6, 7),
            ('asym23_indep_sqrtD_vs_asym23_prebias', 5, 7),
            ('tanh30_indep_vs_tanh30_prebias', 4, 8),
            ('tanh30_sqrtD_vs_tanh30_indep', 8, 9),
            ('tanh30_indep_sqrtD_vs_tanh30_prebias', 4, 9),
            ('tanh30_indep_sqrtD_vs_stock', 1, 9),
            ('asym23_indep_sqrtD_vs_stock', 1, 7),
        ]:
            d = (boot[:, b] - boot[:, a]) / boot[:, 0]
            contrasts[cname] = dict(
                delta=float(vals[b - 1] - vals[a - 1]),
                interval=np.quantile(d, [0.025, 0.975]).tolist(),
                wins=int((p[:, b] < p[:, a]).sum()),
            )

        res = dict(
            seed=seed,
            steps=len(starts),
            input_positions=len(starts) * 128,
            config={k: v for k, v in INKLING_D64_CFG.items() if isinstance(v, (int, float, bool, str))},
            param_counts=param_info,
            order=order,
            arms=ARM_DICT,
            bpb=vals.tolist(),
            contrasts=contrasts,
            fit=fit_stats,
            per_repo_bytes_bits=per,
        )
        (out / f'{seed}.json').write_text(json.dumps(res, indent=2) + '\n')
        print(seed, vals.tolist(), contrasts, flush=True)


if __name__ == '__main__':
    main()
