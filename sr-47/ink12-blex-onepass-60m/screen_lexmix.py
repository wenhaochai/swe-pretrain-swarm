"""12L one-pass Inkling CPU screen: learned boundary projections versus the same model without them."""
import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

_DEV_ACCESS = []


def _audit_no_dev(event, args):
    if event in ("open", "os.listdir", "os.scandir", "os.stat"):
        p = args[0] if args else ""
        if isinstance(p, (str, bytes)):
            s = p.decode("utf-8", "ignore") if isinstance(p, bytes) else p
            norm = os.path.normpath(s)
            if norm == "/data/dev" or norm.startswith("/data/dev/") or norm == "/data":
                _DEV_ACCESS.append((event, s))
                raise RuntimeError(f"FORBIDDEN access: {event} -> {s}")


sys.addaudithook(_audit_no_dev)

import collections
import concurrent.futures as cf
import importlib.util
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)


from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / 'recipe'))
import train as TR
import model as M
import optim_zero1 as OZ
import source_bytes as SB


def epoch_crops(docs, epoch, T, eos, base_bos):
    seqs = []
    for ids, roles, h in docs:
        n = len(ids)
        w = 0
        if n > T:
            nw = (n - T + T//2 - 1)//(T//2) + 1
            w = (h + epoch) % nw
        lo = min(w * (T//2), max(0, n-T)); length = min(T,n)
        buf = np.full(T,base_bos, dtype=np.int64); buf[:length] = ids[lo:lo+length]
        tags = np.zeros(T,dtype=np.uint8); tags[:length] = roles[lo:lo+length]
        elig = np.zeros(T,dtype=bool); elig[T//4 if w else 1:length] = True
        TR._pad_tail_2048(buf,length,T,eos); seqs.append((buf,tags,elig))
    return seqs


def build_cfg(base_cfg: dict, layers: int, passes: int, block_sz: int):
    cfg = dict(base_cfg)
    cfg["layers"] = layers
    cfg["loop_num_passes"] = passes
    cfg["n_layers_per_attn_res_block"] = block_sz
    cfg["loop_start"] = block_sz
    cfg["loop_end"] = max(2 * block_sz, layers - block_sz)
    return cfg


@torch.no_grad()
def eval_tool_args_bpb(mdl, val_batches, pb_lens, eos_id: int) -> float:
    mdl.eval()
    W = mdl.lm_head.weight.float()
    tot_nll = 0.0
    tot_bytes = 0
    for ids_2d, tgt_1d, arg_mask_1d in val_batches:
        cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)
        h = mdl.hidden(ids_2d.reshape(-1), cu, mx).float()
        idx = torch.nonzero(arg_mask_1d, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            continue
        logits = F.linear(h.index_select(0, idx), W)
        tgt_sel = tgt_1d.index_select(0, idx)
        tot_nll += float(F.cross_entropy(logits, tgt_sel, reduction="sum").item())
        tot_bytes += int(pb_lens[tgt_sel.numpy()].sum())
    mdl.train()
    return tot_nll / (tot_bytes * math.log(2.0))


def run_arm_seed(base_cfg, train_seqs, disc_batches, conf_batches, pb_lens, eos_id,
                 layers: int, passes: int, block_sz: int, steps: int, lexmix, seed: int, B: int = 4):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    cfg = build_cfg(base_cfg, layers=layers, passes=passes, block_sz=block_sz)
    cfg["lexmix_mode"] = "boundary8" if lexmix else "none"
    mdl = M.Inkling2Mini(cfg)
    mdl.init_weights(seed)
    mdl.train()
    opt = OZ.ShardedInklingMuonH(mdl, rank=0, world=1, horizon_b2=True, mom_warm_steps=20, emb_wd=0.01)

    base_scale = (512.0 / float(cfg["hidden"])) ** 0.5
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale

    w_lut = torch.tensor([0.04, 0.04, 0.08, 0.02, 0.45, 0.85, 1.18, 1.32, 0.35], dtype=torch.float32)
    rng = np.random.default_rng(seed + 4242)
    docs = train_seqs
    epoch = 0
    train_seqs = epoch_crops(docs,epoch,cfg["seq_len"],eos_id,cfg["bos_id"])
    n_seq = len(train_seqs)
    perm = rng.permutation(n_seq)
    cursor = 0

    for step in range(1, steps + 1):
        if cursor + B > len(perm):
            epoch += 1
            train_seqs = epoch_crops(docs,epoch,cfg["seq_len"],eos_id,cfg["bos_id"])
            perm = rng.permutation(n_seq)
            cursor = 0
        batch_idx = perm[cursor:cursor + B]
        cursor += B

        ids_np = np.stack([train_seqs[i][0] for i in batch_idx], axis=0)
        cats_np = np.stack([train_seqs[i][1] for i in batch_idx], axis=0)
        elig_np = np.stack([train_seqs[i][2] for i in batch_idx], axis=0)
        tgt_1d, cat_tgt, valid = TR.build_dense_targets(ids_np, cats_np, elig_np, eos_id)

        ids_2d = torch.from_numpy(ids_np).long()
        cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)
        tgt_t = torch.from_numpy(tgt_1d).long()
        cat_t = torch.from_numpy(cat_tgt).long()
        val_f = torch.from_numpy(valid).float()

        t_frac = (step - 0.5) / float(steps)
        lr_cur, af_cur, mom_cd = TR.clock_wsd_schedule(
            step=step, t_frac=t_frac, peak_lr=peak_lr, warmup_steps=8,
            wsd_decay=0.22, min_lr_frac=0.06, anneal_start=0.55, anneal_min=0.15,
            mom_cooldown=True, batch_mult=1.0, stage_steps=step,
        )
        adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))

        w_cur = w_lut.clone()
        w_cur[[0, 1, 2, 3, 4, 5, 8]] *= af_cur
        w_tok = w_cur.index_select(0, cat_t) * val_f
        w_sum = w_tok.sum().clamp(min=1.0)

        opt.zero_grads()
        h = mdl.hidden(ids_2d.reshape(-1), cu, mx)
        W_act = opt.head_act.detach().requires_grad_(True)
        logits = F.linear(h, W_act)
        nll = F.cross_entropy(logits.float(), tgt_t, reduction="none")
        loss = (nll * w_tok).sum() / w_sum
        loss.backward()

        opt.step(lr_cur, adam_lr_cur, W_act.grad.float(), [], mom_cd_frac=mom_cd, batch_mult=1.0)

    opt.sync_fp32_to_model()
    bpb_disc = eval_tool_args_bpb(mdl, disc_batches, pb_lens, eos_id)
    bpb_conf = eval_tool_args_bpb(mdl, conf_batches, pb_lens, eos_id)
    return bpb_disc, bpb_conf


def build_packed_sequences(doc_list, toks_list, cats_list, T: int, bos_id: int, eos_id: int):
    seqs = []
    for ids, cats in zip([toks_list[i] for i in doc_list], [cats_list[i] for i in doc_list]):
        L = len(ids)
        arg_pos = np.flatnonzero((cats == 6) | (cats == 7))
        if len(arg_pos) > 0:
            starts = sorted({max(0, int(p) - (3 * T // 4)) for p in arg_pos[::max(1, len(arg_pos) // 3)]})
        else:
            starts = [0]
        for s0 in starts[:3]:
            s1 = min(L, s0 + T)
            if s1 - s0 < 24:
                continue
            buf_ids = np.full(T, bos_id, dtype=np.int64)
            buf_cats = np.zeros(T, dtype=np.uint8)
            buf_elig = np.zeros(T, dtype=bool)
            wlen = s1 - s0
            buf_ids[:wlen] = ids[s0:s1]
            sf = 1 if s0 == 0 else min(16, wlen // 4)
            if sf < wlen:
                buf_elig[sf:wlen] = True
                buf_cats[sf:wlen] = cats[s0 + sf:s1]
            TR._pad_tail_2048(buf_ids, wlen, T, eos_id)
            seqs.append((buf_ids, buf_cats, buf_elig))
    return seqs


def make_val_batches(seqs, eos_id: int, B: int = 8):
    batches = []
    for i in range(0, len(seqs), B):
        chunk = seqs[i:i + B]
        ids_np = np.stack([x[0] for x in chunk], axis=0)
        cats_np = np.stack([x[1] for x in chunk], axis=0)
        elig_np = np.stack([x[2] for x in chunk], axis=0)
        tgt_1d, cat_tgt, valid = TR.build_dense_targets(ids_np, cats_np, elig_np, eos_id)
        arg_mask = valid & ((cat_tgt == 6) | (cat_tgt == 7))
        if np.any(arg_mask):
            batches.append((
                torch.from_numpy(ids_np).long(),
                torch.from_numpy(tgt_1d).long(),
                torch.from_numpy(arg_mask),
            ))
    return batches


def matched_histories(doc_ids, toks, cats, eos, pb_lens):
    # One complete 512-token window per session. Score only the last 64 targets
    # in both views, including their preceding tokens in the short view.
    short, long = [], []
    for i in doc_ids:
        ids, tags = toks[i], cats[i]
        starts = np.arange(0, len(ids) - 511, 64)
        viable = [s for s in starts if np.isin(tags[s+448:s+512], [6, 7]).any()]
        if not viable:
            continue
        s = viable[len(viable)//2]
        eligible = np.arange(512) >= 448
        row = (ids[s:s+512], tags[s:s+512], eligible)
        long.append(row)
        short.append(tuple(x[-128:] for x in row))
    a, b = (make_val_batches(panel, eos, B=2) for panel in (short, long))
    target = lambda batches: torch.cat([y[m] for _, y, m in batches])
    ta, tb = target(a), target(b)
    assert len(ta) and torch.equal(ta, tb)
    print('matched windows/targets/bytes:', len(long), len(ta), int(pb_lens[ta.numpy()].sum()), flush=True)
    return a, b


_GLOBAL_DATA = None


def _worker_seed_arm(task):
    arm_name, layers, passes, block_sz, steps, lexmix, seed = task
    t0 = time.perf_counter()
    base_cfg, train_seqs, disc_batches, conf_batches, pb_lens, eos_id = _GLOBAL_DATA
    d_bpb, c_bpb = run_arm_seed(
        base_cfg, train_seqs, disc_batches, conf_batches, pb_lens, eos_id,
        layers=layers, passes=passes, block_sz=block_sz, steps=steps, lexmix=lexmix, seed=seed,
    )
    dt = time.perf_counter() - t0
    return arm_name, seed, d_bpb, c_bpb, dt, len(_DEV_ACCESS)


def main():
    global _GLOBAL_DATA
    t_start = time.perf_counter()
    train_dir = "/data/train"
    tok_path = "/data/tokenizer/tokenizer.json" if os.path.isfile("/data/tokenizer/tokenizer.json") else "/data/tokenizer.json"
    src_toks, src_offs = TR.load_source_tokens(train_dir)
    src_dec = TR.SourceDecoder(tok_path)

    pb_fast = SB.PackedBytes(src_dec.pb)
    # Hold out entire inferred repositories before fitting even the tokenizer.
    generator = np.random.default_rng(471103)
    candidates = generator.choice(len(src_offs), min(480, len(src_offs)), replace=False)
    repo_of = {}
    for idx in candidates:
        lo, hi = map(int, src_offs[idx]); lo += int(src_toks[lo] == src_dec.bos_id)
        repo = TR._extract_repo_hash_str(pb_fast.text(src_toks[lo:min(hi,lo+8192)]))
        if repo:
            repo_of[int(idx)] = repo
    repos = np.array(sorted(set(repo_of.values())), dtype=np.uint64)
    generator.shuffle(repos)
    assert len(repos) >= 128
    discovery, confirmation = set(map(int,repos[:32])), set(map(int,repos[32:64]))
    fit_idx = [i for i,r in repo_of.items() if r not in discovery and r not in confirmation]
    ctok = TR.fit_copy_tokenizer(
        src_toks, src_offs[fit_idx], src_dec,
        target_vocab=4096, fit_docs=96, seed=1337, slice_toks=2048, max_mb=6.0, tc_frac=0.10,
    )
    pb_fast = SB.PackedBytes(src_dec.pb)
    tagger = TR.ToolArgsTokenTagger(ctok)
    pb_lens = np.asarray(ctok.pb_lens, dtype=np.int64)

    cand_idxs = list(repo_of)
    toks_list, cats_list, repo_hashes, has_args = [], [], [], []
    for idx in cand_idxs:
        slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
        has_bos = (shi > slo) and (int(src_toks[slo]) == src_dec.bos_id)
        has_eos = (shi > slo + int(has_bos)) and (int(src_toks[shi - 1]) == src_dec.eos_id)
        lo, hi = slo + int(has_bos), min(shi - int(has_eos), slo + 8192)
        if hi <= lo + 32:
            continue
        s = pb_fast.text(src_toks[lo:hi])
        rh = TR._extract_repo_hash_str(s)
        if not rh:
            continue
        ids_body = ctok.encode(s)
        arr = np.empty(len(ids_body) + int(has_bos) + int(has_eos), dtype=np.int64)
        p = 0
        if has_bos:
            arr[0] = ctok.bos_id
            p = 1
        arr[p:p + len(ids_body)] = ids_body
        p += len(ids_body)
        if has_eos:
            arr[p] = ctok.eos_id
        ids_no_eos = arr[:-1] if has_eos else arr
        c_arr = tagger.tag_session_slice(ids_no_eos, 0, len(arr))
        toks_list.append(arr)
        cats_list.append(c_arr)
        repo_hashes.append(rh)
        has_args.append(int(np.sum((c_arr == 6) | (c_arr == 7))) >= 12)

    by_repo = collections.defaultdict(list)
    for i, rh in enumerate(repo_hashes):
        by_repo[rh].append(i)

    val_disc_docs, val_conf_docs, train_docs = [], [], []
    for repo, docs in by_repo.items():
        if repo in discovery or repo in confirmation:
            dest = val_disc_docs if repo in discovery else val_conf_docs
            dest.extend([i for i in docs if has_args[i]][:2])
        else:
            train_docs.extend(docs)
    assert set(repo_hashes[i] for i in train_docs) == set(repo_of[i] for i in fit_idx)
    assert len(val_disc_docs) >= 12 and len(val_conf_docs) >= 12

    T = 128
    train_seqs = [(toks_list[i], cats_list[i], int(TR._hash64_nonzero(toks_list[i][:200].tobytes())) & 0x7fffffff) for i in train_docs]
    disc_seqs = build_packed_sequences(val_disc_docs, toks_list, cats_list, T, ctok.bos_id, ctok.eos_id)
    conf_seqs = build_packed_sequences(val_conf_docs, toks_list, cats_list, T, ctok.bos_id, ctok.eos_id)
    disc_batches = make_val_batches(disc_seqs, ctok.eos_id)
    conf_batches = make_val_batches(conf_seqs, ctok.eos_id)

    base_cfg = dict(
        M.CONFIG,
        vocab=ctok.vocab_size,
        bos_id=ctok.bos_id,
        eos_id=ctok.eos_id,
        hidden=64,
        inter=192,
        layers=18,
        heads=4,
        kv_heads=2,
        head_dim=16,
        seq_len=T,
        sliding_window_size=32,
        d_rel=16,
        rel_extent=64,
        qk_l2_clip_threshold=round(2.0 * math.sqrt(16), 6),
        rel_l2_clip_threshold=round(2.0 * math.sqrt(16), 6),
        sconv_kernel_size=4,
        loop_num_passes=1,
        loop_start=3,
        loop_end=15,
        n_layers_per_attn_res_block=3,
        loop_gate_rank=16,
        checkpoint_loop=False,
        split_checkpoint_loop=False,
        emb_drop=0.0,
    )

    panel_cross = '--panel-cross' in sys.argv
    if '--matched-history' in sys.argv or panel_cross:
        short, long = matched_histories(val_conf_docs, toks_list, cats_list, ctok.eos_id, pb_lens)
        # Cross the target selection at fixed context, weights and training seeds.
        panels = (conf_batches, short) if panel_cross else (short, long)
        labels = ('original128', 'tail128') if panel_cross else ('T128', 'T512')
        for label, panel in zip(labels, panels):
            targets = torch.cat([y[mask] for _, y, mask in panel])
            print(label, 'targets', len(targets), 'bytes', int(pb_lens[targets.numpy()].sum()), flush=True)
        _GLOBAL_DATA = (base_cfg, train_seqs, *panels, pb_lens, ctok.eos_id)
        # All four independent fits run together; no more than four CPU workers.
        tasks = [(name, 12, 1, 3, 144, flag, s) for s in (11, 23)
                 for name, flag in [('ctrl', False), ('lex', True)]]
        with cf.ProcessPoolExecutor(max_workers=4) as ex:
            for name,s,short_bpb,long_bpb,dt,da in ex.map(_worker_seed_arm,tasks):
                assert da == 0
                print(f'{name} seed={s} {labels[0]}={short_bpb:.6f} {labels[1]}={long_bpb:.6f} seconds={dt:.1f}', flush=True)
        assert not _DEV_ACCESS
        return
    _GLOBAL_DATA = (base_cfg, train_seqs, disc_batches, conf_batches, pb_lens, ctok.eos_id)

    arms = [("U12_ctrl", 12, 1, 3, 144, False), ("U12_lexmix", 12, 1, 3, 144, True)]
    if "--treatment-only" in sys.argv:
        arms = [arm for arm in arms if arm[-1]]
    seeds = [0, 1, 2, 3]
    print("train/discovery/confirmation repos:", *(len({repo_hashes[i] for i in ds}) for ds in (train_docs,val_disc_docs,val_conf_docs)), flush=True)
    results = {}
    for arm_name, layers, passes, block_sz, steps, lexmix in arms:
        tasks = [(arm_name, layers, passes, block_sz, steps, lexmix, s) for s in seeds]
        arm_res = {}
        with cf.ProcessPoolExecutor(max_workers=4) as ex:
            for _, s, d_bpb, c_bpb, dt, da in ex.map(_worker_seed_arm, tasks):
                assert da == 0, f"Forbidden dev access in worker seed {s}!"
                arm_res[s] = (d_bpb, c_bpb, dt)
                print(f"  seed={s} arm={arm_name:<17s} disc_bpb={d_bpb:.5f} conf_bpb={c_bpb:.5f} panel_mean={(d_bpb+c_bpb)/2:.5f} ({dt:.1f}s)", flush=True)
        results[arm_name] = arm_res

        disc_s01 = 0.5 * (arm_res[0][0] + arm_res[1][0])
        conf_s23 = 0.5 * (arm_res[2][1] + arm_res[3][1])
        all4_panel_mean = float(np.mean([0.5 * (arm_res[s][0] + arm_res[s][1]) for s in seeds]))

        ref_name = "U18_ctrl" if layers == 18 else "U12_ctrl"
        if ref_name not in results:
            continue
        ref = results[ref_name]
        d_disc = disc_s01 - 0.5 * (ref[0][0] + ref[1][0])
        d_conf = conf_s23 - 0.5 * (ref[2][1] + ref[3][1])
        d_all4 = all4_panel_mean - float(np.mean([0.5 * (ref[s][0] + ref[s][1]) for s in seeds]))
        wins = sum(1 for s in seeds if (arm_res[s][0] + arm_res[s][1]) < (ref[s][0] + ref[s][1]))
        print(
            f"  >> SUMMARY arm={arm_name:<17s} vs {ref_name}: "
            f"s01_disc={disc_s01:.5f} ({d_disc:+.5f}) | s23_conf={conf_s23:.5f} ({d_conf:+.5f}) | "
            f"4seed_panel_mean={all4_panel_mean:.5f} ({d_all4:+.5f}) [wins={wins}/4]",
            flush=True,
        )

    assert len(_DEV_ACCESS) == 0, f"Forbidden dev access: {_DEV_ACCESS}"
    print(f"\n[done] total_sec={time.perf_counter() - t_start:.1f}s dev_access={len(_DEV_ACCESS)}", flush=True)


if __name__ == "__main__":
    main()
