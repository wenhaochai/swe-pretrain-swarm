"""Full-loss parent run_arm_seed, with treatment and observation points only.
Copied from sr-50/inkling12-gains-ctx384@4ed22ecf1; uses its unmodified readout,
CPU dispatch, optimizer, norm-SWA and evaluation. No historical training entrypoint.
"""
import run as R
from run import torch, np, M, O, math, time, hashlib, F, readout, build_norm_swa_sd, eval_tool_args_bpb
import split_mask as verify

def run_arm_seed(arm_name: str, cfg_extra: dict, seed: int, ctok, pb_lens, w_train, w_eval, steps: int, checkpoint_study=None):
    t0 = time.perf_counter()
    torch.manual_seed(1337 + seed)
    V = ctok.vocab_size
    eos_id = int(ctok.eos_id)
    seq_len = len(w_train[0][0])
    cfg = dict(
        M.CONFIG,
        vocab=V,
        bos_id=int(ctok.bos_id),
        eos_id=eos_id,
        hidden=64,
        inter=192,
        layers=12,
        heads=4,
        kv_heads=2,
        head_dim=16,
        seq_len=seq_len,
        sliding_window_size=32,
        d_rel=8,
        rel_extent=32,
        qk_l2_clip_threshold=round(2.0 * math.sqrt(16), 6),
        rel_l2_clip_threshold=round(2.0 * math.sqrt(8), 6),
        sconv_kernel_size=4,
        loop_num_passes=3,
        loop_start=3,
        loop_end=9,
        n_layers_per_attn_res_block=3,
        loop_gate_rank=16,
        checkpoint_loop=False,
        head_bias=False,
        emb_sqrtD=False,
    )
    cfg.update(cfg_extra)
    bias_mode = cfg.pop("bias_mode", "none")
    capped = cfg.pop("capped", False)
    prior = None
    if bias_mode == "train_unigram":
        counts = np.bincount(np.concatenate([arr[1:n] for arr,n,_ in w_train]), minlength=V) + 1
        prior = torch.tensor(np.log(counts / counts.sum()), dtype=torch.float32)
    m = M.Inkling2Mini(cfg)
    m.init_weights(1337 + seed)
    assert arm_name in verify.KEY and steps == 100 and checkpoint_study is None
    ref = verify.freeze(m, arm_name)
    init_report = verify.state_hash(m)
    trace = {}
    supervision = hashlib.sha256()
    opt = O.ShardedInklingMuonH(m, rank=0, world=1, mom_warm_steps=12)

    verify.guard(m,opt,ref)
    rng = np.random.RandomState(10000 + seed)
    batch_wins = 2
    base_lr_m = 0.024
    base_lr_a = 0.0080
    warmup = 8
    wsd_start = int(0.75 * steps)
    swa_start = int(0.78 * steps)
    swa_sum = None
    swa_n = 0

    sample_hash=hashlib.sha256(); sampled_args=0
    train0 = time.perf_counter()
    m.train()
    for s in range(1, steps + 1):
        idx = rng.randint(0, len(w_train), size=batch_wins)
        flat_np = np.concatenate([w_train[i][0] for i in idx])
        cu = torch.arange(0, (batch_wins + 1) * seq_len, seq_len, dtype=torch.int32)
        sample_hash.update(flat_np.astype('<i8').tobytes()); sample_hash.update(idx.astype('<i8').tobytes())
        for i in idx:
            pos=w_train[i][2]; sample_hash.update(pos.astype('<i8').tobytes()); sampled_args+=len(pos)
        ids = torch.from_numpy(flat_np).long()

        # Build causal loss weights (w_args=1.0, context=0.28, pad=0.0 matching train.py inductive bias)
        pred_pos, tgt_toks, wts = [], [], []
        for bi, wi in enumerate(idx):
            arr, valid_len, arg_pos = w_train[wi]
            base = bi * seq_len
            w_loc = np.full(valid_len - 1, 0.28, dtype=np.float32)
            w_loc[arg_pos - 1] = 1.00
            pred_pos.append(np.arange(base, base + valid_len - 1, dtype=np.int64))
            tgt_toks.append(arr[1:valid_len])
            wts.append(w_loc)
        p_t = torch.from_numpy(np.concatenate(pred_pos)).long()
        y_t = torch.from_numpy(np.concatenate(tgt_toks)).long()
        w_t = torch.from_numpy(np.concatenate(wts)).float()

        supervision.update(y_t.numpy().astype('<i8').tobytes()); supervision.update(w_t.numpy().astype('<f4').tobytes())
        if s <= warmup:
            mult = s / warmup
            cd_frac = 0.0
        elif s <= wsd_start:
            mult = 1.0
            cd_frac = 0.0
        else:
            cd_frac = (s - wsd_start) / max(1, steps - wsd_start)
            mult = 1.0 - (1.0 - 0.02) * cd_frac

        opt.zero_grads()
        h = m.hidden(ids, cu, seq_len).float()
        w_head = opt.head_act_pad[:V].detach().float().requires_grad_(True)
        logits = readout(h.index_select(0, p_t), w_head, prior, capped)
        loss_vec = F.cross_entropy(logits, y_t, reduction="none")
        loss = (loss_vec * w_t).sum() / w_t.sum()
        loss.backward()
        grad = verify.gradients(m, ref)
        if s in (1, 50, 100):
            trace[str(s)] = {'gain_grad_max': grad}
        if s == 1:
            trace['1']['common_backward_sha256'] = verify.backward_hash(m, h, logits, loss, w_head.grad)
        opt.step(base_lr_m * mult, base_lr_a * mult, w_head.grad, [], mom_cd_frac=cd_frac)

        verify.guard(m,opt,ref)
        if s in (1, 50, 100):
            trace[str(s)]['gain_move_from_init'] = verify.movement(m, ref)
        if s in (1, 25, 50, 75, steps):
            print(f"[step] {arm_name} seed={seed} {s}/{steps} train_s={time.perf_counter()-train0:.3f}", flush=True)
        if checkpoint_study is not None:
            checkpoint_study.snapshot(s, opt)
        elif s >= swa_start and (s - swa_start) % 4 == 0:
            opt.sync_fp32_to_model()
            cur_sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
            if swa_sum is None:
                swa_sum = cur_sd
            else:
                for k in swa_sum:
                    swa_sum[k].add_(cur_sd[k])
            swa_n += 1

    train_s = time.perf_counter() - train0
    if checkpoint_study is not None:
        return checkpoint_study.evaluate(seed, train_s, m, opt, pb_lens)
    eval0 = time.perf_counter()
    opt.sync_fp32_to_model()
    raw_sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
    if swa_n > 0:
        avg_sd = {k: v / swa_n for k, v in swa_sum.items()}
        swa_sd = build_norm_swa_sd(avg_sd, raw_sd)
        m.load_state_dict(swa_sd, strict=True)
    assert swa_n == 6 and opt.t == 100
    verify.guard(m,opt,ref)
    # Test trained SWA weights: change future within document 2 and all of document 1.
    with torch.no_grad():
        x = torch.from_numpy(np.concatenate([w_train[0][0], w_train[1][0]])); cu = torch.tensor([0,seq_len,2*seq_len],dtype=torch.int32)
        cut=seq_len+211
        base=m.hidden(x,cu,seq_len)[seq_len:cut].float(); iso={}
        for label, sl in [('cross_document',slice(0,seq_len)),('future',slice(cut,None))]:
            z=x.clone(); z[sl]=(z[sl]+1)%V
            alt=m.hidden(z,cu,seq_len)[seq_len:cut].float()
            iso[label]=float(((base-alt) @ m.lm_head.weight.float().T).abs().max()); assert iso[label]<=1e-3
        diff=max(iso.values())
    arg, all_bpb = eval_tool_args_bpb(m, w_eval, pb_lens, prior, capped)
    assert math.isfinite(arg) and math.isfinite(all_bpb)
    return dict(initialization_sha256=init_report, trace=trace, frozen_names=sorted(ref), swa_gain_move=verify.movement(m,ref), supervision_hash=supervision.hexdigest(), guard_checks=102, swa_n=swa_n, isolation=iso, arm=arm_name, seed=seed, steps=steps, causal_max_logit_diff=diff, swa_arg=arg, swa_all=all_bpb,
                train_s=train_s, eval_and_sync_s=time.perf_counter()-eval0,
                total_s=time.perf_counter()-t0, sample_hash=sample_hash.hexdigest(), sampled_arg_tokens=sampled_args, n_params=sum(p.numel() for p in m.parameters()))

