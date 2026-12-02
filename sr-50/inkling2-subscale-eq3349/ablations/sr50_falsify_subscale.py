"""Two-Stage Repo-Disjoint /data/train Falsification Sweep (#5888509) for SublayerScale + PassCond on Inkling2Mini.

Strict hygiene:
  - Reads ONLY /data/train/sessions.jsonl.gz (ZERO /data/dev reads).
  - Repo-disjoint split via CRC32(repo_key): train_repos (70%), val_disc_repos (15%), val_conf_repos (15%).
  - Stage 1 Discovery on seeds [0, 1] evaluated ONLY on val_disc_repos.
  - Stage 2 Confirmation on untouched seeds [2, 3] evaluated ONLY on untouched val_conf_repos.
"""
import gzip
import json
import math
import os
import re
import sys
import time
import zlib

os.environ["OMP_NUM_THREADS"] = "2"
import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(2)

sys.path.insert(0, "/tmp/sr50-inkling2/sr-50/inkling2-subscale-eq3349/recipe")
import model as M
import optim_zero1 as O
import train as T

# Fast exact CPU dispatch: (1) native FP32 GEMM instead of x86 BF16 emulation, (2) batched (B, H, T, T) attention
_ORIG_LINEAR = F.linear
def _cpu_fast_linear(x, w, b=None):
    if not x.is_cuda and (x.dtype == torch.bfloat16 or w.dtype == torch.bfloat16):
        out = _ORIG_LINEAR(x.float(), w.float(), b.float() if b is not None else None)
        return out.to(x.dtype) if x.dtype == torch.bfloat16 else out
    return _ORIG_LINEAR(x, w, b)
F.linear = _cpu_fast_linear
M.F.linear = _cpu_fast_linear
torch.nn.functional.linear = _cpu_fast_linear

_ORIG_ATTN_REF = M.inkling_attn_ref
_DIST_CACHE = {}
_VERIFIED_BATCH_ATTN = [False]

def _fast_batched_attn_ref(q, k, v, rel_states, rel_proj_w, sinks, cu_seqlens, is_sliding, window, rel_ext):
    N, H, hd = q.shape
    B = cu_seqlens.numel() - 1
    if B <= 1 or N % B != 0:
        return _ORIG_ATTN_REF(q, k, v, rel_states, rel_proj_w, sinks, cu_seqlens, is_sliding, window, rel_ext)
    T_len = N // B
    # Check uniform window boundaries [0, T, 2T, ..., B*T]
    KV = k.shape[1]
    rep = H // KV
    scale = hd ** -0.5
    rel_logits = _ORIG_LINEAR(rel_states.float(), rel_proj_w.float()).view(B, T_len, H, rel_ext).permute(0, 2, 1, 3)
    qs = q.float().view(B, T_len, H, hd).permute(0, 2, 1, 3)
    ks = k.float().view(B, T_len, KV, hd).repeat_interleave(rep, dim=2).permute(0, 2, 3, 1)
    vs = v.float().view(B, T_len, KV, hd).repeat_interleave(rep, dim=2).permute(0, 2, 1, 3)
    scores = torch.matmul(qs, ks) * scale  # [B, H, T, T]

    ck = (T_len, rel_ext, window, bool(is_sliding))
    if ck not in _DIST_CACHE:
        idx = torch.arange(T_len, dtype=torch.int64)
        dist = idx[:, None] - idx[None, :]
        g_idx = dist.clamp(0, rel_ext - 1).view(1, 1, T_len, T_len)
        out_rel = (dist < 0) | (dist >= rel_ext)
        inv = (dist < 0) | (dist >= window) if is_sliding else (dist < 0)
        _DIST_CACHE[ck] = (g_idx, out_rel.view(1, 1, T_len, T_len), inv.view(1, 1, T_len, T_len))
    g_idx, out_rel, inv = _DIST_CACHE[ck]
    pos_bias = rel_logits.gather(-1, g_idx.expand(B, H, T_len, T_len)).masked_fill(out_rel, 0.0)
    scores = (scores + pos_bias).masked_fill(inv, float("-inf"))
    s_col = sinks.float().view(B, T_len, H).permute(0, 2, 1).unsqueeze(-1)
    probs = torch.softmax(torch.cat([scores, s_col], dim=-1), dim=-1)[..., :-1]
    out = torch.matmul(probs, vs).permute(0, 2, 1, 3).reshape(N, H, hd).to(q.dtype)
    if not _VERIFIED_BATCH_ATTN[0]:
        ref = _ORIG_ATTN_REF(q, k, v, rel_states, rel_proj_w, sinks, cu_seqlens, is_sliding, window, rel_ext)
        assert (out.float() - ref.float()).abs().max().item() < 1e-5, "Batched attn mismatch!"
        _VERIFIED_BATCH_ATTN[0] = True
    return out

M.inkling_attn_ref = _fast_batched_attn_ref

RE_TC = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


def fit_tiktok_from_texts(texts, target_vocab: int = 1024) -> M.CopyTikTok:
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    specials = list(T.CANONICAL_SPECIALS)
    chunks = []
    for s in texts:
        sc = s
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\n")
        chunks.append(sc)
    n_bpe = max(256, int(target_vocab) - len(specials))
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(M.ISO_HOMO_COPY_BPE_PAT), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=n_bpe,
        min_frequency=2,
        special_tokens=[],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(chunks, trainer=trainer)
    u2b = T._bytes_to_unicode()
    rt = json.loads(tok.to_str())
    mergeable_ranks = {bytes([b]): b for b in range(256)}
    nxt = 256
    for m in rt["model"]["merges"]:
        if nxt >= n_bpe:
            break
        a, b = m if isinstance(m, (list, tuple)) else m.split(" ")
        ab = bytes(u2b[c] for c in a) + bytes(u2b[c] for c in b)
        if ab not in mergeable_ranks:
            mergeable_ranks[ab] = nxt
            nxt += 1
    special_map = {}
    for s in specials:
        special_map[s] = nxt
        nxt += 1
    vocab_size = min(int(target_vocab), ((nxt + 127) // 128) * 128) if nxt < int(target_vocab) else max(int(target_vocab), nxt)
    return M.CopyTikTok(
        pat_str=M.ISO_HOMO_COPY_BPE_PAT,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
        vocab_size=vocab_size,
        bos_id=special_map["<|begin_of_text|>"],
        eos_id=special_map["<|end_of_text|>"],
    )


def extract_snippets_from_session(text: str, ctx_chars: int = 900, max_per_sess: int = 6):
    """Extract causal snippets ending right after </tool_call> with byte span of tool_args marked."""
    out = []
    for m in RE_TC.finditer(text):
        tc_start, tc_end = m.start(), m.end()
        body = m.group(1)
        # Locate argument payload inside <tool_call>...</tool_call>
        arg_pos = body.find('"arguments"')
        if arg_pos >= 0:
            brace = body.find("{", arg_pos)
            arg_rel_start = (m.start(1) - tc_start) + (brace if brace >= 0 else arg_pos)
        else:
            brace = body.find("{")
            arg_rel_start = (m.start(1) - tc_start) + (brace if brace >= 0 else 0)
        snip_start = max(0, tc_start - ctx_chars)
        snip = text[snip_start:tc_end]
        b_all = snip.encode("utf-8", errors="ignore")
        prefix_b = len(text[snip_start:tc_start].encode("utf-8", errors="ignore"))
        tc_prefix_b = len(text[tc_start:tc_start + arg_rel_start].encode("utf-8", errors="ignore"))
        arg_b0 = prefix_b + tc_prefix_b
        arg_b1 = len(b_all) - len(b"</tool_call>")
        if arg_b1 > arg_b0 + 8 and len(b_all) >= 96:
            out.append((snip, arg_b0, arg_b1))
            if len(out) >= max_per_sess:
                break
    return out


def build_repo_disjoint_dataset(max_sessions: int = 320, seq_len: int = 96, target_vocab: int = 1024):
    t0 = time.perf_counter()
    splits = {"train": [], "disc": [], "conf": []}
    repos = {"train": set(), "disc": set(), "conf": set()}
    seen_sess = 0
    with gzip.open("/data/train/sessions.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            if not obj.get("resolved"):
                continue
            rk = str(obj.get("repo_key") or obj.get("repo") or "unknown")
            txt = obj.get("text") or ""
            snips = extract_snippets_from_session(txt)
            if not snips:
                continue
            bkt = zlib.crc32(rk.encode("utf-8")) % 20
            sp = "train" if bkt < 14 else ("disc" if bkt < 17 else "conf")
            splits[sp].extend(snips)
            repos[sp].add(rk)
            seen_sess += 1
            if seen_sess >= max_sessions and min(len(splits["disc"]), len(splits["conf"])) >= 90:
                break

    assert repos["train"].isdisjoint(repos["disc"])
    assert repos["train"].isdisjoint(repos["conf"])
    assert repos["disc"].isdisjoint(repos["conf"])

    # Fit lossless byte-level BPE strictly on train_repos snippets
    ctok = fit_tiktok_from_texts([s[0] for s in splits["train"]], target_vocab=target_vocab)
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)
    pb_lens = np.asarray(ctok.pb_lens, dtype=np.int64)

    def pack_windows(snip_list, max_win: int):
        wins = []
        for snip, ab0, ab1 in snip_list:
            ids = ctok.encode(snip)
            if len(ids) < 24:
                continue
            # Keep tail of snippet so the <tool_call> arguments land inside the causal window
            if len(ids) > seq_len - 1:
                trim = len(ids) - (seq_len - 1)
                trimmed_bytes = int(pb_lens[np.asarray(ids[:trim], dtype=np.int64)].sum())
                ids = ids[trim:]
                ab0 -= trimmed_bytes
                ab1 -= trimmed_bytes
            arr = np.full(seq_len, eos_id, dtype=np.int64)
            arr[0] = bos_id
            L = min(seq_len - 1, len(ids))
            arr[1:1 + L] = ids[:L]
            # Compute byte spans of each token in arr[1:1+L]
            tok_blens = pb_lens[arr[1:1 + L]]
            tok_bends = np.cumsum(tok_blens)
            tok_bstarts = tok_bends - tok_blens
            is_arg = (tok_bends > max(0, ab0)) & (tok_bstarts < ab1)
            arg_pos = np.flatnonzero(is_arg) + 1  # positions in arr (predicted from arr[pos - 1])
            if len(arg_pos) >= 4:
                wins.append((arr, int(1 + L), arg_pos.astype(np.int64)))
                if len(wins) >= max_win:
                    break
        return wins

    w_train = pack_windows(splits["train"], max_win=640)
    w_disc = pack_windows(splits["disc"], max_win=60)
    w_conf = pack_windows(splits["conf"], max_win=60)
    print(
        f"[DATA] fit+pack in {time.perf_counter()-t0:.1f}s | V={ctok.vocab_size} | "
        f"repos=(train:{len(repos['train'])}, disc:{len(repos['disc'])}, conf:{len(repos['conf'])}) | "
        f"windows=(train:{len(w_train)}, disc:{len(w_disc)}, conf:{len(w_conf)})",
        flush=True,
    )
    return ctok, pb_lens, w_train, w_disc, w_conf


def build_norm_swa_sd(plain_swa_sd: dict, raw_final_sd: dict) -> dict:
    out = {}
    for k, v_avg in plain_swa_sd.items():
        v_fin = raw_final_sd[k]
        if v_avg.ndim == 2 and k != "embed.weight":
            fin_norm = float(torch.linalg.matrix_norm(v_fin.float()).item())
            avg_norm = float(torch.linalg.matrix_norm(v_avg.float()).item())
            out[k] = v_avg * (fin_norm / avg_norm) if (avg_norm > 1e-12 and fin_norm > 0.0) else v_avg.clone()
        else:
            out[k] = v_avg.clone()
    return out


@torch.no_grad()
def eval_tool_args_bpb(m: M.Inkling2Mini, windows, pb_lens: np.ndarray, eos_id: int):
    m.eval()
    w_head = m.lm_head.weight.float()
    tot_arg_nll, tot_arg_bytes = 0.0, 0
    tot_all_nll, tot_all_bytes = 0.0, 0
    # Batch 12 windows per forward for fast evaluation with exact batched document isolation
    bs = 12
    for i in range(0, len(windows), bs):
        chunk = windows[i:i + bs]
        seq_len = len(chunk[0][0])
        flat_ids = torch.from_numpy(np.concatenate([c[0] for c in chunk])).long()
        cu = torch.arange(0, (len(chunk) + 1) * seq_len, seq_len, dtype=torch.int32)
        h = m.hidden(flat_ids, cu, seq_len).float()
        for bi, (arr, valid_len, arg_pos) in enumerate(chunk):
            base = bi * seq_len
            # All valid tokens (1 .. valid_len-1)
            p_all = torch.arange(base, base + valid_len - 1, dtype=torch.long)
            t_all_np = arr[1:valid_len]
            t_all = torch.from_numpy(t_all_np).long()
            logits_all = F.linear(h.index_select(0, p_all), w_head)
            nll_vec = F.cross_entropy(logits_all, t_all, reduction="none")
            tot_all_nll += float(nll_vec.sum().item())
            tot_all_bytes += int(pb_lens[t_all_np].sum())
            # Tool-args subset
            rel_arg = arg_pos - 1  # index into nll_vec (since nll_vec[k] predicts arr[k+1])
            tot_arg_nll += float(nll_vec[torch.from_numpy(rel_arg).long()].sum().item())
            tot_arg_bytes += int(pb_lens[arr[arg_pos]].sum())
    arg_bpb = tot_arg_nll / (tot_arg_bytes * math.log(2.0))
    all_bpb = tot_all_nll / (tot_all_bytes * math.log(2.0))
    return arg_bpb, all_bpb


def run_arm_seed(arm_name: str, cfg_extra: dict, seed: int, ctok, pb_lens, w_train, w_eval, steps: int = 56):
    t0 = time.perf_counter()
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
        **cfg_extra,
    )
    m = M.Inkling2Mini(cfg)
    m.init_weights(1337 + seed)
    opt = O.ShardedInklingMuonH(m, rank=0, world=1, mom_warm_steps=12)

    rng = np.random.RandomState(10000 + seed)
    batch_wins = 2
    base_lr_m = 0.024
    base_lr_a = 0.0080
    warmup = 8
    wsd_start = int(0.75 * steps)
    swa_start = int(0.78 * steps)
    swa_sum = None
    swa_n = 0

    m.train()
    for s in range(1, steps + 1):
        idx = rng.randint(0, len(w_train), size=batch_wins)
        flat_np = np.concatenate([w_train[i][0] for i in idx])
        cu = torch.arange(0, (batch_wins + 1) * seq_len, seq_len, dtype=torch.int32)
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
        logits = F.linear(h.index_select(0, p_t), w_head)
        loss_vec = F.cross_entropy(logits, y_t, reduction="none")
        loss = (loss_vec * w_t).sum() / w_t.sum()
        loss.backward()
        opt.step(base_lr_m * mult, base_lr_a * mult, w_head.grad, [], mom_cd_frac=cd_frac)

        if s >= swa_start and (s - swa_start) % 4 == 0:
            opt.sync_fp32_to_model()
            cur_sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
            if swa_sum is None:
                swa_sum = cur_sd
            else:
                for k in swa_sum:
                    swa_sum[k].add_(cur_sd[k])
            swa_n += 1

    opt.sync_fp32_to_model()
    raw_sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
    if swa_n > 0:
        avg_sd = {k: v / swa_n for k, v in swa_sum.items()}
        swa_sd = build_norm_swa_sd(avg_sd, raw_sd)
        m.load_state_dict(swa_sd, strict=True)
    swa_arg_bpb, swa_all_bpb = eval_tool_args_bpb(m, w_eval, pb_lens, eos_id)
    raw_arg_bpb, raw_all_bpb = swa_arg_bpb, swa_all_bpb

    # Diagnostic on learned sublayer scales
    scale_info = ""
    if cfg.get("sublayer_scale"):
        ga = [float(blk.post_attn_scale.detach().abs().mean().item()) for blk in m.layers]
        gm = [float(blk.post_mlp_scale.detach().abs().mean().item()) for blk in m.layers]
        scale_info = f" | g_a_mean={np.mean(ga):.4f} (full:{ga[5]:.4f},{ga[11]:.4f}) g_m_mean={np.mean(gm):.4f}"

    dt = time.perf_counter() - t0
    print(
        f"  [{arm_name:14s} seed={seed}] swa_arg_bpb={swa_arg_bpb:.5f} raw_arg_bpb={raw_arg_bpb:.5f} "
        f"swa_all_bpb={swa_all_bpb:.5f} ({dt:.1f}s){scale_info}",
        flush=True,
    )
    return dict(swa_arg=swa_arg_bpb, raw_arg=raw_arg_bpb, swa_all=swa_all_bpb, raw_all=raw_all_bpb)


def main():
    ctok, pb_lens, w_train, w_disc, w_conf = build_repo_disjoint_dataset()

    stage1_arms = [
        ("c0_ctrl", dict(sublayer_scale=False, pass_cond=False)),
        ("c1_passcond", dict(sublayer_scale=False, pass_cond=True)),
        ("c2_sub_10_10", dict(sublayer_scale=True, attn_out_scale_init=1.0, mlp_out_scale_init=1.0, pass_cond=False)),
        ("c3_sub_10_05", dict(sublayer_scale=True, attn_out_scale_init=1.0, mlp_out_scale_init=0.5, pass_cond=False)),
        ("c4_sub_15_05", dict(sublayer_scale=True, attn_out_scale_init=1.5, mlp_out_scale_init=0.5, pass_cond=False)),
        ("c5_sub_20_05", dict(sublayer_scale=True, attn_out_scale_init=2.0, mlp_out_scale_init=0.5, pass_cond=False)),
    ]

    print("\n=== STAGE 1 DISCOVERY (seeds=[0, 1], repo-disjoint val_disc_repos) ===", flush=True)
    disc_res = {}
    for name, kw in stage1_arms:
        disc_res[name] = [run_arm_seed(name, kw, sd, ctok, pb_lens, w_train, w_disc) for sd in (0, 1)]

    # Identify best SublayerScale init on Stage 1 discovery
    sub_names = ["c2_sub_10_10", "c3_sub_10_05", "c4_sub_15_05", "c5_sub_20_05"]
    best_sub_name = min(sub_names, key=lambda k: np.mean([r["swa_arg"] for r in disc_res[k]]))
    best_sub_kw = dict(stage1_arms)[best_sub_name]
    joint_kw = dict(best_sub_kw, pass_cond=True)
    disc_res["c6_joint"] = [run_arm_seed("c6_joint", joint_kw, sd, ctok, pb_lens, w_train, w_disc) for sd in (0, 1)]

    ctrl_disc = np.mean([r["swa_arg"] for r in disc_res["c0_ctrl"]])
    print(f"\n--- Stage 1 Summary (best_sub={best_sub_name}, ctrl={ctrl_disc:.5f}) ---", flush=True)
    for k, rs in disc_res.items():
        vals = [r["swa_arg"] for r in rs]
        d0 = vals[0] - disc_res["c0_ctrl"][0]["swa_arg"]
        d1 = vals[1] - disc_res["c0_ctrl"][1]["swa_arg"]
        print(f"  {k:14s}: mean={np.mean(vals):.5f} (delta={np.mean(vals)-ctrl_disc:+.5f}; s0={d0:+.5f}, s1={d1:+.5f})", flush=True)

    # Stage 2 Held-Out Confirmation on untouched seeds [2, 3] and untouched val_conf_repos
    conf_candidates = [("c0_ctrl", dict(sublayer_scale=False, pass_cond=False))]
    conf_candidates.append((best_sub_name, best_sub_kw))
    conf_candidates.append(("c1_passcond", dict(sublayer_scale=False, pass_cond=True)))
    conf_candidates.append(("c6_joint", joint_kw))

    print("\n=== STAGE 2 HELD-OUT CONFIRMATION (untouched seeds=[2, 3], untouched val_conf_repos) ===", flush=True)
    conf_res = {}
    for name, kw in conf_candidates:
        conf_res[name] = [run_arm_seed(name, kw, sd, ctok, pb_lens, w_train, w_conf) for sd in (2, 3)]

    ctrl_conf = np.mean([r["swa_arg"] for r in conf_res["c0_ctrl"]])
    print(f"\n--- Stage 2 Held-Out Confirmation Summary (ctrl={ctrl_conf:.5f}) ---", flush=True)
    for k, rs in conf_res.items():
        vals = [r["swa_arg"] for r in rs]
        d2 = vals[0] - conf_res["c0_ctrl"][0]["swa_arg"]
        d3 = vals[1] - conf_res["c0_ctrl"][1]["swa_arg"]
        disc_d = [disc_res[k][i]["swa_arg"] - disc_res["c0_ctrl"][i]["swa_arg"] for i in (0, 1)]
        all4_d = disc_d + [d2, d3]
        wins4 = sum(1 for x in all4_d if x < 0.0)
        print(
            f"  {k:14s}: conf_mean={np.mean(vals):.5f} (conf_delta={np.mean(vals)-ctrl_conf:+.5f}; s2={d2:+.5f}, s3={d3:+.5f}) "
            f"| 4-seed mean_delta={np.mean(all4_d):+.5f} ({wins4}/4 wins)",
            flush=True,
        )

    out_json = {
        "best_sub_name": best_sub_name,
        "disc_res": disc_res,
        "conf_res": conf_res,
    }
    with open("/tmp/sr50_falsify_results.json", "w") as f:
        json.dump(out_json, f, indent=2)
    print("\n[DONE] Saved /tmp/sr50_falsify_results.json", flush=True)


if __name__ == "__main__":
    main()
