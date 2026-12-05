"""Adversarial multi-doc `eos_id=32758` `nanotb.bpb.causal_check` + `stateless_probe` reproduction & verification.

Models Hopper FA3's real plan/heuristic dependence on:
  - `single_slice` (`seqused is None` / `b1_4d` vs `seqused=used` varlen)
  - `sm_margin` / `dual_stream` (selected per `(single_slice, mx_bucket)` by `_pick_inplace_fwd_plan` if run during eval)
  - `mx` (`max_seqlen_q` grid bound)
  - `pack_gqa` (`None` -> Hopper FA3 `ceil(mx/128) * batch_size * H < 2 * 132` heuristic vs explicit `bool`)
Perturbs non-empty far attention output by 1 bf16 ULP (`~2.44e-4`) whenever the resolved FA3 execution signature
changes across calls, then runs `nanotb.bpb.causal_check` (`tol=1e-3`) on multi-session token streams containing
`EOS_ID = 32758` (as well as single-session -> resampled multi-session windows).
"""
from __future__ import annotations

import math
import os
import sys
import torch


def _make_adversarial_fa3():
    class AdversarialHopperFA3:
        calls: list[tuple] = []

        @classmethod
        def _flash_attn_forward(
            cls, q, k, v, kn, vn, qv, out_, cu_q, cu_k, cu_kn, sq, sk, mq, mk,
            *rest, causal=True, window_size_left=-1, window_size_right=0,
            attention_chunk=0, softcap=0.0, num_splits=1, pack_gqa=None, sm_margin=0,
        ):
            # Handle both 3D varlen [N, H, HD] and 4D [1, T, H, HD]
            is_4d = (q.ndim == 4)
            if is_4d:
                q3, k3, v3 = q[0], k[0], v[0]
                n_tok, h, hd = q3.shape
                b_cnt = 1
                cu_q_l, cu_k_l = [0, n_tok], [0, n_tok]
                sq_l = [n_tok]
                mq_i = n_tok
            else:
                q3, k3, v3 = q, k, v
                n_tok, h, hd = q3.shape
                b_cnt = int(cu_k.numel() - 1)
                cu_q_l = cu_q.tolist()
                cu_k_l = cu_k.tolist()
                sq_l = [cu_q_l[i + 1] - cu_q_l[i] for i in range(b_cnt)] if sq is None else sq.tolist()
                mq_i = int(mq)

            rep = h // k3.shape[1]
            # Hopper FA3 C++ heuristic when pack_gqa is None:
            resolved_pg = (
                (math.ceil(max(mq_i, 1) / 128) * max(b_cnt, 1) * h < 2 * 132)
                if pack_gqa is None
                else bool(pack_gqa)
            )
            exec_sig = (bool(is_4d), bool(sq is None), int(sm_margin), int(mq_i), bool(resolved_pg))
            cls.calls.append(exec_sig)

            o = torch.full_like(q3, float("nan"), dtype=torch.float32)
            lse = torch.full((h, n_tok), float("nan"), dtype=torch.float32, device=q3.device)
            # Deterministic 1-bf16-ULP rounding shift tied to FA3 kernel template / CTA split signature
            sig_hash = (
                (1 if is_4d else 0) * 31
                + (1 if sq is None else 0) * 17
                + int(sm_margin) * 13
                + (int(mq_i) % 97) * 7
                + (1 if resolved_pg else 0) * 5
            )
            ulp_shift = ((sig_hash % 7) - 3) * 2.5e-4  # ~1 bf16 ULP when exec_sig changes, 0 diff when exec_sig matches!

            for b in range(b_cnt):
                u = int(sq_l[b])
                if u <= 0:
                    continue
                qs = q3[cu_q_l[b] : cu_q_l[b] + u].float()
                ks = k3[cu_k_l[b] : cu_k_l[b] + u].float().repeat_interleave(rep, 1)
                vs = v3[cu_k_l[b] : cu_k_l[b] + u].float().repeat_interleave(rep, 1)
                sc = torch.einsum("qhd,khd->hqk", qs, ks) * (hd ** -0.5)
                lag = torch.arange(u, device=q3.device)[:, None] - torch.arange(u, device=q3.device)[None, :]
                bad = lag < 0
                if window_size_left >= 0:
                    bad = bad | (lag > window_size_left)
                sc = sc.masked_fill(bad, float("-inf"))
                lse[:, cu_q_l[b] : cu_q_l[b] + u] = torch.logsumexp(sc, -1)
                ob = torch.einsum("hqk,khd->qhd", torch.softmax(sc, -1), vs)
                o[cu_q_l[b] : cu_q_l[b] + u] = ob + ulp_shift

            o_out = o.to(q3.dtype)
            if is_4d:
                return o_out.unsqueeze(0), lse.unsqueeze(0)
            return o_out, lse

    return AdversarialHopperFA3


def run_suite(sub_dir: str) -> dict:
    os.environ["TRITON_INTERPRET"] = "1"
    os.environ["SR20_FORCE_CPU_SLICE"] = "1"
    sys.path.insert(0, "/dev/shm/sr20_task_compat")
    sys.path.insert(0, sub_dir)

    for m in ("sr46_a3_inplace_fusions", "sr20_full_attn_bwd", "inkling_attn_fused", "model"):
        if m in sys.modules:
            del sys.modules[m]

    import model as M
    import inkling_attn_fused as IAF
    import sr20_full_attn_bwd as SR20
    from nanotb.bpb import causal_check, stateless_probe_init, stateless_probe_check

    fa_mock = _make_adversarial_fa3()
    IAF._far_backend = lambda qf: fa_mock

    def _dense_band_fwd(q, k, v, r, P, sinks_f, ds, de, sl, w, rel):
        N, H, HD = q.shape
        rep = H // k.shape[1]
        idx = torch.arange(N, device=q.device)
        dist_m = idx[:, None] - idx[None, :]
        valid = (idx[None, :] >= ds[:, None]) & (idx[None, :] < de[:, None]) & (dist_m >= 0) & (dist_m < w)
        rl = torch.einsum("nhc,tc->hnt", r.float(), P.float())
        lag_c = dist_m.clamp(0, rel - 1)
        outs, lses = [], []
        for h in range(H):
            kvh = h // rep
            sc = (q[:, h].float() @ k[:, kvh].float().t()) * (HD ** -0.5)
            b = rl[h, idx[:, None], lag_c]
            sc = (sc + torch.where(dist_m < rel, b, torch.zeros_like(b))).masked_fill(~valid, float("-inf"))
            sc_all = torch.cat([sinks_f[:, h : h + 1], sc], dim=-1)
            lse_h = torch.logsumexp(sc_all, dim=-1)
            p = torch.exp(sc - lse_h[:, None])
            outs.append((p @ v[:, kvh].float()).to(q.dtype))
            lses.append(lse_h)
        return torch.stack(outs, dim=1), torch.stack(lses, dim=1)

    IAF._band_fwd = _dense_band_fwd

    # Force model._attn_call on CPU to route through real Triton-interpreted inkling_attn_fused in bf16!
    def _forced_fused_attn_call(blk, q, k, v, rel_states, sinks, meta):
        doc_start, doc_end, cu_seqlens = meta[0], meta[1], meta[6]
        out = IAF.inkling_attn_fused(
            q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16),
            rel_states.to(torch.bfloat16), blk.rel_proj.weight.to(torch.bfloat16), sinks.float(),
            doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext, cu_seqlens, meta[8],
        )
        return out.to(q.dtype)

    M._attn_call = _forced_fused_attn_call

    # Simulate H100 CUDA autotuner capability on CPU so _hopper_active and _pick_inplace_fwd_plan exercise live H100 paths
    SR20._hopper_active = lambda q, fa: True
    orig_pick = SR20._pick_inplace_fwd_plan

    def _sim_pick_fwd(fa, band_fwd_fn, band_args, q, k, v, cu_q, cu_k, used, far_rows, mx, win_left, rel_ext, pack_gqa, single_slice, **kw):
        need_bwd = kw.get("need_bwd", True)
        plan = orig_pick(fa, band_fwd_fn, band_args, q, k, v, cu_q, cu_k, used, far_rows, mx, win_left, rel_ext, pack_gqa, single_slice, **kw)
        if not need_bwd and single_slice:
            return (True, 16, "b1_4d")
        return plan

    SR20._pick_inplace_fwd_plan = _sim_pick_fwd

    torch.manual_seed(0)
    cfg = dict(
        M.CONFIG,
        hidden=128, inter=192,
        layers=2, heads=8, kv_heads=2, head_dim=64,
        sliding_window_size=64, rel_extent=64,
        seq_len=1024, full_attn_every=2, full_attn_offset=0,
        n_layers_per_attn_res_block=2, loop_start=2, loop_end=2,
        qk_l2_clip_threshold=16.0,
    )
    net = M.Inkling2Mini(cfg).eval()
    with torch.no_grad():
        net.lm_head.weight.mul_(8.0)

    eos = int(M.CONFIG["eos_id"])  # 32758

    class WrapM:
        bos_id = M.CONFIG["bos_id"]
        context = 256
        def logits(self, ids):
            with torch.inference_mode():
                B, T = ids.shape
                cu, mx = M.doc_boundaries(ids, eos_id=eos)
                h = net.hidden(ids.reshape(-1), cu, mx)
                return torch.nn.functional.linear(h, net.lm_head.weight).float().view(B, T, -1)

    wm = WrapM()

    # Stream 1: alternating 220-token docs (> rel_ext=64!) and dense 20-token EOS docs so `base` has single-doc
    # windows (`cu_k.numel() == 2`, `mx = 192`) while resampling `x2[p+1:]` from `pool` injects EOS tokens!
    g = torch.Generator().manual_seed(42)
    stream1 = []
    for i in range(8):
        stream1.extend(torch.randint(1, 30000, (260,), generator=g).tolist())
        for _ in range(8):
            stream1.extend(torch.randint(1, 30000, (12,), generator=g).tolist())
            stream1.append(eos)

    stream2 = []
    for i in range(10):
        stream2.extend(torch.randint(1, 30000, (140,), generator=g).tolist())
        stream2.append(eos)
        for _ in range(6):
            stream2.extend(torch.randint(1, 30000, (10,), generator=g).tolist())
            stream2.append(eos)

    # First run grad-enabled forward passes (`need_bwd=True`) on T=256 and T=129 single-doc and multi-doc to populate
    # _BOUNDS_CACHE and _FWD_PLAN_CACHE, AND poison _FWD_PLAN_CACHE with `(True, 16, "b1_4d")` so any accidental cache
    # hit during `not need_bwd` would immediately break causal_check!
    net.train()
    for pre_ids in (
        torch.tensor([stream1[:256]], dtype=torch.long),
        torch.tensor([stream2[:256]], dtype=torch.long),
        torch.tensor([stream1[:129]], dtype=torch.long),
    ):
        cu_p, mx_p = M.doc_boundaries(pre_ids, eos_id=eos)
        _ = net.hidden(pre_ids.reshape(-1), cu_p, mx_p)
    for k_key in list(SR20._FWD_PLAN_CACHE.keys()):
        SR20._FWD_PLAN_CACHE[k_key] = (True, 16, "b1_4d")
    net.eval()
    train_cache_n = len(SR20._FWD_PLAN_CACHE)

    fa_mock.calls.clear()
    c1 = causal_check(wm, stream1, torch.device("cpu"), n_pos=6, tol=1e-3, seed=0, max_window=256)
    calls_1 = list(set(fa_mock.calls))

    fa_mock.calls.clear()
    c2 = causal_check(wm, stream2, torch.device("cpu"), n_pos=6, tol=1e-3, seed=1, max_window=256)
    calls_2 = list(set(fa_mock.calls))

    probe = stateless_probe_init(wm, stream1, torch.device("cpu"), max_window=256, seed=7)
    _ = wm.logits(torch.tensor([stream2[:128]], dtype=torch.long))
    st = stateless_probe_check(wm, probe, torch.device("cpu"), tol=1e-3)

    return {
        "c1": c1, "calls_1": calls_1,
        "c2": c2, "calls_2": calls_2,
        "stateless": st,
        "fwd_cache_delta": len(SR20._FWD_PLAN_CACHE) - train_cache_n,
    }


if __name__ == "__main__":
    res = run_suite(sys.argv[1])
    for k, v in res.items():
        print(f"{k}: {v}")
    assert res["c1"]["ok"] and res["c1"]["max_diff"] == 0.0, f"c1 failed: {res['c1']}"
    assert res["c2"]["ok"] and res["c2"]["max_diff"] == 0.0, f"c2 failed: {res['c2']}"
    assert res["stateless"]["ok"] and res["stateless"]["max_diff"] == 0.0, f"stateless failed: {res['stateless']}"
    assert res["fwd_cache_delta"] == 0, f"_FWD_PLAN_CACHE polluted during inference: {res['fwd_cache_delta']}"
    print("ALL CAUSAL + STATELESS + POST-TRAIN ZERO-CACHE CHECKS PASSED (max_diff == 0.0)!")
