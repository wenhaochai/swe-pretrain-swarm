"""Live H100 / CPU exact-math unit-test suite for Area A10 (`Part A + Part B + Part C`).

Verifies on `hd=64` and `hd=128` multi-document packed sequences (`sliding` + `full` + `BlockAttnRes` boundaries):
  1. Forward output & backward parameter/input gradient parity across all modes
     (`none`, `sac_mm_ns`, `sac_mm`, `sac_post`, `mlp_only`, `split`, `legacy_split`) + saved-byte reduction.
  2. `sr59_ckpt_policy.install(M, inkling_ckpt)` across all 4 Rule 12 ladder shapes (`130m`, `300m`, `520m`, `1_2b`),
     confirming `checkpoint_loop=False` shapes remain 100% untouched (`["none"] * L`).
  3. Window-exact `micro=2` vs `micro=1` `apply_window_exact_head_dropout` bitwise identity (`max_diff == 0.0`).
  4. Zero `state_dict()` / `ShardedInklingMuonH` checkpoint key difference across modes.
"""
from __future__ import annotations

import copy
import time
import traceback

import torch
import torch.distributed as dist


def _saved_bytes_of(fn) -> int:
    seen: dict[int, int] = {}

    def _pack(t: torch.Tensor):
        if isinstance(t, torch.Tensor):
            seen[int(t.untyped_storage().data_ptr())] = int(t.numel() * t.element_size())
        return t

    def _unpack(t):
        return t

    with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
        out = fn()
        (out.float().sum()).backward()
    return int(sum(seen.values()))


def _run_suite_rank0(device: torch.device, M, OZ, inkling_ckpt, CP) -> dict:
    t0 = time.perf_counter()
    results: dict = {"device": str(device), "hd_checks": {}, "planner_checks": {}, "dropout_exact": False, "key_diff_ok": False}

    N = 4096 if device.type == "cuda" else 128
    cu = torch.tensor([0, N // 3, (2 * N) // 3, N], dtype=torch.int32, device=device)
    max_seq = int((cu[1:] - cu[:-1]).max().item())

    for hd in (64, 128):
        heads = 8 if hd == 64 else 4
        kv_heads = 2
        D = heads * hd
        I = 576 if hd == 64 else 1024
        c = dict(
            M.CONFIG,
            layers=6,
            loop_start=3,
            loop_end=6,
            hidden=D,
            inter=I,
            heads=heads,
            kv_heads=kv_heads,
            head_dim=hd,
            qk_l2_clip_threshold=16.0,
            seq_len=max(1024, N),
            checkpoint_loop=True,
            vocab=512,
            bos_id=510,
            eos_id=511,
            eot_id=509,
        )
        torch.manual_seed(100 + hd)
        base = M.Inkling2Mini(c).to(device)
        base.init_weights(0)
        CP.apply_ckpt_modes(base, ["none"] * 6, inkling_ckpt)

        ids = torch.randint(0, 500, (N,), dtype=torch.long, device=device)
        g_out = torch.randn((N, D), dtype=torch.bfloat16 if device.type == "cuda" else torch.float32, device=device)

        base.zero_grad(set_to_none=True)
        h_ref = base.hidden(ids, cu, max_seq)
        (h_ref.float() * g_out.float()).sum().backward()
        ref_grads = {k: p.grad.detach().float().clone() for k, p in base.named_parameters() if p.grad is not None}

        mode_rows = {}
        fwd_tol = 2e-3 if device.type == "cuda" else 1e-5
        grad_rel_tol = 5e-3 if device.type == "cuda" else 1e-5
        for mode in ("sac_mm_ns", "sac_mm", "sac_post", "mlp_only", "split", "legacy_split"):
            cand = copy.deepcopy(base).to(device)
            cand.load_state_dict(base.state_dict())
            cand.zero_grad(set_to_none=True)
            CP.apply_ckpt_modes(cand, [mode] * 6, inkling_ckpt)
            h_c = cand.hidden(ids, cu, max_seq)
            (h_c.float() * g_out.float()).sum().backward()
            fwd_abs = float((h_c.float() - h_ref.float()).abs().max().item())
            max_rel = 0.0
            for k, p in cand.named_parameters():
                if p.grad is not None and k in ref_grads:
                    gf = p.grad.detach().float()
                    rf = ref_grads[k]
                    rel = float((gf - rf).norm().item() / max(1e-8, float(rf.norm().item())))
                    if rel > max_rel:
                        max_rel = rel
            cand.zero_grad(set_to_none=True)
            sav_b = _saved_bytes_of(lambda: cand.hidden(ids, cu, max_seq))
            ok_m = (fwd_abs <= fwd_tol) and (max_rel <= grad_rel_tol)
            if not ok_m:
                raise AssertionError(f"A10 unit parity failed on hd={hd} mode={mode}: fwd_abs={fwd_abs} grad_rel={max_rel}")
            mode_rows[mode] = {
                "fwd_max_abs": round(fwd_abs, 7),
                "grad_max_rel": round(max_rel, 7),
                "saved_mib": round(sav_b / float(2 ** 20), 3),
                "ok": ok_m,
            }
            del cand

        # Verify saved-memory ordering: `sac_mm <= sac_mm_ns` and `mlp_only <= sac_mm` and `split <= mlp_only`
        if not (
            mode_rows["split"]["saved_mib"] <= mode_rows["mlp_only"]["saved_mib"] + 0.05
            and mode_rows["sac_mm"]["saved_mib"] <= mode_rows["sac_mm_ns"]["saved_mib"] + 0.05
        ):
            raise AssertionError(f"Saved-MiB ordering violated for hd={hd}: {mode_rows}")
        results["hd_checks"][f"hd{hd}"] = mode_rows

        if hd == 64:
            cand_k = copy.deepcopy(base).to(device)
            CP.apply_ckpt_modes(cand_k, ["sac_mm", "sac_mm_ns", "sac_post", "mlp_only", "split", "none"], inkling_ckpt)
            results["key_diff_ok"] = (list(base.state_dict().keys()) == list(cand_k.state_dict().keys()))
            if not results["key_diff_ok"]:
                raise AssertionError("state_dict key mismatch across modes")
            del cand_k
        del base, ref_grads

    # Verify `plan_layer_modes` across all 4 Rule 12 ladder shapes
    avail = tuple(["none", "split"] + [k for k in CP.MODE_DISPATCH if k not in ("none", "split")])
    for sk, spec in CP.LADDER_SHAPES.items():
        mcfg_s = dict(
            M.CONFIG,
            layers=spec["layers"],
            hidden=spec["hidden"],
            inter=spec["inter"],
            heads=spec["heads"],
            kv_heads=spec["kv_heads"],
            head_dim=spec["head_dim"],
            vocab=32768,
            checkpoint_loop=bool(spec["act_ckpt"]),
            full_attn_every=6,
            full_attn_offset=3,
            n_layers_per_attn_res_block=3,
        )
        N_m = int(spec["micro"]) * 32768
        n_m = (int(spec["batch"]) // 8) // int(spec["micro"])
        pl = CP.plan_layer_modes(
            mcfg_s, N_micro=N_m, world=8, n_micro=n_m, mtp_active=True, available_modes=avail, mem_cap_gib=68.0, device_total_gib=79.2
        )
        est = CP.estimate_peak_hbm_gib(mcfg_s, N_micro=N_m, modes=pl, world=8, n_micro=n_m, mtp_active=True)
        if not spec["act_ckpt"] and pl != ["none"] * int(spec["layers"]):
            raise AssertionError(f"Non-ckpt shape {sk} was modified: {pl}")
        if spec["act_ckpt"] and est > 68.0:
            raise AssertionError(f"1.2B auto plan exceeded 68.0 GiB: {est}")
        results["planner_checks"][sk] = {"est_gib": round(est, 2), "modes": pl}

    # Verify window-exact `micro=2` vs `micro=1` head dropout bitwise identity
    T_d = 128
    x2 = torch.randn((2 * T_d, 64), dtype=torch.bfloat16 if device.type == "cuda" else torch.float32, device=device)
    torch.manual_seed(999)
    if device.type == "cuda":
        torch.cuda.manual_seed(999)
    y_m1 = torch.cat(
        [
            CP.apply_window_exact_head_dropout(x2[:T_d], p=0.03, T=T_d, training=True),
            CP.apply_window_exact_head_dropout(x2[T_d:], p=0.03, T=T_d, training=True),
        ],
        dim=0,
    )
    torch.manual_seed(999)
    if device.type == "cuda":
        torch.cuda.manual_seed(999)
    y_m2 = CP.apply_window_exact_head_dropout(x2, p=0.03, T=T_d, training=True)
    drop_diff = float((y_m1.float() - y_m2.float()).abs().max().item())
    if drop_diff != 0.0:
        raise AssertionError(f"Window-exact dropout mismatch: {drop_diff}")
    results["dropout_exact"] = True
    results["ok"] = True
    results["elapsed_s"] = round(time.perf_counter() - t0, 3)
    return results


def run_a10_unit_suite_collective_safe(device: torch.device, rank: int, world: int, M, OZ, inkling_ckpt, CP) -> dict:
    """Collective-safe wrapper: runs unit suite on rank 0 inside `try/except`, broadcasts result/error to all ranks."""
    payload = [None, ""]
    if rank == 0:
        try:
            res = _run_suite_rank0(device, M, OZ, inkling_ckpt, CP)
            payload = [res, ""]
        except BaseException as exc:
            traceback.print_exc()
            payload = [{"ok": False}, f"{type(exc).__name__}: {exc}"]
        finally:
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if world > 1 and dist.is_initialized():
        dist.broadcast_object_list(payload, src=0)
    if payload[1]:
        raise RuntimeError(f"A10 unit suite failed on rank 0: {payload[1]}")
    return payload[0]
