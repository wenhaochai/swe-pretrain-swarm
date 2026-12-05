"""Child-process timeout probe for `sr53_attn_dq128_w6._bwd_dq_kernel_ws12_ov` (`head_dim = 128`).

Runs `dq_w6_ws12` on an odd-M-tile multi-document problem (`N = 2096`, `131` `BM=16` blocks) on the caller's GPU and
compares `(dq, dr, dP)` against `_dq_tmap_hp4`. Prints `WS12_CFG_OK` iff all three relative L2 errors `< 1e-3`, so any
compiler/barrier/TMA issue dies in the child process without poisoning or hanging the parent rank.
"""
from __future__ import annotations

import sys
import traceback
import torch


def main() -> None:
    dev = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    H = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    KV = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    DR = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    REL = int(sys.argv[5]) if len(sys.argv) > 5 else 2048
    W = int(sys.argv[6]) if len(sys.argv) > 6 else 2048
    is_sliding = bool(int(sys.argv[7])) if len(sys.argv) > 7 else True

    torch.cuda.set_device(dev)
    import inkling_attn_fused as IAF
    import sr53_a2_dq_w6 as W6

    device = torch.device("cuda", dev)
    gen = torch.Generator(device=device).manual_seed(20261205)
    N = 2096  # 131 BM=16 blocks (odd!) -> exercises WG1 out-of-bounds tail + multi-doc boundaries
    cuts = [0, 317, 1190, 1703, N]
    ds = torch.empty(N, dtype=torch.int32, device=device)
    de = torch.empty(N, dtype=torch.int32, device=device)
    for s, e in zip(cuts[:-1], cuts[1:]):
        ds[s:e] = s
        de[s:e] = e

    q = torch.randn((N, H, 128), generator=gen, device=device, dtype=torch.bfloat16)
    k = torch.randn((N, KV, 128), generator=gen, device=device, dtype=torch.bfloat16)
    v = torch.randn((N, KV, 128), generator=gen, device=device, dtype=torch.bfloat16)
    r = torch.randn((N, H, DR), generator=gen, device=device, dtype=torch.bfloat16)
    P = (torch.randn((REL, DR), generator=gen, device=device, dtype=torch.float32) * 0.4).contiguous()
    sinks = torch.full((N, H), -30.0, device=device, dtype=torch.float32)
    do = torch.randn((N, H, 128), generator=gen, device=device, dtype=torch.bfloat16)

    out, lse = IAF._band_fwd_v3(q, k, v, r, P, sinks, ds, de, is_sliding, W, REL)
    delta = (do.float() * out.float()).sum(-1).contiguous()
    args = (do, q, k, v, r, P, lse, delta, ds, de, is_sliding, W, REL)

    ref = IAF._dq_tmap_hp4(*args)
    torch.cuda.synchronize()
    try:
        got = W6._dq_w6_ws12_unchecked(*args)
        torch.cuda.synchronize()
        worst = 0.0
        for nm, g, rr in zip(("dq", "dr", "dP"), got, ref):
            err = float(((g.float() - rr.float()).norm() / rr.float().norm().clamp_min(1e-12)).item())
            worst = max(worst, err if err == err else float("inf"))
            print(f"ws12 sl={int(is_sliding)} {nm} rel={err:.2e}", flush=True)
        if worst < 1e-3:
            # Verify strict bitwise determinism of (dq, dr) across 32 relaunches so any subtle mbarrier race fails fast.
            det_bad = 0
            for _ in range(32):
                again = W6._dq_w6_ws12_unchecked(*args)
                if (not torch.equal(got[0], again[0])) or (not torch.equal(got[1], again[1])):
                    det_bad += 1
                    break
            torch.cuda.synchronize()
            print(f"ws12 sl={int(is_sliding)} det_bad={det_bad}/32", flush=True)
            if det_bad == 0:
                print("WS12_CFG_OK", flush=True)
    except Exception:  # noqa: BLE001
        print("ws12 raised: " + " ".join(traceback.format_exc().split())[-300:], flush=True)
    print("WS12_PROBE_DONE", flush=True)


if __name__ == "__main__":
    main()
