"""Child-process probe of the warp-specialized dq (sr72_attn_dqws) on one GPU: launch each WS_DQ config on a small
band problem of the caller's head / rel shape and sliding mode and compare it with the a1 dq (DSB). The parent
(inkling_attn_fused._ws_probe) enables a config only if this prints "WS_CFG_OK nst cregs [dpv]" for it before the timeout,
so a deadlock costs a killed child, not a hung rank. Stage lines show where a hang or crash happened."""
import sys
import traceback

import torch

import inkling_attn_fused as IAF


def main():
    dev = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    H, KV, DR, REL, W = (int(x) for x in sys.argv[2:7]) if len(sys.argv) >= 7 else (8, 2, 16, 1024, 1024)
    modes = (bool(int(sys.argv[7])),) if len(sys.argv) >= 8 else (True, False)    # only the caller's mode
    torch.cuda.set_device(dev)
    torch.manual_seed(0)
    N, HD = 5000, 64
    d = torch.device("cuda", dev)
    q = torch.randn(N, H, HD, device=d).to(torch.bfloat16)
    k = torch.randn(N, KV, HD, device=d).to(torch.bfloat16)
    v = torch.randn(N, KV, HD, device=d).to(torch.bfloat16)
    r = torch.randn(N, H, DR, device=d).to(torch.bfloat16)
    P = torch.randn(REL, DR, device=d) * 0.3
    cuts = torch.tensor([0, 700, 2900, 3000, N], device=d)    # documents of 700, 2200, 100, 2000 tokens
    idx = torch.arange(N, device=d)
    doc = torch.bucketize(idx, cuts[1:], right=True)
    doc_start, doc_end = cuts[doc].to(torch.int32).contiguous(), cuts[doc + 1].to(torch.int32).contiguous()
    worst = {tuple(c): 0.0 for c in IAF.InklingAttnFused.WS_DQ or ()}
    for is_sliding in modes:
        print(f"stage fwd sl={int(is_sliding)}", flush=True)
        sinks = torch.full((N, H), -30.0, device=d)
        out, lse = IAF._band_fwd_v3(q, k, v, r, P, sinks, doc_start, doc_end, is_sliding, W, REL)
        do = torch.randn(N, H, HD, device=d).to(torch.bfloat16)
        delta = (do.float() * out.float()).sum(-1).contiguous()
        args = (do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, W, REL)
        print(f"stage ref sl={int(is_sliding)}", flush=True)
        ref = IAF._dq_a1(*args, cfg=(0, 0, 64, 1))
        torch.cuda.synchronize()
        for cfg in list(worst):
            print(f"stage ws{cfg} sl={int(is_sliding)}", flush=True)
            try:
                got = IAF._dq_ws(*args, cfg=cfg)
                torch.cuda.synchronize()
                for name, g, rr in zip(("dq", "dr", "dP"), got, ref):
                    err = ((g.float() - rr.float()).norm() / rr.float().norm().clamp_min(1e-12)).item()
                    worst[cfg] = max(worst[cfg], err if err == err else float("inf"))
                    print(f"sl={int(is_sliding)} ws{cfg} {name} rel {err:.2e}", flush=True)
            except Exception:  # noqa: BLE001
                worst[cfg] = float("inf")
                print(f"ws{cfg} sl={int(is_sliding)} raised: " + " ".join(traceback.format_exc().split())[-300:],
                      flush=True)
    for cfg, w in worst.items():
        if w < 1e-3:
            print("WS_CFG_OK " + " ".join(map(str, cfg)), flush=True)
    print("WS_PROBE_DONE", flush=True)


if __name__ == "__main__":
    main()
