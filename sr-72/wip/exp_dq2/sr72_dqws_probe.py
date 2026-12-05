"""Child-process probe of the warp-specialized dq (sr72_attn_dqws) on one GPU: launch it on a small band problem and
compare it with the a1 dq (DSB). The parent (inkling_attn_fused._ws_probe_ok) enables the WS candidate only if this
prints WS_PROBE_OK before its timeout, so a deadlock costs a killed child, not a hung rank."""
import sys

import torch

import inkling_attn_fused as IAF


def main():
    dev = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    torch.cuda.set_device(dev)
    torch.manual_seed(0)
    N, H, KV, HD, DR, REL, W = 5000, 8, 2, 64, 16, 1024, 1024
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
    worst = 0.0
    for is_sliding in (True, False):
        sinks = torch.full((N, H), -30.0, device=d)
        out, lse = IAF._band_fwd_v3(q, k, v, r, P, sinks, doc_start, doc_end, is_sliding, W, REL)
        do = torch.randn(N, H, HD, device=d).to(torch.bfloat16)
        delta = (do.float() * out.float()).sum(-1).contiguous()
        args = (do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, W, REL)
        ref = IAF._dq_a1(*args, cfg=(0, 0, 64, 1))
        for cfg in IAF.InklingAttnFused.WS_DQ or ():
            got = IAF._dq_ws(*args, cfg=cfg)
            torch.cuda.synchronize()
            for name, g, rr in zip(("dq", "dr", "dP"), got, ref):
                err = ((g.float() - rr.float()).norm() / rr.float().norm().clamp_min(1e-12)).item()
                worst = max(worst, err)
                print(f"sliding={int(is_sliding)} ws{cfg} {name} rel {err:.2e}", flush=True)
    if worst < 1e-3:
        print("WS_PROBE_OK", flush=True)


if __name__ == "__main__":
    main()
