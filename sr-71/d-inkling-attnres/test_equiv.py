"""Equivalence test: fused Block AttnRes vs the eager reference (forward values and all gradients).

CPU:  TRITON_INTERPRET=1 python3 test_equiv.py          (Triton interpreter, small shapes)
CUDA: python3 test_equiv.py --device cuda               (adds the trainer's shapes)
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inkling_attnres import block_attn_res, block_attn_res_ref  # noqa: E402


def case(N, D, nb, nq, partial_dtype, block_dtype, device, seed, qscale=1.0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    blocks = [torch.nn.functional.rms_norm(torch.randn(N, D, generator=g), (D,)).to(block_dtype).to(device)
              for _ in range(nb)]
    partial = (torch.randn(N, D, generator=g) * 3.0).to(partial_dtype).to(device)
    qshape = (D,) if nq == 1 else (nq, 1, D)
    query = (torch.randn(qshape, generator=g) * qscale).to(device)
    gouts = [torch.randn(N, D, generator=g).to(device) for _ in range(nq)]

    def run(fn):
        bs = [b.clone().requires_grad_(True) for b in blocks]
        p = partial.clone().requires_grad_(True)
        q = query.clone().requires_grad_(True)
        out = fn(bs, p, q, 1e-6)
        outs = [out] if nq == 1 else list(out)
        loss = sum((o * go).sum() for o, go in zip(outs, gouts))
        loss.backward()
        return [o.detach() for o in outs], [b.grad for b in bs], p.grad, q.grad

    ro, rb, rp, rq = run(block_attn_res_ref)
    fo, fb, fp, fq = run(block_attn_res)
    errs = {}

    def rel(a, b):
        return ((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-12)).item()

    errs["out"] = max(rel(f, r) for f, r in zip(fo, ro))
    errs["d_partial"] = rel(fp, rp)
    errs["d_query"] = rel(fq, rq)
    errs["d_blocks"] = max(rel(f, r) for f, r in zip(fb, rb)) if nb else 0.0
    assert all(o.dtype == torch.float32 for o in fo) and fp.dtype == partial_dtype
    assert all(f.dtype == block_dtype for f in fb) and fq.shape == query.shape
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--shapes", default="", help="override, e.g. 37x64,64x96")
    ap.add_argument("--nbs", default="", help="override the block counts, e.g. 16")
    a = ap.parse_args()
    shapes = [(37, 64), (64, 96), (200, 512)]
    if a.device == "cuda":   # owner D=512 and the scaled ports in use (D=768, 1024, 1280)
        shapes += [(65536, 512), (65536, 1024), (32768, 768), (16384, 1280)]
    if a.shapes:
        shapes = [tuple(int(v) for v in s.split("x")) for s in a.shapes.split(",")]
    nbs = (0, 1, 4) if a.device == "cpu" else (0, 1, 4, 8, 16)   # 16 blocks = 48 layer visits
    if a.nbs:
        nbs = tuple(int(v) for v in a.nbs.split(","))
    worst = 0.0
    seed = 0
    for N, D in shapes:
        for nb in nbs:
            for nq in (1, 3):
                for pdt in (torch.bfloat16, torch.float32):
                    for qscale in (0.0, 1.0, 4.0):
                        seed += 1
                        e = case(N, D, nb, nq, pdt, torch.bfloat16, a.device, seed, qscale)
                        tol = 2e-2 if pdt == torch.bfloat16 else 2e-5
                        # bf16 grads are rounded once from FP32 math: compare at bf16 precision
                        ok = (e["out"] < 1e-5 and e["d_query"] < 1e-4 and e["d_partial"] < tol
                              and e["d_blocks"] < 2e-2)
                        worst = max(worst, e["out"])
                        print(f"N={N:6d} D={D:5d} nb={nb} nq={nq} partial={str(pdt)[6:]:8s} |q|x{qscale}: "
                              + " ".join(f"{k}={v:.1e}" for k, v in e.items()) + ("" if ok else "  FAIL"))
                        assert ok
    print(f"ALL PASS (worst forward rel err {worst:.1e})")


if __name__ == "__main__":
    main()
