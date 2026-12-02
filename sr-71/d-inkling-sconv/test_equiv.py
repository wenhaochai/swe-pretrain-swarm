"""Equivalence of inkling_sconv.dynamic_sconv against the owner's dynamic_sconv (forward and every gradient).

    python3 test_equiv.py [--device cuda] [--compile]
--compile also checks the owner's `_full_attn_pre` under torch.compile with the op patched in, against eager owner.
"""
import argparse
import importlib.util
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inkling_sconv  # noqa: E402


def load_owner(model_dir, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(model_dir, "model.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m   # Dynamo resolves globals of compiled functions through sys.modules
    spec.loader.exec_module(m)
    return m


def rel(a, b):
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def masks(N, device, g):
    seg = torch.cumsum((torch.rand(N, generator=g) < 0.05).long(), 0).to(device)   # random document starts
    return [(seg[k:] == seg[:-k]).float().unsqueeze(-1) if N > k else torch.zeros(0, 1, device=device)
            for k in (1, 2, 3)]


def case(M, N, D, KV, hd, dt, device, g):
    C = KV * hd
    x = torch.randn(N, C, generator=g).to(device, dt)
    dyn_in = torch.randn(N, D, generator=g).to(device, torch.bfloat16)
    st = (torch.randn(4, 1, C, generator=g) * 0.3).to(device)
    wp = (torch.randn(KV * 4, D, generator=g) * D ** -0.5).to(device)
    s1, s2, s3 = masks(N, device, g)
    gy = torch.randn(N, C, generator=g).to(device, dt)
    outs = {}
    for name, fn in (("owner", M.dynamic_sconv), ("op", inkling_sconv.dynamic_sconv)):
        leaves = [t.detach().clone().requires_grad_(True) for t in (x, dyn_in, st, wp)]
        y = fn(leaves[0], leaves[1], leaves[2], leaves[3], s1, s2, s3, KV)
        y.backward(gy)
        outs[name] = [y.detach()] + [t.grad for t in leaves]
    names = ("y", "dx", "d_dyn_in", "d_static", "d_wproj")
    errs = {n: rel(a, b) for n, a, b in zip(names, outs["op"], outs["owner"])}
    exact = torch.equal(outs["op"][0], outs["owner"][0])
    return errs, exact


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/opt/start/arch/inkling_2_mini")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--backend", default="", help="torch.compile backend (default: inductor on cuda, aot_eager on cpu)")
    a = ap.parse_args()
    a.backend = a.backend or ("inductor" if a.device == "cuda" else "aot_eager")   # no C++ compiler in the CPU sandbox
    M = load_owner(a.model_dir, "owner_sconv_ref")
    g = torch.Generator().manual_seed(0)
    worst, ok = 0.0, True
    shapes = [(1, 64, 2, 16), (2, 64, 2, 16), (3, 64, 2, 16), (4, 64, 2, 16), (37, 64, 2, 16), (1000, 96, 4, 8),
              (4096, 512, 2, 64)]
    if a.device == "cuda":
        shapes += [(65536, 512, 2, 64), (65536, 1024, 4, 64)]
    for N, D, KV, hd in shapes:
        for dt in (torch.bfloat16, torch.float32):
            errs, exact = case(M, N, D, KV, hd, dt, a.device, g)
            tol = 1e-5 if dt == torch.float32 else 1e-2   # bf16 dx: one rounding of a differently ordered sum
            bad = [k for k, v in errs.items() if v > (tol if k in ("dx",) else 1e-5)]
            ok &= not bad and exact
            worst = max(worst, max(v for k, v in errs.items() if k != "dx"))
            print(f"N={N:6d} D={D:5d} KV={KV} hd={hd:3d} {str(dt)[6:]:8s} fwd bitwise={exact} "
                  + " ".join(f"{k}={v:.1e}" for k, v in errs.items()) + (f"  FAIL {bad}" if bad or not exact else ""))
    if a.compile:
        ok &= check_compiled(a, g)
    print(("ALL PASS" if ok else "SOME FAIL") + f" (worst non-dx rel err {worst:.1e})")
    sys.exit(0 if ok else 1)


def check_compiled(a, g):
    """Owner `_full_attn_pre` eager vs torch.compile with the op patched in: every output and input gradient."""
    Mo = load_owner(a.model_dir, "owner_pre_eager")
    Mp = inkling_sconv.patch(load_owner(a.model_dir, "owner_pre_patched"))
    c = Mo.CONFIG
    D, H, KV, hd, dr = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["d_rel"]
    N = 2048
    bf = torch.bfloat16

    def p(*s):
        return (torch.randn(*s, generator=g) * 0.05).to(a.device)

    s1, s2, s3 = masks(N, a.device, g)
    ins = [torch.randn(N, D, generator=g).to(a.device, bf) for _ in range(3)]
    ws = [p(H * hd, D), p(H * hd), p(KV * hd, D), p(4, 1, KV * hd), p(KV * 4, D), p(KV * hd, D), p(4, 1, KV * hd),
          p(KV * 4, D), p(H, D), p(H * dr, D), p(H * dr)]
    ls = (torch.rand(N, generator=g) + 1).to(a.device)
    gos = None
    res = {}
    for name, fn in (("eager", Mo._full_attn_pre), ("compiled", torch.compile(Mp._full_attn_pre, dynamic=False, backend=a.backend))):
        leaves = [t.detach().clone().requires_grad_(True) for t in ins + ws]
        out = fn(*leaves, ls, s1, s2, s3, H, KV, hd, dr, 2 * hd ** 0.5, 8.0, 1e-6)
        if gos is None:
            gos = [torch.randn(o.shape, generator=g).to(a.device, o.dtype) for o in out]
        torch.autograd.backward(list(out), gos)
        res[name] = [o.detach() for o in out] + [t.grad for t in leaves]
    errs = [rel(x, y) for x, y in zip(res["compiled"], res["eager"])]
    ok = max(errs) < 2e-2   # bf16 outputs; compiled vs eager fusion rounding
    print(f"[compile:{a.backend}] _full_attn_pre compiled+op vs eager owner: max rel err {max(errs):.1e} over {len(errs)} tensors "
          f"(outputs {', '.join(f'{e:.1e}' for e in errs[:5])})" + ("" if ok else "  FAIL"))
    return ok


if __name__ == "__main__":
    main()
