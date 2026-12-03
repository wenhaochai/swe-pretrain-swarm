import os, sys, torch
os.environ["TRITON_INTERPRET"] = "1"
sys.path.insert(0, "/workspace/exp_sb")
import inkling_static_sconv as S
torch.manual_seed(0)
for N, C in ((600, 200), (37, 64), (5, 130), (300, 96)):
    seg = torch.cumsum((torch.rand(N) < 0.03).long(), 0)
    same = [(seg[k:] == seg[:-k]).float().unsqueeze(-1) for k in (1, 2, 3)]
    ds = torch.zeros(N, dtype=torch.int32)
    for n in range(1, N):
        ds[n] = ds[n-1] if seg[n] == seg[n-1] else n
    x = torch.randn(N, C); gy = torch.randn(N, C); w = torch.randn(4, 1, C) * 0.3
    for scale in (S._INV_SQRT5, 1.0):
        dx_r, dw_r = S._cpu_bwd_same(gy, x, w, *same, scale=scale)
        for nm in S.BWD_VARIANTS:
            for use_ds in (False, True):
                if use_ds:
                    dx, dw = S._bwd_launch(gy, x, w.reshape(4, C), x, x, x, ds, 0, 0, 0, N, C, scale, True, nm)
                else:
                    sp = [S._safe_mask_ptr(s, x) for s in same]
                    dx, dw = S._bwd_launch(gy, x, w.reshape(4, C), sp[0][0], sp[1][0], sp[2][0], x, sp[0][1], sp[1][1], sp[2][1], N, C, scale, False, nm)
                e1 = ((dx - dx_r).norm() / dx_r.norm()).item(); e2 = ((dw.reshape(4,1,C) - dw_r).norm() / dw_r.norm()).item()
                flag = "" if max(e1, e2) < 1e-5 else "  <<<<< FAIL"
                print(f"N={N} C={C} sc={scale:.3f} {nm:16s} ds={use_ds:d} dx={e1:.1e} dw={e2:.1e}{flag}")
