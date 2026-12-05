import os, sys
os.environ["TRITON_INTERPRET"] = "1"
sys.path.insert(0, "/workspace/exp_a4p2")
import torch, inkling_static_sconv as SS
torch.manual_seed(1)
N, C = 200, 96
SS.BWD_IMPL[C] = "scan_r64_c256w2"
seg = torch.cumsum((torch.rand(N) < 0.03).long(), 0)
same = [(seg[k:] == seg[:-k]).float().unsqueeze(-1) for k in (1, 2, 3)]
x = torch.randn(N, C).bfloat16(); w = torch.randn(4, 1, C) * 0.3
sc = 2.0 ** torch.randint(-2, 3, (C,)).float(); res = torch.randn(N, C); go = torch.randn(N, C).bfloat16().float()
o = {}
for b2 in (False, True):
    xs, ws, scs, rs = [t.clone().requires_grad_(True) for t in (x, w, sc, res)]
    SS.static_sconv_res(xs, ws, *same, scs, rs, False, bwd2=b2).backward(go)
    o[b2] = (xs.grad, ws.grad, scs.grad)
print("dx bitwise equal vs phase-1 scan:", torch.equal(o[False][0], o[True][0]), " dw equal:", torch.equal(o[False][1], o[True][1]))
