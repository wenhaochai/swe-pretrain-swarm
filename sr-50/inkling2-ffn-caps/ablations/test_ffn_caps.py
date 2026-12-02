"""Exercise the production MLP post path against explicit capped/uncapped activations."""
from pathlib import Path
import sys
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ffn_caps import R, ARMS


def test_caps():
    torch.manual_seed(7)
    dt = torch.float32
    h = torch.randn(10,8, dtype=dt, requires_grad=True)
    wg,wu = [torch.randn(12,8, requires_grad=True) for _ in range(2)]
    wd = torch.randn(8,12, requires_grad=True); ln = torch.ones(8)
    conv = torch.randn(4,1,8); idx = torch.arange(10)
    doc = idx // 5
    masks = [(doc[d:] == doc[:-d])[:,None].float() for d in (1,2,3)]
    probe = torch.randn(10,8); eps = 1e-6
    for gate,up in ARMS.values():
        y = R.M._MLP_POST(h,ln,wg,wu,wd,conv,*masks,gate,up,eps)
        x = R.M.rms_norm_f32(h,ln,eps); g,u = F.linear(x,wg), F.linear(x,wu)
        gc = 4.*torch.tanh(g/4.) if gate else g
        uc = 25.*torch.tanh(u/25.) if up else u
        ref = R.M.static_sconv(F.linear(gc*torch.sigmoid(g)*uc,wd),conv,*masks)
        torch.testing.assert_close(y,ref)
        for a,b in zip(torch.autograd.grad((y*probe).sum(),(h,wg,wu,wd)),torch.autograd.grad((ref*probe).sum(),(h,wg,wu,wd))):
            torch.testing.assert_close(a,b)


if __name__ == '__main__':
    test_caps(); print('Four MLP cap settings match explicit outputs and gradients on CPU.')
