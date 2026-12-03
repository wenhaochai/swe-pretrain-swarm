"""Exercise real stock _M.logits with a synthetic routed body; not an attention/kernel test."""
import sys
from pathlib import Path
here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parent / 'kernel-v2-control/job')]
import torch
import model as M
from score_gate import check_logits

class Stub(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.c = {'sliding_window_size':1024, 'eos_id':1}
        self.lm_head = torch.nn.Linear(1, 8, bias=False)
        self.head_surface_rows = None
        self.layers = [None]*12

    def hidden(self, ids, cu, mx, num_passes=None):
        assert cu.tolist() == [0,41,1130] and mx == 1089 and torch.is_inference_mode_enabled()
        x = torch.ones_like(ids[:,None], dtype=torch.float32)
        for _ in self.layers:
            x = M._MLP_POST_NORMED(x)
        return x

identity = lambda x: x
def bad_tail(x):
    y = x.clone()
    y[-65:] *= 1.0005
    return y

old = M._MLP_POST_NORMED
try:
    M._MLP_POST_NORMED = identity
    model = Stub()
    assert check_logits(M, model, None, [identity,identity], 'cpu') == [0.0]*4
    try:
        check_logits(M, model, None, [identity,bad_tail], 'cpu')
    except ValueError as exc:
        import ast
        full, tail = ast.literal_eval(str(exc).split(': ',1)[1])[-2:]
        assert full < .003 < tail
    else:
        raise AssertionError('tail corruption was not caught')
    assert model.training and M._MLP_POST_NORMED is identity
finally:
    M._MLP_POST_NORMED = old
print('Pass: exact pair and tail-only corruption in stock logits wrapper on synthetic CPU body.')
