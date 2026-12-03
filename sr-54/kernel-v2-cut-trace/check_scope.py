"""Exercise lazy Dynamo dispatch with a recording CPU backend, not Inductor lowering."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from trace import M, config, torch

seen = []
def backend(budget):
    def compile_region(gm, inputs):
        with config.patch(activation_memory_budget=budget):
            seen.append((config.activation_memory_budget, torch.is_inference_mode_enabled()))
            return gm.forward
    return compile_region

original = M._MLP_POST_NORMED
fallback = M._MLP_POST
def check():
    initial = config.activation_memory_budget
    arms = {b: torch.compile(original, backend=backend(b), fullgraph=True, dynamic=False)
            for b in (1., .75)}
    torch.manual_seed(54)
    for n in (97, 129):
        d, i = 32, 96
        h = torch.randn(n, d, dtype=torch.bfloat16, requires_grad=True)
        g, u, w, c, s = (torch.randn(shape, requires_grad=True) for shape in
                         ((i,d), (i,d), (d,i), (4,1,d), (d,)))
        seg = torch.arange(n) // 13
        masks = [(seg[k:] == seg[:-k]).float()[:,None] for k in (1,2,3)]
        args = h, g, u, w, c, *masks, 4., 25., s
        for inference in (False, True):
            with torch.inference_mode(inference):
                ref = original(*args)
                for j, b in enumerate((1., .75, .75, 1.)):
                    before = len(seen)
                    M._MLP_POST_NORMED = arms[b]
                    torch.testing.assert_close(M._MLP_POST_NORMED(*args), ref, atol=0, rtol=0)
                    print(n, inference, b, seen[before:])
                    # Dynamo's backend invocation need not inherit caller inference mode.
                    assert [budget for budget, _ in seen[before:]] == ([b] if j < 2 else [])
                    assert config.activation_memory_budget == initial and M._MLP_POST is fallback

try:
    check()
finally:
    M._MLP_POST_NORMED = original
