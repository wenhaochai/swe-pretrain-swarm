"""Check packing independently of convolution kernels, with seeded model, loss, and gradients."""
import copy
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent / 'job'))
import model as M
import inkling_pack_control as packing


def main():
    torch.set_num_threads(1)
    original = M._SLIDE_PRE, M._MLP_POST
    packing.patch(M)
    candidate = M._SLIDE_PRE, M._MLP_POST
    for passes in (1, 3):
        cfg = dict(M.CONFIG, vocab=256, hidden=64, inter=128, layers=6, heads=4, kv_heads=2,
                   head_dim=16, d_rel=16, rel_extent=32, sliding_window_size=16,
                   loop_start=3, loop_end=6, loop_num_passes=passes, checkpoint_loop=False)
        a = M.Inkling2Mini(cfg)
        a.init_weights(53)
        b = copy.deepcopy(a)
        torch.manual_seed(53)
        optimizers = [torch.optim.SGD(m.parameters(), lr=.01) for m in (a,b)]
        worst = [0., 0., 0.]
        for step in range(8):
            ids = torch.randint(0,256,(47,))
            cu = torch.tensor([0,1,4,11,25,47], dtype=torch.int32)
            logits = []
            for m, opt, stages in zip((a,b), optimizers, (original,candidate)):
                M._SLIDE_PRE, M._MLP_POST = stages
                h = m.hidden(ids, cu, 47)
                l = torch.nn.functional.linear(h.float(), m.lm_head.weight)
                logits.append(l.detach())
                loss = torch.nn.functional.cross_entropy(l[:-1], ids[1:])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            rel = lambda x,y: float((x-y).abs().max() / y.abs().max().clamp_min(1e-7))
            with torch.no_grad():
                metrics = [rel(logits[1], logits[0]), max(rel(q.grad,p.grad) for p,q in zip(a.parameters(),b.parameters()) if p.grad is not None), max(float((p-q).abs().max()) for p,q in zip(a.parameters(),b.parameters()))]
                assert all(x == x for x in metrics), metrics
                worst = list(map(max,worst,metrics))
        print(f'{passes}-pass 8-step max logit rel, grad rel, absolute weight diff: {worst}', flush=True)
        assert worst[0] < .01 and worst[1] < .03 and worst[2] < .0002, worst


if __name__ == '__main__':
    main()
