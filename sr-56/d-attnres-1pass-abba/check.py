"""Check both arm transitions on one model instance, as in the GPU run."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent/'job'))
import torch
import train as t


def main():
    torch.set_num_threads(1)
    err = t.verify_kernel(torch.device('cpu'))
    assert torch.isfinite(err).all() and err[1] < 1, err
    cfg = dict(t.M.CONFIG, vocab=64, hidden=32, inter=48, heads=2, kv_heads=1, head_dim=16,
               d_rel=4, rel_extent=8, sliding_window_size=8, loop_num_passes=1, checkpoint_loop=True)
    model = t.M.Inkling2Mini(cfg); model.init_weights(99); t.freeze_unused(model)
    initial = {k:v.clone() for k,v in model.state_dict().items()}
    ids = torch.arange(16); cu = torch.tensor([0,7,16],dtype=torch.int32)
    yields = []; original = t.M.Inkling2Mini.hidden
    for arm in t.ARMS:
        model.load_state_dict(initial); opt = t.MuonH(model); model.zero_grad(set_to_none=True)
        with t.select_arm(t.M,arm):
            assert (t.M.Inkling2Mini.hidden is original) == (arm == 'stock')
            assert model.c['checkpoint_loop']
            for _ in range(2):
                logits = model.lm_head(model.hidden(ids,cu).float()); loss = torch.nn.functional.cross_entropy(logits[:-1], ids[1:]); loss.backward()
                opt.step(.01,.004); model.zero_grad(set_to_none=True)
            yields.append((loss.detach(), {k:v.clone() for k,v in model.state_dict().items()}))
        assert t.M.Inkling2Mini.hidden is original
    for output in yields[1:]:
        torch.testing.assert_close(output, yields[0], atol=0, rtol=0)
    print('CPU op error [absolute, scaled]:',err.tolist(),'; matched four two-update fits bitwise')


if __name__ == '__main__':
    main()
