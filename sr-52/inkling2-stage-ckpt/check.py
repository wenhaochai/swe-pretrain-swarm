"""Compare stage-aware replay to the unchanged macro recipe over three SGD steps."""
import importlib.util
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'recipe'))
import model as candidate
spec = importlib.util.spec_from_file_location('original_inkling', ROOT.parent / 'inkling2-unloop24-sysmacro-60m/recipe/model.py')
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)


def train(module, batches, counts):
    c = dict(module.CONFIG, hidden=32, inter=64, heads=4, kv_heads=2, head_dim=8,
             vocab=256, bos_id=254, eos_id=255, seq_len=96, d_rel=4, rel_extent=24,
             sliding_window_size=24, partial_ckpt_max_tokens=96)
    torch.manual_seed(52)
    net = module.Inkling2Mini(c)
    net.init_weights(52)
    opt = torch.optim.SGD(net.parameters(), lr=.01)
    for ids,expected in zip(batches,counts):
        opt.zero_grad(set_to_none=True)
        cu,mx = module.doc_boundaries(ids,eos_id=255)
        with patch.object(module,'grad_ckpt',wraps=module.grad_ckpt) as ck:
            h=net.hidden(ids.flatten(),cu,mx)
            z=net.lm_head(h).reshape(*ids.shape,-1)
            keep=(ids[:,:-1]!=255)&(ids[:,1:]!=255)
            loss=F.cross_entropy(z[:,:-1][keep],ids[:,1:][keep]); loss.backward()
        assert ck.call_count == expected, (ck.call_count,expected)
        opt.step()
        print(f'{module.__name__} shape={tuple(ids.shape)} checkpoints={ck.call_count} loss={loss.item():.7f}',flush=True)
        yield z.detach(),loss.detach(),{n:p.grad for n,p in net.named_parameters() if p.grad is not None},dict(net.named_parameters())


if __name__ == '__main__':
    torch.set_num_threads(1)
    rng=torch.Generator().manual_seed(5204)
    batches=[torch.randint(1,254,shape,generator=rng) for shape in [(2,48),(1,96),(2,96)]]
    for ids in batches: ids[:,32]=255
    for a,b in zip(train(original,batches,[36,36,36]),train(candidate,batches,[24,24,36])):
        for i in (0,1): torch.testing.assert_close(a[i],b[i],atol=0,rtol=0)
        for i in (2,3):
            assert a[i].keys()==b[i].keys()
            for k in a[i]:
                torch.testing.assert_close(a[i][k],b[i][k],atol=0,rtol=0,msg=lambda m:k+': '+m)
    print('All outputs, gradients and updated parameters matched.',flush=True)
