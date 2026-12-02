"""Compare two scorer loaders on the same locally produced checkpoint. No data split is opened."""
import argparse
import importlib.util
import json
import tempfile
from pathlib import Path

import torch


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fixture(root, ckpt):
    parent = module('fixture_parent', root.parent / 'inkling2-unloop24-xsa-mhar-60m/recipe/model.py')
    cfg = dict(parent.CONFIG, layers=6, hidden=32, inter=64, heads=4, kv_heads=2,
               head_dim=8, d_rel=4, rel_extent=32, loop_num_passes=1, loop_start=2,
               loop_end=4, n_layers_per_attn_res_block=2, vocab=258, seq_len=128,
               bos_id=256, eos_id=257)
    parent.CopyTikTok(r'(?s).', {bytes([i]):i for i in range(256)},
                      {'<bos>':256,'<eos>':257}, 258, 256, 257).save(str(ckpt/'custom_tok.json'))
    m = parent.Inkling2Mini(cfg); m.init_weights(51)
    torch.save(m.state_dict(), ckpt/'model.pt')
    (ckpt/'config.json').write_text(json.dumps({'model':cfg}))


@torch.no_grad()
def check(root, ckpt, device):
    candidate = module('candidate', root / 'recipe/model.py')
    parent = module('parent', root.parent / 'inkling2-unloop24-xsa-mhar-60m/recipe/model.py')
    old, new = parent.load(str(ckpt), device), candidate.load(str(ckpt), device)
    expected = candidate._bf16_score_names(new.model, device)
    assert expected <= new.model.state_dict().keys()
    for k, v in new.model.state_dict().items():
        dtype = torch.bfloat16 if k in expected else torch.float32
        assert v.dtype == dtype and torch.equal(v, old.model.state_dict()[k].to(dtype)), k
    gen = torch.Generator().manual_seed(51)
    v = new.model.c['vocab']; eos = new.eos_id
    for shape in ((1, 1), (2, 19), (1, 128)):
        ids = torch.randint(0, v, shape, generator=gen); ids[:, shape[-1]//2] = eos
        d = ids.to(device); cu, mx = parent.doc_boundaries(d, eos_id=eos)
        h = old.model.hidden(d.flatten(), cu, mx); j = new.model.hidden(d.flatten(), cu, mx)
        assert torch.equal(h, j)
        x = old.logits(ids); y = new.logits(ids)
        assert torch.equal(x, y) and x.isfinite().all() and y.dtype == torch.float32, (shape, int(x.isnan().sum()), int(y.isnan().sum()), (x-y).abs().nan_to_num().max().item())
        if ids.shape[-1] > 1:
            changed = ids.clone(); cut = shape[-1]//2; changed[:,cut:] = (changed[:,cut:]+1)%v
            assert torch.equal(y[:,:cut], new.logits(changed)[:,:cut])
        assert torch.equal(y, new.logits(ids))
    assert new._head_cast is None and (old._head_cast is not None) == (torch.device(device).type == 'cuda')
    with torch.device('meta'):
        prod = candidate.Inkling2Mini(dict(candidate.CONFIG,layers=24,loop_num_passes=1,hidden=1024,inter=3072,heads=16,kv_heads=4,head_dim=64))
    leaves = prod.state_dict(); names = candidate._bf16_score_names(prod, 'cuda')
    n = sum(leaves[k].numel() for k in names)
    return dict(test_shapes=[[1,1],[2,19],[1,128]],device=device,exact_logits=True,causal_diff=0,repeat_diff=0,
                production_cast_tensors=len(names),production_cast_elements=n,
                estimated_cuda_parameter_bytes_saved=2*n,estimated_cuda_head_cache_bytes_avoided=2*prod.lm_head.weight.numel())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('ckpt',type=Path,nargs='?')
    parser.add_argument('--device',default='cpu',choices=('cpu','cuda'))
    args = parser.parse_args(); torch.set_num_threads(1)
    root = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = args.ckpt or Path(tmp)
        if args.ckpt is None:
            fixture(root, ckpt)
        print(json.dumps(check(root, ckpt, args.device), indent=2))
