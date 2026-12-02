"""Synthetic auto/293 vs auto/350 trunk parity: no corpus, pretrained state or payload edits."""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import torch
import torch.nn.functional as F

torch.set_num_threads(1)


def load_module(repo, number, directory):
    def show(ref):
        return subprocess.check_output(['git', '-C', repo, 'show', ref])
    record = json.loads(show(f'origin/main:auto/{number}.json'))
    subdir = record['branch'] + ('/recipe' if number == 350 else '')
    files = ['model.py'] if number == 293 else ['model.py', 'inkling_sconv.py', 'inkling_attnres.py', 'inkling_attn_fused.py']
    for filename in files:
        source = show(f"{record['commit']}:{subdir}/{filename}")
        assert hashlib.sha256(source).hexdigest() == record['files_sha256'][filename]
        (directory / filename).write_bytes(source)
    spec = importlib.util.spec_from_file_location(f'trunk{number}', directory / 'model.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def measure(mod, initial, ids, cfg):
    model = mod.Inkling2Mini(dict(mod.CONFIG, **cfg))
    model.load_state_dict(initial, strict=True)
    cu, mx = mod.doc_boundaries(ids, cfg['eos_id'])
    h = model.hidden(ids.flatten(), cu, mx)
    logits = F.linear(h.float(), model.lm_head.weight.float())
    targets = torch.roll(ids, -1, 1).flatten()
    mask = ids.ne(cfg['eos_id']); mask[:, -1] = False
    loss = F.cross_entropy(logits[mask.flatten()], targets[mask.flatten()]); loss.backward()
    grads = {n:p.grad for n,p in model.named_parameters() if p.grad is not None}
    assert all(torch.isfinite(x).all() for x in [h, logits, loss, *grads.values()])
    return h.detach(), logits.detach(), grads


def compare(ref, other):
    rh, rl, rg = ref; h, l, g = other
    assert rg.keys() == g.keys()
    diff = {k:(g[k].float()-v.float()).abs().max().item() for k,v in rg.items()}
    nonzero = {k:v for k,v in diff.items() if v}
    error = sum((g[k].double()-v.double()).square().sum().item() for k,v in rg.items())
    norm = sum(v.double().square().sum().item() for v in rg.values())
    print('global_grad_rel_l2', (error/norm)**0.5, 'hidden_max', (rh-h).abs().max().item(), 'logits_max', (rl-l).abs().max().item(),
          'grad_tensors', len(g), 'different', len(nonzero), 'largest', sorted(nonzero.items(),key=lambda kv:-kv[1])[:3], flush=True)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        old = load_module(sys.argv[1],293,Path(a)); new = load_module(sys.argv[1],350,Path(b))
        for seed in [47, 71]:
            torch.manual_seed(seed)
            ids=torch.randint(0,253,(2,96)); ids[0,[0,17,18,53]]=255; ids[1,[3,86]]=255
            cfg=dict(hidden=64,inter=192,vocab=256,heads=4,kv_heads=2,head_dim=16,d_rel=16,
                     sliding_window_size=32, rel_extent=48, seq_len=96, bos_id=254,eos_id=255,
                     qk_l2_clip_threshold=8., loop_gate_rank=16, checkpoint_loop=True)
            init=old.Inkling2Mini(dict(old.CONFIG,**cfg)); init.init_weights(seed)
            state=init.state_dict()
            for passes in [1,3]:
                cfg['loop_num_passes']=passes
                ref=measure(old,state,ids,cfg)
                for conv in ['custom','reference']:
                    new.dynamic_sconv = new._inkling_sconv.dynamic_sconv if conv=='custom' else old.dynamic_sconv
                    print('seed',seed,'passes',passes,'split-checkpoint',conv,end=' ')
                    compare(ref,measure(new,state,ids,dict(cfg,split_checkpoint_loop=True)))
