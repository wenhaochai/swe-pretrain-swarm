"""Run from a clean cwd: python3 -IB verify.py REPO JOB6_TAR CANDIDATE_TAR.
Archives are read as data only; only the reviewed, digest-pinned optimizer from
own Git history and the prescribed one-line edit are executed. No payload imports.
"""
import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile

assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import torch
from torch import nn

torch.set_num_threads(1)
repo, job6, candidate = map(Path, sys.argv[1:])
base = '9c2f01c65391cbb397e0a2bad13ce111e14ec82f'
base_dir = 'sr-46/inkling2-sysmacro-preflightfix-60m'
new_dir = 'sr-46/inkling2-sysmacro-unitproj-fixed-60m'
names = 'atomic_tagger.py budget.json cuda_kernels.py inkling_attn_fused.py inkling_attnres.py inkling_sconv.py model.py optim_zero1.py source_bytes.py train.py'.split()
sha = lambda raw: hashlib.sha256(raw).hexdigest()

def members(path, digest):
    assert sha(path.read_bytes()) == digest
    with tarfile.open(path, 'r:gz') as t:
        ms = t.getmembers()
        assert [m.name for m in ms] == names
        assert all(m.type == tarfile.REGTYPE and m.size < 2**20 and m.mode == 0o644 and m.uid == m.gid == m.mtime == 0 for m in ms)
        return {m.name: t.extractfile(m).read() for m in ms}

a = members(job6, '228458919951da0d1cd556d76372f9aafc13966846d1af84b8fc664225313b82')
b = members(candidate, '3fee3d4459debd14d1bd2534aa8477425435af61d3531dd463bf853f5ee17154')
parent = {n: subprocess.check_output(['git', '-C', str(repo), 'cat-file', 'blob', f'{base}:{base_dir}/{n}']) for n in names}
assert parent == a and all((repo / new_dir / n).read_bytes() == b[n] for n in names)
assert [n for n in names if a[n] != b[n]] == ['optim_zero1.py']
assert b'[preflight] peak N_loc={N_loc} (T={T_final}, split_ckpt=' in b['train.py']
assert b'B_loc={B_loc}' not in b['train.py']
old = parent['optim_zero1.py']
tag = b'"params": [proj], "lr": 0.0, "lr_scale": '
expr = tag + b'0.5 / math.sqrt(proj.shape[1])'
assert old.count(expr) == 1
new = old.replace(expr, tag + b'1.0')
assert b['optim_zero1.py'] == new
assert sha(old) == 'ae7ede4152f65b120f1485c39dd72f5ef464d8f770922a61fff2ec8ef01de36a'
assert sha(new) == 'fdf9a8efa16c1bc8fed4d0dee8288108d1eebd83514141873f6bfa61554f02fc'

# Full memory shapes from CONFIG and EosHydraNgramMemory. Small stand-ins only
# for non-memory parameters; exercise all three real optimizer routes on CPU.
class Fixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(32, 16)
        self.layers = nn.ModuleList([nn.Linear(16, 8)])
        self.lm_head = nn.Linear(16, 32, bias=False)
        self.memory = nn.Module()
        self.memory.tables = nn.ModuleList(nn.Embedding(r, 40) for r in (4093, 4091, 4079, 4073))
        self.memory.ngram_proj = nn.Linear(160, 1024, bias=False)
        nn.init.zeros_(self.memory.ngram_proj.weight)

def probe(source, scale):
    torch.manual_seed(46)
    m = Fixture()
    namespace = {'__name__': 'reviewed_own_optimizer'}
    exec(compile(source, '<reviewed own optimizer>', 'exec'), namespace)
    opt = namespace['ShardedInklingMuonH'](m, rank=0, world=1)
    p = m.memory.ngram_proj.weight
    gs = opt.adam.param_groups
    assert [id(q) for q in opt.muon_params] == [id(m.layers[0].weight)] and opt.head is m.lm_head.weight
    assert len(gs) == 2 and list(map(id, gs[1]['params'])) == [id(p)] and gs[1]['lr_scale'] == scale
    assert list(map(id, gs[0]['params'])) == list(map(id, [m.embed.weight, *(t.weight for t in m.memory.tables), m.layers[0].bias])) and gs[0]['lr_scale'] == 1
    snapshot = {n: v.detach().clone() for n, v in m.named_parameters()}
    history = []
    for lr in (.002, .0005):
        opt.zero_grads()
        for v in opt.adam_params:
            v.grad.fill_(.0001)  # no clipping in either flat slice
        opt.muon_params[0].grad = torch.randn_like(opt.muon_params[0])
        opt.step(lr=.01, adam_lr=lr, gW_full_or_pad=torch.randn_like(opt.head), head_works_list=[])
        opt.sync_fp32_to_model()  # head_sh is the live head, not model.lm_head
        assert [g['lr'] for g in gs] == [lr, lr * scale]
        for n, v in m.named_parameters():
            assert torch.isfinite(v).all() and not torch.equal(snapshot[n], v)
        snapshot = {n: v.detach().clone() for n, v in m.named_parameters()}
        history.append(snapshot)
    return history

quiet = .5 / math.sqrt(160)
for parent_step, candidate_step in zip(probe(old, quiet), probe(new, 1.)):
    for n in parent_step:
        if n == 'memory.ngram_proj.weight':
            assert not torch.equal(parent_step[n], candidate_step[n])
            torch.testing.assert_close(parent_step[n], candidate_step[n] * quiet, rtol=1e-6, atol=0.)
        else:
            assert torch.equal(parent_step[n], candidate_step[n])
print('PASS: ten pinned members; repaired train.py; only projection scale changed. Two CPU ShardedInklingMuonH steps; exact non-projection parity, projection update ratio', 1/quiet)
