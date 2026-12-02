"""Exercise the trainer's final tournament with synthetic CPU states and scores."""
import ast
import os
import sys
import tempfile
import traceback
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

RECIPE = Path(__file__).resolve().parent / 'recipe'
sys.path.insert(0, str(RECIPE))
from swa_restore import restore_candidate


def tournament():
    tree = ast.parse((RECIPE / 'train.py').read_text())
    start, = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and
              ast.unparse(n.targets[0]) == 'swa_info' and 'int(swa_n)' in ast.unparse(n.value)]
    parent, = [n for n in ast.walk(tree) if isinstance(getattr(n, 'body', None), list) and start in n.body]
    i = parent.body.index(start)
    body = parent.body[i:i+2]
    assert ast.unparse(body[1].test) == 'val_curve_docs'
    return compile(ast.Module(body=body, type_ignores=[]), '<actual tournament>', 'exec')


def check(code, rank, world, expected_winner, fail_at=None):
    ddp = world > 1
    model = torch.nn.Linear(3, 2)
    model.register_buffer('marginal_bias', torch.zeros(2))
    model.register_buffer('empty', torch.empty(0))
    def state(x):
        return {k: torch.full_like(v, x + i) for i, (k, v) in enumerate(model.state_dict().items())}
    def exact(sd):
        for k, v in model.state_dict().items():
            assert torch.equal(v, sd[k]), (rank, k, v, sd[k])
    model.load_state_dict(state(1 + 100 * rank))
    ptrs = [p.data_ptr() for p in model.parameters()]
    evals = []
    def evaluate(*args, **kw):
        stage = len(evals)
        exact(state([1 + 100 * rank, 2, 4][stage]))
        evals.append(stage)
        # Exercise tie preference and the 1e-4 raw retention margin.
        return {'norm_swa': [1., .9, .9], 'plain_swa': [1., .8, .9],
                'raw_final': [1., .99995, .99994]}[expected_winner][stage]
    def restore(m, sd, label, r, w, d):
        if r:
            assert sd is None
        elif label == fail_at:
            sd = dict(sd)
            del sd['marginal_bias']
        restore_candidate(m, sd, label, r, w, d)
    env = dict(torch=torch, dist=dist, traceback=traceback, model=model, rank=rank, world=world,
               use_ddp=ddp, swa_n=1, swa_acc=state(3) if not rank else None, val_curve_docs=[0],
               _build_norm_swa_state_dict=lambda plain, raw: state(4), restore_candidate=restore,
               eval_static_val_bpb=evaluate, smoke_mode=True, device='cpu', step=1, val_curve=[],
               ctok=None, toks=None, cats_mmap=None, offs=None, max_local_toks=1, total_tokens=1, t_train_done=1.)
    with tempfile.TemporaryDirectory() as tmp:
        save = Path(tmp) / 'test.pt'
        msg = None
        try:
            exec(code, env)
            torch.save(model.state_dict(), save)
        except RuntimeError as exc:
            msg = str(exc)
        if fail_at:
            assert not save.exists() and msg and f'cannot install SWA {fail_at}' in msg and 'marginal_bias' in msg, msg
            assert len(evals) == {'plain': 1, 'norm': 2, expected_winner: 3}[fail_at]
        else:
            assert msg is None and save.exists() and len(evals) == 3, msg
            assert env['swa_info']['winner'] == expected_winner == env['val_curve'][0]['winner']
            exact(state({'raw_final': 1, 'plain_swa': 2, 'norm_swa': 4}[expected_winner]))
        assert ptrs == [p.data_ptr() for p in model.parameters()]
        if ddp:
            msgs = [None] * world
            dist.all_gather_object(msgs, msg)
            assert msgs == [msg] * world


if __name__ == '__main__':
    rank = int(os.environ.get('RANK', 0)); world = int(os.environ.get('WORLD_SIZE', 1))
    torch.set_num_threads(1)
    if world > 1:
        dist.init_process_group('gloo', timeout=timedelta(seconds=45))
    try:
        code = tournament()
        for winner in ('plain_swa', 'norm_swa', 'raw_final'):
            check(code, rank, world, winner)
        for label in ('plain', 'norm', 'raw_final'):
            check(code, rank, world, 'raw_final', label)
        print(f'PASS rank={rank}/{world}: three winner paths and three strict-load failures')
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
