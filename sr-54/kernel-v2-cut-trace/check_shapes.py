"""Evaluate the published control's stage-building statements at default CLI values."""
import ast
from pathlib import Path
from types import SimpleNamespace

trainer = Path(__file__).resolve().parents[1] / 'kernel-v2-control/job/train.py'
tree = ast.parse(trainer.read_bytes())
keys = {'seq_len','batch','prog_3stage','max_steps','stage3_double_batch','layers',
        'ensemble','m1_layers','m1_mlp_dim','hidden','mlp_dim','stage1_end','stage2_end'}
values = {}
for n in ast.walk(tree):
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'add_argument' and n.args:
        key = getattr(n.args[0], 'value', None)
        if isinstance(key, str) and key.removeprefix('--') in keys:
            values[key[2:]] = ast.literal_eval(next(k.value for k in n.keywords if k.arg == 'default'))
assert set(values) == keys

def assigns(n, name):
    return isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)

blocks = []
for n in ast.walk(tree):
    body = getattr(n, 'body', None)
    if isinstance(body, list):
        for i, stmt in enumerate(body):
            if assigns(stmt, 'T_final') and any(assigns(s, 'max_local_toks') for s in body[i:]):
                end = next(j for j in range(i,len(body)) if assigns(body[j], 'max_local_toks'))
                blocks.append(body[i:end+1])
assert len(blocks) == 1
world = 8
env = dict(args=SimpleNamespace(**values), world=world)
exec(compile(ast.Module(body=blocks[0], type_ignores=[]), str(trainer), 'exec'), env)
rows = [(t,b,(b//world)*t) for t,b,_ in env['stages']]
print('stock stages (T, global batch, tokens per rank):', rows)
assert rows == [(16384,16,32768),(32768,8,32768),(32768,8,32768)]
assert env['max_local_toks'] == 32768
