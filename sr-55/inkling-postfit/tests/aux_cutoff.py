"""Verify the revised pilot's scheduled work transition and timing exposure."""
import ast
import json
import math
from pathlib import Path
import runpy
import statistics

root = Path(__file__).resolve().parents[1]
report = runpy.run_path(str(root/'tests/read_abba.py'))['report']
tree = ast.parse((root/'train.py').read_text())
ns = {}
selected = [x for x in tree.body if (isinstance(x, ast.Assign) and isinstance(x.targets[0], ast.Name)
            and x.targets[0].id == 'CONTROL_STEP_KNOTS') or (isinstance(x, ast.FunctionDef) and x.name == 'step_clock_frac')]
exec(compile(ast.Module(body=selected,type_ignores=[]), '<schedule>', 'exec'),ns)
def arg(name):
    [val] = [kw.value for node in ast.walk(tree) if isinstance(node,ast.Call) and node.args
             and isinstance(node.args[0],ast.Constant) and node.args[0].value == '--'+name
             for kw in node.keywords if kw.arg == 'default']
    return ast.literal_eval(val)

end = arg('stage2_end')
assert arg('mtp2_weight') > 0 and arg('mtp3_weight') > 0
for steps in (160, arg('max_steps')):
    on = lambda step: ns['step_clock_frac']((step-.5)/steps) < end
    cut = next(s for s in range(1,steps+1) if not on(s))
    rows = []
    for k in range(16):
        b = k % 8 in (1,2,4,7)
        ms = statistics.median(100 if on(s) else 80 for s in range(10+8*k,17+8*k))
        rows.append(dict(stage=1,slot=k,saved_layers=6 if b else 0,ms=ms))
    r = report(rows,32768*16,cut)
    assert r['pre_cutoff_speed_ratio'] == 1
    if steps == 160:
        assert cut == 132 and r['contains_aux_cutoff_block'] and math.isclose(r['speed_ratio'],1.25**(1/8))
    else:
        assert steps == 176 and cut == 145 and not r['contains_aux_cutoff_block'] and r['speed_ratio'] == 1
        assert report(rows,32768*16) == r
    print(json.dumps(dict(updates=steps,first_aux_off_step=cut,synthetic_pooled_ratio=r['speed_ratio'])))
