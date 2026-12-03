"""Exercise the job-0 trace reducer against the submitted 384-step schedule."""
import ast
import importlib.util
from pathlib import Path

root = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('pairs', root/'analyze_pairs.py')
pairs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pairs)
source = root/'job'/'train.py'
body = ast.parse(source.read_bytes()).body
nodes = [n for n in body if (isinstance(n, ast.FunctionDef) and n.name == 'step_clock_frac') or
         (isinstance(n, ast.Assign) and any(getattr(t, 'id', None) == 'CONTROL_STEP_KNOTS' for t in n.targets))]
ns = {}; exec(compile(ast.Module(nodes, type_ignores=[]), str(source), 'exec'), ns)
ends = [next(i for i in range(1,385) if ns['step_clock_frac'](i/384)>=threshold) for threshold in (.2,.7,1.)]
assert ends == [95,314,384]


def trace(steps, fallback=False):
    rows = []
    for i in range(1,steps+1):
        stage = next(s for s,end in enumerate(ends) if i<=end); idx = i-([0]+ends)[stage]
        arm = 'ABBABAAB'[(idx-1)%8]; prefix = 6 if arm=='A' or (fallback and stage==2) else [0,0,2][stage]
        rows.append(f'[paired] stage={stage+1} idx={idx} arm={arm} prefix={prefix} ms={100 if arm=="A" else 80} gib=45')
    return pairs.summarize('\n'.join(rows))


if __name__=='__main__':
    assert [trace(384)[s]['pairs'] for s in (1,2,3)] == [9,25,6]
    assert trace(329)[3]['pairs']==0 and trace(330)[3]['pairs']==1
    assert trace(346)[3]['pairs']==2 and trace(384, fallback=True)[3]['pairs']==0
    assert trace(384, fallback=True)[3]['excluded_observed_cycles'] == dict(warmup=1, profiled=1, incomplete=1, equal_prefix=6)
    tail = '\n'.join(f'[paired] stage=3 idx={i} arm={"ABBABAAB"[(i-1)%8]} prefix={6 if "ABBABAAB"[(i-1)%8]=="A" else 2} ms=100 gib=45' for i in range(29,46))
    report = pairs.summarize(tail)[3]
    assert (report['first_observed_step'], report['last_observed_step'], report['pairs']) == (29,45,1)
    assert report['excluded_observed_cycles'] == dict(warmup=0, profiled=0, incomplete=2, equal_prefix=0)
    assert report['observed_prefixes'] == {'A':[6], 'B':[2]}
    assert trace(384, fallback=True)[3]['observed_prefixes'] == {'A':[6], 'B':[6]}
    assert pairs.summarize(tail.splitlines()[0])[3]['observed_prefixes'] == {'A':[], 'B':[2]}
    print('Stage ends 95/314/384. Eligible complete cycles 9/25/6; S3 first at update 330, second at 346. Six-vs-six fallback excluded.')
