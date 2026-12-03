"""Validate exact archive delta and exercise the trusted trainer's schedule branch."""
import ast
import hashlib
import json
import math
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
REF=HERE.parent/'data-ref-v1-15m/recipe'


def schedule(source):
    tree=ast.parse(source)
    nodes=[n for n in ast.walk(tree) if isinstance(n,ast.If) and ast.unparse(n.test)=='extra_stream is not None and (not extra_stopped)']
    nodes=[n for n in nodes if any(isinstance(a,ast.Attribute) and a.attr=='set_prob' for a in ast.walk(n))]
    assert len(nodes)==1
    body=compile(ast.Module(body=nodes,type_ignores=[]),'<schedule>','exec');args={}
    for c in ast.walk(tree):
        if isinstance(c,ast.Call) and isinstance(c.func,ast.Attribute) and c.func.attr=='add_argument' and c.args and isinstance(c.args[0],ast.Constant):
            name=c.args[0].value
            if name in ('--extra_start_frac','--extra_ramp_frac','--extra_p_max','--extra_anneal_start','--extra_anneal_end'):
                args[name[2:]]=ast.literal_eval(next(k.value for k in c.keywords if k.arg=='default'))
    class Stream:
        def set_prob(self,p):self.p=p
        def stop(self):self.stopped=True
    def at(t):
        stream=Stream();ns=dict(args=SimpleNamespace(**args),extra_stream=stream,extra_stopped=False,t_sync_frac=t,rank=1,math=math);exec(body,ns)
        return stream.p,ns['extra_stopped']
    return at


def main(path):
    files={p.name:p.read_bytes() for p in REF.iterdir() if p.suffix in ('.py','.json')}
    with tarfile.open(path) as tf:
        arc={}
        for m in tf:
            if m.isdir():continue
            n=Path(m.name);assert m.isfile() and len(n.parts)==1 and n.name not in arc
            arc[n.name]=tf.extractfile(m).read()
    assert files.keys()==arc.keys() and json.loads(arc['budget.json'])==dict(seconds=900,test_time_adaptation=False)
    baseline=files['train.py'];line=b'ap.add_argument("--extra_p_max", type=float, default=0.30)';assert baseline.count(line)==1
    expected={**files,'train.py':baseline.replace(line,line.replace(b'0.30',b'0.15'))};assert arc==expected
    trusted=(HERE/'recipe/train.py').read_bytes();assert trusted==expected['train.py']
    ref,treat=schedule(baseline),schedule(trusted);rows=[]
    for i in range(10001):
        t=i/10000;p,stop=ref(t);q,stop2=treat(t);assert q==p/2 and stop==stop2==(t>=.76)
        if i in (0,2500,2750,3000,5800,6700,7600,10000):rows.append([t,p,q])
    print(json.dumps(dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),archive_bytes=path.stat().st_size,root_files=len(arc),schedule_points_checked=10001,examples=rows,scope='Scheduled row request probabilities, not realized extra fractions; empty queue falls back to native.'),indent=2))

if __name__=='__main__':main(Path(sys.argv[1]))
