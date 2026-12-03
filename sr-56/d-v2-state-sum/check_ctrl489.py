"""Audit the 15m /489 reference by verified source bytes, without loading peer code or archives."""
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here));from audit_run import wall_parts


def defs(source):
    tree=ast.parse(source);out={}
    def walk(node,parent):
        for n in ast.iter_child_nodes(node):
            if isinstance(n,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):
                key=parent+n.name
                if not isinstance(n,ast.ClassDef):
                    out.setdefault(key,[]).append(ast.dump(n,include_attributes=False))
                walk(n,key+'.')
            else:walk(n,parent)
    walk(tree,'');return out


def main(index,repo):
    record,=[r for r in map(json.loads,index.read_text().splitlines()) if r['id']=='nanotb/489'];rev=record['commit'];prefix=record['branch'];assert rev=='044d816fafb133c1568964b1e279d424d55ba4ab' and prefix=='sr-26/exp13-dataref-v2-ctrl15';n=record['numbers'];assert n['ok'] and n['budget_seconds']==900 and not n['over_budget'] and all(n[k] is True for k in ('causal_check','offsets_check','roundtrip_check','stateless_check'));pins=dict(l.split()[::-1] for l in (here/'base.sha256').read_text().splitlines());same=[];changed={};kerns=[]
    assert record['files_sha256'].keys()==pins.keys()|{'README.md','attempt.json'}
    for name,h in sorted(record['files_sha256'].items()):
        assert re.fullmatch(r'[\w.]+',name);src=subprocess.check_output(['git','-C',str(repo),'cat-file','blob',f'{rev}:{prefix}/{name}']);assert hashlib.sha256(src).hexdigest()==h,name
        if name not in pins:continue
        base=(Path('/opt/start/data_ref')/name).read_bytes();assert hashlib.sha256(base).hexdigest()==pins[name],name
        if src==base:same.append(name);continue
        if name=='budget.json':changed[name]={'reference':json.loads(base),'control':json.loads(src)};continue
        if name=='train.py':
            pat=rb'add_argument\("--target_train_wall", type=float, default=([\d.]+)\)';changed[name]={'reference_default_wall':float(re.search(pat,base)[1]),'control_default_wall':float(re.search(pat,src)[1])};continue
        a,b=defs(base),defs(src);assert a.keys()==b.keys();changed[name]={'changed_function_trees':sorted(k for k in a if a[k]!=b[k])}
        if name=='inkling_attnres_v2.py':
            kerns=sorted(k for k in a if k.endswith('_kernel'));assert kerns and all(a[k]==b[k] for k in kerns)
    return dict(id=record['id'],source=record['source'],commit=rev,verified_record_blobs=16,identical_reference_files=same,differences=changed,identical_attnres_kernel_trees=kerns,steps=n['steps'],argument_bpb=n['dev_bpb_tool_args'],total_s=n['total_seconds'],**wall_parts(n))


if __name__=='__main__':
    assert __debug__;print(json.dumps(main(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
