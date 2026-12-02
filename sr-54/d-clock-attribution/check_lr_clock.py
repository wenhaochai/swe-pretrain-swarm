"""Probe whether job 6's LR expression depends on rank-local clock totals. No GPU or training data."""
import ast
import json
from pathlib import Path
import sys


def main(source,out):
    tree=ast.parse(source.read_text())
    lr=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='lr_factor')
    assignments=[n for n in ast.walk(tree) if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)]
    eff=next(n.value for n in assignments if n.targets[0].id=='t_eff')
    from types import SimpleNamespace
    scope={}; exec(compile(ast.Module(body=[lr],type_ignores=[]),'<lr>','exec'),scope)
    args=SimpleNamespace(steps=4959,train_seconds=320)
    rows=[]
    for step,clocks in [(100,(20.,21.)),(100,(160.,161.)),(3800,(160.,161.))]:
        factors=[]
        for t in clocks:
            val=eval(compile(ast.Expression(eff),'<effective step>','eval'),dict(step=step,args=args,clock=SimpleNamespace(total=lambda:t)))
            factors.append(scope['lr_factor'](val,args.steps))
        rows.append(dict(step=step,synthetic_prior_clock_totals_s=clocks,factors=factors,equal=factors[0]==factors[1]))
    assert [r['equal'] for r in rows]==[True,False,True]
    with out.open('x') as f: json.dump(dict(scope='source expression with hypothetical rank times; no device result',rows=rows),f,indent=1)
    print(rows)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('assertions required')
    main(Path(sys.argv[1]),Path(sys.argv[2]))
