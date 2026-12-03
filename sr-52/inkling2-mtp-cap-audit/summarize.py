"""Print preregistered contrasts from aggregate-only audit outputs; python -I summarize.py."""
import json
from pathlib import Path

root = Path(__file__).parent

def totals(arm, panel, T, j):
    epochs = [e for e in files[arm]['epochs'] if e['panel'] == panel and e['T'] == T]
    assert [e['epoch'] for e in epochs] == list(range(4))
    ranks = sum(e['ranks'] for e in epochs)
    def q(key): return [sum(e[key][j][i] for e in epochs) for i in range(4)]
    elig, sel, exp = q('eligible'), q('selected'), q('expected')
    assert sum(sel) <= sum(elig) and abs(sum(sel)-sum(exp)) < 1e-6
    return dict(ranks=ranks, capped=sum(e['capped'][j] for e in epochs),
                eligible=sum(elig)/ranks, selected=sum(sel)/ranks, retained=100*sum(sel)/sum(elig),
                excess=[100*(s-u)/sum(sel) for s,u in zip(sel,exp)])

files = {arm: json.loads((root/(arm+'.json')).read_text()) for arm in ('clean','macro')}
print('Primary: occurrences per 32,768 allocated rank slots. Relative deltas in percent. Retained = selected/eligible.')
print('panel T head | eligible clean/macro (delta) | selected clean/macro (delta) | retained % clean/macro | ranks exceeding cap clean/macro')
for panel in (1,2):
    for T in (16384,32768):
        for j in (0,1):
            c,m = [totals(a,panel,T,j) for a in files]
            def pair(k): return f"{c[k]:.2f}/{m[k]:.2f} ({100*(m[k]/c[k]-1):+.2f}%)"
            print(panel, T, j+2, '|', pair('eligible'), '|', pair('selected'), '|',
                  f"{c['retained']:.2f}/{m['retained']:.2f}", '|',
                  f"{c['capped']}/{c['ranks']} vs {m['capped']}/{m['ranks']}")
print('Secondary: CPU selected share minus uniform-tie expected share, percentage points of all selected argument occurrences.')
print('panel T head arm | packed target quartiles Q1 Q2 Q3 Q4')
for panel in (1,2):
    for T in (16384,32768):
        for j in (0,1):
            for arm in files:
                print(panel,T,j+2,arm,'|',*(f'{v:+.3f}' for v in totals(arm,panel,T,j)['excess']))
