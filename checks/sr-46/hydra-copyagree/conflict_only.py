"""Analytic post hoc contrast: lower mass only when two previously observed continuations conflict."""
import json,math
from pathlib import Path
r=json.loads((Path(__file__).resolve().parent/'results.json').read_bytes());
for name,d in r['buckets'].items():
    g=d['groups']['conflict']; hit=g['hits'];miss=g['active']-hit;den=d['denominator']; unchanged=sum(z['constant_wrong_floor'] for z in d['groups'].values());fallback=sum(z['gate_wrong_floor'] for z in d['groups'].values());first=d['groups']['first'];assert first['hits']>0
    lower=-2*miss/den;upper=2*(hit-miss)/den;floor=unchanged+lower; assert upper<0 and math.isclose(floor, fallback+2*(first['active']-first['hits'])/den)
    print(name,'downweighted wrong/correct:',miss,hit,'all-.8 miss floor -> conflict-only gate floor:',round(unchanged,7),round(floor,7),'rigorous delta interval vs all-.8 for any positive base:',round(lower,7),round(upper,7))
