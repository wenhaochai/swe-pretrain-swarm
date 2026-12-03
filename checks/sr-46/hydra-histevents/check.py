"""Replay logged workload counts and summarize matched CPU-only timing."""
from pathlib import Path
import hashlib,json,statistics,math
root=Path(__file__).resolve().parent;r=json.loads((root/'results.json').read_bytes());assert all(d==hashlib.sha256((root/f).read_bytes()).hexdigest() for f,d in r['source'].items());names=('fulltiles','full','no1tiles','no1');assert len(r['rows'])==24 and r['positions']==627789 and len(r['pairs'])==3
for row in r['rows']:
    assert set(row)==set(names) and 0<row['no1tiles']<=row['fulltiles']<=row['full'] and row['no1tiles']<=row['no1']<=row['full']
work={k:sum(row[k] for row in r['rows']) for k in names}; assert work['fulltiles']==10442437
for k in names:
    cnt=[z[k]['batches'] for z in r['pairs']];assert len(set(cnt))==1;assert all(math.isfinite(z[k][f]) and z[k][f]>0 for z in r['pairs'] for f in ('cpu_ms','wall_ms'));print(k,'updates',work[k],'nonempty batches',cnt[0],'median thread CPU (ms)',round(statistics.median(z[k]['cpu_ms'] for z in r['pairs']),1),'wall (ms)',round(statistics.median(z[k]['wall_ms'] for z in r['pairs']),1))
print('Distinct update reduction from dropping order 1',format(1-work['no1tiles']/work['fulltiles'],'.3%'))
for a,b in [('fulltiles','full'),('no1tiles','no1'),('full','no1')]:print(f'{a}/{b} median paired thread CPU ratio:',round(statistics.median(z[a]['cpu_ms']/z[b]['cpu_ms'] for z in r['pairs']),3))
