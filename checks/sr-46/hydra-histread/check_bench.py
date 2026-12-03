"""Cross-check pack boundaries and archived CPU-only statistics."""
from pathlib import Path
import hashlib,json,statistics,runpy,numpy as np
root=Path(__file__).resolve().parent; r=json.loads((root/'bench.json').read_bytes()); mod=runpy.run_path(str(root/'ranked.py'));sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();assert all(sha(root/k)==v for k,v in r['sha'].items());rows=r['rows'];assert len(rows)==24 and sum(v[0] for v in rows)==627789 and sum(v[1] for v in rows)==10442437 and all(0<a<=n<=32768 and 0<m<=x for n,x,a,m in rows)
# Real cap output preserved across both splitting a tile and combining short tiles. No aliases between yielded buffers.
seq=np.tile([14,15,16,14,15,17],50); tiles=list(mod['tiles'](seq,-1,max_cells=31));flat=lambda ps:[np.concatenate(x) for x in zip(*ps)]
for size in (1,7,128,65536):
    packs=list(mod['pack_tiles'](iter(tiles),size)); assert all(len(x[0])==size for x in packs[:-1]);assert all(np.array_equal(x,y) for x,y in zip(flat(packs),flat(tiles)));assert len(packs)==-(-len(flat(tiles)[0])//size)
rep=r['paired'];assert len(rep)==3 and all(z['online']['batches']==4911 and z['ranked']['batches']==32791 and all(v['cpu_ms']>0 and v['wall_ms']>0 for v in z.values()) for z in rep)
for typ in ('cpu_ms','wall_ms'):
    a,b=(statistics.median(z[k][typ] for z in rep) for k in ('online','ranked')); ratio=statistics.median(z['online'][typ]/z['ranked'][typ] for z in rep);print(typ,'online/ranked',f'{a:.1f}',f'{b:.1f}','median paired speedup',f'{ratio:.3f}')
print('Total active predictor rows',sum(x[2] for x in rows),'largest per-row support',max(x[3] for x in rows),'packed batches',sum(-(-x[1]//65536) for x in rows),'all bonus cells',sum(x[1] for x in rows))
