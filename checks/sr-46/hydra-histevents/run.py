"""Compare order choices and representations. Report only anonymous aggregate work per window."""
from pathlib import Path
import runpy,json,hashlib,time
import numpy as np
root=Path(__file__).resolve().parent; prev=Path('/workspace/hydra-histread46'); sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for f,h in [('bench.py','167320bdea93f3e854ee30bc1921977566f3241d1d6fa95e2299a073cb170966'),('bench.json','17d4b55e30b667ac8fce66ee7c05c9b7f1024205c18238fb2fb5076059453162'),('ranked.py','266705629950a15a4808650ae8d8d0856750ce5d602307ba959e8abbd8519296')]:assert sha(prev/f)==h
ns={'__file__':__file__};exec((prev/'bench.py').read_text().split('\nP=runpy.')[0],ns);rows,eos=ns['rows'],ns['eos'];old=json.loads((prev/'bench.json').read_bytes()); ev=runpy.run_path(str(root/'events.py'));ref=runpy.run_path(str(prev/'ranked.py'));slim={};src=(prev/'ranked.py').read_text();line='    if not n:return\n';assert src.count(line)==1;exec(src.replace(line,line+'    ranks,totals=ranks[1:],totals[1:]\n'),slim)

def items(name,row):
    if name=='fulltiles':return ref['pack_tiles'](ref['tiles'](row,eos))
    if name=='no1tiles':return slim['pack_tiles'](slim['tiles'](row,eos))
    return ev['batches'](row,eos,(1,2,4,8) if name=='full' else (2,4,8))

def collect(name,row):
    keys=[]; rr=[]
    for i,t,l in items(name,row):
        k=(i<<16)|t; assert len(np.unique(k))==len(k);keys.append(k);rr.append(np.exp(l.astype(np.float64)))
    k=np.concatenate(keys);r=np.concatenate(rr);order=k.argsort(kind='stable');k=k[order];r=r[order];s=np.r_[0,np.flatnonzero(k[1:]!=k[:-1])+1];return k[s],np.log(np.add.reduceat(r,s)),len(k)

work=[]; names=('fulltiles','full','no1tiles','no1');pairs=[]
for idx,row in enumerate(rows):
    rec={};keys=[]
    for a,b in [('fulltiles','full'),('no1tiles','no1')]:
        k,z,num=collect(a,row);x,y,nm=collect(b,row);assert len(k)==num and np.array_equal(k,x) and np.max(np.abs(z-y))<2e-6
        keys.append(k);rec[a]=num;rec[b]=nm
    assert np.isin(keys[1],keys[0],assume_unique=True).all() and rec['fulltiles']==old['rows'][idx][1];work.append(rec)
print('Window-by-window parity complete',len(rows),flush=True)
rng=np.random.default_rng(11046)
for rep in range(3):
    sums={name:dict(cpu_ms=0.,wall_ms=0.,batches=0) for name in names}
    for j in rng.permutation(len(rows)):
        row=rows[j]
        for name in rng.permutation(names):
            cpu=time.thread_time_ns();wall=time.perf_counter_ns();total=batches=0
            for ix,tok,l in items(name,row):total+=len(ix);batches+=1
            sums[name]['cpu_ms']+=(time.thread_time_ns()-cpu)*1e-6;sums[name]['wall_ms']+=(time.perf_counter_ns()-wall)*1e-6;sums[name]['batches']+=batches;assert total==work[j][name]
    pairs.append(sums);print(rep,sums,flush=True)
(root/'results.json').write_text(json.dumps(dict(source={k:sha(root/k) for k in ('run.py','events.py')},rows=work,positions=sum(map(len,rows)),pairs=pairs),allow_nan=False,indent=2)+'\n')
