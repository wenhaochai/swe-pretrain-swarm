"""Read-only, CPU-only aggregate analysis; no corpus or model access."""
import hashlib,json,math,sys
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent;W=Path('/workspace/hydra-gatefresh-resume46');O=Path('/workspace/hydra-gateneural46')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p: json.loads(p.read_bytes())
seeds=(46211,46212);arms=('raw','cap80','gate');names=('old_crop','fresh_crop','fresh_whole');buckets={'arg':'arg_bytes','other':'other_targets'}
oldpins=('326cdfe5a7f3389e562ba56d47baa7c47d0615f030093b90f9d256c1ca3cb5ad','1d09462f01ac260ba486edf3dcc53c1f56e6d79003d1f515f8794cfc296ee250');wholepins=('c6b409a13583316df572c043a8247c49acd4d7591a48409d5a74495befd4063b','d43713f2f89187c15e25137040ba928be4fc773e3fee57c12e9c762463a7feef')
def ratio(bits,d):return math.fsum(bits)/sum(map(int,d))
def validate():
    A=[];nctrl=0
    for seed,h1,h2 in zip(seeds,oldpins,wholepins,strict=True):
        fn=f'{seed}.json';assert sha(O/fn)==h1 and sha(W/fn)==h2
        o,r,w=map(read,(O/fn,R/fn,W/fn));assert r['fresh_whole_sha']==h2 and r['history_sha']==h1
        assert r['source_sha256']==sha(R/'run.py') and r['audit_source_sha']==sha(R/'audit.py') and r['historical_fresh_runner_sha']==w['source_sha256']==sha(W/'run.py') and r['selector_sha']==w['selector_sha']==sha(W/'panel.py') and r['gate_sha']==w['gate_sha']==o['source_sha256']==sha(O/'run.py')
        assert r['seconds']>0 and r['steps']==256 and r['seed']==seed and r['cpu']=={46211:25,46212:29}[seed] and r['seeds']==[seed] and tuple(r['arms'])==arms and list(r['runs'])==['256']
        for k in ('stage_sha256','vocab','fit_windows','batch','train_context','tilt_source_sha','cpu','steps','seed'):assert r[k]==o[k]==w[k]
        assert r['selection']==w['selection'] and r['original_denominators']==o['denominators']==w['original_denominators'];assert r['controls']==w['controls'] and set(r['controls'])=={'96','256'}
        for age,z in r['controls'].items():
            assert set(z)==set(arms)
            for arm in arms:
                assert z[arm]==o['runs'][age][arm];nctrl+=sum(map(len,z[arm].values()))
        entries=r['crops'];keep=r['kept'];assert len(entries)==32 and keep==[i for i,row in enumerate(entries) if 'token_start' in row]
        for k,v in r['denominators'].items():assert v==[entries[i][k] for i in keep]
        for i in keep:
            row=entries[i];nt=row['token_stop']-row['token_start'];assert 0<nt<=1023 and row['token_start']==1023*len(row['skips']) and 0<row['char_stop']-row['char_start']<=20480 and row['char_start']<=row['byte_span_char_start']<row['byte_span_char_stop']<=row['char_stop'] and 0<row['arg_targets']<=row['arg_targets']+row['other_targets']<=nt-1
        if A:
            for k in ('selection','denominators','kept','crops','original_denominators'):assert r[k]==A[0][1][k]
        A.append((o,r,w))
    assert nctrl==768; print('PASS: 768 historical per-repo bit sums matched across both control checkpoints; 384 at 256. SHA-256 old/fresh-whole:',*zip(oldpins,wholepins));return A

def main():
    A=validate();keep=A[0][1]['kept'];sets=[list(range(32)),list(range(len(keep))),keep];draw=np.random.default_rng(46601).integers(len(keep),size=(50000,len(keep)))
    for j,name in enumerate(names):
        d=A[0][j]['denominators'];print(name,'repos',len(sets[j]),'denominators',{k:sum(v[i] for i in sets[j]) for k,v in d.items()})
    print('cell rates: seed bucket cell raw cap80 gate gate-cap80 W/T/L (unrounded paired bits)'); print('path: d1=fresh crop-old crop; d2=fresh whole-fresh crop; total=d1+d2')
    for b,key in buckets.items():
        allbits=[];ds=[]
        for j,inds in enumerate(sets):
            ds.append(np.asarray(A[0][j]['denominators'][key])[inds]);bit=np.array([[np.asarray(triple[j]['runs']['256'][a][b+'_bits'])[inds] for a in arms] for triple in A]);assert np.isfinite(bit).all() and (bit>0).all();allbits.append(bit)
        for idx,label in enumerate((*seeds,'mean_seed')):
            dif=[];bits=[]
            for name,z,d in zip(names,allbits,ds,strict=True):
                zz=z[idx] if idx<2 else z.mean(0);dv=z[:,2]-z[:,1];dv=dv[idx] if idx<2 else dv.mean(0);bits.append(dv);dif.append(ratio(dv,d));wtl=[np.sum(op(dv,0)) for op in (np.less,np.equal,np.greater)]
                print(label,b,name,*(f'{ratio(x,d):.10f}' for x in zz),f'{dif[-1]:+.10f}', '/'.join(map(str,wtl)))
            d1=dif[1]-dif[0];d2=dif[2]-dif[1];assert math.isclose(d1+d2,dif[2]-dif[0],abs_tol=1e-15);print('path',label,b,*(f'{v:+.10f}' for v in (d1,d2,dif[2]-dif[0])))
            # Resample identical fresh repo indices, keeping both arms/seeds and BOTH scopes paired.
            br=[x[draw].sum(1)/d[draw].sum(1) for x,d in zip(bits[1:],ds[1:],strict=True)];ci=[np.quantile(v,[.025,.975]) for v in (br[0],br[1]-br[0])]; print('repo bootstrap 95%: crop delta; d2',label,b,*('['+', '.join(f'{x:+.8f}' for x in c)+']' for c in ci))
if __name__=='__main__':
    assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize;main()
