"""Read-only checks. --selection replays selection/codec/denominators without training."""
import hashlib, inspect, json, math, os, sys
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parent
D=Path('/workspace'); OLD=D/'hydra-gateneural46'
PINS={46211:'326cdfe5a7f3389e562ba56d47baa7c47d0615f030093b90f9d256c1ca3cb5ad',46212:'1d09462f01ac260ba486edf3dcc53c1f56e6d79003d1f515f8794cfc296ee250'}
ARMS=('raw','cap80','gate')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def require(p,h):assert sha(p)==h,p

def sources():
    for p,h in [(ROOT/'run.py','900909453588fcc135f433f2244cc0249ba7d51df432755871a03cd0864f646f'),(ROOT/'panel.py','982b88e0c540d1006c7721874e69406c8ceecfcb3442be950c01ab52a4d51c54'),(OLD/'run.py','03227dcd16a94210da1a6ac5ac8e0f560e96d8ce6c95f7e969c99ab2f544bee1'),(D/'ablate_stage5_hydra46.py','30630ff31888744af4c212497032896e87a0b02d3fa6ead4208c00659195799a'),(D/'inkling2-quiet-msggate-eq3349/model.py','7c58f21a601d42432603eaae2c590bacaf354c547d2ceee9cd3bc5280acc8d2c'),(D/'inkling2-quiet-msggate-eq3349/optim_zero1.py','91860bef64dccf1a590e7b764fcaf600aed6507ddf286b177f651c1bae35eddf'),(Path('/task/nanotb/score.py'),'818a91e8cc39be1da9935b0c72911442623cc14e46e7c56ead5b69ca885c0409'),(Path('/task/nanotb/appl.py'),'bdc41c3ef1f3c24884cea07de78ab176fcc408fbcbaf03c3aef26c05eb9c84b3')]:require(p,h)

def guards():
    def guard(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            p=os.path.abspath(os.fsdecode(args[0]));assert not p.startswith('/data/') or p=='/data/train/sessions.jsonl.gz'
        if event=='socket.connect':raise AssertionError('network not required')
    sys.addaudithook(guard)

def selection():
    import importlib.util
    os.environ.update(INKLING_STAGE5_BASE=str(D/'inkling2-quiet-msggate-eq3349'),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',RAYON_NUM_THREADS='1')
    spec=importlib.util.spec_from_file_location('stage',D/'ablate_stage5_hydra46.py');stage=importlib.util.module_from_spec(spec);spec.loader.exec_module(stage)
    np=stage.np;sys.path.insert(0,'/task'); from nanotb import score as s
    from nanotb.appl import decode_offsets
    # Run ONLY the historical S2 loader through codec construction. No optimizer/model.
    src=inspect.getsource(stage.load_train_panel_eos).split('    decoder = SimpleNamespace')[0]+'    return ctok\n';env=vars(stage).copy();exec(src,env);tok=env['load_train_panel_eos']('s2',220,240,14,202604); assert tok.vocab_size==2048
    mod={};exec((ROOT/'panel.py').read_bytes(),mod);chosen,audit=mod['select'](s)
    from bisect import bisect_right
    den={k:[] for k in ('arg_bytes','arg_targets','other_targets','lexical_tokens','blocks')}
    for text,(_,_,g) in chosen:
        ids=tok.encode(text);off=decode_offsets(SimpleNamespace(detokenize=tok.decode),ids,text);assert off is not None and tok.decode(ids)==text
        starts=[a for a,b in g];ends=[b for a,b in g]; literal=sum(len(text[a:b].encode('utf8')) for a,b in g); js=[]; other=0
        for j,(lo,hi) in enumerate(off):
            k=bisect_right(starts,max(int(hi)-1,int(lo)))-1
            arg=k>=0 and hi>lo and hi-1<ends[k]
            if arg: assert j>0 and ids[j]!=tok.eos_id;js.append(j)
            elif j and ids[j]!=tok.eos_id:other+=1
        # The first token is context only, the appended EOS is never an other target.
        packs,n=divmod(len(ids),1023);assert len(js)+other==sum(x!=tok.eos_id for x in ids[1:]);
        for k,value in zip(den,(literal,len(js),other,len(ids),packs+bool(n)),strict=True):den[k].append(value)
    for seed in PINS:
        r=read(ROOT/f'{seed}.json');assert r['selection']==audit and den==r['denominators']
    assert not stage._DEV_EVENTS
    print('PASS: train-only selector replay, whole-session roundtrip and independent per-repo shifted denominator reconstruction.');print(json.dumps(audit,sort_keys=True));print('denominators:',{k:sum(v) for k,v in den.items()})

def rates(label,z,d,multiple=1):
    for bucket,key in [('arg','arg_bytes'),('other','other_targets')]:
        v={a:z[a][bucket+'_bits'] for a in ARMS};den=sum(d[key])*multiple
        print(label,bucket, ' '.join(f'{a}={math.fsum(v[a])/den:.9f}' for a in ARMS))
        for a,b in [('gate','cap80'),('gate','raw'),('cap80','raw')]:
            delta=[x-y for x,y in zip(v[a],v[b],strict=True)];wtl=tuple(sum(f(x) for x in delta) for f in (lambda x:x<0,lambda x:x==0,lambda x:x>0));assert sum(wtl)==32
            print(f'  {a} - {b}: {math.fsum(delta)/den:+.9f}; W/T/L {wtl[0]}/{wtl[1]}/{wtl[2]}')

def records():
    ds=[];runs=[];audits=[];nctrl=0
    for seed,pin in PINS.items():
        f=OLD/f'{seed}.json';require(f,pin);ref=read(f);r=read(ROOT/f'{seed}.json');assert r['seconds']>0 and r['gate_sha']==sha(OLD/'run.py') and r['selector_sha']==sha(ROOT/'panel.py') and r['source_sha256']==sha(ROOT/'run.py') and r['history_sha']==pin
        for k in ('seed','seeds','cpu','steps','fit_windows','train_context','batch','vocab','stage_sha256','tilt_source_sha'):assert r[k]==ref[k]
        assert tuple(r['arms'])==ARMS and set(r['runs'])=={'256'} and set(r['controls'])=={'96','256'} and r['original_denominators']==ref['denominators']
        for age,ctrl in r['controls'].items():
            assert set(ctrl)==set(ARMS)
            for a in ARMS:
                assert ctrl[a]==ref['runs'][age][a];nctrl+=sum(map(len,ctrl[a].values()))
        d=r['denominators'];z=r['runs']['256'];aud=r['selection'];ds.append(d);runs.append(z);audits.append(aud)
        assert set(d)=={'arg_bytes','arg_targets','other_targets','lexical_tokens','blocks'} and all(len(v)==32 and all(type(x)==int and x>0 for x in v) for v in d.values()); assert all(b==(t+1022)//1023 and a+o<=t-1 for a,o,t,b in zip(d['arg_targets'],d['other_targets'],d['lexical_tokens'],d['blocks'],strict=True))
        assert aud['repos']==aud['distinct_texts']==32 and aud['range']==[3000,6000] and sum(aud['skip_first_reason'].values())+32==aud['scanned'] and aud['crop_text_overlap']==0 and all(h['alias_overlap']==h['text_overlap']==0 for h in aud['historical'].values())
        assert set(z)==set(ARMS) and all(set(z[a])=={'arg_bits','other_bits'} and all(len(v)==32 and all(math.isfinite(x) and x>0 for x in v) for v in z[a].values()) for a in ARMS)
        print(f'Seed {seed} CPU {r["cpu"]}, {r["seconds"]:.1f}s');rates(str(seed),z,d)
    assert ds[0]==ds[1] and audits[0]==audits[1] and nctrl==768
    pair={a:{b:list(map(math.fsum,zip(*(z[a][b] for z in runs),strict=True))) for b in runs[0][a]} for a in ARMS};rates('both seeds (same 32 repos)',pair,ds[0],2)
    print('PASS: 768 exact original sums, including all 384 at update 256; fresh age 256 only.');print('denominators:',{k:sum(v) for k,v in ds[0].items()})

if __name__=='__main__':
    assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize and sys.argv[1:] in ([],['--selection'],['--oracle']);guards();sources()
    if '--selection' in sys.argv:selection()
    elif '--oracle' in sys.argv:
        require(OLD/'check.py','53c01f67a64de81fc5395601f996090d42c1faa2c1f91850fa3b9eb1c77a90b5');env={'__file__':str(OLD/'check.py'),'__name__':'historical_oracle'};exec((OLD/'check.py').read_bytes(),env);p=D/'hydra-tiltneural46/run.py';require(p,env['TILT_SOURCE']);env['synthetic']((OLD/'run.py').read_bytes(),p.read_bytes())
    else:records()
