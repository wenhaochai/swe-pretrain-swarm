"""Run with timeout 450s python -I -B /workspace/argprior-diag46/diagnose.py"""
import hashlib
import json
import math
import os
import runpy
import sys
import time
from pathlib import Path

START = time.monotonic()
SOURCE = Path('/workspace/extra-fixedtoken46/compare.py')
RUN = SOURCE.parent / 'run'
OUT = Path(__file__).resolve().parent
GRID = (0., .125, .25, .5, 1.)
ALPHA = 1.
SELECTOR = '4601-main_only'
CHECKPOINTS = {
    '4601-main_only': '92b914cb5e3943248161493d87184cbde2daf6a295330bd4d95b8ccbab4b39b8',
    '4601-mixed': 'a3d998956936c142e0f41c804f313ad3be9e94078d435f7c7a63954fc345a478',
    '4602-main_only': '9ef5a0c0ff5cf6012a0d5a1818f6bb2cdaba0275e3c33d55eb83098df85a63a2',
    '4602-mixed': '6971a7c857a2e69499fe0520d590af7d1c3090770deceaa8c06878ae82cebf9b',
}

def sha(b):
    return hashlib.sha256(b).hexdigest()

def checkfile(path, expected):
    assert sha(path.read_bytes()) == expected, path

assert not sys.flags.optimize and sys.flags.isolated

def main_only(event, args):
    if event == 'open' and isinstance(args[0], (bytes, str, os.PathLike)):
        p = Path(os.fsdecode(args[0])).resolve()
        if p.is_relative_to('/data') and p != Path('/data/train/sessions.jsonl.gz'):
            raise RuntimeError('only main train may be opened')
sys.addaudithook(main_only)
checkfile(RUN/'aggregate.json', '40326564dd9c7d97d7c80eb3c291464248d74b68bcb4dfeb22c14b0f6855c6d9')
ref = json.loads((RUN/'aggregate.json').read_text())
checkfile(SOURCE, ref['script_sha256'])
for name, h in ref['judge_sha256'].items():
    checkfile(Path('/task/nanotb')/name, h)
assert {p.stem for p in RUN.glob('*.pt')} == set(CHECKPOINTS)
for name, h in CHECKPOINTS.items():
    checkfile(RUN/(name+'.pt'), h)
# Reuse the pinned definitions, never the training entry point. This also sets CPU caps.
c = runpy.run_path(str(SOURCE)); np, torch, F = (c[k] for k in ('np','torch','F'))
assert len(os.sched_getaffinity(0)) == torch.get_num_threads() == torch.get_num_interop_threads() == 1

def reconstruct():
    rows = list(c['read'](c['ROOT'], ref['data']['main_read']))
    hold = {h for k,h,t in rows if k and c['held'](k)}
    assert len(hold) == ref['data']['main_held_unique_texts']
    seen = set(hold); repos = set(); texts = set(); fit = []; ev = []
    for k,h,t in rows:
        if not k: continue
        if c['held'](k):
            if len(ev)<12 and k not in repos and h not in texts:
                ev.append((k,h,t)); repos.add(k); texts.add(h)
        elif h not in seen:
            fit.append((k,h,t)); seen.add(h)
    for label,group in [('main_fit',fit),('main_eval',ev)]:
        assert dict(rows=len(group), repos=len({k for k,h,t in group}),
                    bytes=sum(len(t.encode()) for k,h,t in group),
                    ordered_hash=sha(''.join(h for k,h,t in group).encode())) == ref['data'][label]
    assert not repos.intersection(k for k,h,t in fit) and not hold.intersection(h for k,h,t in fit)
    return fit,ev

def prior(fit,vocab,V):
    allc = np.zeros(V, np.int64); argc = allc.copy(); ab = 0
    for _,_,t in fit:
        ids,ends = c['encode'](t,vocab); bm = np.zeros(len(t.encode()),bool)
        args = c['tool_args_spans'](t,c['calls'](t)); byte = last = 0
        for a,b in args:
            assert last <= a < b
            byte += len(t[last:a].encode()); n = len(t[a:b].encode())
            bm[byte:byte+n] = True; byte += n; last = b
        size = c['span_bytes'](t,args); assert bm.sum() == size; ab += size
        allc += np.bincount(ids,minlength=V); argc += np.bincount(ids[bm[ends-1]],minlength=V)
    assert np.all(argc<=allc) and allc.sum()==ref['data']['main_fit_tokens'] and argc.sum()>0
    def logp(n): return np.log((n+ALPHA)/(n.sum()+ALPHA*V))
    b = torch.tensor(logp(argc)-logp(allc),dtype=torch.float32)
    return b,dict(tokens=int(allc.sum()),arg_tokens=int(argc.sum()),arg_bytes=ab,bias_sha256=sha(b.numpy().astype('<f4').tobytes()))

def load(name,V):
    model = c['Model'](V).eval().requires_grad_(False)
    model.load_state_dict(torch.load(RUN/(name+'.pt'),weights_only=True,map_location='cpu'),strict=True)
    assert sum(p.numel() for p in model.parameters()) == ref['parameters']
    return model

def all_token_data(rows,vocab):
    windows=[]; nbytes=ntokens=0
    for _,_,text in rows:
        ids,_=c['encode'](text,vocab); nbytes+=len(text.encode()); ntokens+=len(ids)
        for lo,hi,s,prepend in c['plan'](len(ids),c['T']-1,256,int(ids[0])):
            assert prepend
            x=np.full(c['T'],256,np.int64); x[1:hi-lo]=ids[lo:hi-1]
            y=np.full(c['T'],-100,np.int64); y[s-lo:hi-lo]=ids[s:hi]
            windows.append((x,y))
    x,y=(torch.from_numpy(np.stack(seq)) for seq in zip(*windows))
    assert int((y!=-100).sum())==ntokens
    return x,y,dict(tokens=ntokens,bytes=nbytes,windows=len(x))

@torch.inference_mode()
def score(model,data,coeffs,bias):
    x,y,den = data; bits = dict.fromkeys(coeffs,0.); count=0
    # Verify identical prefix predictions after replacing the future; no KV cache/state.
    q=x[:1].clone(); prefix=model(q)[:,:64]; q[:,64:]=17
    torch.testing.assert_close(prefix,model(q)[:,:64],atol=1e-6,rtol=0)
    for xx,yy in zip(x.split(16),y.split(16)):
        logits=model(xx); mask=yy!=-100; targets=yy[mask]; count+=targets.numel()
        # Gathering scored positions first is equivalent to adding the same vector everywhere.
        logits=logits[mask]
        for coeff in bits:
            z=logits if not coeff else logits+coeff*bias
            bits[coeff]+=F.cross_entropy(z,targets,reduction='none').double().sum().item()/math.log(2)
    assert count==den.get('arg_tokens',den['tokens']) and all(math.isfinite(v) for v in bits.values())
    nbytes=den['arg_bytes'] if 'arg_bytes' in den else den['bytes']
    return {k:dict(bits=v,bpb=v/nbytes) for k,v in bits.items()}

def run():
    fit,ev=reconstruct(); vocab=c['vocabulary'](fit); V=257+len(vocab)
    vh=sha(b''.join(bytes([len(p)])+p for p in vocab)); assert vh==ref['data']['vocab_hash'] and V==ref['data']['vocab_size']
    bias,fit_den=prior(fit,vocab,V); del fit
    ordered=sorted(ev,key=lambda r:sha(('argprior46:'+r[0]).encode()))
    cal,test=ordered[::2],ordered[1::2]; assert len(cal)==len(test)==6
    caldata=c['evaldata'](cal,vocab)
    model=load(SELECTOR,V); grid=score(model,caldata,GRID,bias)
    locked=min(GRID,key=lambda k:(grid[k]['bpb'],k)); coeffs=sorted({0.,locked})
    testdata=c['evaldata'](test,vocab)  # No test inference or scoring before lock.
    assert {k:caldata[2][k]+testdata[2][k] for k in ref['eval']}==ref['eval']
    result=dict(grid=GRID,additive_smoothing=ALPHA,selector=SELECTOR,locked=locked,calibration_grid=grid,
                denominators=dict(calibration=caldata[2],test=testdata[2]),fit=fit_den,models={},checkpoint_sha256=CHECKPOINTS,
                split_row_index={s:[ev.index(r) for r in rows] for s,rows in [('calibration',cal),('test',test)]},
                verified=dict(compare_sha256=ref['script_sha256'],judge_sha256=ref['judge_sha256'],vocab_sha256=vh,
                              main_fit=ref['data']['main_fit'],main_eval=ref['data']['main_eval']))
    # Secondary tradeoff readout, using only zero and the already locked strength.
    alltest=all_token_data(test,vocab); assert alltest[2]['tokens']==testdata[2]['tokens']
    result['denominators']['all_token_test']=alltest[2]
    for name in CHECKPOINTS:
        if name==SELECTOR: a={k:grid[k] for k in coeffs}
        else:
            model=load(name,V); a=score(model,caldata,coeffs,bias)
        b=score(model,testdata,coeffs,bias); seed,arm=name.split('-')
        bits=a[0.]['bits']+b[0.]['bits']; bpb=bits/ref['eval']['arg_bytes']; source=ref['seeds'][seed][arm]
        assert abs(bits-source['bits'])<.01 and abs(bpb-source['bpb'])<1e-7
        def pair(m): return dict(baseline=m[0.],locked=m[locked],delta_bpb=m[locked]['bpb']-m[0.]['bpb'])
        result['models'][name]=dict(calibration=pair(a),test=pair(b),reproduced_full_baseline_bpb=bpb,
                                     all_token_test=pair(score(model,alltest,coeffs,bias)))
    result.update(seconds=time.monotonic()-START,versions=dict(torch=torch.__version__,numpy=np.__version__,python=sys.version),diagnostic_sha256=sha(Path(__file__).read_bytes()))
    (OUT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

if __name__=='__main__': run()
