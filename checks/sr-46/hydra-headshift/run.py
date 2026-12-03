"""Paired local scratch head initialization experiment; one pinned process per seed."""
import hashlib
import inspect
import os
import sys
from pathlib import Path

HOME = Path(__file__).resolve().parent
REF = HOME.parent / 'hydra-repotransfer46'
seed = int(sys.argv[2])
assert os.sched_getaffinity(0) == {{46211: 34, 46212: 35}[seed]}
assert sys.flags.isolated and sys.flags.dont_write_bytecode and not sys.flags.optimize
hfile = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
source = REF / 'run.py'
assert hfile(source) == '2f33f51161077ca863bf87bd62158087df2e4d03bc7b758853fd1b96b99a4e0b'
text = source.read_text()
def inherit(chunk):
    exec(compile(chunk, str(source), 'exec'), globals())
# Pinned shared imports, loader, tokenizer, fit tensors, evaluation panels and model.
inherit(text[text.index('base_path='):text.index('seed=int(sys.argv')])
inherit(text[text.index('loader=inspect'):text.index('transfer=list')])
transfer = list(s.transfer_packs.values())
archive = REF / f'{seed}-scaled.json'
assert hfile(archive) == {46211:'5a06e6dc8735cf797e33abd095e7bc4b7632d163429a4f5ee795ef97fc998b65',46212:'6a9523b5ffdd0d205d88d8cb764ed012139cefeb0b29328ba56d4ba00e5db3db'}[seed]
ref = json.loads(archive.read_bytes())
assert hashlib.sha256(json.dumps(sorted(s.transfer_packs)).encode()).hexdigest()==ref['transfer_repo_digest']
assert V==2048 and s.transfer_meta==(166,55)
panels = {'transfer':transfer, 'original':ordered}
def denominators(panel):
    return [sum(z[2] for z in panel),sum(int(z[1][1:].sum()) for z in panel),sum(int(((~z[1][1:])&(z[0][1:]!=eos)).sum()) for z in panel)]
den = {k:denominators(v) for k,v in panels.items()}
assert den=={'original':[3924,1562,12746],'transfer':[7962,3002,29702]}
r = dict(seed=seed, cpu=next(iter(os.sched_getaffinity(0))), runner=hfile(Path(__file__)), archive=hfile(archive),denominators=den,runs={})
sched = np.random.default_rng(seed).integers(0,len(x),size=(256,B))
models = {}; opts = {}
for name in ('aligned','shift'):
    m = build(False, seed)
    head, emb = m.lm_head.weight, m.embed.weight
    assert head.untyped_storage().data_ptr()!=emb.untyped_storage().data_ptr()
    assert head.shape==emb.shape==(2048,32) and torch.equal(head,(emb*32)/math.sqrt(32))
    if name=='shift':
        with torch.no_grad(): head.copy_(head.roll(1,dims=0))
        aligned=models['aligned']; orig=aligned.lm_head.weight
        params=dict(m.named_parameters()); controls=dict(aligned.named_parameters()); assert params.keys()==controls.keys()
        for k,p in params.items():
            if k!='lm_head.weight': assert torch.equal(p,controls[k]),k
        # Inverse roll proves exact row multiset equality without sorting floats.
        assert torch.equal(head.roll(-1,dims=0),orig) and torch.all(torch.any(head!=orig,dim=1))
    m.use_hydramem=True; models[name]=m
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01,foreach=False); proj=m.memory.ngram_proj.weight
    group=opt.param_groups[0]; group['params']=[v for v in group['params'] if v is not proj]; opt.add_param_group(dict(params=[proj],lr=.002*.5/math.sqrt(160))); assert not opt.state
    opts[name]=opt
inherit(text[text.index('@torch.inference_mode()'):text.index('for step,batch')])
# Perturb a fit window's future lexical inputs only; fixed shape and boundaries.
@torch.inference_mode()
def causal(m):
    m.eval(); a=x[:1]; b=a.clone(); mask=(b[:,80:]!=eos)&(b[:,80:]!=bos); b[:,80:][mask]=(b[:,80:][mask]==0).long(); assert bos not in (0,1) and eos not in (0,1) and not torch.equal(a,b)
    assert torch.equal(logits(m,a)[:,:80],logits(m,b)[:,:80])
for step in range(257):
    for name,m in models.items():
        opt=opts[name]
        if step:
            batch=sched[step-1]; m.train(); loss=F.cross_entropy(logits(m,x[batch]).transpose(1,2),y[batch],reduction='none'); weights=weight[batch]; opt.zero_grad(); ((weights*loss).sum()/weights.sum()).backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if step not in (0,32,96,256): continue
        causal(m); key=str(step); sums={}
        for panel,docs in panels.items():
            values=evaluate(docs)
            if step and name=='aligned': assert values==ref['runs'][key][panel],(step,panel)
            sums[panel]={k:sum(v) for k,v in values.items()}
        r['runs'].setdefault(key,{})[name]=sums
    if step in (0,32,96,256):
        assert not s._DEV_EVENTS; r.update(seconds=time.monotonic()-t0,dev_events=0); save(); print(seed,step,'complete',flush=True)
