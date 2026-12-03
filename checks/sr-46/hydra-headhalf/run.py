"""Single prespecified head-scale intervention; local, one seed per invocation."""
import hashlib
import inspect
import os
import sys
from pathlib import Path

HOME=Path(__file__).resolve().parent
REF=HOME.parent/'hydra-repotransfer46'
SHIFT=HOME.parent/'hydra-headshift46'
seed=int(sys.argv[2]); assert len(sys.argv)==3
assert os.sched_getaffinity(0)=={{46211:34,46212:35}[seed]}
assert sys.flags.isolated and sys.flags.dont_write_bytecode and not sys.flags.optimize
hfile=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
# Reuse the exact reference loader, tensors, sorted panels and model functions.
shift=SHIFT/'run.py'; assert hfile(shift)=='6883a8facd4cc0bd54d84de8a07277bf8eea59428e6a6ad00f866296bba145ca'
setup=shift.read_text(); exec(compile(setup[setup.index('source = REF'):setup.index('r = dict(seed')],str(shift),'exec'))
zero=SHIFT/f'{seed}.json'; zero_hash={46211:'32b51791780b65a3e86fa34c77798a26ba0339f7bc98752a4d8fa6dd6ac8746a',46212:'34e273231d9c845010a70dc400877347fc5be09888cf7433161f696942107a5f'}[seed]
assert hfile(zero)==zero_hash
old=json.loads(zero.read_bytes()); assert old['archive']==hfile(archive) and old['denominators']==den
for age,pp in ref['runs'].items():
    for panel,bb in pp.items():
        for bucket,vals in bb.items(): assert sum(vals)==old['runs'][age]['aligned'][panel][bucket]
orig=HOME.parent/'hydra-rescal46/result.json'; assert hfile(orig)=='5be47911538411aac370537524da8d93718dba7aadf1884d1acd8090ddd2ae38'
counts={k:[denominators([doc]) for doc in docs] for k,docs in panels.items()}
assert counts['transfer']==list(map(list,zip(ref['transfer_bytes'],ref['transfer_targets'],ref['transfer_other'],strict=True)))
assert counts['original']==list(map(list,zip(ref['per_repo_bytes'],ref['per_repo_targets'],json.loads(orig.read_bytes())['other_tokens'],strict=True)))
r=dict(seed=seed,cpu=next(iter(os.sched_getaffinity(0))),runner=hfile(Path(__file__)),archive=hfile(archive),zero_archive=zero_hash,counts=counts,runs={})
sched=np.random.default_rng(seed).integers(0,len(x),size=(256,B)); m=build(False,seed); m.use_hydramem=True
head,emb=m.lm_head.weight,m.embed.weight
assert head.requires_grad and head.shape==emb.shape==(2048,32) and head.untyped_storage().data_ptr()!=emb.untyped_storage().data_ptr()
assert torch.equal(head,(emb*32)/math.sqrt(32)); m.eval()
with torch.no_grad():
    snap={k:p.clone() for k,p in m.named_parameters()}; probe=x[sched[0]]; before=logits(m,probe)
    head.mul_(0.5)  # Sole intervention. No forward-pass multiplier.
    for k,p in m.named_parameters(): assert torch.equal(p,snap[k]*0.5 if k=='lm_head.weight' else snap[k]),k
    after=logits(m,probe); assert torch.isfinite(before).all() and torch.equal(after,before*0.5) and torch.equal(after.argmax(-1),before.argmax(-1))
    r['init_probe_tokens']=before.shape[0]*before.shape[1]; del snap,before,after
opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01,foreach=False); proj=m.memory.ngram_proj.weight
opt.param_groups[0]['params']=[v for v in opt.param_groups[0]['params'] if v is not proj]; opt.add_param_group(dict(params=[proj],lr=.002*.5/math.sqrt(160))); assert not opt.state
inherit(text[text.index('@torch.inference_mode()'):text.index('for step,batch')])
exec(compile(setup[setup.index('@torch.inference_mode()\ndef causal'):setup.index('for step in range(257)')],str(shift),'exec'))
for step in range(257):
    if step:
        m.train(); batch=sched[step-1]; loss=F.cross_entropy(logits(m,x[batch]).transpose(1,2),y[batch],reduction='none'); weights=weight[batch]; opt.zero_grad(); obj=(weights*loss).sum()/weights.sum(); assert torch.isfinite(obj); obj.backward(); norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.); assert torch.isfinite(norm); opt.step()
    if step in (0,32,96,256):
        causal(m); r['runs'][str(step)]={k:evaluate(docs) for k,docs in panels.items()}; assert not s._DEV_EVENTS
        print(seed,step,'complete',flush=True)
r.update(seconds=time.monotonic()-t0,dev_events=0); payload=json.dumps(r,allow_nan=False,indent=2)+'\n'
with out.open('x') as fh: fh.write(payload)
