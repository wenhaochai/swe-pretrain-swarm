"""One fresh arm and seed. Only the fixed 256 control and 512 endpoint are scored."""
import hashlib
import inspect
import os
import sys
from pathlib import Path

HOME = Path(__file__).resolve().parent
REF = HOME.parent / 'hydra-repotransfer46'
SHIFT = HOME.parent / 'hydra-headshift46'
HALF = HOME.parent / 'hydra-headhalf46'
assert sys.flags.isolated and sys.flags.dont_write_bytecode and not sys.flags.optimize
assert len(sys.argv) == 3
seed, arm = int(sys.argv[2]), 'gain'
cpu = {46211:34,46212:35}[seed]
assert os.sched_getaffinity(0) == {cpu}
hfile = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
for file, digest in [('model','7c58f21a601d42432603eaae2c590bacaf354c547d2ceee9cd3bc5280acc8d2c'),('optim_zero1','91860bef64dccf1a590e7b764fcaf600aed6507ddf286b177f651c1bae35eddf'),('inkling_sconv','85aae8ad15d032961ed3e50b52974ebe1cbe623331fd202e332c217d6d8d6c13')]:
    assert hfile(HOME.parent/'inkling2-quiet-msggate-eq3349'/(file+'.py')) == digest
# Reuse the previous experiment's hash-checked loader, panels, model, and counts.
parent = HALF/'run.py'
assert hfile(parent) == '1c3256727c4db41379d1d87693452f0189e43d7b6c186e64c775f46233b1a8ef'
parent_text = parent.read_text()
def reuse(start, stop):
    exec(compile(parent_text[parent_text.index(start):parent_text.index(stop)], str(parent), 'exec'), globals())
reuse('shift=SHIFT', 'r=dict(seed=seed')
control = HALF/f'{seed}.json'
assert hfile(control)=={46211:'9775255c15aa427490a14e56ee27be2a3e89fa69357bfc46805eb7ba7e68e836',46212:'526454bf3108f0ee70b2e26cfebe506586a7c0a3bdbd36db5b61dd961842cf58'}[seed]
expected_zero=json.loads(control.read_bytes())['runs']['0']
rng = np.random.default_rng(seed)
first, second = [rng.integers(0,len(x),size=(256,B)) for _ in range(2)]
sched = np.concatenate([first,second])
assert np.array_equal(sched, np.random.default_rng(seed).integers(0,len(x),size=(512,B)))
schedule_sha = lambda a: hashlib.sha256(a.astype('<i8').tobytes()).hexdigest()
r = dict(seed=seed,arm=arm,cpu=cpu,runner=hfile(Path(__file__)),control_sha=hfile(control),counts=counts,
         schedule_sha=[schedule_sha(a) for a in (first,second)],runs={})
m = build(False,seed); m.use_hydramem = True
head,emb = m.lm_head.weight,m.embed.weight
assert head.requires_grad and head.shape==emb.shape==(2048,32) and head.untyped_storage().data_ptr()!=emb.untyped_storage().data_ptr()
assert torch.equal(head,(emb*32)/math.sqrt(32)); m.eval()
with torch.no_grad():
    snap = {k:p.clone() for k,p in m.named_parameters()}; probe = x[first[0]]; before = logits(m,probe)
    assert m.norm.shape==(32,) and m.norm.requires_grad and torch.equal(m.norm, torch.ones_like(m.norm))
    # Independent half-head forward on the probe, then restore exactly before the sole training intervention.
    head.mul_(.5); half_logits=logits(m,probe); head.copy_(snap['lm_head.weight']); m.norm.fill_(.5)
    for k,p in m.named_parameters(): assert torch.equal(p,snap[k]*.5 if k=='norm' else snap[k]), k
    after=logits(m,probe); assert torch.isfinite(before).all() and torch.equal(after,half_logits) and torch.equal(after,before*.5)
    del snap,before,half_logits,after
# Previous optimizer and scoring functions verbatim (before its training loop).
reuse('opt=torch.optim.AdamW', '\nfor step in range(257):')
assert os.sched_getaffinity(0)=={cpu} and torch.get_num_threads()==torch.get_num_interop_threads()==1
assert out.resolve().parent==HOME
pin={46211:{'aligned':'ec95f7faa562299e7fe0d398e7567ce03aea3862f90347ce3b85ae90156180c2','half':'632bbf144d2f6e20bf4987d31044b19582596cca652896c71497db1070f042e1'},46212:{'aligned':'91e383753955b6724c95821ca5297b83e86f1884c998e76029893d141249d6a6','half':'4fbeb962d8c5519d2d99d8507d686b81ef2eb8fd6fab45a3ecfac27e3287d03b'}}[seed]
assert hfile(HOME.parent/'hydra-head51246/run.py')=='f25a83f0d3dd121dd07d8df28d7453e98654caed1b57391e16b529f7e78b7fc5'
for name,digest in pin.items():
    path=HOME.parent/'hydra-head51246'/f'{seed}-{name}.json'; assert hfile(path)==digest
    obj=json.loads(path.read_bytes()); assert obj['schedule_sha']==r['schedule_sha'] and obj['counts']==counts and obj['updates']==512
r.update(trajectory_sha=pin, trace={})
@torch.inference_mode()
def diagnose(step):
    m.eval(); rms=lambda t:t.double().square().mean().sqrt().item()
    row=dict(gain_rms=rms(m.norm),head_radius=head.double().norm().item(),logits_rms=rms(logits(m,probe)))
    assert all(math.isfinite(v) and v>0 for v in row.values()); r['trace'][str(step)]=row
causal(m); diagnose(0)
r['runs']['0']={k:evaluate(docs) for k,docs in panels.items()}; assert r['runs']['0']==expected_zero and not s._DEV_EVENTS
for step,batch in enumerate(sched,1):
    m.train(); loss=F.cross_entropy(logits(m,x[batch]).transpose(1,2),y[batch],reduction='none'); weights=weight[batch]; opt.zero_grad(); obj=(weights*loss).sum()/weights.sum(); assert torch.isfinite(obj); obj.backward(); norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.); assert torch.isfinite(norm); opt.step()
    if step in (32,96,256,512): diagnose(step)
    if step in (256,512):
        causal(m); values={k:evaluate(docs) for k,docs in panels.items()}; assert not s._DEV_EVENTS
        assert all(len(v)==len(panels[p]) and all(math.isfinite(z) and z>0 for z in v) for p,bb in values.items() for v in bb.values())
        r['runs'][str(step)] = values
        dest = out.with_suffix('.prefix.json') if step==256 else out
        with dest.open('x') as fh: json.dump(dict(r,updates=step,dev_events=0,seconds=time.monotonic()-t0),fh,allow_nan=False,indent=2); fh.write('\n')
        print(seed,arm,step,'prefix complete' if step==256 else 'finished',flush=True)
