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
assert len(sys.argv) == 4
seed, arm = int(sys.argv[2]), sys.argv[3]
cpu = {(46211,'aligned'):25, (46212,'aligned'):29, (46211,'half'):34, (46212,'half'):35}[seed,arm]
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
control = archive if arm == 'aligned' else HALF/f'{seed}.json'
if arm == 'half':
    assert hfile(control) == {46211:'9775255c15aa427490a14e56ee27be2a3e89fa69357bfc46805eb7ba7e68e836',46212:'526454bf3108f0ee70b2e26cfebe506586a7c0a3bdbd36db5b61dd961842cf58'}[seed]
expected = json.loads(control.read_bytes())['runs']['256']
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
    if arm == 'half': head.mul_(0.5)
    for k,p in m.named_parameters(): assert torch.equal(p, snap[k]*0.5 if arm=='half' and k=='lm_head.weight' else snap[k]), k
    after = logits(m,probe); assert torch.isfinite(before).all() and torch.equal(after,before*0.5 if arm=='half' else before) and torch.equal(after.argmax(-1),before.argmax(-1)); del snap,before,after
# Previous optimizer and scoring functions verbatim (before its training loop).
reuse('opt=torch.optim.AdamW', '\nfor step in range(257):')
assert os.sched_getaffinity(0)=={cpu} and torch.get_num_threads()==torch.get_num_interop_threads()==1
causal(m)
for step,batch in enumerate(sched,1):
    m.train(); loss=F.cross_entropy(logits(m,x[batch]).transpose(1,2),y[batch],reduction='none'); weights=weight[batch]; opt.zero_grad(); obj=(weights*loss).sum()/weights.sum(); assert torch.isfinite(obj); obj.backward(); norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.); assert torch.isfinite(norm); opt.step()
    if step in (256,512):
        causal(m); values={k:evaluate(docs) for k,docs in panels.items()}; assert not s._DEV_EVENTS
        assert all(len(v)==len(panels[p]) and all(math.isfinite(z) and z>0 for z in v) for p,bb in values.items() for v in bb.values())
        r['runs'][str(step)] = values
        if step==256: assert values==expected, (arm,seed,'prefix mismatch')
        dest = out.with_suffix('.prefix.json') if step==256 else out
        with dest.open('x') as fh: json.dump(dict(r,updates=step,dev_events=0,seconds=time.monotonic()-t0),fh,allow_nan=False,indent=2); fh.write('\n')
        print(seed,arm,step,'prefix verified' if step==256 else 'finished',flush=True)
