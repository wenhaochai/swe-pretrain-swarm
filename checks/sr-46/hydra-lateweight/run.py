"""Fork late background weights from a single exact step-192 state per seed."""
import hashlib,sys,copy
from pathlib import Path
prior=Path('/workspace/hydra-otherweight46/run.py'); assert hashlib.sha256(prior.read_bytes()).hexdigest()=='916df5c42e504f5a2b08c5349d4d4e19348ab49bc91d8b6a52df05634ea2cfcf'
assert len(sys.argv)==3; sys.argv.append('same'); exec(compile(prior.read_text().split('\n# Keep the parent')[0],str(prior),'exec'))
old_path=prior.with_name(f'{seed}-same.json'); old=json.loads(old_path.read_bytes()); assert sha(old_path)=={46211:'ed54920f8d23be84ade9a48b64dd869e2b2b28bad91ae6ce264e56930c47926b',46212:'6cbc70138d54a949adba8d60344c81fb71279f491c474338ba7d070625f12590'}[seed]
r.update(prior_sha=sha(prior),old_sha=sha(old_path),fork_step=192,late_runs={}); r.pop('condition');r.pop('other_weight')
def advance(step,w):
    batch=sched[step-1]; m.train(); loss=F.cross_entropy(logits(m,x[batch]).transpose(1,2),y[batch],reduction='none'); weights=w[batch]; opt.zero_grad(); ((weights*loss).sum()/weights.sum()).backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
def score():
    m.eval();return dict(original=evaluate(ordered),transfer=evaluate(transfer))
for step in range(1,193):
    advance(step,weight)
    if step in (32,96,192):
        v=score();key=str(step)
        if step<192: assert v==old['runs'][key]
        r['runs'][key]=v;save()
# State dicts are in-memory only. Re-deepcopy moments for every load: Adam mutates them.
model192=copy.deepcopy(m.state_dict()); adam192=copy.deepcopy(opt.state_dict()); rng192=torch.get_rng_state().clone()
assert int(opt.state[proj]['step'])==192
for name,bg in [('same',.22),('half',.11),('double',.44)]:
    m.load_state_dict(model192);opt.load_state_dict(copy.deepcopy(adam192));opt.zero_grad(set_to_none=True);torch.set_rng_state(rng192); assert int(opt.state[proj]['step'])==192
    weights_late=torch.where(background,weight.new_tensor(bg),weight);assert (weights_late[omitted]==0).all() and (weights_late[argument]==1).all()
    r['late_runs'][name]={}
    for step in range(193,257):
        advance(step,weights_late)
        if step in (208,224,256):
            key=str(step);v=score()
            if name=='same' and step==256: assert v==old['runs'][key]
            r['late_runs'][name][key]=v;save();print(seed,name,step,sum(v['transfer']['arg_bits'])/7962,flush=True)
assert not s._DEV_EVENTS;r['seconds']=time.monotonic()-t0;save()
