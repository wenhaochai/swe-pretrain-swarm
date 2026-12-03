"""Switch only the projection LR after update 32, without resetting AdamW state."""
import hashlib, sys
from pathlib import Path
parent = Path('/workspace/hydra-projrate46')
p = parent / 'run.py'
assert hashlib.sha256(p.read_bytes()).hexdigest() == '28c78350f929bb28cd082534d612ddd29cdb5a75c68b0c3c25c7f449ac384dab'
assert not Path(sys.argv[1]).exists()
# The argument names the initial rate. Reuse the setup, not trained weights.
exec(compile(p.read_text().split("\nread='''")[0], str(p), 'exec'))
start = r['arm']; end = 'scaled' if start == 'unit' else 'unit'
rate_path = Path('/workspace/hydra-projrate46/run.py')
ref = json.loads(rate_path.with_name(f'{seed}-{start}.json').read_bytes())
r.update(initial_arm=start, final_arm=end, switch_after=32, parent_rate_sha=digest(rate_path))
for step, batch in enumerate(schedule, 1):
    if step == 33:
        assert opt.state[proj]['step'].item() == 32
        opt.param_groups[1]['lr'] = .002 * (1 if end == 'unit' else .5/math.sqrt(160))
        r['final_projection_lr'] = opt.param_groups[1]['lr']
    m.train(); loss=F.cross_entropy(logits(m,x[batch]).transpose(1,2),y[batch],reduction='none'); weights=weight[batch]; opt.zero_grad(); ((weights*loss).sum()/weights.sum()).backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step()
    if step not in (32,96,256): continue
    m.eval(); native=readout(); key=str(step); r['projection_norms'][key]=float(proj.detach().norm())
    if step == 32: assert native == ref['runs'][key] and r['projection_norms'][key] == ref['projection_norms'][key]
    r['runs'][key]=native; save(); print(seed,start,end,step,sum(native['arg_bits'])/3924,flush=True)
assert not s._DEV_EVENTS and opt.state[proj]['step'].item()==256
r['seconds']=time.monotonic()-t0; save()
