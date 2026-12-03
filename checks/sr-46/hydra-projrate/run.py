"""Compare the official projection multiplier and 1x inside matched local AdamW."""
import hashlib,sys
from pathlib import Path
p0=Path('/workspace/hydra-memoryage46/run.py'); src=p0.read_text(); pin=hashlib.sha256(p0.read_bytes()).hexdigest(); assert pin=='1f6ee4ae92cc01c894c6aaacab6fb8939ac544558928bcbb1d2ae5281a9e482e'
sec=src.index('\nfor step,batch in enumerate(schedule,1):')+1; init=src[:sec]; inner=src[sec:src.index('    if step not in (32,96,256):continue')]; old="arm in ('learned','zero','absent')"; assert init.count(old)==1; exec(compile(init.replace(old,"arm in ('unit','scaled')"),str(p0),'exec'))
proj=m.memory.ngram_proj.weight; scale=1. if arm=='unit' else .5/(proj.shape[1]**.5); assert proj.shape==(32,160) and opt.param_groups[0]['lr']==.002 and not opt.state
# Leave the non-projection parameters in their original order. AdamW is foreach=False.
group=opt.param_groups[0]; group['params']=[v for v in group['params'] if v is not proj]; opt.add_param_group(dict(params=[proj],lr=group['lr']*scale)); assert all(opt.param_groups[0][k]==opt.param_groups[1][k] for k in group if k not in ('params','lr'))
r.update(multiplier=scale,setup_sha=pin,projection_lr=opt.param_groups[1]['lr'],projection_norms={}); assert not proj.count_nonzero()
read='''    if step not in (32,96,256):continue
    m.eval();native=readout()
    if arm=='unit': assert native==old['runs'][str(step)]['raw']
    r['projection_norms'][str(step)]=float(proj.detach().norm()); r['runs'][str(step)]=native; save(); print(seed,arm,step,sum(native['arg_bits'])/3924,flush=True)
'''; exec(compile(inner+read,str(p0),'exec')); assert not s._DEV_EVENTS;r['seconds']=time.monotonic()-t0;save()
