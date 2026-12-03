"""Matched scratch training with a learned, permanently zero, or absent memory source."""
import hashlib,json,os,sys,time
from pathlib import Path
ROOT=Path('/workspace'); age=ROOT/'hydra-rescal-age46'; p=age/'run.py'; digest=lambda q:hashlib.sha256(q.read_bytes()).hexdigest()
assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize and len(os.sched_getaffinity(0))==1
assert digest(p)=='01cc94adccde0022915b9c38de9eb5c71c4b437fb934e3a0b12c9c0cc0f2bac3'; arm=sys.argv[3]; assert arm in ('learned','zero','absent')
# Exactly the archived setup through initialization and the 256-batch schedule.
source=p.read_text(); marker='for step,batch in enumerate(schedule,1):'; assert source.count(marker)==1; exec(compile(source.split(marker)[0],str(p),'exec'))
archive=age/f'seed{seed}.json'; assert digest(archive)=={46211:'5c965fbbb753e1307353b50adefe87d8f4c2c3752b1cd61725c63cb6242168ff',46212:'e85358a3293197ad3069eb07adec488f82a73176314c634ad2e81e38abda2c08'}[seed]; old=json.loads(archive.read_bytes()); assert m.hydramem_inject=='source' and m.use_hydramem and not m.memory.ngram_proj.weight.count_nonzero()
r.update(arm=arm,age_sha=digest(p),archive_sha=digest(archive),other_tokens=old['other_tokens']); assert r['per_repo_bytes']==old['per_repo_bytes']; assert list(schedule.shape)==[256,2]
if arm=='absent': m.use_hydramem=False
elif arm=='zero': m.memory.requires_grad_(False)

@torch.inference_mode()
def readout():
    sums={'arg_bits':[],'other_bits':[]}; den=[]
    for seq,mask,_ in ordered:
        xi=torch.from_numpy(seq)[None]; target=xi[:,1:]; am=torch.from_numpy(mask[1:]); om=(~am)&(target[0]!=eos); den.append(int(om.sum())); z=logits(m,xi[:,:-1]); bits=F.cross_entropy(z.transpose(1,2),target,reduction='none')[0].double()/math.log(2)
        for key,sel in [('arg_bits',am),('other_bits',om)]: sums[key].append(float(bits[sel].sum()))
    assert den==old['other_tokens'];return sums

for step,batch in enumerate(schedule,1):
    m.train();loss=F.cross_entropy(logits(m,x[batch]).transpose(1,2),y[batch],reduction='none');weights=weight[batch];opt.zero_grad();((weights*loss).sum()/weights.sum()).backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    if step not in (32,96,256):continue
    m.eval(); native=readout(); cell={'native':native}; proj=m.memory.ngram_proj.weight; assert bool(proj.count_nonzero())==(arm=='learned')
    if arm=='learned':
        assert native==old['runs'][str(step)]['raw']; saved=proj.detach().clone()
        with torch.no_grad(): proj.zero_()
        cell['mute']=readout(); m.use_hydramem=False; cell['drop']=readout(); m.use_hydramem=True
        with torch.no_grad(): proj.copy_(saved)
        assert torch.equal(proj,saved)
    r['runs'][str(step)]=cell;save();print(seed,arm,step,[(k,round(sum(v['arg_bits'])/3924,6)) for k,v in cell.items()],flush=True)
assert not s._DEV_EVENTS;r['seconds']=time.monotonic()-t0;save()
