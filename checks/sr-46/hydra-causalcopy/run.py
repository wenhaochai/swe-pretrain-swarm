"""Evaluate a window-local categorical copy component on fixed scratch LMs."""
import sys,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent;exec(compile((here/'lookup.py').read_bytes(),str(here/'lookup.py'),'exec'))
p=Path('/workspace/hydra-repotransfer46/run.py');assert hashlib.sha256(p.read_bytes()).hexdigest()=='2f33f51161077ca863bf87bd62158087df2e4d03bc7b758853fd1b96b99a4e0b'
sys.argv.append('scaled');prefix,body=p.read_text().split('\nfor step,batch in enumerate(sched,1):');exec(compile(prefix,str(p),'exec'))
parent_result=Path('/workspace/hydra-repotransfer46')/f'{seed}-scaled.json';prev=json.loads(parent_result.read_bytes());assert sha(parent_result)=={46211:'5a06e6dc8735cf797e33abd095e7bc4b7632d163429a4f5ee795ef97fc998b65',46212:'6a9523b5ffdd0d205d88d8cb764ed012139cefeb0b29328ba56d4ba00e5db3db'}[seed]
r.update(copy_source_sha=sha(here/'lookup.py'),transfer_ref_sha=sha(parent_result),arms=['raw','ordered','rotated'],mix=.20)
@torch.inference_mode()
def compare(panel):
    sums={k:{'arg_bits':[],'other_bits':[]} for k in r['arms']};counts=[]
    for seq,mask,_ in panel:
        xi=torch.from_numpy(seq)[None];target=xi[:,1:]; am=torch.from_numpy(mask[1:]);om=(~am)&(target[0]!=eos); z=logits(m,xi[:,:-1]); nll=F.cross_entropy(z.transpose(1,2),target,reduction='none')[0].double();chosen,order=lookup(seq[:-1],eos);cand=torch.tensor(chosen); active=cand>=0
        # p_mix(y)=(1-lambda)*p_base(y)+lambda*1[y==candidate]. The comparison
        # is only a scoring shortcut; neither candidate nor lambda depends on y.
        losses={'raw':nll}; hit=cand==target[0]
        for key,c in [('ordered',cand),('rotated',(cand+1)%V)]:
            base=-nll+math.log(.8); combined=torch.where(c==target[0],torch.logaddexp(base,torch.full_like(base,math.log(.2))),base)
            losses[key]=torch.where(active,-combined,nll)
        counts.append([int((sel & active).sum()) for sel in (am,om)]+[int((sel & hit).sum()) for sel in (am,om)])
        for k,lossvec in losses.items():
            bits=lossvec/math.log(2)
            for name,sel in [('arg_bits',am),('other_bits',om)]:sums[k][name].append(float(bits[sel].sum()))
    return sums,counts
for step,batch in enumerate(sched,1):
    m.train(); loss=F.cross_entropy(logits(m,x[batch]).transpose(1,2),y[batch],reduction='none'); weights=weight[batch]; opt.zero_grad(); ((weights*loss).sum()/weights.sum()).backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    if step not in (96,256):continue
    m.eval();cell={};stats={}
    for name,panel in [('original',ordered),('transfer',transfer)]:
        cell[name],stats[name]=compare(panel); assert cell[name]['raw']==prev['runs'][str(step)][name]
    if 'counts' in r:assert r['counts']==stats
    r['counts']=stats;r['runs'][str(step)]=cell;save();print(seed,step,'raw replay',flush=True)
assert not s._DEV_EVENTS;r['seconds']=time.monotonic()-t0;save()
