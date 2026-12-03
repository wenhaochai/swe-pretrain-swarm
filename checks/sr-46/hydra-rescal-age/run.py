"""Same training trajectory, fixed or refitted bias at 32, 96 and 256 updates."""
import hashlib,json,sys,time,os
from pathlib import Path
root=Path(__file__).resolve().parent; parent=Path('/workspace/hydra-rescal46');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest(); assert sys.flags.isolated and sys.dont_write_bytecode
assert sha(parent/'run.py')=='f94b00637f22823d0cfb9498f31248246004cc911ef23e6b8709b42d1e69b792' and sha(parent/'result.json')=='5be47911538411aac370537524da8d93718dba7aadf1884d1acd8090ddd2ae38'
seed=int(sys.argv[2]);assert seed in (46211,46212); ref32=json.loads((parent/'result.json').read_bytes());own=Path(__file__);code=(parent/'run.py').read_text().split("for seed in r['seeds']:")[0];exec(compile(code,str(parent/'run.py'),'exec'))
# Parent setup constructs the identical train-only panel and calibration set. Never reload model weights.
r.update(source_sha256=sha(own),parent_source_sha=sha(parent/'run.py'),parent_result_sha=sha(parent/'result.json'),seed=seed,seeds=[seed],steps=256,checkpoints=[32,96,256]);save(); m=build(False,seed);opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01,foreach=False);schedule=np.random.default_rng(seed).integers(0,len(x),size=(256,B));frozen=None
for step,batch in enumerate(schedule,1):
    m.train();loss=F.cross_entropy(logits(m,x[batch]).transpose(1,2),y[batch],reduction='none');weights=weight[batch];opt.zero_grad();((weights*loss).sum()/weights.sum()).backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    if step not in r['checkpoints']:continue
    m.eval()
    with torch.inference_mode():
        e=torch.zeros(V,dtype=torch.float64)
        for ii in torch.from_numpy(cal).split(2):e+=logits(m,x[ii])[weight[ii]==1].double().softmax(-1).sum(0)
        assert abs(float(e.sum())-5691)<1e-8;bias=(.5*((obs+1)/(e+1)).log()).float()
        if frozen is None:frozen=bias.clone()
        cell={k:{'arg_bits':[],'other_bits':[]} for k in ('raw','matched_prior','early','refit')};outside_n=[]
        for seq,mask,nb in ordered:
            xi=torch.from_numpy(seq)[None];target=xi[:,1:];am=torch.from_numpy(mask[1:]);om=(~am)&(target[0]!=eos);outside_n.append(int(om.sum()));z=logits(m,xi[:,:-1]);
            for key,b in zip(cell,(0.,prior,frozen,bias)):
                bits=F.cross_entropy((z+b).transpose(1,2),target,reduction='none')[0].double()/math.log(2);cell[key]['arg_bits'].append(float(bits[am].sum()));cell[key]['other_bits'].append(float(bits[om].sum()))
        assert outside_n==ref32['other_tokens'];r['other_tokens']=outside_n
        if step==32:
            for k,q in [('raw','raw'),('matched_prior','matched_prior'),('early','residual'),('refit','residual')]:assert cell[k]==ref32['runs'][str(seed)][q]
        r['runs'][str(step)]=cell;save();print(seed,step,[(k,round(sum(v['arg_bits'])/3924,5),round(sum(v['other_bits'])/12746,5)) for k,v in cell.items()],flush=True)
assert not s._DEV_EVENTS;r['seconds']=time.monotonic()-t0;save()
