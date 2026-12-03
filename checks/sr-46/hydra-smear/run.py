"""Equal-update H2a input-smear contrast; invoke python3 -IB run.py NEW_JSON SEED."""
import hashlib,inspect,json,sys,textwrap,types
from pathlib import Path
root=Path('/workspace'); src=root/'hydra-canond-subword46/run.py'; digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
assert digest(src)=='021e6b832f6d7bc8dffe94fe1cfe8a5d8ac2a3c988d759a9834420d5751f405e'
seed=int(sys.argv[2]); assert seed in (46211,46212)
# Reuse the pinned trainer setup and panel but not its Canon experiment.
exec(compile(src.read_text().split('for seed in r[\'seeds\']:')[0],str(src),'exec'))
archive=root/'hydra-rescal46/result.json'; assert digest(archive)=='5be47911538411aac370537524da8d93718dba7aadf1884d1acd8090ddd2ae38'; old=json.loads(archive.read_bytes()); assert r['per_repo_bytes']==old['per_repo_bytes']
r.update(seed=seed,baseline_sha=digest(archive),setup_sha=digest(src)); del r['seeds']; r['other_tokens']=old['other_tokens']; sched=np.random.default_rng(seed).integers(0,len(x),size=(32,B)); arms=('raw','shrink','lag');

def modify(m,arm):
    # Only the lag arm adds the previous normalized embedding. Shrink retains
    # the same learned gate, attenuation, location and initialization.
    p='hidden_states = MB.rms_norm(x_emb, self.embed_norm, eps).to(w_dt)'; code=textwrap.dedent(inspect.getsource(type(m).hidden)); assert code.count(p)==1
    extra='\n    gate = 0.2 * torch.sigmoid(F.linear(hidden_states.float(), self.smear_w, self.smear_b))\n    prev = F.pad(hidden_states[:-1].float() * same1, (0,0,1,0))\n    hidden_states = (1-gate)*hidden_states' + (' + gate*prev' if arm=='lag' else '')
    ns=dict(type(m).hidden.__globals__); exec(compile(code.replace(p,p+extra),str(Path(__file__)),'exec'),ns); m.hidden=types.MethodType(ns['hidden'],m)
    m.smear_w=torch.nn.Parameter(torch.zeros(1,32)); m.smear_b=torch.nn.Parameter(torch.full((1,),-2.))

for arm in arms:
    m=build(False,seed)
    if arm!='raw': modify(m,arm)
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01,foreach=False)
    for batch in sched:
        ce=F.cross_entropy(logits(m,x[batch]).transpose(1,2),y[batch],reduction='none'); w=weight[batch];opt.zero_grad(); ((ce*w).sum()/w.sum()).backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    m.eval(); sums={'arg_bits':[],'other_bits':[]}; den=[]
    with torch.inference_mode():
        probe=x[:2].clone(); probe[:,39]=eos; z=logits(m,probe); alt=probe.clone(); alt[:,80:]=bos; assert torch.equal(logits(m,alt)[:,:80],z[:,:80]); alt=probe.clone(); alt[:,1:39]=bos; assert torch.equal(logits(m,alt)[:,40:],z[:,40:]); assert torch.equal(logits(m,probe),z)
        for seq,mask,_ in ordered:
            seq=torch.from_numpy(seq)[None]; tar=seq[:,1:]; arg=torch.from_numpy(mask[1:]); other=~arg&(tar[0]!=eos); den.append(int(other.sum())); z=logits(m,seq[:,:-1]); bits=F.cross_entropy(z.transpose(1,2),tar,reduction='none')[0].double()/math.log(2)
            for k,mask in [('arg_bits',arg),('other_bits',other)]: sums[k].append(float(bits[mask].sum()))
    assert den==old['other_tokens']; r['runs'][arm]=sums
    if arm=='raw': assert sums==old['runs'][str(seed)]['raw']
    else: assert m.smear_w.abs().max().item()>0
    save(); print(seed,arm,sum(sums['arg_bits'])/3924,sum(sums['other_bits'])/12746,flush=True)
assert not s._DEV_EVENTS; r['seconds']=time.monotonic()-t0;save()
