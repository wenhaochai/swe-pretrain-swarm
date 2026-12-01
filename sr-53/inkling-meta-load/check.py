"""Fresh-process scorer load test, or generate the disposable full-shape fixture."""
import hashlib,json,resource,shutil,sys,time
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));from meta_load import load
sys.path.insert(0,sys.argv[1]);import model as M

torch.set_num_threads(1); mode,root=sys.argv[2],Path(sys.argv[3]); torch.manual_seed(53)
if mode=='fixture':
    root.mkdir(exist_ok=False); n=M.Inkling2Mini();n.init_weights(53);torch.save(n.state_dict(),root/'model.pt');(root/'config.json').write_text(json.dumps({'model':M.CONFIG}));shutil.copyfile('/data/tokenizer/tokenizer.json',root/'tokenizer.json');sys.exit()
assert mode in ('reference','meta')
t0=time.perf_counter();m=(M.load(root,'cpu') if mode=='reference' else load(M,root,'cpu'));t1=time.perf_counter()
text='print("π")\n';ids=m.tokenize(text);assert m.detokenize(ids)==text;x=torch.tensor([ids]);y=m.logits(x);t2=time.perf_counter();peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024

def digest(tensors):
    h=hashlib.sha256()
    for t in tensors: h.update(memoryview(t.detach().cpu().contiguous().numpy()).cast('B'))
    return h.hexdigest()
assert torch.equal(y,m.logits(x)); d=digest(m.model.state_dict().values()); result=dict(arm=mode,load_s=t1-t0,load_plus_first_s=t2-t0,peak_MiB=peak,state=d,logits=digest([y]),tensors=len(m.model.state_dict()))
if m.model.c['hidden']==32:
    n=m.model;n.train();opt=torch.optim.SGD(n.parameters(),lr=.001);losses=[]; seq=torch.arange(17)*13;cu,mx=M.doc_boundaries(seq[:-1][None]);
    for i in range(4):
        opt.zero_grad(set_to_none=True);h=n.hidden(seq[:-1]+i,cu,mx);loss=torch.nn.functional.cross_entropy((h@n.lm_head.weight.bfloat16().T).float(),seq[1:]+i);loss.backward();opt.step();losses.append(loss.item())
    result.update(losses=losses,final=digest(n.state_dict().values()))
print(json.dumps(result))
