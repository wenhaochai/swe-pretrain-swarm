"""Factor native vs meta assignment and eager vs mapped load on CPU. No dev input."""
import hashlib,json,resource,sys,time
from pathlib import Path
import torch
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parent)); from meta_load import load
sys.path.insert(0,sys.argv[1]); import model as M

def native_map(root):
    c=json.loads((root/'config.json').read_text())['model']; n=M.Inkling2Mini(c).to('cpu')
    sd=torch.load(root/'model.pt',map_location='cpu',weights_only=True,mmap=True)
    n.load_state_dict(sd); n.eval(); tok=Tokenizer.from_file(str(root/'tokenizer.json'))
    return M._M(n,tok,torch.device('cpu'),c['seq_len'])

def digest(ts):
    h=hashlib.sha256()
    for t in ts: h.update(memoryview(t.detach().contiguous().numpy()).cast('B'))
    return h.hexdigest()

def sample():
    r=resource.getrusage(resource.RUSAGE_SELF); return time.perf_counter(),r.ru_maxrss/1024,r.ru_minflt,r.ru_majflt

torch.set_num_threads(1);torch.manual_seed(53); arm,root=sys.argv[2],Path(sys.argv[3]);assert arm in ('native','native-map','meta','meta-map')
r0=sample()
if arm=='native':m=M.load(str(root),'cpu')
elif arm=='native-map':m=native_map(root)
else:m=load(M,root,'cpu',mmap=arm=='meta-map')
r1=sample(); x=[]
for text in ('print("π")\n','type(path).__name__','if value is not None:\n    return value\n'):
    ids=m.tokenize(text);assert m.detokenize(ids)==text;x.append(torch.tensor([ids]))
y=[m.logits(x[0])];r2=sample();y.extend(m.logits(z) for z in x[1:]);r3=sample()
out=dict(arm=arm,load_s=r1[0]-r0[0],first_s=r2[0]-r0[0],three_s=r3[0]-r0[0],peak_MiB=r3[1],minor_faults=r3[2]-r0[2],major_faults=r3[3]-r0[3],state=digest(m.model.state_dict().values()),logits=digest(y))
if m.model.c['hidden']==32:
    n=m.model;n.train(); opt=torch.optim.SGD(n.parameters(),lr=.001);losses=[];seq=torch.arange(17)*13;cu,mx=M.doc_boundaries(seq[:-1][None]);
    for i in range(4):
        opt.zero_grad(set_to_none=True);h=n.hidden(seq[:-1]+i,cu,mx);loss=torch.nn.functional.cross_entropy((h@n.lm_head.weight.bfloat16().T).float(),seq[1:]+i);loss.backward();opt.step();losses.append(loss.item())
    out.update(losses=losses,final=digest(n.state_dict().values()))
print(json.dumps(out))
