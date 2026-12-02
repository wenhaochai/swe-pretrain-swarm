import json,sys,torch
from pathlib import Path
sys.path.insert(0,'/task')
from nanotb import score

torch.set_num_threads(1)
code,ck,held = sys.argv[1:4]
m=score.load_model(code,ck,torch.device('cpu')); text=json.loads(Path(held).read_text())['text']; ids=m.tokenize(text); assert m.detokenize(ids)==text
x=torch.tensor(ids[:m.context])[None]; y=m.logits(x); assert torch.isfinite(y).all(); y2=x.clone();y2[:,128:]=x[:,128:].flip(1);y2[:,150]=m.eos_id
assert torch.equal(y[:,:128],m.logits(y2)[:,:128]); assert torch.equal(y,m.logits(x)); print('CPU checkpoint roundtrip, finite, prefix and stateless parity passed',list(y.shape))
