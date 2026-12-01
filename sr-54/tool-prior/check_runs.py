"""Independent row-by-row oracle comparisons; truncation removes closing delimiters."""
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent/'recipe'))
from tool_prior import runs, apply, fit
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pilot import keys


class Tok:
    pb = [b'<tool_call>',b'</tool_call>',b'<eos>',b'<|eot_id|>',b'x',b'{"name": "',b'A',b'", "arguments": ',b'{}',b'B',b'x'*210]
    vocab_size = len(pb); eos_id = 2
    def token_to_id(self,s): return self.pb.index(s.encode())


t = Tok(); seq = np.array([8,0,5,6,7,8,1,0,5,9,7,8,0,5,6,3,5,9,7,2,0,10,5,6,7,0,5,9,7,8]); table = fit(t,seq,np.array([[0,len(seq)]]),set(),0)
assert set(table)=={'A','B'}
# Independent count/formula oracle; compare not just the names but their exact bias.
cs = {k:np.zeros(t.vocab_size) for k in table}
for key,y in zip(keys(seq,t),seq[1:]):
    if key is not None: cs[key.decode()][y] += 1
pool = sum(cs.values())+.5; pool /= pool.sum()
for k,c in cs.items():
    np.testing.assert_allclose(table[k].numpy(),.125*np.clip(np.log((c+256*pool)/(c.sum()+256)/pool),-3,3),atol=1e-8)
for a in range(len(seq)):
    for b in range(a+1,len(seq)+1):
        x = seq[a:b]; out = torch.zeros(1,len(x),t.vocab_size); exp = out.clone()
        for i,key in enumerate(keys(x,t)):
            if key is not None: exp[0,i] += table[key.decode()]
        apply(out,torch.tensor(x)[None],t,table); torch.testing.assert_close(out,exp,atol=0,rtol=0)
print('465/465 windows matched sequential oracle; counts and biases matched')
