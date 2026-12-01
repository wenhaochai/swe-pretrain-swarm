"""Run the submission's complete pointer-fit routine and reload its checkpoint on toy data."""
import os, sys, json, tempfile
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[3] / 'sr-55' / 'hourglass-pointer-24')]
import torch, numpy as np
from types import SimpleNamespace
from hourglass_stack_smoke import toy_tokenizer
import model as M
from fit_pointer import fit
from pointer import call_positions

torch.manual_seed(14); torch.set_num_threads(1)
tok = toy_tokenizer()
c = dict(M.CONFIG, layers=24, hidden=32, heads=4, kv_heads=4, vocab=tok.vocab_size, bos_id=tok.bos_id, eos_id=tok.eos_id, eot_id=tok.token_to_id('<|eot_id|>'), seq_len=32)
net = M.MHGAU(c).eval()
role = SimpleNamespace(canon_lut=M.build_transducer_conjugate_tables(tok,tok.vocab_size)[2])
xs=[]; ys=[]; offsets=[]
for s in ('red','blue','gold','gray','tan','green'):
    yy = tok.encode('<tool_response>'+s+'</tool_response><tool_call>'+s+' '+s+'</tool_call>')+[tok.eos_id]
    labels = np.zeros(len(yy),np.uint8); start=yy.index(tok.token_to_id('<tool_call>'))+1; end=yy.index(tok.token_to_id('</tool_call>')); labels[start:end:2]=6; labels[start+1:end:2]=7
    offsets.append((len(xs),len(xs)+len(yy))); xs.extend(yy); ys.extend(labels)
with tempfile.TemporaryDirectory() as out:
    ptr=fit(net,tok,np.array(xs),np.array(ys),offsets,role,0,1,0,[4,5],out)
    torch.save(net.state_dict(),Path(out)/'model.pt'); tok.save(str(Path(out)/'custom_tok.json')); (Path(out)/'config.json').write_text(json.dumps({'model':c})); loaded=M.load(out,torch.device('cpu')); bare=M._M(net,tok,torch.device('cpu'),32); bare.pointer=ptr
    text='<tool_response>pine</tool_response><tool_call>pine pine</tool_call>'; ids=torch.tensor([tok.encode(text)]); assert loaded.detokenize(loaded.tokenize(text))==text
    with torch.no_grad():
        a,b=bare.logits(ids),loaded.logits(ids)
        assert torch.isfinite(b).all(); assert torch.equal(a,b)
        print('fitted pointer and model reload exact',tuple(b.shape),flush=True)
