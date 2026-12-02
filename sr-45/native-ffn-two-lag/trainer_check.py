"""Train 24 narrow blocks through both stages; validate real saved scorer and tokenizer."""
import gzip,json,os,subprocess,sys
from pathlib import Path
import numpy as np
import torch

recipe=Path(__file__).resolve().parent/'recipe';data,out=map(Path,sys.argv[1:3]);assert not out.exists()
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',RAYON_NUM_THREADS='1')
cmd=[sys.executable,'-IB',str(Path(sys.argv[3])/'train.py') if len(sys.argv)>3 else str(recipe/'train.py'),'--data',str(data),'--out',str(out),'--seed','23','--max_steps','96','--seq_len','1024','--batch','1','--hidden','64','--inter','160','--layers','24','--heads','4','--kv_heads','2','--head_dim','16','--sliding_window_size','64','--target_vocab','1024','--tok_fit_docs','16','--tok_fit_slice_toks','512','--tok_fit_max_mb','4','--val_docs','1','--mtp_cap','64','--compile','0','--smem_ce','0','--log_every','8']
p=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);print(p.stdout,flush=True);p.check_returncode()
sys.path.insert(0,str(Path(sys.argv[3]) if len(sys.argv)>3 else recipe));sys.path.append('/task');import model
from nanotb.appl import decode_offsets
m=model.load(str(out),'cpu');torch.set_num_threads(1);assert [b.window for b in m.model.layers]==[128,96,48,32,16,0]*4
with gzip.open(data/'train/sessions.jsonl.gz','rb') as f:text=json.loads(next(f))['text'][:8000]
for sample in [text,'é\n文件.py «👩🏾‍💻» \\"x\\"\r\n 12345']:
    ids=m.tokenize(sample);assert m.detokenize(ids)==sample;assert np.array_equal(np.asarray(m.token_offsets(sample)),decode_offsets(m,ids,sample))
x=torch.tensor(m.tokenize(text)[:1024])[None];assert x.size(1)==1024
y=m.logits(x);assert torch.isfinite(y).all();q=x.clone();q[:,700:]=33;assert torch.equal(m.logits(q)[:,:700],y[:,:700]);m.logits(x[:,:131]);assert torch.equal(m.logits(x),y)
s=json.loads((out/'config.json').read_text())['train_summary'];assert s['steps']==96 and [z['T'] for z in s['stages']]==[512,1024]
print(json.dumps(dict(steps=s['steps'],positions=s['total_tokens'],stage_steps=[z['steps'] for z in s['stages']],offsets_exact=True,causal=True,stateless=True)))
