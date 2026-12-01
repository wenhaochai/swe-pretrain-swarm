import gzip,itertools,json,sys,time
import numpy as np,torch
sys.path.append('/task');from nanotb.score import load_model,assistant_spans,tool_call_spans,tool_args_spans,model_output_mask,span_bytes
from nanotb.appl import decode_offsets
code,ck=sys.argv[1:];m=load_model(code,ck,'cpu'); tok=m.tok
rows=[]; saved=[]
with gzip.open('/data/train/sessions.jsonl.gz','rt') as f,torch.inference_mode():
 for line in itertools.islice(f,32,48):
  text=json.loads(line)['text'];base=tok._enc.encode(text,allowed_special='all');ids=m.tokenize(text);o=decode_offsets(m,ids,text);b=decode_offsets(m,base,text);assert m.detokenize(ids)==text and o is not None and b is not None
  a=tool_args_spans(text,tool_call_spans(text,assistant_spans(text))); ab=model_output_mask(text,b,a);am=model_output_mask(text,o,a);assert np.array_equal(np.array(ids)[am],np.array(base)[ab]);assert np.array_equal(o[am],b[ab]); assert list(tok.encode_batch([text],num_threads=1)[0])==list(ids)
  rows.append([len(base),len(ids),ab.sum(),span_bytes(text,a)]);saved.append(len(base)-len(ids))
  if len(rows)==1:
   cut=128;x=torch.tensor(ids[:256])[None];y=x.clone();y[:,cut:]=x[:,cut:].flip(1);z=m.logits(x).float();fut=(m.logits(y)[:,:cut].float()-z[:,:cut]).abs().max().item();rep=(m.logits(x).float()-z).abs().max().item();assert z.isfinite().all() and fut<1e-4 and rep<1e-4;print('logits',z.shape,'causal_diff',fut,'repeat_diff',rep)
   p,e=tok._split_system(text);assert p and tok._split_system(text[:40]+'invalid'+text[40:])[0]==[];assert tok._split_system('user says: '+text)[0]==[]
print('base_tokens/macro_tokens/arg_tokens/arg_bytes',np.sum(rows,axis=0),'savings range',min(saved),max(saved))
