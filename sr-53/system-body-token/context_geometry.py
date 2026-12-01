"""Train-only diagnostics for fixed system macros; outputs aggregates, never a fitted tokenizer."""
import sys,gzip,json,itertools,collections
import numpy as np
sys.path.insert(0,sys.argv[1]);import train as tr
from nanotb.score import assistant_spans,tool_call_spans,tool_args_spans,model_output_mask,span_bytes
from nanotb.bpb import plan
X,A=tr.load_source_tokens('/data/train'); d=tr.SourceDecoder('/data/tokenizer/tokenizer.json'); cut=512; t=tr.fit_copy_tokenizer(X,A[:cut],d,32768,256,0,max_mb=4.); print('vocab',t.vocab_size,'body_count',len(t.system_bodies),flush=True)
def lefts(n):
 r=np.zeros(n,np.int32);w=plan(n,32768,None,t.bos_id)
 for lo,hi,s,_ in w:r[s:hi]=lo
 return r,len(w)
rows=[]
with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
 for line in itertools.islice(f,cut,cut+64):
  s=json.loads(line)['text']; z=t.encode(s);base=t._enc.encode(s,allowed_special='all');eo=s.index('<|eot_id|>');i=z.index(t.special_tokens['<|eot_id|>']);j=base.index(t.special_tokens['<|eot_id|>']);assert z[i:]==base[j:];assert t.decode(z)==s
  aa=tool_args_spans(s,tool_call_spans(s,assistant_spans(s)));ii=np.flatnonzero(model_output_mask(s,np.asarray(t.token_offsets(s)),aa)); assert (ii>=i).all(); jj=ii+j-i
  ml,mw=lefts(len(z));bl,bw=lefts(len(base)); change=np.maximum(0,bl[jj]-j)-np.maximum(0,ml[ii]-i)
  rows.append([len(base),len(z),bw,mw,len(change),(change>0).sum(),(change==0).sum(),(change<0).sum(),change.sum(),span_bytes(s,aa)])
y=np.sum(rows,axis=0);print('base_tokens, macro_tokens, base_windows, macro_windows, args_tokens, increased_context, same, decreased_context, sum_context_diff, arg_bytes',y.tolist());print('non-system context change tokens per arg target',y[-2]/y[4],flush=True)
