"""Measure whether altered window starts change access to prior exact suffixes for scored targets."""
import gzip,itertools,json,sys
import numpy as np
sys.path.insert(0,sys.argv[1]);import train as tr
from nanotb.bpb import plan
from nanotb.score import assistant_spans,tool_call_spans,tool_args_spans,model_output_mask
X,A=tr.load_source_tokens('/data/train');d=tr.SourceDecoder('/data/tokenizer/tokenizer.json');t=tr.fit_copy_tokenizer(X,A[:512],d,32768,256,0,max_mb=4.)
def starts(n):
 a=np.zeros(n,np.int32)
 for lo,hi,s,_ in plan(n,32768,None,t.bos_id):a[s:hi]=lo
 return a
with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
 totals=np.zeros((4,4),dtype=np.int64)
 for line in itertools.islice(f,512,576):
  text=json.loads(line)['text'];base=t._enc.encode(text,allowed_special='all');ids=t.encode(text);i=ids.index(t.special_tokens['<|eot_id|>']);j=base.index(t.special_tokens['<|eot_id|>']);y=np.asarray(ids[i:],np.uint16);assert list(y)==base[j:];base_start=np.maximum(starts(len(base))[j:]-j,0); macro_start=np.maximum(starts(len(ids))[i:]-i,0)
  args=tool_args_spans(text,tool_call_spans(text,assistant_spans(text))); mask=model_output_mask(text,np.asarray(t.token_offsets(text)),args)[i:];
  for kidx,k in enumerate((2,4,8,16)):
   if len(y)<k:continue
   keys=np.lib.stride_tricks.sliding_window_view(y,k).copy().view('V'+str(2*k)).ravel(); order=keys.argsort(kind='stable'); cur=order[1:];prev=order[:-1]; hits=keys[cur]==keys[prev]; donor=np.full(len(keys),-1,np.int32);donor[cur[hits]]=prev[hits]
   # Both the prefix and the following symbol must lie inside the visible window. Donor may overlap the query, as long as its successor is earlier than the target.
   bm=(donor>=base_start[k-1:]);mm=(donor>=macro_start[k-1:]);eligible=mask[k-1:];totals[kidx]+=np.bincount(bm[eligible].astype(int)*2+mm[eligible],minlength=4)
 print('k=2,4,8,16; neither, macro-only, ordinary-only, both',totals.tolist())
