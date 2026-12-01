import sys,gzip,runpy,itertools,json,collections,re
import numpy as np
sys.path.insert(0,sys.argv[1]);import train as tr
from nanotb.score import assistant_spans,tool_call_spans,tool_args_spans,model_output_mask
from nanotb.bpb import plan
ns=runpy.run_path(str(__import__('pathlib').Path(__file__).with_name('toolline53.py')));ranks=ns['ranks'];pat=ns['header'];X,A=tr.load_source_tokens('/data/train');d=tr.SourceDecoder('/data/tokenizer/tokenizer.json');t=tr.fit_copy_tokenizer(X,A[:512],d,32768,256,0,max_mb=4.); K=128
only=[s for s,i in ranks.items() if i<K];R={s:i for i,s in enumerate(only)}; docs=0;matches=0;safe=0;saved=0; total=0; argn=0;losses=np.zeros(3,np.int64);gain=losses.copy();oldwins=newwins=0; boundary_skips=0
with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
 for line in itertools.islice(f,512,576):
  item=json.loads(line);s=item['text'];docs+=1;orig=t._enc.encode(s,allowed_special='all');offs=np.cumsum([0]+[len(t.pb[i]) for i in orig]);sp=[]
  # Byte boundaries matter: a base newline+indent token may span two lines. Conservatively skip lines whose endpoints differ from ordinary BPE boundaries.
  for m in pat.finditer(s):
   base=len(s[:m.start(1)].encode());pos=base
   for seg in m.group(1).splitlines(keepends=True):
    end=pos+len(seg.encode());r=R.get(seg)
    if r is not None:
     matches+=1;lo,hi=offs.searchsorted((pos,end));
     if offs[lo]==pos and offs[hi]==end and hi>lo+1:sp.append((lo,hi,r));safe+=1
     else:boundary_skips+=1
    pos=end
  y=np.asarray(orig,np.int64);z=[];idsmap=np.zeros(len(y),np.int64);p=0
  for lo,hi,r in sp:
   idsmap[p:lo]=np.arange(len(z),len(z)+lo-p);z.extend(y[p:lo]);idsmap[lo:hi]=-1;z.append(t.vocab_size+r);p=hi
  idsmap[p:]=np.arange(len(z),len(z)+len(y)-p);z.extend(y[p:]);z=np.array(z);saved+=len(y)-len(z);total+=len(y)
  ab=tool_args_spans(s,tool_call_spans(s,assistant_spans(s)));byteends=offs[1:]; # Restrict denominator/check to arguments; use true offsets for Unicode.
  o=np.array(t.token_offsets(s)); # fit uses system macro; account for system compression in offsets
  nlead=len(orig)-len(o);q0=np.flatnonzero(model_output_mask(s,o,ab));q=q0+nlead;assert all(y[q]==np.array(t.encode(s))[q0]);qz=idsmap[q];assert all(qz>=0) and all(y[q]==z[qz]);argn+=len(q)
  def start(y):
   w=plan(len(y),32768,None,t.bos_id);a=np.zeros(len(y),np.int32)
   for lo,hi,ss,_ in w:a[ss:hi]=lo
   return a,len(w)
  b,bw=start(y);a,aw=start(z);oldwins+=bw;newwins+=aw
  def hit(y,q,starts,k):
   gram=np.lib.stride_tricks.sliding_window_view(y.astype(np.uint16),k).copy().view('V'+str(2*k)).ravel();order=gram.argsort(kind='stable');ix=order[1:];p=order[:-1];same=gram[p]==gram[ix];don=np.full(len(gram),-1,np.int32);don[ix[same]]=p[same];return don[q-k+1]>=starts[q]
  for j,k in enumerate([2,4,8]):
   pre=hit(y,q,b,k);post=hit(z,qz,a,k);losses[j]+=(pre&~post).sum();gain[j]+=(~pre&post).sum()
print('docs total tokens saved matches safe boundary_skips argn',docs,total,saved,matches,safe,boundary_skips,argn,'oldnewwins',oldwins,newwins,'losses and gains for exact k=2,4,8',losses,gain)
