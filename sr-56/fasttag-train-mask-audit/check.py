"""Count differences in *argument membership*, not accuracy or dev BPB."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

root,data=map(lambda s:Path(s).resolve(),sys.argv[1:])
for name,sha in [('train','3e79a1036fb01190cebedc9b10a7a74fd798e449db2aaf63e9c71e7bfeac15e8'),('model','b65db467d555b39b5fd41880cc003651f614ee5ef19912fdba1a412d585f17eb'),('atomic_tagger','d474c9a423792c007593fde80a4a6796e6296a5a5d8f2acba7c178aafa2eb432')]:
    assert hashlib.sha256((root/(name+'.py')).read_bytes()).hexdigest()==sha
sys.path[:0]=[str(root),'/task'];import train
from nanotb import score,appl
for mod,sha in [(score,'e7ad4cdf0de3994d1f161c429a90854ad7c4a3830880a00b235d1c409f621be3'),(appl,'bdc41c3ef1f3c24884cea07de78ab176fcc408fbcbaf03c3aef26c05eb9c84b3')]:assert hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()==sha
src,off=train.load_source_tokens(data/'train'); dec=train.SourceDecoder(str(data/'tokenizer/tokenizer.json'))
tok=train.fit_copy_tokenizer(src,off,dec,4096,32,5657,slice_toks=1024,max_mb=4.);model=SimpleNamespace(detokenize=tok.decode)
ref,fast=train._ReferenceTagger(tok),train.ToolArgsTokenTagger(tok)
assert fast.enabled and ref.enabled


def compare(text):
    ids=tok.encode(text);assert tok.decode(ids)==text
    arr=np.asarray(ids,np.uint16);a,b=[tag.tag_session_slice(arr,0,len(arr)) for tag in (ref,fast)];assert np.array_equal(a,b)
    arg=(b==6)|(b==7);offsets=appl.decode_offsets(model,ids,text)
    if offsets is None:return dict(tokens=len(ids),offset_failure=1)
    asp=score.assistant_spans(text);tc=score.tool_call_spans(text,asp);ag=score.tool_args_spans(text,tc)
    mask=np.ones(len(arr),bool)
    for spans in (asp,tc,ag):mask &=score.model_output_mask(text,offsets,spans)
    counts=dict(tp=int((arg&mask).sum()),tn=int((~arg&~mask).sum()),train_only=int((arg&~mask).sum()),judge_only=int((mask&~arg).sum()))
    assert sum(counts.values())==len(arr)
    return dict(tokens=len(ids),offset_failure=0,arg_bytes=score.span_bytes(text,ag),judge_spans=len(ag),**counts)


rows=[]
for idx in np.linspace(0,len(off)-1,min(16,len(off)),dtype=np.int64):
    lo,hi=off[idx];text,_,_=dec.decode_body(src,int(lo),int(hi));rows.append(compare(text))
forms={};pre='<|start_header_id|>assistant<|end_header_id|>\n';post='<|eot_id|>'
for name,call in [('canonical','<tool_call>\n{"name": "write", "arguments": {"v": "🐈"}}\n</tool_call>'),('compact','<tool_call>{"name":"write","arguments":{"v":"🐈"}}</tool_call>'),('array','<tool_call>\n{"name": "write", "arguments": [1, 2]}\n</tool_call>')]:forms[name]=compare(pre+call+post)
assert forms['canonical']['tp']>0 and not (forms['canonical']['train_only'] or forms['canonical']['judge_only'])
assert forms['compact']['train_only']>0 and not forms['compact']['tp'] and forms['array']['judge_only']>0
keys=['tokens','offset_failure','tp','tn','train_only','judge_only','judge_spans','arg_bytes']; totals={k:sum(r.get(k,0) for r in rows) for k in keys};print(json.dumps(dict(sessions=rows,totals=totals,docs_mismatched=sum(bool(r.get('train_only') or r.get('judge_only')) for r in rows),constructed=forms),indent=2))
