"""Check train-holdout reduction against individual scored positions on synthetic text."""
import argparse
import math
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
import torch.distributed as dist


def worker(rank, root, checkpoint, store):
    sys.path[:0]=[str(root),'/task'];import train as tr
    torch.set_num_threads(1);device=torch.device('cpu')
    dist.init_process_group('gloo',init_method='file://'+store,rank=rank,world_size=2)
    try:
        scorer=tr.M.load(str(checkpoint),device).eval();tok=scorer.tok;tag=tr.ToolArgsTokenTagger(tok)
        T=scorer.context;assert T==512 and tag.enabled
        docs=[];cats=[];offsets=[];total=0
        for repeat in (4,250,20):
            text='<|start_header_id|>assistant<|end_header_id|>\n<tool_call>\n{"name": "example", "arguments": {"text": "'+('café λ '*repeat)+'"}}\n</tool_call><|eot_id|>'
            ids=np.array([tok.bos_id,*tok.encode(text),tok.eos_id],dtype=np.int64)
            cat=tag.tag_session_slice(ids[:-1],0,len(ids));docs.append(ids);cats.append(cat);offsets.append((total,total+len(ids)));total+=len(ids)
        off=np.array(offsets);tokens=np.concatenate(docs);labels=np.concatenate(cats)
        assert len(docs[0])<T and len(docs[1])>T+T//2
        for indices in ([0],[0,1,2]):
            got=tr.eval_static_val_bpb(scorer.model,tok,tokens,labels,off,indices,2*T,device,rank,2,True)
            # Enumerate each target once; choose the earliest of the first two windows that covers it.
            nll=0.;nbytes=0;ntargets=0;windows=0
            for i in indices:
                doc=docs[i]; cache={}
                for pos in range(1,min(len(doc),T+T//2)):
                    if cats[i][pos] not in (6,7): continue
                    start=0 if pos<T else T//2
                    if start not in cache:
                        x=torch.tensor(doc[start:start+T]).view(1,-1);cache[start]=scorer.logits(x)[0].float().log_softmax(-1)
                    nll-=float(cache[start][pos-start-1,int(doc[pos])]);nbytes+=len(tok.pb[int(doc[pos])]);ntargets+=1
                windows+=len(cache)
            assert windows==(1 if len(indices)==1 else 4) and nbytes>0
            expected=nll/(math.log(2)*nbytes);assert math.isclose(got,expected,rel_tol=1e-5),(got,expected)
            if rank==0:print(f'docs={len(indices)} windows={windows} targets={ntargets} bytes={nbytes} abs_bpb_delta={abs(got-expected):.3g}',flush=True)
    finally: dist.destroy_process_group()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('checkpoint',type=Path);a=p.parse_args()
    with tempfile.TemporaryDirectory() as d:torch.multiprocessing.spawn(worker,args=(a.source.resolve(),a.checkpoint.resolve(),str(Path(d)/'store')),nprocs=2)
