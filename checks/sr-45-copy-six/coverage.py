"""Measure target retention in the longer 4096-token audit fixture (no fitted bonus here)."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sr-45-field-recency'))
from audit import SourceDecoder, bpb, fit_copy_tokenizer, old, score


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',required=True,type=Path);a=p.parse_args()
    src=Path('/data');off=np.load(src/'train/offsets.npy');t=np.memmap(src/'train/tokens.bin',dtype=np.uint32,mode='r');dec=SourceDecoder(str(src/'tokenizer/tokenizer.json'))
    lengths=off[:,1]-off[:,0];docs=np.random.default_rng(379).choice(np.flatnonzero((lengths>=2048)&(lengths<=8192)),64,replace=False);tok=fit_copy_tokenizer(t,off,dec,target_vocab=8192,fit_docs=64,seed=379,exclude_src_set=set(docs),slice_toks=2048);tot=Counter()
    for i in docs:
        txt=dec.decode_body(t,*map(int,off[i]))[0];ids=tok.encode(txt);sp=score.tool_args_spans(txt,score.tool_call_spans(txt,score.assistant_spans(txt)));mask=score.model_output_mask(txt,np.asarray(tok.token_offsets(txt)),sp);tot['targets']+=int(mask.sum())
        for lo,hi,start,pre in bpb.plan(len(ids),4095,tok.bos_id,ids[0]):
            x=([tok.bos_id] if pre else [])+ids[lo:hi];q,c,f=old.candidates(x,tok); j=q+lo+1-int(pre);sel=(j>=start)&(j<hi);sel[sel]&=mask[j[sel]]; target=np.asarray(ids)[j[sel],None];valid=f[sel,:,0]!=0;hit=(target==c[sel])&valid
            tot['candidate_queries']+=int(sel.sum());tot['pruned_rows']+=int(valid[:,6:].any(1).sum());tot['full_hits']+=int(hit.any(1).sum());tot['lost_hits']+=int((hit.any(1)&~hit[:,:6].any(1)).sum())
    assert tot['targets']==55044 and tot['candidate_queries']==50035
    with a.report.open('x') as f:json.dump(dict(tot),f,indent=2);f.write('\n')
    print(dict(tot))


if __name__=='__main__':main()
