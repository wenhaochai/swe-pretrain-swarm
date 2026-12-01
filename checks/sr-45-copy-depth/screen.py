"""Measure captures and displacements on the aligned TRAIN context fixture."""
from importlib.util import spec_from_file_location, module_from_spec
import argparse
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sr-45-copy-six'))
from context import classify, SourceDecoder, fit_copy_tokenizer, old, score
spec = spec_from_file_location('deeper', HERE.parents[1]/'sr-45/copy-depth/rendercopy.py')
new = module_from_spec(spec); spec.loader.exec_module(new)


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--report',required=True,type=Path); a=ap.parse_args()
    src=Path('/data'); off=np.load(src/'train/offsets.npy'); t=np.memmap(src/'train/tokens.bin',dtype=np.uint32,mode='r'); dec=SourceDecoder(str(src/'tokenizer/tokenizer.json'))
    lengths=off[:,1]-off[:,0]; docs=np.random.default_rng(379).choice(np.flatnonzero((lengths>=2048)&(lengths<=8192)),64,replace=False)
    tok=fit_copy_tokenizer(t,off,dec,target_vocab=8192,fit_docs=64,seed=379,exclude_src_set=set(docs),slice_toks=2048)
    mats={cap:np.zeros((5,5),dtype=int) for cap in (4096,32768)}; signs={cap:[0,0,0] for cap in mats}
    for i in docs:
        txt=dec.decode_body(t,*map(int,off[i]))[0]; ids=tok.encode(txt); assert tok.decode(ids)==txt
        spans=score.tool_args_spans(txt,score.tool_call_spans(txt,score.assistant_spans(txt))); mask=score.model_output_mask(txt,np.asarray(tok.token_offsets(txt)),spans)
        for cap,mat in mats.items():
            x,y=[classify(ids,mask,tok,cap,r)[0] for r in (old,new)]
            assert np.array_equal(x>=2,y>=2); np.add.at(mat,(x,y),1)
            signs[cap][1+int(np.sign((y>=3).sum()-(x>=3).sum()))]+=1
    ref=json.loads((HERE.parent/'sr-45-copy-six/context.json').read_text()); result={}
    for cap,mat in mats.items():
        assert mat.sum(axis=1).tolist()==ref['counts'][str(cap)]
        result[cap]=dict(control_depth=5,treatment_depth=10,old_hits=int(mat[3:].sum()),new_hits=int(mat[:,3:].sum()),gains=int(mat[:3,3:].sum()),losses=int(mat[3:,:3].sum()),doc_loss_tie_gain=signs[cap],old_rows_new_columns=mat.tolist(),labels=ref['labels'])
    with a.report.open('x') as f: json.dump(result,f,indent=2); f.write('\n')
    print(result)


if __name__=='__main__': main()
