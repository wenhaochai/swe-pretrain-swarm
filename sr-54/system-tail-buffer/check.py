import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'system-role-worker'))
import bench
from tail_buffer import row_encoder


def main():
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    candidate = bench.T
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)/'reference_train.py'
        p.write_bytes(subprocess.check_output(['git','-C',str(here),'show','985e99e5:sr-54/system-role-worker/recipe/train.py']))
        spec = importlib.util.spec_from_file_location('reference_train',p)
        base = importlib.util.module_from_spec(spec); sys.modules[spec.name]=base; spec.loader.exec_module(base)
        toks,offs = base.load_source_tokens('/data/train')
        ids = np.linspace(0,len(offs)-1,384,dtype=np.int64)
        dec = base.SourceDecoder('/data/tokenizer/tokenizer.json')
        hold=set(map(int,np.random.default_rng((0,9911)).choice(len(offs),size=min(128,len(offs)//8),replace=False)))
        codec=base.fit_copy_tokenizer(toks,offs,dec,32768,2800,0,exclude_src_set=hold,slice_toks=4096,max_mb=48,tc_frac=.1)
        assert codec.system_bodies and codec.vocab_size==32768 and callable(codec._enc.encode_to_numpy)
        tag=base.ToolArgsTokenTagger(codec); row=row_encoder(codec)
        body=next(iter(codec.system_bodies)); known=base.M.SYSTEM_HEADER+body+'<|eot_id|>'
        probes=['', '\x00π🙂', '\ud800', '<tool_call>', known, '<|begin_of_text|>'+known+'x', known+'\ud800',base.M.SYSTEM_HEADER+'unseen\n<|eot_id|>']
        assert codec._split_system(known)[0] and not codec._split_system(probes[-1])[0]
        for s in probes:
            for hb,he in ((0,0),(1,0),(0,1),(1,1)):
                assert row(s,hb,he).tolist()==([codec.bos_id]*hb+codec.encode(s)+[codec.eos_id]*he)
        hits=0
        for lo,hi in offs[ids[::8]]:
            s,hb,he=dec.decode_body(toks,int(lo),int(hi)); hits+=bool(codec._split_system(s)[0]); assert row(s,hb,he).tolist()==[codec.bos_id]*int(hb)+codec.encode(s)+[codec.eos_id]*int(he)
        assert hits; print(json.dumps(dict(real_macro_docs=hits,checked=48)),flush=True)
        ref=None
        for pair in range(4):
            for arm in (pair%2,1-pair%2):
                bench.T=(base,candidate)[arm]
                r,names=bench.phase(toks,offs,dec,codec,tag,ids); key=(r['hashes'],r['tokens'],names)
                if ref is None: ref=key
                assert key==ref
                print(json.dumps(dict(pair=pair,arm=arm,**r)),flush=True)


if __name__=='__main__': main()
