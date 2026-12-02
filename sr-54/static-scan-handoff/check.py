"""Sequential logical ranks, real fitted train data and three native stage geometries."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

HERE=Path(__file__).resolve().parent


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def recipes():
    out=[]
    for path,ref in [('sr-53/macro-static-trunk/recipe','b16c18d1'),('sr-54/static-scan-replay/recipe','e0dcf480')]:
        p=HERE.parents[1]/path
        for f in p.glob('*.py'):
            assert f.read_bytes()==subprocess.check_output(['git','-C',str(HERE),'show',ref+':'+path+'/'+f.name])
        sys.path.insert(0,str(p)); sys.modules['model']=module('model',p/'model.py'); out.append(module('trainer'+str(len(out)),p/'train.py'))
    assert out[0].M is not out[1].M and out[0].M.doc_boundaries_and_pos_np is not out[1].M.doc_boundaries_and_pos_np
    return out


def replay(m,assets,rank):
    toks,cats,offs,hashes,shards,bos,eos=assets
    keep=[.91]; cache={}; cursor=(0,0.); rows=[]; batches=[]; counts=[]
    class Mask:
        def sample_mask(self,epoch):return np.random.default_rng((5443,epoch)).random(len(offs))<keep[0]
    def pack(t,ep):return m.pack_epoch_sharded_bins(offs,t,shards,4,Mask(),hashes,True,128,ep,[2048,-1]*6)
    for stage,(t,b) in enumerate([(16384,16),(32768,8),(32768,16)]):
        if stage==1: keep[0]=.73; cache.clear()
        ld=m.StageLoader(toks,cats,t,b,rank,8,5443,bos,eos,64,cache,pack,start_ep=cursor[0],start_frac=cursor[1],autostart=False)
        total=ld.n_ep_steps; start=ld.ep_step; take=total-start+1
        nbin=len(ld.bins); padded=len(ld._perm)-nbin; assert padded>=0
        try:
            ld.start(); valid=0
            for _ in range(take):
                batch=ld.next(torch.device('cpu')); assert len(batch)==8; digest=hashlib.sha256()
                for item in batch:
                    if torch.is_tensor(item):
                        arr=item.numpy(); digest.update(repr((arr.dtype.str,arr.shape)).encode()); digest.update(memoryview(arr).cast('B'))
                    else: digest.update(int(item).to_bytes(8,'little'))
                valid+=int(batch[-1].sum()); batches.append(digest.digest())
            new=ld.cursor_state(take); assert new[0]>cursor[0]
            rows.append([stage+1,nbin,padded,total,start,take,*new]); counts.append(valid); cursor=new
        finally: ld.stop()
    return batches,rows,counts


def main(tmp):
    torch.set_num_threads(1); mods=recipes(); m=mods[0]; src,off=m.load_source_tokens('/data/train')
    decoder=m.SourceDecoder('/data/tokenizer/tokenizer.json'); tok=m.fit_copy_tokenizer(src,off,decoder,4096,32,5443,slice_toks=1024,max_mb=4)
    idx=np.linspace(0,len(off)-1,96,dtype=np.int64); m._FUSED_SETUP_CTX=(src,off,decoder,tok,m.ToolArgsTokenTagger(tok),idx,str(tmp))
    _,lens,ph,sh,_=m._fused_worker_pass1((0,0,len(idx))); m._FUSED_SETUP_CTX=None
    ends=lens.cumsum(); offs=np.column_stack((ends-lens,ends)); shards=m.assign_shards_from_prompt_hashes(ph,4,5443)[0]
    toks=np.memmap(tmp/'tok_0.u16',np.uint16,'r'); cats=np.memmap(tmp/'cat_0.u8',np.uint8,'r'); assert len(toks)==len(cats)==int(ends[-1])
    assets=(toks,cats,offs,sh,shards,tok.bos_id,tok.eos_id); all_counts=[]; shared=None
    for rank in range(8):
        a,b=[replay(mod,assets,rank) for mod in mods]; assert a==b
        if shared is None: shared=a[1]
        assert shared==a[1]; all_counts.append(a[2])
    assert sum(s[2] for s in shared)>0 and sum(map(sum,all_counts))>0
    print(json.dumps(dict(sessions=len(idx),positions=len(toks),stages=shared,valid_labels_by_rank=all_counts,matched_batches=8*sum(s[5] for s in shared))),flush=True)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp: main(Path(tmp))
