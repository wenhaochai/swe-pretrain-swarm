"""Warm token_bits wall benchmark; train-only inputs, no dev BPB."""
import argparse,hashlib,importlib.util,itertools,json,os,sys,time,traceback
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
sys.path.append('/task');from nanotb.bpb import plan,token_bits
here=Path(__file__).resolve().parent

def load(name,path,sha):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:raise ValueError(f'unexpected source: {path}')
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def agreed(device,fn):
    failed=torch.zeros((),dtype=torch.int32,device=device);value=None
    try:value=fn()
    except Exception:
        failed.fill_(1)
        try:traceback.print_exc()
        except Exception:pass
    dist.all_reduce(failed,op=dist.ReduceOp.MAX)
    if failed.item():raise RuntimeError('scoring comparison failed on one or more ranks')
    return value

def setup(device,rank,a):
    if not a.cpu and (dist.get_world_size()!=8 or torch.cuda.get_device_capability(device)!=(9,0)):raise ValueError('requires eight SM90 ranks')
    m=load('owner',Path('/opt/start/arch/inkling_2_mini/model.py'),'e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf');arms=[load('fused',here.parents[1]/'sr-71/d-inkling-attnres/inkling_attnres.py','37a465da6c0bc1cdfc3ebc5b0ac5db6ce343df0f9f9253501e9ad52aaf49014a'),load('nostats',here.parent/'inkling-attnres-score/inkling_attnres.py','01bc3b089dc400939981ee278870ee03d8aff060c123b8bd186f601af46c5c10')];w=16 if a.cpu else 32768
    c=dict(m.CONFIG);torch.manual_seed(5385)
    if a.cpu:c.update(hidden=32,inter=64,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=16,checkpoint_loop=False)
    net=m.Inkling2Mini(c).to(device);net.init_weights(5385)
    # Nonuniform depth probabilities: these queries are all zero at the owner's initialization.
    with torch.no_grad():
        for name,param in net.named_parameters():
            if name.endswith(('attn_res_query','mlp_res_query','final_input_query')):param.normal_(0,0.25)
    scorer=m._M(net,None,device,w).eval();tok=np.memmap('/data/train/tokens.bin',dtype=np.uint32,mode='r');n=w+w//4+1;off=int(np.random.default_rng(5385+rank).integers(len(tok)-n+1));ids=tok[off:off+n].astype(np.int64);windows=plan(n,w,None,int(ids[0]));assert len(windows)==2
    def run(i):
        m._BLOCK_AR=arms[i].block_attn_res
        return token_bits(scorer,ids,device,max_window=w)
    return run,n,[hi-lo for lo,hi,_,_ in windows]

def main():
    p=argparse.ArgumentParser();p.add_argument('--cpu',action='store_true');a=p.parse_args();torch.set_num_threads(1);device=torch.device('cpu' if a.cpu else 'cuda:'+os.environ['LOCAL_RANK']);rank=int(os.environ['RANK'])
    if a.cpu:assert os.environ.get('TRITON_INTERPRET')=='1'
    else:torch.cuda.set_device(device)
    dist.init_process_group('gloo' if a.cpu else 'nccl')
    try:
        run,n,windows=agreed(device,lambda:setup(device,rank,a));ref=agreed(device,lambda:run(0));times=torch.zeros((6,3),dtype=torch.float64,device=device)
        def trial(i):
            if not a.cpu:torch.cuda.synchronize(device)
            t=time.perf_counter();bits=run(i)
            if not a.cpu:torch.cuda.synchronize(device)
            dt=time.perf_counter()-t
            if not (dt>0 and np.isnan(bits[0]) and np.isfinite(bits[1:]).all() and np.array_equal(ref,bits,equal_nan=True)):raise ValueError('token bits or NaN mask mismatch')
            return dt
        agreed(device,lambda:trial(1))
        for row,order in enumerate(itertools.permutations(range(3))):
            for label in order:
                dist.barrier();times[row,label]=agreed(device,lambda:trial(int(label==2)))
        dist.all_reduce(times,op=dist.ReduceOp.MAX)
        def report():
            if rank==0:
                wall=times.cpu();print(json.dumps(dict(ranks=dist.get_world_size(),tokens_per_rank=n,windows=windows,max_rank_seconds=wall.tolist(),summed_B_over_A=float(wall[:,2].sum()/wall[:,0].sum()),summed_A2_over_A=float(wall[:,1].sum()/wall[:,0].sum()))),flush=True)
        agreed(device,report)
    finally:dist.destroy_process_group()
if __name__=='__main__':main()
