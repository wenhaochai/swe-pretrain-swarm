"""Launch exactly eight local CPU ranks and verify private checkpoint reload."""
import importlib.util,json,os,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent

def run(out,data):
    (out/'fit').mkdir();env=dict(os.environ,GLOO_SOCKET_IFNAME='lo',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',CUDA_VISIBLE_DEVICES='',NANOTB_TRAIN_SECONDS='900',PYTHONDONTWRITEBYTECODE='1',PYTHONSAFEPATH='1');cmd=[sys.executable,'-IB','-m','torch.distributed.run','--nnodes=1','--nproc-per-node=8','--rdzv-backend=static','--master-addr=127.0.0.1','--master-port=29573','--max-restarts=0','--no-python',sys.executable,'-IB',str(here/'rank.py'),str(out),str(data)]
    with (out/'run.log').open('x') as f:subprocess.run(cmd,env=env,check=True,stdout=f,stderr=subprocess.STDOUT,timeout=1800)
    rs=[json.loads((out/f'rank{i}.json').read_bytes()) for i in range(8)];assert all(r['rank']==i and r['destroyed'] and r['changed']>0 for i,r in enumerate(rs));dst=out/'fit';s=json.loads((dst/'config.json').read_bytes())['train_summary'];assert s['steps']==3 and s['total_tokens']==6144
    import torch
    torch.set_num_threads(1);src=out/'recipe';sys.path[:0]=[str(src),'/task'];sp=importlib.util.spec_from_file_location('private_pack_smoke',src/'model.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);net=m.load(str(dst),'cpu').eval();text='tête 🦋 工具';ids=net.tokenize(text);assert net.detokenize(ids)==text;x=torch.tensor([ids]);y=net.logits(x);assert torch.isfinite(y).all() and torch.equal(y,net.logits(x));k=len(ids)//2;torch.testing.assert_close(net.logits(x[:,:k]),y[:,:k],rtol=1e-4,atol=1e-4);r=dict(steps=s['steps'],tokens=s['total_tokens'],ranks=rs,private_reload=True,archive=json.loads((out/'manifest.json').read_bytes())['archive']);(out/'result.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
if __name__=='__main__':run(*(Path(v).resolve() for v in sys.argv[1:]))
