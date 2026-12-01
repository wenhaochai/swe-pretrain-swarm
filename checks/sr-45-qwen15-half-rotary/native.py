"""Local-only preflight: python -IB native.py /path/to/code /new/empty/output (not packed)."""
import gzip, json, os, subprocess, sys
from pathlib import Path
import numpy as np
import torch
sys.path.append('/task')
from nanotb import score


def main():
    code=Path(sys.argv[1]).resolve()
    out=Path(sys.argv[2]).resolve(); out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): raise ValueError('use a fresh directory')
    src=Path('/data/train'); data=out/'input'; tr=data/'train'; tr.mkdir(parents=True)
    (data/'tokenizer').symlink_to('/data/tokenizer',target_is_directory=True)
    offsets=np.load(src/'offsets.npy')[:16]; np.save(tr/'offsets.npy',offsets)
    np.memmap(src/'tokens.bin',dtype='uint32',mode='r')[:offsets[-1,1]].tofile(tr/'tokens.bin')
    with gzip.open(src/'sessions.jsonl.gz','rt') as f:
        for _ in range(len(offsets)): next(f)
        row=json.loads(next(f)); held=out/'held-train.jsonl'; held.write_text(json.dumps({k:row[k] for k in ('id','text')})+'\n')
    ck=out/'ckpt'; env=dict(os.environ,CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    subprocess.run([sys.executable,'-IB',str(code/'train.py'),'--smoke','--steps','64','--seed','0',
                    '--data',str(data),'--out',str(ck)],env=env,check=True)
    torch.set_num_threads(1); device=torch.device('cpu'); model=score.load_model(str(code),str(ck),device)
    ids=torch.tensor(model.tokenize(row['text'])); x=ids[:128][None]; y=model.logits(x)
    model.logits(ids[-110:][None]); assert torch.isfinite(y).all() and torch.equal(y,model.logits(x))
    r=score.worker(str(code),str(ck),str(held),0,1,str(out/'score.json'),device=device)
    assert r['causal']['ok'] and not r['roundtrip_failures'] and not r['offset_failures'] and r['bytes_args']>0
    print('held-train argument BPB:',r['bits_args']/r['bytes_args'])


if __name__=='__main__': main()
