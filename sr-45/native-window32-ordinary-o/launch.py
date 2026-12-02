"""One-shot launch after verifying prior terminal result, exact reviewed payload and no prior receipt."""
import argparse,hashlib,json,os,subprocess,tarfile
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('receipt',type=Path);p.add_argument('sha256');p.add_argument('payload_commit');a=p.parse_args()
here=Path(__file__).resolve().parent; ctl='/.pumpkin/bin/sandboxctl'
prior=json.loads(subprocess.check_output([ctl,'status','9'],text=True));assert prior['job']==9 and prior['state']=='completed' and isinstance(prior.get('returned'),dict),prior.get('state')
assert hashlib.sha256(a.archive.read_bytes()).hexdigest()==a.sha256
names={'count_init.py','cuda_kernels.py','fast_prep.py','model.py','optim_zero1.py','ordered_mix.py','train.py'}
with tarfile.open(a.archive,'r:gz') as tf:
    assert len(tf.getmembers())==7 and set(tf.getnames())==names
    for m in tf.getmembers():
        assert m.isfile();blob=subprocess.check_output(['git','-C',str(here),'show',f'{a.payload_commit}:sr-45/native-window32-ordinary-o/recipe/{m.name}']);assert tf.extractfile(m).read()==blob
# Keep the claim even on error/ambiguous scheduler response; never retry blindly.
with a.receipt.open('x') as f:
    base=dict(branch='sr-45/native-window32-ordinary-o@'+a.payload_commit,submission_sha256=a.sha256)
    f.write(json.dumps(dict(base,state='claim_before_call'))+'\n');f.flush();os.fsync(f.fileno())
    cp=subprocess.run([ctl,'call','train',str(a.archive)],capture_output=True,text=True)
    if cp.returncode:raise RuntimeError((cp.returncode,cp.stdout,cp.stderr))
    r=json.loads(cp.stdout);assert r.get('kind')=='call' and isinstance(r.get('job'),int),r
    f.seek(0);f.truncate();json.dump(dict(base,**r),f);f.write('\n');f.flush();os.fsync(f.fileno());print(json.dumps(r))
