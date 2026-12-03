"""One poll, never an unguarded retry: a busy refusal is not a train receipt."""
from pathlib import Path
import json,subprocess,sys
base=Path(__file__).resolve().parent;sys.path.insert(0,str(base))
from after_control import CTL,DIGESTS,next_action,run
from hour_readout import inspect

def status(j):
    p=subprocess.run([CTL,'status',str(j)],capture_output=True,text=True,timeout=60)
    s=json.loads(p.stdout);assert s.get('job')==j and s.get('kind')=='status';return s

def rows():
    with Path('/shared/nanotb/index.jsonl').open() as f:return [json.loads(l) for l in f if l.strip()]

def poll():
    state=base/'after-busy';old=json.loads((base/'state/dispatch.json').read_text());ref=json.loads(old['stdout']);assert old['returncode']==1 and ref['kind']=='refused' and 'not charged' in ref['message'] and old['digest']==DIGESTS['args8']
    r=state/'dispatch.json'
    if r.exists():
        data=json.loads(r.read_text());assert data.get('returncode')==0 and data['digest']==DIGESTS['args8'], 'Inspect ambiguous successor receipt; do not resubmit.'
        rec=json.loads(data['stdout']);assert rec['kind']=='call' and type(rec['job']) is int
        s=status(rec['job']);print(json.dumps(s),flush=True)
        if s.get('state')=='completed' and (s.get('returned') or {}).get('submission_sha256')==DIGESTS['args8']:
            print(inspect([x for x in rows() if (x.get('source') or {}).get('digest')=='sha256:'+DIGESTS['args8']], 'args8',rec['job']))
        return
    s=status(0);readings=rows() if s.get('state')=='completed' else [];action=next_action(s,readings,0);print('control',s.get('state'),action,flush=True)
    if readings:print(inspect([x for x in readings if (x.get('source') or {}).get('digest')=='sha256:'+DIGESTS['control']], 'control',0))
    if action=='launch':run(state,base/'control_receipt.json')
if __name__=='__main__':poll()
