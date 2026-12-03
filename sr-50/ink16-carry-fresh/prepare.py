"""python -I prepare.py PINNED_4ed22ecf_WORKTREE EMPTY_OR_REUSABLE_LOCAL_RUNTIME"""
import os,sys,fcntl,hashlib,json,subprocess,zlib
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','RAYON_NUM_THREADS'): os.environ[k]='1'
os.environ.update(CUDA_VISIBLE_DEVICES='',TOKENIZERS_PARALLELISM='false');sys.dont_write_bytecode=True
import numpy as np
lock=open('/tmp/sr50-prefix-loss-control.lock','a');fcntl.flock(lock,fcntl.LOCK_EX)
P,U=map(lambda p:Path(p).resolve(),sys.argv[1:]); here=Path(__file__).resolve().parent
pin='4ed22ecf1e50dcec5b4d701b61402ac6794ae092'; folder=P/'sr-50/inkling12-gains-ctx384'
assert subprocess.check_output(['git','-C',str(P),'rev-parse','HEAD'],text=True).strip()==pin
subprocess.run(['git','-C',str(P),'diff','--exit-code',pin,'--',str(folder),str(P/'sr-69/exp08-inkling-noloop-60m')],check=True)
sys.path.insert(0,str(folder));import study as S
H=lambda b:hashlib.sha256(b).hexdigest(); orig=S.sessions; streams=[]; seen=set(); counts=[]; toks=[]
def sessions():
    n=len(streams);counts.append(0)
    def it():
        for obj in orig():
            counts[n]+=1;seen.add(S.repo(obj));yield obj
    g=it();streams.append(g);return g
origpool=S.original_pool
def pool(it):
    t,f,s=origpool(it);toks.append(t);return t,f,s
S.sessions=sessions;S.original_pool=pool
S.prep(U)
old=json.loads((U/'panel.json').read_text());assert old==json.loads((folder/'panel.json').read_text())
assert H((U/'windows.npz').read_bytes())=='32ee7605aa3fa8f2e7a4487905556b57838ace8867ae251d331f0ebbc0e47304'
used=set(old['tokenizer_fit_repos']).union(*(s['repo_ids'] for s in old['sets'].values()));assert used<=seen
ban=seen.copy()|used|{'unknown'}; n0=list(counts); t=toks[0]; rows=[[],[]];panels=[set(),set()];cap={};log=[]
for obj in streams[0]:
    k=S.repo(obj);i=zlib.crc32(k.encode())%2
    if not obj.get('resolved') or k in ban or len(rows[i])==24 or cap.get(k,0)==2:continue
    for arr,_,pos,nb,repo,sid,a,b,start in S.records(t,obj,min(2-cap.get(k,0),24-len(rows[i]))):
        assert repo==k and pos.min()>=193 and nb==len(obj['text'][a:b].encode('utf-8'));m=np.zeros(192,bool);m[pos-192]=True;x=np.r_[arr[:1],arr[-191:]];assert np.array_equal(x[m],arr[pos])
        rows[i].append((x,m,nb));panels[i].add(k);cap[k]=cap.get(k,0)+1
        log.append(dict(panel='CD'[i],row=len(rows[i])-1,repo=k,session=sid,line=counts[0],span=[a,b],start384=start,arg_bytes=nb,arg_tokens=len(pos),window_sha=H(x.astype('<i8').tobytes()+m.tobytes())))
    if min(map(len,rows))==24:break
assert list(map(len,rows))==[24,24] and not (panels[0]&panels[1] or (panels[0]|panels[1])&ban)
data={}
for tag,rs in zip('CD',rows):
    x,m,b=zip(*rs);data[tag]=np.stack(x);data[tag+'mask']=np.stack(m);data[tag+'bytes']=np.array(b)
np.savez(U/'held.npz',**data)
audit=dict(selector_commit=pin,cache_sha=H((U/'windows.npz').read_bytes()),old_panel_sha=H((folder/'panel.json').read_bytes()),replay_session_counts=n0,end_line=counts[0],prior_used=sorted(used),excluded=sorted(ban),fresh_repo_ids=dict(zip('CD',map(sorted,panels))),tokenizer_table_sha=H(b''.join(len(b).to_bytes(4,'little')+b for b in t.pb)),held_sha=H((U/'held.npz').read_bytes()),rows=log)
(here/'split.json').write_text(json.dumps(audit,indent=2)+'\n')
