"""Account for live CPU tensors across the packed trainer's pre-loader setup."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from check_init import M,candidate,fingerprint,train


def run(arm,init,path):
    torch.manual_seed(54)
    mark=torch.profiler.record_function
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],profile_memory=True) as prof:
        with mark('s_model'): model=M.Inkling2Mini(M.CONFIG).to('cpu')
        with mark('s_init'): init(model,54)
        with mark('s_opt'): opt=train.MuonH(model)
        with mark('s_workspace'):
            head=torch.zeros_like(model.lm_head.weight);mask=torch.ones(1,32768);mask[:,-1]=0;mask=mask.flatten()
    prof.export_chrome_trace(str(path)); events=json.loads(path.read_text())['traceEvents']
    memory=sorted((e for e in events if e.get('name')=='[memory]' and e['args']['Device Type']==0),key=lambda e:e['ts'])
    live=peak=0; phases={}; count=0
    for name in ('s_model','s_init','s_opt','s_workspace'):
        block,=(e for e in events if e.get('name')==name); start=block['ts']; stop=start+block['dur']; local=live
        for e in memory:
            if start<=e['ts']<=stop:
                live+=e['args']['Bytes'];assert live>=0;local=max(local,live);count+=1
        phases[name]=dict(peak=local,end=live);peak=max(peak,local)
    assert count==len(memory)
    state=opt.state_dict();assert state['t']==0 and state['adam']['state']=={}
    h=hashlib.sha256();h.update(json.dumps(state['adam']['param_groups'],sort_keys=True).encode())
    aux=[*state['buf'],state['h_mu'],state['h_nu'],head,mask]
    for t in aux:h.update(t.numpy())
    accounted=sum(t.numel()*t.element_size() for t in [*model.parameters(),*aux]);assert accounted==live
    return dict(arm=arm,peak=peak,retained=live,phases=phases,model=fingerprint(model),optimizer_workspace=h.hexdigest())


def main(out):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);reuse=candidate(True); rows=[]
    with tempfile.TemporaryDirectory() as td:
        for arm in 'ABBA':
            row=run(arm,M.Inkling2Mini.init_weights if arm=='A' else reuse,Path(td)/'trace.json');rows.append(row);print(row,flush=True)
    assert rows[0]==rows[3] and rows[1]==rows[2]
    for k in ('retained','model','optimizer_workspace'):assert rows[0][k]==rows[1][k]
    with out.open('x') as f:json.dump(dict(torch=str(torch.__version__),rows=rows),f,indent=1)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('requires assertions')
    main(Path(sys.argv[1]))
