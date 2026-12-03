"""Research only: omit unused StageLoader position/keep slots and H2Ds while keeping batch_tuple shape."""
import ast
import hashlib
import importlib.util
from pathlib import Path
import sys


def doc_cu_np(ids_2d, eos_id):
    import numpy as np
    b,t=ids_2d.shape;n=b*t
    if n==0:return np.zeros(1,dtype=np.int32)
    starts=np.zeros((b,t),dtype=bool);starts[:,0]=True
    if t>1:starts[:,1:]=ids_2d[:,:-1]==int(eos_id)
    pos=np.flatnonzero(starts.reshape(-1));cu=np.empty(len(pos)+1,dtype=np.int32)
    cu[:-1]=pos;cu[-1]=n;return cu


def build(tmp):
    data=Path('/opt/start/data_ref/train.py').read_bytes();assert hashlib.sha256(data).hexdigest()=='468cad8f85f04e5fd7aa5982c8df2695d2ca933d5b627c564c69afe6383a7b95';s=data.decode();tree=ast.parse(s)
    step_fn,=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='run_step']
    for name in ('pos_ids','doc_keep'):
        hits=[n for n in ast.walk(step_fn) if isinstance(n,ast.Name) and n.id==name]
        assert len(hits)==1 and isinstance(hits[0].ctx,ast.Store),(name,hits)
    assert s.count('"pos":')==1 and s.count('"dk":')==1 and s.count('["pos"]')==3 and s.count('["dk"]')==3
    reps=(
        ('                "pos": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),\n                "dk": torch.empty(self.N_loc, dtype=torch.bool, pin_memory=self._pin),\n',''),
        ('                cu_np, mx, pos_np, dk_np = M.doc_boundaries_and_pos_np(ids_2d, eos_id=self.eos_id)\n','                cu_np = doc_cu_np(ids_2d, self.eos_id)\n                mx = 0\n'),
        ('                sl["pos"].numpy()[:] = pos_np\n                sl["dk"].numpy()[:] = dk_np\n',''),
        ('                sl["pos"].to(device, non_blocking=True),\n                sl["dk"].to(device, non_blocking=True),\n','                None,\n                None,\n'),
        ('            sl["pos"].clone(),\n            sl["dk"].clone(),\n','            None,\n            None,\n'),
    )
    for old,new in reps:
        assert s.count(old)==1,old;s=s.replace(old,new)
    helper='def doc_cu_np(ids_2d, eos_id: int):\n    B, T = ids_2d.shape\n    N = B * T\n    if N == 0:\n        return np.zeros(1, dtype=np.int32)\n    starts = np.zeros((B, T), dtype=bool)\n    starts[:, 0] = True\n    if T > 1:\n        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)\n    pos_starts = np.flatnonzero(starts.reshape(-1))\n    cu = np.empty(len(pos_starts) + 1, dtype=np.int32)\n    cu[:-1] = pos_starts\n    cu[-1] = N\n    return cu\n\n\nclass StageLoader:'
    assert s.count('class StageLoader:')==1;s=s.replace('class StageLoader:',helper);ast.parse(s)
    p=tmp/'train_trim_loader.py';p.write_text(s);spec=importlib.util.spec_from_file_location('train_trim_loader',p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m
