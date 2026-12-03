"""Research-only paired last query/norm-weight reduction on the staged v2 backward."""
import hashlib
import importlib.util
from pathlib import Path
import sys


def build(tmp):
    data=(Path(__file__).resolve().parent/'job/inkling_attnres_v2.py').read_bytes();assert hashlib.sha256(data).hexdigest()=='6a6bcab226c6107f6949c8ecde842fc1c338600e24dcca3de0d629750dc65efa';s=data.decode();i=s.index('        dq_part = torch.empty((nq, num_r, D)');j=s.index('        dp_part,',i)
    guard='fuse_ln and nq==3 and nb in (1,3) and q_c.dtype==w_c.dtype==torch.float32';s=s[:i]+f'        paired={guard}\n        if paired:\n            parts=torch.empty((2,nq,num_r,D),device=p_c.device,dtype=torch.float32)\n            dq_part,dw_part=parts.unbind(0)\n        else:\n'+''.join('    '+line for line in s[i:j].splitlines(True))+s[j:];i=s.index('        dq = dq_part.sum(dim=1)');j=s.index('        return (dp,',i);s=s[:i]+'        if paired:\n            dq,dw=parts.sum(dim=2).unbind(0)\n        else:\n'+''.join('    '+line for line in s[i:j].splitlines(True))+s[j:]
    p=tmp/'ar_pair_qw.py';p.write_text(s);spec=importlib.util.spec_from_file_location('ar_pair_qw',p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m
