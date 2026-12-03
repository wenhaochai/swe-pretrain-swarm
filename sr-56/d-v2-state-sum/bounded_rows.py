"""Research-only per-CTA loop bound for the shallow unfused NQ backward."""
import hashlib
import importlib.util
from pathlib import Path
import sys


def build(tmp):
    data=(Path(__file__).resolve().parent/'job/inkling_attnres_v2.py').read_bytes();assert hashlib.sha256(data).hexdigest()=='6a6bcab226c6107f6949c8ecde842fc1c338600e24dcca3de0d629750dc65efa'
    s=data.decode();i=s.index('    @triton.jit\n    def _ar_nq_bwd_kernel(');j=s.index('# ----------------------------------------------------------------------------- Autograd Functions',i);k=s[i:j].replace('def _ar_nq_bwd_kernel(','def _ar_nq_bounded_kernel(');a=k.index('        for r in range(ROWS_PER_CTA):');b=k.index('            if row < N:\n',a);c=k.index('        part_idx =',b);body=k[b:c].splitlines(True)[1:];assert all(not line.strip() or line.startswith('                ') for line in body)
    k=k[:a]+k[a:b].replace('for r in range(ROWS_PER_CTA):','r = 0\n        limit = tl.minimum(ROWS_PER_CTA, N-row0)\n        while r < limit:')+''.join(line[4:] if line.strip() else line for line in body)+'            r += 1\n\n'+k[c:];s=s[:j]+k+s[j:];old='            _ar_nq_bwd_kernel[(triton.cdiv(length, rows), nq)](';assert s.count(old)==1;s=s.replace(old,'            kernel = _ar_nq_bounded_kernel if rows==4 and nb==1 and nq==3 and not fuse_ln else _ar_nq_bwd_kernel\n'+old.replace('_ar_nq_bwd_kernel[','kernel['))
    p=tmp/'ar_bounded_rows.py';p.write_text(s);spec=importlib.util.spec_from_file_location('ar_bounded_rows',p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m
