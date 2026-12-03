"""Specialize the NQ backward row guard only for complete four-row CTAs at the two target depths."""
import hashlib
import importlib.util
from pathlib import Path
import sys


def build(tmp):
    data=(Path(__file__).resolve().parent/'job/inkling_attnres_v2.py').read_bytes();assert hashlib.sha256(data).hexdigest()=='6a6bcab226c6107f6949c8ecde842fc1c338600e24dcca3de0d629750dc65efa'
    s=data.decode();i=s.index('    def _ar_nq_bwd_kernel(');j=s.index('# ----------------------------------------------------------------------------- Autograd Functions',i);kernel=s[i:j];assert kernel.count('if row < N:')==kernel.count('ROWS_PER_CTA: tl.constexpr,')==1
    kernel=kernel.replace('ROWS_PER_CTA: tl.constexpr,','ROWS_PER_CTA: tl.constexpr, FULL_ROWS: tl.constexpr,').replace('if row < N:','if FULL_ROWS or row < N:');s=s[:i]+kernel+s[j:];i=s.index('            _ar_nq_bwd_kernel[');j=s.index('            if BATCH_STATE_SUM',i);call=s[i:j];assert call.count('ROWS_PER_CTA=rows,')==1
    s=s[:i]+call.replace('ROWS_PER_CTA=rows,','ROWS_PER_CTA=rows, FULL_ROWS=(rows==4 and nq==3 and nb in (1,3) and length%rows==0),')+s[j:]
    p=tmp/'ar_full_rows.py';p.write_text(s);spec=importlib.util.spec_from_file_location('ar_full_rows',p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m
