"""Construct the candidate from the pinned v2 kernel without selecting a backend."""
import hashlib
import importlib.util
from pathlib import Path
import sys

import fused_copy


def integrated(tmp):
    source=Path('/opt/start/data_ref/inkling_attnres_v2.py').read_bytes()
    assert hashlib.sha256(source).hexdigest()=='ee6c0c45801e07b1ca6df878ad72e8f4d16815fa8465684938cd48d340ca1533'
    s=source.decode();start=s.index('            for src, dst in zip(scratch.unbind(0), outputs):');end=s.index('        dp, *dbs = outputs',start);old=s[start:end]
    new='            if nq == 3 and nb in (1,3):\n                direct_store(scratch,[dst[start:start+length] for dst in outputs],length)\n            else:\n'+''.join('    '+line for line in old.splitlines(keepends=True))
    p=tmp/'ar_direct.py';p.write_text(s[:start]+new+s[end:]);spec=importlib.util.spec_from_file_location('ar_direct',p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);m.direct_store=fused_copy.run;return m
