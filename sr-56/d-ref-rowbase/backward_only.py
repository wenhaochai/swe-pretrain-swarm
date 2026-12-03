"""Backward-only bounded row offsets; sweep actual aligned /381 signatures, not only full layers."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from probe_row import build,load,parity


def modules(tmp):
    path=Path('/opt/start/data_ref/inkling_attnres.py'); src=path.read_bytes()
    assert hashlib.sha256(src).hexdigest()=='101ed19b41bb76b506b84e771cfe7a4b2c1094d7b825b09fa6987451a2b07fc9'
    src=src.decode(); fwd,sep,rest=src.partition('def _ar_bwd_kernel('); assert sep
    for a,b in [('rbase = rows.to(tl.int64) * D','rbase = rows * D if NARROW else rows.to(tl.int64) * D'),
                ('TILES: tl.constexpr,','TILES: tl.constexpr, NARROW: tl.constexpr,'),
                ('TILES=BWD_TILES,','TILES=BWD_TILES, NARROW=_narrow(N,D,bn,BWD_TILES),')]:
        assert rest.count(a)==1; rest=rest.replace(a,b)
    text=fwd+sep+rest+'\n\ndef _narrow(n,d,bn,tiles):\n    return triton.cdiv(n,bn*tiles)*(bn*tiles)*d <= 2**31\n'
    def forward(s): return s.split('class _BlockAttnRes(',1)[1].split('    def backward(',1)[0]
    assert forward(src)==forward(text)
    alt=tmp/'backward_rowbase.py'; alt.write_text(text)
    return load('rowbase_stock_bwd',path),load('rowbase_alt_bwd',alt)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as t:
        mode=sys.argv[1]; assert mode in ('interp','compile'); tmp=Path(t)
        os.environ.update(TRITON_INTERPRET=str(int(mode=='interp')),TRITON_CACHE_DIR=str(tmp/'cache'),TRITON_DUMP_PTXAS_LOG='1')
        mods=modules(tmp)
        if mode=='interp': parity(mods,Path(sys.argv[2]))
        else:
            data=Path(sys.argv[2]).read_bytes(); assert hashlib.sha256(data).hexdigest()=='ee9b0f9f2dc57a9d3ebbfda19c57f0338774fdc107dd634e0988b3e258b900d1'
            rows=json.loads(data)['rows']; assert len(rows)==15 and sum(r['calls'] for r in rows)==36
            for r in rows:
                a,b=[build(m,'bwd',r['depth'],r['nq'],r['partial'],narrow,True) for m,narrow in zip(mods,(None,True))]
                s,=[x for x in r['builds'] if x['tiles']==16]; assert (a['registers'],a['shared'],a['stack_spill'])==(s['regs'],s['shared'],s['frame_spill'])
                print(json.dumps(dict(depth=r['depth'],nq=r['nq'],partial=r['partial'],calls=r['calls'],stock=a,bounded=b)),flush=True)
