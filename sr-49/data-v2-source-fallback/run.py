"""Compare the unit of detachment without increasing the per-rank buffer cap."""
from collections import Counter
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('fallback',HERE.parent/'data-v2-fallback-cost/run.py');f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)

def main():
    old=json.loads((f.HERE/'results.json').read_text());info=f.m.es.auto_discover_subsets('/data/train');op=f.m.es._open_gz_lines;counts=Counter();rows=[]
    def lines(path):
        for raw in op(path):counts['bytes']+=len(raw);yield raw
    with patch.object(f.m.es,'_open_gz_lines',lines):
        seq,exp,sizes=f.p.plans(info);assert counts['bytes']==old['stock_bytes']
        for ref in old['rows']:
            if ref['cap'] is None:continue
            for source_only in (False,True):
                counts.clear();row=f.run(info,seq,exp,sizes,ref['period'],ref['cap'],counts,source_only);assert row['verified']==384
                if not source_only:assert row==ref
                else:rows.append(dict(**row,whole_bytes=ref['total_bytes'],delta_bytes=row['total_bytes']-ref['total_bytes']))
    gate=all((r['delta_bytes']<0 if r['cap']==4 else r['delta_bytes']<=0) for r in rows)
    print(json.dumps(dict(stock_bytes=old['stock_bytes'],rows=rows,gate=gate,scope='Detached counts rank/source pairs; per-rank cap is shared across sources. Same TRAIN prefixes; decompressed bytes, not disk IO, GPU speed or BPB.'),indent=2))

if __name__=='__main__':main()
