"""Check source-specific fallback on nested 48-document v2 worker prefixes."""
from collections import Counter
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('fallback',HERE.parent/'data-v2-fallback-cost/run.py');f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)

def main():
    info=f.m.es.auto_discover_subsets('/data/train');op=f.m.es._open_gz_lines;counts=Counter();rows=[]
    def lines(path):
        for raw in op(path):counts['bytes']+=len(raw);yield raw
    with patch.object(f.m.es,'_open_gz_lines',lines):
        short,base,_=f.p.plans(info);assert counts['bytes']==json.loads((f.HERE/'results.json').read_text())['stock_bytes'];counts.clear()
        seq,exp,sizes=f.p.plans(info,48);stock=counts['bytes'];assert all(seq[k][:24]==short[k] and exp[k][:24]==base[k] for k in seq)
        for period in (1,4):
            pair={}
            for mode in ('whole','source'):
                counts.clear();r=f.run(info,seq,exp,sizes,period,16,counts,mode=='source');assert r['verified']==768 and r['peak']<=16;pair[mode]=r
            a,b=pair['whole']['total_bytes'],pair['source']['total_bytes'];pair.update(period=period,source_fraction_of_stock=b/stock,passed=(b<=a if period==1 else b<a) and b*2<stock);rows.append(pair)
    print(json.dumps(dict(stock_bytes=stock,rows=rows,gate=all(row['passed'] for row in rows),scope='Nested finite TRAIN prefix; simulated demand with actual line iteration. Counts decompressed bytes, not disk IO, trainer speed, or BPB.'),indent=2))

if __name__=='__main__':main()
