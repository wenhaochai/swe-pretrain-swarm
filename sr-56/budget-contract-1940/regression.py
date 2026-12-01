"""Test both contracts on exact archives and isolated budget fixtures."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent));from contract import compare, judge_reader
from check import mock  # previous branch's check.py, only when invoked as a script


def main():
    fast,archives,receipts=map(Path,sys.argv[1:]);reader=judge_reader(Path('/task/nanotb/judge.py'));rows=[]
    assert not any(k in os.environ for k in ('NANOTB_MAX_BUDGET','NANOTB_DEFAULT_BUDGET'))
    for n in (109,162,164,'fasttag'):
        historical=None
        if n=='fasttag':
            sha='3f7e088136096859e694f4d784d4ec7e09dd4b6eecc423d9e3e789520df95db0';p=fast
        else:
            receipt=json.loads((receipts/f'{n}.json').read_text());sha=receipt['source']['digest'].split(':')[1];p=archives/(sha+'.tar.gz'); historical=receipt['numbers']['error']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
        r=compare(p,reader);old,new=r.values();assert old.get('error')==historical
        if n==164:
            assert historical is not None and new['budget_sha256']==receipt['files_sha256']['budget.json']
        else:assert old==new
        assert (new['seconds'],new['seconds_declared'],new['adaptation_declared'])==((21600.,True,True) if n==162 else (9000.,False,False))
        rows.append(dict(id=n,sha=sha,historical_receipt_error=historical,receipt_present=n!='fasttag',**r))
    cases=0
    with tempfile.TemporaryDirectory() as tmp:
        for i,(text,spec) in enumerate([(None,'default'),('{}','fixed'),('{"notes":"x"}','fixed'),('{"nested":{"seconds":7200}}','fixed'),('{"seconds":1,"extra":0}','explicit'),('{"test_time_adaptation":true,"extra":0}','tta'),('{"seconds":false}','bad'),('{"seconds":0}','bad'),('{"seconds":"900"}','bad'),('{"seconds":NaN}','bad'),('{"test_time_adaptation":1}','bad'),('[]','bad'),('null','bad'),('{','bad')]):
            p=Path(tmp)/f'{i}.tgz';mock(p,[] if text is None else [('budget.json',text.encode(),tarfile.REGTYPE)])
            for cap in ('21600','7200','bad'):
                with patch.dict(os.environ,NANOTB_MAX_BUDGET=cap):a,b=compare(p,reader).values()
                if cap=='bad' or spec=='bad':assert a==b and 'error' in b
                else:
                    assert b['seconds']==(1 if spec=='explicit' else min(9000,int(cap)))
                    assert b['seconds_declared']==(spec=='explicit') and b['adaptation_declared']==(spec=='tta')
                    if spec=='fixed':assert 'error' in a
                    else:assert a==b
                cases+=1
    print(json.dumps(dict(archives=rows,fixture_cases=cases),indent=2))


if __name__=='__main__':main()
