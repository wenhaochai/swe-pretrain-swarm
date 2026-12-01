"""Run from outside exports: check.py FASTTAG SUBMISSIONS_DIR RECEIPT_DIR."""
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
from time import perf_counter
from statistics import median
sys.path.insert(0, str(Path(__file__).resolve().parent))
from preflight import inspect_budget, judge_reader


def test(archive, reader):
    try:
        return inspect_budget(archive, reader)
    except ValueError as exc:
        return dict(error=f'ValueError: {exc}')


def mock(path, members):
    with tarfile.open(path, 'w:gz') as t:
        for name, raw, kind in members:
            m = tarfile.TarInfo(name); m.type = kind; m.size = len(raw)
            t.addfile(m, io.BytesIO(raw))


if __name__ == '__main__':
    fast, archives, receipts = map(Path, sys.argv[1:]); reader = judge_reader(Path('/task/nanotb/judge.py'))
    assert not any(k in os.environ for k in ('NANOTB_MAX_BUDGET','NANOTB_DEFAULT_BUDGET'))
    rows = []
    for num in (109,162,164,'fasttag'):
        receipt = None if num=='fasttag' else json.loads((receipts/f'{num}.json').read_bytes())
        digest = '3f7e088136096859e694f4d784d4ec7e09dd4b6eecc423d9e3e789520df95db0' if receipt is None else receipt['source']['digest'].split(':')[1]
        archive = fast if receipt is None else archives/(digest+'.tar.gz')
        assert hashlib.sha256(archive.read_bytes()).hexdigest()==digest
        values=[]
        for i in range(7):
            t=perf_counter();out=test(archive,reader);values.append(perf_counter()-t)
        if receipt is not None:
            n=receipt['numbers']; assert n['error']==out.get('error')
            if not n['error']:
                assert (out['seconds'],out['seconds_declared'])==(n['budget_seconds'],n['budget_declared'])
                assert out['budget_sha256']==receipt['files_sha256'].get('budget.json')
        else: assert (out['seconds'],out['seconds_declared'],out['budget_present'])==(9000.,False,False)
        rows.append(dict(id=num,archive=digest,median_ms=median(values)*1000,**out))
    with tempfile.TemporaryDirectory() as tmp:
        for i,(text,expected) in enumerate([(None,(9000,False,False)),('{}',None),('[]',None),('{',None),('{"seconds": true}',None),('{"seconds": 0}',None),('{"seconds": 21601}',None),('{"seconds": NaN}',None),('{"seconds": 1}',(1,True,False)),('{"seconds": 900.5}',(900.5,True,False)),('{"seconds": 21600}',(21600,True,False)),('{"test_time_adaptation": 1}',None),('{"test_time_adaptation": true}',(9000,False,True)),('{"test_time_adaptation": false}',(9000,False,False))]):
            path=Path(tmp)/f'test{i}.tgz';mock(path,[] if text is None else [('./budget.json',text.encode(),tarfile.REGTYPE)]);out=test(path,reader)
            if expected is None:assert 'error' in out
            else:assert (out['seconds'],out['seconds_declared'],out['adaptation_declared'])==expected
        for i,members in enumerate([[('budget.json',b'',tarfile.SYMTYPE)],[('budget.json',b'',tarfile.REGTYPE),('./budget.json',b'',tarfile.REGTYPE)],[('nested/budget.json',b'',tarfile.REGTYPE)],[('../budget.json',b'',tarfile.REGTYPE)]]):
            path=Path(tmp)/f'guard{i}.tgz';mock(path,members);assert test(path,reader)['error'].startswith('ValueError: preflight:')
    print(json.dumps(dict(archives=rows,budget_cases=14,archive_guard_cases=4),indent=2))
