"""Measure only a scoring cast change, using the unchanged scorer as reference."""
import hashlib
import inspect
import json
from pathlib import Path
import sys
import tempfile
import textwrap
from types import SimpleNamespace

import torch

PACK = Path(__file__).resolve().parent.parent / 'd-packed-mlp-abba'
sys.path.insert(0, str(PACK))
from smoke_test import setup_model, CFG, BOS, EOS


def alloc(prof, path):
    prof.export_chrome_trace(str(path))
    events = [e for e in json.loads(path.read_text())['traceEvents'] if e.get('name') == '[memory]' and e['args']['Device Type'] == 0]
    assert events
    peak = live = 0
    for e in sorted(events, key=lambda e: e['ts']):
        live += e['args']['Bytes']; peak = max(live, peak)
        assert live >= 0
    return dict(peak=peak, retained=live)


def main(out):
    M = setup_model(); torch.manual_seed(54)
    assert hashlib.sha256((PACK/'job/model.py').read_bytes()).hexdigest() == 'e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf'
    stock = M._M.logits
    src = textwrap.dedent(inspect.getsource(stock)); old = '(h[i:i + 4096] @ W.t()).float()'
    assert src.count(old) == 1
    env = dict(vars(M)); exec(src.replace(old, 'h[i:i + 4096] @ W.t()'), env); direct = env['logits']
    # Check every bf16 bit pattern, including NaNs, signed zeros and subnormals.
    patterns = torch.arange(65536).to(torch.int16).view(torch.bfloat16)
    converted = torch.empty(65536); converted[:] = patterns
    bit_bad = (converted.view(torch.int32) != patterns.float().view(torch.int32)).sum().item()
    assert bit_bad == 0
    model = M.Inkling2Mini(dict(M.CONFIG, **CFG)); model.init_weights(54); model.eval()
    wrapper = M._M(model, None, torch.device('cpu'), 32)
    short = []
    for n in (1, 7, 32):
        ids = torch.randint(1, BOS, (1,n)); ids[:,0] = BOS
        if n>4: ids[:,3:5] = torch.tensor([EOS,BOS])
        a, b = stock(wrapper,ids), direct(wrapper,ids)
        assert torch.isfinite(a).all() and torch.equal(a.view(torch.int32), b.view(torch.int32))
        short.append(n)
    # Long-window projection only: keep metadata and head path, substitute fixed hidden states.
    n,v,d = 8193,2048,64
    h = torch.randn(n,d).bfloat16(); w = torch.randn(v,d)
    wrapper = M._M(SimpleNamespace(lm_head=SimpleNamespace(weight=w),hidden=lambda ids,*a,**k:h[:ids.numel()]),None,torch.device('cpu'),n)
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for arm in 'ABBA':
            ids = torch.ones(1,n,dtype=torch.long)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],profile_memory=True) as prof:
                result = (stock if arm=='A' else direct)(wrapper,ids)
            row = alloc(prof,Path(td)/'trace.json')
            assert result.shape == (1,n,v) and result.dtype==torch.float32 and row['retained']==n*v*4
            digest = hashlib.sha256(result.numpy()).hexdigest(); del result, prof
            rows.append(dict(arm=arm,digest=digest,**row))
    assert rows[0]==rows[-1] and rows[1]==rows[2] and len({r['digest'] for r in rows})==1
    report = dict(torch=str(torch.__version__),scope='one CPU; synthetic inputs only',exhaustive_cast_bit_mismatches=bit_bad,full_model_lengths=short,projection_n_v_d=[n,v,d],rows=rows)
    with out.open('x') as f: json.dump(report,f,indent=2)
    print(report)


if __name__ == '__main__':
    if not __debug__: raise RuntimeError('requires assertions')
    main(Path(sys.argv[1]))
