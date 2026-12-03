"""CPU-only. Run python -I -B check.py. Never invoke the judge or query jobs."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

os.environ.update(CUDA_VISIBLE_DEVICES='', TOKENIZERS_PARALLELISM='false', NANOTB_ROOT='/task')
root = Path(__file__).resolve().parents[3]
job = root/'sr-50/data-inkref15-preflight'
parent = root/'sr-50/data-inkref15-control'
archive = job/'preflight.tar.gz'
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
manifest = json.loads((root/'auto/381.json').read_bytes())['files_sha256']
assert sha(parent/'submission.tar.gz') == 'df0856bf0032130def87f1b193d83304b8fd3e3df757b732b196382360d57149'
assert sha(archive) == '5b4cbe05e446217ab3d26538588656d0fba1826b7b9c8308953a64a83dbbd855'
with tarfile.open(archive) as tf:
    names = tf.getnames()
    assert len(names) == 16 and set(names) == (set(manifest) - {'README.md'}) | {'cold_probe.py'}
    for m in tf:
        p = job/'payload'/m.name
        assert m.isfile() and tf.extractfile(m).read() == p.read_bytes()
        if m.name.endswith('.py'):
            compile(p.read_bytes(), m.name, 'exec')
        if m.name not in ('train.py','cold_probe.py','budget.json'):
            assert sha(p) == sha(parent/m.name) == sha(Path('/opt/start/data_ref')/m.name) == manifest[m.name]

# Actual train-only fitter; no fixtures shipped in payload. Native vocabulary/head shape.
sys.path.insert(0,str(job/'payload'))
import train
import torch
from inkling_split_band import build_far_meta, _far_ref_fwd_bwd_oracle

torch.set_num_threads(1)
toks, offs = train.load_source_tokens('/data/train')
tok = train.fit_copy_tokenizer(toks, offs, train.SourceDecoder(train.M.resolve_tokenizer_path()),
    32768, 512, 0, max_mb=8., extra_gz_paths=list(train.ES.auto_discover_subsets('/data/train')['paths'].values()))
assert tok.vocab_size == 32768 and tok.decode(tok.encode('smoke: café.')) == 'smoke: café.'
for n, active in ((64,0),(1152,128)):
    cu, mx = train.M.doc_boundaries(torch.arange(n)[None] % 251, eos_id=tok.eos_id)
    ds, de, *_ = train.M.build_doc_meta(cu,n,8192,.1)
    m = build_far_meta(ds,de,cu,n,1024,mx,32768,0,4,64,torch.bfloat16)
    assert m.has_far == bool(active) and (not active or m.q_far_idx.numel() == m.max_far == active)

# Isolate the exact first-call backend selector's autograd oracle, not a GPU claim.
def oracle():
    def v(h): return torch.randn(4,h,64)
    with torch.enable_grad():
        return _far_ref_fwd_bwd_oracle(v(16),v(4),v(4),v(16),torch.zeros(4,16),v(16),torch.tensor([0,4]),.125)
assert all(torch.isfinite(x).all() for x in oracle())
with torch.inference_mode():
    try: oracle()
    except RuntimeError as e:
        assert 'does not require grad' in str(e); error = str(e)
    else: raise AssertionError('cold oracle unexpectedly succeeded; re-evaluate the warning')

# Earlier test's real reduced CPU optimizer step and strict reload via this payload.
check = root/'tests/sr-50/data-inkref15-control/check.py'
with tempfile.TemporaryDirectory() as out:
    for src, mode in ((Path('/opt/start/data_ref'),'live'),(job/'payload','control')):
        line = subprocess.check_output([sys.executable,'-I','-B',check,src,out,mode],cwd='/',text=True)
        result = json.loads(line.splitlines()[-1]); assert result['logits_sha256'] == '198cef0e30c59c617d1961eb3ca59687d740634661126f998f7e8bbd69eb6fc3'
print(json.dumps(dict(sha256=sha(archive), members=len(names), exact_reference_python=13, seed0_train_vocab=tok.vocab_size,
                      near_tokens=64, far_queries=128, reduced_cpu_checkpoint_reload=True, cpu_cold_oracle_error=error,
                      gpu_tested=False, torch=str(torch.__version__)),indent=2))
