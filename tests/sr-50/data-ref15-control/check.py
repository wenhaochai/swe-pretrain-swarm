"""Run with python -I -B check.py from outside the payload; CPU-only, synthetic inputs."""
import hashlib
import importlib
import json
import os
import sys
import tarfile
import tempfile
from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES='', NANOTB_CPU_BF16_TEST='0', NANOTB_TRITON_CPU='0')
root = Path(__file__).resolve().parents[3]
payload = root / 'sr-50/data-ref15-control'
ref = Path('/opt/start/data_ref_gau_sr53')
record = json.loads((root / 'auto/341.json').read_bytes())
sha = lambda b: hashlib.sha256(b).hexdigest()
parent = Path('/shared') / record['files'][0]['path']
archive = payload / 'submission.tar.gz'
parent_hash = '49dd912f4454b1000308bb785d18d9e63ef143464711eb3cf691a19f10b7b536'
assert sha(parent.read_bytes()) == record['files'][0]['sha256'] == parent_hash


def members(path):
    with tarfile.open(path) as tar:
        out = {}
        for m in tar:
            assert m.isfile() and m.name == Path(m.name).name and m.name not in out
            out[m.name] = tar.extractfile(m).read()
        return out


original, control = members(parent), members(archive)
assert {k: sha(v) for k, v in original.items()} == record['files_sha256']
assert all((ref / k).read_bytes() == v for k, v in original.items())
assert set(control) == set(original) - {'README.md', 'attempt.json'}
old = b'"--target_train_wall", type=float, default=3495.0'
assert original['train.py'].count(old) == 1
for k, v in control.items():
    expected = original[k] if k != 'train.py' else original[k].replace(old, old.replace(b'3495.0', b'840.0'))
    assert v == expected == (payload / k).read_bytes(), k
    if k.endswith('.py'):
        compile(v, k, 'exec')
assert json.loads(control['budget.json']) == {'test_time_adaptation': False}

# Import only bytes authenticated above, staging each archive separately from the checker.
with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as out:
    for k, v in control.items():
        (Path(src) / k).write_bytes(v)
    sys.path.insert(0, src)
    import train
    import torch
    import model as M
    for k in control:
        if k.endswith('.py'):
            assert Path(importlib.import_module(k[:-3]).__file__).resolve() == Path(src) / k
    sys.argv = ['train.py', '--data', '/unused', '--out', out, '--seed', '0']
    args = vars(train.parse())
    assert (args['target_train_wall'], args['members_json'], args['mlp_dim']) == (840.0, '', 2048)
    [member] = train.DEFAULT_K2_MEMBERS
    assert (member['layers'], member['hidden'], member['mlp_dim'], member['heads'], member['kv_heads'], member['lr_mult']) == (24, 1024, 2560, 16, 16, .85)
    assert (args['extra_mode'], args['extra_anneal_start'], args['extra_anneal_end'], args['target_vocab']) == ('ab_anneal', .6, .8, 32768)
    torch.set_num_threads(1)
    torch.default_generator.manual_seed(341)
    cfg = dict(M.CONFIG, layers=2, hidden=128, mlp_dim=256, heads=4, kv_heads=4, head_dim=64, seq_len=128, vocab=272, bos_id=256, eos_id=257, eot_id=258)
    tok = M.CopyTikTok(M.COPY_BPE_PAT, {bytes([i]): i for i in range(256)}, {'<|eot_id|>':258}, 272, 256, 257, {'tiny body':259})
    tok.save(str(Path(out) / 'custom_tok.json'))
    (Path(out) / 'config.json').write_text(json.dumps({'model':cfg}))
    torch.save(M.MHGAU(cfg).state_dict(), Path(out) / 'model.pt')
    with torch.inference_mode():
        from nanotb.score import load_model
        scorer = load_model(src, out, 'cpu')
        text = M.SYSTEM_HEADER + 'tiny body<|eot_id|>abc é'
        ids = scorer.tokenize(text)
        assert 259 in ids and scorer.detokenize(ids) == text
        x = torch.tensor([ids]); y = scorer.logits(x)
        assert y.device.type == 'cpu' and list(y.shape) == [1,len(ids),272] and torch.isfinite(y).all()
        other = x.clone(); other[0,-1] = 5
        torch.testing.assert_close(scorer.logits(other)[:,:-1], y[:,:-1], atol=1e-6, rtol=0)
        assert torch.equal(scorer.logits(x), y)
print(json.dumps(dict(submission_sha256=sha(archive.read_bytes()), archive_bytes=archive.stat().st_size,
                     archive_members_sha256={k:sha(v) for k,v in control.items()}, parent_sha256=parent_hash,
                     verified_official_files=len(original), member=member, parsed_defaults={k:v for k,v in args.items() if k not in ('data','out')},
                     cpu=dict(imported_modules=12, torch=str(torch.__version__), shape=list(y.shape), finite=True,
                              macro_roundtrip=True, prefix_unchanged=True, repeated_logits_equal=True)), indent=2))
