"""Run with python -I -B check.py. No launcher, judge, CUDA, or dataset required."""
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

os.environ.update(CUDA_VISIBLE_DEVICES='', NANOTB_ROOT='/task', TOKENIZERS_PARALLELISM='false')
ROOT = Path(__file__).resolve().parents[3]
REF = Path('/opt/start/data_ref')
PAYLOAD = ROOT / 'sr-50/data-inkref15-control'
PARENT = '3dbd727047700dba4a3d6907a31dd7101101b1b943505c4e0159ad0a7730774c'
CONTROL = 'df0856bf0032130def87f1b193d83304b8fd3e3df757b732b196382360d57149'
TRACK = '5e5cdd48622f092ec8d7e6164b6d28d8cc7eb265ec8d69b1b7a60c41b7b2cf74'
sha = lambda b: hashlib.sha256(b).hexdigest()


def members(path, digest):
    assert sha(path.read_bytes()) == digest, path
    with tarfile.open(path) as tar:
        result = {}
        for m in tar:
            assert m.isfile() and m.name == Path(m.name).name and m.name not in result
            result[m.name] = tar.extractfile(m).read()
    return result


def smoke(src, out, live):
    # Separate processes so that sys.modules cannot mask a missing dependency.
    sys.path.insert(0, str(src))
    import numpy as np
    import torch
    import train
    M = train.M
    for path in src.glob('*.py'):
        assert Path(importlib.import_module(path.stem).__file__).resolve() == path
    torch.set_num_threads(1)
    sys.argv = ['train.py', '--data', '/unused', '--out', '/unused', '--seed', '0']
    args = vars(train.parse())
    assert (args['layers'],args['hidden'],args['mlp_dim'],args['loop_passes'],args['target_vocab']) == (18,1024,3072,1,32768)
    if live:
        # Produce a tiny checkpoint with the actual live trainer's source decoder,
        # tokenizer fitter, tagger, model initializer and production patch hooks.
        text = 'export abc abc abc é!'
        v = {c: n for c,n in train._bytes_to_unicode().items()}
        tok_path = out / 'synthetic.json'
        tok_path.write_text(json.dumps({'model': {'vocab':v}, 'added_tokens':[]}))
        seq = list(text.encode())
        toks = np.array(seq*8, dtype=np.uint32)
        offs = np.arange(9)*len(seq)
        tok = train.fit_copy_tokenizer(toks, np.stack([offs[:-1],offs[1:]],1), train.SourceDecoder(tok_path), 288, 8, 0)
        assert train.ToolArgsTokenTagger(tok).enabled
        tok.save(str(out/'custom_tok.json'))
        cfg = dict(M.CONFIG, hidden=64, inter=128, layers=4, heads=4, kv_heads=2, head_dim=16, loop_start=0, loop_end=4,
                   seq_len=128, sliding_window_size=8, rel_extent=8, vocab=tok.vocab_size, bos_id=tok.bos_id, eos_id=tok.eos_id,
                   eot_id=tok.token_to_id('<|eot_id|>'))
        train.inkling_sconv.patch(M); train.inkling_static_sconv.patch(M)
        if args['split_checkpoint_loop']:
            train.inkling_ckpt.patch(M)
        model = M.Inkling2Mini(cfg); model.init_weights(381)
        opt = train.OZ.ShardedInklingMuonH(model, rank=0, world=1, head_row_eq=args['head_row_eq'])
        x = torch.tensor(tok.encode(text)); cu, mx = M.doc_boundaries(x[None], eos_id=tok.eos_id)
        ws = train.CK.DenseBF16CEWorkspace(len(x),tok.vocab_size,cfg['hidden'],torch.device('cpu'))
        before = model.lm_head.weight.detach().clone()
        opt.zero_grads(); h = model.hidden(x, cu, mx); w = torch.ones(len(x)); works = []
        loss = train.CK.FusedDenseBF16CE.apply(h,opt.head_act,x.roll(-1),w,w,w.sum(),None,1.,ws,opt.g_head_sh,
                                              works,[torch.zeros(()),torch.zeros(())],None,0.,True,args['z_loss'])
        assert torch.isfinite(loss).all()
        loss.backward(); opt.step(.001,.001,ws.gW_fp32_pad,works)
        assert not torch.equal(before,model.lm_head.weight)
        model.eval()
        torch.save(model.state_dict(), out/'model.pt')
        (out/'config.json').write_text(json.dumps({'model': cfg}))
    # Match private-name import and strict state load without invoking any judge.
    spec = importlib.util.spec_from_file_location('nanotb_submission_model', src/'model.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    api = mod.load(str(out), 'cpu').eval()
    with torch.inference_mode():
        text = 'test: é => <tool_call>abc</tool_call>'
        ids = api.tokenize(text); x = torch.tensor([ids]); y = api.logits(x)
        assert api.detokenize(ids) == text
        offsets = api.token_offsets(text)
        assert len(offsets) == len(ids) and (offsets[0][0],offsets[-1][1]) == (0,len(text))
        assert y.device.type == 'cpu' and tuple(y.shape) == (1,len(ids),api.model.c['vocab']) and torch.isfinite(y).all()
        assert torch.equal(api.logits(x), y)
        z = x.clone(); z[0,-1] = (z[0,-1]+1)%256
        torch.testing.assert_close(api.logits(z)[:,:-1], y[:,:-1], atol=1e-6, rtol=0)
    # Also probe runtimes which wrap checkpoint loading itself in inference_mode.
    # Unlike forward-only inference_mode this creates versionless parameters.
    with torch.inference_mode():
        try:
            second = mod.load(str(out), 'cpu').eval().logits(x)
        except RuntimeError as exc:
            if 'Inference tensors do not track version counter' not in str(exc):
                raise
            load_inside_inference_mode = str(exc)
        else:
            assert torch.equal(second, y)
            load_inside_inference_mode = 'pass'
    print(json.dumps(dict(defaults=args, logits_sha256=sha(y.numpy().tobytes()), shape=list(y.shape),
                          torch=str(torch.__version__), load_inside_inference_mode=load_inside_inference_mode)))


def verify():
    info = json.loads((ROOT/'auto/381.json').read_bytes())
    f = info['files'][0]; assert f['sha256'] == PARENT
    original = members(Path('/shared')/f['path'], PARENT)
    source = members(PAYLOAD/'submission.tar.gz', CONTROL)
    assert sha((REF/'DATA_TRACK.md').read_bytes()) == TRACK
    assert {p.name for p in REF.iterdir() if p.is_file()} == set(original) | {'DATA_TRACK.md'}
    assert {n:sha(v) for n,v in original.items()} == info['files_sha256']
    assert source.keys() == original.keys() - {'README.md'}
    for n,b in original.items():
        assert (REF/n).read_bytes() == b
        git = subprocess.check_output(['git','-C',ROOT,'show',info['commit']+':'+info['branch']+'/'+n])
        if n == 'README.md':
            assert sha(git) == '0f46769588872bcc0ad22ed9b01a64b3825fd5022c00ccf2658da6126a2ee7bf'
            continue
        assert git == b
        if n == 'train.py':
            old = b'"--target_train_wall", type=float, default=3490.0'; assert b.count(old) == 1
            b = b.replace(old, old.replace(b'3490.0',b'840.0'))
        assert n.endswith('.py') or n == 'budget.json'
        assert b == source[n] == (PAYLOAD/n).read_bytes()
        if n.endswith('.py'):
            compile(b,n,'exec')
    with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as out:
        for n,b in source.items():
            (Path(src)/n).write_bytes(b)
        def run(s, mode):
            res = subprocess.check_output([sys.executable,'-I','-B',__file__,s,out,mode], cwd='/', text=True)
            return json.loads(res.strip().splitlines()[-1])
        live = run(REF,'live'); control = run(src,'control')
    a, b = live.pop('defaults'), control.pop('defaults')
    assert a.pop('target_train_wall') == 3490.0 and b.pop('target_train_wall') == 840.0 and a == b
    assert live == control
    return dict(record=info['id'], source_commit=info['commit'], official_sha256=PARENT, control_sha256=CONTROL,
                track_sha256=TRACK, official_members_sha256=info['files_sha256'], control_members_sha256={n:sha(v) for n,v in source.items()},
                cpu=dict(**control, identical_other_parser_values=len(a), live_trainer_checkpoint_readable=True, imported_modules=len(source)-1,
                         tokenizer_roundtrip_offsets=True, repeat_exact=True, causal_prefix=True, inference_mode_logits=True))


if __name__ == '__main__':
    if len(sys.argv) == 4:
        smoke(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]=='live')
    else:
        print(json.dumps(verify(),indent=2))
