"""Local exp07 temperature integration test. Run with python -I -B; CPU, TRAIN only."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

FLAGS = '''--batch 1 --seq_len 256 --layers 2 --hidden 64
--mlp_dim 128 --heads 4 --kv_heads 4 --head_dim 64 --rope_dim 32
--window_schedule 64,-1 --target_vocab 1024 --tok_fit_docs 8
--tok_fit_slice_toks 512 --stratify_shards 1 --warmup_steps 1 --compile 0
--smem_ce 0 --dyn_eval 0 --use_swa 0 --use_rendercopy 0 --pointer_steps 2
--dyn_holdout_docs 4 --log_every 1 --seed 0'''.split()


def train_slice(src, dst, count=256):
    tokenizer = src / 'tokenizer/tokenizer.json'
    offsets = np.load(src / 'train/offsets.npy', mmap_mode='r', allow_pickle=False)
    tokens = np.memmap(src / 'train/tokens.bin', mode='r', dtype=np.uint32)
    (dst / 'train').mkdir(parents=True)
    (dst / 'tokenizer.json').symlink_to(tokenizer.resolve(strict=True))
    lengths = offsets[:, 1] - offsets[:, 0]
    valid = np.flatnonzero((lengths >= 1024) & (lengths <= 16384))
    selected = valid[np.argsort(lengths[valid], kind='stable')[:count]]
    assert len(selected) == count
    spans, pos = [], 0
    with (dst / 'train/tokens.bin').open('wb') as f:
        for lo, hi in offsets[selected]:
            assert 0 <= lo < hi <= len(tokens)
            tokens[lo:hi].tofile(f)
            spans.append((pos, pos + hi - lo))
            pos += hi - lo
    np.save(dst / 'train/offsets.npy', np.asarray(spans, dtype=np.int64))
    print('TRAIN slice:', len(selected), 'complete documents,', pos, 'source tokens', flush=True)


def score_window(data, model, score):
    from tokenizers import Tokenizer
    source = Tokenizer.from_file(str(data / 'tokenizer.json'))
    offsets = np.load(data / 'train/offsets.npy', allow_pickle=False)
    tokens = np.memmap(data / 'train/tokens.bin', mode='r', dtype=np.uint32)
    # Take the open marker as context, not just an arbitrary crop within a call.
    for lo, hi in offsets:
        text = source.decode(tokens[lo:hi].tolist(), skip_special_tokens=False)
        ids = list(model.tokenize(text))
        assert model.detokenize(ids) == text
        calls = score.tool_call_spans(text, score.assistant_spans(text))
        spans = score.tool_args_spans(text, calls)
        mask = score.model_output_mask(text, np.asarray(model.token_offsets(text)), spans)
        for i, tok in enumerate(ids):
            if tok != model._enter_id or i < 12:
                continue
            start = i - 12
            end = min(start + model.context, len(ids))
            if end-start == model.context and mask[i+1:end].sum() >= 24:
                return ids[start:end], mask[start:end]
    raise AssertionError('no train window with scored arguments and its opening marker')


def variant(out, root, name, cfg, temp, static):
    dst = root / name
    dst.mkdir()
    copy = json.loads(json.dumps(cfg))
    dyn = copy['dyn_eval']
    dyn.pop('temperature', None)
    if temp is not None:
        dyn['temperature'] = temp
    for src in out.iterdir():
        if src.is_file() and src.name != 'config.json' and not (static and src.name == 'pointer.pt'):
            (dst / src.name).symlink_to(src)
    if static:
        dyn['enabled'] = False
        copy['rendercopy_bonus'] = None
    (dst/'config.json').write_text(json.dumps(copy, allow_nan=False))
    return dst


def reference(x, raw, model, beta, adaptive):
    # Scalar chronological oracle, independent of the vectorized implementation.
    active, g, h = False, 0., 0.
    expected = raw.clone()
    for t, tok in enumerate(x):
        if tok == model._enter_id:
            active = True
        if tok in (model._leave_id, model.eot_id, model.eos_id):
            active = False
        if tok == model.eos_id:
            g, h = 0., 0.
        if active:
            b = np.clip(1 + (64*(beta-1)-g)/(64+h), .8, 1.2) if adaptive else beta
            expected[t] *= float(b)
            if adaptive and t+1 < len(x):
                z = raw[t].double()
                p = z.softmax(0)
                mu = p.dot(z)
                g += float(mu - z[x[t+1]])
                h += float(p.dot((z-mu).square()))
    return expected


def test_reload(code, root, data, out, steps, disabled):
    import torch
    import torch.nn.functional as F
    from nanotb import bpb, score
    device = torch.device('cpu')
    torch.set_num_threads(2)
    def load(path):
        return score.load_model(str(code), str(path), device)
    cfg = json.loads((out/'config.json').read_text())
    summary = cfg['train_summary']
    events = [json.loads(l) for l in (out/'clock.jsonl').read_text().splitlines()]
    assert [e['step'] for e in events if 'step' in e and 'dt' in e] == list(range(1,steps+1))
    assert (summary['steps'], summary['total_tokens']) == (steps, steps*256)
    assert summary['pointer']['enabled'] and (out/'pointer.pt').is_file()
    unmodified = load(out)
    saved_temp = cfg['dyn_eval'].get('temperature')
    assert unmodified.dyn_cfg.get('temperature') == saved_temp
    x, mask = score_window(data, unmodified, score)
    mask[0] = False
    xt = torch.tensor([x])
    saved = unmodified.logits(xt)[0]
    records = {}
    for static in (False, True):
        scope = 'static' if static else 'pointer'
        raw = load(variant(out, root, scope+'-legacy', cfg, None, static)).logits(xt)[0]
        assert torch.isfinite(raw).all()
        if not static:
            temp = saved_temp or {'beta': 1., 'adaptive': False}
            torch.testing.assert_close(saved, reference(x, raw, unmodified, **temp), atol=3e-5, rtol=3e-5)
        for mode, beta, adaptive in [('identity',1.,False),('fixed',.94,False),('adaptive',1.,True)]:
            temp = {'beta': beta, 'adaptive': adaptive}
            model = load(variant(out, root, scope+'-'+mode, cfg, temp, static))
            assert model.dyn_cfg.get('temperature') == temp and (model.pointer is None) == static
            z = model.logits(xt)[0]
            expect = reference(x, raw, model, beta, adaptive)
            tol = 0 if mode == 'identity' else 3e-5
            torch.testing.assert_close(z, expect, rtol=tol, atol=tol)
            assert torch.isfinite(z).all()
            bits = bpb.token_bits(model, x, device, max_window=model.context)
            oracle_bits = F.cross_entropy(expect[:-1], xt[0,1:], reduction='none').numpy()/math.log(2)
            np.testing.assert_allclose(bits[1:], oracle_bits, rtol=3e-6, atol=3e-6)
            if mode != 'identity':
                plain = F.cross_entropy(raw[:-1], xt[0,1:], reduction='none').numpy()/math.log(2)
                assert np.max(np.abs(plain[mask[1:]]-bits[mask])) > 1e-5
            # Choose cuts *inside* the scored interval; mutate the suffix and
            # truncate it outright. Compare all vocabulary logits on the prefix.
            cuts = sorted(set(np.flatnonzero(mask)[[4,15,-4]].tolist()))
            worst = 0.
            for n in cuts:
                y = xt.clone()
                y[:,n:] = model.eos_id
                for perturbed in (y, xt[:,:n]):
                    prefix = model.logits(perturbed)[0,:n]
                    torch.testing.assert_close(prefix, z[:n], rtol=0, atol=1e-4)
                    worst = max(worst,float((prefix-z[:n]).abs().max()))
            records[scope+'-'+mode] = dict(arg_bits_per_token=float(bits[mask].mean()), max_prefix_delta=worst)
    print('PASS score/reload', json.dumps(dict(saved_temperature=saved_temp, args=int(mask.sum()), variants=records)), flush=True)
    info = summary['temperature_calibration']
    print('Temperature fitter:', json.dumps(info), flush=True)
    configs = {'identity': (1., False), 'adaptive_1.00': (1., True)}
    for i in range(32, 49):
        if i != 40:
            configs[f'fixed_{i/40:.3f}'] = (i/40, False)
    if disabled:
        assert info['status'] == 'no_reserve' and info['selected'] == 'identity'
    else:
        assert info['status'] == 'fit'
        n = 4 if steps <= 16 else 16
        fit, confirm = info['fit'], info['confirmation']
        for part in (fit, confirm):
            assert len(set(part['source_ids'])) == n
            assert part['scored_docs'] > 0 and part['args_bytes'] > 0 and 0 < part['active_args_tokens'] <= part['args_tokens']
            assert set(part['bpb']) == set(configs) and all(math.isfinite(v) for v in part['bpb'].values())
        assert set(fit['source_ids']).isdisjoint(confirm['source_ids'])
        fixed = min((k for k,v in configs.items() if not v[1]), key=fit['bpb'].get)
        assert info['fit_best_fixed'] == fixed
        assert math.isclose(confirm['adaptive_gain_vs_fit_best_fixed_bpb'], confirm['bpb'][fixed]-confirm['bpb']['adaptive_1.00'], abs_tol=1e-9)
        assert math.isclose(fit['bpb'][info['selected']], min(fit['bpb'].values()), abs_tol=1e-6)
    beta, adaptive = configs[info['selected']]
    assert saved_temp == {'beta': beta, 'adaptive': adaptive}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--code', type=Path, default=Path(__file__).resolve().parents[2]/'sr-45/temp-range')
    p.add_argument('--data', type=Path, default=Path('/data'))
    p.add_argument('--steps', type=int, default=17, help='17 selects the ordinary (non-smoke) fitting path')
    p.add_argument('--disable-fit', action='store_true', help='exercise native identity fallback and save instead')
    a = p.parse_args()
    code = a.code.resolve(strict=True)
    src = a.data.resolve(strict=True)
    sys.dont_write_bytecode = True
    sys.path.append('/task')
    with tempfile.TemporaryDirectory(prefix='exp07-integration-', dir='/tmp') as d:
        root = Path(d)
        os.chdir(root)
        os.environ.update(CUDA_VISIBLE_DEVICES='', NANOTB_TRITON_CPU='0', NANOTB_CPU_BF16_TEST='0',
                          NANOTB_ROOT='/task', NANOTB_TRAIN_SECONDS='900', OMP_NUM_THREADS='2',
                          MKL_NUM_THREADS='2', RAYON_NUM_THREADS='2', HF_HUB_OFFLINE='1', TMPDIR=d,
                          TORCHINDUCTOR_CACHE_DIR=str(root/'inductor'), TRITON_CACHE_DIR=str(root/'triton'),
                          TORCH_EXTENSIONS_DIR=str(root/'extensions'))
        for k in ('RANK','WORLD_SIZE','LOCAL_RANK','TORCHELASTIC_RUN_ID'):
            os.environ.pop(k,None)
        data, out = root/'data', root/'ckpt'
        train_slice(src, data)
        cmd = [sys.executable,'-I','-B',str(code/'train.py'),'--data',str(data),'--out',str(out),*FLAGS,'--max_steps',str(a.steps)]
        if a.disable_fit:
            cmd += ['--temp_fit_docs','0','--temp_confirm_docs','0']
        subprocess.run(cmd, check=True, timeout=420)
        test_reload(code, root, data, out, a.steps, a.disable_fit)
        print('PASS native save and '+('identity fallback' if a.disable_fit else 'temperature fit/confirmation'), flush=True)


if __name__ == '__main__':
    main()
