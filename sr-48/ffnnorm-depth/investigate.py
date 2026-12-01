"""Issue 068b1d8 #6. Run with python -IB; only the aggregate is written to stdout."""
import hashlib
import json
from pathlib import Path
import sys

if not sys.flags.isolated or not __debug__:
    raise SystemExit('requires python -I without -O')
parent = Path(__file__).resolve().parents[1] / 'ffnnorm-horizons'
for filename, expected in [('investigate.py', '6bfe1fc1713729d9da704bc14e084da3cf6e748a1c6ed999829239b40321bdaa'),
                           ('results.json', 'a5a9b6d5f86416940766fdcaa2ca7a468e86a416b080ef23966f71e70f8b0c26')]:
    assert hashlib.sha256((parent / filename).read_bytes()).hexdigest() == expected
import runpy
p = runpy.run_path(str(parent / 'investigate.py'), run_name='horizons')
np, torch, model = (p[k] for k in ('np', 'torch', 'model'))
prior = json.loads((parent / 'results.json').read_text())


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root, B, T = (p[k] for k in ('TRAIN', 'B', 'T'))
    offsets = np.load(root / 'offsets.npy', allow_pickle=False)
    src = np.memmap(root / 'tokens.bin', dtype=np.uint32, mode='r')
    fit, held, audit = p['fixture'](len(offsets))
    assert all(prior[k] == v for k, v in audit.items())
    dec = p['SourceDecoder']('/task/tokenizer/tokenizer.json')  # shipped Marin ID decoder, not fit data
    for i, _, text in fit + held:
        body, bos, _ = dec.decode_body(src, *offsets[i])
        assert ('<|begin_of_text|>' if bos else '') + body == text
    tok = p['fit_copy_tokenizer'](src, offsets[[i for i, _, _ in fit]], dec, 1024, 16, 0, slice_toks=512, max_mb=4)
    docs = [np.asarray(tok.encode(text) + [tok.eos_id], np.uint16) for _, _, text in fit]
    sampler = p['Windows'](docs, tok, 701)
    batches = [tuple(map(torch.from_numpy, sampler.batch(B, T))) for _ in range(128)]
    def batch_hash():
        return p['digest'](t for batch in batches for t in batch)
    assert batch_hash() == prior['rows_and_picks_sha256']
    held = p['held_data'](tok, held)
    nbytes = [nb for _, _, nb in held]
    assert nbytes == prior['bytes_by_session'] and all(nbytes)
    assert [int(mask.sum()) for _, mask, _ in held] == prior['argument_tokens_by_session']
    assert tok.vocab_size == prior['configuration']['vocab']
    out = {k: prior[k] for k in ('model_sha256', 'split_sha256', 'rows_and_picks_sha256', 'fit_sessions',
                                 'held_sessions', 'bytes_by_session', 'held_argument_bytes', 'argument_tokens_by_session')}
    out.update(issue='068b1d8#6', parent='sr-48/ffnnorm-horizons@90742a9b011a545e9d33ad97e03c4106f0a2792b',
               reproduce='python -IB sr-48/ffnnorm-depth/investigate.py',
               versions=dict(python=sys.version.split()[0], torch=torch.__version__, numpy=np.__version__,
                             tokenizers=p['tokenizers'].__version__, tiktoken=p['tiktoken'].__version__),
               base_configuration=prior['configuration'], layers=[2, 8], updates=128, input_tokens=B*T*128,
               metric='Held TRAIN argument BPB pooled by byte. Delta = postnorm - plain; interaction = delta(8) - delta(2). Negative favors normalization or a stronger normalization effect at depth.',
               checks='Published split and rows/picks hashes, held bytes and token counts checked. Two-block measurements are the pinned published references, not new runs. Each arm uses the parent training and scoring functions including causal/stateless checks.',
               limits='One reused 16-fit/8-held repository fixture, two seeds, width 64, context 128, FP32 CPU. Matched updates and tokens, not parameters or compute across depths; no dev or GPU timing.', pairs=[], comparisons=[])
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, choices=(0, 1))
    seed_arg = parser.parse_args().seed
    for seed in ((0, 1) if seed_arg is None else (seed_arg,)):
        by_depth = {}
        for depth in (2, 8):
            if depth == 2:
                ref, = [r for r in prior['pairs'] if r['seed'] == seed and r['updates'] == 128]
                by_depth[2] = dict(ref, layers=2)
                out['pairs'].append(by_depth[2])
                continue
            cfg = dict(prior['configuration'], layers=depth)
            torch.manual_seed(seed)
            base = model.Net(cfg)
            pair = dict(seed=seed, layers=depth, initial_tensors_sha256=p['digest']([*base.parameters(), *base.buffers()]))
            for arm, post in [('control', False), ('postnorm', True)]:
                model.POST_FFN_RMS = post
                net, snaps = p['train'](base, batches, 128)
                bits = p['evaluate'](net, tok, held)
                pair[arm] = dict(bits_by_session=bits, bpb=sum(bits)/sum(nbytes), swa_sha256=p['digest'](net.parameters()))
            pair['swa_updates'] = snaps
            pair['delta_bpb'] = pair['postnorm']['bpb'] - pair['control']['bpb']
            pair['delta_bpb_by_session'] = [(b-a)/n for a,b,n in zip(pair['control']['bits_by_session'], pair['postnorm']['bits_by_session'], nbytes)]
            assert batch_hash() == out['rows_and_picks_sha256']
            by_depth[depth] = pair
            out['pairs'].append(pair)
            # Keep completed aggregate measurements recoverable if the CPU run is interrupted.
            print(json.dumps(pair, allow_nan=False), file=sys.stderr, flush=True)
        shallow, deep = by_depth[2], by_depth[8]
        out['comparisons'].append(dict(seed=seed, interaction=deep['delta_bpb']-shallow['delta_bpb'],
            signs_in_fixture_order={str(d): ''.join('-' if v < 0 else '+' if v > 0 else '0' for v in r['delta_bpb_by_session']) for d,r in by_depth.items()},
            interaction_by_session=[b-a for a,b in zip(shallow['delta_bpb_by_session'], deep['delta_bpb_by_session'])]))
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
