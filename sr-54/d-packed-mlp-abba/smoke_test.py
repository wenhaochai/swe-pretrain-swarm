"""Two-rank eager CPU integration smoke (synthetic data, not a speed benchmark).

Run: python -IB smoke_test.py [--keep]
"""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile

SELF = Path(__file__).resolve()
JOB = SELF.parent / 'job'
BOS, EOS = 511, 512
CFG = dict(vocab=513, hidden=64, inter=96, layers=6, loop_start=2, loop_end=4,
           loop_num_passes=3, n_layers_per_attn_res_block=2, heads=4, kv_heads=2,
           head_dim=16, d_rel=8, qk_l2_clip_threshold=8.0, loop_gate_rank=8,
           seq_len=32, sliding_window_size=16, rel_extent=16, log_scaling_n_floor=8)
STEPS = 12  # one four-step warmup cycle, then two four-step measured cycles


def pin_cpus(worker):
    cpus = sorted(os.sched_getaffinity(0))[:2]
    if len(cpus) != 2:
        raise RuntimeError('two available CPUs required for the two-rank smoke')
    os.sched_setaffinity(0, {cpus[int(os.environ['LOCAL_RANK'])]} if worker else cpus)
    for key in ('OMP_NUM_THREADS', 'OMP_THREAD_LIMIT', 'OPENBLAS_NUM_THREADS',
                'GOTO_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS',
                'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMEXPR_MAX_THREADS',
                'TBB_NUM_THREADS', 'TORCH_NUM_THREADS', 'TORCHINDUCTOR_COMPILE_THREADS',
                'RAYON_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_DYNAMIC='FALSE', MKL_DYNAMIC='FALSE',
                      GLOO_SOCKET_IFNAME='lo', TOKENIZERS_PARALLELISM='false')


def fixture(root):
    import numpy as np
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    train = root / 'train'
    train.mkdir(parents=True)
    rng = np.random.default_rng(54)
    # Short variable-length documents ensure windows include internal boundaries.
    docs = [np.r_[BOS, rng.integers(1, BOS, size=n), EOS].astype(np.uint32)
            for n in rng.integers(5, 24, size=128)]
    ends = np.cumsum([len(doc) for doc in docs], dtype=np.int64)
    np.save(train / 'offsets.npy', np.column_stack((np.r_[0, ends[:-1]], ends)))
    np.concatenate(docs).tofile(train / 'tokens.bin')
    vocab = {f't{i}': i for i in range(1, BOS)}
    vocab.update({'[UNK]': 0, '<|begin_of_text|>': BOS, '<|end_of_text|>': EOS})
    tok = Tokenizer(WordLevel(vocab, unk_token='[UNK]'))
    tok.add_special_tokens(['<|begin_of_text|>', '<|end_of_text|>'])
    (root / 'tokenizer').mkdir()
    tok.save(str(root / 'tokenizer' / 'tokenizer.json'))


def setup_model():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path.insert(0, str(JOB))
    import model
    model.BOS_ID, model.EOS_ID = BOS, EOS
    model.CONFIG.update(CFG)
    return model


def worker(root):
    assert os.environ['WORLD_SIZE'] == '2' and len(os.sched_getaffinity(0)) == 1
    setup_model()
    import train
    sys.argv = [str(JOB / 'train.py'), '--data', str(root / 'data'), '--out', str(root / 'out'),
                '--seq_len', str(CFG['seq_len']), '--steps', str(STEPS), '--max_steps', str(STEPS),
                '--batch', '2', '--seed', '54', '--ce_chunk', '17', '--compile', '0',
                '--ar_ab', '1', '--warmup_cycles', '1']
    train.main()


def check(root):
    import torch
    out = root / 'out'

    def read(name):
        return json.loads((out / name).read_text())

    def rows(name):
        return [json.loads(line) for line in (out / name).read_text().splitlines()]

    config = read('config.json')['model']
    assert all(config[k] == v for k, v in CFG.items()), config
    assert (out / 'tokenizer.json').read_bytes() == (root / 'data/tokenizer/tokenizer.json').read_bytes()
    model = setup_model().load(str(out), 'cpu').eval()  # strict model.pt reload through serving API
    assert model.tokenize('<|begin_of_text|>') == [BOS] and model.tokenize('<|end_of_text|>') == [EOS]
    logits = model.logits(torch.tensor([[BOS, 3, EOS, BOS, 4]]))
    assert logits.shape == (1, 5, CFG['vocab']) and torch.isfinite(logits).all()

    gate = read('preflight.json')
    assert gate['passed'] and gate['loss_equal'] and gate['gradients_equal'], gate
    count = sum(p.requires_grad for p in model.model.parameters())
    assert gate['gradients_checked'] == count > 0, gate
    assert sorted(r['rank'] for r in gate['by_rank']) == [0, 1], gate
    assert all(r['loss_equal'] and r['gradients_checked'] == count and
               not r['bad_gradients'] and r['error'] is None for r in gate['by_rank']), gate
    summary = read('summary.json')
    assert summary['steps'] == STEPS and summary['world_size'] == 2 and summary['gate_passed'], summary
    clock = rows('clock.jsonl')
    assert clock[0]['event'] == 'init' and clock[0]['world_size'] == 2, clock[0]
    timed = [r for r in clock if 'step' in r]
    assert [r['step'] for r in timed] == list(range(1, STEPS + 1))
    assert all(math.isfinite(r['dt']) and r['dt'] > 0 for r in timed)
    trace = rows('train_log.jsonl')
    assert len(trace) == len(rows('train_curve.jsonl')) == STEPS
    assert [r['step'] for r in trace] == list(range(1, STEPS + 1))
    assert [r['phase'] for r in trace] == ['warmup'] * 4 + ['measure'] * 8
    assert all(math.isfinite(r['rank_max_step_s']) and r['rank_max_step_s'] > 0 for r in trace)
    orders = [''.join(r['arm'] for r in trace[i:i + 4]) for i in (4, 8)]
    assert orders == ['ABBA', 'BAAB'], orders
    abba = read('abba.json')
    assert abba['complete_cycles'] == 2 and abba['discarded_tail_steps'] == 0, abba
    speeds = []
    for pair, order, start in zip(abba['pairs'], orders, (4, 8), strict=True):
        block = trace[start:start + 4]
        assert pair['order'] == order and pair['steps'] == [r['step'] for r in block], pair
        durations = {arm: statistics.mean(r['rank_max_step_s'] for r in block if r['arm'] == arm)
                     for arm in 'AB'}
        for arm in 'AB':
            assert math.isclose(pair[arm + '_s'], durations[arm]), pair
        speeds.append(durations['A'] / durations['B'])
        assert math.isclose(pair['speedup'], speeds[-1]), pair
    assert math.isclose(abba['median_speedup'], statistics.median(speeds)), abba
    print(f"PASS: two CPU/gloo ranks, gate passed ({gate['gradients_checked']} gradients), "
          f"{STEPS} steps, measured {'/'.join(orders)}, checkpoint reload OK. Not a speed benchmark.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--keep', action='store_true', help='retain synthetic data and real run artifacts in /tmp')
    ap.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError('run without -O so smoke checks are active')
    pin_cpus(args.worker is not None)
    if args.worker is not None:
        worker(args.worker)
        return
    root = Path(tempfile.mkdtemp(prefix='packed-abba-smoke-', dir='/tmp'))
    try:
        fixture(root / 'data')
        cmd = [sys.executable, '-IB', '-m', 'torch.distributed.run', '--nnodes=1',
               '--nproc-per-node=2', '--rdzv-backend=c10d', '--rdzv-endpoint=127.0.0.1:0',
               '--local-addr=127.0.0.1', '--no-python', sys.executable, '-IB', str(SELF),
               '--worker', str(root)]
        subprocess.run(cmd, check=True, timeout=240)
        check(root)
    finally:
        if args.keep:
            print(f'Artifacts: {root}', flush=True)
        else:
            shutil.rmtree(root)


if __name__ == '__main__':
    main()
