"""Linux CPU reproduction: python -I /absolute/path/to/full_docs.py /data"""
import argparse
import multiprocessing as mp
import os
from pathlib import Path
import resource
import statistics
import sys
from time import perf_counter, process_time

BOOT = perf_counter()
CPUS = sorted(os.sched_getaffinity(0))[:2]
os.sched_setaffinity(0, CPUS)
os.environ.update(OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', RAYON_NUM_THREADS='1',
                  MALLOC_ARENA_MAX='2')
for kind, cap in ((resource.RLIMIT_AS, 18 << 30), (resource.RLIMIT_DATA, 3 << 30)):
    soft, hard = resource.getrlimit(kind)
    cap = min([cap] + [n for n in (soft, hard) if n >= 0])
    resource.setrlimit(kind, (cap, cap))
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import screen as S


def burn(cpu, barrier, out):
    os.sched_setaffinity(0, [cpu])
    barrier.wait()
    start, c0 = perf_counter(), process_time()
    while perf_counter() - start < 1.0:
        pass
    out.put((start, perf_counter(), process_time() - c0))


def worker(cpus, barrier, conn, toks, sample, decoder, tok):
    os.sched_setaffinity(0, cpus)
    native = S.checked_native(tok)
    conn.send('ready')
    reference = None
    while (mode := conn.recv()) is not None:
        interval, packed = S.measure(mode, toks, sample, decoder, tok, native, barrier)
        if reference is None:
            assert mode == 'A'
            reference = packed
        assert packed == reference and len(packed[1]) == 8 * len(sample)
        conn.send((interval, len(packed[0]) // 2, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


def main(root):
    ctx = mp.get_context('fork')  # only CPU state; serial HF; same fitted codec for all arms
    jobs = 1
    if len(CPUS) == 2:
        q, gate = ctx.Queue(), ctx.Barrier(2, timeout=60)
        probes = [ctx.Process(target=burn, args=(cpu, gate, q)) for cpu in CPUS]
        for p in probes: p.start()
        traces = [q.get(timeout=60) for _ in probes]
        for p in probes: p.join(); assert p.exitcode == 0
        ratio = sum(r[2] for r in traces) / (max(r[1] for r in traces) - min(r[0] for r in traces))
        jobs = 2 if ratio >= 1.4 else 1
        print('CPU/wall preflight:', ratio, 'workers:', jobs, 'cpus:', CPUS, flush=True)
    toks, offs = S.train.load_source_tokens(str(root / 'train'))
    chosen = S.np.random.default_rng(4802).choice(len(offs), 272, replace=False)
    decoder = S.train.SourceDecoder(root / 'tokenizer' / 'tokenizer.json')
    start = perf_counter()
    tok = S.train.fit_copy_tokenizer(toks, offs[chosen[:256]], decoder, target_vocab=32768,
                                     fit_docs=256, seed=4802, slice_toks=4096, max_mb=8)
    print('fit seconds:', perf_counter()-start, 'base/rules/codec size:', tok.base.vocab_size,
          len(tok.codec.table), tok.codec.vocab_size, 'specials:', len(tok.special_tokens), flush=True)
    samples = S.np.array_split(offs[chosen[256:]], jobs)
    print('source IDs by shard:', [int(S.np.diff(s).sum()) for s in samples], flush=True)
    gate = ctx.Barrier(jobs, timeout=60)
    workers, pipes = [], []
    try:
        for j, sample in enumerate(samples):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=worker, args=([CPUS[j]] if jobs == 2 else CPUS, gate, child,
                                                toks, sample, decoder, tok))
            p.start(); child.close(); workers.append(p); pipes.append(parent)
        for c in pipes: assert c.poll(90) and c.recv() == 'ready'
        print('excluded startup through ready seconds:', perf_counter()-BOOT, flush=True)
        ratios, spans = [], []
        for i, order in enumerate(('AB', 'AB', 'BA', 'AB', 'BA')):
            pair = {}
            for mode in order:
                t0 = perf_counter()
                for c in pipes: c.send(mode)
                rows = []
                for c in pipes:
                    if not c.poll(90): raise TimeoutError('worker result')
                    rows.append(c.recv())
                durations = [b-a for (a,b), _, _ in rows]
                span = max(row[0][1] for row in rows) - min(row[0][0] for row in rows)
                pair[mode] = max(durations), span
                print(i, mode, 'shard_s', durations, 'span_s', span, 'imbalance', max(durations)/min(durations),
                      'dispatch_to_checked_s', perf_counter()-t0, 'packed', [r[1] for r in rows],
                      'worker_peak_KiB', [r[2] for r in rows], flush=True)
            if i:
                ratios.append(pair['B'][0]/pair['A'][0]); spans.append(pair['B'][1]/pair['A'][1])
        print('paired B/A slower shard:', ratios, 'median:', statistics.median(ratios),
              'median first-open to last-close ratio:', statistics.median(spans),
              'parent peak KiB:', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        for c in pipes: c.send(None)
        for p in workers: p.join(10); assert p.exitcode == 0
    finally:
        for p in workers:
            if p.is_alive(): p.terminate(); p.join()
        for c in pipes: c.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_root', type=Path)
    main(parser.parse_args().data_root)
