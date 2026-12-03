"""Test skipping pre-crop assistant-turn body decode/regex while preserving global occurrence search and future hindsight tags."""
import copy, hashlib, inspect, json, os, subprocess, sys, tempfile, textwrap, time, types
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np

sha = lambda b: hashlib.sha256(b).hexdigest()
if os.environ.get('FEED_SUBPROC') == '1':
    runtime, cache, mode, out = sys.argv[1:5]
    runtime, cache, out = Path(runtime), Path(cache), Path(out)
    assert sha((runtime/'train.py').read_bytes()) == '3075ca5e2eafcb6cb1a456118b671c88bbdd9a94b00dd66925ec9d146feead31'
    assert sha((runtime/'extra_stream.py').read_bytes()) == 'afb09f76f98c7180cd93f31963a2f42610c2d694675984039b1e492ca67ce6b0'
    assert sha(cache.read_bytes()) == '2aa59302a5ab2fb5a7c16fc770bbbdb09d28efb989302838a7c7d1aad1abf937'
    sys.path.insert(0, str(runtime))
    import train as tr, extra_stream as es
    tok = tr.M.CopyTikTok.load(str(cache))
    tag = tr.ToolArgsTokenTagger(tok)
    if mode == 'bytejoin_skip':
        src = textwrap.dedent(inspect.getsource(tr.ToolArgsTokenTagger.tag_session_slice))
        anchor = '            if c_start > q:\n                continue\n'
        assert src.count(anchor) == 1
        src = src.replace(anchor, anchor + '            if q < c_lo:\n                continue\n')
        ns = {}
        exec(compile(src, '<bytejoin-skip>', 'exec'), tr.__dict__, ns)
        tag.tag_session_slice = types.MethodType(ns['tag_session_slice'], tag)
    else:
        assert mode == 'bytejoin'
    info = es.auto_discover_subsets('/data/train')
    T = 32768
    ranks = {}
    for rank in (1, 6):
        s = es.ExtraWindowStream('/data/train', tok, tag, rank=rank, world=8, seed=31337, discovered_info=info, target_T=T, n_workers=2, max_queue=40)
        windows = []
        c = time.process_time(); w = time.monotonic()
        assert s.start(); workers = s._threads[:]; assert len(workers) == 2
        try:
            while len(windows) < 64:
                assert time.monotonic() - w < 120 and all(t.is_alive() for t in workers)
                win = s.try_pop_window(T)
                if win is None:
                    time.sleep(0.002)
                    continue
                windows.append(win)
            wall = time.monotonic() - w; cpu = time.process_time() - c
        finally:
            s.stop()
        assert not any(t.is_alive() for t in workers) and s.wins_popped == 64
        counts = np.zeros(9, np.int64)
        hashes = []
        for ids, cats, elig in windows:
            counts += np.bincount(cats[elig], minlength=9)
            hashes.append(sha(b''.join(hashlib.sha256(a).digest() for a in (ids, cats, elig))))
        ranks[str(rank)] = dict(cpu=cpu, wall=wall, eligible_categories=counts.tolist(), unique_windows=len(set(hashes)))
    with out.open('x') as f:
        json.dump(dict(mode=mode, ranks=ranks), f)
    raise SystemExit(0)

control_dir, bytejoin_dir, cache, out = map(Path, sys.argv[1:5])
assert not out.exists()
assert sha((control_dir/'train.py').read_bytes()) == 'a6626f2d1b230f49934ea50c7da4825ca9371f8e0ea75699ac307c10e70d77f6'
assert sha((bytejoin_dir/'train.py').read_bytes()) == '3075ca5e2eafcb6cb1a456118b671c88bbdd9a94b00dd66925ec9d146feead31'
assert sha(cache.read_bytes()) == '2aa59302a5ab2fb5a7c16fc770bbbdb09d28efb989302838a7c7d1aad1abf937'
sys.path.insert(0, str(control_dir))
import train as tr, extra_stream as es

tok = tr.M.CopyTikTok.load(str(cache))
native = tr.ToolArgsTokenTagger(tok)
assert native.enabled

base_src = textwrap.dedent(inspect.getsource(tr.ToolArgsTokenTagger.tag_session_slice))
anchor = '            if c_start > q:\n                continue\n'
old_join = 'b"".join(pb[int(t)] for t in body_ids)'
new_join = 'b"".join(self.pb_obj[body_ids].tolist())'
assert base_src.count(anchor) == 1 and base_src.count(old_join) == 1

def make_variant(use_bj: bool, use_skip: bool):
    obj = copy.copy(native)
    src = base_src
    if use_bj:
        obj.pb_obj = np.asarray(native.pb, dtype=object)
        src = src.replace(old_join, new_join)
    if use_skip:
        src = src.replace(anchor, anchor + '            if q < c_lo:\n                continue\n')
    ns = {}
    exec(compile(src, f'<variant-{use_bj}-{use_skip}>', 'exec'), tr.__dict__, ns)
    obj.tag_session_slice = types.MethodType(ns['tag_session_slice'], obj)
    return obj

arms = {
    'native': native,
    'skip': make_variant(False, True),
    'bytejoin': make_variant(True, False),
    'bytejoin_skip': make_variant(True, True),
}

# 1. Adversarial boundary + hindsight fixtures (q == c_lo-1, q == c_lo, antecedents < c_lo, future args > c_hi, rare 24/25, no trailing EOT).
turn = lambda role, body, eot=True: f'<|start_header_id|>{role}<|end_header_id|>\n{body}' + ('<|eot_id|>' if eot else '')
asst = lambda th, arg, eot=True: turn('assistant', f'<think>{th}</think>\n<tool_call>{{"name":"bash","arguments":{{"cmd":"{arg}"}}}}</tool_call>', eot)
resp = lambda body: f'<tool_response>\n{body}\n</tool_response>\n'
synth_text = (
    turn('system', 'sys prompt')
    + turn('user', 'task')
    + asst('early thought alpha_key_one', 'only_early_arg_tok_xyz')
    + resp('early output beta_shared_copy gamma_future_src ' + ('freq_tok_pair ' * 26))
    + asst('boundary thought delta_mid', 'mid_unique_111 beta_shared_copy freq_tok_pair')
    + resp('window response zeta_hindsight_target')
    + asst('window thought eta_hindsight_think', 'window_novel_222 beta_shared_copy')
    + asst('post-window thought', 'zeta_hindsight_target eta_hindsight_think', eot=False)
)
f_ids = tok.encode_to_numpy(synth_text).astype(np.int64)
eots = np.flatnonzero(f_ids == native.eot_id)
full_ref = native.tag_session_slice(f_ids, 0, len(f_ids) + 16)
assert (np.bincount(full_ref[:len(f_ids)], minlength=9)[6:9] > 0).all()
fixture_slices = 0
for e in eots:
    for c_lo in (0, max(0, int(e) - 1), int(e), int(e) + 1, int(e) + 2):
        for span in (1, 17, 96, len(f_ids) + 8):
            c_hi = min(len(f_ids) + 8, c_lo + span)
            exp = full_ref[c_lo:c_hi]
            for v in arms.values():
                got = v.tag_session_slice(f_ids, c_lo, c_hi)
                assert np.array_equal(got, exp)
            fixture_slices += 1

# 2. Pinned 48-doc full + crop parity plus cropped long-doc 2x2 factorial panel.
info = es.auto_discover_subsets('/data/train')
T = 32768
panel48 = []
oracles = []
for rank in (1, 6):
    s = es.ExtraWindowStream('/data/train', tok, native, rank=rank, world=8, discovered_info=info, seed=31337)
    for k in sorted(k for k, _ in info['weights']):
        it = s._iter_subset_docs(k)
        try:
            for _ in range(6):
                x = s._encode_one(next(it))
                x = x[:-1] if len(x) and x[-1] == tok.eos_id else x
                panel48.append(x)
        finally:
            it.close()
for x in panel48:
    ref0 = native.tag_session_slice(x, 0, len(x))
    oracles.append(hashlib.sha256(ref0).digest())
    lo = len(x) // 3
    hi = min(len(x), lo + T)
    for v in arms.values():
        assert np.array_equal(v.tag_session_slice(x, 0, len(x)), ref0)
        assert np.array_equal(v.tag_session_slice(x, lo, hi), ref0[lo:hi])
assert sha(b''.join(oracles)) == 'd48d952a01c141fe3d4986bdb7ee9b3ba24e106f83f727bd4568d1fc0dbab415'

# Gather 64 genuinely cropped long extra documents (L > T, off > 0) following native producer offsets.
crops = []
skipped_turns = 0
total_asst_turns = 0
skipped_body_toks = 0
total_body_toks = 0
for rank in (1, 6):
    s = es.ExtraWindowStream('/data/train', tok, native, rank=rank, world=8, discovered_info=info, seed=31337, target_T=T)
    buckets = [[], []]
    for i, (k, w) in enumerate(s._subset_weights):
        buckets[i % 2].extend([k] * w)
    for wid, sched in enumerate(buckets):
        iters = {k: s._iter_subset_docs(k) for k in sorted(set(sched))}
        pos = (rank + wid) % len(sched)
        seq = wid * 1000003
        got_here = 0
        try:
            while got_here < 16:
                k = sched[pos]; pos = (pos + 1) % len(sched)
                ids = s._encode_one(next(iters[k]))
                L = len(ids)
                if L < 64:
                    continue
                seq += 1
                if L <= T:
                    continue
                off = int((((seq * es._GOLDEN) + 0.13 * rank) % 1.0) * (L - T))
                if off <= 0:
                    continue
                body = ids[:-1] if int(ids[-1]) == tok.eos_id else ids
                c_hi = min(off + T, len(body))
                ref_crop = native.tag_session_slice(body, off, c_hi)
                for v in arms.values():
                    assert np.array_equal(v.tag_session_slice(body, off, c_hi), ref_crop)
                # Count assistant turns strictly before off vs total.
                sh = np.flatnonzero(body == native.sh_id)
                eo = np.flatnonzero(body == native.eot_id)
                ep = 0
                for p in sh:
                    p = int(p)
                    if native._match_role(body, p, native.asst_ids, native.eh_id):
                        cs = p + 2 + len(native.asst_ids)
                        while ep < len(eo) and eo[ep] < cs:
                            ep += 1
                        q = int(eo[ep]) if ep < len(eo) else len(body) - 1
                        be = q if ep < len(eo) else q + 1
                        if cs <= q and be > cs:
                            total_asst_turns += 1
                            total_body_toks += be - cs
                            if q < off:
                                skipped_turns += 1
                                skipped_body_toks += be - cs
                crops.append((body, off, c_hi))
                got_here += 1
        finally:
            for it in iters.values():
                it.close()
assert len(crops) == 64

# Warm each arm once, then run forward and reverse balanced cycles over the 64 cropped long sessions.
for v in arms.values():
    for body, off, c_hi in crops[:8]:
        v.tag_session_slice(body, off, c_hi)

crop_runs = []
orders = [
    ('native', 'skip', 'bytejoin', 'bytejoin_skip'),
    ('bytejoin_skip', 'bytejoin', 'skip', 'native'),
    ('native', 'skip', 'bytejoin', 'bytejoin_skip'),
    ('bytejoin_skip', 'bytejoin', 'skip', 'native'),
]
for idx, order in enumerate(orders):
    seq_items = crops[::-1] if idx >= 2 else crops
    for name in order:
        v = arms[name]
        c0 = time.process_time(); w0 = time.monotonic(); n = 0
        for body, off, c_hi in seq_items:
            n += len(v.tag_session_slice(body, off, c_hi))
        crop_runs.append(dict(block=idx, reverse=idx >= 2, arm=name, cpu=time.process_time() - c0, wall=time.monotonic() - w0, out_tokens=n))

# 3. Fresh-process two-worker ExtraWindowStream ABBA comparing bytejoin vs bytejoin_skip on ranks 1 and 6.
feeder_runs = []
with tempfile.TemporaryDirectory() as tmp:
    for i, mode in enumerate(('bytejoin', 'bytejoin_skip', 'bytejoin_skip', 'bytejoin')):
        sub_out = Path(tmp) / f'run_{i}.json'
        env = dict(os.environ, FEED_SUBPROC='1', CUDA_VISIBLE_DEVICES='')
        subprocess.run([sys.executable, '-IB', __file__, str(bytejoin_dir), str(cache), mode, str(sub_out)], check=True, env=env)
        row = json.loads(sub_out.read_text())
        row['trial'] = i
        feeder_runs.append(row)

summary = {}
for name in arms:
    vals = [r for r in crop_runs if r['arm'] == name]
    summary[name] = dict(mean_cpu=float(np.mean([r['cpu'] for r in vals])), mean_wall=float(np.mean([r['wall'] for r in vals])))
feeder_summary = {}
for mode in ('bytejoin', 'bytejoin_skip'):
    feeder_summary[mode] = {}
    for rank in ('1', '6'):
        vals = [r['ranks'][rank] for r in feeder_runs if r['mode'] == mode]
        feeder_summary[mode][rank] = dict(
            cpus=[v['cpu'] for v in vals],
            walls=[v['wall'] for v in vals],
            mean_cpu=float(np.mean([v['cpu'] for v in vals])),
            mean_wall=float(np.mean([v['wall'] for v in vals])),
        )

result = dict(
    fixture_slices_verified=fixture_slices,
    panel48_sha256='d48d952a01c141fe3d4986bdb7ee9b3ba24e106f83f727bd4568d1fc0dbab415',
    cropped_long_docs=len(crops),
    cropped_mean_body_len=float(np.mean([len(b) for b, _, _ in crops])),
    cropped_mean_offset=float(np.mean([o for _, o, _ in crops])),
    asst_turns_skipped=skipped_turns,
    asst_turns_total=total_asst_turns,
    asst_body_tokens_skipped=skipped_body_toks,
    asst_body_tokens_total=total_body_toks,
    crop_factorial_summary=summary,
    crop_factorial_runs=crop_runs,
    feeder_abba_summary=feeder_summary,
    feeder_abba_runs=feeder_runs,
)
with out.open('x') as f:
    json.dump(result, f, indent=2)
    f.write('\n')
print(json.dumps({k: result[k] for k in ('fixture_slices_verified', 'cropped_long_docs', 'asst_turns_skipped', 'asst_turns_total', 'asst_body_tokens_skipped', 'asst_body_tokens_total', 'crop_factorial_summary', 'feeder_abba_summary')}, indent=2))
