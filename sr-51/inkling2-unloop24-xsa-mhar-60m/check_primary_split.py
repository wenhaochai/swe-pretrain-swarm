"""Tiny primary split and paired native-extra trainer checks; no mounted corpus or GPU needed."""
from contextlib import ExitStack, redirect_stderr
import gzip
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / 'recipe'))
import numpy as np
import torch
# CPU-only even if the host has CUDA; do not initialize/query a driver.
with patch.object(torch.cuda, 'is_available', return_value=False):
    import train as T
import primary_split as P


def turn(role, body):
    return f'<|start_header_id|>{role}<|end_header_id|>\n{body}<|eot_id|>'


class Contract(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.train = self.root / 'train'
        self.train.mkdir()
        self.out = self.root / 'out'
        self.out.mkdir()
        vocabdir = self.root / 'tokenizer'
        vocabdir.mkdir()
        vocab = T._bytes_to_unicode()
        self.special = {k: i+256 for i,k in enumerate(T.CANONICAL_SPECIALS)}
        (vocabdir / 'tokenizer.json').write_text(json.dumps({'model': {'vocab': vocab}, 'added_tokens':
            [{'id': v, 'content': k} for k,v in self.special.items()]}))
        self.dec = T.SourceDecoder(str(vocabdir / 'tokenizer.json'))
        self.rows = []
        for i in range(12):
            repo = f'acme/r{i%6}'
            text = T.CANONICAL_SPECIALS[0] + turn('user', f'café turn {i}') + turn('assistant',
                '<tool_call>{"name":"cmd","arguments":{"value":"12345678901234567890123"}}</tool_call>')
            self.rows.append(dict(id=f'id{i}', instance_id=f't{i}', repo=repo, repo_key=repo.replace('/', '_'),
                                  text=text, resolved=i%2))
        self.render()

    def render(self):
        toks, offs = [], []
        for row in self.rows:
            start = len(toks)
            toks.extend([self.dec.bos_id, *row['text'].removeprefix(T.CANONICAL_SPECIALS[0]).encode(), self.dec.eos_id])
            offs.append([start,len(toks)])
        np.array(toks, dtype=np.uint32).tofile(self.train/'tokens.bin')
        np.save(self.train/'offsets.npy', offs)
        self.toks, self.offs = T.load_source_tokens(str(self.train))
        self.write_rows(self.rows)

    def write_rows(self, rows):
        with gzip.open(self.train/'sessions.jsonl.gz', 'wt') as f:
            for row in rows:
                print(json.dumps(row), file=f)

    def freeze(self):
        return P.freeze(self.train, self.toks, self.offs, self.dec, 0, 3)

    def test_split_and_rejections(self):
        split = self.freeze()
        self.assertEqual(split, self.freeze())
        self.assertEqual(len(split.held_repos), 2)
        self.assertEqual(len(split.fit), 8)
        perm = np.roll(np.arange(12), 3)
        inv, fit, held, meta = split.project(perm)
        np.testing.assert_array_equal(perm[inv], np.arange(12))
        np.testing.assert_array_equal(perm[fit], split.fit)
        self.assertTrue(all(split.repos[i] in split.held_repos for i in perm[held]))
        self.assertTrue(set(meta[1]).isdisjoint(split.held_repos))
        for bad in [perm[:-1], [0]*12, [-1,*range(1,12)]]:
            with self.assertRaises(ValueError): split.project(bad)
        for bad in [self.rows[::-1], self.rows[:-1], self.rows + self.rows[:1],
                    [dict(self.rows[0], repo=None, repo_key=None), *self.rows[1:]],
                    [dict(self.rows[0], repo_key='different'), *self.rows[1:]],
                    [dict(self.rows[0], id='id1'), *self.rows[1:]],
                    [dict(self.rows[0], resolved=None), *self.rows[1:]]]:
            self.write_rows(bad)
            with self.assertRaises(ValueError): self.freeze()
        (self.train/'sessions.jsonl.gz').unlink()
        with self.assertRaises(FileNotFoundError): self.freeze()

    def test_repo_floor(self):
        freeze = lambda floor: P.freeze(self.train,self.toks,self.offs,self.dec,0,3,min_repos=floor)
        self.assertEqual(freeze(0),self.freeze())
        split = freeze(4)
        self.assertEqual((len(split.held_repos),len(split.fit)), (4,4))
        self.assertTrue(self.freeze().held_repos < split.held_repos)
        self.assertTrue(set(split.repos[i] for i in split.fit).isdisjoint(split.held_repos))
        with self.assertRaisesRegex(ValueError, 'insufficient disjoint'): freeze(6)

    def test_no_fake_evaluation_or_empty_pack(self):
        split = self.freeze()
        perm = np.arange(12)
        _, _, held, _ = split.project(perm)
        cats = np.zeros(len(self.toks), np.uint8)
        lens = np.ones(300)
        for d in held:
            a,b = self.offs[d]
            cats[a+1:a+11] = 6
        def panel(w=1):
            return P.eval_panel(split, held, perm, self.offs, self.toks, cats, lens, 12, w)
        self.assertEqual(len(panel()), 2)
        for d in held:
            if split.repos[d] == split.repos[held[0]]:
                a,b = self.offs[d]; cats[a:b] = 6  # legacy headerless fallback
        with self.assertRaises(ValueError): panel()
        cats[:] = 0
        for d in held:
            a,b = self.offs[d]; cats[a+10:a+18] = 7
        with self.assertRaises(ValueError): panel()
        self.assertEqual(len(panel(2)), 2)
        lens[:] = 0
        with self.assertRaises(ValueError): panel(2)
        off = self.offs[:0]
        with self.assertRaisesRegex(ValueError, 'empty strict'):
            T.pack_epoch_sharded_bins(off, 32, [], 1, None, None, True, 0, 1, reject_empty=True)

    def test_fail_closed_before_fit_or_warmup(self):
        cli = ['train.py', '--strict_primary_split', '--data', str(self.root), '--out', str(self.out),
               '--holdout_docs', '3', '--max_steps', '1', '--target_vocab', '320', '--seq_len', '128']
        split = self.freeze()
        for i in range(len(self.rows)):
            if split.repos[i] in split.held_repos:
                self.rows[i]['text'] = T.CANONICAL_SPECIALS[0] + turn('user', 'no assistant arguments')
        self.render()
        with (patch.object(sys, 'argv', cli), patch.object(torch.cuda, 'is_available', return_value=False),
              patch.object(torch.cuda, 'manual_seed_all', return_value=None),
              patch.object(T, 'StageLoader', side_effect=AssertionError('started warmup'))):
            with self.assertRaisesRegex(ValueError, 'missing scored argument coverage'):
                T.main()
            self.write_rows(self.rows[:-1])
            with (patch.object(T, 'fit_copy_tokenizer', side_effect=AssertionError('started fit')),
                  self.assertRaisesRegex(RuntimeError, 'missing or duplicate primary')):
                T.main()
        self.assertFalse((self.out/'model.pt').exists())

    def tiny_cli(self, *, out=None, steps=1, batch=1):
        return ['train.py', '--data', str(self.root), '--out', str(out or self.out),
                '--max_steps', str(steps), '--batch', str(batch), '--target_vocab', '320',
                *'''--holdout_docs 3 --layers 2 --hidden 32 --mlp_dim 64
            --heads 2 --kv_heads 1 --head_dim 16 --d_rel 4 --loop_start 1 --loop_end 2 --attn_res_block 1 --seq_len 128
            --swa_k 0 --smem_ce 0 --compile 0 --preflight 0 --checkpoint_loop 0'''.split()]

    def test_legacy_default(self):
        with (patch.object(sys, 'argv', self.tiny_cli()),
              patch.object(torch.cuda, 'is_available', return_value=False),
              patch.object(torch.cuda, 'manual_seed_all', return_value=None),
              patch.object(torch.cuda, '_lazy_init', side_effect=AssertionError('GPU init')),
              patch.object(P, 'freeze', side_effect=AssertionError('legacy accessed strict split')),
              patch.object(T, 'strict_plan', side_effect=AssertionError('legacy used strict plan')),
              patch.object(T, 'build_pool', side_effect=AssertionError('legacy ingested extra')),
              patch.object(T.clock, '_S', None)):
            self.assertFalse(T.parse().strict_primary_split)
            T.main()
            T.clock._S.f.close()
        self.assertFalse((self.out/'primary_split.json').exists())
        cfg = json.loads((self.out/'config.json').read_text())['train_summary']
        self.assertEqual(cfg['steps'], 1)
        self.assertNotIn('strict_primary_split', cfg['selection'])
        self.assertNotIn('native_extra', cfg)

    def test_native_extra_requires_strict(self):
        with (patch.object(sys, 'argv', self.tiny_cli() + ['--native_extra']),
              redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as rejected):
            T.parse()
        self.assertEqual(rejected.exception.code, 2)
        self.assertIn('--strict_primary_split', err.getvalue())

    def test_paired_native_extra(self):
        split = P.freeze(self.train, self.toks, self.offs, self.dec, 1, 3, min_repos=3)
        # Long arguments make full, boundary-free rows. Distinct repeated bytes
        # identify the actual source even when the loader picks an interior window.
        def text(marker):
            payload = ''.join(f'{marker*4}{i}' for i in range(128))
            return (T.CANONICAL_SPECIALS[0] + turn('user', 'edit') + turn('assistant',
                    '<tool_call>{"name":"cmd","arguments":{"value":"' + payload + '"}}</tool_call>'))

        for row, repo in zip(self.rows, split.repos):
            row['text'] = text('H' if repo in split.held_repos else 'P')
        self.render()
        src = self.train / 'extra' / 'synthetic' / 'sessions.jsonl.gz'
        src.parent.mkdir(parents=True)
        with gzip.open(src, 'wt') as f:
            held = next(r['repo'] for r in self.rows if r['repo_key'] in split.held_repos)
            for repo, marker in [(held.upper().replace('/', '__') + '__1.0', 'X'), ('donor/ok', 'Z')]:
                print(json.dumps(dict(repo=repo, text=text(marker), resolved=1)), file=f)

        steps, batch, width = 2, 8, 128
        def run(enabled):
            out = self.root / ('enabled' if enabled else 'control')
            out.mkdir()
            cli = self.tiny_cli(out=out, steps=steps, batch=batch) + ['--strict_primary_split','--strict_split_seed','1','--strict_min_repos','3']
            if enabled:
                cli.append('--native_extra')
            consumed, rates, digests = [], [], []
            last_batch = None
            next_batch, opt_step, build_pool = T.StageLoader.next, T.OZ.ShardedInklingMuonH.step, T.build_pool

            def observe_next(loader, device):
                nonlocal last_batch
                last_batch = next_batch(loader, device)
                return last_batch

            def observe_step(opt, lr, adam_lr, *args, **kw):
                # Observe batches at real, clocked optimizer steps, not when a
                # row is queued or the unclocked warmup calls the optimizer.
                if T.clock._S is not None and T.clock._S.t_start is not None:
                    ids, _, _, _, cats, valid = last_batch
                    consumed.append(tuple(x.reshape(batch, width).clone() for x in (ids, cats, valid)))
                    rates.append((lr, adam_lr, kw['batch_mult']))
                return opt_step(opt, lr, adam_lr, *args, **kw)

            def audit_pool(path, tok, tagger, heldout):
                self.assertTrue(enabled, 'strict control ingested extra')
                self.assertEqual(path, self.train)
                self.assertEqual(set(heldout), split.held_repos)
                pool = build_pool(path, tok, tagger, heldout)
                self.assertEqual([(s.source, s.line, s.repo) for s in pool],
                                 [(src.relative_to(self.train).as_posix(), 2, 'donor_ok')])
                digests.append(T.pool_digest(pool))
                return pool

            with (patch.object(sys, 'argv', cli), patch.object(T.clock, '_S', None),
                  patch.object(torch.cuda, 'is_available', return_value=False),
                  patch.object(torch.cuda, 'manual_seed_all', return_value=None),
                  patch.object(torch.cuda, '_lazy_init', side_effect=AssertionError('GPU init')),
                  patch.object(T, 'build_pool', audit_pool), patch.object(T.StageLoader, 'next', observe_next),
                  patch.object(T.OZ.ShardedInklingMuonH, 'step', observe_step)):
                try:
                    T.main()
                finally:
                    if T.clock._S is not None:
                        T.clock._S.f.close()
            cfg = json.loads((out/'config.json').read_text())['train_summary']
            self.assertEqual((cfg['steps'], cfg['total_tokens']), (steps, steps*batch*width))
            self.assertEqual(len(consumed), steps)
            if enabled:
                extra = cfg['native_extra']
                self.assertRegex(extra['pool_digest'], r'^[0-9a-f]{64}$')
                self.assertEqual(digests, [extra['pool_digest']])
                self.assertEqual(extra['pool_sessions'], 1)
            else:
                self.assertNotIn('native_extra', cfg)
            return out, cfg, consumed, rates

        base, _, primary, base_rates = run(False)
        mixed, cfg, treatment, rates = run(True)
        for name in ('primary_split.json', 'custom_tok.json'):
            self.assertEqual((base/name).read_bytes(), (mixed/name).read_bytes(), name)
        audit = json.loads((base/'primary_split.json').read_text())
        self.assertEqual((audit['seed'], audit['min_repos'], audit['held_repos']), (1,3,sorted(split.held_repos)))
        self.assertEqual(len(audit['eval_retok']),3)
        self.assertEqual(base_rates, rates)
        tok = T.M.CopyTikTok.load(str(base/'custom_tok.json'))
        rows = synth = copy = 0
        for (old, oldcats, oldvalid), (new, cats, valid) in zip(primary, treatment):
            self.assertTrue(torch.equal(oldvalid, valid), 'changed optimizer target budget')
            for j in range(batch):
                self.assertIn('PPPP', tok.decode(old[j].tolist()))
                rendered = tok.decode(new[j].tolist())
                if 'ZZZZ' in rendered:
                    rows += 1
                    synth += int(((cats[j] == 6) & valid[j]).sum())
                    copy += int(((cats[j] == 7) & valid[j]).sum())
                else:
                    self.assertTrue(torch.equal(old[j], new[j]) and torch.equal(oldcats[j], cats[j]))
        self.assertGreater(rows, 0)
        self.assertGreater(synth, 0)
        self.assertGreater(copy, 0)
        extra = cfg['native_extra']
        self.assertEqual((extra['rows'], extra['tokens'], extra['synth_targets'], extra['copy_targets'],
                          extra['arg_targets']), (rows, rows*width, synth, copy, synth+copy))
        self.assertEqual(extra['candidates'], steps)  # one hashed lane per complete group of eight

    def test_trainer(self):
        split = self.freeze()
        # Held-only tokens must enter neither tokenizer training nor any actual model batch.
        for i,row in enumerate(self.rows):
            if split.repos[i] in split.held_repos:
                row['text'] = row['text'].replace('café', 'HOLDOUTCANARY'*3)
        self.render()
        cli = self.tiny_cli() + ['--strict_primary_split']
        calls = set()
        fit_offsets = self.offs[split.fit]
        retok_fit = None
        with ExitStack() as st:
            def wrap(name, check):
                orig = getattr(T, name)
                def hooked(*args, **kwargs):
                    calls.add(name); check(*args, **kwargs); return orig(*args, **kwargs)
                st.enter_context(patch.object(T, name, hooked))
            def checked_fit(toks, offs, dec, **kw): np.testing.assert_array_equal(offs, fit_offsets)
            wrap('fit_copy_tokenizer', checked_fit)
            orig = T.retokenize_corpus_parallel
            def retok(*a):
                nonlocal retok_fit
                result = orig(*a)
                _, fit, _, _ = split.project(result[2]); retok_fit = result[1][fit]
                return result
            st.enter_context(patch.object(T, 'retokenize_corpus_parallel', retok))
            for name,k in [('probe_corpus_adaptation',1), ('compute_prompt_hashes_and_shards',1),
                           ('compute_selection_plan',0), ('fit_bias',1)]:
                wrap(name, lambda *a, k=k, **kw: np.testing.assert_array_equal(a[k], retok_fit))
            def check_segs(toks, cats, segs, *a):
                for i,lo,hi,_ in segs:
                    self.assertTrue(i >= 0 and retok_fit[i,0] <= lo < hi <= retok_fit[i,1])
            wrap('assemble_and_tag_bin_fast', check_segs)
            def check_eval(model, tok, toks, cats, offsets, docs, **kw):
                self.assertEqual({split.repos[i] for i in docs}, split.held_repos)
                self.assertEqual(len(offsets), len(split.ids))
                for i in docs:
                    a,b = offsets[i]
                    self.assertIn('HOLDOUTCANARY', tok.decode(toks[a:b].tolist()))
            wrap('eval_static_val_bpb', check_eval)
            for name in ('AsyncMetadataScanner', 'pick_unseen_holdout_docs', '_filter_docs_with_args'):
                st.enter_context(patch.object(T, name, side_effect=AssertionError('strict used legacy fallback')))
            st.enter_context(patch.object(torch.cuda,'is_available', return_value=False))
            st.enter_context(patch.object(torch.cuda,'manual_seed_all', return_value=None))
            st.enter_context(patch.object(torch.cuda,'_lazy_init', side_effect=AssertionError('GPU init')))
            st.enter_context(patch.object(sys, 'argv', cli))
            T.main()
        self.assertEqual(len(calls), 7)
        audit = json.loads((self.out/'primary_split.json').read_text())
        self.assertEqual(audit['held_repos'], sorted(split.held_repos))
        self.assertEqual(audit['source_to_retok'], list(range(12)))
        cfg = json.loads((self.out/'config.json').read_text())['train_summary']
        self.assertEqual(cfg['steps'], 1)
        self.assertEqual(cfg['selection']['n_eval'], 2)
        self.assertTrue(0 < cfg['val_curve'][-1]['val_bpb'] < 99)


if __name__ == '__main__':
    unittest.main()
