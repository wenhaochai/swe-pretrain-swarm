"""Synthetic evidence only. No job, shared index or official result is written."""
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

SCRIPT = Path(__file__).with_name('report_pair.py')
spec = importlib.util.spec_from_file_location('pair_report', SCRIPT)
pair = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pair)


def synthetic(sha, job, bpb):
    n = dict(ok=True, error=None, mode='speedrun', reached=False, over_budget=False, killed=False,
             test_time_adaptation=False, roundtrip_check=True, offsets_check=True, causal_check=True,
             stateless_check=True, dev_bpb_tool_args=bpb, dev_bpb=.33, dev_bpb_reply=.41,
             dev_bpb_tool_call=.4, train_wall_seconds=841., score_seconds=58., total_seconds=900.,
             wall_seconds=965., steps=1000)
    row = dict(kind='auto_train', agent='sr-50', id=f'synthetic/{job}', numbers=n, files=[dict(sha256=sha)],
               source=dict(run='synthetic', job=job, grant='train', digest='sha256:' + sha))
    seed = {k: n[k] for k in (*pair.BPBS, *pair.CHECKS, *pair.TIMES[:3], 'steps', 'killed',
                               'over_budget', 'test_time_adaptation')}
    seed.update(seed=3, exit_code=0, dev_access=[], clock_seconds=810., wall_seconds=841.)
    returned = {k: n[k] for k in (*pair.BPBS, *pair.TIMES, 'ok', 'error', 'mode', 'killed',
                                   'over_budget', 'causal_check', 'roundtrip_check')}
    returned.update(submission_sha256=sha, seeds={'3': seed})
    return row, dict(kind='status', job=job, state='completed', returned=returned)


class ReportTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        arms = [synthetic(sha, i, .21 - .03 * i) for i, (_, sha) in enumerate(pair.ARMS.values())]
        self.rows, self.results = map(list, zip(*arms))

    def run_report(self, expected):
        index = self.dir / 'index.jsonl'
        index.write_text(''.join(json.dumps(r) + '\n' for r in self.rows))
        cmd = ['--index', str(index)]
        for key, result in zip(pair.ARMS, self.results):
            if result is not None:
                dest = self.dir / f'{key}.json'
                dest.write_text(json.dumps(result))
                cmd.extend([f'--{key}-result', str(dest)])
        out = io.StringIO()
        with redirect_stdout(out):
            code = pair.main(cmd)
        self.assertEqual(code, {'matched': 0, 'missing': 1, 'failed': 2}[expected], out.getvalue())
        report = json.loads(out.getvalue())
        self.assertEqual(report['status'], expected)
        self.assertEqual('treatment_minus_control_dev_bpb_tool_args' in report, expected == 'matched')
        return report

    def test_inclusive_limit_and_ranked_metric(self):
        self.results[0] = self.results[0]['returned']  # both saved forms
        self.results[0]['train_log_tail'] = '[done] ensemble=1 total_steps=1000 total_toks=0.123B wall=840.0s'
        r = self.run_report('matched')
        self.assertAlmostEqual(r['treatment_minus_control_dev_bpb_tool_args'], -.03)
        self.assertEqual(r['control']['training_tokens_billions_rounded'], '0.123')
        self.assertIsNone(r['treatment']['training_tokens_billions_rounded'])
        for arm in pair.ARMS:
            self.assertEqual([r[arm][k] for k in pair.TIMES], [841, 58, 900, 965])
            self.assertEqual(r[arm]['seed'], 3)
            self.assertIsNone(r[arm]['training_tokens'])

    def test_missing_is_not_failed(self):
        self.rows.pop()
        self.results[1] = None
        self.assertEqual(self.run_report('missing')['control']['status'], 'valid')
        self.results[0] = None
        self.assertIn('seed', self.run_report('missing')['control']['reason'])
        self.rows[0]['numbers'].update(ok=False, error='synthetic scoring failure')
        r = self.run_report('failed')
        self.assertEqual((r['control']['status'], r['treatment']['status']), ('failed', 'missing'))

    def test_unofficial_and_ambiguous(self):
        self.rows.append(self.rows[0])
        self.run_report('failed')
        self.rows.pop()
        self.rows[0]['kind'] = 'ablation'
        self.results[0] = None
        self.run_report('missing')

    def test_peer_copy_is_not_an_own_control(self):
        peer = dict(self.rows[0], agent='sr-99')
        self.rows.append(peer)
        self.run_report('matched')  # peer copy does not make our own result ambiguous
        self.rows.pop(0)
        self.results[0] = None
        self.assertEqual(self.run_report('missing')['control']['status'], 'missing')
        del peer['agent']
        self.run_report('missing')

    def test_previous_argweight_is_not_shortboost(self):
        old = 'b64d8922ab3db96baf71d3d3de47640f72ed00f0485dd39894b58ab923fda5ae'
        row, result = synthetic(old, 7, .01)
        treatment = self.rows.pop()
        self.rows.append(row)
        self.results[1] = None
        report = self.run_report('missing')
        self.assertEqual(report['control']['status'], 'valid')
        self.assertEqual(report['treatment']['status'], 'missing')
        self.rows.append(treatment)
        # Even with a matching index row and job, the old payload is not this treatment.
        result['job'] = treatment['source']['job']
        self.results[1] = result
        self.assertIn('archive mismatch', self.run_report('failed')['treatment']['reason'])

    def test_archive_evidence(self):
        self.results.reverse()
        self.run_report('failed')
        self.results.reverse()
        self.rows[1]['files'] = self.rows[0]['files']
        self.run_report('failed')

    def test_validity_and_budget(self):
        n = self.rows[0]['numbers']
        for key, invalid in [('total_seconds', 900.00001), ('dev_bpb_tool_args', float('nan')),
                             ('dev_bpb_tool_args', True), ('ok', 1), ('error', 'failure'),
                             ('arch_valid', False), ('audit_compliant', False), ('killed', True),
                             ('over_budget', True), ('test_time_adaptation', True),
                             *((k, False) for k in pair.CHECKS)]:
            with self.subTest(key=key):
                original = n.copy()
                n[key] = invalid
                self.run_report('failed')
                n.clear()
                n.update(original)
        del n['offsets_check']
        self.run_report('failed')

    def test_seed_and_result_consistency(self):
        s = self.results[0]['returned']['seeds']
        s['4'] = s.pop('3')
        self.run_report('failed')  # seed key vs inner value
        s['4']['seed'] = 4
        self.assertIn('different seeds', self.run_report('failed')['reason'])
        s['3'] = dict(s['4'], seed=3)
        self.run_report('failed')  # multiple seeds
        del s['4']
        s['3']['stateless_check'] = False
        self.run_report('failed')
        s['3']['stateless_check'] = True
        self.results[0]['returned']['score_seconds'] += 1
        self.run_report('failed')

    def test_local_archive_and_reference_pins(self):
        for name, _ in pair.ARMS.values():
            dest = self.dir / 'sr-50' / name
            dest.mkdir(parents=True)
            for f in ('attempt.json', 'submission.tar.gz'):
                shutil.copyfile(pair.ROOT / 'sr-50' / name / f, dest / f)
        p = dest / 'attempt.json'
        attempt = json.loads(p.read_bytes())
        for key, invalid, error in [('branch', 'sr-50/data-inkref15-argweight', 'branch'),
                                    ('control_sha256', pair.ARMS['treatment'][1], 'control pin')]:
            with self.subTest(key=key):
                p.write_text(json.dumps({**attempt, key: invalid}))
                with self.assertRaisesRegex(ValueError, error):
                    pair.check_pins(self.dir)
        attempt['reference']['version'] = 'v2'
        p.write_text(json.dumps(attempt))
        with self.assertRaisesRegex(ValueError, 'references'):
            pair.check_pins(self.dir)
        (dest / 'submission.tar.gz').write_bytes(b'not the pinned archive')
        with self.assertRaisesRegex(ValueError, 'identity'):
            pair.check_pins(self.dir)


if __name__ == '__main__':
    unittest.main()
