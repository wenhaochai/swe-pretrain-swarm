"""Hermetic dry-run, negative-path, and post-preflight revalidation tests for dispatch.py."""
import argparse
import hashlib
import importlib.util
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
DISPATCH_PATH = HERE / 'dispatch.py'
REAL_CONTROL_ARCHIVE = Path('/workspace/data-v2-control15-t795/sr-50/data-v2-control15-t795/submission.tar.gz')
REAL_SMOKE_ARCHIVE = Path('/workspace/data-v2-control15-smoke/sr-50/data-v2-control15-smoke/submission.tar.gz')
JOB1_SHA = '1111111111111111111111111111111111111111111111111111111111111111'


def load_dispatch():
    spec = importlib.util.spec_from_file_location('dispatch_under_test', DISPATCH_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_smoke_dispatch():
    spec = importlib.util.spec_from_file_location('smoke_dispatch_under_test', HERE / 'dispatch_smoke.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_wrapper():
    spec = importlib.util.spec_from_file_location('wrapper_under_test', HERE / 'preflight_archive.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_exec(path: Path, body: str):
    path.write_text('#!' + sys.executable + ' -IB\n' + textwrap.dedent(body))
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


class DispatchIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.control_bytes = REAL_CONTROL_ARCHIVE.read_bytes()
        cls.base_tmp = tempfile.TemporaryDirectory(dir='/tmp')
        base = Path(cls.base_tmp.name)

        # Build a hermetic bare origin + checkout matching COMMIT? Wait: commit hash in git depends on tree/meta,
        # so copy git metadata from /workspace/data-v2-control15 into an isolated repo + bare origin at exact COMMIT!
        cls.origin = base / 'origin.git'
        subprocess.run(['git', 'clone', '--bare', '--quiet', '/workspace/data-v2-control15-t795', str(cls.origin)], check=True)
        mod = load_dispatch()
        subprocess.run(
            ['git', '-C', str(cls.origin), 'update-ref', 'refs/heads/' + mod.BRANCH, mod.COMMIT],
            check=True,
        )

    @classmethod
    def tearDownClass(cls):
        cls.base_tmp.cleanup()

    def make_env(self):
        td = tempfile.TemporaryDirectory(dir='/tmp')
        self.addCleanup(td.cleanup)
        root = Path(td.name)
        w = root / 'workspace'
        w.mkdir()
        (w / '.agent_id').write_text('sr-50\n')
        (w / 'sr50-inkref15-preflight-launch-receipt.json').write_text(
            json.dumps({'kind': 'call', 'job': 3}) + '\n'
        )
        (w / 'sr50-job1-terminal.json').write_text(
            json.dumps({'returned': {'submission_sha256': JOB1_SHA}}) + '\n'
        )

        repo = w / 'data-v2-control15-t795'
        subprocess.run(['git', 'clone', '--quiet', str(self.origin), str(repo)], check=True)
        subprocess.run(['git', '-C', str(repo), 'checkout', '--quiet', '-B', 'sr-50/data-v2-control15-t795', '0cba9762bbf6879e4855f13399a156586ac352e0'], check=True)
        archive = repo / 'sr-50/data-v2-control15-t795/submission.tar.gz'

        ann_file = root / 'ANNOUNCEMENTS.md'
        ann_file.write_bytes(Path('/task_live/ANNOUNCEMENTS.md').read_bytes())

        index_file = root / 'index.jsonl'
        index_file.write_text(
            json.dumps({
                'agent': 'sr-50',
                'source': {'run': 'run-live-1', 'job': 1, 'digest': 'sha256:' + JOB1_SHA},
            }) + '\n'
        )

        smoke = {'submission_sha256': load_dispatch().SMOKE_SHA, 'ok': True, 'error': None, 'log_tail': 'fixture smoke passed'}
        (w / 'sr50-v2-control15-smoke-launch-receipt.json').write_text(json.dumps({'kind':'call','job':4}))
        state_file = root / 'ctl_state.json'
        state_file.write_text(json.dumps({
            'status': {'kind': 'status', 'job': 3, 'state': 'completed'},
            'smoke': {'kind':'status','job':4,'state':'completed','returned':smoke},
            'status_rc': 0,
            'call': {'kind': 'call', 'job': 5},
            'calls_log': [],
        }))
        ctl = root / 'fake_sandboxctl.py'
        write_exec(ctl, f"""
            import json, sys
            from pathlib import Path
            st_path = Path({str(state_file)!r})
            st = json.loads(st_path.read_text())
            st['calls_log'].append(sys.argv[1:])
            st_path.write_text(json.dumps(st))
            if sys.argv[1:3] == ['status', '3']:
                sys.stdout.write(json.dumps(st['status']) + '\\n')
                raise SystemExit(st['status_rc'])
            if sys.argv[1:3] == ['status', '4']:
                print(json.dumps(st['smoke']))
                raise SystemExit(0)
            if sys.argv[1:3] == ['call', 'train']:
                sys.stdout.write(json.dumps(st['call']) + '\\n')
                raise SystemExit(0)
            raise SystemExit(99)
        """)

        wrap_state = root / 'wrap_state.json'
        wrap_state.write_text(json.dumps({
            'invocations': [],
            'verify_fail_on_call': None,
            'full_rc': 0,
            'full_msg': 'RESULT PASS: 10 pass, 0 fail , 0 skip\n',
            'hook': None,
        }))
        wrapper = root / 'fake_preflight_archive.py'
        write_exec(wrapper, f"""
            import fcntl, json, sys
            from pathlib import Path
            ws_path = Path({str(wrap_state)!r})
            ws = json.loads(ws_path.read_text())
            args = sys.argv[1:]
            verify_only = False
            if args and args[0] == '--verify-pins':
                verify_only = True
                args = args[1:]
            if len(args) != 1:
                raise SystemExit('usage: preflight_archive.py [--verify-pins] ARCHIVE')
            ws['invocations'].append({{'verify_only': verify_only, 'archive': args[0], 'flags': sys.flags.isolated and sys.flags.dont_write_bytecode}})
            call_no = len(ws['invocations'])
            ws_path.write_text(json.dumps(ws))

            # Verify slot lock is held continuously by parent dispatch.py!
            lock_path = Path({str(w / 'sr50-gain-slot.lock')!r})
            with lock_path.open('a') as lf:
                try:
                    fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    raise SystemExit('HOLD: slot lock was NOT held during wrapper execution')

            if verify_only:
                if ws['verify_fail_on_call'] == call_no:
                    raise SystemExit('HOLD: unreviewed preflight or archive')
                raise SystemExit(0)

            hook = ws.get('hook')
            if hook == 'mutate_ann':
                Path({str(ann_file)!r}).write_text('owner updated announcements during preflight\\n')
            elif hook == 'mutate_archive':
                p = Path(args[0])
                p.write_bytes(p.read_bytes()[:-1] + bytes([p.read_bytes()[-1] ^ 1]))
            elif hook == 'index_duplicate':
                idx = Path({str(index_file)!r})
                with idx.open('a') as f:
                    f.write(json.dumps({{'agent': 'sr-50', 'source': {{'run': 'run-live-1', 'job': 2, 'digest': 'sha256:' + {load_dispatch().ARCHIVE_SHA!r}}}}}) + '\\n')
            elif hook == 'index_successor':
                idx = Path({str(index_file)!r})
                with idx.open('a') as f:
                    f.write(json.dumps({{'agent': 'sr-50', 'source': {{'run': 'run-live-1', 'job': 4, 'digest': 'sha256:other'}}}}) + '\\n')
            elif hook == 'orphan_intent':
                Path({str(w / 'sr50-rogue-launch-intent.json')!r}).write_text('{{}}\\n')
            elif hook == 'successor_receipt':
                Path({str(w / 'sr50-rogue-launch-receipt.json')!r}).write_text(json.dumps({{'job': 4}}) + '\\n')
            elif hook == 'restart_status':
                st_path = Path({str(state_file)!r})
                st = json.loads(st_path.read_text())
                st['status'] = {{'kind': 'error', 'message': 'unknown job 3'}}
                st['status_rc'] = 2
                st_path.write_text(json.dumps(st))

            if ws['full_rc'] != 0:
                sys.stderr.write(ws['full_msg'])
                raise SystemExit(ws['full_rc'])
            sys.stdout.write(ws['full_msg'])
        """)

        mod = load_dispatch()
        mod.SMOKE_RESULT_SHA = mod.sha(json.dumps(smoke,sort_keys=True,separators=(',',':')).encode())
        mod.W = w
        mod.REPO = repo
        mod.CTL = str(ctl)
        mod.ANN_FILE = ann_file
        mod.INDEX = index_file
        mod.WRAPPER = wrapper
        mod.INTENT = w / 'sr50-v2-control15-launch-intent.json'
        mod.RECEIPT = w / 'sr50-v2-control15-launch-receipt.json'

        return {
            'root': root,
            'w': w,
            'repo': repo,
            'archive': archive,
            'ann_file': ann_file,
            'index_file': index_file,
            'state_file': state_file,
            'wrap_state': wrap_state,
            'mod': mod,
        }

    def make_args(self, env, launch=False, archive=None, commit=None, sha=None):
        mod = env['mod']
        return argparse.Namespace(
            archive=str(env['archive']) if archive is None else archive,
            commit=mod.COMMIT if commit is None else commit,
            sha=mod.ARCHIVE_SHA if sha is None else sha,
            launch=launch,
        )

    def test_live_pins_and_real_wrapper_verify_pins(self):
        mod = load_dispatch()
        wmod = load_wrapper()
        self.assertEqual(mod.ANN, '75234619ad9c12c52fad05ed6b69a2bf1a3944a37221ed63e4bbb8c3ee6effb3')
        self.assertEqual(hashlib.sha256(Path('/task_live/ANNOUNCEMENTS.md').read_bytes()).hexdigest(), mod.ANN)
        self.assertEqual(hashlib.sha256(Path('/opt/start/data_ref/DATA_TRACK.md').read_bytes()).hexdigest(), mod.TRACK)
        self.assertEqual(wmod.PIN, '86db3474fc78e58f2c9d2ce8415816225854cde37063412807fab495f351030e')
        self.assertEqual(hashlib.sha256(wmod.TOOL.read_bytes()).hexdigest(), wmod.PIN)
        self.assertEqual(hashlib.sha256(wmod.API.read_bytes()).hexdigest(), wmod.API_PIN)
        self.assertEqual(hashlib.sha256(Path('/task/nanotb/score.py').read_bytes()).hexdigest(), wmod.SCORE_PIN)
        # Real container-baked scorer matches SCORE_PIN and can prepare an isolated dump=None compat root.
        p = subprocess.run(
            [sys.executable, '-IB', str(HERE / 'preflight_archive.py'), '--verify-pins', str(REAL_CONTROL_ARCHIVE)],
            cwd='/tmp', capture_output=True, text=True,
        )
        self.assertEqual(p.returncode, 0, p.stderr)

        with tempfile.TemporaryDirectory(dir='/tmp') as td:
            compat = wmod.prepare_nanotb_root(Path('/task'), td)
            self.assertTrue(wmod.score_run_accepts_dump(compat))
            orig_score = Path('/task/nanotb/score.py').read_text(encoding='utf-8')
            compat_score = (compat / 'nanotb/score.py').read_text(encoding='utf-8')
            self.assertEqual(compat_score, orig_score.replace(wmod.SCORE_SIG_OLD, wmod.SCORE_SIG_NEW, 1))

            stale_root = Path(td) / 'stale_root'
            (stale_root / 'nanotb').mkdir(parents=True)
            (stale_root / 'nanotb/score.py').write_text(
                'def run(submission, ckpt, sessions, out, gpus=8, stateless=False, tta=False):\n    return {}\n'
            )
            with self.assertRaises(SystemExit) as ctx:
                wmod.verify_pins(self.control_bytes, root=stale_root)
            self.assertEqual(str(ctx.exception), 'HOLD: mounted score.run lacks dump keyword')

            ok_root = Path(td) / 'ok_root'
            (ok_root / 'nanotb').mkdir(parents=True)
            (ok_root / 'nanotb/score.py').write_text(
                'def run(submission, ckpt, sessions, out, gpus=8, stateless=False, tta=False, dump=None):\n    return {}\n'
            )
            self.assertEqual(wmod.verify_pins(self.control_bytes, root=ok_root), mod.ARCHIVE_SHA)
            with self.assertRaises(SystemExit) as ctx:
                wmod.verify_pins(b'not-a-reviewed-archive', root=ok_root)
            self.assertEqual(str(ctx.exception), 'HOLD: unreviewed preflight or archive')

            # Verify run() passes the exact same --nanotb-root to TOOL and strips ambient NANOTB_ROOT.
            fake_tool = Path(td) / 'fake_preflight.py'
            tool_log = Path(td) / 'tool_inv.json'
            fake_tool.write_text(
                'import json, os, sys\n'
                f'open({str(tool_log)!r}, "w").write(json.dumps({{"argv": sys.argv[1:], "env_root": os.environ.get("NANOTB_ROOT")}}))\n'
                'print("RESULT PASS: 10 pass, 0 fail , 0 skip")\n'
            )
            wmod.TOOL = fake_tool
            wmod.PIN = hashlib.sha256(fake_tool.read_bytes()).hexdigest()
            prev_env = os.environ.get('NANOTB_ROOT')
            os.environ['NANOTB_ROOT'] = '/tmp/rogue-nanotb-root'
            try:
                with redirect_stdout(io.StringIO()):
                    wmod.run(self.control_bytes, verify_only=False, root=ok_root)
            finally:
                if prev_env is None:
                    os.environ.pop('NANOTB_ROOT', None)
                else:
                    os.environ['NANOTB_ROOT'] = prev_env
            rec = json.loads(tool_log.read_text())
            self.assertIn('--nanotb-root', rec['argv'])
            idx = rec['argv'].index('--nanotb-root')
            self.assertEqual(rec['argv'][idx + 1], str(ok_root))
            self.assertIsNone(rec['env_root'])

    def test_check_mode_dry_run_skips_costly_preflight_and_train(self):
        env = self.make_env()
        mod = env['mod']
        buf = io.StringIO()
        with redirect_stdout(buf):
            mod.main(self.make_args(env, launch=False))
        self.assertIn('Verified v2 control; no call in check mode.', buf.getvalue())
        self.assertFalse(mod.INTENT.exists())
        self.assertFalse(mod.RECEIPT.exists())
        inv = json.loads(env['wrap_state'].read_text())['invocations']
        self.assertEqual([x['verify_only'] for x in inv], [True])
        st = json.loads(env['state_file'].read_text())
        self.assertEqual(st['calls_log'], [['status', '3'], ['status','4']])

    def test_ineligible_launch_never_runs_costly_preflight(self):
        # 1) Job 3 still queued
        env = self.make_env()
        st = json.loads(env['state_file'].read_text())
        st['status'] = {'kind': 'status', 'job': 3, 'state': 'queued'}
        env['state_file'].write_text(json.dumps(st))
        with self.assertRaises(SystemExit) as ctx:
            env['mod'].main(self.make_args(env, launch=True))
        self.assertEqual(str(ctx.exception), 'HOLD: job 3 is queued')
        self.assertEqual(json.loads(env['wrap_state'].read_text())['invocations'], [])
        self.assertFalse(env['mod'].INTENT.exists())

        # 2) Announcement pin mismatch
        env = self.make_env()
        env['ann_file'].write_text('changed\n')
        with self.assertRaises(SystemExit) as ctx:
            env['mod'].main(self.make_args(env, launch=True))
        self.assertEqual(str(ctx.exception), 'HOLD: review owner/reference change')
        self.assertEqual(json.loads(env['wrap_state'].read_text())['invocations'], [])

        # 3) Duplicate archive or successor in index.jsonl
        env = self.make_env()
        with env['index_file'].open('a') as f:
            f.write(json.dumps({'agent': 'sr-50', 'source': {'run': 'run-live-1', 'job': 4, 'digest': 'sha256:abc'}}) + '\n')
        with self.assertRaises(SystemExit) as ctx:
            env['mod'].main(self.make_args(env, launch=True))
        self.assertEqual(str(ctx.exception), 'HOLD: already indexed control or successor')
        self.assertEqual(json.loads(env['wrap_state'].read_text())['invocations'], [])

        # 4) Fast --verify-pins failure blocks before costly full preflight
        env = self.make_env()
        ws = json.loads(env['wrap_state'].read_text())
        ws['verify_fail_on_call'] = 1
        env['wrap_state'].write_text(json.dumps(ws))
        with self.assertRaises(SystemExit) as ctx:
            env['mod'].main(self.make_args(env, launch=True))
        self.assertEqual(str(ctx.exception), 'HOLD: preflight wrapper failed')
        inv = json.loads(env['wrap_state'].read_text())['invocations']
        self.assertEqual(len(inv), 1)
        self.assertTrue(inv[0]['verify_only'])

        # 5) Outside-repo archive blocked before preflight
        env = self.make_env()
        outside = env['root'] / 'outside.tar.gz'
        outside.write_bytes(self.control_bytes)
        with self.assertRaises(ValueError):
            env['mod'].main(self.make_args(env, launch=True, archive=str(outside)))
        self.assertEqual(json.loads(env['wrap_state'].read_text())['invocations'], [])

    def test_missing_failed_unrelated_or_unreviewed_smoke_blocks_launch(self):
        for case, why in [('missing','missing control smoke receipt'), ('failed','smoke did not pass unscored'),
                          ('unrelated','smoke archive mismatch'), ('unreviewed','review smoke log and pin result')]:
            with self.subTest(case=case):
                env = self.make_env()
                mod = env['mod']
                st = json.loads(env['state_file'].read_text())
                if case == 'missing':
                    (env['w'] / 'sr50-v2-control15-smoke-launch-receipt.json').unlink()
                elif case == 'failed':
                    st['smoke']['returned']['ok'] = False
                elif case == 'unrelated':
                    st['smoke']['returned']['submission_sha256'] = JOB1_SHA
                else:
                    mod.SMOKE_RESULT_SHA = None
                env['state_file'].write_text(json.dumps(st))
                with self.assertRaises(SystemExit) as ctx:
                    mod.main(self.make_args(env, launch=True))
                self.assertEqual(str(ctx.exception), 'HOLD: ' + why)
                self.assertEqual(json.loads(env['wrap_state'].read_text())['invocations'], [])
                self.assertFalse(mod.INTENT.exists())
                self.assertFalse(mod.RECEIPT.exists())

    def test_smoke_dispatch_inspect_and_real_wrapper_pins(self):
        smod = load_smoke_dispatch()
        wmod = load_wrapper()
        smoke_bytes = REAL_SMOKE_ARCHIVE.read_bytes()
        smod.inspect(smoke_bytes)
        with self.assertRaises(SystemExit):
            smod.inspect(self.control_bytes)
        with self.assertRaises(SystemExit):
            load_dispatch().inspect(smoke_bytes)
        p = subprocess.run(
            [sys.executable, '-IB', str(HERE / 'preflight_archive.py'), '--verify-pins', str(REAL_SMOKE_ARCHIVE)],
            cwd='/tmp', capture_output=True, text=True,
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        with tempfile.TemporaryDirectory(dir='/tmp') as td:
            stale_root = Path(td) / 'stale_root'
            (stale_root / 'nanotb').mkdir(parents=True)
            (stale_root / 'nanotb/score.py').write_text(
                'def run(submission, ckpt, sessions, out, gpus=8, stateless=False, tta=False):\n    return {}\n'
            )
            with self.assertRaises(SystemExit) as ctx:
                wmod.verify_pins(smoke_bytes, root=stale_root)
            self.assertEqual(str(ctx.exception), 'HOLD: mounted score.run lacks dump keyword')
            ok_root = Path(td) / 'ok_root'
            (ok_root / 'nanotb').mkdir(parents=True)
            (ok_root / 'nanotb/score.py').write_text(
                'def run(submission, ckpt, sessions, out, gpus=8, stateless=False, tta=False, dump=None):\n    return {}\n'
            )
            self.assertEqual(wmod.verify_pins(smoke_bytes, root=ok_root), smod.ARCHIVE_SHA)

    def test_existing_receipt_short_circuits_without_preflight_or_call(self):
        env = self.make_env()
        env['mod'].RECEIPT.write_text('{"kind":"call","job":4}\n')
        buf = io.StringIO()
        with redirect_stdout(buf):
            env['mod'].main(self.make_args(env, launch=True))
        self.assertIn('Existing receipt; no call:', buf.getvalue())
        self.assertEqual(json.loads(env['wrap_state'].read_text())['invocations'], [])
        self.assertEqual(json.loads(env['state_file'].read_text())['calls_log'], [])

    def test_full_preflight_failure_aborts_before_intent_or_call(self):
        env = self.make_env()
        ws = json.loads(env['wrap_state'].read_text())
        ws['full_rc'] = 1
        ws['full_msg'] = 'HOLD: owner preflight did not pass all 10 checks (exit 1)\n'
        env['wrap_state'].write_text(json.dumps(ws))
        with self.assertRaises(SystemExit) as ctx:
            env['mod'].main(self.make_args(env, launch=True))
        self.assertEqual(str(ctx.exception), 'HOLD: preflight wrapper failed')
        self.assertFalse(env['mod'].INTENT.exists())
        self.assertFalse(env['mod'].RECEIPT.exists())
        self.assertEqual(json.loads(env['state_file'].read_text())['calls_log'], [['status', '3'], ['status','4']])

    def test_post_preflight_revalidation_catches_midflight_drift_under_same_lock(self):
        cases = [
            ('mutate_ann', None, 'HOLD: review owner/reference change'),
            ('mutate_archive', None, 'HOLD: archive digest/size'),
            ('index_duplicate', None, 'HOLD: already indexed control or successor'),
            ('index_successor', None, 'HOLD: already indexed control or successor'),
            ('orphan_intent', None, 'HOLD: orphan intent: sr50-rogue-launch-intent.json'),
            ('successor_receipt', None, 'HOLD: unexpected successor receipt'),
            ('restart_status', None, 'HOLD: unexpected direct status'),
            (None, 3, 'HOLD: preflight wrapper failed'),
        ]
        for hook, verify_fail_call, expected_hold in cases:
            with self.subTest(hook=hook, verify_fail_call=verify_fail_call):
                env = self.make_env()
                ws = json.loads(env['wrap_state'].read_text())
                ws['hook'] = hook
                ws['verify_fail_on_call'] = verify_fail_call
                env['wrap_state'].write_text(json.dumps(ws))
                with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as ctx:
                    env['mod'].main(self.make_args(env, launch=True))
                self.assertEqual(str(ctx.exception), expected_hold)
                self.assertFalse(env['mod'].INTENT.exists())
                self.assertFalse(env['mod'].RECEIPT.exists())
                calls = json.loads(env['state_file'].read_text())['calls_log']
                self.assertTrue(all(c != ['call', 'train', str(env['archive'].resolve())] for c in calls))
                inv = json.loads(env['wrap_state'].read_text())['invocations']
                # Full preflight ran exactly once (verify_only=False on call #2), never recursively re-entered.
                self.assertEqual([x['verify_only'] for x in inv[:2]], [True, False])
                self.assertTrue(all(x['flags'] for x in inv))

    def test_hermetic_launch_sequence_orders_precheck_preflight_postcheck_intent_call(self):
        env = self.make_env()
        buf = io.StringIO()
        with redirect_stdout(buf):
            env['mod'].main(self.make_args(env, launch=True))
        inv = json.loads(env['wrap_state'].read_text())['invocations']
        self.assertEqual([x['verify_only'] for x in inv], [True, False, True])
        self.assertTrue(all(x['flags'] for x in inv))
        calls = json.loads(env['state_file'].read_text())['calls_log']
        self.assertEqual(calls, [['status', '3'], ['status','4'], ['status', '3'], ['status','4'], ['call', 'train', str(env['archive'].resolve())]])
        self.assertTrue(env['mod'].INTENT.exists())
        self.assertTrue(env['mod'].RECEIPT.exists())
        self.assertEqual(json.loads(env['mod'].RECEIPT.read_text()), {'kind': 'call', 'job': 5})


if __name__ == '__main__':
    unittest.main()
