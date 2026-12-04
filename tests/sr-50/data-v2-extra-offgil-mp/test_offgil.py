"""Verification suite for OffGILExtraWindowStream before any ABBA timing run."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np

HERE = Path(__file__).resolve().parent
RUNTIME = Path("/opt/start/data_ref")
TOK_CACHE = Path("/tmp/argweight50-scratch/tok.json")

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(RUNTIME))

import extra_stream as es
import offgil_stream as ogs
import train as tr


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class OffGILStreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert _sha256_file(RUNTIME / "train.py") == "468cad8f85f04e5fd7aa5982c8df2695d2ca933d5b627c564c69afe6383a7b95"
        assert _sha256_file(RUNTIME / "model.py") == "45ddb48bb88df1936218d9837157cab838a7b3ec556167609c84c1a614cb10fd"
        assert _sha256_file(RUNTIME / "extra_stream.py") == "afb09f76f98c7180cd93f31963a2f42610c2d694675984039b1e492ca67ce6b0"
        assert _sha256_file(TOK_CACHE) == "2aa59302a5ab2fb5a7c16fc770bbbdb09d28efb989302838a7c7d1aad1abf937"
        cls.tok = tr.M.CopyTikTok.load(str(TOK_CACHE))
        cls.tag = tr.ToolArgsTokenTagger(cls.tok)
        assert cls.tag.enabled
        cls.info = es.auto_discover_subsets("/data/train")

    def test_1_hygiene_proc_maps_and_clean_exit(self):
        fd_before = len(os.listdir("/proc/self/fd"))
        s = ogs.OffGILExtraWindowStream(
            es,
            "/data/train",
            self.tok,
            self.tag,
            rank=1,
            world=8,
            seed=31337,
            discovered_info=self.info,
            target_T=32768,
            n_workers=2,
            max_queue=20,
        )
        self.assertTrue(s.start())
        pids = [p.pid for p in s._procs]
        self.assertEqual(len(pids), 2)
        try:
            wins = []
            t0 = time.monotonic()
            while len(wins) < 4:
                self.assertLess(time.monotonic() - t0, 60.0)
                w = s.try_pop_window(32768)
                if w is None:
                    time.sleep(0.005)
                    continue
                wins.append(w)
            # Every worker initialized (bit 0 = 1) and zero heavy imports (bit 1 = 0)
            self.assertEqual(s.worker_hygiene_flags(), [1, 1])
            for pid in pids:
                maps_txt = Path(f"/proc/{pid}/maps").read_text(encoding="utf-8", errors="ignore").lower()
                self.assertNotIn("libtorch", maps_txt)
                self.assertNotIn("libcuda", maps_txt)
                self.assertNotIn("triton", maps_txt)
        finally:
            s.stop()
        # Clean exit bit (bit 2 = 4) set alongside ready=1, heavy=0 -> 5
        self.assertEqual(s.worker_hygiene_flags(), [5, 5])
        fd_after = len(os.listdir("/proc/self/fd"))
        self.assertEqual(fd_before, fd_after)

    def test_2_ordered_16_windows_and_counters_ranks_1_and_6(self):
        T = 32768
        for rank in (1, 6):
            ref = es.ExtraWindowStream(
                "/data/train",
                self.tok,
                self.tag,
                rank=rank,
                world=8,
                seed=31337,
                discovered_info=self.info,
                target_T=T,
                n_workers=1,
                max_queue=20,  # pauses at maxlen - 4 == 16 windows
            )
            cand = ogs.OffGILExtraWindowStream(
                es,
                "/data/train",
                self.tok,
                self.tag,
                rank=rank,
                world=8,
                seed=31337,
                discovered_info=self.info,
                target_T=T,
                n_workers=1,
                max_queue=20,
                slots_override=16,
                recycle_slots=False,
            )
            self.assertEqual(ref.schedule_summary(), cand.schedule_summary())
            ref.set_prob(0.37)
            cand.set_prob(0.37)
            ref_draws = [ref.should_use_extra() for _ in range(200)]
            cand_draws = [cand.should_use_extra() for _ in range(200)]
            self.assertEqual(ref_draws, cand_draws)

            self.assertTrue(ref.start())
            try:
                t0 = time.monotonic()
                while ref.wins_produced < 16:
                    self.assertLess(time.monotonic() - t0, 90.0)
                    time.sleep(0.005)
                # Let native worker settle at the top-of-loop len(_win_q) >= 16 check
                time.sleep(0.05)
                ref_prod_at_pause = ref.wins_produced
                ref_read = ref.docs_read
                ref_kept = ref.docs_kept
                ref_wins = []
                for _ in range(16):
                    w = ref.try_pop_window(T)
                    self.assertIsNotNone(w)
                    ref_wins.append(w)
            finally:
                ref.stop()

            # Match exact slot budget to ref_prod_at_pause (16 unless 16th doc double-emitted 17)
            if ref_prod_at_pause != 16:
                cand = ogs.OffGILExtraWindowStream(
                    es,
                    "/data/train",
                    self.tok,
                    self.tag,
                    rank=rank,
                    world=8,
                    seed=31337,
                    discovered_info=self.info,
                    target_T=T,
                    n_workers=1,
                    max_queue=20,
                    slots_override=ref_prod_at_pause,
                    recycle_slots=False,
                )
            self.assertTrue(cand.start())
            try:
                t0 = time.monotonic()
                while cand.wins_produced < ref_prod_at_pause:
                    self.assertLess(time.monotonic() - t0, 90.0)
                    time.sleep(0.005)
                # Give child 50ms to block cleanly on _acquire_slot() at top of loop before next doc
                time.sleep(0.05)
                cand_wins = []
                for _ in range(16):
                    w = cand.try_pop_window(T)
                    self.assertIsNotNone(w)
                    cand_wins.append(w)
            finally:
                cand.stop()

            self.assertEqual(cand.worker_hygiene_flags(), [5])
            self.assertEqual(cand.wins_produced, ref_prod_at_pause)
            self.assertEqual(cand.docs_read, ref_read)
            self.assertEqual(cand.docs_kept, ref_kept)
            self.assertEqual(cand.wins_popped, 16)

            cat_totals = np.zeros(9, dtype=np.int64)
            for idx, (rw, cw) in enumerate(zip(ref_wins, cand_wins)):
                r_ids, r_cats, r_elig = rw
                c_ids, c_cats, c_elig = cw
                self.assertEqual((c_ids.dtype, c_cats.dtype, c_elig.dtype), (np.int64, np.uint8, np.bool_))
                self.assertTrue(np.array_equal(r_ids, c_ids), f"rank={rank} win={idx} ids mismatch")
                self.assertTrue(np.array_equal(r_cats, c_cats), f"rank={rank} win={idx} cats mismatch")
                self.assertTrue(np.array_equal(r_elig, c_elig), f"rank={rank} win={idx} elig mismatch")
                cat_totals += np.bincount(c_cats[c_elig], minlength=9)
            # Sanity-check tool_args categories (6 synthesized, 7 copied, 8 source) are non-empty
            self.assertGreater(int(cat_totals[6]), 0)
            self.assertGreater(int(cat_totals[7]), 0)
            self.assertGreater(int(cat_totals[8]), 0)

    def test_3_set_target_T_transition_and_slot_conservation(self):
        s = ogs.OffGILExtraWindowStream(
            es,
            "/data/train",
            self.tok,
            self.tag,
            rank=1,
            world=8,
            seed=31337,
            discovered_info=self.info,
            target_T=16384,
            max_T=32768,
            n_workers=2,
            max_queue=20,  # 8 slots per worker = 16 total slots
        )
        self.assertTrue(s.start())
        try:
            # Wait until queue has buffered multiple 16K windows so frames sit unread on pipe/ring
            t0 = time.monotonic()
            while s.wins_produced < 12:
                self.assertLess(time.monotonic() - t0, 60.0)
                time.sleep(0.005)
            for _ in range(4):
                w = None
                while w is None:
                    self.assertLess(time.monotonic() - t0, 60.0)
                    w = s.try_pop_window(16384)
                    if w is None:
                        time.sleep(0.002)
                self.assertEqual(w[0].shape, (16384,))

            # Transition 16384 -> 32768 while 16K windows are queued / in flight
            s.set_target_T(32768)
            # Popping 24 (> 16 total slots) proves every slot credit was conserved & recycled!
            popped_32k = 0
            t1 = time.monotonic()
            while popped_32k < 24:
                self.assertLess(time.monotonic() - t1, 90.0)
                w = s.try_pop_window(32768)
                if w is None:
                    time.sleep(0.003)
                    continue
                self.assertEqual(w[0].shape, (32768,))
                self.assertEqual(w[1].shape, (32768,))
                self.assertEqual(w[2].shape, (32768,))
                popped_32k += 1
        finally:
            s.stop()
        self.assertEqual(s.worker_hygiene_flags(), [5, 5])

    def test_4_partial_startup_failure_reclaims_resources(self):
        fd_before = len(os.listdir("/proc/self/fd"))
        s = ogs.OffGILExtraWindowStream(
            es,
            "/data/train",
            self.tok,
            self.tag,
            rank=1,
            world=8,
            seed=31337,
            discovered_info=self.info,
            target_T=32768,
            n_workers=2,
            max_queue=20,
        )
        real_write = ogs.os.write
        spawned_pids = []
        call_n = {"n": 0}

        def flaky_write(fd, data):
            call_n["n"] += 1
            if len(s._procs) >= 2:
                spawned_pids[:] = [p.pid for p in s._procs]
                raise OSError("injected second-worker pipe write failure")
            return real_write(fd, data)

        ogs.os.write = flaky_write
        try:
            with self.assertRaises(OSError):
                s.start()
        finally:
            ogs.os.write = real_write

        self.assertEqual(len(spawned_pids), 2)
        self.assertEqual(len(s._procs), 0)
        for pid in spawned_pids:
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)
        fd_after = len(os.listdir("/proc/self/fd"))
        self.assertEqual(fd_before, fd_after)

    def test_5_parent_death_orphan_cleanup(self):
        holder_code = f"""
import json, os, sys, time
sys.path.insert(0, {str(HERE)!r})
sys.path.insert(0, {str(RUNTIME)!r})
import extra_stream as es, offgil_stream as ogs, train as tr
tok = tr.M.CopyTikTok.load({str(TOK_CACHE)!r})
tag = tr.ToolArgsTokenTagger(tok)
info = es.auto_discover_subsets('/data/train')
s = ogs.OffGILExtraWindowStream(es, '/data/train', tok, tag, rank=1, world=8, seed=31337, discovered_info=info, target_T=32768, n_workers=2, max_queue=20)
assert s.start()
got = 0
while got < 2:
    w = s.try_pop_window(32768)
    if w is None:
        time.sleep(0.005)
        continue
    got += 1
print(json.dumps({{"holder_pid": os.getpid(), "worker_pids": [p.pid for p in s._procs]}}), flush=True)
time.sleep(15.0)
s.stop()
"""
        holder = subprocess.Popen(
            [sys.executable, "-IB", "-c", holder_code],
            cwd="/tmp",
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        worker_pids = []
        try:
            line = holder.stdout.readline()
            if not line:
                self.fail(f"holder failed to start: {holder.stderr.read()}")
            meta = json.loads(line)
            self.assertEqual(meta["holder_pid"], holder.pid)
            worker_pids = meta["worker_pids"]
            self.assertEqual(len(worker_pids), 2)
            for wpid in worker_pids:
                os.kill(wpid, 0)  # alive before holder death

            # Kill ONLY the fixture-owned holder process with SIGKILL
            os.kill(holder.pid, signal.SIGKILL)
            holder.wait(timeout=5.0)

            deadline = time.monotonic() + 3.0
            alive = list(worker_pids)
            while alive and time.monotonic() < deadline:
                still = []
                for wpid in alive:
                    try:
                        os.kill(wpid, 0)
                        still.append(wpid)
                    except ProcessLookupError:
                        pass
                alive = still
                if alive:
                    time.sleep(0.05)
            self.assertEqual(alive, [], f"orphaned worker PIDs survived holder SIGKILL: {alive}")
        finally:
            if holder.poll() is None:
                holder.kill()
                holder.wait()
            for wpid in worker_pids:
                try:
                    os.kill(wpid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            if holder.stdout:
                holder.stdout.close()
            if holder.stderr:
                holder.stderr.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
