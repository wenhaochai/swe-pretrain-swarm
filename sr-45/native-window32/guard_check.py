"""Inject rank-zero failures on a TRAIN-only fixture; use two loopback Gloo workers."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
ERROR_PHASE = {"setup": "pre-CUDA setup", "plan": "initial selection plan", "save": "final checkpoint",
               "clock-init": "clock initialization", "clock-read": "clock total"}


def worker(mode, args):
    sys.path.insert(0, str(HERE / "recipe"))
    import train

    def fail(*a, **kw):
        raise RuntimeError(f"injected {mode} failure")

    join = train.AsyncMetadataScanner.try_join

    def poll(self, max_wait_s=0., force_kill=False):
        if not force_kill and max_wait_s == .05:
            return None, .05, "running"
        if not force_kill and max_wait_s == .25:
            if mode == "handoff":
                fail()
            return None, .25, "unavailable"
        return join(self, max_wait_s, force_kill)

    train.AsyncMetadataScanner.try_join = poll
    rank = int(os.environ["RANK"])
    if rank == 0:
        if mode == "pmi":
            train.CI.factors = fail
        elif mode == "setup":
            train.fit_copy_tokenizer = fail
        elif mode == "plan":
            train.compute_selection_plan = fail
        elif mode == "clock-init":
            train.clock.init = fail
        elif mode == "clock-read":
            train.clock.total = fail
        elif mode == "save":
            train.torch.save = fail
    sys.argv = [sys.argv[0], *args]
    try:
        train.main()
    except RuntimeError as exc:
        expected = f"rank-0 {ERROR_PHASE.get(mode)} failed"
        if mode != "clock-read":
            expected += f": RuntimeError('injected {mode} failure')"
        if mode not in ERROR_PHASE or str(exc) != expected:
            raise
        print(f"rank={rank} saw {mode} error", flush=True)
    else:
        assert mode not in ERROR_PHASE, mode


def check(data):
    import torch

    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", GLOO_SOCKET_IFNAME="lo", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", RAYON_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
    assert (data / "train" / "offsets.npy").is_file()
    baseline = None
    with tempfile.TemporaryDirectory() as td:
        for mode in ("unavailable", "handoff", "pmi", "setup", "plan", "save", "clock-init", "clock-read"):
            out = Path(td) / mode
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            cmd = [sys.executable, "-IB", "-m", "torch.distributed.run", "--rdzv-backend=static",
                   "--master-addr=127.0.0.1", f"--master-port={port}", "--nproc-per-node=2",
                   "--no-python", sys.executable, "-IB", __file__, "worker", mode, "--data", str(data), "--out", str(out),
                   "--seed", "0", "--max_steps", "8", "--seq_len", "512", "--batch", "2", "--hidden", "64", "--inter", "160",
                   "--layers", "6", "--heads", "4", "--kv_heads", "2", "--head_dim", "16", "--sliding_window_size", "64",
                   "--target_vocab", "1024", "--tok_fit_docs", "16", "--tok_fit_slice_toks", "512", "--tok_fit_max_mb", "4",
                   "--dir_pmi_rank", "4" if mode == "pmi" else "0", "--val_docs", "1", "--mtp_cap", "64", "--compile", "0",
                   "--smem_ce", "0", "--log_every", "1"]
            run = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=150)
            log = run.stdout
            if run.returncode:
                raise RuntimeError(log[-8000:])
            if mode != "unavailable":
                assert "Traceback (most recent call last)" in log and f"RuntimeError: injected {mode} failure" in log, log
            if mode in ERROR_PHASE:
                assert all(f"rank={r} saw {mode} error" in log for r in range(2)) and "[done]" not in log, log
                print(f"{mode}: both ranks raised the same error", flush=True)
                continue
            summary = json.loads((out / "config.json").read_text())["train_summary"]
            assert "[meta_hotswap] kept_intrinsic" in log and "[stage-> 2]" in log and "[done]" in log
            assert [(z['T'], z['steps']) for z in summary['stages']] == [(256, 4), (512, 4)]
            assert summary['selection']['meta_pending_s1'] and summary['total_tokens'] == 8192
            state = torch.load(out / "model.pt", map_location="cpu", weights_only=True)
            tok = (out / "custom_tok.json").read_bytes()
            if baseline is None:
                baseline, baseline_tok = state, tok
            assert tok == baseline_tok and state.keys() == baseline.keys() and all(torch.equal(state[k], baseline[k]) for k in state)
            print(f"{mode}: 4+4 steps, 8192 positions, tokenizer and {len(state)} tensors match", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        worker(sys.argv[2], sys.argv[3:])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("data", type=Path)
        check(parser.parse_args().data.resolve())
