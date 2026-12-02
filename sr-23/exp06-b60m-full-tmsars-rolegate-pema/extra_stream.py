"""Non-blocking Pre-CUDA Language-Stratified `resolved=1` Extra Streamer + `ExtraANorm` (`sr-23/exp05`).

Streams `/data/train/extra/{b4, b1, b3, a}` in an isolated background `-I` worker into atomic
`/dev/shm` memmap chunks (`extra_c{k:03d}.{tok.u16, cat.u8, offs.npy, tier0.u8, done.json}`):
  1. `ExtraANorm` on `extra/a` (`DeepSeek-V4-Flash-0731`, 100% `resolved=1`):
     - Swaps `<SECURITY_RISK_ASSESSMENT>` system body -> `/data/train` canonical `SysBodyMacro` body.
     - Rewrites `/workspace/<short_repo>` -> `/workspace/<org>__<short_repo>__1.0` from `repo_key`.
     - Masks `{"name": "finish", "arguments": {}}` empty `{}` via `mask_empty_finish=True` (`cat=255`).
  2. Language-stratified multi-stream reader from Chunk 0 (`~78%` Python + `~22%` non-Python `go/ts/js/rust/php/java`)
     using zero-`json.loads` byte-header filtering (`ln[:512]`), strictly excluding `holdout_repo_keys`.
"""
import collections
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

SYS_OPEN = "<|start_header_id|>system<|end_header_id|>"
EOT_STR = "<|eot_id|>"
BOS_STR = "<|begin_of_text|>"
EOS_STR = "<|end_of_text|>"

_RE_HDR_RK = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
_WS_PAT_CACHE = {}


def normalize_extra_a_text(text: str, repo_key: str, canonical_sys_body: str) -> str:
    if not text:
        return text
    if canonical_sys_body:
        p0 = text.find(SYS_OPEN)
        if 0 <= p0 <= 128:
            b0 = p0 + len(SYS_OPEN)
            p1 = text.find(EOT_STR, b0)
            if p1 > b0:
                text = text[:b0] + canonical_sys_body + text[p1:]
    if repo_key and "_" in repo_key:
        org, short_r = repo_key.split("_", 1)
        if org and short_r and ("__" not in short_r):
            needle = "/workspace/" + short_r
            if needle in text:
                pat = _WS_PAT_CACHE.get(short_r)
                if pat is None:
                    if len(_WS_PAT_CACHE) >= 4096:
                        _WS_PAT_CACHE.clear()
                    pat = re.compile(r"/workspace/" + re.escape(short_r) + r"(?=[^A-Za-z0-9._-]|$)")
                    _WS_PAT_CACHE[short_r] = pat
                text = pat.sub(f"/workspace/{org}__{short_r}__1.0", text)
    return text


def _iter_gz_lines(file_path: str):
    try:
        import pyarrow as pa
        with pa.input_stream(file_path, compression="gzip", buffer_size=8388608) as s:
            rem = bytearray()
            while True:
                buf = s.read(8388608)
                if not buf:
                    if rem:
                        yield bytes(rem)
                    return
                pos = 0
                blen = len(buf)
                while True:
                    nl = buf.find(b"\n", pos)
                    if nl < 0:
                        rem.extend(buf[pos:])
                        break
                    if rem:
                        rem.extend(buf[pos:nl])
                        yield bytes(rem)
                        rem.clear()
                    else:
                        yield buf[pos:nl]
                    pos = nl + 1
                if pos >= blen:
                    continue
    except Exception:
        with gzip.open(file_path, "rb") as f:
            for ln in f:
                yield ln.rstrip(b"\r\n")


def _stream_filtered_sessions(paths, holdout_repos: set, mode: str, canonical_sys_body: str):
    """`mode` in `('nonpy', 'py', 'extra_a')`."""
    for p in paths:
        if not os.path.isfile(p):
            continue
        for ln in _iter_gz_lines(p):
            if len(ln) < 32:
                continue
            hdr = ln[:512]
            if (b'"resolved": 1' not in hdr) and (b'"resolved":1' not in hdr) and (b'"resolved": true' not in hdr):
                continue
            if mode == "nonpy":
                if (b'"language":' not in hdr) or (b'"language": "python"' in hdr) or (b'"language":"python"' in hdr):
                    continue
            elif mode == "py":
                if (b'"language":' in hdr) and (b'"language": "python"' not in hdr) and (b'"language":"python"' not in hdr):
                    continue
            m_rk = _RE_HDR_RK.search(hdr)
            rk = m_rk.group(1).decode("utf-8", "ignore") if m_rk else ""
            if rk and rk in holdout_repos:
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            rv = obj.get("resolved")
            if rv is not True and rv != 1:
                continue
            rk_full = str(obj.get("repo_key") or rk or "")
            if rk_full and rk_full in holdout_repos:
                continue
            txt = obj.get("text")
            if not isinstance(txt, str) or len(txt) < 64:
                continue
            if mode == "extra_a":
                txt = normalize_extra_a_text(txt, rk_full, canonical_sys_body)
                yield txt, rk_full, 0, True
            else:
                yield txt, rk_full, 1, False


def _strip_bos_eos(txt: str) -> str:
    if txt.startswith(BOS_STR):
        txt = txt[len(BOS_STR) :]
    if txt.endswith(EOS_STR):
        txt = txt[: -len(EOS_STR)]
    return txt


class ExtraStreamController:
    """Rank-0 process handle for the pre-CUDA `-I` extra streaming daemon."""

    def __init__(self, proc: subprocess.Popen, tmp_dir: str, stop_file: str):
        self.proc = proc
        self.tmp_dir = tmp_dir
        self.stop_file = stop_file

    def count_ready_chunks(self, cur_count: int, max_scan: int = 64) -> int:
        k = int(cur_count)
        while k < max_scan:
            done_p = os.path.join(self.tmp_dir, f"extra_c{k:03d}.done.json")
            if os.path.isfile(done_p):
                k += 1
            else:
                break
        return k

    def close(self):
        try:
            with open(self.stop_file, "w", encoding="utf-8") as f:
                f.write("stop\n")
        except OSError:
            pass
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=2.0)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass


def start_extra_stream_daemon(
    extra_dir: str,
    tok_json_path: str,
    tmp_dir: str,
    holdout_repo_keys,
    chunk_toks: int = 16000000,
    max_chunks: int = 18,
    bpe_threads: int = 4,
):
    if not os.path.isdir(extra_dir):
        return None
    has_any = any(
        os.path.isfile(os.path.join(extra_dir, sub, "sessions.jsonl.gz"))
        for sub in ("b4", "b1", "b3", "a")
    )
    if not has_any or max_chunks <= 0 or chunk_toks <= 0:
        return None
    cfg_path = os.path.join(tmp_dir, "extra_daemon_cfg.json")
    stop_file = os.path.join(tmp_dir, "extra_daemon.stop")
    if os.path.exists(stop_file):
        try:
            os.unlink(stop_file)
        except OSError:
            pass
    task_roots = [
        os.path.abspath(p)
        for p in sys.path
        if p and os.path.isdir(os.path.join(p, "nanotb"))
    ]
    cfg = {
        "extra_dir": extra_dir,
        "tok_json_path": tok_json_path,
        "tmp_dir": tmp_dir,
        "stop_file": stop_file,
        "holdout_repo_keys": sorted(str(x) for x in (holdout_repo_keys or ()) if x),
        "chunk_toks": int(chunk_toks),
        "max_chunks": int(max_chunks),
        "bpe_threads": max(1, int(bpe_threads)),
        "parent_pid": int(os.getpid()),
        "task_roots": task_roots,
    }
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f)
    script_path = os.path.abspath(__file__)
    log_path = os.path.join(tmp_dir, "extra_daemon.log")
    log_fp = open(log_path, "wb")
    proc = subprocess.Popen(
        [sys.executable, "-I", script_path, cfg_path],
        stdout=log_fp,
        stderr=subprocess.STDOUT,
    )
    log_fp.close()
    return ExtraStreamController(proc=proc, tmp_dir=tmp_dir, stop_file=stop_file)


def _daemon_main(cfg_path: str):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    for tr in cfg.get("task_roots") or ():
        if tr and os.path.isdir(tr) and tr not in sys.path:
            sys.path.insert(0, tr)
    code_dir = os.path.dirname(os.path.abspath(__file__))
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    import data_setup as DS
    import model as M
    extra_dir = cfg["extra_dir"]
    tmp_dir = cfg["tmp_dir"]
    stop_file = cfg["stop_file"]
    holdout_repos = set(cfg.get("holdout_repo_keys") or ())
    chunk_toks = max(1024, int(cfg["chunk_toks"]))
    max_chunks = max(1, int(cfg["max_chunks"]))
    bpe_threads = max(1, int(cfg.get("bpe_threads", 4)))
    parent_pid = int(cfg["parent_pid"])

    ctok = M.MacroTikTok.load(cfg["tok_json_path"])
    tagger = DS.ToolArgsTokenTagger(ctok)
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)
    canonical_sys_body = ""
    if getattr(ctok, "_sys_list", None):
        canonical_sys_body = ctok._sys_list[0][0]

    p_b4 = os.path.join(extra_dir, "b4", "sessions.jsonl.gz")
    p_b1 = os.path.join(extra_dir, "b1", "sessions.jsonl.gz")
    p_b3 = os.path.join(extra_dir, "b3", "sessions.jsonl.gz")
    p_a = os.path.join(extra_dir, "a", "sessions.jsonl.gz")

    gens = [
        [7, "nonpy", _stream_filtered_sessions([p_b4, p_b1, p_b3], holdout_repos, "nonpy", canonical_sys_body)],
        [10, "b4_py", _stream_filtered_sessions([p_b4], holdout_repos, "py", canonical_sys_body)],
        [8, "b1b3_py", _stream_filtered_sessions([p_b1, p_b3], holdout_repos, "py", canonical_sys_body)],
        [7, "extra_a", _stream_filtered_sessions([p_a], holdout_repos, "extra_a", canonical_sys_body)],
    ]

    def _should_stop() -> bool:
        if os.path.exists(stop_file) or os.getppid() != parent_pid:
            return True
        try:
            if shutil.disk_usage(tmp_dir).free < (6 << 30):
                return True
        except OSError:
            return True
        return False

    def _pull_batch(target_n: int, repo_counts: collections.Counter):
        batch = []
        active = [g for g in gens if g[2] is not None]
        if not active:
            return batch
        for g in active:
            want = min(g[0], target_n - len(batch))
            got = 0
            while got < want and g[2] is not None:
                try:
                    txt, rk, t0_flag, is_a = next(g[2])
                except StopIteration:
                    g[2] = None
                    break
                if rk and repo_counts[rk] >= 16:
                    continue
                if rk:
                    repo_counts[rk] += 1
                batch.append((txt, rk, t0_flag, is_a, g[1] == "nonpy"))
                got += 1
        # Top up from any remaining active streams if some stream ended early
        while len(batch) < target_n:
            progressed = False
            for g in gens:
                if g[2] is None:
                    continue
                try:
                    txt, rk, t0_flag, is_a = next(g[2])
                except StopIteration:
                    g[2] = None
                    continue
                if rk and repo_counts[rk] >= 16:
                    progressed = True
                    continue
                if rk:
                    repo_counts[rk] += 1
                batch.append((txt, rk, t0_flag, is_a, g[1] == "nonpy"))
                progressed = True
                if len(batch) >= target_n:
                    break
            if not progressed:
                break
        return batch

    chunk_idx = 0
    while chunk_idx < max_chunks and not _should_stop():
        t_c0 = time.perf_counter()
        tok_tmp = os.path.join(tmp_dir, f"extra_c{chunk_idx:03d}.tok.u16.tmp")
        cat_tmp = os.path.join(tmp_dir, f"extra_c{chunk_idx:03d}.cat.u8.tmp")
        tok_fin = os.path.join(tmp_dir, f"extra_c{chunk_idx:03d}.tok.u16")
        cat_fin = os.path.join(tmp_dir, f"extra_c{chunk_idx:03d}.cat.u8")
        offs_fin = os.path.join(tmp_dir, f"extra_c{chunk_idx:03d}.offs.npy")
        t0_fin = os.path.join(tmp_dir, f"extra_c{chunk_idx:03d}.tier0.u8")
        done_tmp = os.path.join(tmp_dir, f"extra_c{chunk_idx:03d}.done.json.tmp")
        done_fin = os.path.join(tmp_dir, f"extra_c{chunk_idx:03d}.done.json")

        cur_toks = 0
        doc_lens = []
        tier0_flags = []
        n_nonpy = 0
        n_extra_a = 0
        repo_counts = collections.Counter()

        with open(tok_tmp, "wb") as ft, open(cat_tmp, "wb") as fc:
            while cur_toks < chunk_toks and not _should_stop():
                batch = _pull_batch(32, repo_counts)
                if not batch:
                    break
                bodies = [_strip_bos_eos(it[0]) for it in batch]
                enc_list = ctok.encode_batch(bodies, num_threads=bpe_threads)
                for ids, (_, _, t0_fl, is_a, is_nonpy) in zip(enc_list, batch):
                    n_ids = len(ids)
                    if n_ids < 16 or n_ids > 262140:
                        continue
                    n_i = n_ids + 2
                    arr = np.empty(n_i, dtype=np.uint16)
                    arr[0] = bos_id
                    arr[1 : 1 + n_ids] = ids
                    arr[1 + n_ids] = eos_id
                    ids_no_eos = np.asarray(arr[:-1], dtype=np.int64)
                    c_arr = tagger.tag_session_slice(ids_no_eos, 0, n_i, mask_empty_finish=bool(is_a))
                    ft.write(arr.tobytes())
                    fc.write(c_arr.tobytes())
                    doc_lens.append(n_i)
                    tier0_flags.append(int(t0_fl))
                    cur_toks += n_i
                    if is_nonpy:
                        n_nonpy += 1
                    if is_a:
                        n_extra_a += 1

        if _should_stop() or cur_toks <= 0 or not doc_lens:
            for p_rm in (tok_tmp, cat_tmp):
                if os.path.exists(p_rm):
                    try:
                        os.unlink(p_rm)
                    except OSError:
                        pass
            break

        ends = np.cumsum(np.asarray(doc_lens, dtype=np.int64))
        starts = np.empty_like(ends)
        starts[0] = 0
        if len(ends) > 1:
            starts[1:] = ends[:-1]
        offs_arr = np.stack([starts, ends], axis=1)
        t0_arr = np.asarray(tier0_flags, dtype=np.uint8)

        os.replace(tok_tmp, tok_fin)
        os.replace(cat_tmp, cat_fin)
        with open(offs_fin + ".tmp", "wb") as fo:
            np.save(fo, offs_arr)
        os.replace(offs_fin + ".tmp", offs_fin)
        t0_arr.tofile(t0_fin + ".tmp")
        os.replace(t0_fin + ".tmp", t0_fin)

        meta_info = {
            "chunk_idx": int(chunk_idx),
            "n_toks": int(cur_toks),
            "n_docs": int(len(doc_lens)),
            "n_tier0": int(t0_arr.sum()),
            "n_nonpy": int(n_nonpy),
            "n_extra_a": int(n_extra_a),
            "elapsed_s": round(time.perf_counter() - t_c0, 2),
        }
        with open(done_tmp, "w", encoding="utf-8") as fd:
            json.dump(meta_info, fd)
        os.replace(done_tmp, done_fin)
        print(
            f"[extra-daemon] chunk {chunk_idx:02d} ready: {cur_toks/1e6:.2f}M toks, "
            f"{len(doc_lens)} docs (tier0={int(t0_arr.sum())}, nonpy={n_nonpy}, a={n_extra_a}) "
            f"in {meta_info['elapsed_s']:.2f}s",
            flush=True,
        )
        chunk_idx += 1
        if all(g[2] is None for g in gens):
            break


if __name__ == "__main__":
    if len(sys.argv) >= 2:
        _daemon_main(sys.argv[1])
