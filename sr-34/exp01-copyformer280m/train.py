"""CopyFormer-280M 32K-Native Trainer (exp01 — Pillar A).

Fast <30s runtime preprocessing (Rust decode_batch + tiktoken encode_batch + inline 9-category tagger
overlapped with async metadata scanning), repo-balanced Pitman-Yor + 1-window-per-session rotating FFD
packing, constant-shape S=32768 3-stage schedule (zero torch.compile recompilation), 396-CTA Hopper SMEM
BF16 Dense CE with overlapped lm_head FP32 reduce_scatter, and zero-padding ZeRO-1 PolarExpress NorMuonH.
"""
import os

# Per-rank isolated /tmp JIT caches BEFORE `import torch` / `triton`
_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}"
os.environ.setdefault("TRITON_CACHE_DIR", f"{_jit_root}/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{_jit_root}/inductor")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", f"{_jit_root}/torch_ext")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

import argparse
import collections
import hashlib
import heapq
import json
import math
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import warnings

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import cuda_kernels as CK
import model as M
import optim as OPT

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")

THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_RE_REPO_PATH = re.compile(
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
)
CANONICAL_SPECIALS = [
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eot_id|>",
    "<|eom_id|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    # Model architecture overrides (for clean ablations & CPU smoke tests)
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=8)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--rope_dim", type=int, default=32)
    ap.add_argument("--inter", type=int, default=2816)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--window_schedule", type=str, default="1024,2048,4096,-1")
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    # Fast runtime tokenizer fitting
    ap.add_argument("--tok_fit_docs", type=int, default=2400)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=24.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--meta_timeout_s", type=float, default=60.0)
    # Training schedule (wall-clock controlled for speedrun)
    ap.add_argument("--train_wall_target", type=float, default=600.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--stage1_end", type=float, default=0.16)
    ap.add_argument("--stage2_end", type=float, default=0.55)
    ap.add_argument("--stage3_accum", type=int, default=2)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--min_lr_frac", type=float, default=0.02)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    # Optimizer LRs
    ap.add_argument("--lr_muon", type=float, default=0.024)
    ap.add_argument("--lr_head", type=float, default=0.008)
    ap.add_argument("--lr_embed", type=float, default=0.008)
    ap.add_argument("--lr_1d", type=float, default=0.004)
    ap.add_argument("--lr_fast", type=float, default=0.012)
    ap.add_argument("--lr_mult", type=float, default=1.0)
    # Data sampling
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel_early", type=float, default=0.32)
    ap.add_argument("--res0_rel_late", type=float, default=0.14)
    ap.add_argument("--dup_rel", type=float, default=0.25)
    # 9-category loss weights (0:tool_dead, 1:sys, 2:user, 3:think_dead, 4:reply, 5:tc_shell, 6:args_synth, 7:args_copy, 8:copy_src)
    ap.add_argument("--w_tool", type=float, default=0.10)
    ap.add_argument("--w_sys", type=float, default=0.04)
    ap.add_argument("--w_user", type=float, default=0.26)
    ap.add_argument("--w_think", type=float, default=0.18)
    ap.add_argument("--w_reply", type=float, default=0.28)
    ap.add_argument("--w_tc_shell", type=float, default=0.38)
    ap.add_argument("--w_args_synth", type=float, default=1.25)
    ap.add_argument("--w_args_copy", type=float, default=0.95)
    ap.add_argument("--w_copy_src", type=float, default=0.42)
    ap.add_argument("--anneal_start", type=float, default=0.65)
    ap.add_argument("--anneal_min", type=float, default=0.30)
    # Infra
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=40)
    return ap.parse_args()


# ------------------------------------------------------------------ async metadata scanner
_META_WORKER_CODE = r"""
import json, re, sys, time, zlib

path, out_path, timeout_s = sys.argv[1], sys.argv[2], float(sys.argv[3])
t0 = time.perf_counter()
re_res = re.compile(rb'"resolved"\s*:\s*(true|false|1|0|null)')
re_repo = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
re_repo2 = re.compile(rb'"repo"\s*:\s*"([^"]*)"')
re_inst = re.compile(rb'"instance_id"\s*:\s*"([^"]*)"')

def iter_chunks(file_path):
    try:
        import pyarrow as pa
        with pa.input_stream(file_path, compression="gzip") as s:
            while True:
                buf = s.read(4194304)
                if not buf:
                    break
                yield buf
        return
    except Exception:
        pass
    with open(file_path, "rb") as fp:
        dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
        while True:
            buf = fp.read(4194304)
            if not buf:
                tail = dec.flush()
                if tail:
                    yield tail
                break
            while buf:
                out = dec.decompress(buf)
                if out:
                    yield out
                if dec.eof:
                    rem = dec.unused_data
                    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                    buf = rem
                else:
                    buf = b""

first_line = bytearray()
for u in iter_chunks(path):
    nl = u.find(b"\n")
    if nl >= 0:
        first_line.extend(u[:nl])
        break
    first_line.extend(u)
    if len(first_line) > 262144:
        break

if not first_line:
    sys.exit(2)

t_idx = first_line.find(b'"text":')
if t_idx < 0:
    t_idx = first_line.find(b'"messages":')
hdr1 = bytes(first_line[:t_idx] if (0 < t_idx <= 1024) else first_line[:1024])
fast_ok = (
    (re_res.search(hdr1) is not None or re_repo.search(hdr1) is not None or re_repo2.search(hdr1) is not None)
    and (t_idx < 0 or t_idx <= 1024)
)

rows = []
def emit_hdr(hdr):
    idx = hdr.find(b'"text":')
    if idx > 0:
        hdr = hdr[:idx]
    mr = re_res.search(hdr)
    mk = re_repo.search(hdr) or re_repo2.search(hdr)
    mi = re_inst.search(hdr)
    if mr:
        v = mr.group(1)
        rv = 1 if v in (b"1", b"true") else (0 if v in (b"0", b"false") else -1)
    else:
        rv = -1
    rk = mk.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if mk else ""
    ik = mi.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if mi else ""
    rows.append(f"{rv}\t{rk}\t{ik}\n")

if fast_ok:
    need_hdr = True
    hdr_buf = bytearray()
    for chunk in iter_chunks(path):
        if time.perf_counter() - t0 > timeout_s:
            sys.exit(3)
        pos = 0
        clen = len(chunk)
        while pos < clen:
            if need_hdr:
                nl = chunk.find(b"\n", pos)
                if nl >= 0:
                    rem = 1024 - len(hdr_buf)
                    if rem > 0:
                        hdr_buf.extend(chunk[pos:min(nl, pos + rem)])
                    if hdr_buf:
                        emit_hdr(bytes(hdr_buf))
                    hdr_buf.clear()
                    pos = nl + 1
                    need_hdr = True
                else:
                    rem = 1024 - len(hdr_buf)
                    if rem > 0:
                        hdr_buf.extend(chunk[pos:min(clen, pos + rem)])
                    need_hdr = False
                    break
            else:
                nl = chunk.find(b"\n", pos)
                if nl >= 0:
                    if hdr_buf:
                        emit_hdr(bytes(hdr_buf))
                    hdr_buf.clear()
                    pos = nl + 1
                    need_hdr = True
                else:
                    break
    if hdr_buf:
        emit_hdr(bytes(hdr_buf))
else:
    line_buf = bytearray()
    for chunk in iter_chunks(path):
        if time.perf_counter() - t0 > timeout_s:
            sys.exit(3)
        pos = 0
        while True:
            nl = chunk.find(b"\n", pos)
            if nl < 0:
                line_buf.extend(chunk[pos:])
                break
            line_buf.extend(chunk[pos:nl])
            if line_buf:
                d = json.loads(line_buf)
                rv = d.get("resolved")
                rvi = -1 if rv is None else int(bool(rv))
                rk = str(d.get("repo_key") or d.get("repo") or "").replace("\t", " ").replace("\n", " ")
                ik = str(d.get("instance_id") or "").replace("\t", " ").replace("\n", " ")
                rows.append(f"{rvi}\t{rk}\t{ik}\n")
                line_buf.clear()
            pos = nl + 1
    if line_buf:
        d = json.loads(line_buf)
        rv = d.get("resolved")
        rvi = -1 if rv is None else int(bool(rv))
        rk = str(d.get("repo_key") or d.get("repo") or "").replace("\t", " ").replace("\n", " ")
        ik = str(d.get("instance_id") or "").replace("\t", " ").replace("\n", " ")
        rows.append(f"{rvi}\t{rk}\t{ik}\n")

with open(out_path, "w", encoding="utf-8") as out:
    out.writelines(rows)
"""


class AsyncMetadataScanner:
    def __init__(self, split_dir: str, expected_n: int, timeout_s: float = 60.0):
        self.expected_n = int(expected_n)
        self.timeout_s = float(timeout_s)
        self._t0 = time.perf_counter()
        self._proc = None
        self._tmp_path = None
        path = None
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(split_dir, fn)
            if os.path.isfile(p):
                path = p
                break
        if path is not None and self.expected_n > 0:
            fd, self._tmp_path = tempfile.mkstemp(prefix="nanotb_meta_", suffix=".tsv")
            os.close(fd)
            self._proc = subprocess.Popen(
                [sys.executable, "-I", "-c", _META_WORKER_CODE, path, self._tmp_path, str(self.timeout_s)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )

    def join(self):
        if self._proc is None:
            return None, time.perf_counter() - self._t0, "no_source"
        try:
            rem = max(1.0, self.timeout_s - (time.perf_counter() - self._t0) + 2.0)
            try:
                _, err_b = self._proc.communicate(timeout=rem)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
                return None, time.perf_counter() - self._t0, "timeout"
            if self._proc.returncode != 0:
                return None, time.perf_counter() - self._t0, f"rc={self._proc.returncode}"
            res_arr = np.full(self.expected_n, -1, dtype=np.int8)
            repos = [""] * self.expected_n
            insts = [""] * self.expected_n
            n_read = 0
            with open(self._tmp_path, "r", encoding="utf-8") as f:
                for line in f:
                    if n_read >= self.expected_n:
                        n_read += 1
                        break
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) >= 3:
                        try:
                            res_arr[n_read] = int(parts[0])
                        except ValueError:
                            res_arr[n_read] = -1
                        repos[n_read] = parts[1]
                        insts[n_read] = parts[2]
                    n_read += 1
            if n_read != self.expected_n:
                return None, time.perf_counter() - self._t0, f"count:{n_read}!={self.expected_n}"
            return (res_arr, repos, insts), time.perf_counter() - self._t0, None
        finally:
            if self._tmp_path and os.path.exists(self._tmp_path):
                try:
                    os.unlink(self._tmp_path)
                except OSError:
                    pass


# ------------------------------------------------------------------ fast runtime CopyTikTok fit
def _bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def _load_src_specials(src_tok_path: str):
    with open(src_tok_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    added = raw.get("added_tokens", [])
    s2i = {t["content"]: int(t["id"]) for t in added}
    return (
        s2i.get("<|begin_of_text|>", 128000),
        s2i.get("<|end_of_text|>", 128001),
        s2i.get("<|eot_id|>", None),
        [t["content"] for t in added],
    )


def _extract_repo_hash(s: str) -> int:
    c = collections.Counter()
    for m in _RE_REPO_PATH.finditer(s[:32768]):
        name = m.group(1).lower()
        if name not in ("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda"):
            c[name] += 1
    if not c:
        return 0
    h = int.from_bytes(hashlib.blake2b(c.most_common(1)[0][0].encode("utf-8"), digest_size=8).digest(), "little")
    return (h & 0x7FFFFFFFFFFFFFFF) or 1


def fit_copy_tokenizer(
    src_toks,
    src_offs: np.ndarray,
    src_tok_path: str,
    target_vocab: int,
    fit_docs: int,
    slice_toks: int,
    max_mb: float,
    tc_frac: float,
    seed: int,
) -> M.CopyTikTok:
    """Fast (~5-8s) repo-stratified byte-level CopyTikTok BPE fit on `/data/train` only."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    src_bos, src_eos, src_eot, added_contents = _load_src_specials(src_tok_path)
    rs_tok = Tokenizer.from_file(src_tok_path)

    n_avail = len(src_offs)
    n_fit = min(n_avail, max(8, int(fit_docs)))
    rng = np.random.default_rng(seed + 1337)
    raw_budget = int(max(2.0, float(max_mb)) * 1024 * 1024)
    tc_budget = int(raw_budget * max(0.0, min(0.30, float(tc_frac))))
    sl_toks = max(256, int(slice_toks))

    cand_n = min(n_avail, max(n_fit, int(n_fit * 1.5)))
    if cand_n < n_avail:
        cand_idxs = [int(ci) for ci in rng.choice(n_avail, size=cand_n, replace=False)]
    else:
        cand_idxs = list(range(n_avail))
        rng.shuffle(cand_idxs)

    # Batch-decode candidate slices in parallel Rust!
    slices_ids = []
    for k_i, idx in enumerate(cand_idxs):
        slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
        L = shi - slo
        if L <= 2:
            continue
        if L <= sl_toks:
            a, b = slo, shi
        elif k_i % 20 == 0:
            a, b = slo, slo + sl_toks
        else:
            sys_end = 0
            if src_eot is not None:
                h_end = min(shi, slo + max(sl_toks, L // 4))
                eots_h = np.flatnonzero(src_toks[slo:h_end] == src_eot)
                if len(eots_h) > 0:
                    sys_end = int(eots_h[0]) + 1
            sys_skip = min(sys_end, max(0, L - sl_toks))
            max_lo = max(sys_skip, L - sl_toks)
            off_s = int(rng.integers(sys_skip, max_lo + 1)) if max_lo > sys_skip else sys_skip
            a, b = slo + off_s, slo + off_s + sl_toks
        if b > a and int(src_toks[a]) == src_bos:
            a += 1
        if b > a and int(src_toks[b - 1]) == src_eos:
            b -= 1
        if b > a:
            slices_ids.append(src_toks[a:b].tolist())

    # Decode in chunks of 256 so we stop early once raw_budget is reached
    texts = []
    overflow = []
    seen_repos = set()
    raw_bytes = 0
    for c0 in range(0, len(slices_ids), 256):
        decoded = rs_tok.decode_batch(slices_ids[c0:c0 + 256], skip_special_tokens=False)
        for s in decoded:
            if not s:
                continue
            rh = _extract_repo_hash(s)
            if rh == 0 or rh not in seen_repos:
                if rh != 0:
                    seen_repos.add(rh)
                texts.append(s)
                raw_bytes += len(s)
                if (len(texts) >= n_fit or raw_bytes >= raw_budget) and len(texts) >= min(64, n_avail):
                    break
            elif len(overflow) < n_fit:
                overflow.append(s)
        if (len(texts) >= n_fit or raw_bytes >= raw_budget) and len(texts) >= min(64, n_avail):
            break

    if raw_bytes < raw_budget and len(texts) < n_fit and overflow:
        for s in overflow:
            texts.append(s)
            raw_bytes += len(s)
            if len(texts) >= n_fit or raw_bytes >= raw_budget:
                break

    tc_spans = []
    tc_bytes = 0
    if tc_budget > 0:
        for s in texts:
            pos_tc = 0
            while tc_bytes < tc_budget:
                p0 = s.find("<tool_call>", pos_tc)
                if p0 < 0:
                    break
                p1 = s.find("</tool_call>", p0 + 11)
                if p1 < 0:
                    break
                span = s[p0:p1 + 12]
                tc_spans.append(span)
                tc_bytes += len(span)
                pos_tc = p1 + 12
            if tc_bytes >= tc_budget:
                break

    specials = list(CANONICAL_SPECIALS)
    special_set = set(specials)
    sample_join = "\n".join(texts[:min(48, len(texts))])
    for content in added_contents:
        if content not in special_set and len(content) >= 3 and content in sample_join:
            specials.append(content)
            special_set.add(content)
            if len(specials) >= 64:
                break

    chunks = []
    for s in texts:
        sc = s
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\n")
        for j in range(0, len(sc), 4096):
            chunks.append(sc[j:j + 4096])
    chunks.extend(tc_spans)

    n_bpe = max(256, int(target_vocab) - len(specials))
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(M.ISO_HOMO_COPY_BPE_PAT), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=n_bpe,
        min_frequency=2,
        special_tokens=[],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(chunks, trainer=trainer)

    u2b = _bytes_to_unicode()
    rt = json.loads(tok.to_str())
    mergeable_ranks = {bytes([b]): b for b in range(256)}
    nxt = 256
    for m in rt["model"]["merges"]:
        if nxt >= n_bpe:
            break
        a, b = m if isinstance(m, (list, tuple)) else m.split(" ")
        ab = bytes(u2b[c] for c in a) + bytes(u2b[c] for c in b)
        if ab not in mergeable_ranks:
            mergeable_ranks[ab] = nxt
            nxt += 1

    special_map = {}
    for s in specials:
        special_map[s] = nxt
        nxt += 1

    bos_id = special_map["<|begin_of_text|>"]
    eos_id = special_map["<|end_of_text|>"]
    return M.CopyTikTok(
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
        pat_str=M.ISO_HOMO_COPY_BPE_PAT,
        bos_id=bos_id,
        eos_id=eos_id,
        vocab_size=nxt,
    )


# ------------------------------------------------------------------ fast inline 9-category tagger
class FastTokenTagger:
    """Exact 9-category tagger (0:tool_dead, 1:sys, 2:user, 3:think_dead, 4:reply, 5:tc_shell,
    6:args_synth, 7:args_copy, 8:copy_src) run inline during parallel retokenization."""

    def __init__(self, tok: M.CopyTikTok):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
        self.enabled = (
            self.sh_id is not None
            and self.eh_id is not None
            and self.eot_id is not None
            and len(self.asst_ids) >= 1
        )
        # Canonicalize JSON-escaped tokens (\\n -> \n, \\" -> ", \\t -> \t) for accurate copy detection
        V = tok.vocab_size
        canon = np.arange(V, dtype=np.int64)
        b2id = {b: i for i, b in enumerate(self.pb) if b}
        for tid in range(V):
            b = self.pb[tid]
            if not b or b"\\" not in b:
                continue
            u = b.replace(b'\\"', b'"').replace(b"\\n", b"\n").replace(b"\\t", b"\t").replace(b"\\\\", b"\\")
            if u != b and u in b2id:
                canon[tid] = b2id[u]
        self.canon_lut = canon

    @staticmethod
    def _match_role(ids, p: int, role_ids, eh_id: int) -> bool:
        rl = len(role_ids)
        if rl == 0 or p + 1 + rl >= len(ids):
            return False
        if ids[p + 1] != role_ids[0] or ids[p + 1 + rl] != eh_id:
            return False
        for k in range(1, rl):
            if ids[p + 1 + k] != role_ids[k]:
                return False
        return True

    def tag_doc(self, ids: np.ndarray) -> np.ndarray:
        n = len(ids)
        if n == 0:
            return np.zeros(0, dtype=np.uint8)
        if not self.enabled:
            return np.full(n, 6, dtype=np.uint8)

        sh_pos = np.flatnonzero(ids == self.sh_id)
        eots = np.flatnonzero(ids == self.eot_id)
        if len(sh_pos) == 0:
            return np.full(n, 6, dtype=np.uint8)

        cat = np.zeros(n, dtype=np.uint8)
        pb = self.pb
        pb_lens = self.pb_lens
        eh = self.eh_id
        eot_ptr = 0

        for p in sh_pos:
            p = int(p)
            if self._match_role(ids, p, self.asst_ids, eh):
                c_start = p + 2 + len(self.asst_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                has_eot = eot_ptr < len(eots)
                q = int(eots[eot_ptr]) if has_eot else (n - 1)
                if c_start > q:
                    continue
                body_end = q if has_eot else (q + 1)
                turn_len = q - c_start + 1
                loc = np.full(turn_len, 4, dtype=np.uint8)
                if body_end > c_start:
                    b_ids = ids[c_start:body_end]
                    b_raw = b"".join(pb[int(t)] for t in b_ids)
                    lens = pb_lens[b_ids]
                    ends = np.cumsum(lens, dtype=np.int64)
                    last_b = ends - 1
                    valid = lens > 0
                    pos = 1 if b_raw.startswith(b"\n") else 0
                    if b_raw.startswith(b"<think>", pos):
                        mt = THINK_B.match(b_raw, pos)
                        pos = mt.end() if mt else len(b_raw)
                    b_cat = loc[:len(b_ids)]
                    b_cat[valid & (last_b < pos)] = 3
                    is_sc = valid & (last_b >= pos)
                    tc_sp = [(m.start(), m.end()) for m in TOOL_B.finditer(b_raw, pos)]
                    if tc_sp:
                        ts = np.array([x[0] for x in tc_sp], dtype=np.int64)
                        te = np.array([x[1] for x in tc_sp], dtype=np.int64)
                        jt = np.searchsorted(ts, last_b, side="right") - 1
                        b_cat[is_sc & (jt >= 0) & (last_b < te[np.clip(jt, 0, None)])] = 5
                    arg_sp = [(m.start(1), m.end(1)) for m in ARGS_B.finditer(b_raw, pos)]
                    if arg_sp:
                        sa = np.array([x[0] for x in arg_sp], dtype=np.int64)
                        ea = np.array([x[1] for x in arg_sp], dtype=np.int64)
                        ja = np.searchsorted(sa, last_b, side="right") - 1
                        b_cat[is_sc & (ja >= 0) & (last_b < ea[np.clip(ja, 0, None)])] = 6
                cat[c_start:q + 1] = loc
            elif self._match_role(ids, p, self.user_ids, eh):
                c_start = p + 2 + len(self.user_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n - 1)
                if q >= c_start:
                    cat[c_start:q + 1] = 2
            elif self._match_role(ids, p, self.sys_ids, eh):
                c_start = p + 2 + len(self.sys_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n - 1)
                if q >= c_start:
                    cat[c_start:q + 1] = 1

        # Exact causal 2-gram prequential copy-vs-synth split (6 -> 7) + hindsight copy_src (0/3 -> 8)
        arg_pos = np.flatnonzero(cat == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        if len(arg_pos) > 0 and n >= 2:
            cids = self.canon_lut[ids.astype(np.int64)]
            bg = (cids[:-1] << 16) | cids[1:]
            i_arg = arg_pos - 1
            arg_keys = bg[i_arg]
            uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
            U = len(uniq_keys)
            last_i_arg = np.full(U, -1, dtype=np.int64)
            np.maximum.at(last_i_arg, inv_arg, i_arg)

            idx_c = np.searchsorted(uniq_keys, bg)
            hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == bg)
            q_c = np.flatnonzero(hit_c)
            u_c = idx_c[q_c]

            first_pos = np.full(U, n, dtype=np.int64)
            np.minimum.at(first_pos, u_c, q_c)
            is_copied = first_pos[inv_arg] < i_arg
            cat[arg_pos[is_copied]] = 7

            # Tag earlier tool_dead (0) or think_dead (3) positions that serve as copy sources -> 8
            is_src_bg = q_c < last_i_arg[u_c]
            src_pos = q_c[is_src_bg] + 1
            src_mask = (cat[src_pos] == 0) | (cat[src_pos] == 3)
            cat[src_pos[src_mask]] = 8

        return cat


def retokenize_and_tag_parallel(
    src_toks,
    src_offs: np.ndarray,
    src_tok_path: str,
    copy_tok: M.CopyTikTok,
    rank: int,
    world: int,
    use_ddp: bool,
):
    """Fused multi-rank Rust decode_batch + Rust tiktoken encode_batch + inline 9-category tagger."""
    from tokenizers import Tokenizer

    t0 = time.perf_counter()
    src_bos, src_eos, _, _ = _load_src_specials(src_tok_path)
    rs_tok = Tokenizer.from_file(src_tok_path)
    tagger = FastTokenTagger(copy_tok)

    n_total = len(src_offs)
    n_cpus = os.cpu_count() or 8
    threads_per_rank = max(2, min(16, n_cpus // max(1, world)))

    if rank == 0:
        tmp_dir = tempfile.mkdtemp(prefix="nanotb_retok_")
    else:
        tmp_dir = None
    if use_ddp:
        obj = [tmp_dir]
        dist.broadcast_object_list(obj, src=0)
        tmp_dir = obj[0]

    # Contiguous rank slice so final merged offsets preserve original document order 0..N-1!
    per_r = (n_total + world - 1) // world
    d_lo = rank * per_r
    d_hi = min(n_total, d_lo + per_r)

    tok_shard = os.path.join(tmp_dir, f"tok_r{rank}.u16")
    cat_shard = os.path.join(tmp_dir, f"cat_r{rank}.u8")
    my_lens = []
    bos_id = copy_tok.bos_id
    eos_id = copy_tok.eos_id

    batch_docs = 64
    with open(tok_shard, "wb") as ft, open(cat_shard, "wb") as fc:
        for b0 in range(d_lo, d_hi, batch_docs):
            b1 = min(d_hi, b0 + batch_docs)
            raw_ids_batch = []
            flags = []
            for di in range(b0, b1):
                slo, shi = int(src_offs[di, 0]), int(src_offs[di, 1])
                hb = (shi > slo) and (int(src_toks[slo]) == src_bos)
                he = (shi > slo + int(hb)) and (int(src_toks[shi - 1]) == src_eos)
                a = slo + int(hb)
                b = shi - int(he)
                raw_ids_batch.append(src_toks[a:b].tolist() if b > a else [])
                flags.append((hb, he))

            strs = rs_tok.decode_batch(raw_ids_batch, skip_special_tokens=False)
            enc_list = copy_tok._enc.encode_batch(strs, allowed_special="all", num_threads=threads_per_rank)

            tok_parts = []
            cat_parts = []
            for ids, (hb, he) in zip(enc_list, flags):
                n_i = len(ids) + int(hb) + int(he)
                arr = np.empty(n_i, dtype=np.uint16)
                pos = 0
                if hb:
                    arr[0] = bos_id
                    pos = 1
                if ids:
                    arr[pos:pos + len(ids)] = ids
                    pos += len(ids)
                if he:
                    arr[pos] = eos_id
                cats = tagger.tag_doc(arr)
                if he and n_i > 0:
                    cats[n_i - 1] = 4  # EOS after final turn
                tok_parts.append(arr)
                cat_parts.append(cats)
                my_lens.append(n_i)
            if tok_parts:
                ft.write(np.concatenate(tok_parts).tobytes())
                fc.write(np.concatenate(cat_parts).tobytes())

    if use_ddp:
        all_lens = [None] * world
        dist.all_gather_object(all_lens, my_lens)
    else:
        all_lens = [my_lens]

    shard_toks = [int(sum(ls)) for ls in all_lens]
    total_toks = sum(shard_toks)
    merged_tok_path = os.path.join(tmp_dir, "merged_toks.u16")
    merged_cat_path = os.path.join(tmp_dir, "merged_cats.u8")

    if rank == 0:
        with open(merged_tok_path, "wb") as fm:
            fm.truncate(total_toks * 2)
        with open(merged_cat_path, "wb") as fm:
            fm.truncate(total_toks)
    if use_ddp:
        dist.barrier()

    tok_off = sum(shard_toks[:rank])
    if shard_toks[rank] > 0:
        for src_p, dst_p, mul in ((tok_shard, merged_tok_path, 2), (cat_shard, merged_cat_path, 1)):
            fd_out = os.open(dst_p, os.O_WRONLY)
            try:
                with open(src_p, "rb") as f_in:
                    cur = tok_off * mul
                    while True:
                        buf = f_in.read(16 << 20)
                        if not buf:
                            break
                        os.pwrite(fd_out, buf, cur)
                        cur += len(buf)
            finally:
                os.close(fd_out)
    for p in (tok_shard, cat_shard):
        try:
            os.unlink(p)
        except OSError:
            pass
    if use_ddp:
        dist.barrier()

    flat_lens = np.concatenate([np.asarray(ls, dtype=np.int64) for ls in all_lens if ls])
    ends = np.cumsum(flat_lens)
    starts = np.empty_like(ends)
    starts[0] = 0
    if len(ends) > 1:
        starts[1:] = ends[:-1]
    new_offs = np.stack([starts, ends], axis=1)
    new_toks = np.memmap(merged_tok_path, dtype=np.uint16, mode="r", shape=(total_toks,))
    new_cats = np.memmap(merged_cat_path, dtype=np.uint8, mode="r", shape=(total_toks,))
    elapsed = time.perf_counter() - t0
    return new_toks, new_cats, new_offs, tmp_dir, {
        "n_docs": int(len(new_offs)),
        "total_toks": int(total_toks),
        "retok_tag_s": round(elapsed, 2),
        "threads_per_rank": int(threads_per_rank),
    }


# ------------------------------------------------------------------ Pitman-Yor + 1-Win Rotating FFD Loader
def compute_doc_weights(n_docs: int, meta, repo_alpha: float, res0_rel: float, dup_rel: float) -> np.ndarray:
    w = np.ones(n_docs, dtype=np.float64)
    if meta is None:
        return w / w.sum()
    res_arr, repos, insts = meta

    # Repo-balanced Pitman-Yor weighting
    repo_counts = collections.Counter(r for r in repos if r)
    if len(repo_counts) >= 2:
        exp_r = float(repo_alpha) - 1.0
        for i, r in enumerate(repos):
            if r:
                w[i] *= (repo_counts[r] ** exp_r)

    # Adaptive resolved upweighting (only when both resolved==1 and resolved==0 exist!)
    has_res1 = np.any(res_arr == 1)
    has_res0 = np.any(res_arr == 0)
    if has_res1 and has_res0:
        w[res_arr == 0] *= float(res0_rel)

    # Duplicate instance downweighting
    inst_counts = collections.Counter(k for k in insts if k)
    if any(c > 1 for c in inst_counts.values()):
        for i, k in enumerate(insts):
            c = inst_counts.get(k, 1)
            if k and c > 1:
                w[i] *= (1.0 + (c - 1) * float(dup_rel)) / c

    s = w.sum()
    return (w / s) if s > 0 else np.full(n_docs, 1.0 / max(1, n_docs), dtype=np.float64)


class RotatingFFDLoader:
    """Thread-prefetched 1-window-per-session Golden-Ratio rotating FFD packer.
    Supports instant stage switching (B, T, resolved_probs) with zero GPU stalls."""

    def __init__(self, toks, cats, offs: np.ndarray, probs_early: np.ndarray, probs_late: np.ndarray,
                 eos_id: int, rank: int, world: int, seed: int):
        self.toks = toks
        self.cats = cats
        self.offs = offs
        self.n_docs = len(offs)
        self.probs_early = probs_early
        self.probs_late = probs_late
        self.eos_id = int(eos_id)
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)

        self._lock = threading.Lock()
        self._cfg = (4, 8192, False)  # (B, T, use_late_probs)
        self._cfg_ver = 0
        self._q = queue.Queue(maxsize=4)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def set_stage(self, B: int, T: int, use_late: bool):
        with self._lock:
            new_cfg = (int(B), int(T), bool(use_late))
            if new_cfg != self._cfg:
                self._cfg = new_cfg
                self._cfg_ver += 1
        # Drain stale batches
        while True:
            try:
                ver, _ = self._q.get_nowait()
                if ver == self._cfg_ver:
                    self._q.put((ver, _))
                    break
            except queue.Empty:
                break

    def next_batch(self):
        while True:
            ver, batch = self._q.get()
            if ver == self._cfg_ver:
                return batch

    def close(self):
        self._stop.set()
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break

    def _pack_batch(self, rng: np.random.Generator, B: int, T: int, probs: np.ndarray, epoch_idx: int):
        # Need B bins of length T+1 (for input [0..T-1] and target [1..T])
        L_need = T + 1
        ids_out = np.full((B, L_need), self.eos_id, dtype=np.int64)
        cats_out = np.zeros((B, L_need), dtype=np.uint8)
        fill = [0] * B
        phi = 0.6180339887498949

        # Draw candidate documents proportionally to probs until all B bins are full
        while min(fill) < L_need:
            n_draw = max(B * 4, 16)
            docs = rng.choice(self.n_docs, size=n_draw, replace=True, p=probs)
            # Sort longest first for First-Fit-Decreasing packing
            segs = []
            for di in docs:
                slo, shi = int(self.offs[di, 0]), int(self.offs[di, 1])
                dl = shi - slo
                if dl <= 1:
                    continue
                if dl >= L_need:
                    # Golden-ratio antithetic window rotation across epochs
                    u = (epoch_idx * phi + float(rng.random()) * 0.25 + (di * 0.38196601125)) % 1.0
                    max_off = dl - L_need
                    off = int(u * (max_off + 1))
                    segs.append((L_need, slo + off, slo + off + L_need))
                else:
                    segs.append((dl, slo, shi))
            segs.sort(key=lambda x: x[0], reverse=True)

            for sl, a, b in segs:
                # Find best bin with remaining capacity >= sl (or fallback to least-filled bin)
                best_bi = -1
                best_rem = 10**9
                for bi in range(B):
                    rem = L_need - fill[bi]
                    if rem >= sl and rem < best_rem:
                        best_rem = rem
                        best_bi = bi
                if best_bi < 0:
                    # Take bin with most remaining room and truncate segment cleanly
                    best_bi = min(range(B), key=lambda bi: fill[bi])
                    rem = L_need - fill[best_bi]
                    if rem <= 0:
                        break
                    sl = rem
                    b = a + sl
                f0 = fill[best_bi]
                ids_out[best_bi, f0:f0 + sl] = self.toks[a:b]
                cats_out[best_bi, f0:f0 + sl] = self.cats[a:b]
                fill[best_bi] = f0 + sl
                if min(fill) >= L_need:
                    break

        return torch.from_numpy(ids_out), torch.from_numpy(cats_out)

    def _worker(self):
        rng = np.random.default_rng(self.seed + 9973 * (self.rank + 1))
        epoch_idx = 0
        while not self._stop.is_set():
            with self._lock:
                B, T, use_late = self._cfg
                ver = self._cfg_ver
            probs = self.probs_late if use_late else self.probs_early
            batch = self._pack_batch(rng, B, T, probs, epoch_idx)
            epoch_idx += 1
            while not self._stop.is_set():
                try:
                    self._q.put((ver, batch), timeout=0.05)
                    break
                except queue.Full:
                    if ver != self._cfg_ver:
                        break


# ------------------------------------------------------------------ schedules & loss weights
def lr_and_mom_schedule(frac: float, step: int, warmup_steps: int, wsd_decay: float, min_lr_frac: float):
    if step <= warmup_steps:
        lr_s = max(0.05, float(step) / max(1, warmup_steps))
        mom = 0.85 + 0.10 * lr_s
        return lr_s, mom
    if frac < wsd_decay:
        return 1.0, 0.95
    u = min(1.0, max(0.0, (frac - wsd_decay) / max(1e-6, 1.0 - wsd_decay)))
    cos_s = 0.5 * (1.0 + math.cos(math.pi * u))
    lr_s = min_lr_frac + (1.0 - min_lr_frac) * cos_s
    mom = 0.95 - 0.10 * u
    return lr_s, mom


def make_cat_weight_lut(args, frac: float, device) -> torch.Tensor:
    if frac <= args.anneal_start:
        a = 1.0
    else:
        u = min(1.0, (frac - args.anneal_start) / max(1e-6, 1.0 - args.anneal_start))
        a = args.anneal_min + (1.0 - args.anneal_min) * 0.5 * (1.0 + math.cos(math.pi * u))
    w = [
        args.w_tool * a,       # 0: tool_dead
        args.w_sys * a,        # 1: sys
        args.w_user * a,       # 2: user
        args.w_think * a,      # 3: think_dead
        args.w_reply * a,      # 4: reply
        args.w_tc_shell * a,   # 5: tc_shell
        args.w_args_synth,     # 6: args_synth (unannealed!)
        args.w_args_copy,      # 7: args_copy (unannealed!)
        args.w_copy_src * a,   # 8: copy_src
    ]
    return torch.tensor(w, dtype=torch.float32, device=device)


# ------------------------------------------------------------------ main
def main():
    t_wall0 = time.perf_counter()
    args = parse_args()

    # Distributed init (works for torchrun 8xH100 AND single-process CPU/GPU smoke tests)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_cuda = torch.cuda.is_available()
    use_ddp = world > 1
    if use_ddp:
        backend = "nccl" if use_cuda else "gloo"
        dist.init_process_group(backend=backend)
    device = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    def log(msg):
        if rank == 0:
            dt = time.perf_counter() - t_wall0
            print(f"[{dt:6.1f}s] {msg}", flush=True)

    train_dir = os.path.join(args.data, "train")
    src_tok_path = os.path.join(args.data, "tokenizer", "tokenizer.json")
    src_toks = np.memmap(os.path.join(train_dir, "tokens.bin"), dtype=np.uint32, mode="r")
    src_offs = np.load(os.path.join(train_dir, "offsets.npy"))
    n_src_docs = len(src_offs)
    log(f"start CopyFormer-280M | world={world} device={device} src_docs={n_src_docs} seed={args.seed}")

    # 1. Start async metadata scan on rank 0 while fitting tokenizer + retokenizing
    meta_scanner = AsyncMetadataScanner(train_dir, n_src_docs, timeout_s=args.meta_timeout_s) if rank == 0 else None

    # 2. Fit lossless CopyTikTok on /data/train only
    t_fit0 = time.perf_counter()
    if rank == 0:
        copy_tok = fit_copy_tokenizer(
            src_toks, src_offs, src_tok_path,
            target_vocab=args.vocab,
            fit_docs=args.tok_fit_docs,
            slice_toks=args.tok_fit_slice_toks,
            max_mb=args.tok_fit_max_mb,
            tc_frac=args.tok_fit_tc_frac,
            seed=args.seed,
        )
        tok_payload = {
            "mergeable_ranks": [[list(k), int(v)] for k, v in copy_tok.mergeable_ranks.items()],
            "special_tokens": copy_tok.special_tokens,
            "pat_str": copy_tok.pat_str,
            "bos_id": copy_tok.bos_id,
            "eos_id": copy_tok.eos_id,
            "vocab_size": copy_tok.vocab_size,
        }
        tok_bytes = json.dumps(tok_payload).encode("utf-8")
    else:
        tok_bytes = None
    if use_ddp:
        obj = [tok_bytes]
        dist.broadcast_object_list(obj, src=0)
        tok_bytes = obj[0]
    if rank != 0:
        d = json.loads(tok_bytes.decode("utf-8"))
        copy_tok = M.CopyTikTok(
            mergeable_ranks={bytes(k): int(v) for k, v in d["mergeable_ranks"]},
            special_tokens={k: int(v) for k, v in d["special_tokens"].items()},
            pat_str=d["pat_str"],
            bos_id=int(d["bos_id"]),
            eos_id=int(d["eos_id"]),
            vocab_size=int(d["vocab_size"]),
        )
    log(f"CopyTikTok fit done in {time.perf_counter() - t_fit0:.1f}s | V={copy_tok.vocab_size} bos={copy_tok.bos_id} eos={copy_tok.eos_id}")

    # 3. Fused parallel Rust retokenize + inline 9-category tagger
    new_toks, new_cats, new_offs, tmp_dir, retok_stats = retokenize_and_tag_parallel(
        src_toks, src_offs, src_tok_path, copy_tok, rank, world, use_ddp
    )
    log(f"retok+tag done in {retok_stats['retok_tag_s']:.1f}s | docs={retok_stats['n_docs']} toks={retok_stats['total_toks']:,}")

    # 4. Join async metadata scan and broadcast document sampling probabilities
    if rank == 0:
        meta, meta_s, meta_err = meta_scanner.join()
        probs_early = compute_doc_weights(len(new_offs), meta, args.repo_alpha, args.res0_rel_early, args.dup_rel)
        probs_late = compute_doc_weights(len(new_offs), meta, args.repo_alpha, args.res0_rel_late, args.dup_rel)
        log(f"metadata join in {meta_s:.1f}s (err={meta_err})")
    else:
        probs_early = None
        probs_late = None
    if use_ddp:
        obj = [probs_early, probs_late]
        dist.broadcast_object_list(obj, src=0)
        probs_early, probs_late = obj

    # 5. Build CopyFormer model & ZeRO-1 NorMuonH optimizer
    win_sched = [int(x) for x in args.window_schedule.split(",")]
    mcfg = dict(
        vocab=copy_tok.vocab_size,
        bos_id=copy_tok.bos_id,
        eos_id=copy_tok.eos_id,
        hidden=args.hidden,
        layers=args.layers,
        heads=args.heads,
        kv_heads=args.kv_heads,
        head_dim=args.head_dim,
        rope_dim=args.rope_dim,
        inter=args.inter,
        atom_dim=(args.head_dim - args.rope_dim) // 4,
        ve_gate_dim=min(32, args.hidden),
        unet_skips=True,
        window_schedule=win_sched,
        rope_theta=args.rope_theta,
        eps=1e-6,
        seq_len=args.seq_len,
    )
    model = M.CopyFormer(mcfg).to(device)
    model.init_weights(args.seed)
    n_params = sum(p.numel() for p in model.parameters())
    n_trunk = sum(p.numel() for n, p in model.named_parameters() if not n.startswith(("embed.", "ve.", "atom_emb.", "lm_head.")))
    log(f"model CopyFormer built | total={n_params/1e6:.1f}M trunk={n_trunk/1e6:.1f}M")

    opt = OPT.CopyFormerOptim(
        model,
        rank=rank,
        world=world,
        lr_muon=args.lr_muon * args.lr_mult,
        lr_head=args.lr_head * args.lr_mult,
        lr_embed=args.lr_embed * args.lr_mult,
        lr_1d=args.lr_1d * args.lr_mult,
        lr_fast=args.lr_fast * args.lr_mult,
    )
    if rank == 0:
        b_desc = ", ".join(f"{b['n_real']}x{b['shape']}(pad={b['n_pad']-b['n_real']})" for b in opt.muon_buckets)
        log(f"ZeRO-1 NorMuonH buckets: {b_desc}")

    # Compile hot blocks + PolarExpress on CUDA
    if use_cuda and args.compile:
        M.compile_blocks(mode="default")
        OPT.compile_optim_helpers(mode="default")

    # RoPE tables & SMEM Dense CE workspace
    rope_cos, rope_sin = M.rope_tables(args.seq_len, args.rope_dim, args.rope_theta, device)
    ce_ws = CK.DenseBF16CEWorkspace(
        chunk=min(args.ce_chunk, args.seq_len),
        vocab=copy_tok.vocab_size,
        hidden=args.hidden,
        device=device,
        world=world,
        alloc_wgrad=True,
    )
    g_head_micro = torch.empty_like(opt.g_head_sh)
    if use_cuda and rank == 0:
        ok_ce = CK.verify_dense_bf16_ce(copy_tok.vocab_size, args.hidden, device)
        log(f"SM90 SMEM BF16 CE self-test: {ok_ce}")
    if use_ddp:
        dist.barrier()

    # Start async rotating FFD data loader (constant token count S = seq_len per microstep!)
    S_per_gpu = args.seq_len
    stage1_T = min(8192, args.seq_len)
    stage2_T = min(16384, args.seq_len)
    stage3_T = args.seq_len
    stage1_B = max(1, S_per_gpu // stage1_T)
    stage2_B = max(1, S_per_gpu // stage2_T)
    stage3_B = max(1, S_per_gpu // stage3_T)

    loader = RotatingFFDLoader(
        new_toks, new_cats, new_offs, probs_early, probs_late,
        eos_id=copy_tok.eos_id, rank=rank, world=world, seed=args.seed,
    )
    loader.set_stage(stage1_B, stage1_T, use_late=False)

    # 6. Training loop (wall-clock controlled)
    t_train0 = time.perf_counter()
    step = 0
    cur_stage = 1
    total_tokens_seen = 0
    loss_ema = 0.0
    args_loss_ema = 0.0
    t_last_log = t_train0
    steps_since_log = 0
    toks_since_log = 0

    try:
        while True:
            # Broadcast wall fraction from rank 0 so all ranks stop and switch stages identically
            if rank == 0:
                elapsed_train = time.perf_counter() - t_train0
                frac = min(1.0, elapsed_train / max(1.0, args.train_wall_target))
                stop_now = (elapsed_train >= args.train_wall_target) or (args.max_steps > 0 and step >= args.max_steps)
            else:
                frac = 0.0
                stop_now = False
            if use_ddp:
                ctrl = [frac, stop_now]
                dist.broadcast_object_list(ctrl, src=0)
                frac, stop_now = float(ctrl[0]), bool(ctrl[1])
            if stop_now:
                break

            step += 1

            # Determine active stage (constant S = B * T per GPU -> zero recompilation!)
            if frac < args.stage1_end:
                new_stage, B_cur, T_cur, accum, use_late = 1, stage1_B, stage1_T, 1, False
            elif frac < args.stage2_end:
                new_stage, B_cur, T_cur, accum, use_late = 2, stage2_B, stage2_T, 1, False
            else:
                new_stage, B_cur, T_cur, accum, use_late = 3, stage3_B, stage3_T, max(1, args.stage3_accum), True

            if new_stage != cur_stage:
                cur_stage = new_stage
                loader.set_stage(B_cur, T_cur, use_late=use_late)
                log(f"stage -> {cur_stage} | B={B_cur} T={T_cur} accum={accum} global_toks={world*B_cur*T_cur*accum:,}")

            batch_mult = float(accum)
            lr_s, mom = lr_and_mom_schedule(frac, step, args.warmup_steps, args.wsd_decay, args.min_lr_frac)
            lr_s *= (batch_mult ** args.crit_batch_exp)
            cat_lut = make_cat_weight_lut(args, frac, device)

            opt.zero_grad()
            opt.g_head_sh.zero_()
            head_works = []
            step_loss = 0.0
            step_args_nll = 0.0
            step_args_cnt = 0.0
            do_log = (step == 1 or step % args.log_every == 0)

            for mi in range(accum):
                ids_cpu, cats_cpu = loader.next_batch()
                ids_all = ids_cpu.to(device, non_blocking=True)
                cats_all = cats_cpu.to(device, non_blocking=True)
                x_in = ids_all[:, :-1]   # [B, T]
                y_tg = ids_all[:, 1:]    # [B, T]
                c_tg = cats_all[:, 1:]   # [B, T]

                cu, mx, pos = M.doc_boundaries_and_pos(x_in, copy_tok.eos_id)
                cos = rope_cos.index_select(0, pos)
                sin = rope_sin.index_select(0, pos)

                h = model.hidden(x_in.flatten(), pos, cos, sin, cu, mx)  # [S, D]
                y_flat = y_tg.reshape(-1)
                c_flat = c_tg.reshape(-1).long()
                w_flat = cat_lut.index_select(0, c_flat)
                # Mask out cross-document boundary predictions (where x_in == eos_id)
                valid_m = (x_in.reshape(-1) != copy_tok.eos_id).float()
                w_flat = w_flat * valid_m
                a_mask = (((c_flat == 6) | (c_flat == 7)).float()) * valid_m

                w_mean = w_flat.sum() * float(accum)
                w_work = None
                if use_ddp:
                    w_work = dist.all_reduce(w_mean, op=dist.ReduceOp.AVG, async_op=True)

                args_stats = [torch.zeros((), device=device), torch.zeros((), device=device)] if do_log else None
                if accum == 1:
                    ce_out = CK.FusedDenseBF16CE.apply(
                        h, model.lm_head.weight, y_flat, w_flat, a_mask, w_mean, w_work, 1.0,
                        ce_ws, opt.g_head_sh, head_works, args_stats, None, 0.0, True,
                    )
                    ce_out.backward()
                else:
                    micro_works = []
                    ce_out = CK.FusedDenseBF16CE.apply(
                        h, model.lm_head.weight, y_flat, w_flat, a_mask, w_mean, w_work, 1.0,
                        ce_ws, g_head_micro, micro_works, args_stats, None, 0.0, True,
                    )
                    ce_out.backward()
                    for w_op in micro_works:
                        w_op.wait()
                    opt.g_head_sh.add_(g_head_micro)

                if do_log:
                    step_loss += float(ce_out.detach().item())
                    step_args_nll += float(args_stats[0].item())
                    step_args_cnt += float(args_stats[1].item())

            grad_norm_t = opt.step(lr_scale=lr_s, mom=mom, batch_mult=batch_mult, head_works=head_works)

            step_toks = world * B_cur * T_cur * accum
            total_tokens_seen += step_toks
            steps_since_log += 1
            toks_since_log += step_toks

            if do_log:
                if use_cuda:
                    torch.cuda.synchronize()
                now = time.perf_counter()
                dt_log = max(1e-6, now - t_last_log)
                ms_step = 1000.0 * dt_log / max(1, steps_since_log)
                tok_s = toks_since_log / dt_log
                gn = float(grad_norm_t.item())
                loss_ema = step_loss if loss_ema == 0.0 else (0.8 * loss_ema + 0.2 * step_loss)
                a_nll = step_args_nll / max(1.0, step_args_cnt)
                args_loss_ema = a_nll if args_loss_ema == 0.0 else (0.8 * args_loss_ema + 0.2 * a_nll)
                log(
                    f"step {step:4d} | s{cur_stage} frac={frac:.2f} | loss={step_loss:.4f} args_nll={a_nll:.4f} (ema={args_loss_ema:.4f}) "
                    f"| gn={gn:.2f} lr_s={lr_s:.3f} | {ms_step:.1f}ms/st {tok_s/1e6:.2f}M tok/s | seen={total_tokens_seen/1e9:.3f}B"
                )
                t_last_log = now
                steps_since_log = 0
                toks_since_log = 0

        # 7. Gather FP32 master weights & save checkpoint
        if use_cuda:
            torch.cuda.synchronize()
        train_elapsed = time.perf_counter() - t_train0
        log(f"training finished | steps={step} train_s={train_elapsed:.1f}s seen={total_tokens_seen/1e9:.3f}B")

        sd = opt.gather_fp32_state_dict()
        head_fisher, cum_b2_h = opt.gather_head_fisher()
        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            torch.save(sd, os.path.join(args.out, "model.pt"))
            torch.save({"row_nu": head_fisher, "cum_b2": cum_b2_h}, os.path.join(args.out, "head_fisher.pt"))
            copy_tok.save(os.path.join(args.out, "tokenizer.json"))
            cfg_out = {
                "model": mcfg,
                "train": {
                    "seed": args.seed,
                    "steps": step,
                    "tokens_seen": total_tokens_seen,
                    "train_seconds": round(train_elapsed, 2),
                    "total_wall_seconds": round(time.perf_counter() - t_wall0, 2),
                    "retok_stats": retok_stats,
                },
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            log(f"saved checkpoint to {args.out} | total_wall={time.perf_counter() - t_wall0:.1f}s")
    finally:
        loader.close()
        if use_ddp:
            dist.barrier()
        if rank == 0 and tmp_dir and os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)
        if use_ddp:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
