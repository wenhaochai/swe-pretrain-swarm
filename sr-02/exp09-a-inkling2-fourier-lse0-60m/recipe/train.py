"""Group A `[A][60m]` Unlooped 16L Inkling 2 Mini (`D=1024, 3:1 SWA:Full, block=4, 293.8M`) + IsoNormFourierFA3 + LSE0 Trainer.

Pure-static causal LM (`test_time_adaptation = false`, `0.000 s` evaluation overhead) implementing the
`exp09` Group A trunk & objective upgrades validated in 20-job controlled ablation (`b8fu52qzl`, `-0.16170 BPB`, `4/4`):
  1. Unlooped `16L x 1024D` `Inkling2Mini` (`loop_num_passes = 1`, `I = 3072`, `H = 16`, `KV = 4`, `hd = 64`),
     `3:1` SWA-1024 : Full-32K (`sliding_window_pattern = 4` -> `4` Full-32K layers at `L3, L7, L11, L15`),
     `BlockAttnRes` `block = 4` (`(0, 4, 8, 12)` + `final_input_query`), `SublayerScale(2.0, 0.5)` +
     `mlp_down_radius_scale = 1/sqrt(6)` (`-0.02431 BPB`, `4/4`), `indep_head = True`, `checkpoint_loop = False`,
     64-aligned horizontal projection GEMM fusion (`-224` small GEMM launches/step), and `0.0000%` `ShardedInklingMuonH`
     ZeRO-1 bucket padding (`{16, 16, 16, 40, 48, 48}` on `world_size = 8`).
  2. `IsoNormFourierFA3` (`fourier_near = 128, fourier_nfreq = 32` -> native Hopper WGMMA FA3 `hd = 128` with 0 pad cols
     over `[0, W)`/`[0, 32K)` + 3-tile Near-128 Triton delta + orthogonalized `(near + nfreq = 160)` `rel_proj`) +
     `inkling_static_sconv` + `inkling_sconv` + `inkling_attnres` + `FusedDenseBF16CE`.
  3. `Sqrt-Repo-Balanced Fixed ArgsOnly-LSE0` `head_bias` (`logsumexp(head_bias) == 0.0`, `dev_access == 0`,
     `-0.15772 BPB`, `4/4`) + Constant-`N_loc = 32,768` 3-stage curriculum (`S1: 16Kx16 ga=1 -> S2: 32Kx8 ga=1 -> S3: 32Kx8 ga=2`).
  4. Anti-memorization & token-efficiency stack: `CopyTikTok` (`V=32,768`) + dual-corpus `SystemBodyMacro(4)` +
     `cat=9` empty-`{}` `<tool_args>` demotion + compile-away 4-channel `DualSurface` (`fold_dual_surface_()`) +
     `ShardedInklingMuonH` + `RowEq-AdamH(0.15)` + `FBall-Head(0.85)` + `AdamC(emb_wd=0.04)` + `z_loss=2e-4` +
     `ToolCallMTPAdapter` + runtime-discovered `/data/train/extra/` streaming (`ctx_warmup=2048`, `64`-spaced tail) +
     Split-A `{raw_final, plain_swa, sph_swa, sph_pema, half_pema}` gate + Split-B `1/tau*` `(lm_head, head_bias)` calibration.
"""
import time as _early_time

_T0_IMPORT = _early_time.perf_counter()

import os as _early_os
import sys as _early_sys
import tempfile as _early_tempfile

_RANK_TAG = _early_os.environ.get(
    "LOCAL_RANK", _early_os.environ.get("RANK", str(_early_os.getpid()))
)
_JOB_UID = _early_os.environ.get("SLURM_JOB_ID", str(_early_os.getppid()))
_JIT_BASE = f"/tmp/nanotb_jit_{_JOB_UID}_r{_RANK_TAG}"
for _jit_sub in ("", "/tmp", "/inductor", "/triton", "/nv_cache", "/torch_ext"):
    _jit_d = f"{_JIT_BASE}{_jit_sub}"
    _early_os.makedirs(_jit_d, exist_ok=True)
    try:
        _early_os.chmod(_jit_d, 0o755)
    except OSError:
        pass
_early_os.environ["TMPDIR"] = f"{_JIT_BASE}/tmp"
_early_os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_JIT_BASE}/inductor"
_early_os.environ["TRITON_CACHE_DIR"] = f"{_JIT_BASE}/triton"
_early_os.environ["CUDA_CACHE_PATH"] = f"{_JIT_BASE}/nv_cache"
_early_os.environ["TORCH_EXTENSIONS_DIR"] = f"{_JIT_BASE}/torch_ext"
_early_tempfile.tempdir = f"{_JIT_BASE}/tmp"
_early_os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
_early_os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from collections import Counter
import gc
import glob
import gzip
import hashlib
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from nanotb import clock
import atomic_tagger as AT
import cuda_kernels as CK
import extra_stream as ES
import lexical as LEX
import model as M
import optim_zero1 as OZ
import source_bytes as SB


# ==============================================================================
# 0. Strict `dev_access == 0` Data-Root Resolution & Metadata Extraction (§1.2)
# ==============================================================================
_RE_REPO_KEY = re.compile(r"([A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+)")
_RE_REPO_PATH_STR = re.compile(
    r"/(?:[a-z][a-z0-9_-]{1,15}|home/[^/\s\"']+)/([A-Za-z0-9][A-Za-z0-9_.\-]{2,63})(?:/|\b)"
)
_REPO_PATH_SKIP = frozenset({
    "bin", "boot", "dev", "etc", "home", "lib", "lib64", "media", "mnt", "opt",
    "proc", "root", "run", "sbin", "srv", "sys", "tmp", "usr", "var",
    "python", "python3", "site-packages", "dist-packages", "workspace",
})
_RE_DIFF_FILE = re.compile(r"(?:diff --git a/|\+\+\+ b/)([A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+)")
_LN2 = math.log(2.0)


def _has_train_files(d: str) -> bool:
    return os.path.isfile(os.path.join(d, "tokens.bin")) and (
        os.path.isfile(os.path.join(d, "offsets.npy"))
        or os.path.isfile(os.path.join(d, "offsets.bin"))
    )


def resolve_train_dir_and_tok(data_arg: str):
    """Resolve `(train_dir, tok_path)` without EVER listing/statting parent `--data` entries (`dev_access == 0`)."""
    p = os.path.abspath(data_arg)
    sub_train = os.path.join(p, "train")
    if _has_train_files(sub_train):
        train_dir = sub_train
        tok_cands = (
            os.path.join(p, "tokenizer", "tokenizer.json"),
            os.path.join(train_dir, "tokenizer", "tokenizer.json"),
            os.path.join(train_dir, "tokenizer.json"),
        )
    elif _has_train_files(p):
        train_dir = p
        parent_dir = os.path.dirname(p)
        tok_cands = (
            os.path.join(parent_dir, "tokenizer", "tokenizer.json"),
            os.path.join(train_dir, "tokenizer", "tokenizer.json"),
            os.path.join(train_dir, "tokenizer.json"),
        )
    else:
        raise FileNotFoundError(f"Could not locate train/tokens.bin under {data_arg!r}")

    for tk_cand in tok_cands:
        if os.path.isfile(tk_cand):
            return train_dir, tk_cand
    raise FileNotFoundError(f"Could not locate tokenizer/tokenizer.json for {data_arg!r}")


def load_source_tokens(train_dir: str):
    toks = np.memmap(os.path.join(train_dir, "tokens.bin"), dtype=np.uint32, mode="r")
    npy_p = os.path.join(train_dir, "offsets.npy")
    if os.path.isfile(npy_p):
        offs = np.load(npy_p)
    else:
        raw = np.fromfile(os.path.join(train_dir, "offsets.bin"), dtype=np.int64)
        offs = np.stack([raw[:-1], raw[1:]], axis=1) if raw.ndim == 1 else raw
    return toks, offs


def _gpt2_unicode_to_byte() -> dict[str, int]:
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


class SourceDecoder:
    """Fast PyArrow `PackedBytes`-backed byte-exact decoder for source `tokens.bin` + `tokenizer.json`."""

    def __init__(self, tok_path: str):
        u2b = _gpt2_unicode_to_byte()
        with open(tok_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        vocab = raw.get("model", {}).get("vocab", {})
        added = raw.get("added_tokens", [])
        spec_b = {int(t["id"]): t["content"].encode("utf-8") for t in added}
        spec_s = {t["content"]: int(t["id"]) for t in added}
        max_id = max(
            max(vocab.values()) if vocab else 0,
            max(spec_b.keys()) if spec_b else 0,
        )
        pb = [b""] * (max_id + 1)
        for k, i in vocab.items():
            try:
                pb[int(i)] = bytes(u2b[c] for c in k)
            except KeyError:
                pb[int(i)] = k.encode("utf-8")
        for i, b in spec_b.items():
            pb[i] = b
        self.pb = pb
        self._fast_text = SB.PackedBytes(pb).text
        self.bos_id = spec_s.get("<|begin_of_text|>", M.BOS_ID)
        self.eos_id = spec_s.get("<|end_of_text|>", M.EOS_ID)

    def decode_body(self, toks: np.ndarray, slo: int, shi: int):
        has_bos = (shi > slo) and (int(toks[slo]) == self.bos_id)
        has_eos = (shi > slo + int(has_bos)) and (int(toks[shi - 1]) == self.eos_id)
        lo = slo + int(has_bos)
        hi = shi - int(has_eos)
        if hi <= lo:
            return "", has_bos, has_eos
        return self._fast_text(toks[lo:hi]), has_bos, has_eos


def _extract_repo_name_str(s: str) -> str:
    if not s:
        return ""
    head = s[:8192]
    for m in _RE_REPO_PATH_STR.finditer(head):
        cand = m.group(1).lower()
        if cand not in _REPO_PATH_SKIP and len(cand) >= 2:
            return cand
    md = _RE_DIFF_FILE.search(head)
    if md:
        return md.group(1).split("/")[0].lower()
    return ""


def _canon_repo_key(raw_repo: str) -> str:
    if not raw_repo:
        return ""
    s = str(raw_repo).strip().lower()
    m = _RE_REPO_KEY.search(s)
    if m:
        s = m.group(1)
    s = s.replace("/", "_")
    return re.sub(r"[^a-z0-9_.\-]+", "", s)


_META_SUBPROC_CODE = r"""
import gzip, json, os, re, sys
path, out_path, n_exp_s = sys.argv[1], sys.argv[2], int(sys.argv[3])
RE_RK = re.compile(rb'"repo_key"\s*:\s*"([^"]+)"')
RE_RP = re.compile(rb'"repo"\s*:\s*"([^"]+)"')
RE_ID = re.compile(rb'"instance_id"\s*:\s*"([^"]+)"')
RE_RV = re.compile(rb'"resolved"\s*:\s*(true|false|1|0)', re.I)

def iter_chunks(p):
    if p.endswith(".gz"):
        try:
            import pyarrow as pa
            with pa.input_stream(p, compression="gzip", buffer_size=16 << 20) as st:
                while True:
                    b = st.read(8 << 20)
                    if not b:
                        break
                    yield b
            return
        except Exception:
            pass
        with gzip.open(p, "rb") as f:
            while True:
                b = f.read(8 << 20)
                if not b:
                    break
                yield b
    else:
        with open(p, "rb") as f:
            while True:
                b = f.read(8 << 20)
                if not b:
                    break
                yield b

rows = []
def emit_hdr(hb):
    mr = RE_RV.search(hb)
    rvi = -1
    if mr:
        v = mr.group(1).lower()
        rvi = 1 if v in (b"1", b"true") else 0
    mk = RE_RK.search(hb) or RE_RP.search(hb)
    rk = ""
    if mk:
        rk = mk.group(1).decode("utf-8", "ignore")
    else:
        mi = RE_ID.search(hb)
        if mi:
            iid = mi.group(1).decode("utf-8", "ignore")
            rk = iid.rsplit("_pr", 1)[0] if "_pr" in iid else iid
    rk = rk.replace("\t", " ").replace("\n", " ")
    rows.append(f"{rvi}\t{rk}\n")

hdr_buf = bytearray()
need_hdr = True
done = False
for chunk in iter_chunks(path):
    if done:
        break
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
                    if len(rows) >= n_exp_s:
                        done = True
                        break
                hdr_buf.clear()
                pos = nl + 1
                need_hdr = True
            else:
                rem = 1024 - len(hdr_buf)
                if rem > 0:
                    hdr_buf.extend(chunk[pos:min(clen, pos + rem)])
                if len(hdr_buf) >= 1024:
                    need_hdr = False
                break
        else:
            nl = chunk.find(b"\n", pos)
            if nl >= 0:
                if hdr_buf:
                    emit_hdr(bytes(hdr_buf))
                    if len(rows) >= n_exp_s:
                        done = True
                        break
                hdr_buf.clear()
                pos = nl + 1
                need_hdr = True
            else:
                break
if (not done) and hdr_buf and len(rows) < n_exp_s:
    emit_hdr(bytes(hdr_buf))

with open(out_path, "w", encoding="utf-8") as out:
    out.writelines(rows)
"""


class AsyncMetadataScanner:
    """Rank-0 zero-GIL `subprocess.Popen` (`CUDA_VISIBLE_DEVICES=""`) PyArrow 1KB-header scanner."""

    def __init__(self, train_dir: str, n_expected: int, timeout_s: float = 120.0):
        self.n_expected = int(n_expected)
        self.timeout_s = float(timeout_s)
        self._t0 = time.perf_counter()
        self._proc = None
        self._tmp_tsv = None
        cand_files = sorted(
            glob.glob(os.path.join(train_dir, "sessions*.jsonl.gz"))
            + glob.glob(os.path.join(train_dir, "traces*.jsonl.gz"))
            + glob.glob(os.path.join(train_dir, "sessions*.jsonl"))
        )
        if cand_files and self.n_expected > 0:
            fd, self._tmp_tsv = tempfile.mkstemp(prefix="nanotb_meta_", suffix=".tsv")
            os.close(fd)
            env_m = dict(os.environ)
            env_m["CUDA_VISIBLE_DEVICES"] = ""
            self._proc = subprocess.Popen(
                [sys.executable, "-I", "-c", _META_SUBPROC_CODE, cand_files[0], self._tmp_tsv, str(self.n_expected)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                env=env_m,
            )

    def _cleanup(self):
        if self._tmp_tsv and os.path.exists(self._tmp_tsv):
            try:
                os.remove(self._tmp_tsv)
            except OSError:
                pass
        self._tmp_tsv = None

    def result(self):
        resolved = np.full(self.n_expected, -1, dtype=np.int8)
        repos = [""] * self.n_expected
        if self._proc is None:
            return {"found": False, "resolved": resolved, "repos": repos, "n_parsed": 0}, None, 0.0
        err_msg = None
        try:
            _, err_b = self._proc.communicate(timeout=self.timeout_s)
            rc = self._proc.returncode
            self._proc = None
            if rc != 0:
                err_msg = f"meta_rc={rc}:{(err_b or b'').decode('utf-8', 'ignore')[:160]}"
            elif self._tmp_tsv and os.path.isfile(self._tmp_tsv):
                idx = 0
                with open(self._tmp_tsv, "r", encoding="utf-8") as f:
                    for ln in f:
                        if idx >= self.n_expected:
                            break
                        parts = ln.rstrip("\r\n").split("\t")
                        if parts:
                            try:
                                resolved[idx] = int(parts[0])
                            except ValueError:
                                pass
                            if len(parts) > 1 and parts[1]:
                                repos[idx] = _canon_repo_key(parts[1])
                        idx += 1
                self._cleanup()
                return {"found": idx > 0, "resolved": resolved, "repos": repos, "n_parsed": idx}, None, time.perf_counter() - self._t0
        except subprocess.TimeoutExpired:
            try:
                self._proc.kill()
                self._proc.wait(timeout=2.0)
            except Exception:
                pass
            self._proc = None
            err_msg = f"meta_timeout>{self.timeout_s:.0f}s"
        except Exception as e:
            err_msg = repr(e)
        self._cleanup()
        return {"found": False, "resolved": resolved, "repos": repos, "n_parsed": 0}, err_msg, time.perf_counter() - self._t0


# ==============================================================================
# 1. Domain-Matched `CopyTikTok` (`V=32,768`) + Lossless `SystemBodyMacro(4)`
# ==============================================================================
def _bytes_to_unicode_inv() -> dict[str, int]:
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


def _discover_system_body_macros(sample_texts: list[str], max_macros: int = 2) -> list[str]:
    """Runtime-discover frequent recurring system-turn bodies matching `M.SYSTEM_HEADER` (`§1.2`-safe)."""
    if max_macros <= 0:
        return []
    counts = Counter()
    s_open = M.SYSTEM_HEADER
    s_close = "<|eot_id|>"
    for txt in sample_texts:
        if not txt:
            continue
        start = len("<|begin_of_text|>") if txt.startswith("<|begin_of_text|>") else 0
        if txt.startswith(s_open, start):
            b0 = start + len(s_open)
            i1 = txt.find(s_close, b0, b0 + 32780)
            if i1 > b0 + 256:
                counts[txt[b0:i1]] += 1
    n_tot = max(1, len(sample_texts))
    out = []
    for body, c in counts.most_common(max_macros * 2):
        if c >= max(4, int(0.03 * n_tot)):
            out.append(body)
            if len(out) >= max_macros:
                break
    return out


def fit_copy_tokenizer(
    src_tok_path: str,
    src_toks: np.ndarray,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    target_vocab: int = 32768,
    sample_docs: int = 2600,
    seed: int = 42,
    macro_tok: int = 4,
    world: int = 1,
    eligible_doc_indices: np.ndarray | None = None,
    extra_root: str = "",
) -> tuple[M.CopyTikTok, float, list[str]]:
    """Fit domain-matched `CopyTikTok` (`ISO_HOMO_COPY_BPE_PAT`, `V=32,768`) + dual-corpus `SystemBodyMacro`."""
    t0 = time.perf_counter()
    with open(src_tok_path, "r", encoding="utf-8") as f:
        src_cfg = json.load(f)

    specials = []
    special_set = set()
    for at in src_cfg.get("added_tokens", []):
        c_str = at.get("content", "")
        if c_str and c_str not in special_set:
            specials.append(c_str)
            special_set.add(c_str)
    for req in (
        "<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>",
        "<think>", "</think>", "<tool_call>", "</tool_call>",
    ):
        if req not in special_set:
            specials.append(req)
            special_set.add(req)

    rng = np.random.default_rng(seed)
    pool_idx = (
        np.asarray(eligible_doc_indices, dtype=np.int64)
        if eligible_doc_indices is not None and len(eligible_doc_indices) > 0
        else np.arange(len(src_offs), dtype=np.int64)
    )
    n_pick = min(int(sample_docs), len(pool_idx))
    picked = np.sort(rng.choice(pool_idx, size=n_pick, replace=False))

    sample_texts = []
    for di in picked:
        lo, hi = int(src_offs[di, 0]), int(src_offs[di, 1])
        s, _, _ = src_dec.decode_body(src_toks, lo, hi)
        if s:
            sample_texts.append(s)

    max_m = max(0, int(macro_tok))
    bodies = _discover_system_body_macros(sample_texts, max_macros=max_m)
    if max_m > len(bodies) and extra_root and os.path.isdir(extra_root):
        seen_bodies = set(bodies)
        for gz_path in sorted(glob.glob(os.path.join(extra_root, "*", "sessions.jsonl.gz"))):
            if len(bodies) >= max_m:
                break
            sub_texts = []
            try:
                with gzip.open(gz_path, "rb") as gf:
                    for _ in range(24):
                        ln = gf.readline()
                        if not ln:
                            break
                        try:
                            txt = json.loads(ln).get("text", "")
                            if txt:
                                sub_texts.append(txt)
                        except Exception:
                            pass
            except Exception:
                pass
            for b_ex in _discover_system_body_macros(sub_texts, max_macros=1):
                if b_ex not in seen_bodies and len(bodies) < max_m:
                    bodies.append(b_ex)
                    seen_bodies.add(b_ex)

    chunks = []
    tc_re = re.compile(r"<tool_call>.*?</tool_call>", re.S)
    for s in sample_texts:
        sc = s
        for b_sys in bodies:
            if b_sys in sc:
                sc = sc.replace(b_sys, "\n")
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\n")
        for j in range(0, min(len(sc), 16384), 4096):
            chunks.append(sc[j:j + 4096])
        for m in tc_re.finditer(s):
            chunks.append(m.group(0)[:4096])

    pat_str = M.ISO_HOMO_COPY_BPE_PAT
    n_bpe = max(256, int(target_vocab) - len(specials) - len(bodies))
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(pat_str), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=n_bpe,
        min_frequency=2,
        special_tokens=[],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(chunks, trainer=trainer)

    u2b = _bytes_to_unicode_inv()
    rt = json.loads(tok.to_str())
    mergeable_ranks = {bytes([b]): b for b in range(256)}
    nxt = 256
    for m in rt["model"]["merges"]:
        if nxt >= n_bpe:
            break
        a, b = m if isinstance(m, (list, tuple)) else m.split(" ", 1)
        ab = bytes(u2b[c] for c in a) + bytes(u2b[c] for c in b)
        if ab not in mergeable_ranks:
            mergeable_ranks[ab] = nxt
            nxt += 1

    special_map = {}
    for s in specials:
        special_map[s] = nxt
        nxt += 1

    sys_map = {}
    for b_sys in bodies:
        sys_map[b_sys] = nxt
        nxt += 1

    align = max(128, int(world))
    vocab_size = max(int(target_vocab), nxt)
    vocab_size = ((vocab_size + align - 1) // align) * align

    ctok = M.CopyTikTok(
        pat_str=pat_str,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
        vocab_size=vocab_size,
        bos_id=special_map["<|begin_of_text|>"],
        eos_id=special_map["<|end_of_text|>"],
        system_bodies=sys_map or None,
    )
    for s in sample_texts[:min(6, len(sample_texts))]:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip verification failed"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CopyTikTok token_offsets length mismatch"
    return ctok, time.perf_counter() - t0, sample_texts


# ==============================================================================
# 2. Exact CPU Role + Prequential/Source + `cat=9` Empty-Args Tagger
# ==============================================================================
class _BaseToolArgsTokenTagger:
    """Base transducer-canonicalized token role tagger extended by `AT.AtomicThinkMixin`."""

    def __init__(self, tok: M.CopyTikTok):
        self.tok = tok
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.enabled = (
            self.sh_id is not None and self.eh_id is not None and self.eot_id is not None
        )
        self.asst_ids = tok.encode("assistant") if self.enabled else []
        self.user_ids = tok.encode("user") if self.enabled else []
        self.sys_ids = tok.encode("system") if self.enabled else []

        _, _, canon_lut, _ = M.build_transducer_conjugate_tables(tok, tok.vocab_size)
        self.canon_lut = canon_lut

    @staticmethod
    def _match_role(ids: np.ndarray, p: int, role_ids: list[int], eh_id: int) -> bool:
        rlen = len(role_ids)
        end = p + 1 + rlen
        if end >= len(ids) or int(ids[end]) != eh_id:
            return False
        for k in range(rlen):
            if int(ids[p + 1 + k]) != role_ids[k]:
                return False
        return True


class ToolArgsTokenTagger(AT.AtomicThinkMixin, _BaseToolArgsTokenTagger):
    """Exact CPU role + `<tool_args>` tagger (`cat=0..9`, `demote_empty_args=True` by default)."""

    def tag_session_slice(
        self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int, demote_empty_args: bool = True
    ) -> np.ndarray:
        return super().tag_session_slice(ids_no_eos, c_lo, c_hi, demote_empty_args=demote_empty_args)


# ==============================================================================
# 3. DDP-Parallel Retokenize + Pre-Tag Corpus (Rank-0 Collective Safe)
# ==============================================================================
def _pick_retok_dir(est_bytes: int, fallback_parent: str) -> str:
    need = int(est_bytes * 2.6) + (2 << 30)
    for base in (fallback_parent, tempfile.gettempdir()):
        try:
            if base and os.path.isdir(base) and os.access(base, os.W_OK):
                if shutil.disk_usage(base).free > need:
                    return tempfile.mkdtemp(prefix="nanotb_retok_", dir=base)
        except OSError:
            continue
    return tempfile.mkdtemp(prefix="nanotb_retok_")


def _find_first_asst_pos(head_u16: np.ndarray, tagger: ToolArgsTokenTagger) -> int:
    if not tagger.enabled:
        return -1
    for p in np.flatnonzero(head_u16 == tagger.sh_id):
        p_i = int(p)
        if tagger._match_role(head_u16, p_i, tagger.asst_ids, tagger.eh_id):
            return p_i
    return -1


def _compute_doc_hashes(arr_u16: np.ndarray, tagger: ToolArgsTokenTagger):
    n_t = len(arr_u16)
    if n_t == 0:
        return np.uint64(0), np.uint64(0)
    head = arr_u16[:min(n_t, 4096)]
    end_u = _find_first_asst_pos(head, tagger)
    if end_u <= 0:
        eots = np.flatnonzero(head == tagger.eot_id) if tagger.eot_id is not None else ()
        end_u = int(eots[1]) + 1 if len(eots) >= 2 else (int(eots[0]) + 1 if len(eots) == 1 else min(n_t, 512))
    ph = int.from_bytes(hashlib.blake2b(head[:end_u].tobytes(), digest_size=8).digest(), "little")
    sess_span = head[end_u:min(len(head), end_u + 1024)] if end_u < len(head) else head[:min(len(head), 1024)]
    sh = int.from_bytes(hashlib.blake2b(sess_span.tobytes(), digest_size=8, person=b"s_rot").digest(), "little")
    return np.uint64(ph), np.uint64(sh)


def retokenize_and_tag_ddp(
    src_toks: np.ndarray,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    ctok: M.CopyTikTok,
    tagger: ToolArgsTokenTagger,
    doc_indices: np.ndarray,
    out_dir: str,
    rank: int,
    world: int,
    use_ddp: bool,
    demote_empty_args: bool = True,
):
    """Parallel single-pass retokenize + `ToolArgsTokenTagger` across all `world` ranks (zero `fork()`)."""
    t0 = time.perf_counter()
    n_docs = len(doc_indices)
    if rank == 0:
        try:
            est_b = int(int(src_offs[-1, 1]) * (n_docs / max(1, len(src_offs))) * 2.5) if n_docs > 0 else (1 << 20)
            tmp_dir = _pick_retok_dir(est_b, out_dir)
            box = [tmp_dir, None]
        except Exception as td_exc:
            traceback.print_exc()
            try:
                tmp_dir = tempfile.mkdtemp(prefix="nanotb_retok_")
                box = [tmp_dir, None]
            except Exception as td_exc2:
                traceback.print_exc()
                box = [None, repr(td_exc2)]
    else:
        box = [None, None]
    if use_ddp:
        dist.broadcast_object_list(box, src=0)
    if box[1] is not None or box[0] is None:
        raise RuntimeError(f"Rank-0 retokenize temp dir failed: {box[1]}")
    tmp_dir = box[0]

    cpu_cap = int(os.environ.get("NANOTB_CPU_THREADS", "0") or "0")
    host_cpus = min(cpu_cap, os.cpu_count() or 8) if cpu_cap > 0 else (os.cpu_count() or 8)
    threads_per_rank = max(1, min(16, host_cpus // max(1, world)))
    bounds = np.linspace(0, n_docs, world + 1, dtype=np.int64)
    d0, d1 = int(bounds[rank]), int(bounds[rank + 1])
    my_docs = doc_indices[d0:d1]

    tok_sh_path = os.path.join(tmp_dir, f"tok_{rank}.u16")
    cat_sh_path = os.path.join(tmp_dir, f"cat_{rank}.u8")
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)
    my_lens = []
    my_phs = []
    my_shs = []
    my_repo_fbs = []
    my_hist = np.zeros(10, dtype=np.int64)

    bs_enc = 64
    with open(tok_sh_path, "wb") as f_tok, open(cat_sh_path, "wb") as f_cat:
        for i0 in range(0, len(my_docs), bs_enc):
            batch_idx = my_docs[i0:i0 + bs_enc]
            texts = []
            flags = []
            for idx in batch_idx:
                s, hb, he = src_dec.decode_body(src_toks, int(src_offs[int(idx), 0]), int(src_offs[int(idx), 1]))
                texts.append(s)
                flags.append((hb, he))
                my_repo_fbs.append(_extract_repo_name_str(s) if s else "")
            enc_list = ctok.encode_batch(texts, num_threads=threads_per_rank)
            tok_parts = []
            cat_parts = []
            for ids, (hb, he) in zip(enc_list, flags):
                n_i = len(ids) + int(hb) + int(he)
                arr = np.empty(n_i, dtype=np.uint16)
                pw = 0
                if hb:
                    arr[0] = bos_id
                    pw = 1
                if ids:
                    arr[pw:pw + len(ids)] = ids
                    pw += len(ids)
                if he:
                    arr[pw] = eos_id
                ids_no_eos = np.asarray(arr[:n_i - int(he)], dtype=np.int64)
                c_arr = tagger.tag_session_slice(ids_no_eos, 0, n_i, demote_empty_args=bool(demote_empty_args))
                my_hist += np.bincount(c_arr, minlength=10)[:10]
                ph, sh = _compute_doc_hashes(arr, tagger)
                my_lens.append(n_i)
                my_phs.append(int(ph))
                my_shs.append(int(sh))
                tok_parts.append(arr)
                cat_parts.append(c_arr)
            if tok_parts:
                f_tok.write(np.concatenate(tok_parts).tobytes())
                f_cat.write(np.concatenate(cat_parts).tobytes())

    my_pack = (my_lens, my_phs, my_shs, my_repo_fbs, my_hist.tolist())
    if use_ddp:
        gathered = [None] * world
        dist.all_gather_object(gathered, my_pack)
    else:
        gathered = [my_pack]

    shard_toks = [int(sum(g[0])) for g in gathered]
    total_toks = sum(shard_toks)
    merged_tok_path = os.path.join(tmp_dir, "merged.u16")
    merged_cat_path = os.path.join(tmp_dir, "merged_cats.u8")

    if rank == 0:
        try:
            with open(merged_tok_path, "wb") as ft:
                ft.truncate(total_toks * 2)
            with open(merged_cat_path, "wb") as fc:
                fc.truncate(total_toks)
            trunc_box = [None]
        except Exception as tr_exc:
            traceback.print_exc()
            trunc_box = [repr(tr_exc)]
    else:
        trunc_box = [None]
    if use_ddp:
        dist.broadcast_object_list(trunc_box, src=0)
    if trunc_box[0] is not None:
        raise RuntimeError(f"Rank-0 merged file truncate failed: {trunc_box[0]}")
    if use_ddp:
        dist.barrier()

    tok_off = sum(shard_toks[:rank])
    if shard_toks[rank] > 0:
        for sh_p, out_p, b_mul in (
            (tok_sh_path, merged_tok_path, 2),
            (cat_sh_path, merged_cat_path, 1),
        ):
            fd_out = os.open(out_p, os.O_WRONLY)
            try:
                with open(sh_p, "rb") as f_in:
                    cur = tok_off * b_mul
                    while True:
                        buf = f_in.read(16 << 20)
                        if not buf:
                            break
                        os.pwrite(fd_out, buf, cur)
                        cur += len(buf)
            finally:
                os.close(fd_out)
    for sh_p in (tok_sh_path, cat_sh_path):
        try:
            os.unlink(sh_p)
        except OSError:
            pass
    if use_ddp:
        dist.barrier()

    flat_lens = np.concatenate([np.asarray(g[0], dtype=np.int64) for g in gathered if g[0]]) if total_toks > 0 else np.zeros(0, dtype=np.int64)
    phs_all = np.concatenate([np.asarray(g[1], dtype=np.uint64) for g in gathered if g[1]]) if total_toks > 0 else np.zeros(0, dtype=np.uint64)
    shs_all = np.concatenate([np.asarray(g[2], dtype=np.uint64) for g in gathered if g[2]]) if total_toks > 0 else np.zeros(0, dtype=np.uint64)
    repo_fbs = [rk for g in gathered for rk in g[3]]
    cat_hist = sum((np.asarray(g[4], dtype=np.int64) for g in gathered), np.zeros(10, dtype=np.int64))

    offs = np.zeros((len(flat_lens), 2), dtype=np.int64)
    if len(flat_lens) > 0:
        ends = np.cumsum(flat_lens, dtype=np.int64)
        offs[:, 1] = ends
        offs[1:, 0] = ends[:-1]

    toks_mmap = np.memmap(merged_tok_path, dtype=np.uint16, mode="r", shape=(max(1, total_toks),))[:total_toks]
    cats_mmap = np.memmap(merged_cat_path, dtype=np.uint8, mode="r", shape=(max(1, total_toks),))[:total_toks]
    return toks_mmap, cats_mmap, offs, tmp_dir, {
        "n_docs": int(len(offs)),
        "total_toks": int(total_toks),
        "phs": phs_all,
        "shs": shs_all,
        "repo_fbs": repo_fbs,
        "cat_hist": cat_hist,
        "retok_s": round(time.perf_counter() - t0, 2),
    }


# ==============================================================================
# 4. Repo-Disjoint Holdout Split, Quality/Prompt-Dedup Filter & Epoch Bin Packer
# ==============================================================================
def build_splits_and_resampler(
    offs: np.ndarray,
    phs: np.ndarray,
    repo_fbs: list[str],
    meta: dict,
    val_docs_target: int = 96,
    res0_keep: float = 0.0,
    prompt_cap: int = 2,
    repo_pow: float = 0.50,
    repo_cap: int = 80,
    sub10_proxy: bool = False,
    seed: int = 42,
):
    """Build strict repo-disjoint Split-A + Split-B validation sets & quality/repo-balanced train sampler."""
    n_docs = len(offs)
    resolved = meta["resolved"][:n_docs] if meta["found"] else np.full(n_docs, -1, dtype=np.int8)
    raw_repos = meta["repos"][:n_docs] if meta["found"] else [""] * n_docs
    repo_keys = [
        (raw_repos[i] if raw_repos[i] else _canon_repo_key(repo_fbs[i]))
        for i in range(n_docs)
    ]
    has_res = bool(np.any(resolved == 1)) and bool(np.any(resolved == 0))
    doc_lens = offs[:, 1] - offs[:, 0]

    by_group = {}
    for i in range(n_docs):
        gk = f"r:{repo_keys[i]}" if repo_keys[i] else f"p:{int(phs[i]) & 0xFFFFFFFF:08x}"
        by_group.setdefault(gk, []).append(i)

    rng = np.random.default_rng(seed + 71)
    group_keys = sorted(by_group.keys())
    rng.shuffle(group_keys)

    val_target = min(max(4, int(val_docs_target)), max(4, n_docs // 5))
    val_groups = []
    val_cand_docs = []
    for gk in group_keys:
        if not gk.startswith("r:"):
            continue
        g_docs = by_group[gk]
        if len(g_docs) > max(16, val_target // 2):
            continue
        good = [d for d in g_docs if doc_lens[d] >= 256 and (not has_res or resolved[d] == 1)]
        if not good:
            continue
        val_groups.append(gk)
        val_cand_docs.extend(good[:3])
        if len(val_cand_docs) >= val_target:
            break

    if len(val_cand_docs) < min(8, max(2, n_docs // 4)):
        for gk in group_keys:
            if gk in val_groups:
                continue
            g_docs = [d for d in by_group[gk] if doc_lens[d] >= 64]
            if not g_docs:
                continue
            val_groups.append(gk)
            val_cand_docs.extend(g_docs[:2])
            if len(val_cand_docs) >= val_target:
                break

    val_set_groups = set(val_groups)
    excl_repos = {gk[2:] for gk in val_set_groups if gk.startswith("r:")}
    val_docs = np.array(sorted(val_cand_docs[:val_target]), dtype=np.int64)
    val_docs_a = val_docs[0::2]
    val_docs_b = val_docs[1::2] if len(val_docs) >= 2 else val_docs

    train_elig = np.ones(n_docs, dtype=bool)
    for gk in val_set_groups:
        for d in by_group[gk]:
            train_elig[d] = False
    for d in val_docs:
        train_elig[int(d)] = False

    if sub10_proxy:
        sub_mask = np.zeros(n_docs, dtype=bool)
        for i in range(n_docs):
            rk_h = repo_keys[i] if repo_keys[i] else f"ph_{int(phs[i]):016x}"
            if hashlib.sha1(rk_h.encode("utf-8")).hexdigest().endswith("0"):
                sub_mask[i] = True
        if int((train_elig & sub_mask).sum()) >= 4:
            train_elig &= sub_mask

    if int(train_elig.sum()) == 0 and n_docs > 0:
        train_elig[:] = True

    all_train_repos = {repo_keys[i] for i in range(n_docs) if train_elig[i] and repo_keys[i]}
    res1_train_repos = {
        repo_keys[i]
        for i in range(n_docs)
        if train_elig[i] and repo_keys[i] and (not has_res or resolved[i] == 1)
    }

    stats = {
        "n_docs": int(n_docs),
        "has_res": bool(has_res),
        "n_res1": int(np.sum(resolved == 1)),
        "n_res0": int(np.sum(resolved == 0)),
        "n_train_elig": int(train_elig.sum()),
        "n_val_a": int(len(val_docs_a)),
        "n_val_b": int(len(val_docs_b)),
        "n_excl_repos": int(len(excl_repos)),
        "n_train_repos": int(len(all_train_repos)),
    }

    class EpochResampler:
        def __init__(self):
            self.base_elig = train_elig

        def sample_mask(self, epoch: int) -> np.ndarray:
            erng = np.random.default_rng((seed + 909, int(epoch)))
            keep = self.base_elig.copy()
            if has_res:
                if res0_keep <= 0.0:
                    if np.any(keep & (resolved == 1)):
                        keep &= (resolved == 1)
                elif res0_keep < 1.0:
                    r0_idx = np.flatnonzero(keep & (resolved == 0))
                    drop_r0 = erng.random(len(r0_idx)) >= float(res0_keep)
                    keep[r0_idx[drop_r0]] = False

            if prompt_cap > 0:
                act = np.flatnonzero(keep)
                perm = erng.permutation(len(act))
                p_cnt = {}
                for k in perm:
                    di = int(act[k])
                    ph_k = int(phs[di])
                    c = p_cnt.get(ph_k, 0)
                    if c >= prompt_cap:
                        keep[di] = False
                    else:
                        p_cnt[ph_k] = c + 1

            if repo_cap > 0:
                act = np.flatnonzero(keep)
                by_r = {}
                for di in act:
                    rk = repo_keys[int(di)]
                    if rk:
                        by_r.setdefault(rk, []).append(int(di))
                for rk, dlist in by_r.items():
                    n_r = len(dlist)
                    tgt_r = min(int(repo_cap), max(2, int(round(4.0 * (n_r ** float(repo_pow))))))
                    if n_r > tgt_r:
                        chosen = set(erng.choice(dlist, size=tgt_r, replace=False).tolist())
                        for di in dlist:
                            if di not in chosen:
                                keep[di] = False

            if int(keep.sum()) < max(1, min(4, int(self.base_elig.sum()))):
                return self.base_elig.copy()
            return keep

    seen_train_probe = np.flatnonzero(train_elig & ((resolved == 1) if has_res else True))
    if len(seen_train_probe) == 0:
        seen_train_probe = np.flatnonzero(train_elig)
    n_mem = max(2, min(24, len(val_docs_a) if len(val_docs_a) > 0 else 8))
    if len(seen_train_probe) > n_mem:
        seen_train_probe = np.sort(rng.choice(seen_train_probe, size=n_mem, replace=False))

    return (
        EpochResampler(),
        val_docs_a,
        val_docs_b,
        seen_train_probe,
        excl_repos,
        all_train_repos,
        res1_train_repos,
        stats,
    )


def compute_head_marginal_bias_ddp(
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    phs: np.ndarray,
    repo_fbs: list,
    meta: dict,
    base_elig: np.ndarray,
    valid_vocab_mask: torch.Tensor,
    vocab_size: int,
    eos_id: int,
    res0_keep: float,
    mass_per_tok: float,
    rank: int,
    world: int,
    use_ddp: bool,
    device: torch.device,
) -> tuple[torch.Tensor, dict]:
    """Compute `Sqrt-Repo-Balanced Fixed ArgsOnly-LSE0` `head_bias` strictly from eligible `/data/train` repos
    (`dev_access == 0`, repo-disjoint from Split-A/Split-B, `logsumexp(head_bias) == 0.0` so `z_loss` step-0 penalty == 0)."""
    t0 = time.perf_counter()
    n_docs = len(offs)
    resolved = meta["resolved"][:n_docs] if meta["found"] else np.full(n_docs, -1, dtype=np.int8)
    raw_repos = meta["repos"][:n_docs] if meta["found"] else [""] * n_docs
    has_res = bool(np.any(resolved == 1)) and bool(np.any(resolved == 0))

    elig = base_elig.copy()
    if has_res and float(res0_keep) <= 0.0 and np.any(elig & (resolved == 1)):
        elig &= (resolved == 1)

    by_repo: dict[str, list[int]] = {}
    for di in np.flatnonzero(elig):
        i = int(di)
        rk = raw_repos[i] if raw_repos[i] else _canon_repo_key(repo_fbs[i])
        if not rk:
            rk = f"ph_{int(phs[i]):016x}"
        by_repo.setdefault(rk, []).append(i)
    repo_items = sorted(by_repo.items())

    V = int(vocab_size)
    valid_np = valid_vocab_mask.detach().cpu().numpy().astype(bool)
    cnt_loc = np.zeros(V, dtype=np.float64)
    n_repos_loc = 0
    for _, dlist in repo_items[rank::world]:
        c67 = np.zeros(V, dtype=np.int64)
        c9 = np.zeros(V, dtype=np.int64)
        for d in dlist:
            a, b = int(offs[d, 0]), int(offs[d, 1])
            if b - a <= 1:
                continue
            t_sl = toks[a + 1:b]
            c_sl = cats[a + 1:b]
            not_eos = (t_sl != eos_id)
            m67 = ((c_sl == 6) | (c_sl == 7)) & not_eos
            if np.any(m67):
                c67 += np.bincount(t_sl[m67], minlength=V)
            m9 = (c_sl == 9) & not_eos
            if np.any(m9):
                c9 += np.bincount(t_sl[m9], minlength=V)
        r_vec = c67.astype(np.float64) + 0.42 * c9.astype(np.float64)
        r_vec[~valid_np] = 0.0
        rm = float(r_vec.sum())
        if rm > 0.0:
            cnt_loc += r_vec * (1.0 / math.sqrt(rm))
            n_repos_loc += 1

    red_buf = torch.empty(V + 1, dtype=torch.float64, device=device)
    red_buf[:V].copy_(torch.from_numpy(cnt_loc).to(device=device, dtype=torch.float64))
    red_buf[V] = float(n_repos_loc)
    if use_ddp:
        dist.all_reduce(red_buf, op=dist.ReduceOp.SUM)
    cnt_all = red_buf[:V].detach().cpu().numpy()
    n_repos_tot = int(round(float(red_buf[V].item())))

    tot = float(cnt_all[valid_np].sum())
    V_val = max(1, int(valid_np.sum()))
    if tot > 0.0:
        mpt = max(0.5, float(mass_per_tok))
        scaled = cnt_all * ((mpt * float(V_val)) / max(1e-12, tot))
        b_raw = np.where(valid_np, np.log(scaled + 1.0), -30.0)
        b_max = float(b_raw.max())
        lse_raw = b_max + math.log(float(np.exp(b_raw - b_max).sum()))
        hb_f32 = (b_raw - lse_raw).astype(np.float32)
        lse_chk = float(torch.logsumexp(torch.from_numpy(hb_f32).double(), dim=0).item())
        hb_f32 = (hb_f32.astype(np.float64) - lse_chk).astype(np.float32)
    else:
        hb_f32 = np.zeros(V, dtype=np.float32)

    lse_final = float(torch.logsumexp(torch.from_numpy(hb_f32).double(), dim=0).item())
    val_vals = hb_f32[valid_np] if np.any(valid_np) else hb_f32
    hb_stats = {
        "n_repos": int(n_repos_tot),
        "lse": round(lse_final, 10),
        "min_val": round(float(val_vals.min()), 4) if len(val_vals) > 0 else 0.0,
        "max_val": round(float(val_vals.max()), 4) if len(val_vals) > 0 else 0.0,
        "sec": round(time.perf_counter() - t0, 2),
    }
    return torch.from_numpy(hb_f32).to(device=device, dtype=torch.float32), hb_stats


def pack_epoch_bins(
    offs: np.ndarray,
    T: int,
    world: int,
    resampler,
    shs: np.ndarray,
    ctx_warmup: int = 2048,
    one_win_per_sess: bool = False,
    epoch: int = 0,
    seed: int = 42,
):
    """Fast bucketed decreasing bin packer with golden-ratio phase-shifted lossless full-session tiling."""
    rng = np.random.default_rng((seed + 1337, int(T), int(epoch)))
    keep = resampler.sample_mask(epoch)
    active_docs = np.flatnonzero(keep)
    if len(active_docs) == 0:
        active_docs = np.arange(len(offs), dtype=np.int64)

    cw = min(max(0, int(ctx_warmup)), T // 4)
    stride = max(64, T - cw)
    chunks = []
    for d in active_docs:
        d_i = int(d)
        lo, hi = int(offs[d_i, 0]), int(offs[d_i, 1])
        L = hi - lo
        if L < 2:
            continue
        if L <= T:
            chunks.append((L, d_i, 0, L, 0))
        else:
            starts = list(range(0, max(1, L - cw), stride))
            if one_win_per_sess and len(starts) > 1:
                pick_idx = int((int(shs[d_i]) + epoch * 104729) % len(starts))
                st = starts[pick_idx]
                c_hi = min(L, st + T)
                c_lo = max(0, c_hi - T)
                ls = 0 if c_lo == 0 else min(cw, c_hi - c_lo - 1)
                chunks.append((c_hi - c_lo, d_i, c_lo, c_hi, ls))
            else:
                max_jit = max(1, stride // 2)
                jitter = int(((int(shs[d_i]) * 2654435761 + int(epoch) * 1640531527) & 0xFFFFFFFF) % max_jit)
                first_hi = min(L, max(cw + 2, T - jitter))
                chunks.append((first_hi, d_i, 0, first_hi, 0))
                prev_hi = first_hi
                while prev_hi < L:
                    st = max(0, prev_hi - cw)
                    c_hi = min(L, st + T)
                    c_lo = max(0, c_hi - T)
                    ls = min(c_hi - c_lo - 1, max(cw, prev_hi - c_lo))
                    chunks.append((c_hi - c_lo, d_i, c_lo, c_hi, ls))
                    prev_hi = c_hi

    if not chunks and len(offs) > 0:
        L0 = max(2, min(T, int(offs[0, 1] - offs[0, 0])))
        chunks.append((L0, 0, 0, L0, 0))

    order = rng.permutation(len(chunks))
    chunks = [chunks[i] for i in order]
    chunks.sort(key=lambda x: -x[0])

    bins = []
    bin_rem = []
    bucket_step = max(1, T // 256)
    buckets = [[] for _ in range(T // bucket_step + 2)]

    for clen, d_i, c_lo, c_hi, ls in chunks:
        b_min = clen // bucket_step
        placed_b = -1
        for bk in range(b_min, len(buckets)):
            blist = buckets[bk]
            while blist:
                cand = blist[-1]
                if bin_rem[cand] >= clen:
                    placed_b = cand
                    blist.pop()
                    break
                blist.pop()
            if placed_b >= 0:
                break
        if placed_b < 0:
            placed_b = len(bins)
            bins.append([])
            bin_rem.append(T)
        bins[placed_b].append((d_i, c_lo, c_hi, ls))
        bin_rem[placed_b] -= clen
        rem_now = bin_rem[placed_b]
        if rem_now >= 2:
            buckets[rem_now // bucket_step].append(placed_b)

    while len(bins) < max(1, world):
        bins.extend([list(b) for b in bins[:max(1, world - len(bins))]])
    perm = rng.permutation(len(bins))
    return [bins[int(i)] for i in perm]


def assemble_bin_1d(
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    bin_slices: list,
    T: int,
    eos_id: int,
    bos_id: int = 0,
):
    """Assemble one packed sequence of length `T` with exact `eos_id` boundary isolation & 64-spaced tail padding."""
    ids_1d = np.full(T, eos_id, dtype=np.int64)
    cats_1d = np.zeros(T, dtype=np.uint8)
    elig_1d = np.zeros(T, dtype=bool)
    pos = 0
    for d_i, c_lo, c_hi, ls in bin_slices:
        if pos >= T:
            break
        base = int(offs[d_i, 0])
        a = base + int(c_lo)
        b = min(base + int(c_hi), a + (T - pos))
        n = b - a
        if n <= 0:
            continue
        ids_1d[pos:pos + n] = toks[a:b]
        cats_1d[pos:pos + n] = cats[a:b]
        if n > ls:
            elig_1d[pos + ls:pos + n] = True
        pos += n
        if pos < T and int(ids_1d[pos - 1]) != eos_id:
            ids_1d[pos] = eos_id
            cats_1d[pos] = 0
            elig_1d[pos] = False
            pos += 1
    if pos < T:
        ids_1d[pos:T] = int(bos_id)
        ids_1d[pos + 63:T:64] = int(eos_id)
    return ids_1d, cats_1d, elig_1d


def build_dense_targets(ids_2d: np.ndarray, cats_2d: np.ndarray, elig_2d: np.ndarray, eos_id: int):
    """Build flattened `[B_loc * T]` next-token targets strictly inside the same `eos_id`-delimited document."""
    bl, T = ids_2d.shape
    tgt = np.full((bl, T), eos_id, dtype=np.int64)
    cat_t = np.zeros((bl, T), dtype=np.uint8)
    val = np.zeros((bl, T), dtype=bool)
    if T > 1:
        tgt[:, :-1] = ids_2d[:, 1:]
        cat_t[:, :-1] = cats_2d[:, 1:]
        not_after_eos = (ids_2d[:, :-1] != eos_id)
        val[:, :-1] = not_after_eos & elig_2d[:, 1:] & (ids_2d[:, 1:] != eos_id)
    return tgt.reshape(-1), cat_t.reshape(-1), val.reshape(-1)


def compute_extra_probs(
    extra_mode: str,
    t_frac: float,
    actual_primary_epochs: float = 0.0,
    proj_primary_epochs: float = 0.0,
    force_extra: bool = False,
) -> tuple[float, float]:
    """Schedule `(p_t0, p_t1)` for `/data/train/extra/`:
    - Sequential core-bin cursor in `StageLoader` guarantees 0 skipped Epoch-0 `/data/train` bins.
    - Requires `proj_primary_epochs >= 1.15` (once `proj_primary_epochs > 0`) unless `force_extra=True`.
    - Cosine-anneals `(p_t0, p_t1) -> (0.0, 0.0)` over `t_frac in [0.56, 0.75]` so Stage-3 32K cooldown (`>= 0.78`)
      equilibrates on 100% pure `/data/train`."""
    m = str(extra_mode or "none").lower()
    if m == "none":
        return 0.0, 0.0
    tf = max(0.0, min(1.0, float(t_frac)))
    if m == "auto_sub10":
        if tf <= 0.56:
            return 0.50, 0.20
        if tf >= 0.75:
            return 0.0, 0.0
        c = 0.5 * (1.0 + math.cos(math.pi * (tf - 0.56) / 0.19))
        return 0.50 * c, 0.20 * c
    if (not force_extra) and float(proj_primary_epochs) > 0.0 and float(proj_primary_epochs) < 1.15:
        return 0.0, 0.0
    if m in ("auto_full60m", "auto"):
        if tf <= 0.56:
            return 0.28, 0.10
        if tf >= 0.75:
            return 0.0, 0.0
        c = 0.5 * (1.0 + math.cos(math.pi * (tf - 0.56) / 0.19))
        return 0.28 * c, 0.10 * c
    if m == "auto_t0_full60m":
        if tf <= 0.56:
            return 0.36, 0.0
        if tf >= 0.75:
            return 0.0, 0.0
        c = 0.5 * (1.0 + math.cos(math.pi * (tf - 0.56) / 0.19))
        return 0.36 * c, 0.0
    return 0.0, 0.0


class StageLoader:
    """Event-synchronized pre-pinned ring-buffer `StageLoader` yielding flat `[N_loc]` + `cu_seqlens`."""

    RING_DEPTH = 4

    def __init__(
        self,
        toks: np.ndarray,
        cats: np.ndarray,
        offs: np.ndarray,
        T: int,
        B: int,
        rank: int,
        world: int,
        seed: int,
        eos_id: int,
        epoch_cache: dict,
        pack_fn,
        start_ep: int = 0,
        start_frac: float = 0.0,
        extra_pool=None,
        p_t0: float = 0.0,
        p_t1: float = 0.0,
        pin_memory: bool = False,
        bos_id: int = 0,
    ):
        self.toks = toks
        self.cats = cats
        self.offs = offs
        self.T = int(T)
        self.B = int(B)
        self.rank = int(rank)
        self.world = int(world)
        self.bl = max(1, self.B // self.world)
        self.N_loc = self.bl * self.T
        self.lo = self.rank * self.bl
        self.eos_id = int(eos_id)
        self.bos_id = int(bos_id)
        self.epoch_cache = epoch_cache
        self.pack_fn = pack_fn
        self.extra_pool = extra_pool
        self.p_t0 = float(p_t0)
        self.p_t1 = float(p_t1)
        self.ex_t0_cnt = 0
        self.ex_t1_cnt = 0
        self.core_cnt = 0
        self._extra_rng = np.random.default_rng((int(seed) + 777, int(rank), int(T)))

        self._cur_ep = -1
        self.bins = None
        self.n_ep_steps = 1
        self._load_epoch(int(start_ep))
        n_my_init = max(1, self.n_ep_steps * self.bl)
        self._init_ep = int(start_ep)
        self._init_my_k = min(n_my_init - 1, max(0, int(round(float(start_frac) * n_my_init))))
        self.consumed_core_bins = 0

        self._slots = []
        self.free_q = queue.Queue()
        self.q = queue.Queue(maxsize=self.RING_DEPTH)
        for s_i in range(self.RING_DEPTH):
            sl = {
                "ids": torch.empty((self.N_loc,), dtype=torch.long, pin_memory=pin_memory),
                "cu": torch.empty((self.N_loc + 1,), dtype=torch.int32, pin_memory=pin_memory),
                "tgt": torch.empty((self.N_loc,), dtype=torch.long, pin_memory=pin_memory),
                "cat": torch.empty((self.N_loc,), dtype=torch.uint8, pin_memory=pin_memory),
                "val": torch.empty((self.N_loc,), dtype=torch.bool, pin_memory=pin_memory),
                "evt": torch.cuda.Event() if pin_memory else None,
            }
            self._slots.append(sl)
            self.free_q.put(s_i)

        self._in_flight = None
        self._stop_evt = threading.Event()
        self._thr = threading.Thread(target=self._run, daemon=True)
        self._thr.start()

    def set_extra_probs(self, p_t0: float, p_t1: float):
        self.p_t0 = float(p_t0)
        self.p_t1 = float(p_t1)

    def _load_epoch(self, ep: int):
        if ep == self._cur_ep:
            return
        key = (self.T, ep)
        if key not in self.epoch_cache:
            self.epoch_cache[key] = self.pack_fn(self.T, ep)
        self.bins = self.epoch_cache[key]
        self._cur_ep = ep
        self.n_ep_steps = max(1, len(self.bins) // self.B)

    def cursor_state(self, micro_batches_consumed: int = 0) -> tuple[int, float]:
        ep = self._init_ep
        my_k = self._init_my_k
        rem = int(self.consumed_core_bins)
        while rem > 0:
            key = (self.T, ep)
            if key not in self.epoch_cache:
                self.epoch_cache[key] = self.pack_fn(self.T, ep)
            n_my = max(1, (len(self.epoch_cache[key]) // self.B) * self.bl)
            avail = n_my - my_k
            if rem < avail:
                my_k += rem
                return ep, my_k / float(n_my)
            rem -= avail
            ep += 1
            my_k = 0
        key = (self.T, ep)
        if key not in self.epoch_cache:
            self.epoch_cache[key] = self.pack_fn(self.T, ep)
        n_my = max(1, (len(self.epoch_cache[key]) // self.B) * self.bl)
        return ep, my_k / float(n_my)

    def _run(self):
        ep = self._cur_ep
        my_k = int(self._init_my_k)
        T = self.T
        ids_2d = np.empty((self.bl, T), dtype=np.int64)
        cats_2d = np.empty((self.bl, T), dtype=np.uint8)
        elig_2d = np.empty((self.bl, T), dtype=bool)
        try:
            while not self._stop_evt.is_set():
                slot_idx = None
                while not self._stop_evt.is_set():
                    try:
                        slot_idx = self.free_q.get(timeout=0.2)
                        break
                    except queue.Empty:
                        continue
                if slot_idx is None:
                    break

                self._load_epoch(ep)
                n_my = max(1, self.n_ep_steps * self.bl)
                epool = self.extra_pool
                pt0 = float(self.p_t0)
                pt1 = float(self.p_t1)
                n_core_mb = 0
                for j in range(self.bl):
                    got_ex = None
                    tier_used = ""
                    if epool is not None and (pt0 > 0.0 or pt1 > 0.0):
                        u_ex = float(self._extra_rng.random())
                        if u_ex < pt0:
                            got_ex = epool.sample_bin("t0", T)
                            tier_used = "t0"
                        elif u_ex < pt0 + pt1:
                            got_ex = epool.sample_bin("t1", T)
                            tier_used = "t1"
                    if got_ex is not None:
                        ids_1d, cats_1d, elig_1d = got_ex
                        if tier_used == "t0":
                            self.ex_t0_cnt += 1
                        else:
                            self.ex_t1_cnt += 1
                    else:
                        if my_k >= n_my:
                            ep += 1
                            my_k = 0
                            self._load_epoch(ep)
                            n_my = max(1, self.n_ep_steps * self.bl)
                        step_k = my_k // self.bl
                        j_k = my_k % self.bl
                        b_idx = (step_k * self.B + self.lo + j_k) % len(self.bins)
                        ids_1d, cats_1d, elig_1d = assemble_bin_1d(
                            self.toks, self.cats, self.offs, self.bins[b_idx], T, self.eos_id, self.bos_id
                        )
                        my_k += 1
                        self.core_cnt += 1
                        n_core_mb += 1
                    ids_2d[j] = ids_1d
                    cats_2d[j] = cats_1d
                    elig_2d[j] = elig_1d

                tgt_f, cat_f, val_f = build_dense_targets(ids_2d, cats_2d, elig_2d, self.eos_id)
                cu_np, mx, _, _ = M.doc_boundaries_and_pos_np(ids_2d, eos_id=self.eos_id)
                cu_len = len(cu_np)

                sl = self._slots[slot_idx]
                sl["ids"].numpy()[:] = ids_2d.reshape(-1)
                sl["cu"].numpy()[:cu_len] = cu_np
                sl["tgt"].numpy()[:] = tgt_f
                sl["cat"].numpy()[:] = cat_f
                sl["val"].numpy()[:] = val_f

                item = (slot_idx, cu_len, int(mx), int(n_core_mb))
                while not self._stop_evt.is_set():
                    try:
                        self.q.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            self.q.put(exc)

    def next(self, device: torch.device):
        if self._in_flight is not None:
            prev_i = self._in_flight
            self._in_flight = None
            psl = self._slots[prev_i]
            if device.type == "cuda" and psl["evt"] is not None:
                psl["evt"].synchronize()
            self.free_q.put(prev_i)

        item = self.q.get()
        if isinstance(item, BaseException):
            raise item
        slot_idx, cu_len, mx, n_core_mb = item
        self.consumed_core_bins += int(n_core_mb)
        sl = self._slots[slot_idx]
        if device.type == "cuda":
            out = (
                sl["ids"].to(device, non_blocking=True),
                sl["cu"][:cu_len].to(device, non_blocking=True),
                mx,
                sl["tgt"].to(device, non_blocking=True),
                sl["cat"].to(device, non_blocking=True),
                sl["val"].to(device, non_blocking=True),
            )
            if sl["evt"] is not None:
                sl["evt"].record(torch.cuda.current_stream(device))
            self._in_flight = slot_idx
            return out
        out = (
            sl["ids"].clone(),
            sl["cu"][:cu_len].clone(),
            mx,
            sl["tgt"].clone(),
            sl["cat"].clone(),
            sl["val"].clone(),
        )
        self.free_q.put(slot_idx)
        return out

    def stop(self):
        self._stop_evt.set()
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        if self._thr is not None:
            self._thr.join(timeout=2.0)
            self._thr = None
        self._slots = []


# ==============================================================================
# 5. Training-Only Detached-Head `<tool_call>` Multi-Token Prediction (`k=2, 3`)
# ==============================================================================
class _MTPHorizonHead(torch.nn.Module):
    def __init__(self, d: int, n_ctx_toks: int, eps: float = 1e-6):
        super().__init__()
        self.d = int(d)
        self.n_ctx = int(n_ctx_toks)
        self.eps = float(eps)
        in_dim = self.d * (1 + self.n_ctx)
        self.ln_h = torch.nn.Parameter(torch.ones(self.d))
        self.w_gate = torch.nn.Linear(in_dim, self.d, bias=False)
        self.w_cand = torch.nn.Linear(in_dim, self.d, bias=False)
        self.w_proj = torch.nn.Linear(self.d, self.d, bias=False)
        self.out_ln = torch.nn.Parameter(torch.ones(self.d))

    @torch.no_grad()
    def init_weights(self, gen: torch.Generator):
        self.ln_h.fill_(1.0)
        self.out_ln.fill_(1.0)
        std_in = 0.68 / math.sqrt(self.w_gate.in_features)
        for lin in (self.w_gate, self.w_cand):
            z = torch.empty(lin.weight.shape, dtype=torch.float32)
            torch.nn.init.trunc_normal_(z, mean=0.0, std=std_in, a=-3 * std_in, b=3 * std_in, generator=gen)
            lin.weight.copy_(z.to(lin.weight.device))
        std_out = 0.34 / math.sqrt(self.d)
        zp = torch.empty(self.w_proj.weight.shape, dtype=torch.float32)
        torch.nn.init.trunc_normal_(zp, mean=0.0, std=std_out, a=-3 * std_out, b=3 * std_out, generator=gen)
        self.w_proj.weight.copy_(zp.to(lin.weight.device))

    def forward(self, h_sel: torch.Tensor, *e_toks: torch.Tensor) -> torch.Tensor:
        dt = h_sel.dtype
        D = self.d
        parts = [F.rms_norm(h_sel.float(), (D,), weight=self.ln_h.float(), eps=self.eps).to(dt)]
        for e in e_toks:
            parts.append(F.rms_norm(e.float(), (D,), eps=self.eps).to(dt))
        cat_in = torch.cat(parts, dim=-1)
        gated = F.silu(F.linear(cat_in, self.w_gate.weight.to(dt))) * F.linear(cat_in, self.w_cand.weight.to(dt))
        out = h_sel + F.linear(gated, self.w_proj.weight.to(dt))
        return F.rms_norm(out.float(), (D,), weight=self.out_ln.float(), eps=self.eps).to(dt)


class ToolCallMTPAdapter(torch.nn.Module):
    """Training-only Detached-Head `<tool_call>` Multi-Horizon Adapter (`k=2, 3`)."""

    def __init__(self, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.head2 = _MTPHorizonHead(hidden, n_ctx_toks=1, eps=eps)
        self.head3 = _MTPHorizonHead(hidden, n_ctx_toks=2, eps=eps)

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device="cpu").manual_seed(int(seed) + 404)
        self.head2.init_weights(g)
        self.head3.init_weights(g)


def chunked_weighted_ce(
    h_2d: torch.Tensor,
    w_vocab: torch.Tensor,
    tgt: torch.Tensor,
    weights: torch.Tensor,
    a_mask: torch.Tensor | None = None,
    w_mean: torch.Tensor | None = None,
    min_denom: float = 64.0,
    chunk: int = 2048,
    z_loss: float = 0.0,
    conj_tgt: torch.Tensor | None = None,
    beta_conj: float = 0.0,
    head_bias: torch.Tensor | None = None,
    ls_nonargs: float = 0.0,
):
    """Exact FP32-softmax chunked weighted CE (used on CPU smoke tests & detached MTP heads)."""
    N = h_2d.shape[0]
    V = w_vocab.shape[0]
    w_f = weights.float()
    denom = (w_mean if w_mean is not None else w_f.sum()).clamp_min(float(min_denom))
    loss = torch.zeros((), dtype=torch.float32, device=h_2d.device)
    a_nll = torch.zeros((), dtype=torch.float32, device=h_2d.device)
    a_cnt = torch.zeros((), dtype=torch.float32, device=h_2d.device)
    w_dt = w_vocab.to(h_2d.dtype)
    hb_f = head_bias.to(device=h_2d.device, dtype=torch.float32).reshape(1, -1) if head_bias is not None else None
    ls_na = max(0.0, min(0.95, float(ls_nonargs))) if float(ls_nonargs) > 0.0 else 0.0
    for i in range(0, N, chunk):
        j = min(N, i + chunk)
        wc = w_f[i:j]
        logits = F.linear(h_2d[i:j], w_dt).float()
        if hb_f is not None:
            logits = logits + hb_f
        lse = torch.logsumexp(logits, dim=-1)
        tc = tgt[i:j].clamp(0, V - 1)
        picked = logits.gather(1, tc.unsqueeze(1)).squeeze(1)
        nll_t = lse - picked
        if conj_tgt is not None and beta_conj > 0.0:
            ct_c = conj_tgt[i:j]
            has_c = (ct_c >= 0) & (ct_c < V) & (ct_c != tc)
            ct_safe = ct_c.clamp(0, V - 1)
            nll_c = lse - logits.gather(1, ct_safe.unsqueeze(1)).squeeze(1)
            nll_hard = torch.where(has_c, (1.0 - beta_conj) * nll_t + beta_conj * nll_c, nll_t)
        else:
            nll_hard = nll_t
        ac = (a_mask[i:j] > 0.0).float() if a_mask is not None else None
        if ls_na > 0.0:
            ls_row = torch.where(ac > 0.0, 0.0, ls_na) if ac is not None else ls_na
            nll_eff = (1.0 - ls_row) * nll_hard + ls_row * (lse - logits.mean(dim=-1))
        else:
            nll_eff = nll_hard
        if z_loss > 0.0:
            nll_eff = nll_eff + float(z_loss) * (lse * lse)
        loss = loss + (nll_eff * wc).sum()
        if ac is not None:
            a_nll = a_nll + (nll_t.detach() * ac).sum()
            a_cnt = a_cnt + ac.sum()
    return loss / denom, a_nll, a_cnt


# ==============================================================================
# 6. Clock-Synchronized WSD + Analytical `FBall-Head` Schedule & FP32 Eval
# ==============================================================================
def clock_wsd_schedule(
    step_idx: int,
    t_frac: float,
    muon_peak: float,
    adam_peak: float,
    warmup_steps: int,
    wsd_decay_start: float,
    min_lr_frac: float,
    batch_mult: float = 1.0,
    stage_steps: int = 1,
    sde_ramp_steps: int = 32,
    fball_final_scale: float = 0.85,
):
    """Clock-driven Levanter linear WSD + smooth SDE batch ramp + MomCooldown + analytical `FBall-Head` contraction."""
    tf = max(0.0, min(1.0, float(t_frac)))
    w_mult = min(1.0, float(step_idx + 1) / max(1, int(warmup_steps)))
    if tf <= wsd_decay_start:
        d_mult = 1.0
        cd_prog = 0.0
    else:
        cd_prog = min(1.0, (tf - wsd_decay_start) / max(1e-6, 1.0 - wsd_decay_start))
        d_mult = float(min_lr_frac) + (1.0 - float(min_lr_frac)) * (1.0 - cd_prog)

    if float(batch_mult) > 1.001:
        ramp = min(1.0, float(max(1, stage_steps)) / float(max(1, sde_ramp_steps)))
        sde_mult = 1.0 + ramp * ((float(batch_mult) ** 0.35) - 1.0)
        wsd_f = min(1.0, d_mult * sde_mult)
    else:
        wsd_f = d_mult

    scale = min(w_mult, wsd_f)
    muon_lr = float(muon_peak) * scale
    adam_lr = float(adam_peak) * scale

    if 0.0 < fball_final_scale < 1.0:
        d0 = float(wsd_decay_start)
        tail_area = (1.0 - d0) * 0.5 * (1.0 + float(min_lr_frac))
        tot_area = max(1e-6, d0 + tail_area)
        if tf <= d0:
            cum_area = tf
        else:
            u = min(1.0, (tf - d0) / max(1e-6, 1.0 - d0))
            int_u = u - 0.5 * (1.0 - float(min_lr_frac)) * (u * u)
            cum_area = d0 + (1.0 - d0) * int_u
        eta_frac = max(0.0, min(1.0, cum_area / tot_area))
        fball_scale = 1.0 - (1.0 - float(fball_final_scale)) * eta_frac
    else:
        fball_scale = 1.0

    mom_cd_frac = cd_prog
    return muon_lr, adam_lr, fball_scale, mom_cd_frac


@torch.no_grad()
def eval_static_val_bpb(
    model: M.Inkling2Mini,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    doc_ids: np.ndarray,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    seq_len: int = 32768,
    fixed_N_loc: int = 32768,
    taus: list[float] | None = None,
    max_wins: int = 0,
):
    """Constant-`fixed_N_loc` window-sharded `<tool_args>` BPB evaluator with FP32 TensorCore `torch.mm` logits."""
    pb_lens = ctok.pb_lens
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)
    T_win = int(seq_len)
    stride = max(64, T_win // 2)
    N_pad = max(T_win, int(fixed_N_loc)) if int(fixed_N_loc) > 0 else 0

    windows = []
    for d_raw in doc_ids:
        di = int(d_raw)
        if di < 0 or di >= len(offs):
            continue
        glo, ghi = int(offs[di, 0]), int(offs[di, 1])
        L = ghi - glo
        if L < 2:
            continue
        if L <= T_win:
            windows.append((glo, ghi, 1))
        else:
            pos = 0
            while pos < L:
                w_hi = min(L, pos + T_win)
                w_lo = max(0, w_hi - T_win)
                sc_s = 1
                if pos > 0:
                    prev_hi = pos - stride + T_win
                    sc_s = max(1, prev_hi - w_lo)
                windows.append((glo + w_lo, glo + w_hi, sc_s))
                if w_hi >= L:
                    break
                pos += stride

    tau_list = [float(t) for t in taus] if taus else [1.0]
    n_t = len(tau_list)
    nll_sums = torch.zeros(n_t, dtype=torch.float64, device=device)
    byte_sum = torch.zeros(1, dtype=torch.float64, device=device)

    w_vocab = model.effective_head_weight()
    hb_raw = model.effective_head_bias()
    hb_eval = hb_raw.to(device=device, dtype=torch.float32).reshape(1, -1) if hb_raw is not None else None
    pls_eval = (
        model.post_logit_scale.to(device=device, dtype=torch.float32)
        if (bool(model.c.get("use_post_logit_scale", False)) and getattr(model, "post_logit_scale", None) is not None)
        else None
    )
    use_tc_fp32 = (device.type == "cuda")
    h_dt = torch.bfloat16 if use_tc_fp32 else torch.float32
    w_eval = w_vocab.to(device=device, dtype=h_dt).contiguous()
    w_eval_t = w_eval.t()
    logits_buf = (
        torch.empty((1024, w_eval.shape[0]), device=device, dtype=torch.float32)
        if use_tc_fp32
        else None
    )
    inv_taus = [1.0 / max(1e-4, t) for t in tau_list]

    my_wins = windows[rank::world]
    if int(max_wins) > 0:
        my_wins = my_wins[:int(max_wins)]
    ids_buf = np.full(max(T_win, N_pad), eos_id, dtype=np.int64)
    for w_lo, w_hi, sc_s in my_wins:
        Lw = w_hi - w_lo
        if Lw < 2 or sc_s >= Lw:
            continue
        c_sl = cats[w_lo:w_hi]
        arg_mask = (c_sl[sc_s:Lw] == 6) | (c_sl[sc_s:Lw] == 7) | (c_sl[sc_s:Lw] == 9)
        if not np.any(arg_mask):
            continue

        ids_buf[:Lw] = toks[w_lo:w_hi]
        cu_win, mx_win, _, _ = M.doc_boundaries_and_pos_np(ids_buf[:Lw].reshape(1, Lw), eos_id=eos_id)
        if N_pad > Lw:
            ids_buf[Lw:N_pad] = bos_id
            ids_buf[Lw + 63:N_pad:64] = eos_id
            tail_cu = np.arange(Lw + 64, N_pad, 64, dtype=np.int32)
            cu_np = np.concatenate([cu_win, tail_cu, np.array([N_pad], dtype=np.int32)])
            mx_eval = max(int(mx_win), min(64, N_pad - Lw))
            n_run = N_pad
        else:
            cu_np = cu_win
            mx_eval = int(mx_win)
            n_run = Lw

        ids_t = torch.from_numpy(ids_buf[:n_run].copy()).to(device=device, dtype=torch.long)
        cu_t = torch.from_numpy(cu_np).to(device=device, dtype=torch.int32)
        h = model.hidden(ids_t, cu_t, mx_eval)

        rel_pos = np.flatnonzero(arg_mask) + (sc_s - 1)
        prev_np = ids_buf[rel_pos]
        tgt_np = ids_buf[rel_pos + 1]
        b_cnt = int(pb_lens[tgt_np].sum())
        if b_cnt <= 0:
            continue
        pos_t = torch.from_numpy(rel_pos).to(device=device, dtype=torch.long)
        prev_t = torch.from_numpy(prev_np).to(device=device, dtype=torch.long) if pls_eval is not None else None
        tgt_t = torch.from_numpy(tgt_np).to(device=device, dtype=torch.long)
        h_sel = h.index_select(0, pos_t)

        for c0 in range(0, h_sel.shape[0], 1024):
            c1 = min(h_sel.shape[0], c0 + 1024)
            m_c = c1 - c0
            if use_tc_fp32 and h_sel.dtype == torch.bfloat16:
                logits = logits_buf[:m_c]
                torch.mm(h_sel[c0:c1], w_eval_t, out=logits, out_dtype=torch.float32)
            else:
                logits = F.linear(h_sel[c0:c1], w_eval).float()
            if hb_eval is not None:
                logits = logits + hb_eval
            if pls_eval is not None and prev_t is not None:
                logits = logits * pls_eval.index_select(0, prev_t[c0:c1]).unsqueeze(1)
            tc = tgt_t[c0:c1]
            picked = logits.gather(1, tc.unsqueeze(1)).squeeze(1)
            for ti, inv_tau in enumerate(inv_taus):
                if inv_tau == 1.0:
                    lse = torch.logsumexp(logits, dim=-1)
                    nll = (lse - picked).double().sum()
                else:
                    sc_log = logits * inv_tau
                    lse = torch.logsumexp(sc_log, dim=-1)
                    nll = (lse - picked * inv_tau).double().sum()
                nll_sums[ti] += nll
        byte_sum[0] += float(b_cnt)

    if use_ddp:
        dist.all_reduce(nll_sums, op=dist.ReduceOp.SUM)
        dist.all_reduce(byte_sum, op=dist.ReduceOp.SUM)

    tot_b = float(byte_sum[0].item())
    if tot_b <= 0.0:
        bpbs = [99.0 for _ in tau_list]
    else:
        bpbs = [float(nll_sums[i].item() / (tot_b * _LN2)) for i in range(n_t)]
    return (bpbs if taus is not None else bpbs[0]), int(round(tot_b))


def _select_post_id_scales(
    tn_fit: np.ndarray,
    tc_fit: np.ndarray,
    m_tok: float,
    m_grp: float,
    canon_arr: np.ndarray | None,
) -> np.ndarray:
    """Empirical-Bayes hierarchical canonical-surface shrinkage for causal per-context-token inverse temperature."""
    n_sc, V = tn_fit.shape
    cnt_tot = float(max(1, int(tc_fit.sum())))
    mean_c = tn_fit.sum(axis=1, keepdims=True) / cnt_tot
    g_best = int(np.argmin(mean_c[:, 0]))
    if m_grp <= 0.0 or canon_arr is None:
        ch = np.argmin(m_tok * mean_c + tn_fit, axis=0)
        ch[tc_fit == 0] = g_best
        return ch
    grp_cnt = np.bincount(canon_arr, weights=tc_fit.astype(np.float64), minlength=V)
    grp_nll = np.zeros((n_sc, V), dtype=np.float64)
    for si in range(n_sc):
        grp_nll[si] = np.bincount(canon_arr, weights=tn_fit[si], minlength=V)
    grp_prior = (grp_nll + m_grp * mean_c) / np.maximum(1.0, grp_cnt[None, :] + m_grp)
    tok_prior = grp_prior[:, canon_arr]
    ch = np.argmin(m_tok * tok_prior + tn_fit, axis=0)
    unseen_both = (tc_fit == 0) & (grp_cnt[canon_arr] <= 0.0)
    ch[unseen_both] = g_best
    return ch


@torch.no_grad()
def fit_oos_id_llr(
    model: M.Inkling2Mini,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    doc_ids: np.ndarray,
    doc_repo_keys: list[str],
    canon_lut: np.ndarray | None,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    seq_len: int = 32768,
    max_wins: int = 0,
    allow_hier: bool = True,
    force_hier: bool = False,
) -> dict:
    """Repo-disjoint 2-fold OOS calibration on Split-B (`s_global` vs hierarchical `post_logit_scale[prev_id]`)."""
    V = int(ctok.vocab_size)
    pb_lens = ctok.pb_lens
    eos_id = int(ctok.eos_id)
    T_win = int(seq_len)
    stride = max(64, T_win // 2)
    scales = [0.86, 0.90, 0.94, 0.97, 1.00, 1.03, 1.06, 1.10, 1.14, 1.18, 1.22]
    scales_arr = np.asarray(scales, dtype=np.float32)
    base_si = scales.index(1.00)
    n_sc = len(scales)

    repo_arg_toks: dict[str, int] = {}
    valid_docs = []
    for d_raw in doc_ids:
        di = int(d_raw)
        if di < 0 or di >= len(offs):
            continue
        glo, ghi = int(offs[di, 0]), int(offs[di, 1])
        if ghi - glo < 2:
            continue
        rk = doc_repo_keys[di] if di < len(doc_repo_keys) else f"doc_{di}"
        c_sl = cats[glo:ghi]
        n_a = int(np.count_nonzero((c_sl == 6) | (c_sl == 7) | (c_sl == 9)))
        repo_arg_toks[rk] = repo_arg_toks.get(rk, 0) + max(1, n_a)
        valid_docs.append((di, rk))

    fold_load = [0, 0]
    repo_fold: dict[str, int] = {}
    for rk, wt in sorted(repo_arg_toks.items(), key=lambda kv: (-kv[1], kv[0])):
        fi = 0 if fold_load[0] <= fold_load[1] else 1
        repo_fold[rk] = fi
        fold_load[fi] += wt

    windows = []
    for idx_d, (di, rk) in enumerate(valid_docs):
        fi = repo_fold.get(rk, idx_d & 1) if len(repo_arg_toks) >= 2 else (idx_d & 1)
        glo, ghi = int(offs[di, 0]), int(offs[di, 1])
        L = ghi - glo
        if L <= T_win:
            windows.append((fi, glo, ghi, 1))
        else:
            pos = 0
            while pos < L:
                w_hi = min(L, pos + T_win)
                w_lo = max(0, w_hi - T_win)
                sc_s = 1
                if pos > 0:
                    prev_hi = pos - stride + T_win
                    sc_s = max(1, prev_hi - w_lo)
                windows.append((fi, glo + w_lo, glo + w_hi, sc_s))
                if w_hi >= L:
                    break
                pos += stride

    fold_nll_loc = np.zeros((2, n_sc, V), dtype=np.float64)
    fold_cnt_loc = np.zeros((2, V), dtype=np.int64)
    fold_bytes_loc = np.zeros(2, dtype=np.float64)

    w_vocab = model.effective_head_weight()
    hb_raw = model.effective_head_bias()
    hb_eval = hb_raw.to(device=device, dtype=torch.float32).reshape(1, -1) if hb_raw is not None else None
    use_tc_fp32 = (device.type == "cuda")
    h_dt = torch.bfloat16 if use_tc_fp32 else torch.float32
    w_eval = w_vocab.to(device=device, dtype=h_dt).contiguous()
    w_eval_t = w_eval.t()
    logits_buf = torch.empty((1024, V), device=device, dtype=torch.float32) if use_tc_fp32 else None

    my_wins = windows[rank::world]
    if int(max_wins) > 0:
        my_wins = my_wins[:int(max_wins)]
    ids_buf = np.empty(T_win, dtype=np.int64)
    for fi, w_lo, w_hi, sc_s in my_wins:
        Lw = w_hi - w_lo
        if Lw < 2 or sc_s >= Lw:
            continue
        c_sl = cats[w_lo:w_hi]
        arg_mask = (c_sl[sc_s:Lw] == 6) | (c_sl[sc_s:Lw] == 7) | (c_sl[sc_s:Lw] == 9)
        if not np.any(arg_mask):
            continue
        ids_buf[:Lw] = toks[w_lo:w_hi]
        cu_win, mx_win, _, _ = M.doc_boundaries_and_pos_np(ids_buf[:Lw].reshape(1, Lw), eos_id=eos_id)
        ids_t = torch.from_numpy(ids_buf[:Lw].copy()).to(device=device, dtype=torch.long)
        cu_t = torch.from_numpy(cu_win).to(device=device, dtype=torch.int32)
        h = model.hidden(ids_t, cu_t, int(mx_win))

        rel_pos = np.flatnonzero(arg_mask) + (sc_s - 1)
        prev_np = ids_buf[rel_pos]
        tgt_np = ids_buf[rel_pos + 1]
        b_cnt = int(pb_lens[tgt_np].sum())
        if b_cnt <= 0:
            continue
        pos_t = torch.from_numpy(rel_pos).to(device=device, dtype=torch.long)
        tgt_t = torch.from_numpy(tgt_np).to(device=device, dtype=torch.long)
        h_sel = h.index_select(0, pos_t)

        for c0 in range(0, h_sel.shape[0], 1024):
            c1 = min(h_sel.shape[0], c0 + 1024)
            m_c = c1 - c0
            if use_tc_fp32 and h_sel.dtype == torch.bfloat16:
                logits = logits_buf[:m_c]
                torch.mm(h_sel[c0:c1], w_eval_t, out=logits, out_dtype=torch.float32)
            else:
                logits = F.linear(h_sel[c0:c1], w_eval).float()
            if hb_eval is not None:
                logits = logits + hb_eval
            tc = tgt_t[c0:c1]
            picked = logits.gather(1, tc.unsqueeze(1)).squeeze(1)
            prev_c = prev_np[c0:c1]
            np.add.at(fold_cnt_loc[fi], prev_c, 1)
            for si, sc in enumerate(scales):
                if sc == 1.0:
                    lse = torch.logsumexp(logits, dim=-1)
                    nll_v = (lse - picked).double().cpu().numpy()
                else:
                    lse = torch.logsumexp(logits * sc, dim=-1)
                    nll_v = (lse - picked * sc).double().cpu().numpy()
                np.add.at(fold_nll_loc[fi, si], prev_c, nll_v)
        fold_bytes_loc[fi] += float(b_cnt)

    if use_ddp:
        t_nll = torch.from_numpy(fold_nll_loc).to(device=device, dtype=torch.float64)
        t_cnt = torch.from_numpy(fold_cnt_loc).to(device=device, dtype=torch.long)
        t_byt = torch.from_numpy(fold_bytes_loc).to(device=device, dtype=torch.float64)
        dist.all_reduce(t_nll, op=dist.ReduceOp.SUM)
        dist.all_reduce(t_cnt, op=dist.ReduceOp.SUM)
        dist.all_reduce(t_byt, op=dist.ReduceOp.SUM)
        fold_nll = t_nll.cpu().numpy()
        fold_cnt = t_cnt.cpu().numpy()
        fold_bytes = t_byt.cpu().numpy()
    else:
        fold_nll = fold_nll_loc
        fold_cnt = fold_cnt_loc
        fold_bytes = fold_bytes_loc

    tot_b = float(fold_bytes.sum())
    mode_code = 0  # 0=none, 1=s_global, 2=hier_post_id_tau
    s_global = 1.0
    best_bpb = 99.0
    raw_bpb = 99.0
    uni_oos_bpb = 99.0
    hier_oos_bpb = 99.0
    best_m_pair = (0.0, 0.0)
    pls_rel = np.ones(V, dtype=np.float32)

    if rank == 0 and tot_b > 0.0:
        try:
            tot_nll_all = fold_nll.sum(axis=(0, 2))
            raw_bpb = float(tot_nll_all[base_si] / (tot_b * _LN2))
            si_full = int(np.argmin(tot_nll_all))
            uni_full_bpb = float(tot_nll_all[si_full] / (tot_b * _LN2))

            has_two_folds = (fold_bytes[0] > 0.0 and fold_bytes[1] > 0.0)
            if has_two_folds:
                si_0 = int(np.argmin(fold_nll[0].sum(axis=1)))
                si_1 = int(np.argmin(fold_nll[1].sum(axis=1)))
                uni_nll_f1 = float(fold_nll[1, si_0].sum())
                uni_nll_f0 = float(fold_nll[0, si_1].sum())
                uni_bpb_f1 = uni_nll_f1 / (fold_bytes[1] * _LN2)
                uni_bpb_f0 = uni_nll_f0 / (fold_bytes[0] * _LN2)
                uni_oos_bpb = (uni_nll_f0 + uni_nll_f1) / (tot_b * _LN2)
            else:
                uni_bpb_f0 = uni_bpb_f1 = uni_oos_bpb = uni_full_bpb

            if raw_bpb - uni_full_bpb >= 1e-4 and (not has_two_folds or raw_bpb - uni_oos_bpb >= 5e-5):
                s_global = float(scales[si_full])
                best_bpb = uni_oos_bpb if has_two_folds else uni_full_bpb
                mode_code = 1
            else:
                s_global = 1.0
                best_bpb = raw_bpb
                mode_code = 0

            canon_arr = (
                np.asarray(canon_lut[:V], dtype=np.int64)
                if (canon_lut is not None and len(canon_lut) >= V)
                else None
            )
            if allow_hier and (has_two_folds or force_hier):
                cand_grid = [
                    (8.0, 24.0),
                    (16.0, 48.0),
                    (32.0, 96.0),
                    (64.0, 192.0),
                    (24.0, 0.0),
                    (64.0, 0.0),
                ]
                v_idx = np.arange(V, dtype=np.int64)
                best_cv = 1e9
                best_f0 = 1e9
                best_f1 = 1e9
                for m_tok, m_grp in cand_grid:
                    if has_two_folds:
                        ch01 = _select_post_id_scales(fold_nll[0], fold_cnt[0], m_tok, m_grp, canon_arr)
                        ch10 = _select_post_id_scales(fold_nll[1], fold_cnt[1], m_tok, m_grp, canon_arr)
                        nll_f1 = float(fold_nll[1, ch01, v_idx].sum())
                        nll_f0 = float(fold_nll[0, ch10, v_idx].sum())
                        b_f1 = nll_f1 / (fold_bytes[1] * _LN2)
                        b_f0 = nll_f0 / (fold_bytes[0] * _LN2)
                        cv = (nll_f0 + nll_f1) / (tot_b * _LN2)
                    else:
                        ch_f = _select_post_id_scales(fold_nll[0] + fold_nll[1], fold_cnt[0] + fold_cnt[1], m_tok, m_grp, canon_arr)
                        cv = float((fold_nll[0] + fold_nll[1])[ch_f, v_idx].sum() / (tot_b * _LN2))
                        b_f0 = b_f1 = cv
                    if cv < best_cv:
                        best_cv = cv
                        best_f0 = b_f0
                        best_f1 = b_f1
                        best_m_pair = (m_tok, m_grp)
                hier_oos_bpb = best_cv
                ref_uni_bpb = min(raw_bpb, uni_oos_bpb)
                both_folds_win = has_two_folds and ((uni_bpb_f0 - best_f0) >= 1e-4) and ((uni_bpb_f1 - best_f1) >= 1e-4)
                cv_wins = (ref_uni_bpb - best_cv) >= 2e-4
                if force_hier or (both_folds_win and cv_wins):
                    ch_all = _select_post_id_scales(
                        fold_nll[0] + fold_nll[1],
                        fold_cnt[0] + fold_cnt[1],
                        best_m_pair[0],
                        best_m_pair[1],
                        canon_arr,
                    )
                    pls_abs = scales_arr[ch_all]
                    if force_hier and float(np.max(np.abs(pls_abs - s_global))) < 1e-5:
                        pls_abs = pls_abs.copy()
                        pls_abs[0] = np.float32(s_global * 1.03)
                    s_base = s_global if abs(s_global - 1.0) > 1e-6 else float(scales[si_full])
                    s_global = s_base
                    pls_rel = (pls_abs / max(1e-4, s_global)).astype(np.float32)
                    best_bpb = best_cv
                    mode_code = 2
        except Exception:
            traceback.print_exc()

    meta_t = torch.tensor(
        [float(mode_code), float(s_global), float(best_bpb), float(raw_bpb), float(uni_oos_bpb), float(hier_oos_bpb)],
        dtype=torch.float64,
        device=device,
    )
    pls_t = torch.from_numpy(pls_rel).to(device=device, dtype=torch.float32)
    if use_ddp:
        dist.broadcast(meta_t, src=0)
        dist.broadcast(pls_t, src=0)

    mode_code = int(round(float(meta_t[0].item())))
    s_global = float(meta_t[1].item())
    best_bpb = float(meta_t[2].item())
    raw_bpb = float(meta_t[3].item())
    uni_oos_bpb = float(meta_t[4].item())
    hier_oos_bpb = float(meta_t[5].item())

    with torch.no_grad():
        if abs(s_global - 1.0) > 1e-6:
            model.lm_head.weight.mul_(s_global)
            if bool(model.c.get("use_head_bias", False)) and getattr(model, "head_bias", None) is not None:
                model.head_bias.mul_(s_global)
        if mode_code == 2:
            model.post_logit_scale.copy_(pls_t)
            model.c["use_post_logit_scale"] = True
        else:
            model.post_logit_scale.fill_(1.0)
            model.c["use_post_logit_scale"] = False

    mode_str = "hier_post_id_tau" if mode_code == 2 else ("s_global" if mode_code == 1 else "identity")
    return {
        "mode": mode_str,
        "s_global": round(s_global, 5),
        "best_tau": round(1.0 / max(1e-4, s_global), 5),
        "val_b_raw_bpb": round(raw_bpb, 6),
        "val_b_uni_oos_bpb": round(uni_oos_bpb, 6),
        "val_b_hier_oos_bpb": round(hier_oos_bpb, 6),
        "val_b_bpb": round(best_bpb, 6),
        "val_b_bytes": int(round(tot_b)),
        "m_pair": [float(best_m_pair[0]), float(best_m_pair[1])],
    }


# ==============================================================================
# 7. CLI Configuration (`exp08_a`: Unlooped 16L `3:1` `block=4` Inkling 2 Mini)
# ==============================================================================
DEFAULT_EXTRA_MODE = "auto_full60m"
DEFAULT_LAYERS = 16
DEFAULT_SW_PATTERN = 4
DEFAULT_ATTN_RES_BLOCK = 4
DEFAULT_LOOP_START = 4
DEFAULT_LOOP_END = 12
DEFAULT_LOOP_PASSES = 1


def parse_args():
    ap = argparse.ArgumentParser(
        description="Group A [A][60m] Unlooped 16L (3:1, block=4) Inkling 2 Mini + SM90 + Anti-Mem Trainer"
    )
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--seed", type=int, default=42)
    # Unlooped 16L `3:1` `block=4` Inkling 2 Mini (`D=1024, I=3072, 4x Full-32K at L3/L7/L11/L15, 0% ZeRO-1 pad`)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--inter", type=int, default=3072)
    ap.add_argument("--layers", type=int, default=DEFAULT_LAYERS)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--sliding_window", type=int, default=1024)
    ap.add_argument("--sliding_window_pattern", type=int, default=DEFAULT_SW_PATTERN)
    ap.add_argument("--full_attn_offset", type=int, default=2)
    ap.add_argument("--attn_res_block", type=int, default=DEFAULT_ATTN_RES_BLOCK)
    ap.add_argument("--loop_start", type=int, default=DEFAULT_LOOP_START)
    ap.add_argument("--loop_end", type=int, default=DEFAULT_LOOP_END)
    ap.add_argument("--loop_passes", type=int, default=DEFAULT_LOOP_PASSES)
    ap.add_argument("--loop_gate_rank", type=int, default=32)
    ap.add_argument("--split_ckpt_loop", type=int, default=1)
    ap.add_argument("--indep_head", type=int, default=1)
    ap.add_argument("--use_smear", type=int, default=0)
    ap.add_argument("--use_subscale", type=int, default=1)
    ap.add_argument("--subscale_attn", type=float, default=2.0)
    ap.add_argument("--subscale_mlp", type=float, default=0.5)
    ap.add_argument("--mlp_down_radius_scale", type=float, default=round(1.0 / math.sqrt(6.0), 8))
    ap.add_argument("--ar_reset_boundary", type=int, default=0)
    ap.add_argument("--msar_mode", type=str, default="nb7")
    ap.add_argument("--dense_ve_mode", type=str, default="b4")
    ap.add_argument("--use_mlp_x0_gate", type=int, default=1)
    ap.add_argument("--use_fourier_rel", type=int, default=1)
    ap.add_argument("--fourier_near", type=int, default=128)
    ap.add_argument("--fourier_nfreq", type=int, default=32)
    ap.add_argument("--use_head_bias", type=int, default=1)
    ap.add_argument("--head_bias_mpt", type=float, default=8.0)
    ap.add_argument("--emb_drop", type=float, default=0.0)
    ap.add_argument("--drop_head", type=float, default=0.03)
    ap.add_argument("--fast_adam_lr_scale", type=float, default=2.0)
    # Constant-`N_loc = 32,768` Curriculum (`S1: 16Kx16 ga=1 -> S2: 32Kx8 ga=1 -> S3: 32Kx8 ga=2`)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage1_end", type=float, default=0.16)
    ap.add_argument("--stage2_end", type=float, default=0.72)
    ap.add_argument("--stage3_grad_accum", type=int, default=2)
    ap.add_argument("--stage3_double", type=int, default=0)
    # CopyTikTok (`V=32,768`) + Dual-Corpus SystemBodyMacro(4) + DualSurface + RowEq + FBall + AdamC
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--macro_tok", type=int, default=4)
    ap.add_argument("--tok_fit_docs", type=int, default=2600)
    ap.add_argument("--max_docs", type=int, default=0)
    ap.add_argument("--dual_surface", type=int, default=1)
    ap.add_argument("--muon_lr", type=float, default=0.0145)
    ap.add_argument("--adam_lr", type=float, default=0.0056)
    ap.add_argument("--emb_wd", type=float, default=0.04)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--fball_head_scale", type=float, default=0.85)
    ap.add_argument("--z_loss", type=float, default=2e-4)
    ap.add_argument("--ls_nonargs", type=float, default=0.0)
    ap.add_argument("--warmup_steps", type=int, default=32)
    ap.add_argument("--wsd_decay_start", type=float, default=0.22)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    # Anti-Memorization Loss Weights (`1.24 / 0.96 -> 1.00` Cooldown Calibration) + MTP-{2,3}
    ap.add_argument("--demote_empty_args", type=int, default=1)
    ap.add_argument("--w_args_synth", type=float, default=1.24)
    ap.add_argument("--w_args_copy", type=float, default=0.96)
    ap.add_argument("--w_args_eval", type=float, default=1.00)
    ap.add_argument("--asym_keep_cd", type=int, default=0)
    ap.add_argument("--w_copy_src", type=float, default=0.42)
    ap.add_argument("--w_tc_shell", type=float, default=0.36)
    ap.add_argument("--w_reply", type=float, default=0.28)
    ap.add_argument("--w_think", type=float, default=0.20)
    ap.add_argument("--w_user", type=float, default=0.28)
    ap.add_argument("--w_sys", type=float, default=0.04)
    ap.add_argument("--w_tool", type=float, default=0.11)
    ap.add_argument("--w_empty_args", type=float, default=0.25)
    ap.add_argument("--anneal_start", type=float, default=0.68)
    ap.add_argument("--anneal_min", type=float, default=0.15)
    ap.add_argument("--beta_conj_max", type=float, default=0.08)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    # Data Selection, `/data/train/extra/` Streaming & Rotating 1-Win-Per-Session FFD
    ap.add_argument("--val_docs", type=int, default=96)
    ap.add_argument("--res0_keep", type=float, default=0.0)
    ap.add_argument("--prompt_cap", type=int, default=2)
    ap.add_argument("--repo_pow", type=float, default=0.50)
    ap.add_argument("--repo_cap", type=int, default=80)
    ap.add_argument("--ctx_warmup", type=int, default=128)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--sub10_proxy", type=int, default=0)
    ap.add_argument("--extra_mode", type=str, default=DEFAULT_EXTRA_MODE)
    ap.add_argument("--extra_dir", type=str, default="")
    ap.add_argument("--force_extra", type=int, default=0)
    # SWA / Power-EMA + 2-Fold OOS Post-Loop Calibration + Internal Wall-Clock Cap
    ap.add_argument("--use_swa", type=int, default=1)
    ap.add_argument("--swa_start", type=float, default=0.85)
    ap.add_argument("--swa_every", type=int, default=6)
    ap.add_argument("--use_pema", type=int, default=1)
    ap.add_argument("--pema_start", type=float, default=0.78)
    ap.add_argument("--pema_gamma", type=float, default=3.50)
    ap.add_argument("--pema_every", type=int, default=4)
    ap.add_argument("--temp_cal", type=int, default=1)
    ap.add_argument("--id_llr_cal", type=int, default=1)
    ap.add_argument("--id_llr_force", type=int, default=0)
    ap.add_argument("--eval_max_wins", type=int, default=0)
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--wall_budget_s", type=float, default=3475.0)
    ap.add_argument("--post_reserve_s", type=float, default=48.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=25)
    return ap.parse_args()


# ==============================================================================
# 8. Main Distributed Training, 3-Tier OOM Preflight & Post-Loop Gate
# ==============================================================================
def main():
    t_wall0 = _T0_IMPORT
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    torch._dynamo.config.cache_size_limit = 64
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    use_ddp = world > 1
    if use_ddp and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        dist.init_process_group(backend=backend)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    retok_tmp_dir = None
    extra_shard_dir = None
    extra_proc = None
    ex_log_f = None
    loader = None
    try:
        train_dir, src_tok_path = resolve_train_dir_and_tok(args.data)
        src_toks, src_offs_full = load_source_tokens(train_dir)
        n_src_total = len(src_offs_full)
        n_src_use = min(n_src_total, int(args.max_docs)) if int(args.max_docs) > 0 else n_src_total
        src_offs = src_offs_full[:n_src_use]
        src_dec = SourceDecoder(src_tok_path)

        meta_scanner = AsyncMetadataScanner(train_dir, n_src_use) if rank == 0 else None
        extra_mode = str(args.extra_mode or "none").lower()
        allow_extra_stream = (extra_mode != "none") and (
            bool(args.sub10_proxy)
            or int(args.max_steps) == 0
            or bool(args.force_extra)
        )
        extra_root = (
            os.path.abspath(args.extra_dir)
            if args.extra_dir
            else os.path.join(train_dir, "extra")
        )

        # 1. Rank 0 fits domain-matched `CopyTikTok` (`V=32,768`) + Dual-Corpus `SystemBodyMacro` and broadcasts
        tok_saved_path = os.path.join(args.out, "custom_tok.json")
        if rank == 0:
            try:
                ctok, t_tok_fit, fit_sample_texts = fit_copy_tokenizer(
                    src_tok_path,
                    src_toks,
                    src_offs,
                    src_dec,
                    target_vocab=int(args.target_vocab),
                    sample_docs=int(args.tok_fit_docs),
                    seed=int(args.seed),
                    macro_tok=int(args.macro_tok),
                    world=world,
                    extra_root=(extra_root if extra_mode != "none" else ""),
                )
                ctok.save(tok_saved_path)
                tok_bcast = [tok_saved_path, float(t_tok_fit), None]
            except Exception as exc:
                traceback.print_exc()
                tok_bcast = [None, 0.0, repr(exc)]
        else:
            fit_sample_texts = []
            tok_bcast = [None, 0.0, None]
        if use_ddp:
            dist.broadcast_object_list(tok_bcast, src=0)
        if tok_bcast[2] is not None or tok_bcast[0] is None:
            raise RuntimeError(f"Tokenizer fit failed on rank 0: {tok_bcast[2]}")
        if rank != 0:
            ctok = M.CopyTikTok.load(tok_bcast[0])
        t_tok_fit = float(tok_bcast[1])
        tagger = ToolArgsTokenTagger(ctok)

        # 2. Build Unlooped `16L` (`3:1`, `block=4`) `Inkling2Mini` + `DualSurface` + `ShardedInklingMuonH`
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        ga_s3 = max(1, int(args.stage3_grad_accum))
        B_s3 = (B_final * 2) if bool(args.stage3_double) else B_final
        if bool(args.prog_3stage) and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
            T1 = max(128, T_final // 2)
            B1 = B_final * 2
            if ga_s3 > 1 or B_s3 != B_final:
                stages = [
                    (T1, B1, 1, float(args.stage1_end)),
                    (T_final, B_final, 1, float(args.stage2_end)),
                    (T_final, B_s3, ga_s3, 2.0),
                ]
            else:
                stages = [
                    (T1, B1, 1, float(args.stage1_end)),
                    (T_final, B_final, 1, 2.0),
                ]
        else:
            stages = [(T_final, B_final, 1, 2.0)]

        eot_id_tok = ctok.token_to_id("<|eot_id|>")
        init_ckpt_loop = bool(int(args.loop_passes) > 1)
        mcfg = dict(
            M.CONFIG,
            vocab=int(ctok.vocab_size),
            bos_id=int(ctok.bos_id),
            eos_id=int(ctok.eos_id),
            eot_id=(-1 if eot_id_tok is None else int(eot_id_tok)),
            hidden=int(args.hidden),
            inter=int(args.inter),
            layers=int(args.layers),
            heads=int(args.heads),
            kv_heads=int(args.kv_heads),
            head_dim=int(args.head_dim),
            sliding_window_size=int(args.sliding_window),
            sliding_window_pattern=int(args.sliding_window_pattern),
            full_attn_offset=int(args.full_attn_offset),
            n_layers_per_attn_res_block=int(args.attn_res_block),
            loop_start=int(args.loop_start),
            loop_end=int(args.loop_end),
            loop_num_passes=int(args.loop_passes),
            loop_gate_rank=int(args.loop_gate_rank),
            seq_len=T_final,
            checkpoint_loop=init_ckpt_loop,
            split_ckpt_loop=bool(args.split_ckpt_loop) if init_ckpt_loop else False,
            emb_drop=float(args.emb_drop),
            indep_head=bool(args.indep_head),
            use_smear=bool(args.use_smear),
            use_subscale=bool(args.use_subscale),
            subscale_attn=float(args.subscale_attn),
            subscale_mlp=float(args.subscale_mlp),
            mlp_down_radius_scale=float(args.mlp_down_radius_scale),
            ar_reset_boundary=bool(args.ar_reset_boundary),
            msar_mode=str(args.msar_mode),
            dense_ve_mode=str(args.dense_ve_mode),
            use_mlp_x0_gate=bool(args.use_mlp_x0_gate),
            use_fourier_rel=bool(args.use_fourier_rel),
            fourier_near=int(args.fourier_near),
            fourier_nfreq=int(args.fourier_nfreq),
            use_head_bias=bool(args.use_head_bias),
            use_post_logit_scale=False,
        )
        model = M.Inkling2Mini(mcfg).to(device)
        model.init_weights(int(args.seed))

        surf_rows_gpu = None
        if bool(args.dual_surface):
            surf_rows_gpu = LEX.surface_rows(
                ctok.pb,
                tagger.canon_lut,
                specials=(*ctok.special_tokens.values(), int(ctok.bos_id), int(ctok.eos_id)),
            ).to(device=device, dtype=torch.long)
            model.enable_dual_surface(surf_rows_gpu)

        if bool(args.compile) and device.type == "cuda":
            M.compile_blocks()
            OZ.compile_optim_kernels()

        valid_vocab_mask = torch.tensor(
            [len(b) > 0 for b in ctok.pb], dtype=torch.bool, device=device
        )
        opt = OZ.ShardedInklingMuonH(
            model,
            world_size=world,
            rank=rank,
            device=device,
            muon_lr=float(args.muon_lr),
            adam_lr=float(args.adam_lr),
            emb_wd=float(args.emb_wd),
            head_surface_rows=surf_rows_gpu,
            head_row_eq=float(args.head_row_eq),
            head_valid_vocab=valid_vocab_mask,
            fast_adam_lr_scale=float(args.fast_adam_lr_scale),
        )

        max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _, _) in stages)
        use_fused_ce = bool(args.smem_ce)
        smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, args.hidden, device) if (device.type == "cuda" and use_fused_ce) else False
        ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
        ce_ws = (
            CK.DenseBF16CEWorkspace(
                chunk=ce_chunk_eff,
                vocab=int(ctok.vocab_size),
                hidden=int(args.hidden),
                device=device,
                world=world,
                surf_rows=surf_rows_gpu,
            )
            if use_fused_ce
            else None
        )

        use_mtp = (float(args.mtp2_weight) > 0.0 or float(args.mtp3_weight) > 0.0) and int(args.mtp_cap) > 0
        mtp_cap = min(int(args.mtp_cap), max_local_toks)
        if use_mtp:
            mtp_mod = ToolCallMTPAdapter(int(args.hidden), eps=float(mcfg["eps"])).to(device)
            mtp_mod.init_weights(int(args.seed))
            mtp_params = list(mtp_mod.parameters())
            mtp_opt = torch.optim.AdamW(
                mtp_params,
                lr=float(args.adam_lr),
                betas=(0.9, 0.95),
                weight_decay=0.01,
                fused=(device.type == "cuda"),
            )
        else:
            mtp_mod = None
            mtp_params = []
            mtp_opt = None

        phi_train, _, _, conj_stats = M.build_transducer_conjugate_tables(ctok, ctok.vocab_size)
        phi_lut_gpu = torch.from_numpy(phi_train).to(device=device, dtype=torch.long)
        has_conj_vocab = int(conj_stats.get("n_conj_active", 0)) > 0 and float(args.beta_conj_max) > 0.0

        w_dead_lut = torch.tensor(
            [float(args.w_tool), float(args.w_sys), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_ctx_lut = torch.tensor(
            [0.0, 0.0, float(args.w_user), float(args.w_think), float(args.w_reply), float(args.w_tc_shell), 0.0, 0.0, 0.0, float(args.w_empty_args)],
            dtype=torch.float32, device=device,
        )
        w_src_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, float(args.w_copy_src), 0.0],
            dtype=torch.float32, device=device,
        )
        w_synth_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_copy_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        conj_cat_lut = torch.tensor(
            [False, False, False, False, False, True, True, True, False, False],
            dtype=torch.bool, device=device,
        )
        mtp_cat_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.15, 0.55, 1.0, 0.85, 0.25, 0.15],
            dtype=torch.float32, device=device,
        )

        head_works = []
        args_stats_buf = torch.zeros(2, dtype=torch.float32, device=device)
        init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None

        def compute_aux_sched(t_frac: float):
            tf = max(0.0, min(1.0, float(t_frac)))
            if tf <= float(args.anneal_start):
                af_ctx = 1.0
            else:
                apg = min(1.0, (tf - float(args.anneal_start)) / max(1e-6, 1.0 - float(args.anneal_start)))
                af_ctx = 1.0 - (1.0 - float(args.anneal_min)) * apg

            if bool(args.asym_keep_cd):
                w6 = float(args.w_args_synth)
                w7 = float(args.w_args_copy)
            else:
                p_cal = min(1.0, max(0.0, (tf - float(args.stage2_end)) / max(1e-6, 1.0 - float(args.stage2_end))))
                w6 = (1.0 - p_cal) * float(args.w_args_synth) + p_cal * float(args.w_args_eval)
                w7 = (1.0 - p_cal) * float(args.w_args_copy) + p_cal * float(args.w_args_eval)

            if tf >= float(args.stage2_end):
                s12 = 0.0
            elif tf <= float(args.stage1_end):
                s12 = 1.0
            else:
                s12 = 1.0 - (tf - float(args.stage1_end)) / max(1e-6, float(args.stage2_end) - float(args.stage1_end))

            b_conj = (float(args.beta_conj_max) * s12) if has_conj_vocab else 0.0
            lam2 = (float(args.mtp2_weight) * s12) if use_mtp else 0.0
            lam3 = (float(args.mtp3_weight) * s12) if use_mtp else 0.0
            return af_ctx, w6, w7, b_conj, lam2, lam3

        def run_step(
            micro_batches: list,
            muon_lr_cur: float,
            adam_lr_cur: float,
            t_frac_cur: float = 0.0,
            fball_scale_cur: float = 1.0,
            mom_cd_cur: float = 0.0,
            batch_mult_cur: float = 1.0,
            log_gnorms: bool = False,
        ):
            ga = max(1, len(micro_batches))
            g_scale = 1.0 / float(ga)
            af_ctx, w6, w7, b_conj, lam2, lam3 = compute_aux_sched(t_frac_cur)
            w_lut = (
                af_ctx * (w_dead_lut + w_ctx_lut + w_src_lut)
                + w6 * w_synth_lut
                + w7 * w_copy_lut
            )
            mtp_active = use_mtp and (lam2 > 0.0 or lam3 > 0.0)
            drop_h_p = float(args.drop_head) if float(t_frac_cur) < 0.90 else 0.0

            opt.zero_grad()
            if mtp_opt is not None:
                mtp_opt.zero_grad(set_to_none=True)
            head_works.clear()

            loss_main_acc = torch.zeros((), dtype=torch.float32, device=device)
            head_ready = False
            head_override = None

            for m_i, batch_tuple in enumerate(micro_batches):
                ids, cu, mx, tgt, cat_tgt, valid = batch_tuple
                vf = valid.to(torch.float32)
                cat_idx = cat_tgt.long()
                w_tot = w_lut.index_select(0, cat_idx) * vf
                a_mask = ((cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 9)).to(torch.float32) * vf

                if b_conj > 0.0:
                    raw_phi = phi_lut_gpu.index_select(0, tgt)
                    use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
                    conj_tgt = torch.where(use_conj, raw_phi, -1)
                else:
                    conj_tgt = None

                idx2 = idx3 = w2_sel = w3_sel = None
                w2_sum = torch.zeros((), dtype=torch.float32, device=device)
                w3_sum = torch.zeros((), dtype=torch.float32, device=device)
                if mtp_active:
                    N_loc = valid.shape[0]
                    if lam2 > 0.0 and N_loc >= 2:
                        v2 = valid[:-1] & valid[1:]
                        w2_base = mtp_cat_lut.index_select(0, cat_idx[1:]) * v2.to(torch.float32)
                        w2_key = w2_base + (w2_base > 0.0).to(torch.float32) * (1e-4 * torch.rand_like(w2_base))
                        k2 = min(mtp_cap, N_loc - 1)
                        _, idx2 = torch.topk(w2_key, k=k2, largest=True, sorted=False)
                        w2_sel = w2_base.index_select(0, idx2)
                        w2_sum = w2_sel.sum()
                    if lam3 > 0.0 and N_loc >= 3:
                        v3 = valid[:-2] & valid[1:-1] & valid[2:]
                        w3_base = mtp_cat_lut.index_select(0, cat_idx[2:]) * v3.to(torch.float32)
                        w3_key = w3_base + (w3_base > 0.0).to(torch.float32) * (1e-4 * torch.rand_like(w3_base))
                        k3 = min(mtp_cap, N_loc - 2)
                        _, idx3 = torch.topk(w3_key, k=k3, largest=True, sorted=False)
                        w3_sel = w3_base.index_select(0, idx3)
                        w3_sum = w3_sel.sum()

                w_stats = torch.stack([w_tot.sum(), w2_sum, w3_sum])
                w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if use_ddp else None

                h = model.hidden(ids, cu, mx)
                h_ce = F.dropout(h, p=drop_h_p, training=True) if drop_h_p > 0.0 else h

                if ga == 1:
                    acc_mode = 0
                elif m_i == 0:
                    acc_mode = 1
                elif m_i == ga - 1:
                    acc_mode = 3
                else:
                    acc_mode = 2

                hb_ce = model.head_bias if bool(model.c.get("use_head_bias", False)) else None
                ls_na_cur = float(args.ls_nonargs)
                if use_fused_ce and ce_ws is not None:
                    loss_main = CK.FusedDenseBF16CE.apply(
                        h_ce,
                        opt.head_act,
                        tgt,
                        w_tot,
                        a_mask,
                        w_stats[0],
                        w_work,
                        64.0,
                        ce_ws,
                        opt.g_head_sh,
                        head_works,
                        args_stats_buf,
                        conj_tgt,
                        b_conj,
                        True,
                        0.0,
                        None,
                        float(args.z_loss),
                        hb_ce,
                        acc_mode,
                        g_scale,
                        ls_na_cur,
                    )
                    head_ready = True
                    head_override = ce_ws.gW_fp32_pad if (use_ddp and not opt.is_nccl) else None
                else:
                    if w_work is not None:
                        w_work.wait()
                    w_head_live = (
                        LEX.compose_vocab(model.lm_head.weight, model.head_surface_rows)
                        if model.head_surface_rows is not None
                        else model.lm_head.weight
                    )
                    loss_main, a_nll, a_cnt = chunked_weighted_ce(
                        h_ce,
                        w_head_live,
                        tgt,
                        w_tot,
                        a_mask=a_mask,
                        w_mean=w_stats[0],
                        min_denom=64.0,
                        z_loss=float(args.z_loss),
                        conj_tgt=conj_tgt,
                        beta_conj=b_conj,
                        head_bias=hb_ce,
                        ls_nonargs=ls_na_cur,
                    )
                    if m_i == 0:
                        args_stats_buf[0] = a_nll
                        args_stats_buf[1] = a_cnt
                    else:
                        args_stats_buf[0] = args_stats_buf[0] + a_nll
                        args_stats_buf[1] = args_stats_buf[1] + a_cnt
                    head_ready = False
                    head_override = None

                loss_tot = loss_main
                if mtp_active:
                    w_head_det = opt.head_act.detach()
                    emb_w_det = (
                        LEX.compose_vocab(model.embed.weight.detach(), model.surface_rows)
                        if model.surface_rows is not None
                        else model.embed.weight.detach()
                    )
                    if idx2 is not None and lam2 > 0.0:
                        h2 = mtp_mod.head2(h.index_select(0, idx2), emb_w_det.index_select(0, tgt.index_select(0, idx2)))
                        l2, _, _ = chunked_weighted_ce(
                            h2, w_head_det, tgt.index_select(0, idx2 + 1), w2_sel, w_mean=w_stats[1], min_denom=16.0,
                            head_bias=hb_ce,
                        )
                        loss_tot = loss_tot + float(lam2) * l2
                    if idx3 is not None and lam3 > 0.0:
                        h3 = mtp_mod.head3(
                            h.index_select(0, idx3),
                            emb_w_det.index_select(0, tgt.index_select(0, idx3)),
                            emb_w_det.index_select(0, tgt.index_select(0, idx3 + 1)),
                        )
                        l3, _, _ = chunked_weighted_ce(
                            h3, w_head_det, tgt.index_select(0, idx3 + 2), w3_sel, w_mean=w_stats[2], min_denom=16.0,
                            head_bias=hb_ce,
                        )
                        loss_tot = loss_tot + float(lam3) * l3

                (loss_tot * g_scale if ga > 1 else loss_tot).backward()
                loss_main_acc = loss_main_acc + loss_main.detach() * g_scale

            if mtp_active and mtp_opt is not None:
                if use_ddp:
                    for mp_p in mtp_params:
                        if mp_p.grad is not None:
                            dist.all_reduce(mp_p.grad, op=dist.ReduceOp.AVG)
                adamc_wd = 0.01 * (float(adam_lr_cur) / max(1e-8, float(args.adam_lr)))
                for grp in mtp_opt.param_groups:
                    grp["lr"] = float(adam_lr_cur)
                    grp["weight_decay"] = adamc_wd
                if float(adam_lr_cur) > 0.0:
                    mtp_opt.step()

            gn_info = opt.step(
                muon_lr=float(muon_lr_cur),
                adam_lr=float(adam_lr_cur),
                head_grad_override=head_override,
                fball_head_scale=float(fball_scale_cur),
                head_grad_ready=head_ready,
                head_works=head_works,
                mom_cd_frac=float(mom_cd_cur),
                batch_mult=float(batch_mult_cur),
                log_gnorms=log_gnorms,
            )
            return loss_main_acc, gn_info

        # 2b. 3-Tier Peak GPU Preflight on CUDA BEFORE CPU corpus retokenization
        preflight_info = {"status": "cpu_skip"}
        if device.type == "cuda":
            assert M._HAS_TRITON and (not bool(args.use_fourier_rel) or M.inkling_fourier_attn is not None), (
                "Fatal: CUDA execution requires Triton kernels (M._HAS_TRITON & inkling_fourier_attn) — refusing OOM fallback!"
            )
            total_hbm = float(torch.cuda.get_device_properties(device).total_memory)

            def _try_preflight_shape(
                T_pf: int, B_pf: int, ga_pf: int, ckpt_pf: bool, split_ckpt_pf: bool, tf_pf: float = 0.10
            ) -> tuple[bool, float]:
                model.c["checkpoint_loop"] = bool(ckpt_pf)
                model.c["split_ckpt_loop"] = bool(ckpt_pf and split_ckpt_pf)
                N_pf = (B_pf // world) * T_pf
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                try:
                    bl_pf = max(1, B_pf // world)
                    mbs = []
                    for _ in range(max(1, int(ga_pf))):
                        ids_pf = torch.randint(0, ctok.vocab_size, (N_pf,), device=device, dtype=torch.long)
                        cu_pf = torch.arange(0, (bl_pf + 1) * T_pf, T_pf, device=device, dtype=torch.int32)
                        tgt_pf = torch.randint(0, ctok.vocab_size, (N_pf,), device=device, dtype=torch.long)
                        cat_pf = torch.full((N_pf,), 6, device=device, dtype=torch.uint8)
                        val_pf = torch.ones((N_pf,), device=device, dtype=torch.bool)
                        mbs.append((ids_pf, cu_pf, T_pf, tgt_pf, cat_pf, val_pf))
                    run_step(mbs, 0.0, 0.0, t_frac_cur=tf_pf)
                    torch.cuda.synchronize(device)
                    peak_gb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
                    ok = (float(torch.cuda.max_memory_allocated(device)) <= 0.91 * total_hbm)
                    del mbs
                    return ok, peak_gb
                except RuntimeError as oom_e:
                    if "out of memory" in str(oom_e).lower():
                        opt.zero_grad()
                        torch.cuda.empty_cache()
                        return False, total_hbm / (1024.0 ** 3)
                    raise

            T_peak, B_peak, ga_peak, _ = stages[-1]
            t0_ckpt = bool(int(args.loop_passes) > 1)
            t0_split = bool(args.split_ckpt_loop) if t0_ckpt else False
            ok0, pk0 = _try_preflight_shape(T_peak, B_peak, ga_peak, t0_ckpt, t0_split, tf_pf=0.10)
            tier_t = torch.tensor([0 if ok0 else 1, int(pk0 * 100)], dtype=torch.long, device=device)
            if use_ddp:
                dist.all_reduce(tier_t, op=dist.ReduceOp.MAX)
            if int(tier_t[0].item()) == 0:
                model.c["checkpoint_loop"] = t0_ckpt
                model.c["split_ckpt_loop"] = t0_split
                preflight_info = {
                    "tier": 0,
                    "checkpoint_loop": t0_ckpt,
                    "split_ckpt_loop": t0_split,
                    "B_s3": B_peak,
                    "ga_s3": ga_peak,
                    "peak_gb": round(int(tier_t[1].item()) / 100.0, 2),
                }
            else:
                t1_split = (not t0_ckpt) and bool(args.split_ckpt_loop)
                ok1, pk1 = _try_preflight_shape(T_peak, B_peak, ga_peak, True, t1_split, tf_pf=0.10)
                tier1_t = torch.tensor([0 if ok1 else 1, int(pk1 * 100)], dtype=torch.long, device=device)
                if use_ddp:
                    dist.all_reduce(tier1_t, op=dist.ReduceOp.MAX)
                if int(tier1_t[0].item()) == 0:
                    model.c["checkpoint_loop"] = True
                    model.c["split_ckpt_loop"] = t1_split
                    preflight_info = {
                        "tier": 1,
                        "checkpoint_loop": True,
                        "split_ckpt_loop": t1_split,
                        "B_s3": B_peak,
                        "ga_s3": ga_peak,
                        "peak_gb": round(int(tier1_t[1].item()) / 100.0, 2),
                    }
                else:
                    B_fb = B_final
                    stages[-1] = (T_peak, B_fb, ga_peak, stages[-1][3])
                    max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _, _) in stages)
                    _, pk2 = _try_preflight_shape(T_peak, B_fb, ga_peak, True, False, tf_pf=0.10)
                    model.c["checkpoint_loop"] = True
                    model.c["split_ckpt_loop"] = False
                    preflight_info = {
                        "tier": 2,
                        "checkpoint_loop": True,
                        "split_ckpt_loop": False,
                        "B_s3": B_fb,
                        "ga_s3": ga_peak,
                        "peak_gb": round(pk2, 2),
                    }

            seen_n = {(stages[-1][1] // world) * stages[-1][0]}
            for T_s, B_s, _, _ in stages[:-1]:
                N_s = (B_s // world) * T_s
                if N_s not in seen_n:
                    _try_preflight_shape(
                        T_s, B_s, 1, bool(model.c["checkpoint_loop"]), bool(model.c["split_ckpt_loop"])
                    )
                    seen_n.add(N_s)

            model.load_state_dict(init_sd)
            if use_mtp and init_mtp_sd is not None:
                mtp_mod.load_state_dict(init_mtp_sd)
                mtp_opt.state.clear()
            opt.reset_from_model()
            opt.zero_grad()
            torch.cuda.empty_cache()

        del init_sd, init_mtp_sd
        gc.collect()

        # 3. DDP-Parallel Retokenize + Role/Prequential/`cat=9` Pre-Tag across all `world` ranks
        doc_indices = np.arange(n_src_use, dtype=np.int64)
        toks, cats_mmap, offs, retok_tmp_dir, retok_stats = retokenize_and_tag_ddp(
            src_toks,
            src_offs,
            src_dec,
            ctok,
            tagger,
            doc_indices,
            args.out,
            rank,
            world,
            use_ddp,
            demote_empty_args=bool(args.demote_empty_args),
        )

        # 4. Join rank-0 metadata scanner, build repo-disjoint Split-A/Split-B holdout & target profile JSON
        if rank == 0 and meta_scanner is not None:
            try:
                meta_raw, meta_err, meta_s = meta_scanner.result()
                meta_bcast = [meta_raw, meta_err, round(meta_s, 2)]
            except Exception as m_exc:
                traceback.print_exc()
                meta_bcast = [None, repr(m_exc), 0.0]
        else:
            meta_bcast = [None, None, 0.0]
        if use_ddp:
            dist.broadcast_object_list(meta_bcast, src=0)
        meta, meta_err, meta_s = meta_bcast[0], meta_bcast[1], float(meta_bcast[2])
        if meta is None:
            meta = {"found": False, "resolved": np.full(len(offs), -1, dtype=np.int8), "repos": [""] * len(offs), "n_parsed": 0}

        (
            resampler,
            val_docs_a,
            val_docs_b,
            seen_train_probe,
            excl_repos,
            all_train_repos,
            res1_train_repos,
            sel_stats,
        ) = build_splits_and_resampler(
            offs,
            retok_stats["phs"],
            retok_stats["repo_fbs"],
            meta,
            val_docs_target=int(args.val_docs),
            res0_keep=float(args.res0_keep),
            prompt_cap=int(args.prompt_cap),
            repo_pow=float(args.repo_pow),
            repo_cap=int(args.repo_cap),
            sub10_proxy=bool(args.sub10_proxy),
            seed=int(args.seed),
        )

        hb_stats = {"enabled": False}
        if bool(args.use_head_bias):
            hb_gpu, hb_stats = compute_head_marginal_bias_ddp(
                toks,
                cats_mmap,
                offs,
                retok_stats["phs"],
                retok_stats["repo_fbs"],
                meta,
                resampler.base_elig,
                valid_vocab_mask,
                vocab_size=int(ctok.vocab_size),
                eos_id=int(ctok.eos_id),
                res0_keep=float(args.res0_keep),
                mass_per_tok=float(args.head_bias_mpt),
                rank=rank,
                world=world,
                use_ddp=use_ddp,
                device=device,
            )
            hb_stats["enabled"] = True
            with torch.no_grad():
                model.head_bias.copy_(hb_gpu)
            model.c["use_head_bias"] = True
        else:
            model.c["use_head_bias"] = False

        extra_cmd = None
        if allow_extra_stream and os.path.isdir(extra_root):
            if rank == 0:
                try:
                    extra_shard_dir = tempfile.mkdtemp(prefix="nanotb_extra_", dir=retok_tmp_dir)
                    prof_obj = ES.build_target_profile(
                        fit_sample_texts[:512], all_train_repos, res1_train_repos, excl_repos
                    )
                    prof_json = os.path.join(extra_shard_dir, "target_profile.json")
                    with open(prof_json, "w", encoding="utf-8") as fp:
                        json.dump(prof_obj, fp)
                    ex_bcast = [extra_shard_dir, prof_json, prof_obj.get("n_valid", 0)]
                except Exception as ex_e:
                    traceback.print_exc()
                    print(f"[extra_stream] profile prep failed: {ex_e!r}", flush=True)
                    ex_bcast = [None, None, 0]
            else:
                ex_bcast = [None, None, 0]
            if use_ddp:
                dist.broadcast_object_list(ex_bcast, src=0)
            extra_shard_dir, prof_json, prof_n_valid = ex_bcast[0], ex_bcast[1], int(ex_bcast[2])
            if extra_shard_dir is not None and rank == 0 and prof_n_valid > 0:
                docs_per_sh = 96 if bool(args.sub10_proxy) else 160
                max_sh_t0 = 16 if bool(args.sub10_proxy) else 96
                max_sh_t1 = 8 if bool(args.sub10_proxy) else 48
                extra_cmd = [
                    sys.executable,
                    os.path.join(_HERE, "extra_stream.py"),
                    "--tok_path", tok_saved_path,
                    "--out_dir", extra_shard_dir,
                    "--auto_discover_dir", extra_root,
                    "--target_profile_json", prof_json,
                    "--docs_per_shard", str(docs_per_sh),
                    "--max_shards_t0", str(max_sh_t0),
                    "--max_shards_t1", str(max_sh_t1),
                    "--t0_r2_keep", "1.0",
                    "--t1_r2_keep", "0.15",
                    "--repo_pps_cap", "8",
                    "--sub10_match", str(int(bool(args.sub10_proxy))),
                    "--parent_pid", str(os.getpid()),
                    "--seed", str(int(args.seed) + 919),
                ]
        extra_pool = (
            ES.ExtraShardPool(
                extra_shard_dir,
                rank,
                world,
                int(ctok.bos_id),
                int(ctok.eos_id),
                seed=int(args.seed) + 3030,
                ctx_warmup=int(args.ctx_warmup),
            )
            if extra_shard_dir is not None
            else None
        )

        raw_repos_list = meta.get("repos", [""] * len(offs))
        fb_repos_list = retok_stats["repo_fbs"]
        doc_repo_keys = [
            (str(raw_repos_list[i]) if (i < len(raw_repos_list) and raw_repos_list[i]) else str(fb_repos_list[i]))
            for i in range(len(offs))
        ]
        src_toks = None
        src_offs_full = None
        src_offs = None
        src_dec = None
        fit_sample_texts = None
        meta = None
        gc.collect()

        shs_arr = retok_stats["shs"]

        def pack_fn(T_stage: int, ep: int):
            return pack_epoch_bins(
                offs,
                T_stage,
                world,
                resampler,
                shs_arr,
                ctx_warmup=int(args.ctx_warmup),
                one_win_per_sess=bool(args.one_win_per_sess),
                epoch=ep,
                seed=int(args.seed),
            )

        epoch_cache = {}
        for T_s, _, _, _ in stages:
            if (T_s, 0) not in epoch_cache:
                epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

        primary_ep_tokens = float(max(1, len(epoch_cache[(T_final, 0)]) * T_final))
        cur_stage = 0
        cur_T, cur_B, cur_ga, cur_end_frac = stages[0]
        base_bt = float(max(1, cur_T * cur_B * cur_ga))
        cur_batch_mult = 1.0
        p_t0_init, p_t1_init = compute_extra_probs(
            extra_mode, 0.0, 0.0, 0.0, force_extra=bool(args.force_extra)
        )
        loader = StageLoader(
            toks,
            cats_mmap,
            offs,
            cur_T,
            cur_B,
            rank,
            world,
            int(args.seed) + 1000,
            int(ctok.eos_id),
            epoch_cache,
            pack_fn,
            start_ep=0,
            start_frac=0.0,
            extra_pool=extra_pool,
            p_t0=p_t0_init,
            p_t1=p_t1_init,
            pin_memory=(device.type == "cuda"),
            bos_id=int(ctok.bos_id),
        )
        next_batch = loader.next(device)

        if rank == 0:
            pc = model.param_counts()
            cat_h = [int(x) for x in retok_stats["cat_hist"].tolist()]
            print(
                f"[setup] wall={time.perf_counter()-t_wall0:.1f}s tok_fit={t_tok_fit:.1f}s "
                f"retok_tag={retok_stats['retok_s']:.1f}s meta={meta_s:.1f}s(err={meta_err}) "
                f"docs={retok_stats['n_docs']} toks={retok_stats['total_toks']/1e6:.2f}M "
                f"V={ctok.vocab_size}(sys_macros={len(ctok.system_bodies)}) "
                f"params={pc['total_params']/1e6:.2f}M(phys_non_emb={pc['non_embed_params']/1e6:.2f}M,"
                f"logical_non_emb={pc['logical_non_embed_activations']/1e6:.2f}M) "
                f"preflight={preflight_info} smem_ce={smem_ok} dual_surf={bool(args.dual_surface)} "
                f"fourier=({model.c.get('use_fourier_rel')},{model.c.get('fourier_near')},{model.c.get('fourier_nfreq')}) "
                f"subscale={model.c.get('use_subscale')} head_bias={hb_stats} "
                f"cat10={cat_h} stages={stages} sel={sel_stats} extra_mode={extra_mode}",
                flush=True,
            )

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if use_ddp:
            dist.barrier()

        # 5. Start `clock` and immediately launch `extra_stream.py` (`CUDA_VISIBLE_DEVICES=""`) on rank 0
        clock.init(args.out)
        if rank == 0 and extra_cmd is not None and extra_shard_dir is not None:
            try:
                env_ex = dict(os.environ)
                env_ex["CUDA_VISIBLE_DEVICES"] = ""
                ex_log_f = open(os.path.join(extra_shard_dir, "extra_stream.log"), "w", encoding="utf-8")
                extra_proc = subprocess.Popen(extra_cmd, stdout=ex_log_f, stderr=ex_log_f, env=env_ex)
                print(f"[extra_stream] launched pid={extra_proc.pid} root={extra_root} dir={extra_shard_dir}", flush=True)
            except Exception as ex_launch_err:
                print(f"[extra_stream] spawn warning (continuing on core): {ex_launch_err!r}", flush=True)

        raw_clock_s = float(clock.budget_seconds())
        post_res = 0.0 if int(args.max_steps) > 0 else float(args.post_reserve_s)
        wall_so_far_t = torch.tensor([time.perf_counter() - t_wall0], dtype=torch.float32, device=device)
        if use_ddp:
            dist.broadcast(wall_so_far_t, src=0)
        wall_so_far = float(wall_so_far_t.item())
        if float(args.wall_budget_s) > 0.0:
            train_budget_s = min(
                max(20.0, raw_clock_s - post_res),
                max(20.0, float(args.wall_budget_s) - wall_so_far - post_res),
            )
        else:
            train_budget_s = max(20.0, raw_clock_s - post_res)

        t_train0 = time.perf_counter()
        step = 0
        stage_steps = 0
        stage_micro_steps = 0
        tot_tokens_seen = 0
        core_tokens_seen = 0.0
        lr_spike_scale = 1.0
        n_rollbacks = 0
        ctrl_t = torch.zeros(3, dtype=torch.float32, device=device)
        spike_t = torch.zeros(1, dtype=torch.long, device=device)
        log_every = max(1, int(args.log_every))
        loss_ema = None

        while True:
            if rank == 0:
                try:
                    el = time.perf_counter() - t_train0
                    rem_clock_s = raw_clock_s - float(clock.total())
                    if int(args.max_steps) > 0:
                        tf = min(1.0, float(step) / max(1.0, float(args.max_steps)))
                        stop_flag = 1.0 if (step >= int(args.max_steps) or el >= train_budget_s) else 0.0
                    else:
                        tf = min(1.0, el / max(1.0, train_budget_s))
                        stop_flag = 1.0 if (el >= train_budget_s or rem_clock_s <= post_res) else 0.0
                    ctrl_t[0] = stop_flag
                    ctrl_t[1] = tf
                    ctrl_t[2] = el
                except Exception:
                    traceback.print_exc()
                    ctrl_t[0] = 1.0
            if use_ddp:
                dist.broadcast(ctrl_t, src=0)
            stop_now = float(ctrl_t[0].item()) > 0.5
            t_frac = float(ctrl_t[1].item())
            el_s = float(ctrl_t[2].item())
            if stop_now:
                break

            actual_prim_ep = core_tokens_seen / primary_ep_tokens
            proj_prim_ep = (
                (float(tot_tokens_seen) / max(0.02, t_frac)) / primary_ep_tokens
                if step >= 8 and t_frac >= 0.02
                else 0.0
            )

            while cur_stage + 1 < len(stages) and t_frac >= cur_end_frac:
                cur_ep, cur_efrac = loader.cursor_state(stage_micro_steps)
                ex_counts_prev = (loader.core_cnt, loader.ex_t0_cnt, loader.ex_t1_cnt)
                loader.stop()
                cur_stage += 1
                cur_T, cur_B, cur_ga, cur_end_frac = stages[cur_stage]
                cur_batch_mult = float(cur_T * cur_B * cur_ga) / base_bt
                stage_steps = 0
                stage_micro_steps = 0
                pt0_s, pt1_s = compute_extra_probs(
                    extra_mode, t_frac, actual_prim_ep, proj_prim_ep, force_extra=bool(args.force_extra)
                )
                loader = StageLoader(
                    toks,
                    cats_mmap,
                    offs,
                    cur_T,
                    cur_B,
                    rank,
                    world,
                    int(args.seed) + 1000 + cur_stage * 17,
                    int(ctok.eos_id),
                    epoch_cache,
                    pack_fn,
                    start_ep=cur_ep,
                    start_frac=cur_efrac,
                    extra_pool=extra_pool,
                    p_t0=pt0_s,
                    p_t1=pt1_s,
                    pin_memory=(device.type == "cuda"),
                    bos_id=int(ctok.bos_id),
                )
                next_batch = loader.next(device)
                if rank == 0:
                    print(
                        f"[stage->{cur_stage+1}] step={step} t_frac={t_frac:.3f} T={cur_T} B={cur_B} ga={cur_ga} "
                        f"cursor=(ep={cur_ep},frac={cur_efrac:.3f}) prim_ep={actual_prim_ep:.3f} prev_bins={ex_counts_prev}",
                        flush=True,
                    )

            pt0_cur, pt1_cur = compute_extra_probs(
                extra_mode, t_frac, actual_prim_ep, proj_prim_ep, force_extra=bool(args.force_extra)
            )
            loader.set_extra_probs(pt0_cur, pt1_cur)

            micro_batches = []
            for _ in range(cur_ga):
                micro_batches.append(next_batch)
                next_batch = loader.next(device)

            muon_lr_cur, adam_lr_cur, fball_cur, mom_cd_cur = clock_wsd_schedule(
                step,
                t_frac,
                float(args.muon_lr) * lr_spike_scale,
                float(args.adam_lr) * lr_spike_scale,
                int(args.warmup_steps),
                float(args.wsd_decay_start),
                float(args.min_lr_frac),
                batch_mult=cur_batch_mult,
                stage_steps=stage_steps + 1,
                fball_final_scale=float(args.fball_head_scale),
            )
            do_log = (step == 0) or ((step + 1) % log_every == 0)
            clock.start()
            loss_t, gn_info = run_step(
                micro_batches,
                muon_lr_cur,
                adam_lr_cur,
                t_frac_cur=t_frac,
                fball_scale_cur=fball_cur,
                mom_cd_cur=mom_cd_cur,
                batch_mult_cur=cur_batch_mult,
                log_gnorms=do_log,
            )
            go_clock = clock.stop()
            lv_step = float(loss_t.item())
            local_spike = (not math.isfinite(lv_step)) or (
                loss_ema is not None and step >= 20 and lv_step > 10.0 * max(0.25, loss_ema)
            )
            spike_t[0] = 1 if local_spike else 0
            if use_ddp:
                dist.all_reduce(spike_t, op=dist.ReduceOp.MAX)
            if int(spike_t[0].item()) > 0:
                rb_step = opt.rollback_healthy_state()
                lr_spike_scale = max(0.125, lr_spike_scale * 0.5)
                n_rollbacks += 1
                if rank == 0:
                    print(
                        f"[spike_guard] step={step} loss={lv_step} ema={loss_ema} -> rolled back to healthy_step={rb_step}, "
                        f"lr_spike_scale={lr_spike_scale:.3f} (n_rollbacks={n_rollbacks})",
                        flush=True,
                    )
                step += 1
                if not go_clock:
                    break
                continue

            step += 1
            stage_steps += 1
            stage_micro_steps += cur_ga
            step_toks = cur_T * cur_B * cur_ga
            tot_tokens_seen += step_toks
            core_tokens_seen += float(step_toks) * max(0.0, 1.0 - pt0_cur - pt1_cur)
            loss_ema = lv_step if loss_ema is None else (0.95 * loss_ema + 0.05 * lv_step)

            if step == 16 or (step % 100 == 0):
                opt.snapshot_healthy_state(step)

            if bool(args.use_swa) and t_frac >= float(args.swa_start) and (step % max(1, int(args.swa_every)) == 0):
                opt.update_swa()
            if bool(args.use_pema) and t_frac >= float(args.pema_start) and (step % max(1, int(args.pema_every)) == 0):
                opt.update_pema(gamma=float(args.pema_gamma))

            if do_log and rank == 0:
                try:
                    lv = lv_step
                    a_cnt = float(args_stats_buf[1].item())
                    a_nll_m = float(args_stats_buf[0].item() / max(1.0, a_cnt))
                    tok_s = float(tot_tokens_seen) / max(1e-3, time.perf_counter() - t_train0)
                    sh_rdy = extra_pool.shard_counts() if extra_pool is not None else (0, 0)
                    print(
                        f"[step {step:5d}] tf={t_frac:.3f} el={el_s:.1f}s/{train_budget_s:.0f}s "
                        f"S{cur_stage+1}({cur_T}x{cur_B}xga{cur_ga}) loss={lv:.4f}(ema={loss_ema:.4f}) "
                        f"args_nll={a_nll_m:.4f} lr=({muon_lr_cur:.5f},{adam_lr_cur:.5f}) fb={fball_cur:.3f} "
                        f"gn=({gn_info.get('gnorm_muon', 0.0):.2f},{gn_info.get('gnorm_head', 0.0):.2f}) "
                        f"ep={core_tokens_seen/primary_ep_tokens:.3f} swa={opt.swa_count} pema={opt.pema_count} "
                        f"ex=({loader.ex_t0_cnt},{loader.ex_t1_cnt}/{loader.core_cnt},sh={sh_rdy}) "
                        f"tok/s={tok_s/1e3:.1f}K",
                        flush=True,
                    )
                except Exception as log_exc:
                    print(f"[step {step:5d}] log_warn={log_exc!r}", flush=True)
            if not go_clock:
                break

        final_prim_ep = core_tokens_seen / primary_ep_tokens
        if loader is not None:
            final_bin_counts = (loader.core_cnt, loader.ex_t0_cnt, loader.ex_t1_cnt)
            loader.stop()
            loader = None
        else:
            final_bin_counts = (0, 0, 0)

        if extra_proc is not None:
            try:
                extra_proc.terminate()
                extra_proc.wait(timeout=2.0)
            except Exception:
                try:
                    extra_proc.kill()
                except Exception:
                    pass
            extra_proc = None

        if bool(args.use_swa) and opt.swa_count == 0 and step >= 2:
            opt.update_swa()
        if bool(args.use_pema) and opt.pema_count == 0 and step >= 2:
            opt.update_pema(gamma=float(args.pema_gamma))

        # 6. Post-Loop Split-A Checkpoint Selection (`{raw_final, plain_swa, sph_swa, sph_pema, half_pema}`)
        t_post0 = time.perf_counter()
        eval_mw = int(args.eval_max_wins)
        model.eval()
        opt.sync_fp32_to_model()
        cand_scores = {}
        with M.uncompiled_blocks():
            raw_bpb, val_a_bytes = eval_static_val_bpb(
                model, ctok, toks, cats_mmap, offs, val_docs_a, device, rank, world, use_ddp,
                seq_len=T_final, fixed_N_loc=0, max_wins=eval_mw,
            )
            cand_scores["raw_final"] = round(raw_bpb, 6)
            best_name = "raw_final"
            best_bpb = raw_bpb
            avg_margin = 0.0001

            if opt.swa_count >= 2:
                if opt.sync_swa_to_model(spherical=False):
                    bpb_pswa, _ = eval_static_val_bpb(
                        model, ctok, toks, cats_mmap, offs, val_docs_a, device, rank, world, use_ddp,
                        seq_len=T_final, fixed_N_loc=0, max_wins=eval_mw,
                    )
                    cand_scores["plain_swa"] = round(bpb_pswa, 6)
                    if bpb_pswa < best_bpb - avg_margin:
                        best_bpb = bpb_pswa
                        best_name = "plain_swa"
                if opt.sync_swa_to_model(spherical=True):
                    bpb_sswa, _ = eval_static_val_bpb(
                        model, ctok, toks, cats_mmap, offs, val_docs_a, device, rank, world, use_ddp,
                        seq_len=T_final, fixed_N_loc=0, max_wins=eval_mw,
                    )
                    cand_scores["sph_swa"] = round(bpb_sswa, 6)
                    if bpb_sswa < best_bpb - avg_margin:
                        best_bpb = bpb_sswa
                        best_name = "sph_swa"

            if opt.pema_count > 0:
                if opt.sync_pema_to_model(spherical=True):
                    bpb_pema, _ = eval_static_val_bpb(
                        model, ctok, toks, cats_mmap, offs, val_docs_a, device, rank, world, use_ddp,
                        seq_len=T_final, fixed_N_loc=0, max_wins=eval_mw,
                    )
                    cand_scores["sph_pema"] = round(bpb_pema, 6)
                    if bpb_pema < best_bpb - avg_margin:
                        best_bpb = bpb_pema
                        best_name = "sph_pema"
                if opt.sync_half_pema_to_model(spherical=True):
                    bpb_hpema, _ = eval_static_val_bpb(
                        model, ctok, toks, cats_mmap, offs, val_docs_a, device, rank, world, use_ddp,
                        seq_len=T_final, fixed_N_loc=0, max_wins=eval_mw,
                    )
                    cand_scores["half_pema"] = round(bpb_hpema, 6)
                    if bpb_hpema < best_bpb - avg_margin:
                        best_bpb = bpb_hpema
                        best_name = "half_pema"

            win_box = [best_name if rank == 0 else None]
            if use_ddp:
                dist.broadcast_object_list(win_box, src=0)
            chosen_ckpt = win_box[0] or "raw_final"
            if chosen_ckpt == "plain_swa":
                opt.sync_swa_to_model(spherical=False)
            elif chosen_ckpt == "sph_swa":
                opt.sync_swa_to_model(spherical=True)
            elif chosen_ckpt == "sph_pema":
                opt.sync_pema_to_model(spherical=True)
            elif chosen_ckpt == "half_pema":
                opt.sync_half_pema_to_model(spherical=True)
            else:
                opt.restore_final_to_model()

            # 7. Permanently fold 4-channel `DualSurface` into `embed.weight` & `lm_head.weight` (`0.000 s` eval cost)
            model.fold_dual_surface_()

            # 8. Split-B Repo-Disjoint 2-Fold OOS Calibration (`s_global` vs causal `hier_post_id_tau`)
            cal_info = {
                "mode": "disabled",
                "s_global": 1.0,
                "best_tau": 1.0,
                "val_b_bpb": float(best_bpb),
                "val_b_bytes": 0,
            }
            if bool(args.temp_cal) and len(val_docs_b) > 0:
                cal_info = fit_oos_id_llr(
                    model,
                    ctok,
                    toks,
                    cats_mmap,
                    offs,
                    val_docs_b,
                    doc_repo_keys,
                    tagger.canon_lut,
                    device,
                    rank,
                    world,
                    use_ddp,
                    seq_len=T_final,
                    max_wins=eval_mw,
                    allow_hier=bool(args.id_llr_cal),
                    force_hier=bool(args.id_llr_force),
                )
            best_tau = float(cal_info["best_tau"])
            val_b_bpb = float(cal_info["val_b_bpb"])
            val_b_bytes = int(cal_info["val_b_bytes"])

            # 9. Memorization Gap Telemetry (`[mem-gap]`: seen-train vs repo-disjoint holdout `<tool_args>` BPB)
            seen_train_bpb, seen_bytes = eval_static_val_bpb(
                model, ctok, toks, cats_mmap, offs, seen_train_probe, device, rank, world, use_ddp,
                seq_len=T_final, fixed_N_loc=0, max_wins=eval_mw,
            )
        mem_gap_bpb = val_b_bpb - seen_train_bpb
        post_s = time.perf_counter() - t_post0

        if rank == 0:
            try:
                sd_out = {
                    k: v.detach().to(device="cpu", dtype=torch.float32).contiguous()
                    for k, v in model.state_dict().items()
                }
                torch.save(sd_out, os.path.join(args.out, "model.pt"))
                ctok.save(tok_saved_path)
                cfg_payload = {
                    "arch": "inkling_2_mini",
                    "model": dict(model.c),
                    "tokenizer_type": "copy_tiktok",
                }
                with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(cfg_payload, f, indent=2)
                summary = {
                    "steps": int(step),
                    "total_tokens": int(tot_tokens_seen),
                    "total_wall_s": round(time.perf_counter() - t_wall0, 2),
                    "post_loop_s": round(post_s, 2),
                    "chosen_ckpt": chosen_ckpt,
                    "split_a_scores": cand_scores,
                    "split_a_bytes": int(val_a_bytes),
                    "best_tau": round(best_tau, 4),
                    "calibration": cal_info,
                    "val_split_b_bpb": round(val_b_bpb, 6),
                    "split_b_bytes": int(val_b_bytes),
                    "seen_train_bpb": round(seen_train_bpb, 6),
                    "seen_train_bytes": int(seen_bytes),
                    "mem_gap_bpb": round(mem_gap_bpb, 6),
                    "bin_counts_core_t0_t1": [int(x) for x in final_bin_counts],
                    "extra_mode": extra_mode,
                    "preflight": preflight_info,
                    "head_bias": hb_stats,
                }
                with open(os.path.join(args.out, "train_summary.json"), "w", encoding="utf-8") as f:
                    json.dump(summary, f, indent=2)
                print(
                    f"[post-loop] ckpt={chosen_ckpt} scores={cand_scores} cal={cal_info} "
                    f"val_splitB_bpb={val_b_bpb:.5f} post_s={post_s:.1f}s",
                    flush=True,
                )
                print(
                    f"[mem-gap] seen_train_bpb={seen_train_bpb:.5f} val_holdout_bpb={val_b_bpb:.5f} "
                    f"mem_gap_bpb={mem_gap_bpb:+.5f} (seen_bytes={seen_bytes}, val_bytes={val_b_bytes})",
                    flush=True,
                )
                save_bcast = [None]
            except Exception as sv_exc:
                traceback.print_exc()
                save_bcast = [repr(sv_exc)]
        else:
            save_bcast = [None]

        if use_ddp:
            dist.broadcast_object_list(save_bcast, src=0)
        if save_bcast[0] is not None:
            raise RuntimeError(f"Rank-0 checkpoint save failed: {save_bcast[0]}")
        if use_ddp:
            dist.barrier()
    finally:
        if loader is not None:
            try:
                loader.stop()
            except Exception:
                pass
        if extra_proc is not None:
            try:
                extra_proc.terminate()
            except Exception:
                pass
        if ex_log_f is not None:
            try:
                ex_log_f.close()
            except Exception:
                pass
        if rank == 0 and retok_tmp_dir and os.path.isdir(retok_tmp_dir):
            shutil.rmtree(retok_tmp_dir, ignore_errors=True)
        if use_ddp and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()



