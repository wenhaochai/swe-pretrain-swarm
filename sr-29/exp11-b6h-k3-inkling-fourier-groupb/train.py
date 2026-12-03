"""Group B `[B][2.4h]` Single `Wide-12Lx1536D` (`447+439+453` HoloDual + NoReset + BoundFull + Canon-D) Multi-Epoch Super-Trunk + Data v3 Trainer.

Pure-static causal LM (`test_time_adaptation = false`, zero cross-window or cross-session state) uniting:
  1. Single 1-pass `Wide-12L x 1536D` (`515.2M` total / `414.5M` non-emb) `DCT-FA3(near=64, freqs=32)` `Inkling2Mini` super-trunk
     (with `--num_members 2|3` heterogeneous support):
     - `12L x 1536D`, `I=4608`, `H=24, KV=4` (`GQA=6`), `NB=4` `(0,3,6,9)`, `ar_reset_boundary=False` (`NoReset`),
       `BoundFull(3,9)`, `HoloDual` (`4`-rate `<eos>`-isolated causal EMA + `4x(D,D)`, `40 = 5x8` square Muon mats = `0` pad),
       Pre-SwiGLU `Canon-D` (`unit_sconv`, `3x` Adam LR, `0` Muon mats), `8L BlexMixV (1,2,4,5,7,8,10,11)`, `SublayerScale(2.0, 0.5)`, `Smear`.
  2. Hopper SM90 fused kernel stack (`torch.inference_mode()`-hardened): `inkling_attn_fourier` DCT-FA3, `inkling_attnres_v2`
     fused BlockAttnRes+RMSNorm, `inkling_holo_ema` 4-rate causal EMA scan, `inkling_static_sconv` (`static_sconv` + `unit_sconv`),
     `FusedDenseBF16CE`, mixed FP32/BF16 `ShardedInklingMuonH` (`1/sqrt(D)` LR scaling + `2x` fast-gate Adam + `3x` Canon-D Adam).
  3. Group B Data v3 multi-epoch (`~4.4` primary epochs / `~18k` PolarExpress updates at `ga=1` in `8,460 s`): `CopyTikTok` `V=32,768`
     with `sys_macro` schema retention, DDP retokenization (with bit-exact `sessions.jsonl.gz` fallback if `tokens.bin` is absent),
     `ArgsOnly-LSE0` `logsumexp(b)==0`, `O(1)` prefix-sum `prop_exact` `<tool_args>` window sampling, concurrent `256`-shard 13-sub
     `UST+DSIR` `extra_stream.py` (`[0.10 -> 0.75]`), `wsd_decay_start=0.22` (`78%` linear decay).
  4. 6-way Split-A `{raw_final, plain_swa, sph_swa, sph_blend50, sph_pema, half_pema}` tournament (`1e-4` margin) + `DualSurface` fold,
     followed by 2-fold session-disjoint OOS Split-B `2D_LP (alpha, beta)` (`alpha*(W@h) + beta*b_prior`) calibration.
"""
import os as _early_os
import sys as _early_sys

_RANK_TAG = _early_os.environ.get(
    "LOCAL_RANK", _early_os.environ.get("RANK", str(_early_os.getpid()))
)
_JOB_UID = _early_os.environ.get("SLURM_JOB_ID", str(_early_os.getppid()))
_JIT_BASE = f"/tmp/nanotb_jit_{_JOB_UID}_r{_RANK_TAG}"
for _jit_sub in ("tmp", "inductor", "triton", "torch_ext"):
    _early_os.makedirs(f"{_JIT_BASE}/{_jit_sub}", mode=0o755, exist_ok=True)
_early_os.environ["TMPDIR"] = f"{_JIT_BASE}/tmp"
_early_os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_JIT_BASE}/inductor"
_early_os.environ["TRITON_CACHE_DIR"] = f"{_JIT_BASE}/triton"
_early_os.environ["TORCH_EXTENSIONS_DIR"] = f"{_JIT_BASE}/torch_ext"
_early_os.environ["_NANOTB_PER_RANK_JIT"] = "1"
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
tempfile.tempdir = f"{_JIT_BASE}/tmp"
import threading
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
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
    has_bin = os.path.isfile(os.path.join(d, "tokens.bin")) and (
        os.path.isfile(os.path.join(d, "offsets.npy"))
        or os.path.isfile(os.path.join(d, "offsets.bin"))
    )
    has_jsonl = (
        os.path.isfile(os.path.join(d, "sessions.jsonl.gz"))
        or os.path.isfile(os.path.join(d, "sessions.jsonl"))
    )
    return bool(has_bin or has_jsonl)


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
        raise FileNotFoundError(f"Could not locate train/tokens.bin or train/sessions.jsonl(.gz) under {data_arg!r}")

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


def load_source_tokens_ddp(
    train_dir: str,
    src_tok_path: str,
    rank: int,
    world: int,
    use_ddp: bool,
    max_docs: int = 0,
):
    """Load `(toks, offs, tmp_dir)` from `tokens.bin` when present, or build a bit-exact DDP fallback from `sessions.jsonl(.gz)`."""
    bin_p = os.path.join(train_dir, "tokens.bin")
    npy_p = os.path.join(train_dir, "offsets.npy")
    obin_p = os.path.join(train_dir, "offsets.bin")
    if os.path.isfile(bin_p) and (os.path.isfile(npy_p) or os.path.isfile(obin_p)):
        toks, offs = load_source_tokens(train_dir)
        return toks, offs, None

    gz_p = os.path.join(train_dir, "sessions.jsonl.gz")
    raw_p = os.path.join(train_dir, "sessions.jsonl")
    sess_p = gz_p if os.path.isfile(gz_p) else raw_p
    if not os.path.isfile(sess_p):
        raise FileNotFoundError(f"Neither tokens.bin nor sessions.jsonl(.gz) found in {train_dir!r}")

    fb_box = [tempfile.mkdtemp(prefix=f"src_toks_j{_JOB_UID}_") if rank == 0 else None]
    if use_ddp:
        dist.broadcast_object_list(fb_box, src=0)
    fb_dir = fb_box[0]

    from tokenizers import Tokenizer as _HFTokenizer

    hf_tok = _HFTokenizer.from_file(src_tok_path)
    eos_src = hf_tok.token_to_id("<|end_of_text|>")
    if eos_src is None:
        eos_src = 128001

    sh_tok_p = os.path.join(fb_dir, f"sh_{rank}.tok.bin")
    sh_meta_p = os.path.join(fb_dir, f"sh_{rank}.meta.npy")
    doc_ids_loc = []
    doc_lens_loc = []
    batch_ids = []
    batch_texts = []

    def _flush_batch(fout_b):
        if not batch_texts:
            return
        encs = hf_tok.encode_batch(batch_texts, add_special_tokens=False)
        for d_idx, enc_obj in zip(batch_ids, encs):
            arr = np.empty(len(enc_obj.ids) + 1, dtype=np.uint32)
            if len(enc_obj.ids) > 0:
                arr[:-1] = np.asarray(enc_obj.ids, dtype=np.uint32)
            arr[-1] = np.uint32(eos_src)
            fout_b.write(arr.tobytes())
            doc_ids_loc.append(int(d_idx))
            doc_lens_loc.append(int(arr.size))
        batch_ids.clear()
        batch_texts.clear()

    open_fn = (lambda p: gzip.open(p, "rt", encoding="utf-8", errors="replace")) if sess_p.endswith(".gz") else (
        lambda p: open(p, "r", encoding="utf-8", errors="replace")
    )
    with open(sh_tok_p, "wb") as fout_b, open_fn(sess_p) as fin_s:
        for line_idx, line in enumerate(fin_s):
            if int(max_docs) > 0 and line_idx >= int(max_docs):
                break
            if (line_idx % world) != rank:
                continue
            line_s = line.strip()
            if not line_s:
                continue
            obj = json.loads(line_s)
            txt = obj.get("text", "")
            batch_ids.append(line_idx)
            batch_texts.append(txt)
            if len(batch_texts) >= 256:
                _flush_batch(fout_b)
        _flush_batch(fout_b)

    meta_arr = np.zeros((len(doc_ids_loc), 2), dtype=np.int64)
    if doc_ids_loc:
        meta_arr[:, 0] = np.asarray(doc_ids_loc, dtype=np.int64)
        meta_arr[:, 1] = np.asarray(doc_lens_loc, dtype=np.int64)
    np.save(sh_meta_p, meta_arr)
    if use_ddp:
        dist.barrier()

    err_box = [None]
    if rank == 0:
        try:
            metas = []
            shard_mm = []
            for r in range(world):
                m_r = np.load(os.path.join(fb_dir, f"sh_{r}.meta.npy"))
                metas.append(m_r)
                tot_r = int(m_r[:, 1].sum()) if len(m_r) > 0 else 0
                mm_r = (
                    np.memmap(os.path.join(fb_dir, f"sh_{r}.tok.bin"), dtype=np.uint32, mode="r", shape=(tot_r,))
                    if tot_r > 0
                    else np.zeros((0,), dtype=np.uint32)
                )
                shard_mm.append(mm_r)

            n_docs = sum(len(m_r) for m_r in metas)
            tot_toks = sum(int(m_r[:, 1].sum()) for m_r in metas if len(m_r) > 0)
            out_bin_p = os.path.join(fb_dir, "tokens.bin")
            out_npy_p = os.path.join(fb_dir, "offsets.npy")
            out_mm = np.memmap(out_bin_p, dtype=np.uint32, mode="w+", shape=(max(1, tot_toks),))
            offs_out = np.zeros((n_docs, 2), dtype=np.int64)

            rec_list = []
            for r, m_r in enumerate(metas):
                pos_r = 0
                for k in range(len(m_r)):
                    d_i = int(m_r[k, 0])
                    l_i = int(m_r[k, 1])
                    rec_list.append((d_i, r, pos_r, l_i))
                    pos_r += l_i
            rec_list.sort(key=lambda t: t[0])

            cur_o = 0
            for out_idx, (_, r, pos_r, l_i) in enumerate(rec_list):
                if l_i > 0:
                    out_mm[cur_o:cur_o + l_i] = shard_mm[r][pos_r:pos_r + l_i]
                offs_out[out_idx, 0] = cur_o
                offs_out[out_idx, 1] = cur_o + l_i
                cur_o += l_i
            out_mm.flush()
            del out_mm, shard_mm
            np.save(out_npy_p, offs_out)
            for r in range(world):
                for p_rm in (os.path.join(fb_dir, f"sh_{r}.tok.bin"), os.path.join(fb_dir, f"sh_{r}.meta.npy")):
                    try:
                        os.remove(p_rm)
                    except OSError:
                        pass
            print(f"[source-fallback] encoded {n_docs} sessions ({tot_toks:,} src tokens) from {os.path.basename(sess_p)}", flush=True)
        except Exception as fb_exc:
            traceback.print_exc()
            err_box = [repr(fb_exc)]
    if use_ddp:
        dist.broadcast_object_list(err_box, src=0)
    if err_box[0] is not None:
        raise RuntimeError(f"sessions.jsonl fallback failed: {err_box[0]}")
    toks, offs = load_source_tokens(fb_dir)
    return toks, offs, fb_dir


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
            i1 = txt.find(s_close, b0, b0 + 98304)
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
                    for _ in range(5):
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
            if not any("<think>" in t for t in sub_texts):
                continue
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
    # Retain a small capped representation of discovered system bodies so BPE still learns tool-schema JSON merges
    # for unseen system prompts without letting repeated headers dominate merge ranks.
    sys_rep = min(6, max(2, len(sample_texts) // 300))
    for b_sys in bodies:
        b_clean = b_sys
        for st in specials:
            if st in b_clean:
                b_clean = b_clean.replace(st, "\n")
        for _ in range(sys_rep):
            for j in range(0, min(len(b_clean), 8192), 4096):
                chunks.append(b_clean[j:j + 4096])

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
            self.repo_keys = repo_keys
            self.resolved = resolved

        def sample_mask(self, epoch: int, res0_keep_override: float | None = None) -> np.ndarray:
            erng = np.random.default_rng((seed + 909, int(epoch)))
            keep = self.base_elig.copy()
            r0_k = float(res0_keep) if res0_keep_override is None else float(res0_keep_override)
            if has_res:
                if r0_k <= 0.0:
                    if np.any(keep & (resolved == 1)):
                        keep &= (resolved == 1)
                elif r0_k < 1.0:
                    r0_idx = np.flatnonzero(keep & (resolved == 0))
                    drop_r0 = erng.random(len(r0_idx)) >= r0_k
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


def build_arg_block_cumsum(cats: np.ndarray, block: int = 256) -> np.ndarray:
    """Precompute `O(1)` block-256 `<tool_args>` (`cat in {6, 7, 9}`) prefix sums (`<0.5 s` on 1.5B tokens)."""
    n_tot = int(len(cats))
    n_blk = (n_tot + block - 1) // block
    blk_counts = np.zeros(n_blk + 1, dtype=np.int64)
    chunk_toks = 16 * 1024 * 1024
    b_cur = 0
    for s in range(0, n_tot, chunk_toks):
        e = min(n_tot, s + chunk_toks)
        sub = np.asarray(cats[s:e], dtype=np.uint8)
        m = ((sub == 6) | (sub == 7) | (sub == 9)).astype(np.int32)
        rem = len(m) % block
        if rem > 0:
            m = np.pad(m, (0, block - rem))
        nb = len(m) // block
        blk_counts[1 + b_cur:1 + b_cur + nb] = m.reshape(nb, block).sum(axis=1)
        b_cur += nb
    return np.cumsum(blk_counts, dtype=np.int64)


def _splitmix64_u01(x: int) -> float:
    z = (int(x) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
    return float(z >> 11) * (1.0 / float(1 << 53))


def pack_epoch_bins(
    offs: np.ndarray,
    T: int,
    world: int,
    resampler,
    shs: np.ndarray,
    ctx_warmup: int = 2048,
    one_win_per_sess: bool = True,
    arg_blk_cs: np.ndarray | None = None,
    argdense_k: int = 3,
    win_sample_mode: str = "prop_exact",
    win_prop_alpha: float = 0.15,
    res0_keep_override: float | None = None,
    epoch: int = 0,
    seed: int = 42,
):
    """Fast bucketed decreasing bin packer with `one_win_per_sess` + exact proportional `<tool_args>` window sampling."""
    rng = np.random.default_rng((seed + 1337, int(T), int(epoch)))
    keep = resampler.sample_mask(epoch, res0_keep_override=res0_keep_override)
    active_docs = np.flatnonzero(keep)
    if len(active_docs) == 0:
        active_docs = np.arange(len(offs), dtype=np.int64)

    cw = min(max(0, int(ctx_warmup)), T // 4)
    stride = max(64, T - cw)
    k_try = max(1, int(argdense_k))
    w_mode = str(win_sample_mode or "prop_exact").lower()
    w_alpha = max(0.0, float(win_prop_alpha))
    n_cs = (len(arg_blk_cs) - 1) if arg_blk_cs is not None else 0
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
            max_st = L - T
            if one_win_per_sess and max_st > 0:
                if epoch > 0 and max_st >= 4:
                    ep_jit = 1 + int(((int(shs[d_i]) ^ (int(epoch) * 104729)) & 0x7FFFFFFF) % max(1, min(stride - 1, max_st)))
                else:
                    ep_jit = stride
                starts = [0]
                for s_pos in range(ep_jit, max_st, stride):
                    if s_pos > starts[-1]:
                        starts.append(s_pos)
                if max_st > starts[-1]:
                    starts.append(max_st)
                n_s = len(starts)
                base_idx = int((int(shs[d_i]) + epoch * 104729) % n_s)
                if arg_blk_cs is not None and w_mode == "prop_exact" and n_s > 1:
                    scs = []
                    for st_k in starts:
                        chi_k = min(L, st_k + T)
                        clo_k = max(0, chi_k - T)
                        b0 = min(n_cs, (lo + clo_k) >> 8)
                        b1 = min(n_cs, (lo + chi_k + 255) >> 8)
                        scs.append(max(0, int(arg_blk_cs[b1] - arg_blk_cs[b0])))
                    mean_sc = sum(scs) / float(n_s)
                    fl_w = w_alpha * max(1.0, mean_sc)
                    ws = [float(sc_k) + fl_w for sc_k in scs]
                    tot_w = sum(ws)
                    u01 = _splitmix64_u01(
                        (int(seed) * 0xD1B54A32D192ED03)
                        ^ int(shs[d_i])
                        ^ (int(epoch) * 0x9E3779B97F4A7C15)
                        ^ (int(d_i) * 0x94D049BB133111EB)
                    )
                    tgt_w = u01 * tot_w
                    acc_w = 0.0
                    st = starts[-1]
                    for st_k, w_k in zip(starts, ws):
                        acc_w += w_k
                        if tgt_w <= acc_w:
                            st = st_k
                            break
                elif arg_blk_cs is not None and k_try > 1:
                    best_st = starts[base_idx]
                    best_sc = -1
                    for j_k in range(min(n_s, k_try)):
                        idx_k = base_idx if j_k == 0 else int(rng.integers(0, n_s))
                        st_k = starts[idx_k]
                        chi_k = min(L, st_k + T)
                        clo_k = max(0, chi_k - T)
                        b0 = min(n_cs, (lo + clo_k) >> 8)
                        b1 = min(n_cs, (lo + chi_k + 255) >> 8)
                        sc_k = int(arg_blk_cs[b1] - arg_blk_cs[b0])
                        if sc_k > best_sc:
                            best_sc = sc_k
                            best_st = st_k
                    st = best_st
                else:
                    st = starts[base_idx]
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
    canon_lut: np.ndarray | None = None,
):
    """Assemble one packed sequence of length `T` with exact `eos_id` boundary isolation & continuation `cat=7->6` retag."""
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
        w_ids = np.asarray(toks[a:b], dtype=np.int64)
        w_cats = np.asarray(cats[a:b], dtype=np.uint8)
        if int(c_lo) > 0 and canon_lut is not None:
            w_cats = ES._retag_continuation_c7_to_c6_1d(w_ids, w_cats, canon_lut)
        ids_1d[pos:pos + n] = w_ids
        cats_1d[pos:pos + n] = w_cats
        if n > ls:
            elig_1d[pos + ls:pos + n] = True
        pos += n
        if pos < T and int(ids_1d[pos - 1]) != eos_id:
            ids_1d[pos] = eos_id
            cats_1d[pos] = 0
            elig_1d[pos] = False
            pos += 1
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
    extra_start_frac: float = 0.12,
    extra_end_frac: float = 0.75,
    proj_prim_epochs: float = 2.5,
    e_lo: float = 0.95,
    e_hi: float = 2.10,
) -> tuple[float, float]:
    """Projected-epoch-gated `(p_t0, p_t1)` schedule for 13-subset UST+DSIR `/data/train/extra/`:
    1. Scales peak `extra/` share by `clip((proj_prim_epochs - e_lo) / (e_hi - e_lo), 0, 1)` so `<0.95`-epoch runs
       never leave primary `/data/train` repos unseen (`nanotb/386`), while `>=2.1`-epoch (`2.4h` / `sub10`) runs
       engage the full `34%` `extra/` anti-memorization mix (`#92f7a78`).
    2. Ramps `[extra_start_frac, +0.08)` -> plateau `[..., 0.52)` -> cosine decay to `(0.0, 0.0)` at `extra_end_frac = 0.75`,
       guaranteeing pure `/data/train` calibration before `[0.78, 1.00]` linear WSD cooldown + `Sphere-SWA`/`PEMA`."""
    m = str(extra_mode or "none").lower()
    if m == "none":
        return 0.0, 0.0
    tf = max(0.0, min(1.0, float(t_frac)))
    es = max(0.0, min(0.95, float(extra_start_frac)))
    ee = max(es + 0.02, min(1.0, float(extra_end_frac)))
    if tf < es or tf >= ee:
        return 0.0, 0.0

    ep_gate = min(1.0, max(0.0, (float(proj_prim_epochs) - float(e_lo)) / max(1e-6, float(e_hi) - float(e_lo))))
    if ep_gate <= 0.0:
        return 0.0, 0.0

    if m == "auto_groupb":
        hi_ramp = min(1.0, max(0.0, (float(proj_prim_epochs) - float(e_hi)) / 3.40))
        pk0 = 0.14 + 0.07 * hi_ramp
        pk1 = 0.20 + 0.11 * hi_ramp
    elif m == "auto_sub10":
        pk0, pk1 = 0.20, 0.24
    elif m in ("auto_full60m", "auto"):
        pk0, pk1 = 0.14, 0.16
    elif m == "auto_t0_full60m":
        pk0, pk1 = 0.25, 0.0
    else:
        return 0.0, 0.0

    ramp_top = min(ee, es + (0.08 if es > 0.0 else 0.0))
    plat_end = min(ee, max(ramp_top, 0.52))
    if tf < ramp_top:
        mult = (tf - es) / max(1e-6, ramp_top - es)
    elif tf <= plat_end:
        mult = 1.0
    else:
        mult = 0.5 * (1.0 + math.cos(math.pi * (tf - plat_end) / max(1e-6, ee - plat_end)))
    g = ep_gate * mult
    return pk0 * g, pk1 * g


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
        canon_lut: np.ndarray | None = None,
        pin_memory: bool = False,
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
        self.epoch_cache = epoch_cache
        self.pack_fn = pack_fn
        self.extra_pool = extra_pool
        self.p_t0 = float(p_t0)
        self.p_t1 = float(p_t1)
        self.canon_lut = canon_lut
        self.ex_t0_cnt = 0
        self.ex_t1_cnt = 0
        self.core_cnt = 0
        self._extra_rng = np.random.default_rng((int(seed) + 777, int(rank), int(T)))

        self._cur_ep = -1
        self.bins = None
        self.rank_bins = None
        self.n_ep_steps = 1
        self._load_epoch(int(start_ep))
        self.ep_step = min(self.n_ep_steps - 1, max(0, int(round(float(start_frac) * self.n_ep_steps))))
        self._core_cursor = min(max(0, len(self.rank_bins) - 1), int(round(float(start_frac) * len(self.rank_bins))))
        self._init_ep = int(start_ep)
        self._init_core_cursor = int(self._core_cursor)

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
        rb = self.bins[self.rank::self.world]
        self.rank_bins = rb if len(rb) > 0 else self.bins
        self._cur_ep = ep
        self.n_ep_steps = max(1, len(self.bins) // self.B)

    def cursor_state(self, micro_batches_consumed: int) -> tuple[int, float]:
        ep = self._init_ep
        c_pos = self._init_core_cursor
        # Use exact `self.core_cnt` (primary bins actually consumed, never advancing on `extra/` bins)
        rem_bins = max(0, int(self.core_cnt))
        while rem_bins > 0:
            key = (self.T, ep)
            if key not in self.epoch_cache:
                self.epoch_cache[key] = self.pack_fn(self.T, ep)
            rb = self.epoch_cache[key][self.rank::self.world]
            n_rb = max(1, len(rb) if len(rb) > 0 else len(self.epoch_cache[key]))
            avail = max(1, n_rb - c_pos)
            if rem_bins < avail:
                c_pos += rem_bins
                return ep, c_pos / float(n_rb)
            rem_bins -= avail
            ep += 1
            c_pos = 0
        key = (self.T, ep)
        if key not in self.epoch_cache:
            self.epoch_cache[key] = self.pack_fn(self.T, ep)
        rb = self.epoch_cache[key][self.rank::self.world]
        n_rb = max(1, len(rb) if len(rb) > 0 else len(self.epoch_cache[key]))
        return ep, c_pos / float(n_rb)

    def _run(self):
        ep = self._cur_ep
        c_cursor = self._core_cursor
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
                epool = self.extra_pool
                pt0 = float(self.p_t0)
                pt1 = float(self.p_t1)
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
                        cats_1d = np.minimum(cats_1d, 9) + np.uint8(10)
                        if tier_used == "t0":
                            self.ex_t0_cnt += 1
                        else:
                            self.ex_t1_cnt += 1
                    else:
                        if c_cursor >= len(self.rank_bins):
                            ep += 1
                            self._load_epoch(ep)
                            c_cursor = 0
                        ids_1d, cats_1d, elig_1d = assemble_bin_1d(
                            self.toks, self.cats, self.offs, self.rank_bins[c_cursor], T, self.eos_id,
                            canon_lut=self.canon_lut,
                        )
                        c_cursor += 1
                        self.core_cnt += 1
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

                item = (slot_idx, cu_len, int(mx))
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
        slot_idx, cu_len, mx = item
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
    b_f = head_bias.to(device=h_2d.device, dtype=torch.float32).reshape(1, -1) if head_bias is not None else None
    for i in range(0, N, chunk):
        j = min(N, i + chunk)
        wc = w_f[i:j]
        logits = F.linear(h_2d[i:j], w_dt).float()
        if b_f is not None:
            logits = logits + b_f
        lse = torch.logsumexp(logits, dim=-1)
        tc = tgt[i:j].clamp(0, V - 1)
        picked = logits.gather(1, tc.unsqueeze(1)).squeeze(1)
        nll_t = lse - picked
        if conj_tgt is not None and beta_conj > 0.0:
            ct_c = conj_tgt[i:j]
            has_c = (ct_c >= 0) & (ct_c < V) & (ct_c != tc)
            ct_safe = ct_c.clamp(0, V - 1)
            nll_c = lse - logits.gather(1, ct_safe.unsqueeze(1)).squeeze(1)
            nll_eff = torch.where(has_c, (1.0 - beta_conj) * nll_t + beta_conj * nll_c, nll_t)
        else:
            nll_eff = nll_t
        if z_loss > 0.0:
            nll_eff = nll_eff + float(z_loss) * (lse * lse)
        loss = loss + (nll_eff * wc).sum()
        if a_mask is not None:
            ac = (a_mask[i:j] > 0.0).float()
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
    w_eval_override: torch.Tensor | None = None,
):
    """Constant-`fixed_N_loc` window-sharded `<tool_args>` BPB evaluator with FP32 TensorCore `torch.mm` logits."""
    was_training = model.training
    if was_training:
        model.eval()
    try:
        pb_lens = ctok.pb_lens
        eos_id = int(ctok.eos_id)
        T_win = int(seq_len)
        stride = max(64, T_win // 2)
        N_pad = max(T_win, int(fixed_N_loc))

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

        hsr = getattr(model, "head_surface_rows", None)
        if w_eval_override is not None:
            w_vocab = w_eval_override
        elif hsr is not None:
            w_vocab = LEX.compose_vocab(model.lm_head.weight, hsr)
        else:
            w_vocab = model.lm_head.weight
        use_tc_fp32 = (device.type == "cuda")
        h_dt = torch.bfloat16 if use_tc_fp32 else torch.float32
        w_eval = w_vocab.to(device=device, dtype=h_dt).contiguous()
        w_eval_t = w_eval.t()
        b_eval = (
            model.lm_head.bias.detach().to(device=device, dtype=torch.float32).reshape(1, -1)
            if model.lm_head.bias is not None
            else None
        )
        logits_buf = (
            torch.empty((1024, w_eval.shape[0]), device=device, dtype=torch.float32)
            if use_tc_fp32
            else None
        )
        inv_taus = [1.0 / max(1e-4, t) for t in tau_list]

        my_wins = windows[rank::world]
        if int(max_wins) > 0:
            my_wins = my_wins[:int(max_wins)]
        ids_buf = np.full(N_pad, eos_id, dtype=np.int64)
        for w_lo, w_hi, sc_s in my_wins:
            Lw = w_hi - w_lo
            if Lw < 2 or sc_s >= Lw:
                continue
            c_sl = cats[w_lo:w_hi]
            arg_mask = (c_sl[sc_s:Lw] == 6) | (c_sl[sc_s:Lw] == 7) | (c_sl[sc_s:Lw] == 9)
            if not np.any(arg_mask):
                continue

            ids_buf.fill(eos_id)
            ids_buf[:Lw] = toks[w_lo:w_hi]
            cu_win, _, _, _ = M.doc_boundaries_and_pos_np(ids_buf[:Lw].reshape(1, Lw), eos_id=eos_id)
            if N_pad > Lw:
                tail_cu = np.arange(Lw + 1, N_pad + 1, dtype=np.int32)
                cu_np = np.concatenate([cu_win, tail_cu])
            else:
                cu_np = cu_win

            ids_t = torch.from_numpy(ids_buf.copy()).to(device=device, dtype=torch.long)
            cu_t = torch.from_numpy(cu_np).to(device=device, dtype=torch.int32)
            h = model.hidden(ids_t, cu_t, Lw)

            rel_pos = np.flatnonzero(arg_mask) + (sc_s - 1)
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
                if b_eval is not None:
                    logits = logits + b_eval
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
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def collect_split_b_member_logits(
    model: M.Inkling2Mini,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    val_docs_b: np.ndarray,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    seq_len: int = 32768,
    fixed_N_loc: int = 0,
    max_wins: int = 0,
    max_local_args: int = 8192,
):
    """Evaluate a folded member once on Split-B (`val_docs_b`) and cache its local `<tool_args>` BF16 logits in CPU RAM."""
    was_training = model.training
    model.eval()
    try:
        V = int(model.lm_head.weight.shape[0])
        if len(val_docs_b) == 0:
            return (
                torch.empty((0, V), dtype=torch.bfloat16),
                torch.empty((0,), dtype=torch.long),
                torch.empty((0,), dtype=torch.int32),
                torch.empty((0,), dtype=torch.uint8),
                99.0,
                0,
            )
        S = max(1, int(seq_len) // 2)
        N_pad = max(int(seq_len), int(fixed_N_loc))
        eos_id = int(ctok.eos_id)
        pb_lens = np.array([len(b) for b in ctok.pb], dtype=np.int32)

        # Tag each window with session parity `doc_ord % 2` (`0` or `1`) for session-disjoint 2-fold OOS calibration
        windows = []
        for doc_ord, d in enumerate(val_docs_b):
            fold_id = int(doc_ord & 1)
            lo_d, hi_d = int(offs[int(d), 0]), int(offs[int(d), 1])
            L_d = hi_d - lo_d
            if L_d < 2:
                continue
            pos = 0
            w_idx = 0
            while pos < L_d:
                w_end = min(L_d, pos + seq_len)
                sc_s = 1 if w_idx == 0 else (seq_len - S)
                if w_end - pos > sc_s:
                    windows.append((lo_d + pos, lo_d + w_end, sc_s, fold_id))
                if w_end >= L_d:
                    break
                pos += S
                w_idx += 1

        hsr = getattr(model, "head_surface_rows", None)
        w_vocab = LEX.compose_vocab(model.lm_head.weight, hsr) if hsr is not None else model.lm_head.weight
        use_tc_fp32 = (device.type == "cuda")
        h_dt = torch.bfloat16 if use_tc_fp32 else torch.float32
        w_eval = w_vocab.to(device=device, dtype=h_dt).contiguous()
        w_eval_t = w_eval.t()
        b_eval = (
            model.lm_head.bias.detach().to(device=device, dtype=torch.float32).reshape(1, -1)
            if model.lm_head.bias is not None
            else None
        )
        logits_buf = torch.empty((1024, V), device=device, dtype=torch.float32) if use_tc_fp32 else None

        my_wins = windows[rank::world]
        if int(max_wins) > 0:
            my_wins = my_wins[:int(max_wins)]
        ids_buf = np.full(N_pad, eos_id, dtype=np.int64)

        z_chunks, tgt_chunks, byte_chunks, fold_chunks = [], [], [], []
        tot_kept = 0
        nll_sum = torch.zeros(1, dtype=torch.float64, device=device)
        byte_sum = torch.zeros(1, dtype=torch.float64, device=device)

        for w_lo, w_hi, sc_s, fold_id in my_wins:
            Lw = w_hi - w_lo
            if Lw < 2 or sc_s >= Lw:
                continue
            c_sl = cats[w_lo:w_hi]
            arg_mask = (c_sl[sc_s:Lw] == 6) | (c_sl[sc_s:Lw] == 7) | (c_sl[sc_s:Lw] == 9)
            if not np.any(arg_mask):
                continue

            ids_buf.fill(eos_id)
            ids_buf[:Lw] = toks[w_lo:w_hi]
            cu_win, _, _, _ = M.doc_boundaries_and_pos_np(ids_buf[:Lw].reshape(1, Lw), eos_id=eos_id)
            if N_pad > Lw:
                cu_np = np.concatenate([cu_win, np.arange(Lw + 1, N_pad + 1, dtype=np.int32)])
            else:
                cu_np = cu_win

            ids_t = torch.from_numpy(ids_buf.copy()).to(device=device, dtype=torch.long)
            cu_t = torch.from_numpy(cu_np).to(device=device, dtype=torch.int32)
            h = model.hidden(ids_t, cu_t, Lw)

            rel_pos = np.flatnonzero(arg_mask) + (sc_s - 1)
            tgt_np = ids_buf[rel_pos + 1]
            t_bytes = pb_lens[tgt_np]
            b_cnt = int(t_bytes.sum())
            if b_cnt <= 0:
                continue

            pos_t = torch.from_numpy(rel_pos).to(device=device, dtype=torch.long)
            tgt_t = torch.from_numpy(tgt_np).to(device=device, dtype=torch.long)
            h_sel = h.index_select(0, pos_t)

            for c0 in range(0, h_sel.shape[0], 1024):
                c1 = min(h_sel.shape[0], c0 + 1024)
                m_c = c1 - c0
                if use_tc_fp32 and h_sel.dtype == torch.bfloat16:
                    lg = logits_buf[:m_c]
                    torch.mm(h_sel[c0:c1], w_eval_t, out=lg, out_dtype=torch.float32)
                else:
                    lg = F.linear(h_sel[c0:c1], w_eval).float()
                if b_eval is not None:
                    lg = lg + b_eval
                tc = tgt_t[c0:c1]
                lse = torch.logsumexp(lg, dim=-1)
                picked = lg.gather(1, tc.unsqueeze(1)).squeeze(1)
                nll_sum[0] += (lse - picked).double().sum()

                rem_cap = max(0, int(max_local_args) - tot_kept)
                if rem_cap > 0:
                    take = min(m_c, rem_cap)
                    z_chunks.append(lg[:take].to(dtype=torch.bfloat16).cpu())
                    tgt_chunks.append(torch.from_numpy(tgt_np[c0:c0 + take]).to(dtype=torch.long))
                    byte_chunks.append(torch.from_numpy(t_bytes[c0:c0 + take]).to(dtype=torch.int32))
                    fold_chunks.append(torch.full((take,), fold_id, dtype=torch.uint8))
                    tot_kept += take
            byte_sum[0] += float(b_cnt)

        if use_ddp:
            dist.all_reduce(nll_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(byte_sum, op=dist.ReduceOp.SUM)
        tot_b = float(byte_sum[0].item())
        base_bpb = float(nll_sum[0].item() / (tot_b * _LN2)) if tot_b > 0.0 else 99.0

        if len(z_chunks) > 0:
            z_cpu = torch.cat(z_chunks, dim=0).contiguous()
            t_cpu = torch.cat(tgt_chunks, dim=0).contiguous()
            b_cpu = torch.cat(byte_chunks, dim=0).contiguous()
            f_cpu = torch.cat(fold_chunks, dim=0).contiguous()
        else:
            z_cpu = torch.empty((0, V), dtype=torch.bfloat16)
            t_cpu = torch.empty((0,), dtype=torch.long)
            b_cpu = torch.empty((0,), dtype=torch.int32)
            f_cpu = torch.empty((0,), dtype=torch.uint8)
        return z_cpu, t_cpu, b_cpu, f_cpu, base_bpb, int(round(tot_b))
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def calibrate_ensemble_split_b(
    member_z_list: list[torch.Tensor],
    tgt_cpu: torch.Tensor,
    bytes_cpu: torch.Tensor,
    fold_cpu: torch.Tensor,
    init_weights: list[float],
    device: torch.device,
    rank: int,
    use_ddp: bool,
):
    """2-Stage session-disjoint 2-fold OOS Split-B calibration of `(weights, inv_temps, beta_geo)`.

    Stage 1 optimizes `(weights, inv_temps)` under linear probability mixture using cached per-target log-probs
    (`O(N_args)` scalar `logaddexp`), accepting changes strictly when both session folds improve OOS.
    Stage 2 evaluates the exact `[N_args, V]` Hybrid Linear + PoE `(1 - beta_geo) * l_lin + beta_geo * l_geo`
    objective (`(logsumexp - picked) / ln 2`) across a 10-point `beta_geo` grid, accepting `beta_geo > 0`
    strictly when both session folds improve and combined Split-B BPB improves by >= 0.15 mBPB.
    """
    K = len(member_z_list)
    w_sum0 = max(1e-12, float(sum(init_weights)))
    w_base = [float(w) / w_sum0 for w in init_weights]
    inv_t_grid = [0.90, 0.93, 0.96, 0.98, 1.00, 1.02, 1.04, 1.07, 1.10, 1.14]
    G = len(inv_t_grid)
    idx_1 = inv_t_grid.index(1.00)

    N_loc = int(tgt_cpu.numel())
    fold_dev = fold_cpu.to(device=device)
    m_f0 = (fold_dev == 0)
    m_f1 = (fold_dev == 1)
    tgt_dev = tgt_cpu.to(device=device, dtype=torch.long)

    b_loc = bytes_cpu.to(device=device, dtype=torch.float64)
    b_stats = torch.stack([
        b_loc[m_f0].sum() if N_loc > 0 else torch.zeros((), dtype=torch.float64, device=device),
        b_loc[m_f1].sum() if N_loc > 0 else torch.zeros((), dtype=torch.float64, device=device),
    ])
    if use_ddp:
        dist.all_reduce(b_stats, op=dist.ReduceOp.SUM)
    b_f0 = float(b_stats[0].item())
    b_f1 = float(b_stats[1].item())
    b_tot = b_f0 + b_f1
    if b_tot < 16.0 or K == 0:
        return w_base, [1.0] * K, 0.0, {"status": "insufficient_bytes", "bytes": int(round(b_tot)), "cal_bpb": 0.0}

    # Precompute per-member target log-probabilities `lp_tgt[k, g, N_loc]` (FP64) across `inv_t_grid`
    lp_tgt = torch.empty((K, G, N_loc), dtype=torch.float64, device=device)
    for k in range(K):
        zk = member_z_list[k]
        for c0 in range(0, N_loc, 1024):
            c1 = min(N_loc, c0 + 1024)
            z_c = zk[c0:c1].to(device=device, dtype=torch.float32)
            t_c = tgt_dev[c0:c1].unsqueeze(1)
            pk_c = z_c.gather(1, t_c).squeeze(1)
            for gi, inv_t in enumerate(inv_t_grid):
                if abs(inv_t - 1.0) <= 1e-7:
                    lse_c = torch.logsumexp(z_c, dim=-1)
                    lp_tgt[k, gi, c0:c1] = (pk_c - lse_c).double()
                else:
                    sc_c = z_c * inv_t
                    lse_c = torch.logsumexp(sc_c, dim=-1)
                    lp_tgt[k, gi, c0:c1] = (pk_c * inv_t - lse_c).double()

    # Single-member fast path (`K == 1`)
    if K == 1:
        nll_g = torch.zeros((G, 2), dtype=torch.float64, device=device)
        if N_loc > 0:
            nlls = -lp_tgt[0]
            nll_g[:, 0] = nlls[:, m_f0].sum(dim=-1)
            nll_g[:, 1] = nlls[:, m_f1].sum(dim=-1)
        if use_ddp:
            dist.all_reduce(nll_g, op=dist.ReduceOp.SUM)
        tot_bpbs = [float((nll_g[gi, 0].item() + nll_g[gi, 1].item()) / (b_tot * _LN2)) for gi in range(G)]
        best_gi = int(np.argmin(tot_bpbs))
        chosen_inv_t = float(inv_t_grid[best_gi]) if (tot_bpbs[idx_1] - tot_bpbs[best_gi] >= 0.0001) else 1.0
        final_bpb = tot_bpbs[best_gi] if chosen_inv_t != 1.0 else tot_bpbs[idx_1]
        return [1.0], [chosen_inv_t], 0.0, {
            "status": "k1_temp_only",
            "uncal_bpb": round(tot_bpbs[idx_1], 6),
            "cal_bpb": round(final_bpb, 6),
            "bytes": int(round(b_tot)),
        }

    def _eval_lin_configs(cfg_list: list[tuple[list[float], list[int]]]):
        """Batch-evaluate candidate `(weights, inv_t_indices)` configs across all ranks in one `all_reduce`."""
        M_c = len(cfg_list)
        out_nll = torch.zeros((M_c, 2), dtype=torch.float64, device=device)
        if N_loc > 0:
            for ci, (ws, gis) in enumerate(cfg_list):
                acc = lp_tgt[0, gis[0]] + math.log(max(1e-12, ws[0]))
                for k in range(1, K):
                    acc = torch.logaddexp(acc, lp_tgt[k, gis[k]] + math.log(max(1e-12, ws[k])))
                nll_v = -acc
                out_nll[ci, 0] = nll_v[m_f0].sum()
                out_nll[ci, 1] = nll_v[m_f1].sum()
        if use_ddp:
            dist.all_reduce(out_nll, op=dist.ReduceOp.SUM)
        return out_nll.cpu().numpy()

    def _both_folds_ok(cand_row, ref_row, min_tot_m_bpb: float = 0.08) -> bool:
        if b_f0 > 8.0 and b_f1 > 8.0:
            if cand_row[0] > ref_row[0] + 1e-9 or cand_row[1] > ref_row[1] + 1e-9:
                return False
        gain_bpb = ((ref_row[0] + ref_row[1]) - (cand_row[0] + cand_row[1])) / (b_tot * _LN2)
        return gain_bpb >= (min_tot_m_bpb * 1e-3)

    # Stage 1a: Per-member temperature calibration around `[idx_1]*K`
    cur_gis = [idx_1] * K
    cur_ws = list(w_base)
    base_mat = _eval_lin_configs([(cur_ws, cur_gis)])
    uncal_bpb = float((base_mat[0, 0] + base_mat[0, 1]) / (b_tot * _LN2))
    cur_row = base_mat[0].copy()

    for k in range(K):
        cands = []
        for gi in range(G):
            g_try = list(cur_gis)
            g_try[k] = gi
            cands.append((cur_ws, g_try))
        mat_k = _eval_lin_configs(cands)
        best_gi = int(np.argmin(mat_k[:, 0] + mat_k[:, 1]))
        if _both_folds_ok(mat_k[best_gi], cur_row, min_tot_m_bpb=0.08):
            cur_gis[k] = best_gi
            cur_row = mat_k[best_gi].copy()

    # Stage 1b: Simplex weight grid (`min_w >= 0.12`, step `0.04` for K=3; step `0.02` for K=2)
    w_cands = [list(cur_ws)]
    if K == 3:
        grid_pts = [round(0.12 + 0.04 * i, 4) for i in range(20)]
        for w0 in grid_pts:
            for w1 in grid_pts:
                w2 = round(1.0 - w0 - w1, 4)
                if w2 >= 0.12 - 1e-9:
                    s_w = w0 + w1 + w2
                    w_cands.append([w0 / s_w, w1 / s_w, w2 / s_w])
    elif K == 2:
        for i in range(6, 45):
            w0 = round(0.02 * i, 4)
            w_cands.append([w0, round(1.0 - w0, 4)])
    else:
        for k in range(K):
            for delta in (-0.08, -0.04, 0.04, 0.08):
                wt = list(cur_ws)
                wt[k] = max(0.08, wt[k] + delta)
                sw = sum(wt)
                w_cands.append([x / sw for x in wt])

    mat_w = _eval_lin_configs([(wc, cur_gis) for wc in w_cands])
    best_wi = int(np.argmin(mat_w[:, 0] + mat_w[:, 1]))
    if _both_folds_ok(mat_w[best_wi], cur_row, min_tot_m_bpb=0.10):
        cur_ws = list(w_cands[best_wi])
        cur_row = mat_w[best_wi].copy()

    # Stage 1c: 1-pass joint `inv_t` polish at `cur_ws`
    for k in range(K):
        cands = []
        for gi in range(G):
            g_try = list(cur_gis)
            g_try[k] = gi
            cands.append((cur_ws, g_try))
        mat_k = _eval_lin_configs(cands)
        best_gi = int(np.argmin(mat_k[:, 0] + mat_k[:, 1]))
        if _both_folds_ok(mat_k[best_gi], cur_row, min_tot_m_bpb=0.05):
            cur_gis[k] = best_gi
            cur_row = mat_k[best_gi].copy()

    lin_bpb = float((cur_row[0] + cur_row[1]) / (b_tot * _LN2))
    chosen_inv_ts = [float(inv_t_grid[gi]) for gi in cur_gis]

    # Stage 2: Exact full-vocabulary `[N_loc, V]` Hybrid Linear + Product-of-Experts `beta_geo` search
    beta_grid = [0.00, 0.08, 0.15, 0.22, 0.30, 0.40, 0.50, 0.65, 0.80, 1.00]
    B_g = len(beta_grid)
    beta_nll = torch.zeros((B_g, 2), dtype=torch.float64, device=device)
    if N_loc > 0:
        V = int(member_z_list[0].shape[1])
        log_ws = [math.log(max(1e-12, w)) for w in cur_ws]
        for c0 in range(0, N_loc, 512):
            c1 = min(N_loc, c0 + 512)
            n_c = c1 - c0
            l_lin = torch.empty((n_c, V), device=device, dtype=torch.float32)
            l_geo = torch.empty((n_c, V), device=device, dtype=torch.float32)
            for k in range(K):
                z_c = member_z_list[k][c0:c1].to(device=device, dtype=torch.float32)
                if abs(chosen_inv_ts[k] - 1.0) > 1e-7:
                    z_c = z_c * chosen_inv_ts[k]
                lpk = F.log_softmax(z_c, dim=-1)
                if k == 0:
                    l_lin.copy_(lpk).add_(log_ws[0])
                    l_geo.copy_(lpk).mul_(cur_ws[0])
                else:
                    torch.logaddexp(l_lin, lpk + log_ws[k], out=l_lin)
                    l_geo.add_(lpk, alpha=cur_ws[k])
            g_norm = F.log_softmax(l_geo, dim=-1)
            t_c = tgt_dev[c0:c1].unsqueeze(1)
            f0_c = m_f0[c0:c1]
            f1_c = m_f1[c0:c1]
            for bi, beta in enumerate(beta_grid):
                if beta <= 1e-7:
                    fused = l_lin
                elif beta >= 1.0 - 1e-7:
                    fused = g_norm
                else:
                    fused = l_lin * (1.0 - beta) + g_norm * beta
                lse_b = torch.logsumexp(fused, dim=-1)
                pk_b = fused.gather(1, t_c).squeeze(1)
                nll_b = (lse_b - pk_b).double()
                beta_nll[bi, 0] += nll_b[f0_c].sum()
                beta_nll[bi, 1] += nll_b[f1_c].sum()
    if use_ddp:
        dist.all_reduce(beta_nll, op=dist.ReduceOp.SUM)
    beta_mat = beta_nll.cpu().numpy()
    best_bi = int(np.argmin(beta_mat[:, 0] + beta_mat[:, 1]))
    chosen_beta = 0.0
    final_row = beta_mat[0]
    if best_bi > 0 and _both_folds_ok(beta_mat[best_bi], beta_mat[0], min_tot_m_bpb=0.15):
        chosen_beta = float(beta_grid[best_bi])
        final_row = beta_mat[best_bi]

    final_bpb = float((final_row[0] + final_row[1]) / (b_tot * _LN2))
    # Synchronize exact tuple across ranks so every rank sees identical floats
    sync_vec = torch.tensor([*cur_ws, *chosen_inv_ts, chosen_beta, final_bpb], dtype=torch.float64, device=device)
    if use_ddp:
        dist.broadcast(sync_vec, src=0)
    sv = sync_vec.cpu().tolist()
    out_ws = [round(float(x), 6) for x in sv[:K]]
    out_ts = [round(float(x), 5) for x in sv[K:2 * K]]
    out_beta = round(float(sv[2 * K]), 4)
    out_bpb = float(sv[2 * K + 1])
    cal_info = {
        "status": "calibrated_2stage_oos",
        "bytes": int(round(b_tot)),
        "fold_bytes": [int(round(b_f0)), int(round(b_f1))],
        "uncal_bpb": round(uncal_bpb, 6),
        "stage1_lin_bpb": round(lin_bpb, 6),
        "cal_bpb": round(out_bpb, 6),
        "final_split_b_bpb": round(out_bpb, 6),
        "weights": out_ws,
        "inv_temps": out_ts,
        "beta_geo": out_beta,
        "beta_grid_bpbs": {f"{beta_grid[i]:.2f}": round(float((beta_mat[i, 0] + beta_mat[i, 1]) / (b_tot * _LN2)), 6) for i in range(B_g)},
    }
    return out_ws, out_ts, out_beta, cal_info


@torch.no_grad()
def calibrate_single_2dlp_split_b(
    z_b: torch.Tensor,
    tg_b: torch.Tensor,
    bb_b: torch.Tensor,
    do_b: torch.Tensor,
    bias_vec: torch.Tensor | None,
    device: torch.device,
    rank: int,
    use_ddp: bool,
) -> tuple[float, float, float, dict]:
    """Session-disjoint 2-fold OOS `2D_LP (alpha, beta)` Split-B calibration (`alpha*(W@h) + beta*b == alpha*z + (beta-alpha)*b`)."""
    alphas = [0.91, 0.94, 0.96, 0.98, 1.00, 1.02, 1.04, 1.06, 1.08, 1.11, 1.14]
    deltas = [-0.15, -0.10, -0.05, 0.00, 0.05, 0.10, 0.15] if bias_vec is not None else [0.00]
    grid = []
    diag_indices = []
    id_idx = 0
    for a in alphas:
        for dlt in deltas:
            idx_g = len(grid)
            if abs(dlt) < 1e-9:
                diag_indices.append(idx_g)
                if abs(a - 1.00) < 1e-9:
                    id_idx = idx_g
            grid.append((float(a), float(a + dlt), float(dlt)))
    G = len(grid)

    nll_fold = torch.zeros((G, 2), dtype=torch.float64, device=device)
    bytes_fold = torch.zeros((2,), dtype=torch.float64, device=device)

    M_loc = int(z_b.shape[0])
    b_row = bias_vec.detach().to(device=device, dtype=torch.float32).reshape(1, -1) if bias_vec is not None else None
    if M_loc > 0:
        for f_id in (0, 1):
            f_mask = (do_b == f_id)
            n_f = int(f_mask.sum().item())
            if n_f <= 0:
                continue
            bytes_fold[f_id] = float(bb_b[f_mask].to(torch.float64).sum().item())
            idxs_f = torch.nonzero(f_mask, as_tuple=False).squeeze(-1)
            for s0 in range(0, n_f, 1024):
                sl = idxs_f[s0:min(n_f, s0 + 1024)]
                z_ch = z_b[sl].to(device=device, dtype=torch.float32)
                tg_ch = tg_b[sl].to(device=device, dtype=torch.long)
                for g_i, (a_g, _, dlt_g) in enumerate(grid):
                    if b_row is not None and abs(dlt_g) > 1e-9:
                        logits_g = z_ch * a_g + b_row * dlt_g
                    else:
                        logits_g = z_ch * a_g
                    lse_g = torch.logsumexp(logits_g, dim=-1)
                    zt_g = logits_g.gather(1, tg_ch.unsqueeze(1)).squeeze(1)
                    nll_fold[g_i, f_id] += (lse_g - zt_g).to(torch.float64).sum()

    if use_ddp:
        dist.all_reduce(nll_fold, op=dist.ReduceOp.SUM)
        dist.all_reduce(bytes_fold, op=dist.ReduceOp.SUM)

    tot_b = float((bytes_fold[0] + bytes_fold[1]).item())
    if tot_b <= 0.0:
        return 1.0, 1.0, 99.0, {"mode": "empty", "alpha": 1.0, "beta": 1.0}

    alpha_out = 1.0
    beta_out = 1.0
    bpb_out = 99.0
    mode_out = "identity"
    info = {}
    if rank == 0:
        nll_np = nll_fold.cpu().numpy()
        b0, b1 = float(bytes_fold[0].item()), float(bytes_fold[1].item())
        tot_nll = nll_np[:, 0] + nll_np[:, 1]
        base_bpb = float(tot_nll[id_idx] / (tot_b * _LN2))
        bpb_out = base_bpb

        diag_arr = np.asarray(diag_indices, dtype=np.int64)
        if b0 > 0.0 and b1 > 0.0:
            # Session-disjoint 2-fold OOS evaluation for 1D (`beta == alpha`) and 2D (`alpha, beta`)
            g1_f0 = int(diag_arr[int(np.argmin(nll_np[diag_arr, 0]))])
            g1_f1 = int(diag_arr[int(np.argmin(nll_np[diag_arr, 1]))])
            oos_1d_bpb = float((nll_np[g1_f0, 1] + nll_np[g1_f1, 0]) / (tot_b * _LN2))

            g2_f0 = int(np.argmin(nll_np[:, 0]))
            g2_f1 = int(np.argmin(nll_np[:, 1]))
            oos_2d_bpb = float((nll_np[g2_f0, 1] + nll_np[g2_f1, 0]) / (tot_b * _LN2))

            if b_row is not None and oos_2d_bpb <= min(base_bpb, oos_1d_bpb) - 1e-4:
                g_all2 = int(np.argmin(tot_nll))
                a_lo, a_hi = sorted((grid[g2_f0][0], grid[g2_f1][0]))
                b_lo, b_hi = sorted((grid[g2_f0][1], grid[g2_f1][1]))
                alpha_out = float(min(max(grid[g_all2][0], a_lo), a_hi))
                beta_out = float(min(max(grid[g_all2][1], b_lo), b_hi))
                bpb_out = float(oos_2d_bpb)
                mode_out = "2d_lp_oos"
            elif oos_1d_bpb <= base_bpb - 1e-4:
                g_all1 = int(diag_arr[int(np.argmin(tot_nll[diag_arr]))])
                a_lo, a_hi = sorted((grid[g1_f0][0], grid[g1_f1][0]))
                alpha_out = float(min(max(grid[g_all1][0], a_lo), a_hi))
                beta_out = alpha_out
                bpb_out = float(oos_1d_bpb)
                mode_out = "1d_temp_oos"
            info = {
                "mode": mode_out,
                "base_bpb": round(base_bpb, 6),
                "oos_1d_bpb": round(oos_1d_bpb, 6),
                "oos_2d_bpb": round(oos_2d_bpb, 6),
                "alpha": round(alpha_out, 5),
                "beta": round(beta_out, 5),
            }
        else:
            g_all1 = int(diag_arr[int(np.argmin(tot_nll[diag_arr]))])
            cand_1d = float(tot_nll[g_all1] / (tot_b * _LN2))
            if base_bpb - cand_1d >= 1e-4:
                alpha_out = float(grid[g_all1][0])
                beta_out = alpha_out
                bpb_out = cand_1d
                mode_out = "1d_temp_singlefold"
            info = {"mode": mode_out, "base_bpb": round(base_bpb, 6), "alpha": round(alpha_out, 5), "beta": round(beta_out, 5)}

    bcast_box = [(alpha_out, beta_out, bpb_out, info) if rank == 0 else None]
    if use_ddp:
        dist.broadcast_object_list(bcast_box, src=0)
    alpha_out, beta_out, bpb_out, info = bcast_box[0]
    return float(alpha_out), float(beta_out), float(bpb_out), info


# ==============================================================================
# 7. CLI Configuration & Heterogeneous Member Specs (`exp12`: `[B][2.4h]` Single `Wide-12Lx1536D` + `K=2|3`)
# ==============================================================================
DEFAULT_EXTRA_MODE = "auto_groupb"
DEFAULT_LAYERS = 12
DEFAULT_SW_PATTERN = 6
DEFAULT_FULL_LAYERS = "3,9"
DEFAULT_BLEX_LAYERS = "1,2,4,5,7,8,10,11"
DEFAULT_ATTN_RES_BLOCK = 3
DEFAULT_LOOP_START = 3
DEFAULT_LOOP_END = 9
DEFAULT_LOOP_PASSES = 1


def _parse_int_tuple(s: str) -> tuple:
    if not s or not s.strip():
        return ()
    return tuple(int(x.strip()) for x in s.split(",") if x.strip())


def verify_fourier_attn(device: torch.device, use_ddp: bool, near_win: int = 64, nfreq: int = 32) -> tuple[bool, str]:
    """Rank-synchronized startup parity & Hopper FA3/ATen check for `inkling_attn_fourier` across GQA=6, GQA=4 & GQA=3."""
    if device.type != "cuda" or int(near_win) <= 0 or int(nfreq) <= 0 or getattr(M, "inkling_attn_fourier", None) is None:
        return False, "disabled_or_cpu"
    ok_local = 0
    detail = "unknown"
    try:
        import inkling_attn_fourier as IAF

        specs_seen = []
        for H_c, KV_c in ((24, 4), (20, 5), (18, 6)):
            spec_mid, _, _ = IAF._get_band_flash_spec(device, H_c, KV_c, 64, 64 + 2 * int(nfreq), True)
            spec_far, _, _ = IAF._get_band_flash_spec(device, H_c, KV_c, 64, 64, False)
            if spec_mid not in ("fa3", "aten") or spec_far not in ("fa3", "aten"):
                raise RuntimeError(f"flash_spec_ref(H={H_c},KV={KV_c},{spec_mid},{spec_far})")
            specs_seen.append(f"{spec_mid}/{spec_far}")
            g_chk = torch.Generator(device=device).manual_seed(20261203 + H_c)
            N_c, HD_c, DR_c, RE_c = 384, 64, 16, 256
            nw_c = min(int(near_win), 64)
            nf_c = min(int(nfreq), 32)
            cu_c = torch.tensor([0, 96, 384], dtype=torch.int32, device=device)
            ds_c, de_c, _, _, _, _ = M.build_doc_meta(cu_c, N_c, 8192, 0.1)
            q0 = torch.randn((N_c, H_c, HD_c), generator=g_chk, device=device, dtype=torch.bfloat16)
            k0 = torch.randn((N_c, KV_c, HD_c), generator=g_chk, device=device, dtype=torch.bfloat16)
            v0 = torch.randn((N_c, KV_c, HD_c), generator=g_chk, device=device, dtype=torch.bfloat16)
            r0 = torch.randn((N_c, H_c, DR_c), generator=g_chk, device=device, dtype=torch.bfloat16)
            w0 = (torch.randn((RE_c, DR_c), generator=g_chk, device=device, dtype=torch.float32) * 0.25)
            s0 = torch.randn((N_c, H_c), generator=g_chk, device=device, dtype=torch.float32)
            do0 = torch.randn((N_c, H_c, HD_c), generator=g_chk, device=device, dtype=torch.bfloat16)

            for is_sl in (True, False):
                qf = q0.detach().clone().requires_grad_(True)
                kf = k0.detach().clone().requires_grad_(True)
                vf = v0.detach().clone().requires_grad_(True)
                rf = r0.detach().clone().requires_grad_(True)
                wf = w0.detach().clone().requires_grad_(True)
                sf = s0.detach().clone().requires_grad_(True)
                out_f = M.inkling_attn_fourier(qf, kf, vf, rf, wf, sf, ds_c, de_c, is_sl, 192, RE_c, nw_c, nf_c)
                (out_f.float() * do0.float()).sum().backward()

                qr = q0.detach().clone().requires_grad_(True)
                kr = k0.detach().clone().requires_grad_(True)
                vr = v0.detach().clone().requires_grad_(True)
                rr = r0.detach().clone().requires_grad_(True)
                wr = w0.detach().clone().requires_grad_(True)
                sr = s0.detach().clone().requires_grad_(True)
                wp = M.projected_rel_proj(wr, nw_c, nf_c)
                out_r = M.inkling_attn_ref(qr, kr, vr, rr, wp, sr, cu_c, is_sl, 192, RE_c)
                (out_r.float() * do0.float()).sum().backward()

                od = float((out_f.float() - out_r.float()).abs().max().item())
                gd = max(
                    float((qf.grad.float() - qr.grad.float()).abs().max().item()),
                    float((wf.grad.float() - wr.grad.float()).abs().max().item()),
                )
                if (not math.isfinite(od)) or (not math.isfinite(gd)) or od > 0.06 or gd > 0.12:
                    raise RuntimeError(f"parity_fail(H={H_c},sl={is_sl},od={od:.4f},gd={gd:.4f})")
        ok_local = 1
        detail = f"ok({','.join(specs_seen)})"
    except Exception as exc:
        ok_local = 0
        detail = f"err({exc!r})"

    ok_t = torch.tensor([ok_local], dtype=torch.int64, device=device)
    if use_ddp:
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
    return bool(int(ok_t.item()) == 1), detail


def verify_sconv_and_holo_all_ranks(
    device: torch.device,
    use_ddp: bool,
    check_canon: bool = True,
    check_holo: bool = True,
) -> tuple[bool, bool, str]:
    """Rank-synchronized startup parity check for `sr54::unit_sconv` (`Canon-D`) and `inkling_holo_ema` (`HoloDual`)."""
    ok_c = 1 if not check_canon else 0
    ok_h = 1 if not check_holo else 0
    parts = []
    g_chk = torch.Generator(device=device).manual_seed(20261204)
    cu_c = torch.tensor([0, 73, 256], dtype=torch.int32, device=device)
    ds_c, de_c, _, s1_c, s2_c, s3_c = M.build_doc_meta(cu_c, 256, 8192, 0.1)
    dt_x = torch.bfloat16 if device.type == "cuda" else torch.float32

    if check_canon:
        try:
            import inkling_static_sconv as ISS

            x0 = torch.randn((256, 128), generator=g_chk, device=device, dtype=dt_x)
            w0 = torch.randn((4, 1, 128), generator=g_chk, device=device, dtype=torch.float32) * 0.05
            gy = torch.randn((256, 128), generator=g_chk, device=device, dtype=dt_x)

            xf = x0.detach().clone().requires_grad_(True)
            wf = w0.detach().clone().requires_grad_(True)
            yf = ISS.unit_sconv(xf, wf, s1_c, s2_c, s3_c)
            (yf.float() * gy.float()).sum().backward()

            xr = x0.detach().clone().requires_grad_(True)
            wr = w0.detach().clone().requires_grad_(True)
            yr = (ISS.static_sconv_ref(xr, wr, s1_c, s2_c, s3_c).float() * math.sqrt(5.0)).to(dt_x)
            (yr.float() * gy.float()).sum().backward()

            od = float((yf.float() - yr.float()).abs().max().item())
            gd = max(
                float((xf.grad.float() - xr.grad.float()).abs().max().item()),
                float((wf.grad.float() - wr.grad.float()).abs().max().item()),
            )
            if (not math.isfinite(od)) or (not math.isfinite(gd)) or od > 0.03 or gd > 0.08:
                raise RuntimeError(f"unit_sconv_parity(od={od:.4f},gd={gd:.4f})")
            ok_c = 1
            parts.append(f"canon_ok(od={od:.4f},gd={gd:.4f})")
        except Exception as exc:
            ok_c = 0
            parts.append(f"canon_err({exc!r})")

    if check_holo:
        try:
            import inkling_holo_ema as IHE

            xh0 = torch.randn((256, 128), generator=g_chk, device=device, dtype=dt_x)
            gyh = torch.randn((256, 512), generator=g_chk, device=device, dtype=dt_x)

            xhf = xh0.detach().clone().requires_grad_(True)
            yhf = IHE.holo_ema_bank(xhf, ds_c, de_c, cu_c)
            (yhf.float() * gyh.float()).sum().backward()

            xhr = xh0.detach().clone().requires_grad_(True)
            yhr = IHE.holo_ema_bank_ref(xhr, cu_c)
            (yhr.float() * gyh.float()).sum().backward()

            odh = float((yhf.float() - yhr.float()).abs().max().item())
            gdh = float((xhf.grad.float() - xhr.grad.float()).abs().max().item())
            if (not math.isfinite(odh)) or (not math.isfinite(gdh)) or odh > 0.04 or gdh > 0.12:
                raise RuntimeError(f"holo_parity(od={odh:.4f},gd={gdh:.4f})")
            ok_h = 1
            parts.append(f"holo_ok(od={odh:.4f},gd={gdh:.4f})")
        except Exception as exc:
            ok_h = 0
            parts.append(f"holo_err({exc!r})")

    ok_t = torch.tensor([ok_c, ok_h], dtype=torch.int64, device=device)
    if use_ddp:
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
    return bool(int(ok_t[0].item()) == 1), bool(int(ok_t[1].item()) == 1), ",".join(parts)


def build_member_specs(args) -> list[dict]:
    """Construct heterogeneous 1-pass DCT-FA3 `ar_reset_boundary=False` Inkling member specifications (`K=1`, `K=2`, or `K=3`)."""
    k_req = max(1, int(args.num_members))
    base_seed = int(args.seed)
    if k_req == 1:
        L_m = int(args.layers)
        bnd_t = tuple(x for x in _parse_int_tuple(args.boundary_layers) if 0 <= x < L_m)
        full_t = tuple(x for x in _parse_int_tuple(args.full_layers) if 0 <= x < L_m)
        if not full_t and L_m >= 2:
            full_t = (max(0, L_m // 2 - 1), L_m - 1)
        blex_t = tuple(x for x in _parse_int_tuple(args.blex_layers) if 0 <= x < L_m)
        return [
            dict(
                name="m0_wide12_d1536_holodual_canond" if int(args.hidden) >= 1024 else "m0_single",
                subdir="member_0",
                frac=1.0,
                seed=base_seed,
                layers=L_m,
                hidden=int(args.hidden),
                inter=int(args.inter),
                heads=int(args.heads),
                kv_heads=int(args.kv_heads),
                head_dim=int(args.head_dim),
                attn_res_block=int(args.attn_res_block),
                boundary_layers=(bnd_t if len(bnd_t) > 0 else None),
                ar_reset_boundary=bool(args.ar_reset_boundary),
                full_layers=full_t,
                blex_layers=blex_t,
                use_holo_dual=bool(args.use_holo_dual),
                use_canon_d=bool(args.use_canon_d),
                muon_lr=float(args.muon_lr),
                adam_lr=float(args.adam_lr),
                extra_start_frac=float(args.extra_start_frac),
                extra_end_frac=float(args.extra_end_frac),
                anneal_start=float(args.anneal_start),
                win_prop_alpha=float(args.win_prop_alpha),
            )
        ]

    # Miniature K=3 heterogeneous smoke spec when `--hidden < 512`
    if int(args.hidden) < 512:
        tiny_k3 = [
            dict(
                name="m0_tiny_holodual_canond", subdir="member_0", frac=0.36, seed=base_seed,
                layers=4, hidden=192, inter=512, heads=3, kv_heads=1, head_dim=64,
                attn_res_block=2, boundary_layers=(0, 2), ar_reset_boundary=False,
                full_layers=(1, 3), blex_layers=(1, 3), use_holo_dual=True, use_canon_d=True,
                muon_lr=0.012, adam_lr=0.005,
                extra_start_frac=0.10, extra_end_frac=0.73, anneal_start=0.66, win_prop_alpha=0.15,
            ),
            dict(
                name="m1_tiny_canond", subdir="member_1", frac=0.32, seed=base_seed + 1009,
                layers=4, hidden=128, inter=384, heads=2, kv_heads=1, head_dim=64,
                attn_res_block=2, boundary_layers=(0, 2), ar_reset_boundary=True,
                full_layers=(1, 3), blex_layers=(0, 1, 2, 3), use_holo_dual=False, use_canon_d=True,
                muon_lr=0.013, adam_lr=0.005,
                extra_start_frac=0.12, extra_end_frac=0.75, anneal_start=0.68, win_prop_alpha=0.18,
            ),
            dict(
                name="m2_tiny_gqa3_canond", subdir="member_2", frac=0.32, seed=base_seed + 2027,
                layers=4, hidden=128, inter=384, heads=2, kv_heads=2, head_dim=64,
                attn_res_block=2, boundary_layers=(0, 2), ar_reset_boundary=False,
                full_layers=(1, 3), blex_layers=(0, 1, 2, 3), use_holo_dual=False, use_canon_d=True,
                muon_lr=0.013, adam_lr=0.005,
                extra_start_frac=0.14, extra_end_frac=0.77, anneal_start=0.70, win_prop_alpha=0.12,
            ),
        ]
        sel_t = tiny_k3[:min(k_req, len(tiny_k3))]
        ft_sum = sum(s["frac"] for s in sel_t)
        for s in sel_t:
            s["frac"] = s["frac"] / ft_sum
        return sel_t

    # Canonical K=3 heterogeneous 1-pass DCT-FA3 Wide-12L Inkling ensemble (`12Lx1536 HoloDual+CanonD` + `12Lx1280 b=6 CanonD` + `12Lx1152 GQA=3 NoReset CanonD`)
    lr_scale_mult = float(args.muon_lr) / 0.0101
    ad_scale_mult = float(args.adam_lr) / 0.0040
    k3_specs = [
        dict(
            name="m0_wide12_d1536_holodual_canond",
            subdir="member_0",
            frac=0.37,
            seed=base_seed,
            layers=12,
            hidden=1536,
            inter=4608,
            heads=24,
            kv_heads=4,
            head_dim=64,
            attn_res_block=3,
            boundary_layers=(0, 3, 6, 9),
            ar_reset_boundary=False,
            full_layers=(3, 9),
            blex_layers=(1, 2, 4, 5, 7, 8, 10, 11),
            use_holo_dual=True,
            use_canon_d=True,
            muon_lr=round(0.0101 * lr_scale_mult, 6),
            adam_lr=round(0.0040 * ad_scale_mult, 6),
            extra_start_frac=0.10,
            extra_end_frac=0.73,
            anneal_start=0.66,
            win_prop_alpha=0.15,
        ),
        dict(
            name="m1_wide12_d1280_b6_canond",
            subdir="member_1",
            frac=0.32,
            seed=base_seed + 1009,
            layers=12,
            hidden=1280,
            inter=3840,
            heads=20,
            kv_heads=5,
            head_dim=64,
            attn_res_block=6,
            boundary_layers=(0, 6),
            ar_reset_boundary=True,
            full_layers=(5, 11),
            blex_layers=tuple(range(12)),
            use_holo_dual=False,
            use_canon_d=True,
            muon_lr=round(0.0110 * lr_scale_mult, 6),
            adam_lr=round(0.0044 * ad_scale_mult, 6),
            extra_start_frac=0.12,
            extra_end_frac=0.75,
            anneal_start=0.68,
            win_prop_alpha=0.18,
        ),
        dict(
            name="m2_wide12_d1152_b4_gqa3_canond",
            subdir="member_2",
            frac=0.31,
            seed=base_seed + 2027,
            layers=12,
            hidden=1152,
            inter=3584,
            heads=18,
            kv_heads=6,
            head_dim=64,
            attn_res_block=4,
            boundary_layers=(0, 4, 8),
            ar_reset_boundary=False,
            full_layers=(3, 9),
            blex_layers=tuple(range(12)),
            use_holo_dual=False,
            use_canon_d=True,
            muon_lr=round(0.0120 * lr_scale_mult, 6),
            adam_lr=round(0.0048 * ad_scale_mult, 6),
            extra_start_frac=0.14,
            extra_end_frac=0.77,
            anneal_start=0.70,
            win_prop_alpha=0.12,
        ),
    ]
    selected = k3_specs[:min(k_req, len(k3_specs))]
    f_sum = sum(s["frac"] for s in selected)
    for s in selected:
        s["frac"] = s["frac"] / f_sum
    return selected


def parse_args():
    ap = argparse.ArgumentParser(
        description="Group B [B][6h] K=3 Heterogeneous 1-Pass DCT-FA3 Wide-12L Inkling 2 Mini Ensemble (HoloDual+CanonD + b=6 CanonD + GQA=3 CanonD) + Data v3 Trainer"
    )
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num_members", type=int, default=3)
    # Single-member (`--num_members 1`) Wide-12Lx1536D (`447+439+453`) Super-Trunk defaults
    ap.add_argument("--hidden", type=int, default=1536)
    ap.add_argument("--inter", type=int, default=4608)
    ap.add_argument("--layers", type=int, default=DEFAULT_LAYERS)
    ap.add_argument("--heads", type=int, default=24)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--sliding_window", type=int, default=1024)
    ap.add_argument("--sliding_window_pattern", type=int, default=DEFAULT_SW_PATTERN)
    ap.add_argument("--full_layers", type=str, default=DEFAULT_FULL_LAYERS)
    ap.add_argument("--boundary_layers", type=str, default="0,3,6,9")
    ap.add_argument("--ar_reset_boundary", type=int, default=0)
    ap.add_argument("--use_holo_dual", type=int, default=1)
    ap.add_argument("--use_canon_d", type=int, default=1)
    ap.add_argument("--fourier_rel_near", type=int, default=64)
    ap.add_argument("--fourier_rel_freqs", type=int, default=32)
    ap.add_argument("--attn_res_block", type=int, default=DEFAULT_ATTN_RES_BLOCK)
    ap.add_argument("--loop_start", type=int, default=DEFAULT_LOOP_START)
    ap.add_argument("--loop_end", type=int, default=DEFAULT_LOOP_END)
    ap.add_argument("--loop_passes", type=int, default=DEFAULT_LOOP_PASSES)
    ap.add_argument("--loop_gate_rank", type=int, default=32)
    ap.add_argument("--split_ckpt_loop", type=int, default=1)
    ap.add_argument("--indep_head", type=int, default=1)
    ap.add_argument("--use_smear", type=int, default=1)
    ap.add_argument("--use_subscale", type=int, default=1)
    ap.add_argument("--subscale_attn", type=float, default=2.0)
    ap.add_argument("--subscale_mlp", type=float, default=0.5)
    ap.add_argument("--use_blexmixv", type=int, default=1)
    ap.add_argument("--blex_layers", type=str, default=DEFAULT_BLEX_LAYERS)
    ap.add_argument("--blex_gate_dim", type=int, default=32)
    ap.add_argument("--blex_gate_bias", type=float, default=-1.5)
    ap.add_argument("--emb_drop", type=float, default=0.0)
    ap.add_argument("--drop_head", type=float, default=0.0)
    # Constant-`N_loc = 32,768` Curriculum (`S1: 16Kx16 ga=1 -> S2/S3: 32Kx8 ga=1`, `262,144` tok/step)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage1_end", type=float, default=0.10)
    ap.add_argument("--stage2_end", type=float, default=0.78)
    ap.add_argument("--stage3_grad_accum", type=int, default=2)
    ap.add_argument("--stage3_double", type=int, default=0)
    # CopyTikTok (`V=32,768`) + Dual-Corpus SystemBodyMacro(16) + DualSurface + Proportional Sqrt-Repo ArgsOnly-LSE0
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--macro_tok", type=int, default=16)
    ap.add_argument("--tok_fit_docs", type=int, default=2600)
    ap.add_argument("--max_docs", type=int, default=0)
    ap.add_argument("--dual_surface", type=int, default=1)
    ap.add_argument("--args_lse0", type=int, default=1)
    ap.add_argument("--args_lse0_eps", type=float, default=0.20)
    ap.add_argument("--args_lse0_alpha", type=float, default=64.0)
    ap.add_argument("--args_lse0_scale", type=float, default=1.0)
    ap.add_argument("--args_lse0_clip", type=float, default=12.0)
    ap.add_argument("--muon_lr", type=float, default=0.0101)
    ap.add_argument("--adam_lr", type=float, default=0.0040)
    ap.add_argument("--fast_adam_lr_scale", type=float, default=2.0)
    ap.add_argument("--canon_d_lr_scale", type=float, default=3.0)
    ap.add_argument("--emb_wd", type=float, default=0.04)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--fball_head_scale", type=float, default=1.0)
    ap.add_argument("--z_loss", type=float, default=0.0)
    ap.add_argument("--warmup_steps", type=int, default=36)
    ap.add_argument("--wsd_decay_start", type=float, default=0.22)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    # Anti-Memorization Loss Weights (`demote_empty_args=0` supervises `{}` -> `-2.91 mBPB` copy in nanotb/390)
    ap.add_argument("--demote_empty_args", type=int, default=0)
    ap.add_argument("--w_args_synth", type=float, default=1.24)
    ap.add_argument("--w_args_copy", type=float, default=0.96)
    ap.add_argument("--w_args_eval", type=float, default=1.00)
    ap.add_argument("--w_copy_src", type=float, default=0.42)
    ap.add_argument("--w_tc_shell", type=float, default=0.36)
    ap.add_argument("--w_reply", type=float, default=0.28)
    ap.add_argument("--w_think", type=float, default=0.20)
    ap.add_argument("--w_user", type=float, default=0.28)
    ap.add_argument("--w_sys", type=float, default=0.04)
    ap.add_argument("--w_tool", type=float, default=0.11)
    ap.add_argument("--w_empty_args", type=float, default=0.25)
    ap.add_argument("--extra_w_prompt", type=float, default=0.0)
    ap.add_argument("--extra_w_think", type=float, default=0.15)
    ap.add_argument("--extra_w_reply", type=float, default=0.25)
    ap.add_argument("--extra_w_args", type=float, default=1.35)
    ap.add_argument("--anneal_start", type=float, default=0.68)
    ap.add_argument("--anneal_min", type=float, default=0.18)
    ap.add_argument("--beta_conj_max", type=float, default=0.08)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    # Data v3 Selection, `one_win_per_sess=1`, `prop_exact`, `Tight-85` `res==1`, Epoch-Gated 13-Subset UST+DSIR
    ap.add_argument("--val_docs", type=int, default=96)
    ap.add_argument("--res0_keep", type=float, default=0.14)
    ap.add_argument("--res0_keep_cool", type=float, default=0.10)
    ap.add_argument("--prompt_cap", type=int, default=2)
    ap.add_argument("--repo_pow", type=float, default=0.50)
    ap.add_argument("--repo_cap", type=int, default=80)
    ap.add_argument("--ctx_warmup", type=int, default=2048)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--win_sample_mode", type=str, default="prop_exact")
    ap.add_argument("--win_prop_alpha", type=float, default=0.15)
    ap.add_argument("--argdense_k", type=int, default=3)
    ap.add_argument("--argdense_k_cool", type=int, default=2)
    ap.add_argument("--sub10_proxy", type=int, default=0)
    ap.add_argument("--extra_mode", type=str, default=DEFAULT_EXTRA_MODE)
    ap.add_argument("--extra_dir", type=str, default="")
    ap.add_argument("--extra_start_frac", type=float, default=0.10)
    ap.add_argument("--extra_end_frac", type=float, default=0.75)
    ap.add_argument("--extra_e_lo", type=float, default=0.95)
    ap.add_argument("--extra_e_hi", type=float, default=2.10)
    # Post-Cooldown SWA / Blend50 / Power-EMA + 2-Fold OOS Split-B Calibration + `[B][2.4h]` (`8,460 s` train wall) Fast-Lane Cap
    ap.add_argument("--use_swa", type=int, default=1)
    ap.add_argument("--swa_start", type=float, default=0.84)
    ap.add_argument("--swa_every", type=int, default=8)
    ap.add_argument("--use_pema", type=int, default=1)
    ap.add_argument("--pema_start", type=float, default=0.78)
    ap.add_argument("--pema_gamma", type=float, default=6.94)
    ap.add_argument("--pema_every", type=int, default=8)
    ap.add_argument("--temp_cal", type=int, default=1)
    ap.add_argument("--eval_max_wins", type=int, default=0)
    ap.add_argument("--probe_1h_s", type=float, default=3420.0)
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--wall_budget_s", type=float, default=20760.0)
    ap.add_argument("--post_reserve_s", type=float, default=100.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=25)
    return ap.parse_args()


# ==============================================================================
# 8. Main Distributed K=3 Heterogeneous 1-Pass DCT-FA3 Inkling Trainer
# ==============================================================================
def _save_inkling_dir(out_dir: str, model: nn.Module, device: torch.device):
    os.makedirs(out_dir, exist_ok=True)
    bf16_sfx = getattr(M, "_BF16_PRECAST_SUFFIXES", ())
    sd_out = {}
    for k, v in model.state_dict().items():
        if torch.is_tensor(v) and v.is_floating_point():
            dt_sv = torch.bfloat16 if (device.type == "cuda" and k.endswith(bf16_sfx)) else torch.float32
            sd_out[k] = v.detach().to(device="cpu", dtype=dt_sv).contiguous()
        elif torch.is_tensor(v):
            sd_out[k] = v.detach().to(device="cpu").contiguous()
        else:
            sd_out[k] = v
    tmp_pt = os.path.join(out_dir, "model.pt.tmp")
    torch.save(sd_out, tmp_pt)
    os.replace(tmp_pt, os.path.join(out_dir, "model.pt"))
    cfg_payload = {
        "arch": "inkling_2_mini",
        "model": dict(model.c),
        "tokenizer_type": "copy_tiktok",
    }
    tmp_cfg = os.path.join(out_dir, "config.json.tmp")
    with open(tmp_cfg, "w", encoding="utf-8") as f:
        json.dump(cfg_payload, f, indent=2)
    os.replace(tmp_cfg, os.path.join(out_dir, "config.json"))


def _write_ensemble_manifest(
    root_dir: str,
    trained_entries: list[dict],
    weights: list[float],
    inv_temps: list[float],
    beta_geo: float,
    seq_len: int,
    vocab_size: int,
    bos_id: int,
    eos_id: int,
):
    ens_obj = {
        "arch": "inkling_2_mini_ensemble",
        "members": trained_entries,
        "weights": [round(float(w), 6) for w in weights],
        "inv_temps": [round(float(t), 6) for t in inv_temps],
        "beta_geo": round(float(beta_geo), 6),
    }
    tmp_ens = os.path.join(root_dir, "ensemble.json.tmp")
    with open(tmp_ens, "w", encoding="utf-8") as f:
        json.dump(ens_obj, f, indent=2)
    os.replace(tmp_ens, os.path.join(root_dir, "ensemble.json"))

    root_cfg = {
        "arch": "inkling_2_mini_ensemble",
        "num_members": len(trained_entries),
        "tokenizer_type": "copy_tiktok",
        "model": {
            "seq_len": int(seq_len),
            "vocab": int(vocab_size),
            "bos_id": int(bos_id),
            "eos_id": int(eos_id),
            "loop_num_passes": 1,
        },
    }
    tmp_rcfg = os.path.join(root_dir, "config.json.tmp")
    with open(tmp_rcfg, "w", encoding="utf-8") as f:
        json.dump(root_cfg, f, indent=2)
    os.replace(tmp_rcfg, os.path.join(root_dir, "config.json"))


def main():
    t_wall0 = time.perf_counter()
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    torch._dynamo.config.cache_size_limit = 256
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
    src_fallback_dir = None
    extra_shard_dir = None
    extra_proc = None
    ex_log_f = None
    loader = None
    try:
        member_specs = build_member_specs(args)
        num_members_target = len(member_specs)

        train_dir, src_tok_path = resolve_train_dir_and_tok(args.data)
        src_toks, src_offs_full, src_fallback_dir = load_source_tokens_ddp(
            train_dir, src_tok_path, rank, world, use_ddp, max_docs=int(args.max_docs)
        )
        n_src_total = len(src_offs_full)
        n_src_use = min(n_src_total, int(args.max_docs)) if int(args.max_docs) > 0 else n_src_total
        src_offs = src_offs_full[:n_src_use]
        src_dec = SourceDecoder(src_tok_path)

        meta_scanner = AsyncMetadataScanner(train_dir, n_src_use) if rank == 0 else None
        extra_mode = str(args.extra_mode or "none").lower()
        extra_root = (
            os.path.abspath(args.extra_dir)
            if args.extra_dir
            else os.path.join(train_dir, "extra")
        )

        # 1. Rank 0 fits shared domain-matched `CopyTikTok` (`V=32,768`) + Dual-Corpus `SystemBodyMacro`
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

        # 1b. Shared Curriculum Stages, Startup Kernel Parity Checks (`Fourier` + `Canon-D`), & Loss LUTs
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        ga_s3 = max(1, int(args.stage3_grad_accum))
        B_s3 = (B_final * 2) if bool(args.stage3_double) else B_final
        if bool(args.prog_3stage) and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
            T1 = max(128, T_final // 2)
            B1 = B_final * 2
            if ga_s3 > 1 or B_s3 != B_final:
                base_stages = [
                    (T1, B1, 1, float(args.stage1_end)),
                    (T_final, B_final, 1, float(args.stage2_end)),
                    (T_final, B_s3, ga_s3, 2.0),
                ]
            else:
                base_stages = [
                    (T1, B1, 1, float(args.stage1_end)),
                    (T_final, B_final, 1, 2.0),
                ]
        else:
            base_stages = [(T_final, B_final, 1, 2.0)]

        eot_id_tok = ctok.token_to_id("<|eot_id|>")
        eff_f_near = int(args.fourier_rel_near)
        eff_f_freqs = int(args.fourier_rel_freqs)
        fourier_chk = "cpu_projected"
        if device.type == "cuda" and eff_f_near > 0:
            f_ok, fourier_chk = verify_fourier_attn(device, use_ddp, eff_f_near, eff_f_freqs)
            if not f_ok:
                M._FOURIER_ATTN_DISABLED = True
                eff_f_near = 0
                if rank == 0:
                    print(f"[warn] disabling fourier_rel_near across all ranks: {fourier_chk}", flush=True)

        any_canon_d = any(bool(s.get("use_canon_d", False)) for s in member_specs)
        any_holo = any(bool(s.get("use_holo_dual", False)) for s in member_specs)
        canon_ok = True
        holo_ok = True
        canon_chk = "unused"
        if any_canon_d or any_holo:
            canon_ok, holo_ok, canon_chk = verify_sconv_and_holo_all_ranks(
                device, use_ddp, check_canon=any_canon_d, check_holo=any_holo
            )
            if any_canon_d and not canon_ok and rank == 0:
                print(f"[warn] disabling use_canon_d across all ranks: {canon_chk}", flush=True)
            if any_holo and not holo_ok and rank == 0:
                print(f"[warn] disabling use_holo_dual across all ranks: {canon_chk}", flush=True)

        surf_rows_gpu = None
        if bool(args.dual_surface):
            surf_rows_gpu = LEX.surface_rows(
                ctok.pb,
                tagger.canon_lut,
                specials=(*ctok.special_tokens.values(), int(ctok.bos_id), int(ctok.eos_id)),
            ).to(device=device, dtype=torch.long)

        if bool(args.compile) and device.type == "cuda":
            try:
                import torch._dynamo as _dynamo
                _dynamo.config.cache_size_limit = max(64, int(getattr(_dynamo.config, "cache_size_limit", 8)))
                if hasattr(_dynamo.config, "recompile_limit"):
                    _dynamo.config.recompile_limit = max(64, int(_dynamo.config.recompile_limit))
            except Exception:
                pass
            M.compile_blocks()
            OZ.compile_optim_kernels()

        valid_vocab_mask = torch.tensor(
            [len(b) > 0 for b in ctok.pb], dtype=torch.bool, device=device
        )
        phi_train, _, _, conj_stats = M.build_transducer_conjugate_tables(ctok, ctok.vocab_size)
        phi_lut_gpu = torch.from_numpy(phi_train).to(device=device, dtype=torch.long)
        has_conj_vocab = int(conj_stats.get("n_conj_active", 0)) > 0 and float(args.beta_conj_max) > 0.0

        ex_wp = float(args.extra_w_prompt)
        ex_wt = float(args.extra_w_think)
        ex_wr = float(args.extra_w_reply)
        ex_wa = float(args.extra_w_args)
        w_dead_lut = torch.tensor(
            [
                float(args.w_tool), float(args.w_sys), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                float(args.w_tool) * ex_wp, float(args.w_sys) * ex_wp, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        w_ctx_lut = torch.tensor(
            [
                0.0, 0.0, float(args.w_user), float(args.w_think), float(args.w_reply), float(args.w_tc_shell), 0.0, 0.0, 0.0, float(args.w_empty_args),
                0.0, 0.0, float(args.w_user) * ex_wp, float(args.w_think) * ex_wt, float(args.w_reply) * ex_wr, float(args.w_tc_shell) * 0.85, 0.0, 0.0, 0.0, float(args.w_empty_args) * 0.50,
            ],
            dtype=torch.float32, device=device,
        )
        w_src_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, float(args.w_copy_src), 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, float(args.w_copy_src) * 0.75, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        w_synth_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ex_wa, 0.0, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        w_copy_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, max(1.0, 0.5 * (1.0 + ex_wa)), 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        conj_cat_lut = torch.tensor(
            [
                False, False, False, False, False, True, True, True, False, False,
                False, False, False, False, False, True, True, True, False, False,
            ],
            dtype=torch.bool, device=device,
        )
        mtp_cat_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.15, 0.55, 1.0, 0.85, 0.25, 0.15,
                0.0, 0.0, 0.0, 0.0, 0.05, 0.45, 1.15, 0.95, 0.15, 0.08,
            ],
            dtype=torch.float32, device=device,
        )

        # 2. One-Time DDP-Parallel Retokenize + Role/Prequential/`cat=9` Pre-Tag across all `world` ranks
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

        # 3. Join rank-0 metadata scanner, build shared repo-disjoint Split-A/Split-B holdout & `ArgsOnly-LSE0`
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

        b_prior = None
        lse0_info = {"enabled": False, "n_args_toks": 0, "lse": 0.0}
        if bool(args.args_lse0):
            V_tot = int(ctok.vocab_size)
            train_only_docs = np.flatnonzero(resampler.base_elig)
            rk_all = getattr(resampler, "repo_keys", [""] * len(offs))
            repo_tr_counts = Counter(rk_all[int(d)] for d in train_only_docs if rk_all[int(d)])
            my_tr_docs = train_only_docs[rank::world]
            my_arg_wcnt = np.zeros(V_tot, dtype=np.float64)
            my_raw_toks = 0
            for d_i in my_tr_docs:
                di_int = int(d_i)
                lo_d, hi_d = int(offs[di_int, 0]), int(offs[di_int, 1])
                if hi_d - lo_d < 2:
                    continue
                c_d = cats_mmap[lo_d + 1:hi_d]
                m_arg = (c_d == 6) | (c_d == 7) | (c_d == 9)
                if np.any(m_arg):
                    t_d = np.asarray(toks[lo_d + 1:hi_d][m_arg], dtype=np.int64)
                    my_raw_toks += int(len(t_d))
                    rk_d = rk_all[di_int]
                    n_rp = max(1, int(repo_tr_counts.get(rk_d, 1))) if rk_d else 1
                    w_rp = 1.0 / math.sqrt(float(n_rp))
                    my_arg_wcnt += w_rp * np.bincount(t_d, minlength=V_tot)[:V_tot]
            wcnt_gpu = torch.from_numpy(my_arg_wcnt).to(device=device, dtype=torch.float64)
            raw_t_gpu = torch.tensor([my_raw_toks], dtype=torch.int64, device=device)
            if use_ddp:
                dist.all_reduce(wcnt_gpu, op=dist.ReduceOp.SUM)
                dist.all_reduce(raw_t_gpu, op=dist.ReduceOp.SUM)
            b_prior = torch.zeros(V_tot, dtype=torch.float32, device=device)
            n_args_tot = int(raw_t_gpu.item())
            if rank == 0:
                try:
                    cnt_np = wcnt_gpu.cpu().numpy().astype(np.float64)
                    val_v = np.array([len(b) > 0 for b in ctok.pb], dtype=bool)
                    n_val_v = max(1, int(val_v.sum()))
                    tot_v = float(cnt_np[val_v].sum())
                    eps_lse = float(args.args_lse0_eps)
                    if eps_lse > 0.0:
                        alpha_v = max(1e-3, eps_lse * (tot_v / float(n_val_v)))
                    else:
                        alpha_v = max(1.0, float(args.args_lse0_alpha))
                    scale_v = float(args.args_lse0_scale)
                    clip_v = max(0.5, float(args.args_lse0_clip))
                    if tot_v >= 8.0:
                        log_p = scale_v * np.log((cnt_np + alpha_v) / (tot_v + alpha_v * n_val_v))
                        med_v = float(np.median(log_p[val_v]))
                        raw_b = np.clip(log_p - med_v, -clip_v, clip_v)
                        raw_b[~val_v] = -clip_v
                        b64 = torch.from_numpy(raw_b).to(dtype=torch.float64)
                        b64 = b64 - torch.logsumexp(b64, dim=0)
                        b32_cpu = b64.to(dtype=torch.float32)
                        b32_cpu = b32_cpu - torch.logsumexp(b32_cpu, dim=0)
                        b_prior.copy_(b32_cpu.to(device=device))
                except Exception:
                    traceback.print_exc()
            if use_ddp:
                dist.broadcast(b_prior, src=0)
            lse0_info = {
                "enabled": True,
                "n_args_toks": n_args_tot,
                "eps": round(float(args.args_lse0_eps), 3),
                "lse": round(float(torch.logsumexp(b_prior.float(), dim=0).item()), 7),
                "min": round(float(b_prior.min().item()), 3),
                "max": round(float(b_prior.max().item()), 3),
            }

        extra_cmd = None
        if extra_mode != "none" and os.path.isdir(extra_root):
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
                docs_per_sh = 96 if bool(args.sub10_proxy) else 256
                max_sh_t0 = 16 if bool(args.sub10_proxy) else 192
                max_sh_t1 = 12 if bool(args.sub10_proxy) else 192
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
                    "--t0_r2_keep", "0.25",
                    "--t1_r2_keep", "0.08",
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
                canon_lut=tagger.canon_lut,
            )
            if extra_shard_dir is not None
            else None
        )

        src_toks = None
        src_offs_full = None
        src_offs = None
        src_dec = None
        fit_sample_texts = None
        meta = None
        gc.collect()

        shs_arr = retok_stats["shs"]
        need_arg_cs = bool(args.one_win_per_sess) and (
            str(args.win_sample_mode).lower() == "prop_exact"
            or max(int(args.argdense_k), int(args.argdense_k_cool)) > 1
        )
        arg_blk_cs = build_arg_block_cumsum(cats_mmap) if need_arg_cs else None

        if rank == 0:
            cat_h = [int(x) for x in retok_stats["cat_hist"].tolist()]
            print(
                f"[shared-setup] wall={time.perf_counter()-t_wall0:.1f}s tok_fit={t_tok_fit:.1f}s "
                f"retok_tag={retok_stats['retok_s']:.1f}s meta={meta_s:.1f}s(err={meta_err}) "
                f"docs={retok_stats['n_docs']} toks={retok_stats['total_toks']/1e6:.2f}M "
                f"V={ctok.vocab_size}(sys_macros={len(ctok.system_bodies)}) K={num_members_target} "
                f"fourier=({eff_f_near},{eff_f_freqs},{fourier_chk}) canon_d={canon_ok}({canon_chk}) "
                f"dual_surf={bool(args.dual_surface)} lse0={lse0_info} "
                f"cat10={cat_h} stages={base_stages} sel={sel_stats} extra_mode={extra_mode}",
                flush=True,
            )

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if use_ddp:
            dist.barrier()

        # 4. Initialize `clock` and launch shared background `extra_stream.py` (`CUDA_VISIBLE_DEVICES=""`)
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
        clk_res = 5.0 if (int(args.max_steps) == 0 and os.environ.get("NANOTB_MODE") != "speedrun") else post_res
        eff_wall_budget_s = float(args.wall_budget_s)
        env_spd_bud_s = float(os.environ.get("NANOTB_BUDGET_SECONDS", "inf"))
        if int(args.max_steps) == 0:
            if math.isfinite(env_spd_bud_s):
                score_margin_s = min(600.0, max(90.0, 0.075 * env_spd_bud_s))
                cap_s = max(15.0, env_spd_bud_s - score_margin_s)
                eff_wall_budget_s = min(eff_wall_budget_s, cap_s) if eff_wall_budget_s > 0.0 else cap_s
            elif math.isfinite(raw_clock_s) and os.environ.get("NANOTB_MODE") != "speedrun":
                cap_s = raw_clock_s + 480.0
                eff_wall_budget_s = min(eff_wall_budget_s, cap_s) if eff_wall_budget_s > 0.0 else cap_s
        clock_exhausted = False

        trained_entries = []
        member_summaries = []
        split_b_logits_list = []
        split_b_tgts = None
        split_b_bbytes = None
        split_b_doc_ord = None
        split_b_bytes_tot = 0

        for m_idx, m_spec in enumerate(member_specs):
            # Synchronized budget check before starting Member `m_idx`
            m_hdr_t = torch.zeros(2, dtype=torch.float32, device=device)
            if rank == 0:
                rem_clk_tot = max(0.0, raw_clock_s - float(clock.total()) - clk_res)
                el_wall_now = time.perf_counter() - t_wall0
                rem_wall_tot = (
                    max(0.0, eff_wall_budget_s - el_wall_now - post_res)
                    if eff_wall_budget_s > 0.0
                    else rem_clk_tot
                )
                rem_tot_s = min(rem_clk_tot, rem_wall_tot)
                if clock_exhausted or (int(args.max_steps) == 0 and m_idx >= 1 and rem_tot_s <= 4.0):
                    m_hdr_t[0] = 1.0
                    m_hdr_t[1] = 0.0
                else:
                    rem_frac_sum = max(1e-6, sum(float(s["frac"]) for s in member_specs[m_idx:]))
                    m_share = float(m_spec["frac"]) / rem_frac_sum
                    m_ovh = (18.0 * float(num_members_target - m_idx)) if rem_tot_s > 120.0 else 0.0
                    if int(args.max_steps) > 0:
                        m_bud_s = max(20.0, rem_tot_s)
                    else:
                        m_bud_s = max(3.0, max(3.0, rem_tot_s - m_ovh) * m_share)
                    m_hdr_t[0] = 0.0
                    m_hdr_t[1] = float(m_bud_s)
            if use_ddp:
                dist.broadcast(m_hdr_t, src=0)
            if float(m_hdr_t[0].item()) > 0.5:
                if rank == 0:
                    print(f"[member {m_idx}] skipping {m_spec['name']} (remaining budget exhausted)", flush=True)
                break
            train_budget_s = float(m_hdr_t[1].item())

            m_seed = int(m_spec["seed"])
            torch.manual_seed(m_seed)
            np.random.seed(m_seed)
            stages = list(base_stages)

            init_ckpt_loop = bool(int(args.loop_passes) > 1)
            fl_tuple = tuple(m_spec["full_layers"])
            blx_tuple = tuple(m_spec["blex_layers"])
            bnd_tuple = m_spec.get("boundary_layers", None)
            use_cd_m = bool(m_spec.get("use_canon_d", False)) and bool(canon_ok)
            use_hd_m = bool(m_spec.get("use_holo_dual", False)) and bool(holo_ok)
            ar_rst_m = bool(m_spec.get("ar_reset_boundary", False))
            L_m = int(m_spec["layers"])
            ls_m = min(int(args.loop_start), L_m)
            le_m = min(int(args.loop_end), L_m)
            mcfg = dict(
                M.CONFIG,
                vocab=int(ctok.vocab_size),
                bos_id=int(ctok.bos_id),
                eos_id=int(ctok.eos_id),
                eot_id=(-1 if eot_id_tok is None else int(eot_id_tok)),
                hidden=int(m_spec["hidden"]),
                inter=int(m_spec["inter"]),
                layers=L_m,
                heads=int(m_spec["heads"]),
                kv_heads=int(m_spec["kv_heads"]),
                head_dim=int(m_spec["head_dim"]),
                sliding_window_size=int(args.sliding_window),
                sliding_window_pattern=int(args.sliding_window_pattern),
                full_layers=(fl_tuple if len(fl_tuple) > 0 else None),
                fourier_rel_near=eff_f_near,
                fourier_rel_freqs=eff_f_freqs,
                n_layers_per_attn_res_block=int(m_spec["attn_res_block"]),
                boundary_layers=(tuple(bnd_tuple) if bnd_tuple is not None else None),
                ar_reset_boundary=ar_rst_m,
                use_holo_dual=use_hd_m,
                use_canon_d=use_cd_m,
                loop_start=ls_m,
                loop_end=le_m,
                loop_num_passes=int(args.loop_passes),
                loop_gate_rank=int(args.loop_gate_rank),
                seq_len=T_final,
                checkpoint_loop=init_ckpt_loop,
                split_ckpt_loop=bool(args.split_ckpt_loop) if init_ckpt_loop else False,
                emb_drop=float(args.emb_drop),
                indep_head=bool(args.indep_head),
                head_bias=bool(args.args_lse0),
                use_smear=bool(args.use_smear),
                use_subscale=bool(args.use_subscale),
                subscale_attn=float(args.subscale_attn),
                subscale_mlp=float(args.subscale_mlp),
                use_blexmixv=bool(args.use_blexmixv),
                blex_layers=blx_tuple,
                blex_gate_dim=int(args.blex_gate_dim),
                blex_gate_bias=float(args.blex_gate_bias),
            )
            model = M.Inkling2Mini(mcfg).to(device)
            model.init_weights(m_seed)
            if surf_rows_gpu is not None:
                model.enable_dual_surface(surf_rows_gpu)
            if b_prior is not None and model.lm_head.bias is not None:
                with torch.no_grad():
                    model.lm_head.bias.copy_(b_prior)

            m_muon_lr = float(m_spec["muon_lr"])
            m_adam_lr = float(m_spec["adam_lr"])
            opt = OZ.ShardedInklingMuonH(
                model,
                world_size=world,
                rank=rank,
                device=device,
                muon_lr=m_muon_lr,
                adam_lr=m_adam_lr,
                emb_wd=float(args.emb_wd),
                fast_adam_lr_scale=float(args.fast_adam_lr_scale),
                canon_d_lr_scale=float(args.canon_d_lr_scale),
                head_surface_rows=surf_rows_gpu,
                head_row_eq=float(args.head_row_eq),
                head_valid_vocab=valid_vocab_mask,
            )

            max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _, _) in stages)
            use_fused_ce = bool(args.smem_ce)
            smem_ok = (
                CK.verify_dense_bf16_ce(ctok.vocab_size, int(m_spec["hidden"]), device)
                if (device.type == "cuda" and use_fused_ce)
                else False
            )
            use_fused_ce = use_fused_ce and (smem_ok or device.type != "cuda")
            if device.type != "cuda":
                use_fused_ce = False
            ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
            ce_ws = (
                CK.DenseBF16CEWorkspace(
                    chunk=ce_chunk_eff,
                    vocab=int(ctok.vocab_size),
                    hidden=int(m_spec["hidden"]),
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
                mtp_mod = ToolCallMTPAdapter(int(m_spec["hidden"]), eps=float(mcfg["eps"])).to(device)
                mtp_mod.init_weights(m_seed)
                mtp_params = list(mtp_mod.parameters())
                mtp_opt = torch.optim.AdamW(
                    mtp_params,
                    lr=m_adam_lr,
                    betas=(0.9, 0.95),
                    weight_decay=0.01,
                    fused=(device.type == "cuda"),
                )
            else:
                mtp_mod = None
                mtp_params = []
                mtp_opt = None

            head_works = []
            args_stats_buf = torch.zeros(2, dtype=torch.float32, device=device)
            init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
            m_anneal_start = float(m_spec["anneal_start"])

            def compute_aux_sched(t_frac: float):
                tf = max(0.0, min(1.0, float(t_frac)))
                if tf <= m_anneal_start:
                    af_ctx = 1.0
                else:
                    apg = min(1.0, (tf - m_anneal_start) / max(1e-6, 1.0 - m_anneal_start))
                    af_ctx = 1.0 - (1.0 - float(args.anneal_min)) * apg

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
                b_head_f32 = model.lm_head.bias.detach().float() if model.lm_head.bias is not None else None

                for m_i, batch_tuple in enumerate(micro_batches):
                    ids, cu, mx, tgt, cat_tgt, valid = batch_tuple
                    vf = valid.to(torch.float32)
                    cat_idx = cat_tgt.clamp(max=19).long()
                    w_tot = w_lut.index_select(0, cat_idx) * vf
                    c_base = cat_tgt % 10
                    a_mask = ((c_base == 6) | (c_base == 7) | (c_base == 9)).to(torch.float32) * vf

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
                            b_head_f32,
                            acc_mode,
                            g_scale,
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
                            head_bias=b_head_f32,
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
                                h2, w_head_det, tgt.index_select(0, idx2 + 1), w2_sel,
                                w_mean=w_stats[1], min_denom=16.0, head_bias=b_head_f32,
                            )
                            loss_tot = loss_tot + float(lam2) * l2
                        if idx3 is not None and lam3 > 0.0:
                            h3 = mtp_mod.head3(
                                h.index_select(0, idx3),
                                emb_w_det.index_select(0, tgt.index_select(0, idx3)),
                                emb_w_det.index_select(0, tgt.index_select(0, idx3 + 1)),
                            )
                            l3, _, _ = chunked_weighted_ce(
                                h3, w_head_det, tgt.index_select(0, idx3 + 2), w3_sel,
                                w_mean=w_stats[2], min_denom=16.0, head_bias=b_head_f32,
                            )
                            loss_tot = loss_tot + float(lam3) * l3

                    (loss_tot * g_scale if ga > 1 else loss_tot).backward()
                    loss_main_acc = loss_main_acc + loss_main.detach() * g_scale

                if mtp_active and mtp_opt is not None:
                    if use_ddp:
                        for mp_p in mtp_params:
                            if mp_p.grad is not None:
                                dist.all_reduce(mp_p.grad, op=dist.ReduceOp.AVG)
                    adamc_wd = 0.01 * (float(adam_lr_cur) / max(1e-8, m_adam_lr))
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

            # Per-member 3-tier CUDA peak HBM preflight (run outside `clock.start()`)
            preflight_info = {"status": "cpu_skip"}
            if device.type == "cuda":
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

            m_win_alpha = float(m_spec["win_prop_alpha"])
            m_ex_start = float(m_spec["extra_start_frac"])
            m_ex_end = float(m_spec["extra_end_frac"])
            pack_phase = {"cool": False}

            def pack_fn(T_stage: int, ep: int):
                is_c = bool(pack_phase["cool"])
                return pack_epoch_bins(
                    offs,
                    T_stage,
                    world,
                    resampler,
                    shs_arr,
                    ctx_warmup=int(args.ctx_warmup),
                    one_win_per_sess=bool(args.one_win_per_sess),
                    arg_blk_cs=arg_blk_cs,
                    argdense_k=(int(args.argdense_k_cool) if is_c else int(args.argdense_k)),
                    win_sample_mode=str(args.win_sample_mode),
                    win_prop_alpha=m_win_alpha,
                    res0_keep_override=(float(args.res0_keep_cool) if is_c else None),
                    epoch=ep,
                    seed=m_seed,
                )

            epoch_cache = {}
            for T_s, _, _, _ in stages:
                if (T_s, 0) not in epoch_cache:
                    epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)
            if (T_final, 0) not in epoch_cache:
                epoch_cache[(T_final, 0)] = pack_fn(T_final, 0)
            prim_ep_toks = max(1.0, float(len(epoch_cache[(T_final, 0)])) * float(T_final))

            def _est_proj_prim_epochs(steps_done: int, el_done: float, tot_toks_done: int, bud_s: float) -> float:
                if int(args.max_steps) > 0:
                    est_tot = float(int(args.max_steps)) * float(T_final * B_final)
                elif steps_done >= 8 and el_done >= 2.0:
                    est_tot = (float(tot_toks_done) / el_done) * max(3.0, float(bud_s))
                else:
                    init_tps = (560000.0 if eff_f_near > 0 else 360000.0) if device.type == "cuda" else 4000.0
                    est_tot = init_tps * max(3.0, float(bud_s))
                return est_tot / prim_ep_toks

            cur_stage = 0
            cur_T, cur_B, cur_ga, cur_end_frac = stages[0]
            base_bt = float(max(1, cur_T * cur_B * cur_ga))
            cur_batch_mult = 1.0
            init_proj_ep = _est_proj_prim_epochs(0, 0.0, 0, train_budget_s)
            p_t0_init, p_t1_init = compute_extra_probs(
                extra_mode,
                0.0,
                m_ex_start,
                m_ex_end,
                proj_prim_epochs=init_proj_ep,
                e_lo=float(args.extra_e_lo),
                e_hi=float(args.extra_e_hi),
            )
            loader = StageLoader(
                toks,
                cats_mmap,
                offs,
                cur_T,
                cur_B,
                rank,
                world,
                m_seed + 1000,
                int(ctok.eos_id),
                epoch_cache,
                pack_fn,
                start_ep=0,
                start_frac=0.0,
                extra_pool=extra_pool,
                p_t0=p_t0_init,
                p_t1=p_t1_init,
                canon_lut=tagger.canon_lut,
                pin_memory=(device.type == "cuda"),
            )
            next_batch = loader.next(device)

            if rank == 0:
                pc = model.param_counts()
                print(
                    f"[member {m_idx}/{num_members_target}: {m_spec['name']}] seed={m_seed} bud={train_budget_s:.1f}s "
                    f"L={mcfg['layers']} D={mcfg['hidden']} I={mcfg['inter']} H={mcfg['heads']}/{mcfg['kv_heads']} "
                    f"bnd={mcfg['boundary_layers'] or mcfg['n_layers_per_attn_res_block']} ar_rst={ar_rst_m} full={mcfg['full_layers']} "
                    f"holo={use_hd_m} canon_d={use_cd_m} blex_n={len(blx_tuple)} pad_frac={opt.pad_frac:.6f} "
                    f"params={pc['total_params']/1e6:.2f}M(non_emb={pc['non_embed_params']/1e6:.2f}M) "
                    f"lr=({m_muon_lr},{m_adam_lr}) ex=({m_ex_start:.2f}->{m_ex_end:.2f}) alpha={m_win_alpha} "
                    f"preflight={preflight_info} proj_ep={init_proj_ep:.2f}",
                    flush=True,
                )

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            if use_ddp:
                dist.barrier()

            t_train0 = time.perf_counter()
            step = 0
            stage_steps = 0
            stage_micro_steps = 0
            tot_tokens_seen = 0
            ctrl_t = torch.zeros(3, dtype=torch.float32, device=device)
            log_every = max(1, int(args.log_every))
            loss_ema = None
            did_cool_switch = False
            did_mid_probe = False
            probe_mid_bpb = None
            probe_trigger_s = min(float(args.probe_1h_s), 0.50 * train_budget_s) if train_budget_s >= 1800.0 else 0.0

            while True:
                if rank == 0:
                    try:
                        el = time.perf_counter() - t_train0
                        if clock_exhausted:
                            stop_flag = 1.0
                            tf = 1.0
                        elif int(args.max_steps) > 0:
                            tf = min(1.0, float(step) / max(1.0, float(args.max_steps)))
                            stop_flag = 1.0 if (step >= int(args.max_steps) or el >= train_budget_s) else 0.0
                        else:
                            tf = min(1.0, el / max(1.0, train_budget_s))
                            rem_clock_s = raw_clock_s - float(clock.total())
                            el_wall_cur = time.perf_counter() - t_wall0
                            rem_wall_s = (
                                (eff_wall_budget_s - el_wall_cur)
                                if eff_wall_budget_s > 0.0
                                else rem_clock_s
                            )
                            stop_flag = 1.0 if (el >= train_budget_s or rem_clock_s <= clk_res or rem_wall_s <= post_res) else 0.0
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

                proj_ep_cur = _est_proj_prim_epochs(step, el_s, tot_tokens_seen, train_budget_s)
                cool_switch_frac = min(0.78, max(0.60, m_ex_end))
                if (not did_cool_switch) and t_frac >= cool_switch_frac:
                    did_cool_switch = True
                    pack_phase["cool"] = True
                    cur_ep_keep = loader._cur_ep if loader is not None else 0
                    for k_ec in list(epoch_cache.keys()):
                        if k_ec[1] > cur_ep_keep:
                            del epoch_cache[k_ec]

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
                        extra_mode,
                        t_frac,
                        m_ex_start,
                        m_ex_end,
                        proj_prim_epochs=proj_ep_cur,
                        e_lo=float(args.extra_e_lo),
                        e_hi=float(args.extra_e_hi),
                    )
                    loader = StageLoader(
                        toks,
                        cats_mmap,
                        offs,
                        cur_T,
                        cur_B,
                        rank,
                        world,
                        m_seed + 1000 + cur_stage * 17,
                        int(ctok.eos_id),
                        epoch_cache,
                        pack_fn,
                        start_ep=cur_ep,
                        start_frac=cur_efrac,
                        extra_pool=extra_pool,
                        p_t0=pt0_s,
                        p_t1=pt1_s,
                        canon_lut=tagger.canon_lut,
                        pin_memory=(device.type == "cuda"),
                    )
                    next_batch = loader.next(device)
                    if rank == 0:
                        print(
                            f"[m{m_idx} stage->{cur_stage+1}] step={step} t_frac={t_frac:.3f} T={cur_T} B={cur_B} ga={cur_ga} "
                            f"cursor=(ep={cur_ep},frac={cur_efrac:.3f}) proj_ep={proj_ep_cur:.2f} prev_bins={ex_counts_prev}",
                            flush=True,
                        )

                pt0_cur, pt1_cur = compute_extra_probs(
                    extra_mode,
                    t_frac,
                    m_ex_start,
                    m_ex_end,
                    proj_prim_epochs=proj_ep_cur,
                    e_lo=float(args.extra_e_lo),
                    e_hi=float(args.extra_e_hi),
                )
                loader.set_extra_probs(pt0_cur, pt1_cur)

                micro_batches = []
                for _ in range(cur_ga):
                    micro_batches.append(next_batch)
                    next_batch = loader.next(device)

                muon_lr_cur, adam_lr_cur, fball_cur, mom_cd_cur = clock_wsd_schedule(
                    step,
                    t_frac,
                    m_muon_lr,
                    m_adam_lr,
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
                if not clock.stop():
                    clock_exhausted = True
                step += 1
                stage_steps += 1
                stage_micro_steps += cur_ga
                tot_tokens_seen += cur_T * cur_B * cur_ga

                if bool(args.use_swa) and t_frac >= float(args.swa_start) and (step % max(1, int(args.swa_every)) == 0):
                    opt.update_swa()
                if bool(args.use_pema) and t_frac >= float(args.pema_start) and (step % max(1, int(args.pema_every)) == 0):
                    opt.update_pema(gamma=float(args.pema_gamma))

                if do_log and rank == 0:
                    try:
                        lv = float(loss_t.item())
                        loss_ema = lv if loss_ema is None else (0.9 * loss_ema + 0.1 * lv)
                        a_cnt = float(args_stats_buf[1].item())
                        a_nll_m = float(args_stats_buf[0].item() / max(1.0, a_cnt))
                        tok_s = float(tot_tokens_seen) / max(1e-3, time.perf_counter() - t_train0)
                        sh_rdy = extra_pool.shard_counts() if extra_pool is not None else (0, 0)
                        print(
                            f"[m{m_idx} step {step:5d}] tf={t_frac:.3f} el={el_s:.1f}s/{train_budget_s:.0f}s "
                            f"S{cur_stage+1}({cur_T}x{cur_B}xga{cur_ga}) loss={lv:.4f}(ema={loss_ema:.4f}) "
                            f"args_nll={a_nll_m:.4f} lr=({muon_lr_cur:.5f},{adam_lr_cur:.5f}) fb={fball_cur:.3f} "
                            f"gn=({gn_info.get('gnorm_muon', 0.0):.2f},{gn_info.get('gnorm_head', 0.0):.2f}) "
                            f"swa={opt.swa_count} pema={opt.pema_count} "
                            f"ex=({loader.ex_t0_cnt},{loader.ex_t1_cnt}/{loader.core_cnt},sh={sh_rdy}) "
                            f"tok/s={tok_s/1e3:.1f}K",
                            flush=True,
                        )
                    except Exception as log_exc:
                        print(f"[m{m_idx} step {step:5d}] log_warn={log_exc!r}", flush=True)

                if (not did_mid_probe) and probe_trigger_s > 0.0 and el_s >= probe_trigger_s and len(val_docs_a) > 0:
                    did_mid_probe = True
                    try:
                        t_p1 = time.perf_counter()
                        with torch.no_grad():
                            p1_bpb, p1_bytes = eval_static_val_bpb(
                                model, ctok, toks, cats_mmap, offs, val_docs_a,
                                device, rank, world, use_ddp,
                                seq_len=T_final, fixed_N_loc=max_local_toks, max_wins=16,
                                w_eval_override=opt.head_act.detach(),
                            )
                        probe_mid_bpb = round(float(p1_bpb), 6)
                        if rank == 0:
                            print(
                                f"[m{m_idx} mid-probe] step={step} el={el_s:.1f}s tf={t_frac:.3f} val_splitA_bpb={p1_bpb:.5f} "
                                f"bytes={p1_bytes} dt={time.perf_counter()-t_p1:.2f}s",
                                flush=True,
                            )
                    except Exception as p1_exc:
                        if rank == 0:
                            print(f"[m{m_idx} mid-probe] warn={p1_exc!r}", flush=True)

            if loader is not None:
                final_bin_counts = (loader.core_cnt, loader.ex_t0_cnt, loader.ex_t1_cnt)
                loader.stop()
                loader = None
            else:
                final_bin_counts = (0, 0, 0)

            if bool(args.use_swa) and opt.swa_count == 0 and step >= 2:
                opt.update_swa()
            if bool(args.use_pema) and opt.pema_count == 0 and step >= 2:
                opt.update_pema(gamma=float(args.pema_gamma))

            # Member Post-Loop Split-A 6-Way Checkpoint Tournament (`{raw_final, plain_swa, sph_swa, sph_blend50, sph_pema, half_pema}`, `1e-4` margin)
            t_post0 = time.perf_counter()
            eval_mw = int(args.eval_max_wins)
            opt.sync_fp32_to_model()
            cand_scores = {}
            raw_bpb, val_a_bytes = eval_static_val_bpb(
                model, ctok, toks, cats_mmap, offs, val_docs_a, device, rank, world, use_ddp,
                seq_len=T_final, fixed_N_loc=max_local_toks, max_wins=eval_mw,
            )
            cand_scores["raw_final"] = round(raw_bpb, 6)
            best_name = "raw_final"
            best_bpb = raw_bpb - 1e-4

            if opt.swa_count > 0:
                if opt.sync_swa_to_model(spherical=False):
                    bpb_pswa, _ = eval_static_val_bpb(
                        model, ctok, toks, cats_mmap, offs, val_docs_a, device, rank, world, use_ddp,
                        seq_len=T_final, fixed_N_loc=max_local_toks, max_wins=eval_mw,
                    )
                    cand_scores["plain_swa"] = round(bpb_pswa, 6)
                    if bpb_pswa < best_bpb:
                        best_bpb = bpb_pswa
                        best_name = "plain_swa"
                if opt.sync_swa_to_model(spherical=True):
                    bpb_sswa, _ = eval_static_val_bpb(
                        model, ctok, toks, cats_mmap, offs, val_docs_a, device, rank, world, use_ddp,
                        seq_len=T_final, fixed_N_loc=max_local_toks, max_wins=eval_mw,
                    )
                    cand_scores["sph_swa"] = round(bpb_sswa, 6)
                    if bpb_sswa < best_bpb:
                        best_bpb = bpb_sswa
                        best_name = "sph_swa"
                if opt.sync_half_swa_to_model(spherical=True):
                    bpb_bswa, _ = eval_static_val_bpb(
                        model, ctok, toks, cats_mmap, offs, val_docs_a, device, rank, world, use_ddp,
                        seq_len=T_final, fixed_N_loc=max_local_toks, max_wins=eval_mw,
                    )
                    cand_scores["sph_blend50"] = round(bpb_bswa, 6)
                    if bpb_bswa < best_bpb:
                        best_bpb = bpb_bswa
                        best_name = "sph_blend50"

            if opt.pema_count > 0:
                if opt.sync_pema_to_model(spherical=True):
                    bpb_pema, _ = eval_static_val_bpb(
                        model, ctok, toks, cats_mmap, offs, val_docs_a, device, rank, world, use_ddp,
                        seq_len=T_final, fixed_N_loc=max_local_toks, max_wins=eval_mw,
                    )
                    cand_scores["sph_pema"] = round(bpb_pema, 6)
                    if bpb_pema < best_bpb:
                        best_bpb = bpb_pema
                        best_name = "sph_pema"
                if opt.sync_half_pema_to_model(spherical=True):
                    bpb_hpema, _ = eval_static_val_bpb(
                        model, ctok, toks, cats_mmap, offs, val_docs_a, device, rank, world, use_ddp,
                        seq_len=T_final, fixed_N_loc=max_local_toks, max_wins=eval_mw,
                    )
                    cand_scores["half_pema"] = round(bpb_hpema, 6)
                    if bpb_hpema < best_bpb:
                        best_bpb = bpb_hpema
                        best_name = "half_pema"

            if best_name == "raw_final":
                best_bpb = raw_bpb

            win_box = [best_name if rank == 0 else None]
            if use_ddp:
                dist.broadcast_object_list(win_box, src=0)
            chosen_ckpt = win_box[0] or "raw_final"
            if chosen_ckpt == "plain_swa":
                opt.sync_swa_to_model(spherical=False)
            elif chosen_ckpt == "sph_swa":
                opt.sync_swa_to_model(spherical=True)
            elif chosen_ckpt == "sph_blend50":
                opt.sync_half_swa_to_model(spherical=True)
            elif chosen_ckpt == "sph_pema":
                opt.sync_pema_to_model(spherical=True)
            elif chosen_ckpt == "half_pema":
                opt.sync_half_pema_to_model(spherical=True)
            else:
                opt.restore_final_to_model()

            # Fold 4-channel `DualSurface` into `embed.weight` & `lm_head.weight` (`0.000 s` eval cost)
            model.fold_dual_surface_()

            seen_mw = eval_mw if eval_mw > 0 else (16 if num_members_target >= 2 else 0)
            seen_train_bpb, seen_bytes = eval_static_val_bpb(
                model, ctok, toks, cats_mmap, offs, seen_train_probe, device, rank, world, use_ddp,
                seq_len=T_final, fixed_N_loc=max_local_toks, max_wins=seen_mw,
            )

            if num_members_target == 1:
                best_alpha = 1.0
                best_beta = 1.0
                cal_single_info = {"mode": "disabled", "alpha": 1.0, "beta": 1.0}
                val_b_bpb = best_bpb
                val_b_bytes = 0
                if len(val_docs_b) > 0:
                    z_b1, tg_b1, bb_b1, do_b1, base_b1_bpb, val_b_bytes = collect_split_b_member_logits(
                        model, ctok, toks, cats_mmap, offs, val_docs_b,
                        device, rank, world, use_ddp,
                        seq_len=T_final, fixed_N_loc=max_local_toks, max_wins=eval_mw,
                    )
                    val_b_bpb = float(base_b1_bpb)
                    if bool(args.temp_cal):
                        best_alpha, best_beta, val_b_bpb, cal_single_info = calibrate_single_2dlp_split_b(
                            z_b1, tg_b1, bb_b1, do_b1, model.lm_head.bias, device, rank, use_ddp
                        )
                        if abs(best_alpha - 1.0) > 1e-6 or abs(best_beta - 1.0) > 1e-6:
                            with torch.no_grad():
                                model.lm_head.weight.mul_(best_alpha)
                                if model.lm_head.bias is not None:
                                    model.lm_head.bias.mul_(best_beta)
                    del z_b1, tg_b1, bb_b1, do_b1
                best_tau = round(1.0 / max(1e-6, best_alpha), 5)
                post_s = time.perf_counter() - t_post0
                mem_gap_bpb = val_b_bpb - seen_train_bpb
                if rank == 0:
                    try:
                        _save_inkling_dir(args.out, model, device)
                        ctok.save(tok_saved_path)
                        member_summaries.append(
                            {
                                "name": m_spec["name"],
                                "steps": int(step),
                                "total_tokens": int(tot_tokens_seen),
                                "post_loop_s": round(post_s, 2),
                                "probe_mid_bpb": probe_mid_bpb,
                                "chosen_ckpt": chosen_ckpt,
                                "split_a_scores": cand_scores,
                                "split_a_bytes": int(val_a_bytes),
                                "best_tau": round(best_tau, 4),
                                "cal_2d_lp": cal_single_info,
                                "val_split_b_bpb": round(val_b_bpb, 6),
                                "split_b_bytes": int(val_b_bytes),
                                "seen_train_bpb": round(seen_train_bpb, 6),
                                "mem_gap_bpb": round(mem_gap_bpb, 6),
                                "bin_counts_core_t0_t1": [int(x) for x in final_bin_counts],
                                "preflight": preflight_info,
                            }
                        )
                        print(
                            f"[m0 post-loop] ckpt={chosen_ckpt} scores={cand_scores} cal={cal_single_info} "
                            f"val_splitB_bpb={val_b_bpb:.5f} mem_gap={mem_gap_bpb:+.5f} post_s={post_s:.1f}s",
                            flush=True,
                        )
                        sv_m_box = [None]
                    except Exception as sv_m_exc:
                        traceback.print_exc()
                        sv_m_box = [repr(sv_m_exc)]
                else:
                    sv_m_box = [None]
                if use_ddp:
                    dist.broadcast_object_list(sv_m_box, src=0)
                if sv_m_box[0] is not None:
                    raise RuntimeError(f"Single-member save failed: {sv_m_box[0]}")
            else:
                # Cache Split-B `<tool_args>` BF16 logits (`~40 MiB/rank` in CPU RAM) before freeing member
                val_b_bpb = best_bpb
                if len(val_docs_b) > 0:
                    z_b, tg_b, bb_b, do_b, bpb_b_m, tot_bb = collect_split_b_member_logits(
                        model, ctok, toks, cats_mmap, offs, val_docs_b,
                        device, rank, world, use_ddp,
                        seq_len=T_final, fixed_N_loc=max_local_toks, max_wins=eval_mw,
                    )
                    split_b_logits_list.append(z_b)
                    if split_b_tgts is None:
                        split_b_tgts = tg_b
                        split_b_bbytes = bb_b
                        split_b_doc_ord = do_b
                        split_b_bytes_tot = int(tot_bb)
                    val_b_bpb = float(bpb_b_m)
                post_s = time.perf_counter() - t_post0
                mem_gap_bpb = val_b_bpb - seen_train_bpb

                if rank == 0:
                    try:
                        m_out_dir = os.path.join(args.out, m_spec["subdir"])
                        _save_inkling_dir(m_out_dir, model, device)
                        trained_entries.append(
                            {
                                "name": m_spec["name"],
                                "subdir": m_spec["subdir"],
                                "num_passes": int(args.loop_passes),
                            }
                        )
                        k_cur = len(trained_entries)
                        # Rolling crash-safe `ensemble.json` + root `config.json` after every member completes
                        _write_ensemble_manifest(
                            args.out,
                            trained_entries,
                            [1.0 / k_cur] * k_cur,
                            [1.0] * k_cur,
                            0.0,
                            T_final,
                            int(ctok.vocab_size),
                            int(ctok.bos_id),
                            int(ctok.eos_id),
                        )
                        member_summaries.append(
                            {
                                "name": m_spec["name"],
                                "subdir": m_spec["subdir"],
                                "steps": int(step),
                                "total_tokens": int(tot_tokens_seen),
                                "post_loop_s": round(post_s, 2),
                                "probe_mid_bpb": probe_mid_bpb,
                                "chosen_ckpt": chosen_ckpt,
                                "split_a_scores": cand_scores,
                                "split_a_bytes": int(val_a_bytes),
                                "val_split_b_bpb_tau1": round(val_b_bpb, 6),
                                "seen_train_bpb": round(seen_train_bpb, 6),
                                "mem_gap_bpb": round(mem_gap_bpb, 6),
                                "bin_counts_core_t0_t1": [int(x) for x in final_bin_counts],
                                "preflight": preflight_info,
                            }
                        )
                        print(
                            f"[m{m_idx} post-loop] ckpt={chosen_ckpt} splitA={cand_scores} "
                            f"splitB_tau1={val_b_bpb:.5f} mem_gap={mem_gap_bpb:+.5f} post_s={post_s:.1f}s",
                            flush=True,
                        )
                        sv_m_box = [None]
                    except Exception as sv_m_exc:
                        traceback.print_exc()
                        sv_m_box = [repr(sv_m_exc)]
                else:
                    sv_m_box = [None]
                if use_ddp:
                    dist.broadcast_object_list(sv_m_box, src=0)
                if sv_m_box[0] is not None:
                    raise RuntimeError(f"Member {m_idx} save failed: {sv_m_box[0]}")

            # Free GPU HBM before constructing next member
            del model, opt, ce_ws, mtp_mod, mtp_opt, epoch_cache, head_works, args_stats_buf
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.synchronize(device)
            if use_ddp:
                dist.barrier()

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

        # 5. Final 2-Stage Session-Disjoint 2-Fold OOS Split-B Ensemble Calibration (`weights`, `inv_temps`, `beta_geo`)
        ens_cal_info = None
        k_done_box = [len(trained_entries) if rank == 0 else 0]
        if use_ddp:
            dist.broadcast_object_list(k_done_box, src=0)
        k_done = int(k_done_box[0])

        if num_members_target >= 2 and k_done >= 1:
            init_w_cal = [float(s["frac"]) for s in member_specs[:k_done]]
            if k_done >= 2 and bool(args.temp_cal) and len(split_b_logits_list) == k_done and split_b_bytes_tot > 0:
                t_cal0 = time.perf_counter()
                cal_w, cal_it, cal_bg, ens_cal_info = calibrate_ensemble_split_b(
                    split_b_logits_list,
                    split_b_tgts,
                    split_b_bbytes,
                    split_b_doc_ord,
                    init_w_cal,
                    device,
                    rank,
                    use_ddp,
                )
                ens_cal_info["cal_s"] = round(time.perf_counter() - t_cal0, 2)
            else:
                w_s0 = max(1e-12, sum(init_w_cal))
                cal_w = [w / w_s0 for w in init_w_cal]
                cal_it = [1.0] * k_done
                cal_bg = 0.0
                ens_cal_info = {
                    "weights": cal_w,
                    "inv_temps": cal_it,
                    "beta_geo": cal_bg,
                    "cal_bpb": (member_summaries[0]["val_split_b_bpb_tau1"] if member_summaries else 0.0),
                }

        split_b_logits_list.clear()
        gc.collect()

        if rank == 0:
            try:
                ctok.save(tok_saved_path)
                if num_members_target >= 2 and k_done >= 1:
                    _write_ensemble_manifest(
                        args.out,
                        trained_entries,
                        cal_w,
                        cal_it,
                        cal_bg,
                        T_final,
                        int(ctok.vocab_size),
                        int(ctok.bos_id),
                        int(ctok.eos_id),
                    )
                    print(
                        f"[ensemble-cal] K={k_done} weights={[round(w, 4) for w in cal_w]} "
                        f"inv_temps={[round(t, 4) for t in cal_it]} beta_geo={cal_bg:.3f} info={ens_cal_info}",
                        flush=True,
                    )
                tot_steps_all = sum(int(m.get("steps", 0)) for m in member_summaries)
                tot_toks_all = sum(int(m.get("total_tokens", 0)) for m in member_summaries)
                final_val_bpb = (
                    float(ens_cal_info.get("cal_bpb", 0.0))
                    if ens_cal_info is not None
                    else float(member_summaries[0].get("val_split_b_bpb", 0.0) if member_summaries else 0.0)
                )
                summary = {
                    "num_members_target": int(num_members_target),
                    "num_members_trained": int(k_done if num_members_target >= 2 else len(member_summaries)),
                    "total_steps": int(tot_steps_all),
                    "total_tokens": int(tot_toks_all),
                    "clock_used_s": round(float(clock.total()), 2),
                    "total_wall_s": round(time.perf_counter() - t_wall0, 2),
                    "val_split_b_bpb": round(final_val_bpb, 6),
                    "split_b_bytes": int(split_b_bytes_tot if num_members_target >= 2 else (member_summaries[0].get("split_b_bytes", 0) if member_summaries else 0)),
                    "ensemble_calibration": ens_cal_info,
                    "members": member_summaries,
                    "extra_mode": extra_mode,
                }
                with open(os.path.join(args.out, "train_summary.json"), "w", encoding="utf-8") as f:
                    json.dump(summary, f, indent=2)
                save_bcast = [None]
            except Exception as sv_exc:
                traceback.print_exc()
                save_bcast = [repr(sv_exc)]
        else:
            save_bcast = [None]

        if use_ddp:
            dist.broadcast_object_list(save_bcast, src=0)
        if save_bcast[0] is not None:
            raise RuntimeError(f"Rank-0 final summary save failed: {save_bcast[0]}")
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
        if rank == 0 and src_fallback_dir and os.path.isdir(src_fallback_dir):
            shutil.rmtree(src_fallback_dir, ignore_errors=True)
        if use_ddp and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()




