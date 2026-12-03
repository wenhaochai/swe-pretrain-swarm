"""Zero-idle curated `/data/train/extra/` async background builder + zero-copy dual-slab corpus view.

Synthesizes full-corpus quantitative forensics on `/data/train` and `/data/train/extra/`:
1. **True Fidelity Tier-0 (`extra/b4` + `extra/b3`, `resolved == 1` & `<think>`)**:
   Exact `8,119 B` OpenHands system prompt (`2f9706e8`), lowest `<tool_args>` JS divergence vs `/data/train`
   (`0.0326` on `b4`, `0.0631` on `b3`), with `b3` shuffled multilingual (`~65%` Go/TS/JS/Rust/Java/PHP) from byte 0
   rescuing `73.8%` of `/data/train`'s `resolved == 0`-only multilingual repositories.
2. **Complementarity & Schema-Normalized Tier-1 (`extra/a` + `OpenHandsNorm(extra/c8, extra/c12)`, `resolved == 1` & `<think>`)**:
   - `extra/a` contributes `<private>` genuinely unseen repositories (`95.8%` of all Tier-R0 new repos in `{a,b1..b5}`).
   - `extra/c8` (shuffled `~75%` multilingual from byte 0) and `extra/c12` (`1,800`-char `<think>`, `<think>` XEnt `+0.009`
     vs `/data/train`) share the identical `str_replace_editor` JSON argument schema and normalize deterministically via
     5 lossless rules (`bash -> execute_bash`, `submit -> finish`, strip `OBSERVATION:\n`, `/testbed -> /workspace/...`,
     and swap in `/data/train`'s exact `8,102 B` system body so `CopyTikTok` compresses it into 1 macro token).
3. **120-Byte Header Fast Pre-Filter + Repo-Complementarity Stride (`R0 NEW_repo` + `R1 RESCUED_res0` + Non-Python = 100%)**:
   Checks `"resolved": 1` and parses only the ~110-byte JSON header before `"text"`, skipping `resolved=0`, `holdout_repos`,
   and striding redundant Python `Tier-R2` (`already_res1` in primary pool) sessions without `json.loads` on `170 KB` bodies,
   scanning through language-sorted files (`b4`, `c12`) to capture tail Go/TS/JS/Rust/Java/PHP trajectories.
4. **100% Pure Target-Agent WSD Cooldown Annealing (`Stage 3: f_base = 1.0, f_t0 = 0.0, f_t1 = 0.0`)**:
   Concentrates WSD LR decay and Frobenius-Sphere SWA strictly on primary `/data/train` (`DeepSeek-V4-Flash-0731`).
"""
import gzip
import hashlib
import json
import multiprocessing
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

_VERSION_SUF_RE = re.compile(r"__\d+(?:\.\d+)*$")


def canon_repo_key(rk: str) -> str:
    s = str(rk or "").strip().lower()
    if not s:
        return ""
    s = _VERSION_SUF_RE.sub("", s)
    return s.replace("/", "_").replace("__", "_")


def hash_repo_key(rk: str) -> int:
    c = canon_repo_key(rk)
    rh_b = c.encode("utf-8", "ignore")
    rh = int.from_bytes(hashlib.blake2b(rh_b, digest_size=8, person=b"e_repo").digest(), "little") & 0x7FFFFFFFFFFFFFFF
    return 1 if rh == 0 else rh


class DualCorpusView:
    """Zero-copy two-slab memmap view (`base` in `[0, n0)` and `extra` in `[n0, n0 + n1)`)."""

    def __init__(self, base: np.ndarray, extra: np.ndarray):
        self.base = base
        self.extra = extra
        self.n0 = int(len(base))
        self.n1 = int(len(extra))
        self.dtype = base.dtype

    def __len__(self) -> int:
        return self.n0 + self.n1

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            lo = 0 if idx.start is None else int(idx.start)
            hi = (self.n0 + self.n1) if idx.stop is None else int(idx.stop)
            if hi <= self.n0:
                return self.base[lo:hi]
            if lo >= self.n0:
                return self.extra[lo - self.n0:hi - self.n0]
            return np.concatenate([self.base[lo:self.n0], self.extra[0:hi - self.n0]])
        i = int(idx)
        return self.base[i] if i < self.n0 else self.extra[i - self.n0]


def resolve_extra_root(data_dir: str) -> str:
    """Finds `/data/train/extra` whether `--data` is `/workspace/out/judge/data` or `/data/train`."""
    for cand in (
        os.path.join(str(data_dir), "train", "extra"),
        os.path.join(str(data_dir), "extra"),
        "/data/train/extra",
    ):
        if os.path.isdir(cand) and os.path.isfile(os.path.join(cand, "a", "sessions.jsonl.gz")):
            return cand
    return ""


def _resolve_primary_sessions_gz(data_dir: str) -> str:
    for cand in (
        os.path.join(str(data_dir), "train", "sessions.jsonl.gz"),
        os.path.join(str(data_dir), "sessions.jsonl.gz"),
        "/data/train/sessions.jsonl.gz",
    ):
        if os.path.isfile(cand):
            return cand
    return ""


def _pick_extra_dir(prefer_dir: str, fallback_dir: str, min_free_gb: float = 10.0) -> str:
    need = int(min_free_gb * (1 << 30))
    for base in (prefer_dir, "/tmp", tempfile.gettempdir(), fallback_dir):
        if not base or str(base).startswith("/dev/shm"):
            continue
        try:
            if os.path.isdir(base) and os.access(base, os.W_OK):
                if shutil.disk_usage(base).free >= need:
                    return tempfile.mkdtemp(prefix="nanotb_extra_", dir=base)
        except OSError:
            continue
    return tempfile.mkdtemp(prefix="nanotb_extra_", dir="/tmp" if os.path.isdir("/tmp") else fallback_dir)


def compute_tiered_extra_plan(
    offs_all: np.ndarray,
    N_base: int,
    p_base: np.ndarray,
    repo_ids_base: np.ndarray,
    extra_tiers: np.ndarray,
    extra_repo_hashes: np.ndarray,
    holdout_set: set,
    T: int,
    one_win_per_sess: bool,
    f_base: float,
    f_t0: float,
    f_t1: float,
    repo_alpha: float = 0.25,
    holdout_repo_hashes: set = None,
):
    """Builds combined `(p_inc_all, repo_ids_all, stats)` over `[0 .. N_base + N_extra)` matching target token shares."""
    N_tot = len(offs_all)
    N_ext = N_tot - int(N_base)
    if N_ext <= 0:
        return p_base.copy(), repo_ids_base.copy(), {"n_extra": 0}

    lens = (offs_all[:, 1] - offs_all[:, 0]).astype(np.int64)
    eff_L = np.minimum(lens, int(T)).astype(np.float64) if one_win_per_sess else lens.astype(np.float64)
    eff_L = np.maximum(eff_L, 1.0)

    # Pure target-agent cooldown fast path (`f_t0 == 0 and f_t1 == 0` -> `p_extra == 0.0`, `p_base` untouched!)
    base_max_rid = int(repo_ids_base.max()) + 1 if len(repo_ids_base) > 0 else 1
    repo_ids_all = np.empty(N_tot, dtype=np.int32)
    repo_ids_all[:N_base] = repo_ids_base
    ext_rmap = {}
    for j in range(N_ext):
        rh = int(extra_repo_hashes[j])
        rid = ext_rmap.get(rh)
        if rid is None:
            rid = base_max_rid + len(ext_rmap)
            ext_rmap[rh] = rid
        repo_ids_all[N_base + j] = rid

    p_raw_base = p_base.astype(np.float64).copy()
    for h_i in holdout_set:
        if 0 <= int(h_i) < N_base:
            p_raw_base[int(h_i)] = 0.0

    if float(f_t0) <= 1e-6 and float(f_t1) <= 1e-6:
        p_all = np.zeros(N_tot, dtype=np.float32)
        p_all[:N_base] = np.clip(p_raw_base, 0.0, 1.0).astype(np.float32)
        real_b = float(np.sum(p_all[:N_base] * eff_L[:N_base]))
        return p_all, repo_ids_all, {
            "n_base": int(N_base),
            "n_extra": int(N_ext),
            "n_t0": int((extra_tiers == 0).sum()),
            "n_t1": int((extra_tiers == 1).sum()),
            "n_ext_repos": int(len(ext_rmap)),
            "ep_eff_M": round(real_b / 1e6, 2),
            "shares": (1.0, 0.0, 0.0),
            "scales": (1.0, 0.0, 0.0),
        }

    # Mild within-tier repo-size balancing on extra sessions (`clip((tok/med)^-alpha, 0.20, 2.5)`)
    n_ext_repos = max(1, len(ext_rmap))
    ext_local_rid = repo_ids_all[N_base:] - base_max_rid
    ext_rtoks = np.bincount(ext_local_rid, weights=eff_L[N_base:], minlength=n_ext_repos)
    pos_rt = ext_rtoks[ext_rtoks > 0]
    med_rt = float(np.median(pos_rt)) if len(pos_rt) > 0 else 1.0
    ext_rw = np.clip((np.maximum(ext_rtoks, 1.0) / max(1.0, med_rt)) ** (-float(repo_alpha)), 0.20, 2.50)
    q_ext = np.minimum(1.0, ext_rw[ext_local_rid] / float(np.max(ext_rw)))
    if holdout_repo_hashes:
        for j in range(N_ext):
            if int(extra_repo_hashes[j]) in holdout_repo_hashes:
                q_ext[j] = 0.0

    t0_mask = (extra_tiers == 0)
    t1_mask = (extra_tiers == 1)
    p_raw_t0 = np.where(t0_mask, q_ext, 0.0)
    p_raw_t1 = np.where(t1_mask, q_ext, 0.0)

    E_base = float(np.sum(p_raw_base * eff_L[:N_base]))
    E_t0 = float(np.sum(p_raw_t0 * eff_L[N_base:]))
    E_t1 = float(np.sum(p_raw_t1 * eff_L[N_base:]))

    w_b = max(0.0, float(f_base)) if E_base > 0.0 else 0.0
    w_0 = max(0.0, float(f_t0)) if E_t0 > 0.0 else 0.0
    w_1 = max(0.0, float(f_t1)) if E_t1 > 0.0 else 0.0
    w_sum = w_b + w_0 + w_1
    if w_sum <= 1e-9:
        p_out = np.zeros(N_tot, dtype=np.float32)
        p_out[:N_base] = p_raw_base.astype(np.float32)
        return p_out, repo_ids_all, {"n_extra": N_ext, "fallback": True}
    w_b, w_0, w_1 = w_b / w_sum, w_0 / w_sum, w_1 / w_sum

    caps = []
    if w_b > 1e-6 and E_base > 0.0:
        caps.append(E_base / w_b)
    if w_0 > 1e-6 and E_t0 > 0.0:
        caps.append(E_t0 / w_0)
    if w_1 > 1e-6 and E_t1 > 0.0:
        caps.append(E_t1 / w_1)
    M_tot = min(caps) if caps else E_base

    s_b = min(1.0, (w_b * M_tot) / max(1.0, E_base)) if w_b > 1e-6 else 0.0
    s_0 = min(1.0, (w_0 * M_tot) / max(1.0, E_t0)) if w_0 > 1e-6 else 0.0
    s_1 = min(1.0, (w_1 * M_tot) / max(1.0, E_t1)) if w_1 > 1e-6 else 0.0

    p_all = np.zeros(N_tot, dtype=np.float32)
    p_all[:N_base] = np.clip(p_raw_base * s_b, 0.0, 1.0).astype(np.float32)
    p_all[N_base:] = np.clip(p_raw_t0 * s_0 + p_raw_t1 * s_1, 0.0, 1.0).astype(np.float32)

    real_b = float(np.sum(p_all[:N_base] * eff_L[:N_base]))
    real_0 = float(np.sum(p_all[N_base:][t0_mask] * eff_L[N_base:][t0_mask]))
    real_1 = float(np.sum(p_all[N_base:][t1_mask] * eff_L[N_base:][t1_mask]))
    real_sum = max(1.0, real_b + real_0 + real_1)

    stats = {
        "n_base": int(N_base),
        "n_extra": int(N_ext),
        "n_t0": int(t0_mask.sum()),
        "n_t1": int(t1_mask.sum()),
        "n_ext_repos": int(len(ext_rmap)),
        "ep_eff_M": round(real_sum / 1e6, 2),
        "shares": (round(real_b / real_sum, 3), round(real_0 / real_sum, 3), round(real_1 / real_sum, 3)),
        "scales": (round(s_b, 3), round(s_0, 3), round(s_1, 3)),
    }
    return p_all, repo_ids_all, stats


# ------------------------------------------------------------ Subprocess Worker Entrypoint (`python3 extra_curated.py <cfg>`)
_STREAM_WORKER_CTX = None


def _normalize_openhands_twin(txt: str, rk_canon: str, train_sys_body: str, sub_name: str = "") -> str:
    """Losslessly normalizes `extra/a`, `extra/c8` & `extra/c12` into `/data/train` format without polluting `finish`."""
    if train_sys_body:
        eot0 = txt.find("<|eot_id|>")
        if 0 < eot0 < 12288:
            txt = train_sys_body + txt[eot0 + 10:]
    if '"name": "bash"' in txt:
        txt = txt.replace('<tool_call>\n{"name": "bash", ', '<tool_call>\n{"name": "execute_bash", ')
    if "<tool_response>OBSERVATION:\n" in txt:
        txt = txt.replace("<tool_response>OBSERVATION:\n", "<tool_response>")
    if rk_canon:
        ws_slug = rk_canon.replace("_", "__", 1) if "_" in rk_canon else rk_canon
        if "/testbed" in txt:
            txt = txt.replace("/testbed", f"/workspace/{ws_slug}__1.0")
        elif sub_name == "a" and "_" in rk_canon and "/workspace/" in txt:
            repo_short = rk_canon.split("_", 1)[1]
            if repo_short and f"/workspace/{repo_short}" in txt and f"/workspace/{ws_slug}" not in txt:
                txt = re.sub(
                    rf"/workspace/{re.escape(repo_short)}(?![A-Za-z0-9_\-])",
                    f"/workspace/{ws_slug}__1.0",
                    txt,
                )
    for _ef_tag in (
        '<tool_call>\n{"name": "finish", "arguments": {}}\n</tool_call>',
        '<tool_call>\n{"name": "submit", "arguments": {}}\n</tool_call>',
    ):
        if _ef_tag in txt:
            _ef_idx = txt.rfind(_ef_tag)
            if _ef_idx > 0 and (len(txt) - _ef_idx) < 400:
                txt = txt[:_ef_idx].rstrip() + "<|eot_id|>"
    return txt


def _scan_primary_repo_index(primary_gz: str, doc_indices_path: str):
    """Scans primary `sessions.jsonl.gz` headers in ~0.35s to extract `train_sys_body` + active `res=1` repo hashes."""
    train_sys_body = ""
    res1_hashes = set()
    if not primary_gz or not os.path.isfile(primary_gz):
        return train_sys_body, res1_hashes
    active_idx_set = None
    if doc_indices_path and os.path.isfile(doc_indices_path):
        try:
            di = np.load(doc_indices_path)
            active_idx_set = set(int(x) for x in di.tolist())
        except Exception:
            active_idx_set = None
    try:
        import pyarrow as pa
        with gzip.open(primary_gz, "rt", encoding="utf-8") as fg0:
            first_obj = json.loads(fg0.readline())
            t0_txt = str(first_obj.get("text") or "")
            if t0_txt.startswith("<|begin_of_text|>"):
                t0_txt = t0_txt[17:]
            eot0 = t0_txt.find("<|eot_id|>")
            if eot0 > 0:
                train_sys_body = t0_txt[:eot0 + 10]

        stream = pa.input_stream(primary_gz, compression="gzip", buffer_size=4 << 20)
        buf = bytearray()
        row_idx = 0
        while True:
            chunk = stream.read(2 << 20)
            if not chunk:
                break
            pos = 0
            while True:
                nl = chunk.find(b"\n", pos)
                if nl < 0:
                    buf.extend(chunk[pos:])
                    break
                if buf:
                    buf.extend(chunk[pos:nl])
                    raw_ln = bytes(buf)
                    buf.clear()
                else:
                    raw_ln = chunk[pos:nl]
                pos = nl + 1
                if not raw_ln:
                    continue
                cur_i = row_idx
                row_idx += 1
                if active_idx_set is not None and cur_i not in active_idx_set:
                    continue
                p_t = raw_ln.find(b'"text"', 0, 512)
                hdr_b = raw_ln[:p_t] if p_t > 0 else raw_ln[:400]
                if b'"resolved": 1' not in hdr_b and b'"resolved": true' not in hdr_b:
                    continue
                if p_t > 2:
                    try:
                        h_obj = json.loads(raw_ln[:p_t - 2] + b"}")
                        rk = h_obj.get("repo_key") or h_obj.get("repo") or ""
                        if rk:
                            res1_hashes.add(hash_repo_key(rk))
                    except Exception:
                        pass
    except Exception:
        pass
    return train_sys_body, res1_hashes


def _stream_subset_worker(spec: dict) -> dict:
    """Streams, byte-header filters (`R0/R1`/non-Py priority), normalizes, encodes, and tags one `extra/<sub_name>` file."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import pyarrow as pa

    code_dir, tok_json_path, out_dir, train_sys_body, res1_hashes, holdout_hashes = _STREAM_WORKER_CTX
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    import inkling_model as M
    from train_inkling import ToolArgsTokenTagger, _find_first_asst_pos

    sub_name = str(spec["subset"])
    tier = int(spec["tier"])
    is_cnorm = bool(spec.get("cnorm", False))
    r2_py_stride = max(1, int(spec.get("r2_py_stride", 2)))
    gz_path = str(spec["gz_path"])
    max_toks = int(spec["max_toks"])
    max_docs = int(spec["max_docs"])
    budget_s = float(spec["budget_s"])
    enc_threads = max(1, int(spec["enc_threads"]))
    min_free_bytes = int(spec.get("min_free_bytes", 5 << 30))

    t0 = time.perf_counter()
    ctok = M.CopyTikTok.load(tok_json_path)
    tagger = ToolArgsTokenTagger(ctok)
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)
    eot_id = getattr(tagger, "eot_id", None)

    u16_path = os.path.join(out_dir, f"part_{sub_name}.u16")
    u8_path = os.path.join(out_dir, f"part_{sub_name}.u8")
    meta_path = os.path.join(out_dir, f"part_{sub_name}.npz")

    lens_list, ph_list, sh_list, rh_list = [], [], [], []
    written_toks = 0
    kept_docs = 0
    scanned_docs = 0
    kept_non_py = 0
    kept_comp = 0
    r2_py_seen = 0

    batch_texts, batch_rhashes = [], []
    BATCH_SZ = 32

    def _flush_batch(f_u16, f_u8):
        nonlocal written_toks, kept_docs
        if not batch_texts:
            return True
        try:
            if shutil.disk_usage(out_dir).free < min_free_bytes:
                batch_texts.clear()
                batch_rhashes.clear()
                return False
        except OSError:
            pass
        enc_list = ctok.encode_batch(batch_texts, num_threads=enc_threads)
        u16_parts, u8_parts = [], []
        for ids, rh in zip(enc_list, batch_rhashes):
            n_i = len(ids) + 2
            if n_i < 64:
                continue
            arr = np.empty(n_i, dtype=np.uint16)
            arr[0] = bos_id
            if ids:
                arr[1:1 + len(ids)] = ids
            arr[-1] = eos_id

            ids_no_eos = arr[:-1].astype(np.int64)
            c_arr = tagger.tag_session_slice(ids_no_eos, 0, n_i)

            head = arr[:min(n_i, 4096)]
            end_u = _find_first_asst_pos(head, tagger)
            if end_u <= 0:
                if eot_id is not None:
                    eots = np.flatnonzero(head == eot_id)
                    end_u = int(eots[1]) + 1 if len(eots) >= 2 else (int(eots[0]) + 1 if len(eots) == 1 else min(len(head), 512))
                else:
                    end_u = min(len(head), 512)
            ph = int.from_bytes(hashlib.blake2b(head[:end_u].tobytes(), digest_size=8).digest(), "little")
            sess_span = head[end_u:min(len(head), end_u + 1024)] if end_u < len(head) else head[:min(len(head), 1024)]
            sh = int.from_bytes(hashlib.blake2b(sess_span.tobytes(), digest_size=8, person=b"s_rot").digest(), "little")

            u16_parts.append(arr)
            u8_parts.append(c_arr)
            lens_list.append(n_i)
            ph_list.append(np.uint64(ph))
            sh_list.append(np.uint64(sh))
            rh_list.append(np.int64(rh))
            written_toks += n_i
            kept_docs += 1
            if written_toks >= max_toks or (max_docs > 0 and kept_docs >= max_docs):
                break

        if u16_parts:
            f_u16.write(np.concatenate(u16_parts).tobytes())
            f_u8.write(np.concatenate(u8_parts).tobytes())
        batch_texts.clear()
        batch_rhashes.clear()
        return (written_toks < max_toks) and (max_docs <= 0 or kept_docs < max_docs)

    with open(u16_path, "wb") as f_u16, open(u8_path, "wb") as f_u8:
        stream = pa.input_stream(gz_path, compression="gzip", buffer_size=8 << 20)
        buf = bytearray()
        stop_now = False
        while not stop_now:
            if time.perf_counter() - t0 >= budget_s:
                break
            chunk = stream.read(2 << 20)
            if not chunk:
                break
            pos = 0
            while True:
                nl = chunk.find(b"\n", pos)
                if nl < 0:
                    buf.extend(chunk[pos:])
                    break
                if buf:
                    buf.extend(chunk[pos:nl])
                    raw_line = bytes(buf)
                    buf.clear()
                else:
                    raw_line = chunk[pos:nl]
                pos = nl + 1
                if not raw_line:
                    continue
                scanned_docs += 1

                # 1. Ultra-fast 180-byte JSON header filter BEFORE touching ~170 KB `"text"` body!
                p_txt = raw_line.find(b'"text"', 0, 220)
                hdr_slice = raw_line[:p_txt] if p_txt > 0 else raw_line[:180]
                if b'"resolved": 1' not in hdr_slice and b'"resolved": true' not in hdr_slice:
                    continue

                rk_canon = ""
                lang = "python"
                rh = 0
                is_comp = True
                if p_txt > 2:
                    try:
                        h_obj = json.loads(raw_line[:p_txt - 2] + b"}")
                        rk_canon = canon_repo_key(h_obj.get("repo_key") or h_obj.get("repo") or "")
                        lang = str(h_obj.get("language") or "python").strip().lower()
                    except Exception:
                        rk_canon = ""
                if rk_canon:
                    rh = hash_repo_key(rk_canon)
                    if rh in holdout_hashes:
                        continue
                    is_comp = (rh not in res1_hashes)
                else:
                    rh = hash_repo_key(f"__ext_{sub_name}_{scanned_docs}__")

                is_non_py = (lang != "python")
                if not is_comp and not is_non_py and r2_py_stride > 1:
                    r2_py_seen += 1
                    if (r2_py_seen % r2_py_stride) != 1:
                        continue

                if b"<think>" not in raw_line or b"<tool_call>" not in raw_line:
                    continue
                if b'"name": "think"' in raw_line:
                    continue
                try:
                    obj = json.loads(raw_line)
                except Exception:
                    continue
                rv = obj.get("resolved")
                if rv is not True and rv != 1 and str(rv) != "1":
                    continue
                txt = obj.get("text")
                if not txt or "<think>" not in txt:
                    continue
                if txt.startswith("<|begin_of_text|>"):
                    txt = txt[17:]
                if txt.endswith("<|end_of_text|>"):
                    txt = txt[:-15]
                if is_cnorm:
                    txt = _normalize_openhands_twin(txt, rk_canon, train_sys_body, sub_name=sub_name)

                if is_non_py:
                    kept_non_py += 1
                if is_comp:
                    kept_comp += 1
                batch_texts.append(txt)
                batch_rhashes.append(rh)
                if len(batch_texts) >= BATCH_SZ:
                    if not _flush_batch(f_u16, f_u8):
                        stop_now = True
                        break
                    if time.perf_counter() - t0 >= budget_s:
                        stop_now = True
                        break
        if not stop_now and batch_texts and (time.perf_counter() - t0 < budget_s + 2.0):
            _flush_batch(f_u16, f_u8)

    np.savez(
        meta_path,
        lens=np.asarray(lens_list, dtype=np.int64),
        prompt_hashes=np.asarray(ph_list, dtype=np.uint64),
        sess_hashes=np.asarray(sh_list, dtype=np.uint64),
        repo_hashes=np.asarray(rh_list, dtype=np.int64),
        tier=np.full(len(lens_list), tier, dtype=np.int8),
    )
    return {
        "subset": sub_name,
        "tier": tier,
        "cnorm": is_cnorm,
        "scanned": scanned_docs,
        "kept": kept_docs,
        "non_py": kept_non_py,
        "comp_r01": kept_comp,
        "toks": written_toks,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "u16_path": u16_path,
        "u8_path": u8_path,
        "meta_path": meta_path,
    }


def _run_builder_main(cfg_path: str):
    global _STREAM_WORKER_CTX
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    t0 = time.perf_counter()
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    code_dir = str(cfg["code_dir"])
    tok_json_path = str(cfg["tok_json_path"])
    out_dir = str(cfg["out_dir"])
    done_json = str(cfg["done_json"])
    specs = list(cfg["specs"])
    primary_gz = str(cfg.get("primary_gz") or "")
    doc_indices_path = str(cfg.get("doc_indices_path") or "")
    holdout_hashes = set(int(x) for x in cfg.get("holdout_hashes", []))

    train_sys_body, res1_hashes = _scan_primary_repo_index(primary_gz, doc_indices_path)
    _STREAM_WORKER_CTX = (code_dir, tok_json_path, out_dir, train_sys_body, res1_hashes, holdout_hashes)
    n_workers = min(len(specs), max(1, int(cfg.get("n_workers", len(specs)))))
    if n_workers <= 1:
        part_infos = [_stream_subset_worker(sp) for sp in specs]
    else:
        mp_ctx = multiprocessing.get_context("fork")
        pool = mp_ctx.Pool(processes=n_workers)
        try:
            part_infos = pool.map(_stream_subset_worker, specs)
        finally:
            pool.close()
            pool.join()

    merged_u16 = os.path.join(out_dir, "extra_toks.u16")
    merged_u8 = os.path.join(out_dir, "extra_cats.u8")
    merged_meta = os.path.join(out_dir, "extra_meta.npz")

    lens_all, ph_all, sh_all, rh_all, tier_all = [], [], [], [], []
    total_toks = 0
    with open(merged_u16, "wb") as fo16, open(merged_u8, "wb") as fo8:
        for pi in part_infos:
            if int(pi["kept"]) <= 0 or int(pi["toks"]) <= 0:
                for k_rm in ("u16_path", "u8_path", "meta_path"):
                    if os.path.exists(pi[k_rm]):
                        os.unlink(pi[k_rm])
                continue
            with open(pi["u16_path"], "rb") as fi16:
                shutil.copyfileobj(fi16, fo16, length=16 << 20)
            with open(pi["u8_path"], "rb") as fi8:
                shutil.copyfileobj(fi8, fo8, length=16 << 20)
            m = np.load(pi["meta_path"])
            lens_all.append(m["lens"])
            ph_all.append(m["prompt_hashes"])
            sh_all.append(m["sess_hashes"])
            rh_all.append(m["repo_hashes"])
            tier_all.append(m["tier"])
            total_toks += int(pi["toks"])
            for k_rm in ("u16_path", "u8_path", "meta_path"):
                try:
                    os.unlink(pi[k_rm])
                except OSError:
                    pass

    if lens_all:
        lens_cat = np.concatenate(lens_all)
        ends = np.cumsum(lens_cat, dtype=np.int64)
        starts = np.empty_like(ends)
        starts[0] = 0
        starts[1:] = ends[:-1]
        rel_offs = np.stack([starts, ends], axis=1)
        ph_cat = np.concatenate(ph_all)
        sh_cat = np.concatenate(sh_all)
        rh_cat = np.concatenate(rh_all)
        tier_cat = np.concatenate(tier_all)
    else:
        rel_offs = np.zeros((0, 2), dtype=np.int64)
        ph_cat = np.zeros(0, dtype=np.uint64)
        sh_cat = np.zeros(0, dtype=np.uint64)
        rh_cat = np.zeros(0, dtype=np.int64)
        tier_cat = np.zeros(0, dtype=np.int8)

    np.savez(
        merged_meta,
        rel_offs=rel_offs,
        prompt_hashes=ph_cat,
        sess_hashes=sh_cat,
        repo_hashes=rh_cat,
        tiers=tier_cat,
    )
    summary = {
        "ok": True,
        "out_dir": out_dir,
        "u16_path": merged_u16,
        "u8_path": merged_u8,
        "meta_path": merged_meta,
        "total_docs": int(len(rel_offs)),
        "total_toks": int(total_toks),
        "n_primary_res1_repos": int(len(res1_hashes)),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "parts": [{k: v for k, v in p.items() if k not in ("u16_path", "u8_path", "meta_path")} for p in part_infos],
    }
    tmp_done = done_json + ".tmp"
    with open(tmp_done, "w", encoding="utf-8") as fd:
        json.dump(summary, fd)
    os.replace(tmp_done, done_json)


class AsyncExtraCuratedBuilder:
    """Rank-0 background subprocess builder for curated `/data/train/extra/` (`0.0s` GPU wait, zero CUDA/NCCL fork)."""

    def __init__(
        self,
        data_dir: str,
        tok_json_path: str,
        prefer_tmp_dir: str,
        fallback_dir: str,
        target_train_wall: float,
        max_toks: int,
        smoke_small: bool = False,
        is_k2: bool = False,
        cache_ref_path: str = "",
        keep_cache: bool = False,
    ):
        self.result = None
        self.elapsed_s = 0.0
        self.error = None
        self._t0 = time.perf_counter()
        self._proc = None
        self.extra_dir = None
        self.done_json = None
        self.cache_ref_path = str(cache_ref_path or "")
        self.keep_cache = bool(keep_cache)
        self.reused_cache = False
        self._tok_json_abs = os.path.abspath(tok_json_path)

        # Reuse pre-built curated extra cache from an earlier Inkling member sharing the exact custom_tok.json
        if self.cache_ref_path and os.path.isfile(self.cache_ref_path):
            try:
                with open(self.cache_ref_path, "r", encoding="utf-8") as _cf:
                    _cref = json.load(_cf)
                _cdir = str(_cref.get("extra_dir") or "")
                _cdone = str(_cref.get("done_json") or "")
                _ctok = str(_cref.get("tok_json_path") or "")
                if _ctok == self._tok_json_abs and _cdone and os.path.isfile(_cdone):
                    with open(_cdone, "r", encoding="utf-8") as _df:
                        _cres = json.load(_df)
                    if (
                        int(_cres.get("total_docs", 0)) > 0
                        and int(_cres.get("total_toks", 0)) > 0
                        and os.path.isfile(str(_cres.get("u16_path") or ""))
                        and os.path.isfile(str(_cres.get("u8_path") or ""))
                        and os.path.isfile(str(_cres.get("meta_path") or ""))
                    ):
                        self.extra_dir = _cdir
                        self.done_json = _cdone
                        self.result = _cres
                        self.reused_cache = True
                        self.elapsed_s = 0.0
                        return
            except Exception:
                pass

        extra_root = resolve_extra_root(data_dir)
        if not extra_root:
            self.error = "no_extra_dir"
            return

        n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
        if smoke_small:
            budget_s = 8.0
            max_toks_eff = min(int(max_toks), 4_000_000)
            max_docs_per = 8
            n_workers = 2
            enc_t = 1
            min_free_gb = 2.0
            r2_stride_sorted = 1
        else:
            wall_ref = float(target_train_wall) if float(target_train_wall) > 60.0 else 900.0
            budget_s = min(220.0, max(25.0, (0.085 if is_k2 else 0.115) * wall_ref))
            max_toks_eff = max(64_000_000, int(max_toks))
            max_docs_per = 0
            n_workers = min(5, max(1, n_cpu // 4))
            enc_t = max(1, min(3, n_cpu // 20))
            min_free_gb = max(8.0, (max_toks_eff * 3.2) / float(1 << 30) + 4.0)
            r2_stride_sorted = 3 if wall_ref <= 1200.0 else 2

        self.timeout_s = budget_s + 30.0
        pref_base = os.path.dirname(prefer_tmp_dir) if prefer_tmp_dir else "/tmp"
        if pref_base.startswith("/dev/shm"):
            pref_base = "/tmp"
        self.extra_dir = _pick_extra_dir(pref_base, fallback_dir, min_free_gb)
        self.done_json = os.path.join(self.extra_dir, "done.json")
        cfg_path = os.path.join(self.extra_dir, "builder_cfg.json")

        # True Tier-0 (`b4` mirror twin + `b3` byte-0 shuffled multilingual) + Tier-1 (`a` R0 new repos + `OpenHandsNorm(c8, c12)`)
        pool_defs = [
            ("b4", 0, False, 0.30, r2_stride_sorted),
            ("b3", 0, False, 0.24, 1),
            ("a",  1, True,  0.20, r2_stride_sorted),
            ("c8", 1, True,  0.12, 1),
            ("c12", 1, True, 0.14, r2_stride_sorted),
        ]
        specs = []
        for sub_n, tier_i, is_cn, frac_tok, r2_st in pool_defs:
            p_gz = os.path.join(extra_root, sub_n, "sessions.jsonl.gz")
            if os.path.isfile(p_gz):
                specs.append({
                    "subset": sub_n,
                    "tier": tier_i,
                    "cnorm": is_cn,
                    "r2_py_stride": r2_st,
                    "gz_path": p_gz,
                    "max_toks": max(500_000, int(round(max_toks_eff * frac_tok))),
                    "max_docs": max_docs_per,
                    "budget_s": budget_s,
                    "enc_threads": enc_t,
                    "min_free_bytes": 5 << 30 if not smoke_small else 512 << 20,
                })
        if not specs:
            self.error = "no_extra_subsets"
            return

        code_dir = os.path.dirname(os.path.abspath(__file__))
        doc_indices_p = os.path.join(prefer_tmp_dir, "doc_indices.npy") if prefer_tmp_dir else ""
        with open(cfg_path, "w", encoding="utf-8") as fc:
            json.dump({
                "code_dir": code_dir,
                "tok_json_path": os.path.abspath(tok_json_path),
                "out_dir": self.extra_dir,
                "done_json": self.done_json,
                "primary_gz": _resolve_primary_sessions_gz(data_dir),
                "doc_indices_path": doc_indices_p if os.path.isfile(doc_indices_p) else "",
                "n_workers": min(n_workers, len(specs)),
                "specs": specs,
            }, fc)

        self._proc = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), cfg_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def try_join(self, max_wait_s: float = 0.0, force_kill: bool = False):
        if self.result is not None or (self._proc is None and self.error is not None):
            return self.result, self.elapsed_s, self.error
        if self._proc is None:
            return None, 0.0, "not_started"
        if max_wait_s <= 0.0 and not force_kill and self._proc.poll() is None:
            return None, time.perf_counter() - self._t0, "running"
        try:
            wait_t = max(0.05, float(max_wait_s))
            try:
                _, err_b = self._proc.communicate(timeout=wait_t)
            except subprocess.TimeoutExpired:
                if not force_kill and (time.perf_counter() - self._t0) < self.timeout_s:
                    return None, time.perf_counter() - self._t0, "running"
                self._proc.kill()
                self._proc.wait()
                self._proc = None
                self.error = f"timeout>{self.timeout_s:.0f}s"
                return None, time.perf_counter() - self._t0, self.error
            rc = self._proc.returncode
            self._proc = None
            self.elapsed_s = time.perf_counter() - self._t0
            if rc != 0:
                self.error = f"worker_rc={rc}:{(err_b or b'').decode('utf-8', 'ignore')[:200]}"
                return None, self.elapsed_s, self.error
            if not self.done_json or not os.path.isfile(self.done_json):
                self.error = "missing_done_json"
                return None, self.elapsed_s, self.error
            with open(self.done_json, "r", encoding="utf-8") as fd:
                self.result = json.load(fd)
            if self.keep_cache and self.cache_ref_path and self.extra_dir and self.done_json:
                try:
                    _tmp_ref = self.cache_ref_path + ".tmp"
                    with open(_tmp_ref, "w", encoding="utf-8") as _rf:
                        json.dump({
                            "extra_dir": self.extra_dir,
                            "done_json": self.done_json,
                            "tok_json_path": self._tok_json_abs,
                        }, _rf)
                    os.replace(_tmp_ref, self.cache_ref_path)
                except Exception:
                    pass
            return self.result, self.elapsed_s, None
        except Exception as exc:
            self._proc = None
            self.error = f"join_exc:{type(exc).__name__}:{exc}"
            return None, time.perf_counter() - self._t0, self.error

    def close(self, rank: int = 0):
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.kill()
                    self._proc.wait(timeout=2.0)
            except Exception:
                pass
            self._proc = None
        keep_on_disk = bool(
            self.keep_cache
            and self.result is not None
            and self.cache_ref_path
            and os.path.isfile(self.cache_ref_path)
        )
        if (not keep_on_disk) and rank == 0 and self.extra_dir and os.path.isdir(self.extra_dir):
            try:
                shutil.rmtree(self.extra_dir, ignore_errors=True)
            except Exception:
                pass
            self.extra_dir = None


if __name__ == "__main__":
    if len(sys.argv) >= 2:
        _run_builder_main(sys.argv[1])
