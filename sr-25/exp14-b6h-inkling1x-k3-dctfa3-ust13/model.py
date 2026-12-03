"""Pure-Static 1-Pass Scaled `Inkling 2 Mini` (`12L x 1280D`, `block=2`, `loop_num_passes=1`)
+ `IsoHomoCopyTikTok` (`SystemBodyMacro` + Homomorphic Escape Isolation)
+ Bilateral Compile-Away `DualSurface` (`embed` + `lm_head`)
+ `AgentBOS-CTRL` Training Sink Conditioning + `EvalSinkBOS` (`nanotb/bpb.py` exact alignment)
+ Group D SM90 Fused Kernels (`SPLIT_FAR` step-cached `inkling_attn_fused`, `inkling_attnres`, `inkling_static_sconv`, `inkling_sconv`).

Group B (Data Efficiency, `sr-25`): Pure static trunk (`0` non-parametric/cache/TTA modules, `0.0 s` extra eval cost,
strictly causal & stateless `M.logits`, meta-device `load()`).
"""
import base64
import json
import math
import os
import re
import sys

_MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
if _MODEL_DIR not in sys.path:
    sys.path.insert(0, _MODEL_DIR)

_lr_env = os.environ.get("LOCAL_RANK", "0")
_eval_jit = f"/tmp/nanotb_jit_{os.getuid()}_{os.getpid()}_r{_lr_env}"
for _ek, _esub in (
    ("TRITON_CACHE_DIR", "triton"),
    ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
    ("TORCH_EXTENSIONS_DIR", "torch_ext"),
):
    if not os.environ.get(_ek, "").startswith("/tmp/nanotb_jit_"):
        _ep = f"{_eval_jit}/{_esub}"
        os.makedirs(_ep, mode=0o755, exist_ok=True)
        os.environ[_ek] = _ep

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

import docmeta
import inkling_attn_fourier
import inkling_attn_fused
import inkling_attnres
import inkling_canon_mlp
from inkling_holo_ema import HOLO_GAMMAS, holo_ema_bank
import inkling_sconv
import inkling_split_band_attn
import inkling_static_sconv
import lexical
import ordered_mix

BOS_ID, EOS_ID = 128000, 128001

ISO_HOMO_COPY_BPE_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"]*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\p{L}\p{N}\\]?\p{L}+|\p{N}{1,3}|'
    r' ?[^\s\\\p{L}\p{N}]+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
)
HOMO_COPY_BPE_PAT = ISO_HOMO_COPY_BPE_PAT
COPY_BPE_PAT = ISO_HOMO_COPY_BPE_PAT

DEFAULT_TOKENIZER_PATHS = (
    "/data/tokenizer/tokenizer.json",
    "/task/tokenizer/tokenizer.json",
)

_SYS_OPEN = "<|start_header_id|>system<|end_header_id|>"
_BOS_STR = "<|begin_of_text|>"
_EOT_STR = "<|eot_id|>"

CONFIG = dict(
    vocab=32768,
    n_ctrl_bos=0,
    eval_sink_bos=False,
    bos_id=32750,
    eos_id=32751,
    eot_id=-1,
    hidden=1280,
    inter=3840,
    layers=12,
    heads=20,
    kv_heads=4,
    head_dim=64,
    sliding_window_size=1024,
    d_rel=16,
    rel_extent=1024,
    fourier_rel_near=64,
    fourier_rel_freqs=32,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    qk_l2_clip_threshold=16.0,
    rel_l2_clip_threshold=8.0,
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    n_layers_per_attn_res_block=2,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=2,
    loop_end=10,
    loop_num_passes=1,
    loop_gate_rank=32,
    checkpoint_loop=False,
    use_smear=True,
    use_blexmixv=True,
    ve_gate_init_bias=-1.5,
    use_canon_d=False,
    use_holo_dual=False,
    ar_reset_boundary=True,
    use_x0_mlp_anchor=False,
    x0_mlp_init=0.08,
    head_bias_mode="learn_lse0",
    use_xsa_full=False,
    sublayer_scale=False,
    attn_scale_init=2.0,
    mlp_scale_init=0.5,
    mlp_down_radius_scale=1.0,
    indep_head=False,
    emb_sqrtD=False,
    emb_drop_p=0.0,
    eps=1e-6,
    seq_len=32768,
)


class CopyTikTok:
    """Lossless byte-level BPE tokenizer backed by tiktoken with O(N) bit-exact UTF-8 character offsets
    and optional zero-overhead frequent system-body macro compression (`@sr-53/system-body-token`).
    """

    def __init__(
        self,
        pat_str: str,
        mergeable_ranks: dict,
        special_tokens: dict,
        vocab_size: int,
        bos_id: int,
        eos_id: int,
        system_bodies: dict = None,
    ):
        import tiktoken

        self.pat_str = pat_str
        self.mergeable_ranks = mergeable_ranks
        self.special_tokens = dict(special_tokens)
        self.system_bodies = {str(k): int(v) for k, v in (system_bodies or {}).items()}
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        max_id = max(
            max(mergeable_ranks.values()) if mergeable_ranks else 0,
            max(self.special_tokens.values()) if self.special_tokens else 0,
            max(self.system_bodies.values()) if self.system_bodies else 0,
            self.bos_id,
            self.eos_id,
        )
        self.vocab_size = max(int(vocab_size), max_id + 1)
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        pb = [b""] * self.vocab_size
        for b_seq, idx in mergeable_ranks.items():
            pb[idx] = b_seq
        for s, idx in self.special_tokens.items():
            pb[idx] = s.encode("utf-8")
        for s, idx in self.system_bodies.items():
            pb[idx] = s.encode("utf-8")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)
        char_len = [-1] * self.vocab_size
        ps = [None] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                s_dec = b.decode("utf-8")
                char_len[idx] = len(s_dec)
                ps[idx] = s_dec
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.char_len = char_len
        self.ps = tuple(ps)

        self._sys_hdr_ids = (
            self._enc.encode(_SYS_OPEN, allowed_special="all") if self.system_bodies else []
        )
        self._eot_id = self.special_tokens.get(_EOT_STR)
        self._sys_prefix_u16 = {}
        if self.system_bodies and self._eot_id is not None:
            for _, tid in self.system_bodies.items():
                no_bos = np.asarray(self._sys_hdr_ids + [int(tid), int(self._eot_id)], dtype=np.uint16)
                with_bos = np.asarray([self.bos_id] + self._sys_hdr_ids + [int(tid), int(self._eot_id)], dtype=np.uint16)
                self._sys_prefix_u16[(False, int(tid))] = no_bos
                self._sys_prefix_u16[(True, int(tid))] = with_bos

    def _split_system_tid(self, text: str):
        if not self.system_bodies or self._eot_id is None:
            return False, -1, text
        has_lead_bos = text.startswith(_BOS_STR)
        pos = len(_BOS_STR) if has_lead_bos else 0
        if not text.startswith(_SYS_OPEN, pos):
            return False, -1, text
        s = pos + len(_SYS_OPEN)
        e = text.find(_EOT_STR, s, s + 36864)
        if e < 0:
            return False, -1, text
        tid = self.system_bodies.get(text[s:e], -1)
        if tid < 0:
            return False, -1, text
        return has_lead_bos, int(tid), text[e + len(_EOT_STR):]

    def encode(self, text: str) -> list:
        has_lead_bos, tid, rest = self._split_system_tid(text)
        if tid < 0:
            return self._enc.encode(text, allowed_special="all")
        pref = ([self.bos_id] if has_lead_bos else []) + self._sys_hdr_ids + [tid, int(self._eot_id)]
        return pref + self._enc.encode(rest, allowed_special="all") if rest else pref

    def encode_to_u16(self, text: str, prepend_bos: bool = False, append_eos: bool = False) -> np.ndarray:
        """Zero-boxing Rust `encode_to_numpy` path (`@sr-56/sr42-batch-buffer`) with `system_bodies` support."""
        has_lead_bos, tid, rest = self._split_system_tid(text)
        rest_u32 = self._enc.encode_to_numpy(rest, allowed_special="all") if rest else np.empty(0, dtype=np.uint32)
        if tid >= 0:
            pref = self._sys_prefix_u16[(has_lead_bos, tid)]
            n_pre = len(pref) + (1 if (prepend_bos and not has_lead_bos) else 0)
            n_tot = n_pre + len(rest_u32) + int(append_eos)
            out = np.empty(n_tot, dtype=np.uint16)
            p = 0
            if prepend_bos and not has_lead_bos:
                out[0] = self.bos_id
                p = 1
            out[p:p + len(pref)] = pref
            p += len(pref)
            if len(rest_u32):
                out[p:p + len(rest_u32)] = rest_u32
                p += len(rest_u32)
            if append_eos:
                out[p] = self.eos_id
            return out
        n_tot = int(prepend_bos) + len(rest_u32) + int(append_eos)
        out = np.empty(n_tot, dtype=np.uint16)
        p = 0
        if prepend_bos:
            out[0] = self.bos_id
            p = 1
        if len(rest_u32):
            out[p:p + len(rest_u32)] = rest_u32
            p += len(rest_u32)
        if append_eos:
            out[p] = self.eos_id
        return out

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        if not self.system_bodies:
            return self._enc.encode_batch(texts, num_threads=max(1, int(num_threads)), allowed_special="all")
        prefs = []
        rests = []
        for t in texts:
            has_lead_bos, tid, rest = self._split_system_tid(t)
            if tid >= 0:
                prefs.append(([self.bos_id] if has_lead_bos else []) + self._sys_hdr_ids + [tid, int(self._eot_id)])
                rests.append(rest)
            else:
                prefs.append(None)
                rests.append(t)
        enc_rests = self._enc.encode_batch(rests, num_threads=max(1, int(num_threads)), allowed_special="all")
        return [(p + r if p is not None else r) for p, r in zip(prefs, enc_rests)]

    def decode(self, ids) -> str:
        if isinstance(ids, (list, tuple)):
            n = len(ids)
            if n == 1:
                a = int(ids[0])
                s = self.ps[a]
                return s if s is not None else self.pb[a].decode("utf-8", errors="replace")
            if n == 2:
                a, b = int(ids[0]), int(ids[1])
                s0 = self.ps[a]
                if s0 is not None:
                    s1 = self.ps[b]
                    if s1 is not None:
                        return s0 + s1
                return (self.pb[a] + self.pb[b]).decode("utf-8", errors="replace")
            if n == 0:
                return ""
        pb = self.pb
        return b"".join(pb[int(i)] for i in ids).decode("utf-8", errors="replace")

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        if s in self.system_bodies:
            return self.system_bodies[s]
        b = s.encode("utf-8")
        return self.mergeable_ranks.get(b)

    def token_offsets(self, text: str) -> list:
        ids = self.encode(text)
        n = len(ids)
        if n == 0:
            return []
        clen = self.char_len
        pb = self.pb
        out = [None] * n
        pos = 0
        buf = b""
        read = 0
        for i, tid in enumerate(ids):
            if not buf:
                cl = clen[tid]
                if cl >= 0:
                    end = pos + cl
                    out[i] = (pos, end)
                    pos = end
                    read = i + 1
                    continue
            buf += pb[tid]
            try:
                s = buf.decode("utf-8")
            except UnicodeDecodeError:
                continue
            end = pos + len(s)
            for j in range(read, i):
                out[j] = (pos, pos)
            out[i] = (pos, end)
            pos = end
            buf = b""
            read = i + 1
        if read < n:
            for j in range(read, n):
                out[j] = (pos, pos)
        return out

    def to_config_dict(self) -> dict:
        n_merge = (max(self.mergeable_ranks.values()) + 1) if self.mergeable_ranks else 0
        ordered = [None] * n_merge
        for b_seq, idx in self.mergeable_ranks.items():
            ordered[idx] = base64.b64encode(b_seq).decode("ascii")
        d = {
            "type": "copy_tiktok",
            "pat_str": self.pat_str,
            "vocab_size": self.vocab_size,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "special_tokens": self.special_tokens,
            "tokens_b64": ordered,
        }
        if self.system_bodies:
            d["system_bodies"] = self.system_bodies
        return d

    @classmethod
    def from_config_dict(cls, d: dict):
        mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
        return cls(
            pat_str=d["pat_str"],
            mergeable_ranks=mergeable_ranks,
            special_tokens={k: int(v) for k, v in d["special_tokens"].items()},
            vocab_size=int(d["vocab_size"]),
            bos_id=int(d["bos_id"]),
            eos_id=int(d["eos_id"]),
            system_bodies={k: int(v) for k, v in d.get("system_bodies", {}).items()},
        )

    def save(self, path: str):
        payload = self.to_config_dict()
        tmp = path + f".tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return cls.from_config_dict(d)


_RE_GUTTER_BYTES = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$")


def rfc8259_escape_bytes(b: bytes) -> bytes:
    """Exact RFC-8259 (`json.dumps`) byte-level string escaping homomorphism (`\\`, `\"`, `\n`, `\r`, `\t`)."""
    out = bytearray()
    for ch in b:
        if ch == 92:
            out.extend(b"\\\\")
        elif ch == 34:
            out.extend(b'\\"')
        elif ch == 10:
            out.extend(b"\\n")
        elif ch == 13:
            out.extend(b"\\r")
        elif ch == 9:
            out.extend(b"\\t")
        else:
            out.append(ch)
    return bytes(out)


def build_transducer_conjugate_tables(tok, vocab_size: int):
    phi_train = np.full(vocab_size, -1, dtype=np.int64)
    bij_lut = np.full(vocab_size, -1, dtype=np.int64)
    canon_lut = np.arange(vocab_size, dtype=np.int64)
    stats = {"n_bij_pairs": 0, "n_sec_escape": 0, "n_gutter_trans": 0}
    if not isinstance(tok, CopyTikTok):
        return phi_train, bij_lut, canon_lut, stats

    specials_set = set(tok.special_tokens.values()) | set(getattr(tok, "system_bodies", {}).values())
    mr = tok.mergeable_ranks

    fwd_edges = {}
    escaped_targets = set()
    for b_seq, tid in mr.items():
        if tid < 0 or tid >= vocab_size or tid in specials_set or not b_seq:
            continue
        b_esc = rfc8259_escape_bytes(b_seq)
        if b_esc != b_seq:
            dst = mr.get(b_esc, -1)
            if 0 <= dst < vocab_size and dst != tid and dst not in specials_set:
                fwd_edges[int(tid)] = int(dst)
                escaped_targets.add(int(dst))

    n_bij = 0
    for src, dst in sorted(fwd_edges.items()):
        if src not in escaped_targets:
            if bij_lut[src] < 0 and bij_lut[dst] < 0:
                bij_lut[src] = dst
                bij_lut[dst] = src
                phi_train[src] = dst
                phi_train[dst] = src
                canon_lut[dst] = src
                n_bij += 1

    n_sec = 0
    for src, dst in sorted(fwd_edges.items()):
        if src in escaped_targets:
            if phi_train[dst] < 0 and dst != src:
                phi_train[dst] = src
                n_sec += 1
            canon_lut[dst] = int(canon_lut[src])

    nl_id = mr.get(b"\n", -1)
    esc_nl_id = mr.get(b"\\n", -1)
    n_gut = 0
    for b_seq, tid in mr.items():
        tid_i = int(tid)
        if tid_i < 0 or tid_i >= vocab_size or tid_i in specials_set or not b_seq:
            continue
        if _RE_GUTTER_BYTES.match(b_seq) is not None:
            if 0 <= nl_id < vocab_size and nl_id not in specials_set:
                canon_lut[tid_i] = int(nl_id)
            if phi_train[tid_i] < 0 and 0 <= esc_nl_id < vocab_size and esc_nl_id not in specials_set and tid_i != esc_nl_id:
                phi_train[tid_i] = int(esc_nl_id)
                n_gut += 1

    stats["n_bij_pairs"] = n_bij
    stats["n_sec_escape"] = n_sec
    stats["n_gutter_trans"] = n_gut
    return phi_train, bij_lut, canon_lut, stats


def resolve_tokenizer_path(*extra_candidates) -> str:
    candidates = list(extra_candidates)
    env_tok = os.environ.get("NANOTB_TOKENIZER")
    if env_tok:
        candidates.append(env_tok)
    candidates.extend(DEFAULT_TOKENIZER_PATHS)
    for p in candidates:
        if not p:
            continue
        if os.path.isfile(p):
            return p
        if os.path.isdir(p):
            cand = os.path.join(p, "tokenizer.json")
            if os.path.isfile(cand):
                return cand
    raise FileNotFoundError(f"Could not resolve tokenizer.json from {candidates}")


# --------------------------------------------------------------------------------------------- norms & activations
def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps).to(x.dtype)


def rms_norm_f32(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps)


def unweighted_rms_norm_f32(x: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps)


def l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    xf = x.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(x.dtype)


def scaled_l2_clip(x: torch.Tensor, scale: torch.Tensor, threshold: float) -> torch.Tensor:
    xf = x.float() * scale.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(x.dtype)


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x / cap) * cap


# --------------------------------------------------------------------------------------------- document indexing
def doc_boundaries(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    """ids [B, T] -> (cu_seqlens int32, max_len int) over flattened B*T tokens (causal: new doc at t=0 and after eos_id)."""
    B, T = ids_2d.shape
    N = B * T
    dev = ids_2d.device
    if N == 0:
        return torch.zeros(1, dtype=torch.int32, device=dev), 0
    starts = torch.zeros(B, T, dtype=torch.bool, device=dev)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    pos = torch.nonzero(starts.reshape(-1)).reshape(-1).to(torch.int32)
    cu = torch.cat([pos, torch.tensor([N], dtype=torch.int32, device=dev)])
    max_len = int((cu[1:] - cu[:-1]).max())
    return cu, max_len


def doc_boundaries_and_pos(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    """ids [B, T] -> (cu_seqlens int32, max_len int, pos_ids long [B*T], doc_keep bool [B*T])."""
    B, T = ids_2d.shape
    N = B * T
    dev = ids_2d.device
    if N == 0:
        return (
            torch.zeros(1, dtype=torch.int32, device=dev),
            0,
            torch.zeros(0, dtype=torch.long, device=dev),
            torch.zeros(0, dtype=torch.bool, device=dev),
        )
    starts = torch.zeros(B, T, dtype=torch.bool, device=dev)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    s_flat = starts.reshape(-1)
    pos_starts = torch.nonzero(s_flat).reshape(-1)
    cu = torch.cat([pos_starts.to(torch.int32), torch.tensor([N], dtype=torch.int32, device=dev)])
    max_len = int((cu[1:] - cu[:-1]).max())
    seg_id = torch.cumsum(s_flat.to(torch.long), dim=0) - 1
    pos_ids = torch.arange(N, dtype=torch.long, device=dev) - pos_starts[seg_id]
    doc_keep = ~s_flat
    return cu, max_len, pos_ids, doc_keep


def doc_boundaries_and_pos_np(ids_2d: np.ndarray, eos_id: int = EOS_ID):
    """Zero-GIL pure-NumPy causal document boundary builder bit-identical to `doc_boundaries_and_pos`."""
    B, T = ids_2d.shape
    N = B * T
    if N == 0:
        return (
            np.zeros(1, dtype=np.int32),
            0,
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=bool),
        )
    starts = np.zeros((B, T), dtype=bool)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    s_flat = starts.reshape(-1)
    pos_starts = np.flatnonzero(s_flat)
    cu = np.empty(len(pos_starts) + 1, dtype=np.int32)
    cu[:-1] = pos_starts
    cu[-1] = N
    max_len = int((cu[1:] - cu[:-1]).max())
    seg_id = np.cumsum(s_flat, dtype=np.int64) - 1
    pos_ids = np.arange(N, dtype=np.int64) - pos_starts[seg_id]
    doc_keep = ~s_flat
    return cu, max_len, pos_ids, doc_keep


build_doc_meta = docmeta.build_doc_meta


# --------------------------------------------------------------------------------------------- causal short convs
static_sconv = inkling_static_sconv.static_sconv
dynamic_sconv = inkling_sconv.dynamic_sconv


def inkling_attn_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj_w: torch.Tensor,
    sinks: torch.Tensor,
    cu_seqlens: torch.Tensor,
    is_sliding: bool,
    window: int,
    rel_ext: int,
) -> torch.Tensor:
    """Exact differentiable FP32 PyTorch reference matching `modeling_inkling2_loop.eager_attention_forward`."""
    N, H, hd = q.shape
    if N == 0:
        return q.new_empty((0, H, hd))
    KV = k.shape[1]
    rep = H // KV
    scale = hd ** -0.5
    rel_logits_all = F.linear(rel_states.float(), rel_proj_w.float())
    idx = torch.arange(N, device=q.device, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    doc_start = cu_seqlens[seg]
    qs = q.float()
    ks = k.float().repeat_interleave(rep, dim=1)
    vs = v.float().repeat_interleave(rep, dim=1)
    scores = torch.einsum("qhd,khd->hqk", qs, ks) * scale
    dist_mat = idx[:, None] - idx[None, :]
    rl = rel_logits_all.permute(1, 0, 2)
    gather_idx = dist_mat.clamp(0, rel_ext - 1).unsqueeze(0).expand(H, N, N)
    pos_bias = rl.gather(-1, gather_idx).masked_fill((dist_mat < 0) | (dist_mat >= rel_ext), 0.0)
    scores = scores + pos_bias
    invalid = (dist_mat < 0) | (idx[None, :] < doc_start[:, None])
    if is_sliding:
        invalid = invalid | (dist_mat >= window)
    scores = scores.masked_fill(invalid.unsqueeze(0), float("-inf"))
    s_col = sinks.float().transpose(0, 1).unsqueeze(-1)
    probs = F.softmax(torch.cat([scores, s_col], dim=-1), dim=-1)[..., :-1]
    return torch.einsum("hqk,khd->qhd", probs, vs).to(q.dtype)


# ---------------------------------------------------------------------------- Block AttnRes & Cross-Pass Message Gate
_BLOCK_AR = inkling_attnres.block_attn_res
message_attn_res_all = ordered_mix.message_attn_res_all


def _msg_gate_fn(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    dt = h.dtype if h.dtype == torch.bfloat16 else (torch.bfloat16 if h.is_cuda else torch.float32)
    hf, mf = h.float(), m.float()
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(dt)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(dt)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(dt)).float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return (1.0 - fg) * hf + mg * mf


_MSG_GATE = _msg_gate_fn


class MessageGate(nn.Module):
    def __init__(self, hidden: int, gate_rank: int, eps: float):
        super().__init__()
        self.eps = eps
        self.down_proj = nn.Linear(2 * hidden, gate_rank, bias=False)
        self.forget_gate_proj = nn.Linear(gate_rank, hidden, bias=False)
        self.message_gate_proj = nn.Linear(gate_rank, hidden, bias=False)

    def forward(self, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        return _MSG_GATE(
            h, m, self.down_proj.weight, self.forget_gate_proj.weight, self.message_gate_proj.weight, self.eps
        )


# ------------------------------------------------------------------------------------------ Block pre/post & Decoder
def _sliding_attn_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_sconv_w: torch.Tensor,
    wv: torch.Tensor,
    v_sconv_w: torch.Tensor,
    wsink: torch.Tensor,
    wrel: torch.Tensor,
    rel_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    if q_in is k_in and q_in is v_in:
        dq = H * hd
        dkv = KV * hd
        w_all = torch.cat((wq, wk, wv, wsink, wrel), dim=0)
        all_out = F.linear(q_in, w_all.to(dt))
        q_raw = all_out[:, :dq].view(N, H, hd)
        q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)
        kv_conv = static_sconv(
            all_out[:, dq : dq + 2 * dkv],
            torch.cat((k_sconv_w, v_sconv_w), dim=-1),
            same1, same2, same3,
        )
        k = l2_clip(kv_conv[:, :dkv].view(N, KV, hd), qk_clip)
        v = unweighted_rms_norm_f32(kv_conv[:, dkv:].view(N, KV, hd), eps).to(dt)
        sinks = all_out[:, dq + 2 * dkv : dq + 2 * dkv + H].float()
        rel_raw = all_out[:, dq + 2 * dkv + H :].view(N, H, d_rel)
        rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
        return q, k, v, rel_states, sinks

    q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

    sinks = F.linear(q_in, wsink.to(dt)).float()
    rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
    rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
    return q, k, v, rel_states, sinks


def _projected_rel_proj(w_rel: torch.Tensor, near_win: int, nfreq: int) -> torch.Tensor:
    """Exact DCT-II projection of `w_rel[near_win:rel_ext]` onto `nfreq` orthonormal modes (matches `inkling_attn_fourier`)."""
    rel_ext = int(w_rel.shape[0])
    near_win = int(near_win)
    nfreq = int(nfreq)
    if nfreq <= 0 or near_win >= rel_ext:
        return w_rel
    L_mid = rel_ext - near_win
    B_dct = inkling_attn_fourier._get_dct_basis(L_mid, nfreq, w_rel.device)
    w_mid_proj = (B_dct.t() @ (B_dct @ w_rel[near_win:].float())).to(w_rel.dtype)
    return torch.cat((w_rel[:near_win], w_mid_proj), dim=0)


def _apply_blexmixv(
    v_raw: torch.Tensor,
    v_in: torch.Tensor,
    ve_l: torch.Tensor,
    ve_gate_1d: torch.Tensor,
    ve_bias_1d: torch.Tensor,
    KV: int,
    hd: int,
) -> torch.Tensor:
    """`BoundaryLexMixV` (`nanotb/351` `-0.00565` BPB): pre-`v_sconv` head-gated blend with batch-hoisted `ve_l` (`[N, KV, hd]`)."""
    N = v_in.shape[0]
    dt = v_in.dtype
    gate_d = min(32, int(v_in.shape[1]))
    sig = torch.sigmoid(
        F.linear(v_in[:, :gate_d].float(), ve_gate_1d.view(KV, gate_d).float(), ve_bias_1d.float())
    ).unsqueeze(-1)
    v_mix = (
        (2.0 * (1.0 - sig)) * v_raw.view(N, KV, hd).float()
        + (2.0 * sig) * ve_l.float()
    ).to(dt)
    return v_mix.reshape(N, KV * hd)


def _sliding_attn_pre_ve(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    ve_l: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_sconv_w: torch.Tensor,
    wv: torch.Tensor,
    v_sconv_w: torch.Tensor,
    ve_gate_1d: torch.Tensor,
    ve_bias_1d: torch.Tensor,
    wsink: torch.Tensor,
    wrel: torch.Tensor,
    rel_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    if q_in is k_in and q_in is v_in:
        dq = H * hd
        dkv = KV * hd
        w_all = torch.cat((wq, wk, wv, wsink, wrel), dim=0)
        all_out = F.linear(q_in, w_all.to(dt))
        q_raw = all_out[:, :dq].view(N, H, hd)
        q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)
        k_raw = all_out[:, dq : dq + dkv]
        v_raw = all_out[:, dq + dkv : dq + 2 * dkv]
        v_mix = _apply_blexmixv(v_raw, v_in, ve_l, ve_gate_1d, ve_bias_1d, KV, hd)
        kv_conv = static_sconv(
            torch.cat((k_raw, v_mix), dim=-1),
            torch.cat((k_sconv_w, v_sconv_w), dim=-1),
            same1, same2, same3,
        )
        k = l2_clip(kv_conv[:, :dkv].view(N, KV, hd), qk_clip)
        v = unweighted_rms_norm_f32(kv_conv[:, dkv:].view(N, KV, hd), eps).to(dt)
        sinks = all_out[:, dq + 2 * dkv : dq + 2 * dkv + H].float()
        rel_raw = all_out[:, dq + 2 * dkv + H :].view(N, H, d_rel)
        rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
        return q, k, v, rel_states, sinks

    q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    v_mix = _apply_blexmixv(v_raw, v_in, ve_l, ve_gate_1d, ve_bias_1d, KV, hd)
    v_conv = static_sconv(v_mix, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

    sinks = F.linear(q_in, wsink.to(dt)).float()
    rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
    rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
    return q, k, v, rel_states, sinks


def _full_attn_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_static_w: torch.Tensor,
    k_wproj: torch.Tensor,
    wv: torch.Tensor,
    v_static_w: torch.Tensor,
    v_wproj: torch.Tensor,
    wsink: torch.Tensor,
    wrel: torch.Tensor,
    rel_scale: torch.Tensor,
    log_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    ls = log_scale[:, None, None]
    dq = H * hd
    qrs = F.linear(q_in, torch.cat((wq, wsink, wrel), dim=0).to(dt))
    q_raw = qrs[:, :dq].view(N, H, hd)
    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(dt)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

    sinks = qrs[:, dq : dq + H].float()
    rel_raw = qrs[:, dq + H :].view(N, H, d_rel)
    rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(dt)
    return q, k, v, rel_states, sinks


def _full_attn_pre_ve(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    ve_l: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_static_w: torch.Tensor,
    k_wproj: torch.Tensor,
    wv: torch.Tensor,
    v_static_w: torch.Tensor,
    v_wproj: torch.Tensor,
    ve_gate_1d: torch.Tensor,
    ve_bias_1d: torch.Tensor,
    wsink: torch.Tensor,
    wrel: torch.Tensor,
    rel_scale: torch.Tensor,
    log_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    ls = log_scale[:, None, None]
    dq = H * hd
    qrs = F.linear(q_in, torch.cat((wq, wsink, wrel), dim=0).to(dt))
    q_raw = qrs[:, :dq].view(N, H, hd)
    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(dt)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    v_mix = _apply_blexmixv(v_raw, v_in, ve_l, ve_gate_1d, ve_bias_1d, KV, hd)
    v_conv = dynamic_sconv(v_mix, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

    sinks = qrs[:, dq : dq + H].float()
    rel_raw = qrs[:, dq + H :].view(N, H, d_rel)
    rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(dt)
    return q, k, v, rel_states, sinks


def _attn_out_and_sconv(
    attn_out: torch.Tensor,
    q_in: torch.Tensor,
    wo_gate: torch.Tensor,
    wo: torch.Tensor,
    pa_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(dt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(dt)
    proj = F.linear(gated, wo.to(dt))
    return static_sconv(proj, pa_sconv_w, same1, same2, same3).float()


def _attn_out_xsa_and_sconv(
    attn_out: torch.Tensor,
    v: torch.Tensor,
    q_in: torch.Tensor,
    wo_gate: torch.Tensor,
    wo: torch.Tensor,
    pa_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
):
    N, H, _hd = attn_out.shape
    KV = v.shape[1]
    dt = q_in.dtype
    v_unit = F.normalize(v.float(), dim=-1, eps=1e-6).repeat_interleave(H // KV, dim=1)
    a_f = attn_out.float()
    a_xsa = a_f - (a_f * v_unit).sum(dim=-1, keepdim=True) * v_unit
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(dt)).float())
    gated = (a_xsa.reshape(N, -1) * gate).to(dt)
    proj = F.linear(gated, wo.to(dt))
    return static_sconv(proj, pa_sconv_w, same1, same2, same3).float()


def _mlp_and_sconv(
    mlp_in_f32: torch.Tensor,
    ln_w: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    eps: float,
    act_dt: torch.dtype,
    x0_f32: torch.Tensor = None,
    x0_gate: torch.Tensor = None,
):
    I = wg.shape[0]
    if x0_gate is not None and x0_f32 is not None:
        mlp_in_f32 = mlp_in_f32 + x0_gate.float() * x0_f32
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(act_dt)
    gu = F.linear(h, torch.cat((wg, wu), dim=0).to(act_dt)).float()
    gate = gu[:, :I]
    up = gu[:, I:]
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(act_dt)
    out = F.linear(act, wd.to(act_dt))
    return static_sconv(out, pm_sconv_w, same1, same2, same3).float()


def _mlp_canond_and_sconv(
    mlp_in_f32: torch.Tensor,
    ln_w: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    canon_d_w: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    eps: float,
    act_dt: torch.dtype,
    x0_f32: torch.Tensor = None,
    x0_gate: torch.Tensor = None,
):
    I = wg.shape[0]
    if x0_gate is not None and x0_f32 is not None:
        mlp_in_f32 = mlp_in_f32 + x0_gate.float() * x0_f32
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(act_dt)
    gu = F.linear(h, torch.cat((wg, wu), dim=0).to(act_dt))
    gate = gu[:, :I].contiguous()
    up = gu[:, I:].contiguous()
    act = inkling_canon_mlp.canon_d_swiglu(gate, up, canon_d_w, same1, same2, same3, gate_cap, up_cap)
    out = F.linear(act.to(act_dt), wd.to(act_dt))
    return static_sconv(out, pm_sconv_w, same1, same2, same3).float()


_SLIDE_PRE = _sliding_attn_pre
_SLIDE_PRE_VE = _sliding_attn_pre_ve
_FULL_PRE = _full_attn_pre
_FULL_PRE_VE = _full_attn_pre_ve
_ATTN_POST = _attn_out_and_sconv
_ATTN_POST_XSA = _attn_out_xsa_and_sconv
_MLP_POST = _mlp_and_sconv
_MLP_POST_CANOND = _mlp_canond_and_sconv


def compile_blocks(**kw):
    """Compile dense projection/norm/short-conv/gate stages (`inkling_static_sconv` & `inkling_sconv` are custom ops)."""
    global _SLIDE_PRE, _SLIDE_PRE_VE, _FULL_PRE, _FULL_PRE_VE, _ATTN_POST, _ATTN_POST_XSA, _MLP_POST, _MLP_POST_CANOND, _MSG_GATE
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _SLIDE_PRE_VE = torch.compile(_sliding_attn_pre_ve, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _FULL_PRE_VE = torch.compile(_full_attn_pre_ve, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _ATTN_POST_XSA = torch.compile(_attn_out_xsa_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MLP_POST_CANOND = torch.compile(_mlp_canond_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        full_every = max(1, int(c.get("full_attn_every", 6)))
        full_offset = int(c.get("full_attn_offset", 5)) % full_every
        self.is_sliding = ((layer_idx % full_every) != full_offset)
        self.is_loop_layer = (c["loop_start"] <= layer_idx < c["loop_end"])
        self.has_msg_gates = bool(self.is_loop_layer and int(c.get("loop_num_passes", 1)) > 1)
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.ar_reset_boundary = bool(c.get("ar_reset_boundary", not bool(c.get("use_holo_dual", False))))
        self.use_holo_dual = bool(c.get("use_holo_dual", False)) and (layer_idx == 0)
        # `BoundaryLexMixV` (`nanotb/351` `-0.00565` BPB): 8 active layers (`[1,2,3,5,7,8,9,11]` at 12L -> 24+8=32 `(KV*hd,D)` Muon matrices, `0%` ZeRO-1 padding)
        self.has_blexmixv = bool(c.get("use_blexmixv", True)) and (
            ((layer_idx + 1) % 2 == 0) or ((layer_idx + 1) % 3 == 0)
        )
        self.use_canon_d = bool(c.get("use_canon_d", False))
        self.use_xsa = (not self.is_sliding) and bool(c.get("use_xsa_full", False))
        self.use_sublayer_scale = bool(c.get("sublayer_scale", False))
        self.attn_scale_init = float(c.get("attn_scale_init", 2.0))
        self.mlp_scale_init = float(c.get("mlp_scale_init", 0.5))
        self.ve_gate_d = min(32, D)
        self.ve_gate_init_bias = float(c.get("ve_gate_init_bias", -1.5))
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.fourier_rel_near = int(c.get("fourier_rel_near", 64))
        self.fourier_rel_freqs = int(c.get("fourier_rel_freqs", 32))
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]

        if self.use_holo_dual:
            self.holo_projs = nn.ModuleList([nn.Linear(D, D, bias=False) for _ in range(len(HOLO_GAMMAS))])
            self.holo_gate = nn.Parameter(torch.zeros(D))
        else:
            self.holo_projs = None
            self.register_parameter("holo_gate", None)
        self._eval_holo_cat = None

        if layer_idx > 0:
            if self.is_sliding:
                self.attn_res_query = nn.Parameter(torch.zeros(D))
            else:
                self.attn_res_query = nn.Parameter(torch.zeros(3, 1, D))
        else:
            self.register_parameter("attn_res_query", None)
        self.mlp_res_query = nn.Parameter(torch.zeros(D))

        if self.is_sliding:
            self.input_layernorm = nn.Parameter(torch.ones(D))
        else:
            self.q_input_layernorm = nn.Parameter(torch.ones(D))
            self.k_input_layernorm = nn.Parameter(torch.ones(D))
            self.v_input_layernorm = nn.Parameter(torch.ones(D))
        self.post_attention_layernorm = nn.Parameter(torch.ones(D))

        self.q_proj = nn.Linear(D, H * hd, bias=False)
        self.q_scale = nn.Parameter(torch.ones(H * hd))
        self.k_proj = nn.Linear(D, KV * hd, bias=False)
        self.v_proj = nn.Linear(D, KV * hd, bias=False)
        if self.is_sliding:
            self.k_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.v_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
        else:
            self.k_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.k_sconv_proj = nn.Linear(D, KV * sconv, bias=False)
            self.v_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.v_sconv_proj = nn.Linear(D, KV * sconv, bias=False)
        self.o_gate_proj = nn.Linear(D, H * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)
        self.sink_proj = nn.Linear(D, H, bias=False)
        self.rel_linear = nn.Linear(D, H * d_rel, bias=False)
        self.rel_scale = nn.Parameter(torch.ones(H * d_rel))
        self.rel_proj = nn.Linear(d_rel, rel_ext, bias=False)

        self.post_attn_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        self.post_mlp_sconv = nn.Parameter(torch.zeros(sconv, 1, D))

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)
        if self.use_canon_d:
            # Zero-init 3-tap causal history `Canon-D` (`ndim=3` -> Adam in `ShardedInklingMuonH`)
            self.canon_d_w = nn.Parameter(torch.zeros(1, 3, 2 * I))
        else:
            self.register_parameter("canon_d_w", None)
        if self.use_sublayer_scale:
            self.post_attn_scale = nn.Parameter(torch.full((D,), self.attn_scale_init))
            self.post_mlp_scale = nn.Parameter(torch.full((D,), self.mlp_scale_init))
        else:
            self.register_parameter("post_attn_scale", None)
            self.register_parameter("post_mlp_scale", None)

        if self.has_blexmixv:
            self.ve_proj = nn.Linear(D, KV * hd, bias=False)
            self.ve_gate_1d = nn.Parameter(torch.zeros(KV * self.ve_gate_d))
            self.ve_bias_1d = nn.Parameter(torch.full((KV,), self.ve_gate_init_bias))
        else:
            self.ve_proj = None
            self.register_parameter("ve_gate_1d", None)
            self.register_parameter("ve_bias_1d", None)

        # `KERNELS.md §3 (#0fcdb9c)`: skip dead MessageGate modules when `loop_num_passes == 1`
        if self.has_msg_gates:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        normed_blocks: list[torch.Tensor],
        messages,
        meta,
        ve_l=None,
        x0_f32: torch.Tensor = None,
        x0_gate: torch.Tensor = None,
    ):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states

        if self.is_sliding:
            h_in = hidden_states if self.attn_res_query is None else _BLOCK_AR(
                normed_blocks, hidden_states, self.attn_res_query, self.eps
            )
            if messages is None or not self.has_msg_gates:
                q_in = k_in = v_in = rms_norm_f32(h_in, self.input_layernorm, self.eps).to(dtype)
            else:
                qm, km, vm, _ = messages
                q_in = rms_norm_f32(self.q_msg_gate(h_in, qm), self.input_layernorm, self.eps).to(dtype)
                k_in = rms_norm_f32(self.k_msg_gate(h_in, km), self.input_layernorm, self.eps).to(dtype)
                v_in = rms_norm_f32(self.v_msg_gate(h_in, vm), self.input_layernorm, self.eps).to(dtype)
            if self.has_blexmixv and ve_l is not None:
                q, k, v, rel_states, sinks = _SLIDE_PRE_VE(
                    q_in, k_in, v_in, ve_l,
                    self.q_proj.weight, self.q_scale,
                    self.k_proj.weight, self.k_sconv,
                    self.v_proj.weight, self.v_sconv,
                    self.ve_gate_1d, self.ve_bias_1d,
                    self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                    same1, same2, same3,
                    self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                )
            else:
                q, k, v, rel_states, sinks = _SLIDE_PRE(
                    q_in, k_in, v_in,
                    self.q_proj.weight, self.q_scale,
                    self.k_proj.weight, self.k_sconv,
                    self.v_proj.weight, self.v_sconv,
                    self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                    same1, same2, same3,
                    self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                )
        else:
            if self.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = _BLOCK_AR(normed_blocks, hidden_states, self.attn_res_query, self.eps)
            if messages is not None and self.has_msg_gates:
                qm, km, vm, _ = messages
                qh = self.q_msg_gate(qh, qm)
                kh = self.k_msg_gate(kh, km)
                vh = self.v_msg_gate(vh, vm)
            q_in = rms_norm_f32(qh, self.q_input_layernorm, self.eps).to(dtype)
            k_in = rms_norm_f32(kh, self.k_input_layernorm, self.eps).to(dtype)
            v_in = rms_norm_f32(vh, self.v_input_layernorm, self.eps).to(dtype)
            if self.has_blexmixv and ve_l is not None:
                q, k, v, rel_states, sinks = _FULL_PRE_VE(
                    q_in, k_in, v_in, ve_l,
                    self.q_proj.weight, self.q_scale,
                    self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                    self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                    self.ve_gate_1d, self.ve_bias_1d,
                    self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                    log_scale, same1, same2, same3,
                    self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                )
            else:
                q, k, v, rel_states, sinks = _FULL_PRE(
                    q_in, k_in, v_in,
                    self.q_proj.weight, self.q_scale,
                    self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                    self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                    self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                    log_scale, same1, same2, same3,
                    self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                )

        if q.is_cuda and self.fourier_rel_freqs > 0 and inkling_attn_fourier._HAS_TRITON:
            attn_out = inkling_attn_fourier.inkling_attn_fourier(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                near_win=self.fourier_rel_near, nfreq=self.fourier_rel_freqs,
            )
        elif q.is_cuda and inkling_split_band_attn is not None and inkling_attn_fourier._HAS_TRITON:
            attn_out = inkling_split_band_attn.inkling_split_band_attn(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
            )
        else:
            w_rel_eff = (
                _projected_rel_proj(self.rel_proj.weight, self.fourier_rel_near, self.fourier_rel_freqs)
                if self.fourier_rel_freqs > 0
                else self.rel_proj.weight
            )
            attn_out = inkling_attn_ref(
                q, k, v, rel_states, w_rel_eff, sinks,
                cu_seqlens, self.is_sliding, self.window, self.rel_ext,
            )

        if self.use_xsa:
            a_f32 = _ATTN_POST_XSA(
                attn_out, v, q_in, self.o_gate_proj.weight, self.o_proj.weight,
                self.post_attn_sconv, same1, same2, same3,
            )
        else:
            a_f32 = _ATTN_POST(
                attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
                self.post_attn_sconv, same1, same2, same3,
            )
        if self.post_attn_scale is not None:
            a_f32 = a_f32 * self.post_attn_scale.float()
        if self.is_block_boundary:
            normed_br = unweighted_rms_norm_f32(block_residual, self.eps).to(dtype)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32 if self.ar_reset_boundary else (block_residual.float() + a_f32)
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        m_in = _BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
        if messages is not None and self.has_msg_gates:
            m_in = self.mlp_msg_gate(m_in, messages[3])
        if self.use_canon_d and self.canon_d_w is not None:
            m_f32 = _MLP_POST_CANOND(
                m_in, self.post_attention_layernorm,
                self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.canon_d_w, self.post_mlp_sconv, same1, same2, same3,
                self.gate_cap, self.up_cap, self.eps, dtype, x0_f32, x0_gate,
            )
        else:
            m_f32 = _MLP_POST(
                m_in, self.post_attention_layernorm,
                self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps, dtype, x0_f32, x0_gate,
            )
        if self.post_mlp_scale is not None:
            m_f32 = m_f32 * self.post_mlp_scale.float()
        return (residual + m_f32).to(dtype), normed_br


def rows_to_owners_4v(rows_v3: torch.Tensor):
    """Converts `[V, 3]` lexical surface rows (`lexical.py`) to `(owners_4v [4, V], is_owner_4v [4, V])`."""
    V = int(rows_v3.shape[0])
    idx = torch.arange(V, device=rows_v3.device, dtype=torch.long)
    owners_4v = torch.stack([idx, rows_v3[:, 0], rows_v3[:, 1], rows_v3[:, 2]], dim=0).contiguous()
    is_owner_4v = (owners_4v == idx.unsqueeze(0)).contiguous()
    return owners_4v, is_owner_4v


class Inkling2Mini(nn.Module):
    def __init__(self, c=CONFIG, skip_init: bool = False):
        super().__init__()
        self.c = dict(c)
        assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_num_passes"] >= 1
        V, D = int(self.c["vocab"]), int(self.c["hidden"])
        self.n_ctrl_bos = max(0, int(self.c.get("n_ctrl_bos", 0)))
        self.use_smear = bool(self.c.get("use_smear", True))
        self.use_blexmixv = bool(self.c.get("use_blexmixv", True))
        self.embed = nn.Embedding(V + self.n_ctrl_bos, D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        if self.use_smear:
            # 1D saddle-free post-`embed_norm` `<eos>`-isolated `SmearGate` -> routed to Adam in `ShardedInklingMuonH`
            self.smear_proj = nn.Parameter(torch.zeros(D))
            self.smear_bias = nn.Parameter(torch.full((1,), -2.0))
        else:
            self.register_parameter("smear_proj", None)
            self.register_parameter("smear_bias", None)
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(self.c["layers"])])
        self._ve_indices = []
        for li, blk in enumerate(self.layers):
            if blk.has_blexmixv and blk.ve_proj is not None:
                blk._ve_slot = len(self._ve_indices)
                self._ve_indices.append(li)
            else:
                blk._ve_slot = -1
        self.num_ve = len(self._ve_indices)
        if int(self.c["loop_num_passes"]) > 1:
            num_loop = self.c["loop_end"] - self.c["loop_start"]
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        self.use_x0_mlp_anchor = bool(self.c.get("use_x0_mlp_anchor", False))
        if self.use_x0_mlp_anchor:
            num_loop_v = int(self.c["loop_end"]) - int(self.c["loop_start"])
            total_visits = int(self.c["layers"]) + (int(self.c["loop_num_passes"]) - 1) * num_loop_v
            x0_init = float(self.c.get("x0_mlp_init", 0.08))
            self.x0_mlp_gates = nn.Parameter(torch.full((total_visits,), x0_init, dtype=torch.float32))
        else:
            self.register_parameter("x0_mlp_gates", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=False)
        self.head_bias_mode = str(self.c.get("head_bias_mode", "none"))
        if self.head_bias_mode == "learn_lse0":
            self.head_bias = nn.Parameter(torch.zeros(V, dtype=torch.float32))
        elif self.head_bias_mode == "fixed_lse0":
            self.register_buffer("head_bias", torch.zeros(V, dtype=torch.float32))
        else:
            self.register_parameter("head_bias", None)
        if bool(self.c.get("has_id_inv_tau", False)):
            self.register_buffer("id_inv_tau", torch.ones(V, dtype=torch.float32))
        else:
            self.register_buffer("id_inv_tau", None)

        self._surface_rows = None
        self._head_surface_rows = None
        self.embed_surf_owners = None
        self.head_surf_owners = None
        self._surface_variant = 0
        self._emb_drop_p = float(self.c.get("emb_drop_p", 0.0))
        self._ws_dirty = True

        if not skip_init and not self.embed.weight.is_meta:
            self.reset_parameters(1337)

    def mark_weights_dirty(self):
        self._ws_dirty = True
        if len(self.layers) > 0:
            self.layers[0]._eval_holo_cat = None

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        res = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self._ws_dirty = True
        if len(self.layers) > 0:
            self.layers[0]._eval_holo_cat = None
        return res

    def set_emb_drop(self, p: float):
        self._emb_drop_p = max(0.0, float(p))

    @torch.no_grad()
    def set_head_bias_(self, bias_1d: torch.Tensor):
        if self.head_bias is not None:
            self.head_bias.copy_(bias_1d.to(device=self.head_bias.device, dtype=torch.float32))
            self._ws_dirty = True

    @torch.no_grad()
    def set_id_inv_tau_(self, tau_1d: torch.Tensor):
        t_clean = tau_1d.detach().to(device=self.lm_head.weight.device, dtype=torch.float32).contiguous()
        self.register_buffer("id_inv_tau", t_clean, persistent=True)
        self.c["has_id_inv_tau"] = True
        self._ws_dirty = True

    def attach_surface_rows(self, rows: torch.Tensor, variant: int = 0):
        r_dev = rows.to(device=self.embed.weight.device, dtype=torch.long)
        tot_v = self.embed.weight.shape[0]
        if r_dev.shape[0] < tot_v:
            ext = torch.arange(r_dev.shape[0], tot_v, device=r_dev.device, dtype=torch.long).unsqueeze(1).expand(-1, r_dev.shape[1])
            r_dev = torch.cat([r_dev, ext], dim=0)
        self._surface_rows = r_dev.contiguous()
        self._surface_variant = int(variant)
        self.embed_surf_owners, emb_is_owner = rows_to_owners_4v(self._surface_rows)
        return emb_is_owner

    def attach_head_surface_rows(self, rows: torch.Tensor, variant: int = 0):
        V_h = self.lm_head.weight.shape[0]
        r_dev = rows[:V_h].to(device=self.lm_head.weight.device, dtype=torch.long).contiguous()
        self._head_surface_rows = r_dev
        self._surface_variant = int(variant)
        self.head_surf_owners, head_is_owner = rows_to_owners_4v(self._head_surface_rows)
        return head_is_owner

    @torch.no_grad()
    def fold_surface_rows(self):
        if self._surface_rows is not None:
            dev = self.embed.weight.device
            V_tot = self.embed.weight.shape[0]
            all_ids = torch.arange(V_tot, device=dev, dtype=torch.long)
            folded = lexical.embed(all_ids, self.embed.weight, self._surface_rows.to(dev), variant=self._surface_variant)
            self.embed.weight.copy_(folded)
            self._surface_rows = None
            self.embed_surf_owners = None
            self._ws_dirty = True
        if self._head_surface_rows is not None:
            lexical.fold_surface_rows_(self.lm_head.weight, self._head_surface_rows, variant=self._surface_variant)
            self._head_surface_rows = None
            self.head_surf_owners = None
            self._ws_dirty = True

    @torch.no_grad()
    def strip_ctrl_embed_rows(self):
        V = int(self.c["vocab"])
        if self.embed.weight.shape[0] > V:
            new_emb = nn.Embedding(
                V, self.embed.weight.shape[1],
                device=self.embed.weight.device, dtype=self.embed.weight.dtype,
            )
            new_emb.weight.copy_(self.embed.weight[:V])
            self.embed = new_emb
        if self._surface_rows is not None and self._surface_rows.shape[0] > V:
            self._surface_rows = self._surface_rows[:V].contiguous()
            self.embed_surf_owners, _ = rows_to_owners_4v(self._surface_rows)
        self.n_ctrl_bos = 0
        self.c["n_ctrl_bos"] = 0
        self._ws_dirty = True

    def embed_tokens(self, ids_flat: torch.Tensor) -> torch.Tensor:
        if self._surface_rows is not None:
            if self._surface_rows.device != ids_flat.device:
                self._surface_rows = self._surface_rows.to(ids_flat.device)
            raw = lexical.embed(ids_flat, self.embed.weight, self._surface_rows, variant=self._surface_variant)
        else:
            raw = self.embed(ids_flat)
        if self.training and self._emb_drop_p > 0.0:
            raw = F.dropout(raw, p=self._emb_drop_p, training=True)
        return raw

    @torch.no_grad()
    def init_weights(self, seed: int = 1337):
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        dev = self.embed.weight.device

        def tn(shape):
            t = torch.empty(shape, dtype=torch.float32)
            nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)
            return t.to(dev)

        V = int(self.c["vocab"])
        D = int(self.c["hidden"])
        sconv_std = float(self.c.get("sconv_init_std", 0.02))
        emb_div = math.sqrt(D) if bool(self.c.get("emb_sqrtD", False)) else float(D)
        z_emb = tn((V, D))
        self.embed.weight[:V].copy_(z_emb / emb_div)
        if bool(self.c.get("indep_head", True)):
            z_head = tn((V, D))
            self.lm_head.weight.copy_(z_head / math.sqrt(D))
        else:
            self.lm_head.weight.copy_(z_emb / math.sqrt(D))

        if self.embed.weight.shape[0] > V:
            bos_idx = max(0, min(V - 1, int(self.c.get("bos_id", 0))))
            self.embed.weight[V:].copy_(
                self.embed.weight[bos_idx].unsqueeze(0).expand(self.embed.weight.shape[0] - V, -1)
            )

        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        if self.smear_proj is not None:
            self.smear_proj.zero_()
            self.smear_bias.fill_(-2.0)
        self.final_input_query.zero_()
        if self.head_bias is not None:
            self.head_bias.zero_()
        if self.message_queries is not None:
            self.message_queries.zero_()
        if self.x0_mlp_gates is not None:
            self.x0_mlp_gates.fill_(float(self.c.get("x0_mlp_init", 0.08)))
        mlp_down_r = float(self.c.get("mlp_down_radius_scale", 1.0))

        g_ve = torch.Generator(device="cpu").manual_seed(int(seed) + 77777)

        def tn_ve(shape):
            t = torch.empty(shape, dtype=torch.float32)
            nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g_ve)
            return t.to(dev)

        g_holo = torch.Generator(device="cpu").manual_seed(int(seed) + 55555)

        def tn_holo(shape):
            t = torch.empty(shape, dtype=torch.float32)
            nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g_holo)
            return t.to(dev)

        for blk in self.layers:
            holo_set = set(blk.holo_projs) if blk.holo_projs is not None else set()
            for m in blk.modules():
                if isinstance(m, nn.Linear) and (m is not blk.ve_proj) and (m not in holo_set):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if blk.holo_projs is not None:
                holo_fan_in = float(len(blk.holo_projs) * D)
                for hm in blk.holo_projs:
                    hm.weight.copy_(tn_holo(hm.weight.shape) / math.sqrt(holo_fan_in))
                blk.holo_gate.zero_()
            blk._eval_holo_cat = None
            if mlp_down_r != 1.0:
                blk.down_proj.weight.mul_(mlp_down_r)
            if blk.canon_d_w is not None:
                blk.canon_d_w.zero_()
            if blk.post_attn_scale is not None:
                blk.post_attn_scale.fill_(float(blk.attn_scale_init))
            if blk.post_mlp_scale is not None:
                blk.post_mlp_scale.fill_(float(blk.mlp_scale_init))
            if blk.has_blexmixv and blk.ve_proj is not None:
                blk.ve_proj.weight.copy_(tn_ve(blk.ve_proj.weight.shape) / math.sqrt(blk.ve_proj.weight.shape[1]))
                blk.ve_gate_1d.zero_()
                blk.ve_bias_1d.fill_(float(blk.ve_gate_init_bias))
            if blk.attn_res_query is not None:
                blk.attn_res_query.zero_()
            blk.mlp_res_query.zero_()
            if blk.is_sliding:
                blk.input_layernorm.fill_(1.0)
                blk.k_sconv.copy_(tn(blk.k_sconv.shape) * sconv_std)
                blk.v_sconv.copy_(tn(blk.v_sconv.shape) * sconv_std)
            else:
                blk.q_input_layernorm.fill_(1.0)
                blk.k_input_layernorm.fill_(1.0)
                blk.v_input_layernorm.fill_(1.0)
                blk.k_sconv_static.zero_()
                blk.v_sconv_static.zero_()
            blk.post_attention_layernorm.fill_(1.0)
            blk.q_scale.fill_(1.0)
            blk.rel_scale.fill_(1.0)
            blk.post_attn_sconv.copy_(tn(blk.post_attn_sconv.shape) * sconv_std)
            blk.post_mlp_sconv.copy_(tn(blk.post_mlp_sconv.shape) * sconv_std)
        self._ws_dirty = True

    reset_parameters = init_weights

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        hb_n = self.head_bias.numel() if isinstance(self.head_bias, nn.Parameter) else 0
        head = self.lm_head.weight.numel() + hb_n
        non_emb = total - emb - head
        return dict(
            total_params=total,
            embed_params=emb,
            lm_head_params=head,
            embed_plus_head_params=emb + head,
            non_embed_params=non_emb,
        )

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes: int = None):
        """ids [N] (flattened windows) -> final-normed hidden states [N, D]."""
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        N = int(ids.numel())
        use_bf16 = (
            ids.is_cuda
            or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1"
        )
        act_dt = torch.bfloat16 if use_bf16 else torch.float32
        if N == 0:
            return torch.empty((0, self.c["hidden"]), dtype=act_dt, device=ids.device)

        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, N, self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        doc_start._split_band_pack = {}
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens)

        raw = self.embed_tokens(ids)
        x_norm = rms_norm_f32(raw, self.embed_norm, eps).to(act_dt)
        x0_f32 = x_norm.float() if self.x0_mlp_gates is not None else None
        if self.use_blexmixv and self._ve_indices:
            w_ve_cat = torch.cat([self.layers[i].ve_proj.weight.to(act_dt) for i in self._ve_indices], dim=0)
            ve_cat = F.linear(x_norm, w_ve_cat).view(
                N, len(self._ve_indices), int(self.c["kv_heads"]), int(self.c["head_dim"])
            )
        else:
            ve_cat = None
        if self.use_smear and self.smear_proj is not None and N > 1:
            g_sm = 0.20 * torch.sigmoid(
                F.linear(x_norm, self.smear_proj.unsqueeze(0).to(act_dt)).float() + self.smear_bias.float()
            )
            prev_h = F.pad(x_norm[:-1].float() * same1, (0, 0, 1, 0))
            hidden_states = ((1.0 - g_sm) * x_norm.float() + g_sm * prev_h).to(act_dt)
        else:
            hidden_states = x_norm

        b0 = self.layers[0]
        if b0.holo_projs is not None:
            hb = holo_ema_bank(hidden_states, doc_start, doc_end, cu_seqlens)
            w_holo = (
                b0._eval_holo_cat
                if (not self.training and b0._eval_holo_cat is not None)
                else torch.cat([m.weight for m in b0.holo_projs], dim=1)
            ).to(act_dt)
            hp = F.linear(hb, w_holo).float()
            hidden_states = (hidden_states.float() + b0.holo_gate.float() * hp).to(act_dt)
            normed_blocks: list[torch.Tensor] = [unweighted_rms_norm_f32(hp, eps).to(act_dt)]
        else:
            normed_blocks: list[torch.Tensor] = []
        loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]
        visit_idx = 0

        for blk in self.layers[:loop_start]:
            ve_l = ve_cat[:, blk._ve_slot] if (ve_cat is not None and blk._ve_slot >= 0) else None
            xg = self.x0_mlp_gates[visit_idx] if self.x0_mlp_gates is not None else None
            visit_idx += 1
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_l, x0_f32, xg)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)
        use_ckpt = torch.is_grad_enabled() and bool(self.c.get("checkpoint_loop", False))

        for blk in self.layers[loop_start:loop_end]:
            ve_l = ve_cat[:, blk._ve_slot] if (ve_cat is not None and blk._ve_slot >= 0) else None
            xg = self.x0_mlp_gates[visit_idx] if self.x0_mlp_gates is not None else None
            visit_idx += 1
            if use_ckpt:
                new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, ve_l, x0_f32, xg, use_reentrant=False)
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_l, x0_f32, xg)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        for _ in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
            for li, blk in enumerate(self.layers[loop_start:loop_end]):
                msgs_i = all_msgs[li].unbind(0)
                ve_l = ve_cat[:, blk._ve_slot] if (ve_cat is not None and blk._ve_slot >= 0) else None
                xg = self.x0_mlp_gates[visit_idx] if self.x0_mlp_gates is not None else None
                visit_idx += 1
                if use_ckpt:
                    new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, msgs_i, meta, ve_l, x0_f32, xg, use_reentrant=False)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta, ve_l, x0_f32, xg)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        for blk in self.layers[loop_end:]:
            ve_l = ve_cat[:, blk._ve_slot] if (ve_cat is not None and blk._ve_slot >= 0) else None
            xg = self.x0_mlp_gates[visit_idx] if self.x0_mlp_gates is not None else None
            visit_idx += 1
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_l, x0_f32, xg)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        final_h = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        return rms_norm_f32(final_h, self.norm, eps).to(act_dt)


MHGAU = Inkling2Mini


class _M:
    """Pure-static, strictly causal and stateless Spec §8.2 model wrapper (`0.0 s` extra eval cost)."""

    def __init__(self, model: Inkling2Mini, tok, device, context: int, num_passes: int = None):
        self.model = model
        self.tok = tok
        self.device = torch.device(device)
        # `nanotb/bpb.py` automatically sets `L = ctx - 1` and prepends `M.bos_id` on continuation windows `lo > 0`
        # whenever `M.bos_id is not None` (`EvalSinkBOS` 100% aligned with `PackingLoader(interior_sink_bos=True)`).
        if bool(model.c.get("eval_sink_bos", True)):
            self.bos_id = int(model.c.get("bos_id", getattr(tok, "bos_id", 0)))
        else:
            self.bos_id = None
        self.eos_id = int(model.c.get("eos_id", getattr(tok, "eos_id", EOS_ID)))
        self.context = int(context)
        self.num_passes = num_passes
        self._is_custom = isinstance(tok, CopyTikTok)
        use_bf16 = (
            self.device.type == "cuda"
            or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1"
        )
        head_dt = torch.bfloat16 if use_bf16 else torch.float32
        w_src = (
            lexical.compose_vocab(model.lm_head.weight.detach(), model._head_surface_rows, variant=model._surface_variant)
            if getattr(model, "_head_surface_rows", None) is not None
            else model.lm_head.weight.detach()
        )
        self._W_head = w_src.to(device=self.device, dtype=head_dt).contiguous()
        hb = getattr(model, "head_bias", None)
        self._b_head = hb.detach().to(device=self.device, dtype=torch.float32).contiguous() if hb is not None else None
        id_tau = getattr(model, "id_inv_tau", None)
        self._id_inv_tau = (
            id_tau.detach().to(device=self.device, dtype=torch.float32).contiguous()
            if id_tau is not None
            else None
        )

    def eval(self):
        self.model.eval()
        return self

    def tokenize(self, text: str):
        if self._is_custom:
            return self.tok.encode(text)
        return self.tok.encode(text, add_special_tokens=False).ids

    def token_offsets(self, text: str):
        if self._is_custom:
            return self.tok.token_offsets(text)
        return self.tok.encode(text, add_special_tokens=False).offsets

    def detokenize(self, ids):
        if self._is_custom:
            return self.tok.decode(ids)
        return self.tok.decode(list(ids), skip_special_tokens=False)

    @torch.no_grad()
    def logits(self, ids):
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        if B * T == 0:
            return torch.empty(B, T, self._W_head.shape[0], dtype=torch.float32, device=self.device)
        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
        ids_flat = ids.reshape(-1)
        h = self.model.hidden(ids_flat, cu, mx, num_passes=self.num_passes)
        W = self._W_head if self._W_head.dtype == h.dtype else self._W_head.to(h.dtype)
        V = W.shape[0]
        Wt = W.t()
        use_mm_f32 = (h.is_cuda and h.dtype in (torch.bfloat16, torch.float16))
        out = torch.empty(B * T, V, dtype=torch.float32, device=self.device)
        id_tau = self._id_inv_tau
        for i in range(0, B * T, 4096):
            hi = h[i : i + 4096]
            lc = (
                torch._C._VariableFunctions.mm(hi, Wt, out_dtype=torch.float32)
                if use_mm_f32
                else (hi @ Wt).float()
            )
            if self._b_head is not None:
                lc.add_(self._b_head)
            if id_tau is not None:
                lc.mul_(id_tau.index_select(0, ids_flat[i : i + 4096].clamp(0, V - 1)).unsqueeze(-1))
            out[i : i + 4096] = lc
        return out.view(B, T, -1)


class _EnsembleM:
    """Pure-static, strictly causal and stateless Spec §8.2 K-member Inkling2Mini ensemble wrapper."""

    def __init__(
        self, wraps: list, weights: list, beta_geo: float, tok, device, context: int, ens_id_inv_tau: torch.Tensor = None
    ):
        assert len(wraps) >= 1
        self.wraps = list(wraps)
        self.tok = tok
        self.device = torch.device(device)
        self.bos_id = self.wraps[0].bos_id
        self.eos_id = self.wraps[0].eos_id
        self.context = int(context)
        self._is_custom = isinstance(tok, CopyTikTok)
        w_raw = [max(0.0, float(w)) for w in weights]
        s_w = sum(w_raw)
        if s_w <= 0.0:
            w_raw = [1.0 / len(wraps)] * len(wraps)
        else:
            w_raw = [w / s_w for w in w_raw]
        active = [(wk, wk_w) for wk, wk_w in zip(self.wraps, w_raw) if wk_w > 1e-6]
        if not active:
            active = [(self.wraps[0], 1.0)]
        self.active_wraps = [a[0] for a in active]
        w_act = [a[1] for a in active]
        s_act = sum(w_act)
        self.weights = [w / s_act for w in w_act]
        self.beta_geo = float(max(0.0, min(1.0, float(beta_geo))))
        self._log_w = torch.tensor(
            [math.log(max(w, 1e-12)) for w in self.weights],
            dtype=torch.float32,
            device=self.device,
        ).view(-1, 1, 1)
        self._w_vec = torch.tensor(
            self.weights, dtype=torch.float32, device=self.device
        ).view(-1, 1, 1)
        self._ens_id_inv_tau = (
            ens_id_inv_tau.detach().to(device=self.device, dtype=torch.float32).contiguous()
            if ens_id_inv_tau is not None
            else None
        )

    def eval(self):
        for wk in self.wraps:
            wk.eval()
        return self

    def tokenize(self, text: str):
        return self.wraps[0].tokenize(text)

    def token_offsets(self, text: str):
        return self.wraps[0].token_offsets(text)

    def detokenize(self, ids):
        return self.wraps[0].detokenize(ids)

    @torch.no_grad()
    def logits(self, ids):
        if len(self.active_wraps) == 1 and self._ens_id_inv_tau is None:
            return self.active_wraps[0].logits(ids)
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        V = self.active_wraps[0]._W_head.shape[0]
        if B * T == 0:
            return torch.empty(B, T, V, dtype=torch.float32, device=self.device)
        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
        ids_flat = ids.reshape(-1)
        hs = []
        Wts = []
        bs = []
        id_taus = []
        for wk in self.active_wraps:
            hk = wk.model.hidden(ids_flat, cu, mx, num_passes=wk.num_passes)
            Wk = wk._W_head if wk._W_head.dtype == hk.dtype else wk._W_head.to(hk.dtype)
            hs.append(hk)
            Wts.append(Wk.t())
            bs.append(wk._b_head)
            id_taus.append(wk._id_inv_tau)
        use_mm_f32 = (hs[0].is_cuda and hs[0].dtype in (torch.bfloat16, torch.float16))
        out = torch.empty(B * T, V, dtype=torch.float32, device=self.device)
        b_geo = self.beta_geo
        ens_tau = self._ens_id_inv_tau
        need_ids_chunk = ens_tau is not None or any(t_k is not None for t_k in id_taus)
        for i in range(0, B * T, 4096):
            ids_chunk = ids_flat[i : i + 4096].clamp(0, V - 1) if need_ids_chunk else None
            lps = []
            for hk, Wt_k, b_k, tau_k in zip(hs, Wts, bs, id_taus):
                hi = hk[i : i + 4096]
                raw_k = (
                    torch._C._VariableFunctions.mm(hi, Wt_k, out_dtype=torch.float32)
                    if use_mm_f32
                    else (hi @ Wt_k).float()
                )
                if b_k is not None:
                    raw_k.add_(b_k)
                if tau_k is not None:
                    raw_k.mul_(tau_k.index_select(0, ids_chunk).unsqueeze(-1))
                lps.append(F.log_softmax(raw_k, dim=-1))
            lp_stack = torch.stack(lps, dim=0)
            lp_lin = torch.logsumexp(lp_stack + self._log_w, dim=0)
            if b_geo > 0.0:
                lp_poe = (lp_stack * self._w_vec).sum(dim=0)
                z_ens = (1.0 - b_geo) * lp_lin + b_geo * lp_poe
            else:
                z_ens = lp_lin
            if ens_tau is not None:
                z_ens = z_ens * ens_tau.index_select(0, ids_chunk).unsqueeze(-1)
            out[i : i + 4096] = z_ens
        return out.view(B, T, V)


def _load_inkling_ckpt(ckpt_path: str, m_cfg: dict, device) -> Inkling2Mini:
    dev = torch.device(device)
    use_bf16 = (
        dev.type == "cuda"
        or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1"
    )
    sd = torch.load(ckpt_path, map_location=dev, weights_only=True)
    for k, v in list(sd.items()):
        if torch.is_tensor(v):
            if v.ndim == 2 and not k.endswith("rel_proj.weight"):
                sd[k] = v.to(device=dev, dtype=(torch.bfloat16 if use_bf16 else torch.float32)).contiguous()
            else:
                sd[k] = v.to(device=dev, dtype=torch.float32).contiguous()
    with torch.device("meta"):
        net = Inkling2Mini(m_cfg, skip_init=True)
    net.load_state_dict(sd, assign=True)
    b0 = net.layers[0]
    if b0.holo_projs is not None:
        b0._eval_holo_cat = torch.cat([m.weight for m in b0.holo_projs], dim=1).contiguous()
    net.eval()
    return net


def load(out_dir, device):
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        tok = CopyTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)
    ens_cfg = cfg.get("ensemble")
    if isinstance(ens_cfg, dict) and len(ens_cfg.get("members") or []) >= 2:
        wraps = []
        seq_len = int(cfg.get("model", {}).get("seq_len", 32768))
        for m_spec in ens_cfg["members"]:
            m_cfg = m_spec["model"]
            ckpt_p = os.path.join(out_dir, m_spec["ckpt"])
            net_k = _load_inkling_ckpt(ckpt_p, m_cfg, device)
            wraps.append(_M(net_k, tok, device, int(m_cfg.get("seq_len", seq_len))))
        ens_weights = ens_cfg.get(
            "weights",
            [float(m_spec.get("weight", 1.0 / len(wraps))) for m_spec in ens_cfg["members"]],
        )
        ens_tau = None
        ens_tau_ckpt = ens_cfg.get("id_inv_tau_ckpt")
        if ens_tau_ckpt:
            ens_tau_p = os.path.join(out_dir, str(ens_tau_ckpt))
            if os.path.isfile(ens_tau_p):
                ens_tau = torch.load(ens_tau_p, map_location=torch.device(device), weights_only=True)
        return _EnsembleM(
            wraps,
            ens_weights,
            float(ens_cfg.get("beta_geo", 0.0)),
            tok,
            device,
            seq_len,
            ens_id_inv_tau=ens_tau,
        )
    model = _load_inkling_ckpt(os.path.join(out_dir, "model.pt"), cfg["model"], device)
    return _M(model, tok, device, cfg["model"]["seq_len"])
