"""1-Stage Learned Dynamic Byte-Chunking H-Net Wrapper + Lossless UTF-8 Byte Tokenizer for Inkling 2 Mini.

Implements Cartesia's "From Tokens to Bytes" Parts I & II (`/opt/start/refs/cartesia_bytes/`) + Hwang et al. 2025
H-Net learned dynamic byte chunking strictly around the frozen `/opt/start/data_ref` v2 12L x 1024D single-pass
Inkling 2 Mini main network:

  1. `ByteTokenizer` (`V = 264`: UTF-8 bytes `0..255`, `BOS = 256`, `EOS = 257`, `258..263` unused padding so
     `V % 8 == 0` for the SM90 BF16 SMEM CE kernel):
     - Exact lossless `detokenize(tokenize(text)) == text`
     - O(1) single-token string lookup so `nanotb.appl.decode_offsets` runs in milliseconds on 200KB byte sessions
     - Exact O(N) vectorized `token_offsets(text)` mapping every byte of UTF-8 char `c` to `(c, c + 1)`
     - Drop-in `CopyTikTok`-compatible API (`encode`, `encode_to_numpy`, `encode_batch`, `token_to_id`, `pb`, `pb_lens`,
       `save`, `load`)
  2. `OuterByteBlock`: FLOP-light, strictly causal, document-isolated Gated-Conv-EMA + SwiGLU block at byte dim `D_byte`
     (e.g. `D_byte = 512`, `D_inter = 1280`, `L_enc = 3`, `L_dec = 3`), using `hnet_ops.causal_gated_ema` +
     `hnet_ops.causal_depthwise_conv4` (with `use_ema` toggle for controlled SSM/EMA vs short-conv ablations).
  3. `CausalBoundaryRouter`:
     - Strictly causal cosine-dissimilarity boundary probability between `q_t = normalize(W_q RMSNorm(u_t))` and
       `k_{t-1} = normalize(W_k RMSNorm(u_{t-1}))`:
         `p_t = 0.5 * (1.0 - dot(q_t, k_{t-1}))` for `same1[t] == 1`, forced `p_t = 1.0` at `doc_start` (`same1[t] == 0`)
         and on `<eos>`.
     - Discrete selection `b_t = (p_t >= 0.5)` with `b_t = 1` at `doc_start` / `<eos>` (100% causal: `b_t` depends ONLY on `<= t`).
     - Target compression ratio load-balancing loss (Cartesia / Switch-Transformer formulation):
         `F = mean(b_t)`, `G = mean(p_t)`, target ratio `R` (e.g. `R = 4.57`):
         `L_ratio = (R / (R - 1)) * ((R - 1) * F.detach() * G + (1 - F.detach()) * (1 - G))`
       whose unique stationary point is `F = G = 1 / R`.
  4. Frozen `Inkling2Mini` Main Network (`12L x 1024D`, `loop_num_passes=1`) running on packed chunk representations
     `h_chunks: [M, D_main]` with exact compressed `cu_chunks` (`doc_start`/`doc_end` preserved per segment).
  5. Strictly Causal `CausalDechunker`:
     - Confidence-weighted causal EMA smoothing over chunk outputs `z_c` (`same_chunk1`-isolated per document):
         `z_bar[c] = (1 - p_sel[c]) * same_chunk1[c] * z_bar[c - 1] + p_sel[c] * z_c`
     - Pre-upsample projection `dechunk_proj(z_bar): [M, D_byte]` (4.5x fewer FLOPs, bit-identical math) + causal gather
       `z_up[t] = z_proj[chunk_idx[t]]` (`chunk_idx[t] = cumsum(b_0..b_t) - 1`)
     - Straight-through confidence multiplier `c_ste[t] = c_prob[t] + (1 - c_prob[t]).detach()` where
       `c_prob[t] = p_t` if `b_t == 1` else `(1 - p_t)`, plus skip connection from pre-chunking Byte Encoder `u_enc[t]`.
"""
import json
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import hnet_ops

BOS_STR = "<|begin_of_text|>"
BOS_BYTES = BOS_STR.encode("utf-8")
EOS_STR = "<|end_of_text|>"
EOS_BYTES = EOS_STR.encode("utf-8")

BYTE_VOCAB_SIZE = 264  # 0..255 UTF-8 bytes, 256=BOS, 257=EOS, 258..263=unused pad (divisible by 8 for SM90 CE)
BYTE_BOS_ID = 256
BYTE_EOS_ID = 257


class ByteTokenizer:
    """Lossless UTF-8 byte tokenizer (`V = 264`) with Spec 8.2 roundtrip, exact char `token_offsets`, and CopyTikTok API."""

    def __init__(
        self,
        vocab_size: int = BYTE_VOCAB_SIZE,
        bos_id: int = BYTE_BOS_ID,
        eos_id: int = BYTE_EOS_ID,
    ):
        self.vocab_size = int(vocab_size)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.pat_str = "utf8_bytes"
        self.mergeable_ranks = {bytes([b]): b for b in range(256)}
        self.special_tokens = {BOS_STR: self.bos_id, EOS_STR: self.eos_id}
        self.system_bodies = {}
        pb = [b""] * self.vocab_size
        single_str = [""] * self.vocab_size
        for b in range(256):
            pb[b] = bytes([b])
            single_str[b] = chr(b) if b < 128 else "�"
        pb[self.bos_id] = BOS_BYTES
        pb[self.eos_id] = EOS_BYTES
        single_str[self.bos_id] = BOS_STR
        single_str[self.eos_id] = EOS_STR
        self.pb = pb
        self._single_str = tuple(single_str)
        self.pb_lens = np.array([len(x) for x in pb], dtype=np.int32)
        self._enc = self

    def token_to_id(self, tok_str: str):
        if tok_str == BOS_STR:
            return self.bos_id
        if tok_str == EOS_STR:
            return self.eos_id
        b = tok_str.encode("utf-8")
        if len(b) == 1:
            return int(b[0])
        return None

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        if text.startswith(BOS_STR):
            body = text[len(BOS_STR):]
            if body.endswith(EOS_STR):
                return [self.bos_id] + list(body[:-len(EOS_STR)].encode("utf-8")) + [self.eos_id]
            return [self.bos_id] + list(body.encode("utf-8"))
        if text.endswith(EOS_STR):
            return list(text[:-len(EOS_STR)].encode("utf-8")) + [self.eos_id]
        return list(text.encode("utf-8"))

    def encode_to_numpy(self, text: str) -> np.ndarray:
        if not text:
            return np.empty(0, dtype=np.uint16)
        has_bos = text.startswith(BOS_STR)
        s0 = len(BOS_STR) if has_bos else 0
        has_eos = text.endswith(EOS_STR) and (len(text) - s0 >= len(EOS_STR))
        s1 = len(text) - len(EOS_STR) if has_eos else len(text)
        b = text[s0:s1].encode("utf-8")
        u8 = np.frombuffer(b, dtype=np.uint8)
        n_tot = int(has_bos) + len(u8) + int(has_eos)
        out = np.empty(n_tot, dtype=np.uint16)
        pos = 0
        if has_bos:
            out[0] = self.bos_id
            pos = 1
        if len(u8) > 0:
            out[pos:pos + len(u8)] = u8
            pos += len(u8)
        if has_eos:
            out[pos] = self.eos_id
        return out

    def encode_batch(self, texts, num_threads: int = 4) -> list[list[int]]:
        if len(texts) <= 4 or num_threads <= 1:
            return [self.encode(t) for t in texts]
        with ThreadPoolExecutor(max_workers=num_threads) as ex:
            return list(ex.map(self.encode, texts))

    def decode(self, ids) -> str:
        if isinstance(ids, (list, tuple)):
            n = len(ids)
            if n == 0:
                return ""
            if n == 1:
                t0 = int(ids[0])
                return self._single_str[t0] if 0 <= t0 < self.vocab_size else ""
            if n <= 8:
                all_byte = True
                for t in ids:
                    if not (0 <= int(t) < 256):
                        all_byte = False
                        break
                if all_byte:
                    return bytes(ids).decode("utf-8", errors="replace")
        elif isinstance(ids, np.ndarray):
            if ids.size == 0:
                return ""
            arr = np.asarray(ids, dtype=np.int64).reshape(-1)
            if int(arr.max()) < 256 and int(arr.min()) >= 0:
                return arr.astype(np.uint8).tobytes().decode("utf-8", errors="replace")
            ids = arr.tolist()

        out = bytearray()
        parts = []
        for t in ids:
            ti = int(t)
            if 0 <= ti < 256:
                out.append(ti)
            elif ti == self.bos_id:
                if out:
                    parts.append(out.decode("utf-8", errors="replace"))
                    out.clear()
                parts.append(BOS_STR)
            elif ti == self.eos_id:
                if out:
                    parts.append(out.decode("utf-8", errors="replace"))
                    out.clear()
                parts.append(EOS_STR)
        if out:
            parts.append(out.decode("utf-8", errors="replace"))
        return "".join(parts)

    def encode_with_offsets(self, text: str):
        ids = self.encode(text)
        offs = self.token_offsets_array(text)
        return ids, offs.tolist()

    def token_offsets_array(self, text: str) -> np.ndarray:
        if not text:
            return np.zeros((0, 2), dtype=np.int64)
        has_bos = text.startswith(BOS_STR)
        c0 = len(BOS_STR) if has_bos else 0
        has_eos = text.endswith(EOS_STR) and (len(text) - c0 >= len(EOS_STR))
        c1 = len(text) - len(EOS_STR) if has_eos else len(text)
        body = text[c0:c1]
        b = body.encode("utf-8")
        n_b = len(b)
        n_tok = int(has_bos) + n_b + int(has_eos)
        offs = np.empty((n_tok, 2), dtype=np.int64)
        pos = 0
        if has_bos:
            offs[0, 0] = 0
            offs[0, 1] = c0
            pos = 1
        if n_b > 0:
            if len(body) == n_b:
                ar = np.arange(c0, c0 + n_b, dtype=np.int64)
                offs[pos:pos + n_b, 0] = ar
                offs[pos:pos + n_b, 1] = ar + 1
            else:
                u8 = np.frombuffer(b, dtype=np.uint8)
                is_lead = (u8 & 0xC0) != 0x80
                char_idx = np.cumsum(is_lead, dtype=np.int64) + (c0 - 1)
                offs[pos:pos + n_b, 0] = char_idx
                offs[pos:pos + n_b, 1] = char_idx + 1
            pos += n_b
        if has_eos:
            offs[pos, 0] = c1
            offs[pos, 1] = len(text)
        return offs

    token_offsets = token_offsets_array

    def save(self, path: str):
        payload = {
            "format": "byte_tok_v1",
            "vocab_size": self.vocab_size,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path: str):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return cls(
            vocab_size=int(d.get("vocab_size", BYTE_VOCAB_SIZE)),
            bos_id=int(d.get("bos_id", BYTE_BOS_ID)),
            eos_id=int(d.get("eos_id", BYTE_EOS_ID)),
        )


def _rms_norm_f32(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps) * w.float()


def _outer_post_and_mlp(
    x: torch.Tensor,
    y_seq: torch.Tensor,
    z_raw: torch.Tensor,
    w_out: torch.Tensor,
    mix_scale: torch.Tensor,
    norm2: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    mlp_scale: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    dt = x.dtype
    mix_in = (y_seq * F.silu(z_raw.float())).to(dt)
    x_mid = x.float() + F.linear(mix_in, w_out.to(dt)).float() * mix_scale.float()
    h2 = _rms_norm_f32(x_mid, norm2, eps).to(dt)
    mlp_act = (
        F.silu(F.linear(h2, w_gate.to(dt)).float())
        * F.linear(h2, w_up.to(dt)).float()
    ).to(dt)
    return (x_mid + F.linear(mlp_act, w_down.to(dt)).float() * mlp_scale.float()).to(dt)


_OUTER_POST_AND_MLP = _outer_post_and_mlp


def compile_outer_ops(**kw):
    """Compile outer byte-block post-mix + SwiGLU MLP to fuse FP32 epilogues and cut HBM activation footprint."""
    global _OUTER_POST_AND_MLP
    _OUTER_POST_AND_MLP = torch.compile(_outer_post_and_mlp, **kw)


class OuterByteBlock(nn.Module):
    """Strictly causal, document-isolated Gated-Conv-EMA + SwiGLU block for Byte Encoder & Decoder.

    `conv_w` is stored as 3D `(1, 4, d_byte)` (matching Inkling's `sconv` convention) so `ShardedInklingMuonH`
    routes `conv_w` to Adam while routing all genuine 2D linear matrices to MuonH automatically.
    """

    def __init__(self, d_byte: int, d_inter: int = None, eps: float = 1e-6, use_ema: bool = True):
        super().__init__()
        self.d_byte = int(d_byte)
        self.d_inter = int(d_inter if d_inter is not None else (d_byte * 2))
        self.eps = float(eps)
        self.use_ema = bool(use_ema)

        self.norm1 = nn.Parameter(torch.ones(self.d_byte))
        self.in_proj = nn.Linear(self.d_byte, self.d_byte, bias=False)
        self.z_proj = nn.Linear(self.d_byte, self.d_byte, bias=False)
        if self.use_ema:
            self.dt_proj = nn.Linear(self.d_byte, self.d_byte, bias=False)
            self.dt_bias = nn.Parameter(torch.full((self.d_byte,), -1.5))
        else:
            self.register_module("dt_proj", None)
            self.register_parameter("dt_bias", None)
        self.conv_w = nn.Parameter(torch.zeros(1, 4, self.d_byte))
        self.out_proj = nn.Linear(self.d_byte, self.d_byte, bias=False)
        self.mix_scale = nn.Parameter(torch.ones(self.d_byte))

        self.norm2 = nn.Parameter(torch.ones(self.d_byte))
        self.gate_proj = nn.Linear(self.d_byte, self.d_inter, bias=False)
        self.up_proj = nn.Linear(self.d_byte, self.d_inter, bias=False)
        self.down_proj = nn.Linear(self.d_inter, self.d_byte, bias=False)
        self.mlp_scale = nn.Parameter(torch.full((self.d_byte,), 0.5))

    def init_weights(self, tn_fn, sconv_std: float = 0.02):
        lin_mods = [self.in_proj, self.z_proj, self.out_proj, self.gate_proj, self.up_proj, self.down_proj]
        if self.dt_proj is not None:
            lin_mods.append(self.dt_proj)
        for m in lin_mods:
            m.weight.copy_(tn_fn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
        self.norm1.fill_(1.0)
        self.norm2.fill_(1.0)
        self.conv_w.copy_(tn_fn(self.conv_w.shape) * sconv_std)
        self.conv_w[0, 0].add_(1.0)
        if self.dt_bias is not None:
            idx = torch.arange(self.d_byte, device=self.dt_bias.device, dtype=torch.float32) / max(1, self.d_byte - 1)
            g_init = torch.exp(math.log(0.65) * (1.0 - idx) + math.log(0.02) * idx)
            self.dt_bias.copy_(torch.logit(g_init))
        self.mix_scale.fill_(1.0)
        self.mlp_scale.fill_(0.5)

    def forward(
        self,
        x: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
    ) -> torch.Tensor:
        dt = x.dtype
        h1 = _rms_norm_f32(x, self.norm1, self.eps).to(dt)
        u_raw = F.linear(h1, self.in_proj.weight.to(dt))
        u_conv = hnet_ops.causal_depthwise_conv4(u_raw, self.conv_w[0], same1, same2, same3)
        u = F.silu(u_conv.float())
        if self.use_ema:
            g = torch.sigmoid(F.linear(h1, self.dt_proj.weight.to(dt)).float() + self.dt_bias.float())
            y_seq = hnet_ops.causal_gated_ema(u, g, same1)
        else:
            y_seq = u
        z_raw = F.linear(h1, self.z_proj.weight.to(dt))
        return _OUTER_POST_AND_MLP(
            x,
            y_seq,
            z_raw,
            self.out_proj.weight,
            self.mix_scale,
            self.norm2,
            self.gate_proj.weight,
            self.up_proj.weight,
            self.down_proj.weight,
            self.mlp_scale,
            self.eps,
        )


class CausalBoundaryRouter(nn.Module):
    """H-Net Dynamic Chunking Boundary Router (Non-Lazy EOC MLP or LH-Net Cosine)."""

    def __init__(self, d_byte: int, d_router: int = None, eps: float = 1e-6, mode: str = "eoc"):
        super().__init__()
        self.d_byte = int(d_byte)
        self.d_router = int(d_router if d_router is not None else d_byte)
        self.eps = float(eps)
        self.mode = str(mode).strip().lower()
        self.norm = nn.Parameter(torch.ones(self.d_byte))
        if self.mode == "lhnet_cos":
            self.q_proj = nn.Linear(self.d_byte, self.d_router, bias=False)
            self.k_proj = nn.Linear(self.d_byte, self.d_router, bias=False)
            self.w1 = None
            self.w2 = None
            self.register_parameter("b2", None)
        else:
            self.q_proj = None
            self.k_proj = None
            self.w1 = nn.Linear(2 * self.d_byte, self.d_router, bias=False)
            self.w2 = nn.Parameter(torch.zeros(self.d_router))
            self.b2 = nn.Parameter(torch.zeros(1))

    def init_weights(self, tn_fn, target_ratio: float = 4.57):
        self.norm.fill_(1.0)
        p0 = max(0.05, min(0.95, 1.0 / max(1.1, float(target_ratio))))
        if self.mode == "lhnet_cos":
            alpha = math.sqrt(max(0.0, 1.0 - 2.0 * min(0.49, p0)))
            beta = math.sqrt(max(0.0, 1.0 - alpha * alpha))
            base = tn_fn(self.q_proj.weight.shape) / math.sqrt(self.q_proj.weight.shape[1])
            noise_q = tn_fn(self.q_proj.weight.shape) / math.sqrt(self.q_proj.weight.shape[1])
            noise_k = tn_fn(self.k_proj.weight.shape) / math.sqrt(self.k_proj.weight.shape[1])
            self.q_proj.weight.copy_(alpha * base + beta * noise_q)
            self.k_proj.weight.copy_(alpha * base + beta * noise_k)
        else:
            self.w1.weight.copy_(tn_fn(self.w1.weight.shape) / math.sqrt(self.w1.weight.shape[1]))
            w2_scale = 0.60 if abs(p0 - 0.5) < 0.05 else 1.40
            w2 = tn_fn((self.d_router,)) * (w2_scale / math.sqrt(self.d_router))
            w2.sub_(w2.mean())
            self.w2.copy_(w2)
            # r_hid = silu(N(0, 1)) has RMS ~0.596 -> std(logits_r) ~ 0.596 * w2_scale
            logit_std = 0.596 * w2_scale
            z_q = float(torch.erfinv(torch.tensor(2.0 * p0 - 1.0)).item()) * math.sqrt(2.0)
            self.b2.fill_(logit_std * z_q)

    def forward(
        self,
        u: torch.Tensor,
        ids: torch.Tensor,
        same1: torch.Tensor,
        eos_id: int,
        target_ratio: float = 4.57,
    ):
        N = u.shape[0]
        dt = u.dtype
        h = _rms_norm_f32(u, self.norm, self.eps).to(dt)
        s1_col = same1.view(N, 1).float()

        if self.mode == "lhnet_cos":
            q = F.normalize(F.linear(h, self.q_proj.weight.to(dt)).float(), dim=-1, eps=1e-6)
            k = F.normalize(F.linear(h, self.k_proj.weight.to(dt)).float(), dim=-1, eps=1e-6)
            k_prev = F.pad(k[:-1], (0, 0, 1, 0)) if N > 1 else torch.zeros_like(k)
            cos_sim = (q * k_prev).sum(dim=-1).clamp(-1.0, 1.0)
            p_raw = (0.5 * (1.0 - cos_sim)).clamp(1e-5, 1.0 - 1e-5)
        else:
            h_prev = F.pad(h[:-1].float() * s1_col[1:], (0, 0, 1, 0)) if N > 1 else torch.zeros_like(h, dtype=torch.float32)
            dh_f = h.float() - h_prev
            dh_norm = (dh_f * torch.rsqrt(dh_f.square().mean(dim=-1, keepdim=True) + self.eps)).to(dt)
            r_in = torch.cat([h, dh_norm], dim=-1)
            r_hid = F.silu(F.linear(r_in, self.w1.weight.to(dt)).float())
            logits_r = torch.mv(r_hid, self.w2.float()) + self.b2.float()
            p_raw = torch.sigmoid(logits_r).clamp(1e-5, 1.0 - 1e-5)

        s1_1d = same1.view(-1) > 0.5
        is_eos = (ids == eos_id) if eos_id >= 0 else torch.zeros_like(s1_1d)
        forced = (~s1_1d) | is_eos
        b_disc = (p_raw >= 0.5) | forced
        p_eff = torch.where(forced, torch.ones_like(p_raw), p_raw)

        if torch.is_grad_enabled():
            interior_mask = (~forced).to(torch.float32)
            n_int = interior_mask.sum().clamp(min=1.0)
            F_hard = (b_disc.to(torch.float32) * interior_mask).sum() / n_int
            G_soft = (p_raw * interior_mask).sum() / n_int
            R = max(1.25, float(target_ratio))
            ratio_loss = (R / (R - 1.0)) * (
                (R - 1.0) * F_hard.detach() * G_soft + (1.0 - F_hard.detach()) * (1.0 - G_soft)
            )
            return p_eff, b_disc, ratio_loss, F_hard.detach(), G_soft.detach()
        return p_eff, b_disc, None, None, None


class CausalDechunker(nn.Module):
    """Confidence-smoothed chunk EMA + pre-upsample projection + causal gather + STE confidence gate + boundary refresh."""

    def __init__(self, d_main: int, d_byte: int):
        super().__init__()
        self.d_main = int(d_main)
        self.d_byte = int(d_byte)
        self.dechunk_proj = nn.Linear(self.d_main, self.d_byte, bias=False)
        self.dechunk_scale = nn.Parameter(torch.ones(self.d_byte))
        self.bnd_embed = nn.Parameter(torch.zeros(self.d_byte))

    def init_weights(self, tn_fn):
        self.dechunk_proj.weight.copy_(tn_fn(self.dechunk_proj.weight.shape) / math.sqrt(self.d_main))
        self.dechunk_scale.fill_(1.0)
        self.bnd_embed.zero_()

    def forward(
        self,
        z_chunks: torch.Tensor,
        p_sel: torch.Tensor,
        same_chunk1: torch.Tensor,
        b_disc: torch.Tensor,
        p_eff: torch.Tensor,
        u_enc: torch.Tensor,
        eval_m_pad: int = 0,
    ) -> torch.Tensor:
        dt = u_enc.dtype
        # 1. Document-isolated confidence-weighted causal EMA across chunk representations (Hwang et al. Eq. 6-7)
        z_bar = hnet_ops.causal_gated_ema(z_chunks.float(), p_sel.unsqueeze(-1).float(), same_chunk1)
        # 2. Project at chunk resolution [M, D_main] -> [M, D_byte] before upsampling (constant M_pad in eval for 0.0 cuBLAS drift)
        m_c = int(z_bar.shape[0])
        if (not self.training) and eval_m_pad > m_c:
            z_proj = F.linear(F.pad(z_bar.to(dt), (0, 0, 0, eval_m_pad - m_c)), self.dechunk_proj.weight.to(dt))[:m_c]
        else:
            z_proj = F.linear(z_bar.to(dt), self.dechunk_proj.weight.to(dt))
        # 3. Causal gather back to byte/atom resolution [N, D_byte] (b_disc[0] is always True via doc_start)
        chunk_id = torch.cumsum(b_disc.to(torch.int64), dim=0) - 1
        z_up = z_proj.index_select(0, chunk_id)
        bnd_term = b_disc.to(torch.float32).unsqueeze(-1) * self.bnd_embed.float()
        # 4. Straight-through confidence multiplier (forward == 1.0, backward routes CE gradients to router p_t)
        if torch.is_grad_enabled():
            c_prob = torch.where(b_disc, p_eff, 1.0 - p_eff)
            c_ste = (c_prob + (1.0 - c_prob).detach()).unsqueeze(-1)
            merged = u_enc.float() + (z_up.float() * self.dechunk_scale.float()) * c_ste + bnd_term
        else:
            merged = u_enc.float() + z_up.float() * self.dechunk_scale.float() + bnd_term
        return merged.to(dt)
