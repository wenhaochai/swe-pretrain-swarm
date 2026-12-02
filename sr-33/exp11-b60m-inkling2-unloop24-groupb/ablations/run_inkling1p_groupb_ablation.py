"""Two-Stage Paired Repo-Disjoint Single-Factor Group B Data Curation & Curriculum Study
on Unlooped Inkling 2 Mini (`loop_num_passes = 1`, `#8720482`, `0` `/data/dev` reads).

Strictly evaluates unseen `/data/train` repositories (`repo_overlap == 0`) via exact
`nanotb.bpb` half-stride multi-window sliding evaluation (`S = T // 2`) and exact UTF-8
`<tool_args>` byte-span bits-per-byte (`tot_bits / tot_arg_bytes`, invariant across tokenizers).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import collections
import concurrent.futures
import gzip
import hashlib
import json
import math
import re
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

torch.set_num_threads(1)

BASE_DIR = "/workspace/exp11_inkling_groupb/base_inkling"
sys.path.insert(0, BASE_DIR)

import model as M
import optim_zero1 as OZ
import train as TR

# Exact role & <tool_args> regexes matching /task/nanotb/score.py (0 /data/dev reads)
_TURN_RE = re.compile(r"<\|start_header_id\|>([^<]+)<\|end_header_id\|>\n?")
_TC_JSON_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_TC_XML_RE = re.compile(r"<function=[^>]+>(.*?)</function>", re.DOTALL)
_PARAM_XML_RE = re.compile(r"<parameter=[^>]+>(.*?)</parameter>", re.DOTALL)


def find_char_spans(text: str):
    """Return `(sys_span, tool_resp_spans, role_char_cats, arg_char_spans)` on a raw session string.

    Categories:
      0 = system / header boilerplate
      1 = tool response / user prompt (environment context)
      2 = assistant reply / reasoning outside <tool_call>
      3 = assistant <tool_call> shell / function name
      4 = assistant <tool_args> (exact scored target spans)
    """
    n = len(text)
    cats = np.ones(n, dtype=np.uint8)
    headers = list(_TURN_RE.finditer(text))
    sys_span = None
    tool_resp_spans = []
    arg_spans = []

    for idx, hm in enumerate(headers):
        role = hm.group(1).strip()
        h_start, body_start = hm.start(), hm.end()
        turn_end = headers[idx + 1].start() if idx + 1 < len(headers) else n
        # Strip trailing <|eot_id|> or <|end_of_text|> from body_end
        body_end = turn_end
        for tag in ("<|eot_id|>", "<|end_of_text|>"):
            if text.endswith(tag, body_start, body_end):
                body_end -= len(tag)
                break
            pos_tag = text.rfind(tag, body_start, body_end)
            if pos_tag != -1 and pos_tag + len(tag) >= turn_end - 2:
                body_end = pos_tag
                break

        cats[h_start:body_start] = 0
        cats[body_end:turn_end] = 0

        if role == "system":
            cats[body_start:body_end] = 0
            if sys_span is None and body_end > body_start:
                sys_span = (body_start, body_end)
        elif role == "tool":
            cats[body_start:body_end] = 1
            if body_end > body_start:
                tool_resp_spans.append((body_start, body_end))
        elif role == "user":
            cats[body_start:body_end] = 1
        elif role == "assistant":
            cats[body_start:body_end] = 2
            seg = text[body_start:body_end]
            matched_tc = False
            for m in _TC_JSON_RE.finditer(seg):
                matched_tc = True
                tc_s = body_start + m.start()
                tc_e = body_start + m.end()
                cats[tc_s:tc_e] = 3
                js_s = body_start + m.start(1)
                js_e = body_start + m.end(1)
                sub = text[js_s:js_e]
                ak = re.search(r'"arguments"\s*:\s*', sub)
                if ak:
                    val_s = js_s + ak.end()
                    # Trim trailing '}' of outer {"name": ..., "arguments": ...}
                    rbrace = sub.rfind("}")
                    val_e = js_s + rbrace if rbrace > ak.end() else js_e
                    while val_e > val_s and text[val_e - 1] in " \t\r\n":
                        val_e -= 1
                    if val_e > val_s:
                        cats[val_s:val_e] = 4
                        arg_spans.append((val_s, val_e))
            if not matched_tc:
                for m in _TC_XML_RE.finditer(seg):
                    tc_s = body_start + m.start()
                    tc_e = body_start + m.end()
                    cats[tc_s:tc_e] = 3
                    for pm in _PARAM_XML_RE.finditer(m.group(1)):
                        ps = body_start + m.start(1) + pm.start(1)
                        pe = body_start + m.start(1) + pm.end(1)
                        if pe > ps:
                            cats[ps:pe] = 4
                            arg_spans.append((ps, pe))
    return sys_span, tool_resp_spans, cats, arg_spans


def truncate_after_n_assistant_turns(text: str, max_chars: int = 16000) -> str:
    """Truncate cleanly at a full `<|eot_id|>` boundary while keeping multi-turn tool calls & tool outputs."""
    if len(text) <= max_chars:
        return text
    eot = "<|eot_id|>"
    pos = text.rfind(eot, 0, max_chars)
    if pos == -1:
        return text[:max_chars]
    out = text[:pos + len(eot)]
    if not out.endswith("<|end_of_text|>"):
        out += "<|end_of_text|>"
    return out


def scale_session_to_window_geometry(raw_txt: str) -> str:
    """Scale a `/data/train` trajectory cleanly at `<|eot_id|>` turn boundaries so `T = 512` matches
    `/data/train`'s `32,768`-token geometry (`~42%` docs `<= T` for FFD packing, `~58%` multi-window
    `2..6 x T`, recurring system header `>= 256` chars, and monotonic length-vs-failure skew).
    """
    if not raw_txt.startswith("<|begin_of_text|>"):
        raw_txt = "<|begin_of_text|>" + raw_txt
    orig_chars = len(raw_txt)
    headers = list(_TURN_RE.finditer(raw_txt[:28000]))
    if len(headers) < 3:
        return raw_txt[:2000]

    # Rebuild turns keeping recurring 560-char system body (~130 std tokens = 25% of T=512),
    # compacting >420-char user issue descriptions so 1-2 turn solved trajectories fit <= T=512,
    # while keeping full tool & assistant turns up to a proportional multi-turn budget!
    turn_budget = int(np.clip(950 + (orig_chars - 65000) * 0.0085, 950, 3400))
    out_parts = [raw_txt[:headers[0].start()]]
    cur_len = 0
    for idx, hm in enumerate(headers):
        role = hm.group(1).strip()
        h_s, b_s = hm.start(), hm.end()
        t_e = headers[idx + 1].start() if idx + 1 < len(headers) else min(len(raw_txt), b_s + 6000)
        hdr = raw_txt[h_s:b_s]
        body_full = raw_txt[b_s:t_e]
        eot = "<|eot_id|>"
        has_eot = eot in body_full
        body = body_full[:body_full.rfind(eot)] if has_eot else body_full
        tail_tag = eot if has_eot else ""

        if role == "system" and idx == 0 and len(body) > 560:
            body = body[:560]
        elif role == "user" and len(body) > 360:
            body = body[:210] + "\n...\n" + body[-140:]
        elif role == "tool" and len(body) > 1500:
            body = body[:900] + "\n...\n" + body[-580:]

        seg = hdr + body + tail_tag
        out_parts.append(seg)
        cur_len += len(seg)
        if idx >= 2 and role == "assistant" and cur_len >= turn_budget:
            break

    res = "".join(out_parts)
    if not res.endswith("<|end_of_text|>"):
        res += "<|end_of_text|>"
    return res


def elide_tool_outputs(text: str, cap_chars: int = 320) -> str:
    """Pre-cooldown §5 head+tail middle-elision on oversized `tool` turns (`0` change to assistant turns)."""
    _, tool_spans, _, _ = find_char_spans(text)
    if not tool_spans:
        return text
    keep_head = (cap_chars * 3) // 5
    keep_tail = cap_chars - keep_head
    parts = []
    prev = 0
    changed = False
    for s, e in tool_spans:
        if e - s > cap_chars:
            parts.append(text[prev:s + keep_head])
            parts.append("\n...[elided]...\n")
            parts.append(text[e - keep_tail:e])
            prev = e
            changed = True
    if not changed:
        return text
    parts.append(text[prev:])
    return "".join(parts)


def build_repo_disjoint_dataset(data_path: str = "/data/train/sessions.jsonl.gz", max_scan: int = 3200):
    """Build strictly repo-disjoint train (`~145` docs) & unseen OOS eval (`32` docs across `32` repos) from `/data/train`."""
    assert "/data/dev" not in os.path.abspath(data_path), "FORBIDDEN: /data/dev access!"
    by_repo = collections.defaultdict(list)
    with gzip.open(data_path, "rt", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= max_scan:
                break
            d = json.loads(line)
            rk = str(d.get("repo_key") or d.get("repo") or "").strip()
            if not rk:
                continue
            raw_txt = d["text"]
            txt = scale_session_to_window_geometry(raw_txt)
            _, _, _, arg_spans = find_char_spans(txt)
            arg_bytes = sum(len(txt[s:e].encode("utf-8")) for s, e in arg_spans)
            if len(arg_spans) < 1 or arg_bytes < 48:
                continue
            by_repo[rk].append({
                "repo": rk,
                "resolved": 1 if d.get("resolved") else 0,
                "orig_chars": len(raw_txt),
                "text": txt,
                "arg_spans": arg_spans,
                "arg_bytes": arg_bytes,
            })

    rng = np.random.default_rng(20261202)
    repos_sorted = sorted(by_repo.keys())
    rng.shuffle(repos_sorted)

    # Pick 32 unseen OOS evaluation repos (multi-window trajectories `>= 1,450` chars -> `2..5` windows at T=256)
    val_docs = []
    val_repos = set()
    for rk in repos_sorted:
        cands = [x for x in by_repo[rk] if len(x["text"]) >= 1450 and x["arg_bytes"] >= 110]
        if cands and len(val_docs) < 32:
            val_docs.append(cands[0])
            val_repos.add(rk)

    rem_repos = [rk for rk in repos_sorted if rk not in val_repos]
    r1_repos = [rk for rk in rem_repos if all(x["resolved"] == 0 for x in by_repo[rk])]
    r2_mega = [rk for rk in rem_repos if any(x["resolved"] == 1 for x in by_repo[rk]) and len(by_repo[rk]) >= 6]
    r2_other = [rk for rk in rem_repos if any(x["resolved"] == 1 for x in by_repo[rk]) and len(by_repo[rk]) < 6]

    train_docs = []
    # 7 mega-repos (up to 9 docs each -> ~55 docs, ~37% top-repo concentration matching /data/train!)
    for rk in r2_mega[:7]:
        train_docs.extend(by_repo[rk][:9])
    # 20 Tier R1 unsolved-only repos (~26 docs, ~22% of train repos!)
    for rk in r1_repos[:20]:
        train_docs.extend(by_repo[rk][:2])
    # Fill to 148 train docs with mixed R2 repos (mix of short `<= T` solved & longer multi-window trajectories)
    for rk in r2_other:
        if len(train_docs) >= 148:
            break
        train_docs.extend(by_repo[rk][:3])

    train_repos = {d["repo"] for d in train_docs}
    assert len(train_repos & val_repos) == 0, "REPO LEAKAGE!"
    return train_docs, val_docs


class MacroAwareBPE:
    """Domain BPE tokenizer (`V = 4,096`) with optional runtime recurring `SystemBodyMacro`."""

    SPECIALS = [
        "<|begin_of_text|>",
        "<|end_of_text|>",
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<|eot_id|>",
        "<|sys_macro_0|>",
        "<|sys_macro_1|>",
        "<|sys_macro_2|>",
    ]

    def __init__(self, train_docs, vocab_size: int = 4096, use_sys_macro: bool = False):
        self.use_sys_macro = bool(use_sys_macro)
        self.macros = []   # list of (sys_body_str, special_tok_str, special_id)

        if self.use_sys_macro:
            sys_counts = collections.Counter()
            for d in train_docs:
                sp, _, _, _ = find_char_spans(d["text"])
                if sp is not None and (sp[1] - sp[0]) >= 256:
                    sys_counts[d["text"][sp[0]:sp[1]]] += 1
            min_cnt = max(3, int(0.03 * len(train_docs)))
            for m_i, (body, cnt) in enumerate(sys_counts.most_common(3)):
                if cnt >= min_cnt:
                    self.macros.append((body, f"<|sys_macro_{m_i}|>"))

        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        trainer = trainers.BpeTrainer(
            vocab_size=int(vocab_size),
            special_tokens=list(self.SPECIALS),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        corpus = []
        for d in train_docs:
            txt = d["text"]
            if self.use_sys_macro:
                sp, _, _, _ = find_char_spans(txt)
                if sp is not None:
                    # Strip system body before BPE merge training so merges specialize to code/JSON/tools
                    txt = txt[:sp[0]] + txt[sp[1]:]
            corpus.append(txt)
        tok.train_from_iterator(corpus, trainer=trainer)
        self.tok = tok
        self.vocab_size = tok.get_vocab_size()
        self.bos_id = tok.token_to_id("<|begin_of_text|>")
        self.eos_id = tok.token_to_id("<|end_of_text|>")
        self.macro_pairs = [(b, tok.token_to_id(st)) for (b, st) in self.macros]

    def encode_with_offsets_and_cats(self, text: str):
        """Encode `text` -> `(ids np.int64, offsets list[(s,e)], tok_cats np.uint8)` with exact char alignment."""
        sp, _, char_cats, _ = find_char_spans(text)
        if not text.endswith("<|end_of_text|>"):
            text_eos = text + "<|end_of_text|>"
            char_cats = np.concatenate([char_cats, np.zeros(len("<|end_of_text|>"), dtype=np.uint8)])
        else:
            text_eos = text

        if self.use_sys_macro and sp is not None:
            s0, s1 = sp
            body = text_eos[s0:s1]
            for m_body, m_id in self.macro_pairs:
                if body == m_body:
                    enc_pre = self.tok.encode(text_eos[:s0], add_special_tokens=False)
                    enc_post = self.tok.encode(text_eos[s1:], add_special_tokens=False)
                    ids = list(enc_pre.ids) + [int(m_id)] + list(enc_post.ids)
                    offs = list(enc_pre.offsets) + [(s0, s1)] + [(a + s1, b + s1) for (a, b) in enc_post.offsets]
                    ids_np = np.asarray(ids, dtype=np.int64)
                    tc = np.zeros(len(ids_np), dtype=np.uint8)
                    for ti, (cs, ce) in enumerate(offs):
                        if ce > cs:
                            tc[ti] = int(char_cats[cs:ce].max())
                    tc[len(enc_pre.ids)] = 0   # system macro token is category 0
                    return ids_np, offs, tc

        enc = self.tok.encode(text_eos, add_special_tokens=False)
        ids_np = np.asarray(enc.ids, dtype=np.int64)
        offs = list(enc.offsets)
        tc = np.zeros(len(ids_np), dtype=np.uint8)
        for ti, (cs, ce) in enumerate(offs):
            if ce > cs:
                tc[ti] = int(char_cats[cs:ce].max())
        return ids_np, offs, tc


# ------------------------------------ Exact <eos>-isolated FP32 Unlooped Inkling 2 Mini on CPU
def _sconv_static_fp32(x: torch.Tensor, w: torch.Tensor, same1, same2, same3) -> torch.Tensor:
    return M.static_sconv(x, w, same1, same2, same3)


def _sconv_dyn_fp32(x: torch.Tensor, h_in: torch.Tensor, w_static: torch.Tensor, w_proj: torch.Tensor,
                    same1, same2, same3, KV: int, hd: int) -> torch.Tensor:
    N, C = x.shape
    dyn_w = F.linear(h_in, w_proj).view(N, KV, 1, 4)
    st_w = w_static.squeeze(1).T.view(1, KV, hd, 4)
    w = (st_w + dyn_w).permute(3, 0, 1, 2).reshape(4, N, C)
    y = x * w[0]
    if N > 1:
        y = y + F.pad(x[:-1] * same1, (0, 0, 1, 0)) * w[1]
    if N > 2:
        y = y + F.pad(x[:-2] * same2, (0, 0, 2, 0)) * w[2]
    if N > 3:
        y = y + F.pad(x[:-3] * same3, (0, 0, 3, 0)) * w[3]
    return ((y + x) * (1.0 / 3.0)).view(N, KV, hd)


_ATTN_GRID_CACHE = {}


def _get_attn_grid(T: int, rel_ext: int):
    key = (T, rel_ext)
    out = _ATTN_GRID_CACHE.get(key)
    if out is None:
        idx = torch.arange(T)
        dist = idx[:, None] - idx[None, :]
        in_band = (dist >= 0) & (dist < rel_ext)
        g_col = torch.where(in_band, dist, torch.full_like(dist, rel_ext))
        out = (idx, dist, g_col)
        _ATTN_GRID_CACHE[key] = out
    return out


def _batched_doc_rel_sink_attn_fp32(
    q, k, v, rel_states, rel_proj_w, sinks, doc_start_2d: torch.Tensor,
    B: int, T: int, is_sliding: bool, window: int, rel_ext: int,
):
    """Exact <eos>-isolated Inkling 2 Mini attention with RelLag + per-token sinks in FP32."""
    H, hd = q.shape[1], q.shape[2]
    KV = k.shape[1]
    rep = H // KV
    qb = q.view(B, T, H, hd).permute(0, 2, 1, 3)
    kb = k.view(B, T, KV, hd).repeat_interleave(rep, dim=2).permute(0, 2, 1, 3)
    vb = v.view(B, T, KV, hd).repeat_interleave(rep, dim=2).permute(0, 2, 1, 3)
    scores = torch.matmul(qb, kb.transpose(-1, -2)) * (hd ** -0.5)

    rel_logits = F.linear(rel_states, rel_proj_w).view(B, T, H, rel_ext).permute(0, 2, 1, 3)
    rel_pad = F.pad(rel_logits, (0, 1))
    idx, dist, g_col = _get_attn_grid(T, rel_ext)
    same_doc = idx[None, None, :] >= doc_start_2d[:, :, None] # [B, T, T]
    valid = (dist.unsqueeze(0) >= 0) & same_doc
    if is_sliding:
        valid = valid & (dist.unsqueeze(0) < window)

    pos_bias = rel_pad.gather(-1, g_col.view(1, 1, T, T).expand(B, H, T, T))
    scores = (scores + pos_bias).masked_fill(~valid.unsqueeze(1), float("-inf"))

    s_col = sinks.view(B, T, H).permute(0, 2, 1).unsqueeze(-1)
    probs = F.softmax(torch.cat([scores, s_col], dim=-1), dim=-1)[..., :-1]
    out = torch.matmul(probs, vb)
    return out.permute(0, 2, 1, 3).reshape(B * T, H, hd)


class UnloopedInklingCPU(nn.Module):
    """Faithful Unlooped Inkling 2 Mini (`loop_num_passes = 1`, `0` dead `MessageGate` params, `<eos>`-isolated)."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.base = M.Inkling2Mini(cfg)
        self.base.register_parameter("message_queries", None)
        for blk in self.base.layers:
            if getattr(blk, "is_loop_layer", False):
                blk.is_loop_layer = False
                for attr in ("q_msg_gate", "k_msg_gate", "v_msg_gate", "mlp_msg_gate"):
                    if hasattr(blk, attr):
                        delattr(blk, attr)

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device="cpu").manual_seed(seed)

        def tn(shape):
            t = torch.empty(shape)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        c = self.base.c
        D = c["hidden"]
        sconv_std = c.get("sconv_init_std", 0.02)
        z_emb = tn(self.base.embed.weight.shape)
        z_head = tn(self.base.lm_head.weight.shape)
        self.base.embed.weight.copy_(z_emb / D)
        self.base.lm_head.weight.copy_(z_head / math.sqrt(D))
        self.base.embed_norm.fill_(1.0)
        self.base.norm.fill_(1.0)
        self.base.final_input_query.zero_()

        for blk in self.base.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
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

    def _run_block(self, blk: M.Block, hidden_states, normed_blocks, B: int, T: int,
                   doc_start_2d, log_scale, same1, same2, same3):
        N = hidden_states.shape[0]
        if blk.is_sliding:
            h_in = hidden_states if blk.attn_res_query is None else M._block_attn_res_impl(
                normed_blocks, hidden_states, blk.attn_res_query, blk.eps
            )
            q_in = k_in = v_in = M.rms_norm_f32(h_in, blk.input_layernorm, blk.eps)
            q_raw = F.linear(q_in, blk.q_proj.weight).view(N, blk.H, blk.hd)
            q = M.scaled_l2_clip(q_raw, blk.q_scale.view(blk.H, blk.hd), blk.qk_clip).float()
            k_conv = _sconv_static_fp32(F.linear(k_in, blk.k_proj.weight), blk.k_sconv, same1, same2, same3).view(N, blk.KV, blk.hd)
            k = M.l2_clip(k_conv, blk.qk_clip).float()
            v_conv = _sconv_static_fp32(F.linear(v_in, blk.v_proj.weight), blk.v_sconv, same1, same2, same3).view(N, blk.KV, blk.hd)
            v = M.unweighted_rms_norm_f32(v_conv, blk.eps)
            sinks = F.linear(q_in, blk.sink_proj.weight)
            rel_raw = F.linear(q_in, blk.rel_linear.weight).view(N, blk.H, blk.d_rel)
            rel_states = M.scaled_l2_clip(rel_raw, blk.rel_scale.view(blk.H, blk.d_rel), blk.rel_clip).float()
        else:
            qh, kh, vh = M._block_attn_res_impl(normed_blocks, hidden_states, blk.attn_res_query, blk.eps)
            q_in = M.rms_norm_f32(qh, blk.q_input_layernorm, blk.eps)
            k_in = M.rms_norm_f32(kh, blk.k_input_layernorm, blk.eps)
            v_in = M.rms_norm_f32(vh, blk.v_input_layernorm, blk.eps)
            ls = log_scale[:, None, None]
            q_raw = F.linear(q_in, blk.q_proj.weight).view(N, blk.H, blk.hd)
            q = M.scaled_l2_clip(q_raw, blk.q_scale.view(blk.H, blk.hd), blk.qk_clip).float() * ls
            k_conv = _sconv_dyn_fp32(
                F.linear(k_in, blk.k_proj.weight), k_in, blk.k_sconv_static, blk.k_sconv_proj.weight,
                same1, same2, same3, blk.KV, blk.hd,
            )
            k = M.l2_clip(k_conv, blk.qk_clip).float()
            v_conv = _sconv_dyn_fp32(
                F.linear(v_in, blk.v_proj.weight), v_in, blk.v_sconv_static, blk.v_sconv_proj.weight,
                same1, same2, same3, blk.KV, blk.hd,
            )
            v = M.unweighted_rms_norm_f32(v_conv, blk.eps)
            sinks = F.linear(q_in, blk.sink_proj.weight)
            rel_raw = F.linear(q_in, blk.rel_linear.weight).view(N, blk.H, blk.d_rel)
            rel_states = M.scaled_l2_clip(rel_raw, blk.rel_scale.view(blk.H, blk.d_rel), blk.rel_clip).float() * ls

        attn_out = _batched_doc_rel_sink_attn_fp32(
            q, k, v, rel_states, blk.rel_proj.weight, sinks, doc_start_2d, B, T, blk.is_sliding, blk.window, blk.rel_ext
        )
        g_o = torch.sigmoid(F.linear(q_in, blk.o_gate_proj.weight))
        a_f32 = _sconv_static_fp32(
            F.linear(attn_out.reshape(N, -1) * g_o, blk.o_proj.weight), blk.post_attn_sconv, same1, same2, same3
        )
        if blk.is_block_boundary:
            normed_br = M.unweighted_rms_norm_f32(hidden_states, blk.eps)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = hidden_states + a_f32

        m_in = M._block_attn_res_impl(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
        m_norm = M.rms_norm_f32(m_in, blk.post_attention_layernorm, blk.eps)
        gp = blk.gate_cap * torch.tanh(F.linear(m_norm, blk.gate_proj.weight) / blk.gate_cap)
        up = blk.up_cap * torch.tanh(F.linear(m_norm, blk.up_proj.weight) / blk.up_cap)
        m_f32 = _sconv_static_fp32(
            F.linear(F.silu(gp) * up, blk.down_proj.weight), blk.post_mlp_sconv, same1, same2, same3
        )
        return residual + m_f32, normed_br

    def hidden(self, ids_2d: torch.Tensor):
        B, T = ids_2d.shape
        ids = ids_2d.reshape(-1)
        c = self.base.c
        eps = c["eps"]
        eos_id = int(c["eos_id"])
        cu, _ = M.doc_boundaries(ids_2d, eos_id=eos_id)
        doc_start, _, log_scale, same1, same2, same3 = M.build_doc_meta(
            cu, B * T, c["log_scaling_n_floor"], c["log_scaling_alpha"]
        )
        # Convert flattened doc_start [B*T] into within-row doc_start_2d [B, T] in [0, T)
        row_base = (torch.arange(B, dtype=torch.int32) * T)[:, None]
        doc_start_2d = (doc_start.view(B, T) - row_base).clamp(min=0, max=T - 1)
        s1f, s2f, s3f = same1.float(), same2.float(), same3.float()

        hidden_states = M.rms_norm_f32(self.base.embed(ids), self.base.embed_norm, eps)
        normed_blocks = []
        for l_idx in range(c["layers"]):
            hidden_states, nbr = self._run_block(
                self.base.layers[l_idx], hidden_states, normed_blocks, B, T, doc_start_2d, log_scale, s1f, s2f, s3f
            )
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
        final_h = M._block_attn_res_impl(normed_blocks, hidden_states, self.base.final_input_query, eps)
        return M.rms_norm_f32(final_h, self.base.norm, eps)


# ------------------------------------ Exact nanotb.bpb + score.py Unseen-Repo AgenticBPB Scorer
def bpb_plan(n: int, L: int):
    """Exact match to `/task/nanotb/bpb.py::plan` with `bos_id = None`."""
    S = max(1, L // 2)
    out, lo, prev = [], 0, 0
    while True:
        hi = min(n, lo + L)
        out.append((lo, hi, prev))
        if hi >= n:
            return out
        prev = hi
        lo += S


@torch.no_grad()
def eval_unseen_agentic_bpb(wrapper: UnloopedInklingCPU, bpe: MacroAwareBPE, eval_docs, T: int):
    """Exact multi-window `nanotb.bpb` + UTF-8 `<tool_args>` byte-span BPB across unseen repositories."""
    wrapper.eval()
    W = wrapper.base.lm_head.weight.float()
    ln2 = math.log(2.0)
    eos_id = int(bpe.eos_id)
    bos_id = int(bpe.bos_id)

    tot_arg_bits = 0.0
    tot_arg_bytes = 0
    tot_all_bits = 0.0
    tot_all_bytes = 0
    n_cont_windows = 0

    for doc in eval_docs:
        txt = doc["text"]
        ids_np, offs, _ = bpe.encode_with_offsets_and_cats(txt)
        # Exclude appended trailing <|end_of_text|> just like raw session evaluation
        if len(ids_np) > 0 and ids_np[-1] == eos_id:
            ids_np = ids_np[:-1]
            offs = offs[:-1]
        n = len(ids_np)
        if n < 2:
            continue
        wins = bpb_plan(n, T)
        if len(wins) > 1:
            n_cont_windows += (len(wins) - 1)

        tok_bits = np.zeros(n, dtype=np.float64)
        # Batch all windows of this session into one [W_n, T] call padded with eos_id isolation
        Wn = len(wins)
        pad_2d = np.full((Wn, T), bos_id, dtype=np.int64)
        for wi, (lo, hi, _) in enumerate(wins):
            L_w = hi - lo
            pad_2d[wi, :L_w] = ids_np[lo:hi]
            if L_w < T:
                pad_2d[wi, L_w] = eos_id

        h_all = wrapper.hidden(torch.from_numpy(pad_2d)).view(Wn, T, -1)
        for wi, (lo, hi, s) in enumerate(wins):
            t_lo = max(s - lo, 1)
            t_hi = hi - lo
            if t_hi <= t_lo:
                continue
            pred_h = h_all[wi, t_lo - 1:t_hi - 1]
            tgt_t = torch.from_numpy(ids_np[lo + t_lo:lo + t_hi])
            logits = F.linear(pred_h, W)
            nll = F.cross_entropy(logits, tgt_t, reduction="none").numpy() / ln2
            tok_bits[lo + t_lo:lo + t_hi] = nll

        # Exact token-intersection scoring matching /task/nanotb/score.py:
        # any token overlapping a `<tool_args>` char span (excluding index 0) contributes its bits,
        # divided by exact UTF-8 `<tool_args>` bytes of the raw string!
        arg_spans = doc["arg_spans"]
        if arg_spans:
            in_arg = np.zeros(len(txt), dtype=bool)
            for cs, ce in arg_spans:
                in_arg[cs:ce] = True
            for ti in range(1, n):
                cs, ce = offs[ti]
                if ce > cs and np.any(in_arg[cs:ce]):
                    tot_arg_bits += tok_bits[ti]
            tot_arg_bytes += int(doc["arg_bytes"])

        tot_all_bits += float(tok_bits[1:].sum())
        tot_all_bytes += len(txt.encode("utf-8"))

    wrapper.train()
    arg_bpb = tot_arg_bits / max(1, tot_arg_bytes)
    all_bpb = tot_all_bits / max(1, tot_all_bytes)
    return arg_bpb, all_bpb, n_cont_windows


# ------------------------------------ Epoch Bin Packer & Group B Selection Policies
def compute_doc_probs(train_docs, mode: str, repo_alpha: float):
    """Compute per-session inclusion probability `p_inc` under exact Group B quality & repo policies."""
    N = len(train_docs)
    if mode == "uniform":
        return np.ones(N, dtype=np.float64)

    repos = [d["repo"] for d in train_docs]
    res = np.array([d["resolved"] for d in train_docs], dtype=np.int32)
    rc = collections.Counter(repos)
    med_c = float(np.median(list(rc.values())))
    repo_has_res1 = {rk: False for rk in rc}
    for d in train_docs:
        if d["resolved"] == 1:
            repo_has_res1[d["repo"]] = True

    scores = np.ones(N, dtype=np.float64)
    for i, d in enumerate(train_docs):
        rk = d["repo"]
        rw = np.clip((rc[rk] / max(1.0, med_c)) ** (-repo_alpha), 0.20, 2.50) if repo_alpha > 0 else 1.0
        if mode == "blind_res0":
            q = 1.00 if res[i] == 1 else 0.16
        elif mode == "r1safe":
            if res[i] == 1:
                q = 1.00
            elif not repo_has_res1[rk]:
                # Tier R1 unsolved-only repository: preserve exploration & API coverage!
                q = 0.65
            else:
                # Tier R2 repository (already has solved trajectories): suppress redundant failed loops
                q = 0.20
        else:
            q = 1.00
        scores[i] = rw * q

    # Calibrate mean inclusion rate to 0.72 so each epoch filters out ~28% low-value/redundant mass
    target_mean = 0.72
    lo, hi = 0.0, 50.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if float(np.minimum(1.0, mid * scores).mean()) < target_mean:
            lo = mid
        else:
            hi = mid
    return np.minimum(1.0, 0.5 * (lo + hi) * scores)


def pack_epoch_bins_inkling(
    enc_docs,
    p_inc: np.ndarray,
    T: int,
    bos_id: int,
    eos_id: int,
    epoch: int,
    seed: int,
    one_win_per_sess: bool = True,
    golden_part_tile: bool = False,
    ctx_warmup: int = 96,
):
    """Pack one epoch of `<eos>`-isolated `[T]` bins with exact warmup masking."""
    rng = np.random.default_rng((seed, 7919, epoch))
    S = max(1, T // 2)
    warm = min(max(0, int(ctx_warmup)), S)
    min_gap = max(32, T // 12)

    order = rng.permutation(len(enc_docs))
    full_segs = []
    short_segs = []
    long_pref_unused = []
    long_pref_all = []

    for s_idx in order:
        s_idx = int(s_idx)
        if p_inc[s_idx] < 1.0 and rng.random() >= p_inc[s_idx]:
            continue
        ids, cats = enc_docs[s_idx]
        n = len(ids)
        if n < 8:
            continue
        hv = int(hashlib.blake2b(f"{s_idx}".encode(), digest_size=4).hexdigest(), 16) & 0x7FFFFFFF
        if n <= T:
            if n == T:
                full_segs.append([(ids, cats, 0)])
            else:
                short_segs.append((-n, ids, cats, 0))
        elif one_win_per_sess:
            n_win = (n - T + S - 1) // S + 1
            w = (epoch + hv) % n_win
            if w == 0:
                full_segs.append([(ids[:T], cats[:T], 0)])
            elif w == n_win - 1:
                full_segs.append([(ids[n - T:n], cats[n - T:n], warm)])
            else:
                lo = w * S
                full_segs.append([(ids[lo:lo + T], cats[lo:lo + T], warm)])
            if golden_part_tile:
                q_key = ((hv * 2654435761) + epoch * 1640531527) & 0xFFFFFFFF
                cand = (q_key, ids, cats)
                if w > 0:
                    long_pref_unused.append(cand)
                else:
                    long_pref_all.append(cand)
        else:
            lo, prev = 0, 0
            while True:
                hi = min(n, lo + T)
                L_seg = hi - lo
                sf = min(max(0, prev - lo), warm if lo > 0 else 0)
                if L_seg == T:
                    full_segs.append([(ids[lo:hi], cats[lo:hi], sf)])
                else:
                    short_segs.append((-L_seg, ids[lo:hi], cats[lo:hi], sf))
                if hi >= n:
                    break
                prev = hi
                lo += S

    short_segs.sort(key=lambda x: x[0])
    packed = []
    import heapq
    heap = []
    for neg_l, s_ids, s_cats, sf in short_segs:
        L_seg = -neg_l
        if heap and heap[0][0] + L_seg <= T:
            used, b_i = heapq.heappop(heap)
            packed[b_i].append((s_ids, s_cats, sf))
            if used + L_seg < T:
                heapq.heappush(heap, (used + L_seg, b_i))
        else:
            b_i = len(packed)
            packed.append([(s_ids, s_cats, sf)])
            if L_seg < T:
                heapq.heappush(heap, (L_seg, b_i))

    if golden_part_tile and heap:
        cands = long_pref_unused if long_pref_unused else long_pref_all
        if cands:
            cands.sort(key=lambda x: x[0])
            gaps = sorted(((T - u, b_i) for (u, b_i) in heap if (T - u) >= min_gap), reverse=True)
            n_c = len(cands)
            for g_i, (rem, b_i) in enumerate(gaps):
                _, p_ids, p_cats = cands[g_i % n_c]
                take = min(rem, len(p_ids))
                if take >= min_gap:
                    packed[b_i].append((p_ids[:take], p_cats[:take], 0))

    all_seg_lists = full_segs + packed
    rng.shuffle(all_seg_lists)

    bins_out = []
    for segs in all_seg_lists:
        b_ids = np.full(T, bos_id, dtype=np.int64)
        b_cats = np.zeros(T, dtype=np.uint8)
        b_elig = np.zeros(T, dtype=bool)
        pos = 0
        n_s = len(segs)
        for si, (s_ids, s_cats, sf) in enumerate(segs):
            L_s = min(len(s_ids), T - pos)
            if L_s <= 0:
                break
            b_ids[pos:pos + L_s] = s_ids[:L_s]
            if sf < L_s:
                b_elig[pos + sf:pos + L_s] = True
                b_cats[pos + sf:pos + L_s] = s_cats[sf:L_s]
            pos += L_s
            if si + 1 < n_s and L_s > 0 and b_ids[pos - 1] != eos_id:
                b_ids[pos - 1] = eos_id
                b_cats[pos - 1] = 0
                b_elig[pos - 1] = False
        if pos < T and pos > 0 and b_ids[pos - 1] != eos_id:
            b_ids[pos] = eos_id
        bins_out.append((b_ids, b_cats, b_elig))
    return bins_out


# ------------------------------------ Preregistered #8720482 Arm Matrix
ArmSpec = collections.namedtuple("ArmSpec", [
    "name", "uniform_loss", "one_win", "sys_macro", "golden_tile",
    "qual_mode", "repo_alpha", "warm_frac", "tool_curric",
])

STAGE1_ARMS = [
    ArmSpec("B0_ctrl",                 False, True,  False, False, "uniform",    0.00, 0.25, False),
    ArmSpec("B1_uniform_loss",         True,  True,  False, False, "uniform",    0.00, 0.25, False),
    ArmSpec("B2_raw_stream",           False, False, False, False, "uniform",    0.00, 0.25, False),
    ArmSpec("B3_sys_macro",            False, True,  True,  False, "uniform",    0.00, 0.25, False),
    ArmSpec("B4_golden_tile",          False, True,  False, True,  "uniform",    0.00, 0.25, False),
    ArmSpec("B5_blind_res0",           False, True,  False, False, "blind_res0", 0.35, 0.25, False),
    ArmSpec("B6_r1safe_quality",       False, True,  False, False, "r1safe",     0.35, 0.25, False),
    ArmSpec("B7_eval_warm_half",       False, True,  False, False, "uniform",    0.00, 0.50, False),
    ArmSpec("B8_tool_headtail_curric", False, True,  False, False, "uniform",    0.00, 0.25, True),
]


def run_single_arm(arm: ArmSpec, seed: int, cache: dict, T: int = 384, B: int = 4, steps: int = 120):
    t0 = time.perf_counter()
    bpe: MacroAwareBPE = cache["bpe_macro"] if arm.sys_macro else cache["bpe_std"]
    enc_raw = cache["enc_macro_raw"] if arm.sys_macro else cache["enc_std_raw"]
    enc_elided = cache["enc_macro_elided"] if arm.sys_macro else cache["enc_std_elided"]
    train_docs = cache["train_docs"]
    val_docs = cache["val_docs"]

    cfg = dict(
        M.CONFIG,
        vocab=bpe.vocab_size,
        bos_id=bpe.bos_id,
        eos_id=bpe.eos_id,
        hidden=80,
        inter=192,
        layers=6,
        heads=5,
        kv_heads=1,
        head_dim=16,
        seq_len=T,
        sliding_window_size=max(48, T // 4),
        d_rel=8,
        rel_extent=max(48, T // 4),
        log_scaling_n_floor=max(48, T // 4),
        log_scaling_alpha=0.1,
        qk_l2_clip_threshold=round(2.0 * math.sqrt(16), 6),
        rel_l2_clip_threshold=round(2.0 * math.sqrt(8), 6),
        sconv_kernel_size=4,
        loop_num_passes=1,
        loop_start=2,
        loop_end=4,
        n_layers_per_attn_res_block=2,
        loop_gate_rank=8,
        checkpoint_loop=False,
        split_checkpoint_loop=False,
        emb_drop=0.0,
    )
    torch.manual_seed(seed)
    wrapper = UnloopedInklingCPU(cfg)
    wrapper.init_weights(seed)
    wrapper.layers = wrapper.base.layers
    wrapper.embed = wrapper.base.embed
    wrapper.lm_head = wrapper.base.lm_head
    opt = OZ.ShardedInklingMuonH(wrapper, rank=0, world=1, horizon_b2=True, mom_warm_steps=10, emb_wd=0.04)

    # Category loss weights: [0=sys/hdr, 1=tool/user, 2=reply, 3=tc_shell, 4=tool_args]
    if arm.uniform_loss:
        w_lut = np.array([1.00, 1.00, 1.00, 1.00, 1.00], dtype=np.float32)
    else:
        w_lut = np.array([0.04, 0.06, 0.16, 0.32, 1.00], dtype=np.float32)

    p_inc = compute_doc_probs(train_docs, arm.qual_mode, arm.repo_alpha)
    ctx_warm = int(round(T * arm.warm_frac))

    peak_lr = 0.022
    peak_alr = 0.0088
    epoch = 0
    bin_buf = []
    buf_ptr = 0
    in_cooldown_raw = False

    for step in range(1, steps + 1):
        t_frac = (step - 0.5) / steps
        # Switch strictly to 100% raw untruncated sessions at t_frac >= 0.75 for B8_tool_headtail_curric
        use_elided = arm.tool_curric and (t_frac < 0.75)
        if arm.tool_curric and (not use_elided) and (not in_cooldown_raw):
            in_cooldown_raw = True
            bin_buf = []
            buf_ptr = 0

        batch_bins = []
        while len(batch_bins) < B:
            if buf_ptr >= len(bin_buf):
                src_enc = enc_elided if use_elided else enc_raw
                bin_buf = pack_epoch_bins_inkling(
                    src_enc, p_inc, T, bpe.bos_id, bpe.eos_id, epoch, seed,
                    one_win_per_sess=arm.one_win,
                    golden_part_tile=arm.golden_tile,
                    ctx_warmup=ctx_warm,
                )
                epoch += 1
                buf_ptr = 0
            batch_bins.append(bin_buf[buf_ptr])
            buf_ptr += 1

        ids_2d = np.stack([x[0] for x in batch_bins], axis=0)
        cats_2d = np.stack([x[1] for x in batch_bins], axis=0)
        elig_2d = np.stack([x[2] for x in batch_bins], axis=0)
        tgt_flat, cat_tgt_flat, valid_flat = TR.build_dense_targets(ids_2d, cats_2d, elig_2d, bpe.eos_id)
        w_np = w_lut[cat_tgt_flat] * valid_flat.astype(np.float32)
        w_sum = max(1e-6, float(w_np.sum()))

        opt.zero_grads()
        h = wrapper.hidden(torch.from_numpy(ids_2d))
        W_act = opt.head_act.detach().float().requires_grad_(True)
        logits = F.linear(h, W_act)
        loss = (F.cross_entropy(logits, torch.from_numpy(tgt_flat), reduction="none") * torch.from_numpy(w_np)).sum() / w_sum
        loss.backward()

        lr, _, mom_cd = TR.clock_wsd_schedule(step, t_frac, peak_lr, warmup_steps=8, wsd_decay=0.78)
        alr = peak_alr * (lr / peak_lr)
        opt.step(lr, alr, W_act.grad, [], mom_cd_frac=mom_cd, batch_mult=1.0)

    opt.sync_fp32_to_model()
    unseen_arg_bpb, unseen_all_bpb, n_cont = eval_unseen_agentic_bpb(wrapper, bpe, val_docs, T)
    seen_arg_bpb, _, _ = eval_unseen_agentic_bpb(wrapper, bpe, train_docs[:24], T)
    dt = time.perf_counter() - t0
    return {
        "arm": arm.name,
        "seed": int(seed),
        "unseen_arg_bpb": round(unseen_arg_bpb, 6),
        "unseen_all_bpb": round(unseen_all_bpb, 6),
        "seen_arg_bpb": round(seen_arg_bpb, 6),
        "mem_gap": round(unseen_arg_bpb - seen_arg_bpb, 6),
        "epochs": int(epoch),
        "n_cont_windows": int(n_cont),
        "wall_s": round(dt, 2),
    }


def prepare_cache(T: int = 384):
    t0 = time.perf_counter()
    train_docs, val_docs = build_repo_disjoint_dataset()
    bpe_std = MacroAwareBPE(train_docs, vocab_size=4096, use_sys_macro=False)
    bpe_macro = MacroAwareBPE(train_docs, vocab_size=4096, use_sys_macro=True)

    def _pre_encode(bpe_obj, elide: bool):
        out = []
        for d in train_docs:
            txt = elide_tool_outputs(d["text"], cap_chars=260) if elide else d["text"]
            ids, _, tc = bpe_obj.encode_with_offsets_and_cats(txt)
            out.append((ids, tc))
        return out

    cache = {
        "train_docs": train_docs,
        "val_docs": val_docs,
        "bpe_std": bpe_std,
        "bpe_macro": bpe_macro,
        "enc_std_raw": _pre_encode(bpe_std, False),
        "enc_std_elided": _pre_encode(bpe_std, True),
        "enc_macro_raw": _pre_encode(bpe_macro, False),
        "enc_macro_elided": _pre_encode(bpe_macro, True),
    }
    n_r1 = len({d["repo"] for d in train_docs if all(x["resolved"] == 0 for x in train_docs if x["repo"] == d["repo"])})
    n_repos = len({d["repo"] for d in train_docs})
    std_lens = [len(x[0]) for x in cache["enc_std_raw"]]
    mac_lens = [len(x[0]) for x in cache["enc_macro_raw"]]
    print(
        f"[cache] ready in {time.perf_counter()-t0:.1f}s | train_docs={len(train_docs)} ({n_repos} repos, R1_unsolved_repos={n_r1}) | "
        f"val_docs={len(val_docs)} ({len({d['repo'] for d in val_docs})} unseen repos, repo_overlap=0) | "
        f"macros={len(bpe_macro.macro_pairs)} | mean_toks std={np.mean(std_lens):.0f} -> macro={np.mean(mac_lens):.0f} "
        f"(>T={T}: {100*np.mean([L>T for L in std_lens]):.1f}%)",
        flush=True,
    )
    return cache


def _worker_task(args_tuple):
    arm, seed, cache, T, B, steps, n_threads = args_tuple
    if n_threads > 0:
        torch.set_num_threads(int(n_threads))
    return run_single_arm(arm, seed, cache, T=T, B=B, steps=steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "full"], default="full")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads_per_worker", type=int, default=1)
    ap.add_argument("--resume_jsonl", default="/workspace/exp11_inkling_groupb/ablations/inkling1p_groupb_runs.jsonl")
    ap.add_argument("--out", default="/workspace/exp11_inkling_groupb/ablations/inkling1p_groupb_results.json")
    args = ap.parse_args()

    cached_runs = {}
    if args.resume_jsonl and os.path.isfile(args.resume_jsonl):
        with open(args.resume_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                cached_runs[(rec["arm"], int(rec["seed"]))] = rec
        print(f"[resume] loaded {len(cached_runs)} completed runs from {args.resume_jsonl}", flush=True)

    def _run_batch(tag: str, arm_seed_pairs):
        out_list = []
        todo = []
        for arm, sd in arm_seed_pairs:
            k = (arm.name, int(sd))
            if k in cached_runs:
                res = cached_runs[k]
                out_list.append(res)
                print(
                    f"[{tag} cached] seed={res['seed']:3d} | {res['arm']:24s} | unseen_arg={res['unseen_arg_bpb']:.5f} | "
                    f"seen={res['seen_arg_bpb']:.5f} | gap={res['mem_gap']:+.5f} | ep={res['epochs']:2d}",
                    flush=True,
                )
            else:
                todo.append((arm, sd, cache, args.seq_len, args.batch, args.steps, args.threads_per_worker))
        if todo:
            os.makedirs(os.path.dirname(args.resume_jsonl), exist_ok=True)
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
                for res in ex.map(_worker_task, todo):
                    cached_runs[(res["arm"], int(res["seed"]))] = res
                    out_list.append(res)
                    with open(args.resume_jsonl, "a", encoding="utf-8") as jf:
                        jf.write(json.dumps(res) + "\n")
                        jf.flush()
                    print(
                        f"[{tag}] seed={res['seed']:3d} | {res['arm']:24s} | unseen_arg={res['unseen_arg_bpb']:.5f} | "
                        f"seen={res['seen_arg_bpb']:.5f} | gap={res['mem_gap']:+.5f} | ep={res['epochs']:2d} | {res['wall_s']:.1f}s",
                        flush=True,
                    )
        return out_list

    cache = prepare_cache(T=args.seq_len)
    if args.mode == "smoke":
        r = run_single_arm(STAGE1_ARMS[0], 42, cache, T=args.seq_len, B=args.batch, steps=args.steps)
        print("[smoke]", json.dumps(r), flush=True)
        return

    # Stage 1: Discovery seeds [42, 137] across all 9 preregistered arms (B0..B8)
    s1_seeds = [42, 137]
    s1_pairs = [(arm, sd) for sd in s1_seeds for arm in STAGE1_ARMS]
    print(f"=== Stage 1 Discovery ({len(STAGE1_ARMS)} arms x {len(s1_seeds)} seeds = {len(s1_pairs)} runs) ===", flush=True)
    s1_res = _run_batch("S1", s1_pairs)

    by_arm_s1 = collections.defaultdict(dict)
    for r in s1_res:
        by_arm_s1[r["arm"]][r["seed"]] = r["unseen_arg_bpb"]

    ctrl_s1 = [by_arm_s1["B0_ctrl"][sd] for sd in s1_seeds]
    print("\n--- Stage 1 Paired Summary vs B0_ctrl ---", flush=True)
    s1_deltas = {}
    for arm in STAGE1_ARMS:
        vals = [by_arm_s1[arm.name][sd] for sd in s1_seeds]
        diffs = [v - c for v, c in zip(vals, ctrl_s1)]
        m_diff = float(np.mean(diffs))
        s1_deltas[arm.name] = m_diff
        wins = sum(1 for d in diffs if d < -1e-6)
        print(f"  {arm.name:24s}: mean={np.mean(vals):.5f} | delta={m_diff:+.5f} | wins={wins}/{len(s1_seeds)}", flush=True)

    # Build B9_verified_stack combining ONLY Stage-1 improvements (m_diff < -0.001)
    use_mac = s1_deltas["B3_sys_macro"] < -0.001
    use_gold = s1_deltas["B4_golden_tile"] < -0.001
    best_qual_mode, best_alpha = "uniform", 0.00
    if min(s1_deltas["B5_blind_res0"], s1_deltas["B6_r1safe_quality"]) < -0.001:
        if s1_deltas["B6_r1safe_quality"] <= s1_deltas["B5_blind_res0"]:
            best_qual_mode, best_alpha = "r1safe", 0.35
        else:
            best_qual_mode, best_alpha = "blind_res0", 0.35
    use_warm_half = 0.50 if s1_deltas["B7_eval_warm_half"] < -0.001 else 0.25
    use_tool_cur = s1_deltas["B8_tool_headtail_curric"] < -0.001

    b9_arm = ArmSpec(
        "B9_verified_stack", False, True, use_mac, use_gold, best_qual_mode, best_alpha, use_warm_half, use_tool_cur
    )
    print(f"\n[Stage-2 Stack Selected from Stage-1]: {b9_arm}", flush=True)

    # Stage 2: Run ALL single-factor arms + B9_verified_stack on held-out confirmation seeds [271, 503]
    # AND run B9_verified_stack on [42, 137] so every arm has full 4-seed + OOS 2-seed metrics!
    s2_seeds = [271, 503]
    s2_pairs = [(b9_arm, sd) for sd in s1_seeds]
    for sd in s2_seeds:
        for arm in [*STAGE1_ARMS, b9_arm]:
            s2_pairs.append((arm, sd))

    print(f"\n=== Stage 2 Held-Out OOS Confirmation ({len(s2_pairs)} runs on seeds {s2_seeds}) ===", flush=True)
    s2_res = _run_batch("S2", s2_pairs)

    all_res = s1_res + s2_res
    all_seeds = s1_seeds + s2_seeds
    by_arm = collections.defaultdict(dict)
    for r in all_res:
        by_arm[r["arm"]][r["seed"]] = r

    summary_rows = []
    print("\n================ FINAL 4-SEED & OOS CONFIRMATION TABLE ================", flush=True)
    for arm in [*STAGE1_ARMS, b9_arm]:
        v_all = [by_arm[arm.name][sd]["unseen_arg_bpb"] for sd in all_seeds]
        c_all = [by_arm["B0_ctrl"][sd]["unseen_arg_bpb"] for sd in all_seeds]
        d_all = [v - c for v, c in zip(v_all, c_all)]
        d_s1 = [by_arm[arm.name][sd]["unseen_arg_bpb"] - by_arm["B0_ctrl"][sd]["unseen_arg_bpb"] for sd in s1_seeds]
        d_s2 = [by_arm[arm.name][sd]["unseen_arg_bpb"] - by_arm["B0_ctrl"][sd]["unseen_arg_bpb"] for sd in s2_seeds]
        se_4 = float(np.std(d_all, ddof=1) / math.sqrt(len(d_all))) if arm.name != "B0_ctrl" else 0.0
        wins_4 = sum(1 for d in d_all if d < -1e-6)
        row = {
            "arm": arm.name,
            "mean_4seed": round(float(np.mean(v_all)), 6),
            "delta_s1_2seed": round(float(np.mean(d_s1)), 6),
            "delta_s2_oos_2seed": round(float(np.mean(d_s2)), 6),
            "delta_4seed": round(float(np.mean(d_all)), 6),
            "se_4seed": round(se_4, 6),
            "t_stat_4seed": round(float(np.mean(d_all)) / se_4, 2) if se_4 > 1e-9 else 0.0,
            "wins_4seed": f"{wins_4}/4",
            "per_seed": {str(sd): round(by_arm[arm.name][sd]["unseen_arg_bpb"], 6) for sd in all_seeds},
        }
        summary_rows.append(row)
        print(
            f"{arm.name:24s} | 4-seed={row['mean_4seed']:.5f} | d_S1={row['delta_s1_2seed']:+.5f} | "
            f"d_OOS={row['delta_s2_oos_2seed']:+.5f} | d_4seed={row['delta_4seed']:+.5f} ± {row['se_4seed']:.5f} "
            f"({row['t_stat_4seed']:+.2f}x SE, {row['wins_4seed']})",
            flush=True,
        )

    out_payload = {
        "issue": "#8720482",
        "architecture": "Unlooped Inkling 2 Mini (loop_num_passes=1, 12L, 5:1 SWA:Full, 4-tap K/V sconv, RelLag, BlockAttnRes, Softcapped SwiGLU, ShardedInklingMuonH + linear WSD 0.78)",
        "seq_len": args.seq_len,
        "batch": args.batch,
        "steps": args.steps,
        "discovery_seeds": s1_seeds,
        "oos_confirmation_seeds": s2_seeds,
        "train_docs": len(cache["train_docs"]),
        "val_docs": len(cache["val_docs"]),
        "repo_overlap": 0,
        "dev_reads": 0,
        "b9_spec": b9_arm._asdict(),
        "summary": summary_rows,
        "runs": all_res,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print(f"\n[saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
