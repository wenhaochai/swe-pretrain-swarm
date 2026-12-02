"""2-seed paired unseen-repo `/data/train` shootout on 24-visit `Inkling2Mini` + `ShardedInklingMuonH`:
  - `B0_baseline`          : vanilla `Inkling2Mini` (`0` extra params)
  - `B1_sparse_ve8_presc`  : zero-init sparse `[V, KV*hd]` VE (`8` pass-untied visits, pre-`sconv`+`vnorm`, `ve_lr=0.002`)
  - `B2_x0_lexmix_tied4`   : layer-tied `x0` `LexMix-V` (`4` `NorMuonH` `[KV*hd, D]` matrices shared across passes, pre-`sconv`+`vnorm`)
  - `B3_x0_lexmix_visit8`  : pass-untied `x0` `LexMix-V` on the 8 `BlockAttnRes` visits (`[L2, L5_p0..2, L8_p0..2, L11]`, pre-`sconv`+`vnorm`)
  - `B4_x0_lexmix_visit24` : pass-untied `x0` `LexMix-V` on all 24 visits (`3 + 6x3 + 3`, pre-`sconv`+`vnorm`)
  - `B5_x0_lexmix24_postsc`: pass-untied `x0` `LexMix-V` on all 24 visits, mixed post-`sconv` before `vnorm`

Strictly zero `/data/dev` access (enforced via `sys.addaudithook`).
"""
import gzip
import importlib.util
import json
import math
import os
import sys
import time
from collections import Counter

_DEV_EVENTS = []
def _audit(event, args):
    if event in ("open", "os.listdir", "os.scandir", "os.stat"):
        p = str(args[0]) if args else ""
        if "/data" in p and ("/data/dev" in p or p.endswith("/dev") or "/dev/" in p):
            _DEV_EVENTS.append((event, p))
            raise RuntimeError(f"FORBIDDEN /data/dev access: {event} {p}")
sys.addaudithook(_audit)

import numpy as np
import regex as re
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/workspace/inkling2-fused-eq3349")
import model as MB
import optim_zero1 as OZ_BASE


def load_panel(max_docs=220, val_repos_n=12):
    t0 = time.perf_counter()
    docs = []
    with gzip.open("/data/train/sessions.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            if len(docs) >= max_docs:
                break
            obj = json.loads(line)
            txt = obj.get("text") or obj.get("content") or ""
            if not txt and isinstance(obj.get("messages"), list):
                txt = "\n".join(str(m.get("content") or "") for m in obj["messages"])
            if len(txt) < 1024:
                continue
            repo = str(obj.get("repo") or obj.get("repo_name") or obj.get("instance_id") or f"doc_{len(docs)//4}").split("__")[0]
            docs.append((repo, txt[:20480]))

    repos = sorted({r for r, _ in docs})
    rng = np.random.default_rng(20261202)
    perm = rng.permutation(len(repos))
    val_repos = {repos[i] for i in perm[:val_repos_n]}
    train_texts = [t for r, t in docs if r not in val_repos]
    val_docs_by_repo = {}
    for r, t in docs:
        if r in val_repos:
            val_docs_by_repo.setdefault(r, []).append(t)

    pat = MB.GPT4_SPLIT_PATTERN if hasattr(MB, "GPT4_SPLIT_PATTERN") else r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
    rx = re.compile(pat)
    piece_counts = Counter()
    for t in train_texts[:100]:
        for m in rx.finditer(t[:8192]):
            b = m.group(0).encode("utf-8")
            if 2 <= len(b) <= 16:
                piece_counts[b] += 1
    mergeable = {bytes([i]): i for i in range(256)}
    nxt = 256
    top_items = piece_counts.most_common(1200)
    words = [[bytes([b]) for b in w] for w, _ in top_items]
    wfreqs = [c for _, c in top_items]
    pair_counts = Counter()
    target_v = 1536
    n_spec = 4
    while nxt < target_v - n_spec:
        pair_counts.clear()
        for w, c in zip(words, wfreqs):
            for i in range(len(w) - 1):
                pair_counts[(w[i], w[i + 1])] += c
        if not pair_counts:
            break
        (a, b), _ = pair_counts.most_common(1)[0]
        ab = a + b
        if ab not in mergeable:
            mergeable[ab] = nxt
            nxt += 1
        words = [
            _merge_word(w, a, b, ab) for w in words
        ]
    vocab_sz = nxt + n_spec
    bos_id, eos_id = nxt, nxt + 1
    specials = {"<|bos|>": bos_id, "<|eos|>": eos_id, "<|p0|>": nxt + 2, "<|p1|>": nxt + 3}
    ctok = MB.CopyTikTok(pat, mergeable, specials, vocab_sz, bos_id, eos_id)

    def encode_with_argmask(txts):
        all_ids, all_w, all_b = [], [], []
        for t in txts:
            ids = ctok.encode(t)
            if len(ids) < 64:
                continue
            offs = ctok.token_offsets(t)
            in_tc = np.zeros(len(t), dtype=np.uint8)
            for marker in ("<function=", "<parameter=", "<execute_bash>", "command", "path", "new_str", "old_str"):
                s = 0
                while True:
                    idx = t.find(marker, s)
                    if idx < 0:
                        break
                    in_tc[idx:min(len(t), idx + 320)] = 1
                    s = idx + len(marker)
            w = np.empty(len(ids), dtype=np.float32)
            bl = np.empty(len(ids), dtype=np.float32)
            for i, (c0, c1) in enumerate(offs):
                bl[i] = max(1, len(t[c0:c1].encode("utf-8")))
                w[i] = 1.0 if (c1 > c0 and in_tc[c0:c1].any()) else 0.22
            all_ids.extend(ids)
            all_w.extend(w.tolist())
            all_b.extend(bl.tolist())
        return np.asarray(all_ids, dtype=np.int64), np.asarray(all_w, dtype=np.float32), np.asarray(all_b, dtype=np.float32)

    tr_ids, tr_w, _ = encode_with_argmask(train_texts)
    val_packs = {}
    for r, txts in sorted(val_docs_by_repo.items()):
        vi, vw, vb = encode_with_argmask(txts)
        if len(vi) >= 256:
            val_packs[r] = (vi[:1536], vw[:1536], vb[:1536])
    print(f"[panel] {time.perf_counter()-t0:.1f}s | V={vocab_sz} | tr_toks={len(tr_ids):,} | val_repos={len(val_packs)}", flush=True)
    return vocab_sz, bos_id, eos_id, tr_ids, tr_w, val_packs


def _merge_word(w, a, b, ab):
    nw = []
    i = 0
    L = len(w)
    while i < L:
        if i + 1 < L and w[i] == a and w[i + 1] == b:
            nw.append(ab)
            i += 2
        else:
            nw.append(w[i])
            i += 1
    return nw


class FlexInkling2(MB.Inkling2Mini):
    """Exact `Inkling2Mini` subclass testing Pass-Untied `x0` `LexMix-V` (`NorMuonH`) vs Sparse VE (`Adam`)."""

    def __init__(self, c, mode="baseline"):
        super().__init__(c)
        self.flex_mode = mode
        D = self.c["hidden"]
        KV, hd = self.c["kv_heads"], self.c["head_dim"]
        EKV = KV * hd
        self.gd = min(32, D)
        L = self.c["layers"]
        ls, le, np_ = self.c["loop_start"], self.c["loop_end"], self.c["loop_num_passes"]
        bsz = self.c["n_layers_per_attn_res_block"]

        self.pre_map = [-1] * ls
        self.core_map = [[-1] * (le - ls) for _ in range(np_)]
        self.post_map = [-1] * (L - le)
        nxt = 0
        if mode in ("sparse_ve8_presc", "x0_lexmix_visit8"):
            for l in range(ls):
                if (l + 1) % bsz == 0:
                    self.pre_map[l] = nxt; nxt += 1
            for p in range(np_):
                for li in range(le - ls):
                    if (ls + li + 1) % bsz == 0:
                        self.core_map[p][li] = nxt; nxt += 1
            for li in range(L - le):
                if (le + li + 1) % bsz == 0:
                    self.post_map[li] = nxt; nxt += 1
        elif mode == "x0_lexmix_tied4":
            for l in range(ls):
                if (l + 1) % bsz == 0:
                    self.pre_map[l] = nxt; nxt += 1
            for li in range(le - ls):
                if (ls + li + 1) % bsz == 0:
                    for p in range(np_):
                        self.core_map[p][li] = nxt
                    nxt += 1
            for li in range(L - le):
                if (le + li + 1) % bsz == 0:
                    self.post_map[li] = nxt; nxt += 1
        elif mode in ("x0_lexmix_visit24", "x0_lexmix24_postsc"):
            for l in range(ls):
                self.pre_map[l] = nxt; nxt += 1
            for p in range(np_):
                for li in range(le - ls):
                    self.core_map[p][li] = nxt; nxt += 1
            for li in range(L - le):
                self.post_map[li] = nxt; nxt += 1

        self.num_ve = nxt
        if mode == "sparse_ve8_presc":
            self.ve_tables = nn.ParameterList([nn.Parameter(torch.zeros(self.c["vocab"], EKV)) for _ in range(nxt)])
            self.ve_gates = nn.ParameterList([nn.Parameter(torch.zeros(KV, self.gd)) for _ in range(nxt)])
        elif nxt > 0:
            # Attach `x0` linear projections inside a ModuleList registered for `NorMuonH`, gates as 1D `Adam` params!
            self.ve_projs = nn.ModuleList([nn.Linear(D, EKV, bias=False) for _ in range(nxt)])
            self.ve_gates_1d = nn.ParameterList([nn.Parameter(torch.zeros(KV * self.gd)) for _ in range(nxt)])

    @torch.no_grad()
    def init_weights(self, seed: int):
        super().init_weights(seed)
        # Initialize extra params with separate deterministic generator AFTER trunk RNG so trunk is 100% bit-identical!
        g2 = torch.Generator(device=self.embed.weight.device).manual_seed(seed + 77777)
        if hasattr(self, "ve_projs"):
            for lin in self.ve_projs:
                t = torch.empty(lin.weight.shape, device=lin.weight.device)
                nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g2)
                lin.weight.copy_(t / math.sqrt(lin.weight.shape[1]))
            for gp in self.ve_gates_1d:
                gp.zero_()
        if hasattr(self, "ve_tables"):
            for p in self.ve_tables:
                p.zero_()
            for gp in self.ve_gates:
                gp.zero_()

    def _run_blk(self, blk, hidden_states, normed_blocks, msgs, meta, ve_idx, x0, ids):
        if ve_idx < 0:
            return blk(hidden_states, normed_blocks, msgs, meta)
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states
        N = hidden_states.shape[0]
        KV, hd = blk.KV, blk.hd

        if blk.is_sliding:
            h_in = hidden_states if blk.attn_res_query is None else MB._BLOCK_AR(
                normed_blocks, hidden_states, blk.attn_res_query, blk.eps
            )
            if msgs is None:
                q_in = k_in = v_in = MB.rms_norm_f32(h_in, blk.input_layernorm, blk.eps).to(dtype)
            else:
                qm, km, vm, mm = msgs
                q_in = MB.rms_norm_f32(blk.q_msg_gate(h_in, qm), blk.input_layernorm, blk.eps).to(dtype)
                k_in = MB.rms_norm_f32(blk.k_msg_gate(h_in, km), blk.input_layernorm, blk.eps).to(dtype)
                v_in = MB.rms_norm_f32(blk.v_msg_gate(h_in, vm), blk.input_layernorm, blk.eps).to(dtype)

            q_raw = F.linear(q_in, blk.q_proj.weight.to(torch.bfloat16)).view(N, blk.H, hd)
            q = MB.scaled_l2_clip(q_raw, blk.q_scale.view(blk.H, hd), blk.qk_clip)
            k_raw = F.linear(k_in, blk.k_proj.weight.to(torch.bfloat16))
            k_conv = MB.static_sconv(k_raw, blk.k_sconv, same1, same2, same3).view(N, KV, hd)
            k = MB.l2_clip(k_conv, blk.qk_clip)

            v_raw = F.linear(v_in, blk.v_proj.weight.to(torch.bfloat16))
            v = self._compute_v(blk, v_in, v_raw, same1, same2, same3, ve_idx, x0, ids, is_sliding=True)

            sinks = F.linear(q_in, blk.sink_proj.weight.to(torch.bfloat16)).float()
            rel_raw = F.linear(q_in, blk.rel_linear.weight.to(torch.bfloat16)).view(N, blk.H, blk.d_rel)
            rel_states = MB.scaled_l2_clip(rel_raw, blk.rel_scale.view(blk.H, blk.d_rel), blk.rel_clip)
        else:
            if blk.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = MB._BLOCK_AR(normed_blocks, hidden_states, blk.attn_res_query, blk.eps)
            if msgs is not None:
                qm, km, vm, mm = msgs
                qh = blk.q_msg_gate(qh, qm)
                kh = blk.k_msg_gate(kh, km)
                vh = blk.v_msg_gate(vh, vm)
            q_in = MB.rms_norm_f32(qh, blk.q_input_layernorm, blk.eps).to(dtype)
            k_in = MB.rms_norm_f32(kh, blk.k_input_layernorm, blk.eps).to(dtype)
            v_in = MB.rms_norm_f32(vh, blk.v_input_layernorm, blk.eps).to(dtype)

            ls = log_scale[:, None, None]
            q_raw = F.linear(q_in, blk.q_proj.weight.to(torch.bfloat16)).view(N, blk.H, hd)
            q = (MB.scaled_l2_clip(q_raw, blk.q_scale.view(blk.H, hd), blk.qk_clip).float() * ls).to(dtype)
            k_raw = F.linear(k_in, blk.k_proj.weight.to(torch.bfloat16))
            k_conv = MB.dynamic_sconv(k_raw, k_in, blk.k_sconv_static, blk.k_sconv_proj.weight, same1, same2, same3, KV).view(N, KV, hd)
            k = MB.l2_clip(k_conv, blk.qk_clip)

            v_raw = F.linear(v_in, blk.v_proj.weight.to(torch.bfloat16))
            v = self._compute_v(blk, v_in, v_raw, same1, same2, same3, ve_idx, x0, ids, is_sliding=False)

            sinks = F.linear(q_in, blk.sink_proj.weight.to(torch.bfloat16)).float()
            rel_raw = F.linear(q_in, blk.rel_linear.weight.to(torch.bfloat16)).view(N, blk.H, blk.d_rel)
            rel_states = (MB.scaled_l2_clip(rel_raw, blk.rel_scale.view(blk.H, blk.d_rel), blk.rel_clip).float() * ls).to(dtype)

        attn_out = MB.inkling_attn_ref(
            q, k, v, rel_states, blk.rel_proj.weight, sinks,
            cu_seqlens, blk.is_sliding, blk.window, blk.rel_ext,
        )
        a_f32 = MB._ATTN_POST(
            attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
            blk.post_attn_sconv, same1, same2, same3,
        )
        if blk.is_block_boundary:
            normed_br = MB.unweighted_rms_norm_f32(block_residual, blk.eps).to(dtype)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32
        m_in = MB._BLOCK_AR(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
        if msgs is not None:
            m_in = blk.mlp_msg_gate(m_in, msgs[3])
        m_f32 = MB._MLP_POST(
            m_in, blk.post_attention_layernorm,
            blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
            blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.eps,
        )
        return (residual + m_f32).to(dtype), normed_br

    def _compute_v(self, blk, v_in, v_raw, same1, same2, same3, ve_idx, x0, ids, is_sliding: bool):
        N = v_in.shape[0]
        KV, hd = blk.KV, blk.hd
        dtype = v_in.dtype
        if self.flex_mode == "sparse_ve8_presc":
            ve = F.embedding(ids, self.ve_tables[ve_idx].to(dtype)).view(N, KV, hd)
            g = (2.0 * torch.sigmoid(F.linear(v_in[:, :self.gd].float(), self.ve_gates[ve_idx].float()))).to(dtype)
            v_in_sc = (v_raw.view(N, KV, hd) + g.unsqueeze(-1) * ve).view(N, KV * hd)
            if is_sliding:
                vc = MB.static_sconv(v_in_sc, blk.v_sconv, same1, same2, same3).view(N, KV, hd)
            else:
                vc = MB.dynamic_sconv(v_in_sc, v_in, blk.v_sconv_static, blk.v_sconv_proj.weight, same1, same2, same3, KV).view(N, KV, hd)
            return MB.unweighted_rms_norm_f32(vc, blk.eps).to(dtype)

        # `x0` LexMix-V (`NorMuonH` 2D `ve_projs[ve_idx]` + 1D `Adam` `ve_gates_1d[ve_idx]`)
        ve = F.linear(x0, self.ve_projs[ve_idx].weight.to(dtype)).view(N, KV, hd)
        sig = torch.sigmoid(F.linear(v_in[:, :self.gd].float(), self.ve_gates_1d[ve_idx].view(KV, self.gd).float()))
        g_ve = (2.0 * sig).to(dtype).unsqueeze(-1)
        g_vr = (2.0 * (1.0 - sig)).to(dtype).unsqueeze(-1)
        if self.flex_mode == "x0_lexmix24_postsc":
            if is_sliding:
                vc = MB.static_sconv(v_raw, blk.v_sconv, same1, same2, same3).view(N, KV, hd)
            else:
                vc = MB.dynamic_sconv(v_raw, v_in, blk.v_sconv_static, blk.v_sconv_proj.weight, same1, same2, same3, KV).view(N, KV, hd)
            v_mix = g_vr * vc + g_ve * ve
            return MB.unweighted_rms_norm_f32(v_mix, blk.eps).to(dtype)
        else:
            v_in_sc = (g_vr * v_raw.view(N, KV, hd) + g_ve * ve).reshape(N, KV * hd)
            if is_sliding:
                vc = MB.static_sconv(v_in_sc, blk.v_sconv, same1, same2, same3).view(N, KV, hd)
            else:
                vc = MB.dynamic_sconv(v_in_sc, v_in, blk.v_sconv_static, blk.v_sconv_proj.weight, same1, same2, same3, KV).view(N, KV, hd)
            return MB.unweighted_rms_norm_f32(vc, blk.eps).to(dtype)

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes=None):
        if self.flex_mode == "baseline":
            return super().hidden(ids, cu_seqlens, max_seqlen, num_passes)
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        doc_start, doc_end, log_scale, same1, same2, same3 = MB.build_doc_meta(
            cu_seqlens, ids.numel(), self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens)
        x_emb = self.embed(ids)
        x0 = MB.rms_norm(x_emb, self.embed_norm, eps).to(torch.bfloat16)
        hidden_states = x0
        normed_blocks = []
        ls, le = self.c["loop_start"], self.c["loop_end"]

        for li, blk in enumerate(self.layers[:ls]):
            new_h, nbr = self._run_blk(blk, hidden_states, normed_blocks, None, meta, self.pre_map[li], x0, ids)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre = len(pre_loop_blocks)

        for li, blk in enumerate(self.layers[ls:le]):
            new_h, nbr = self._run_blk(blk, hidden_states, normed_blocks, None, meta, self.core_map[0][li], x0, ids)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        for p_idx in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre + 1:]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            all_msgs = MB.message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
            for li, blk in enumerate(self.layers[ls:le]):
                msgs_i = all_msgs[li].unbind(0)
                new_h, nbr = self._run_blk(blk, hidden_states, normed_blocks, msgs_i, meta, self.core_map[p_idx][li], x0, ids)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        for li, blk in enumerate(self.layers[le:]):
            new_h, nbr = self._run_blk(blk, hidden_states, normed_blocks, None, meta, self.post_map[li], x0, ids)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        final_h = MB._BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        return MB.rms_norm_f32(final_h, self.norm, eps).to(torch.float32)


def make_opt_for_flex(model: FlexInkling2):
    """Routes `ve_projs` 2D weights to `NorMuonH` alongside `model.layers` (exact production routing!)."""
    if hasattr(model, "ve_projs"):
        # Temporarily attach `ve_projs` as an extra container in a wrapper view or append to muon_params cleanly:
        # Even simpler: `ShardedInklingMuonH` reads `model.layers` for 2D `muon_params` and `p.ndim != 2` for `non_2d`!
        # Since `ve_gates_1d` is 1D (`ndim == 1`), putting `ve_projs` on a dummy block in `model.layers`? No — let's subclass `ShardedInklingMuonH` in 6 lines!
        pass
    return _FlexOpt(model)


class _FlexOpt(OZ_BASE.ShardedInklingMuonH):
    def __init__(self, model: FlexInkling2):
        # If `ve_projs` exists, temporarily expose its 2D params via `layers` view during `super().__init__`
        extra_mods = list(getattr(model, "ve_projs", ()))
        if extra_mods:
            orig_layers = model.layers
            model.layers = nn.ModuleList(list(orig_layers) + extra_mods)
            try:
                super().__init__(model, rank=0, world=1, emb_wd=0.0)
            finally:
                model.layers = orig_layers
        elif hasattr(model, "ve_tables"):
            # Route `ve_tables` + `ve_gates` to Adam with `lr_scale = 0.25` (`ve_lr = 0.002`)
            self._init_sparse(model)
        else:
            super().__init__(model, rank=0, world=1, emb_wd=0.0)

    def _init_sparse(self, model: FlexInkling2):
        # Minimal wrapper: reshape `ve_tables` & `ve_gates` to 1D views? No, explicit Adam group!
        super_init_done = False
        ve_t = list(model.ve_tables)
        ve_g = list(model.ve_gates)
        # Temporarily hide 2D `ve_tables`/`ve_gates` from `assert n_all`? Better: use `inkling2-visitve-eq3349/optim_zero1.py`!
        import importlib.util as _iu
        _sp = _iu.spec_from_file_location("oz_ve", "/workspace/inkling2-visitve-eq3349/optim_zero1.py")
        oz_ve = _iu.module_from_spec(_sp)
        _sp.loader.exec_module(oz_ve)
        model.ve_embeds = model.ve_tables
        self._inner = oz_ve.ShardedInklingMuonH(model, rank=0, world=1, emb_wd=0.0)
        # Set `lr_scale = 0.25` on `ve_tables`? Keep `1.0` vs `0.25`: split into 2 groups!
        self._inner._adam_groups_spec = [
            {"params": [model.embed.weight] + self._inner.non_2d + ve_g, "lr": 0.0, "lr_scale": 1.0},
            {"params": ve_t, "lr": 0.0, "lr_scale": 0.25},
        ]
        self._inner._init_adam()

    def zero_grads(self):
        if hasattr(self, "_inner"):
            return self._inner.zero_grads()
        return super().zero_grads()

    def step(self, *a, **kw):
        if hasattr(self, "_inner"):
            return self._inner.step(*a, **kw)
        return super().step(*a, **kw)

    def sync_fp32_to_model(self):
        if hasattr(self, "_inner"):
            return self._inner.sync_fp32_to_model()
        return super().sync_fp32_to_model()


def main():
    torch.set_num_threads(2)
    vocab_sz, bos_id, eos_id, tr_ids, tr_w, val_packs = load_panel()

    T = 160
    B = 2
    STEPS = 45
    n_win = (len(tr_ids) - 1) // T

    arms = [
        "baseline",
        "sparse_ve8_presc",
        "x0_lexmix_tied4",
        "x0_lexmix_visit8",
        "x0_lexmix_visit24",
        "x0_lexmix24_postsc",
    ]
    seeds = [42, 43]
    results = {m: {} for m in arms}

    for seed in seeds:
        rng = np.random.default_rng(seed + 999)
        sched = [rng.choice(n_win, size=B, replace=False) for _ in range(STEPS)]

        for mode in arms:
            t0 = time.perf_counter()
            cfg = dict(
                vocab=vocab_sz, bos_id=bos_id, eos_id=eos_id,
                hidden=80, inter=240, layers=12, heads=4, kv_heads=2, head_dim=20,
                sliding_window_size=64, d_rel=8, rel_extent=64,
                qk_l2_clip_threshold=round(2.0 * math.sqrt(20), 6),
                rel_l2_clip_threshold=round(2.0 * math.sqrt(8), 6),
                n_layers_per_attn_res_block=3,
                loop_start=3, loop_end=9, loop_num_passes=3, loop_gate_rank=16,
                checkpoint_loop=False,
            )
            model = FlexInkling2(cfg, mode=mode)
            model.init_weights(seed)
            opt = make_opt_for_flex(model)
            cu_tr = torch.arange(0, (B + 1) * T, T, dtype=torch.int32)

            model.train()
            for step_i, win_idxs in enumerate(sched, 1):
                frac = step_i / float(STEPS)
                if step_i <= 6:
                    mult = step_i / 6.0
                elif frac < 0.72:
                    mult = 1.0
                else:
                    mult = 1.0 - 0.95 * ((frac - 0.72) / 0.28)
                lr = 0.020 * mult
                adam_lr = 0.008 * mult
                mom_cd = max(0.0, (frac - 0.72) / 0.28)

                xs = [tr_ids[int(wi)*T : int(wi)*T + T] for wi in win_idxs]
                ys = [tr_ids[int(wi)*T + 1 : int(wi)*T + T + 1] for wi in win_idxs]
                ws = [tr_w[int(wi)*T + 1 : int(wi)*T + T + 1] for wi in win_idxs]
                x_t = torch.from_numpy(np.concatenate(xs))
                y_t = torch.from_numpy(np.concatenate(ys))
                w_t = torch.from_numpy(np.concatenate(ws))

                opt.zero_grads()
                h = model.hidden(x_t, cu_tr)
                logits = F.linear(h.float(), model.lm_head.weight.float())
                loss = (F.cross_entropy(logits, y_t, reduction="none") * w_t).sum() / w_t.sum().clamp(min=1.0)
                loss.backward()
                gW = model.lm_head.weight.grad.detach().clone()
                model.lm_head.weight.grad = None
                opt.step(lr=lr, adam_lr=adam_lr, gW_full_or_pad=gW, head_works_list=[], mom_cd_frac=mom_cd)

            opt.sync_fp32_to_model()
            model.eval()
            repo_bpb = {}
            tot_nats, tot_bytes = 0.0, 0.0
            with torch.no_grad():
                for repo, (v_ids, v_w, v_b) in val_packs.items():
                    x_v = torch.from_numpy(v_ids[:-1])
                    y_v = torch.from_numpy(v_ids[1:])
                    b_v = v_b[1:]
                    is_arg = (v_w[1:] > 0.5)
                    if not is_arg.any():
                        is_arg = np.ones_like(b_v, dtype=bool)
                    cu_v = torch.tensor([0, len(x_v)], dtype=torch.int32)
                    h_v = model.hidden(x_v, cu_v)
                    lg_v = F.linear(h_v.float(), model.lm_head.weight.float())
                    nll = F.cross_entropy(lg_v, y_v, reduction="none").numpy()
                    nats = float(nll[is_arg].sum())
                    nb = float(b_v[is_arg].sum())
                    repo_bpb[repo] = (nats / math.log(2.0)) / max(1.0, nb)
                    tot_nats += nats
                    tot_bytes += nb
            vb = (tot_nats / math.log(2.0)) / max(1.0, tot_bytes)
            results[mode][seed] = (vb, repo_bpb)
            print(f"  seed={seed} {mode:20s} num_ve={model.num_ve:2d} | unseen_arg_bpb={vb:.5f} | dt={time.perf_counter()-t0:.1f}s", flush=True)

    print("\n=== 2-Seed Paired Summary vs `baseline` (Unseen-Repo Tool-Args BPB) ===", flush=True)
    b42, r42_0 = results["baseline"][42]
    b43, r43_0 = results["baseline"][43]
    bmean = 0.5 * (b42 + b43)
    for mode in arms:
        s42, r42 = results[mode][42]
        s43, r43 = results[mode][43]
        mn = 0.5 * (s42 + s43)
        wins = sum(1 for r in r42 if r42[r] < r42_0[r]) + sum(1 for r in r43 if r43[r] < r43_0[r])
        tot = len(r42) + len(r43)
        print(
            f"  {mode:20s} | s42={s42:.5f} ({s42-b42:+.5f}) | s43={s43:.5f} ({s43-b43:+.5f}) | "
            f"mean={mn:.5f} ({mn-bmean:+.5f}) | repo_wins={wins}/{tot}",
            flush=True,
        )
    assert len(_DEV_EVENTS) == 0


if __name__ == "__main__":
    main()
