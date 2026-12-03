"""Shared-head argument supervision after the first global Inkling layer."""
import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-nextt-1pass-60m'))
import screen as ref
from screen import torch, np, F, M, TR, ExtendedMuonHOptimizer, eval_tool_args_bpb


class IntermediateHead(ref.ScreenedNextTInkling):
    track = False

    def hidden(self, ids_2d):
        if not (self.training and self.track):
            return super().hidden(ids_2d)
        assert self.mode == 'ctrl'
        B, T = ids_2d.shape
        c = self.base.c
        ids = ids_2d.flatten()
        cu, _ = M.doc_boundaries(ids_2d, c['eos_id'])
        _, _, scale, *same = M.build_doc_meta(cu, B*T, c['log_scaling_n_floor'], c['log_scaling_alpha'])
        same = [x.float() for x in same]
        eps = c['eps']
        h = M.rms_norm_f32(self.base.embed(ids), self.base.embed_norm, eps)
        blocks = []
        read = M._block_attn_res_impl
        def readout(x):
            return M.rms_norm_f32(read(blocks, x, self.base.final_input_query, eps), self.base.norm, eps)
        for i, blk in enumerate(self.base.layers):
            a = h if blk.attn_res_query is None else read(blocks, h, blk.attn_res_query, eps)
            a = self._attn_sublayer(blk, a, B, T, scale, *same)
            if blk.is_block_boundary:
                blocks = [*blocks, M.unweighted_rms_norm_f32(h, eps)]
                h = a
            else:
                h = h + a
            h = h + self._mlp_sublayer(blk, read(blocks, h, blk.mlp_res_query, eps), *same)
            if i == 5:
                assert not blk.is_sliding
                self.mid = readout(h)
        return readout(h)


def run_arm(arm, seed, payload, strength):
    train_wins = payload["train_wins"]
    val_wins = payload["val_wins"]
    pb_lens = payload["pb_lens"]
    T = train_wins[0][0].shape[0]
    cfg = dict(
        M.CONFIG,
        vocab=payload["vocab_size"],
        bos_id=payload["bos_id"],
        eos_id=payload["eos_id"],
        hidden=64,
        inter=160,
        layers=arm.layers,
        heads=4,
        kv_heads=2,
        head_dim=16,
        seq_len=T,
        sliding_window_size=24,
        d_rel=8,
        rel_extent=24,
        qk_l2_clip_threshold=round(2.0 * math.sqrt(16), 6),
        rel_l2_clip_threshold=round(2.0 * math.sqrt(8), 6),
        sconv_kernel_size=4,
        loop_num_passes=1,
        loop_start=3,
        loop_end=max(6, arm.layers - 3),
        n_layers_per_attn_res_block=arm.block_sz,
        loop_gate_rank=4,
        checkpoint_loop=False,
        split_checkpoint_loop=False,
        emb_drop=0.0,
    )
    torch.manual_seed(seed)
    wrapper = IntermediateHead(cfg, arm.mode)
    wrapper.init_weights(seed)
    opt = ExtendedMuonHOptimizer(wrapper)

    rng = np.random.default_rng(seed + 900)
    B = 4
    w_lut = np.array([0.11, 0.04, 0.28, 0.20, 0.28, 0.36, 1.00, 1.00, 0.36], dtype=np.float32)
    peak_lr = 0.024
    peak_alr = 0.0096
    steps = arm.steps
    step0_loss = None

    for step in range(1, steps + 1):
        idxs = rng.integers(0, len(train_wins), size=B)
        ids_2d = np.stack([train_wins[i][0] for i in idxs], axis=0)
        cats_2d = np.stack([train_wins[i][1] for i in idxs], axis=0)
        elig_2d = np.ones_like(cats_2d, dtype=bool)
        elig_2d[:, :16] = False
        tgt_flat, cat_tgt_flat, valid_flat = TR.build_dense_targets(ids_2d, cats_2d, elig_2d, payload["eos_id"])
        w_np = w_lut[cat_tgt_flat] * valid_flat.astype(np.float32)
        w_sum = max(1e-6, float(w_np.sum()))

        frac = (step - 0.5) / steps
        alpha = strength * min(1.0, max(0.0, (0.75 - frac) / 0.25))
        wrapper.track = alpha > 0
        opt.zero_grads()
        h = wrapper.hidden(torch.from_numpy(ids_2d))
        W_act = opt.head_act.detach().float().requires_grad_(True)
        logits = F.linear(h, W_act)
        loss = (F.cross_entropy(logits, torch.from_numpy(tgt_flat), reduction="none") * torch.from_numpy(w_np)).sum() / w_sum
        if alpha > 0:
            positions = np.flatnonzero(valid_flat & ((cat_tgt_flat == 6) | (cat_tgt_flat == 7)))
            if len(positions) > 128:
                positions = positions[np.linspace(0, len(positions) - 1, 128, dtype=np.int64)]
            if len(positions):
                idx = torch.from_numpy(positions)
                mid = wrapper.mid.index_select(0, idx)
                aux = F.cross_entropy(F.linear(mid, W_act), torch.from_numpy(tgt_flat[positions]))
                loss = (loss + alpha * aux) / (1.0 + alpha)
            wrapper.mid = None
        if step == 1:
            step0_loss = float(loss.item())
        loss.backward()

        t_frac = (step - 0.5) / steps
        lr, _, mom_cd = TR.clock_wsd_schedule(step, t_frac, peak_lr, warmup_steps=5, wsd_decay=0.78)
        alr = peak_alr * (lr / peak_lr)
        opt.step(lr, alr, W_act.grad, mom_cd_frac=mom_cd)

    opt.sync_fp32_to_model()
    seen_bpb = eval_tool_args_bpb(wrapper, train_wins[:32], pb_lens)
    unseen_bpb = eval_tool_args_bpb(wrapper, val_wins, pb_lens)
    n_params = sum(p.numel() for p in wrapper.parameters())
    return step0_loss, seen_bpb, unseen_bpb, n_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', required=True, type=int)
    ap.add_argument('--steps', default=36, type=int)
    args = ap.parse_args()
    payload = ref.build_windows()
    for strength in (0, 0.10):
        t = time.perf_counter()
        result = run_arm(ref.ARMS_12L[0]._replace(steps=args.steps), args.seed, payload, strength)
        print(f'seed={args.seed} steps={args.steps} strength={strength} results={result} seconds={time.perf_counter()-t:.2f}', flush=True)


if __name__ == '__main__':
    main()
