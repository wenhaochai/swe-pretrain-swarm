"""Synthetic CPU H4 experiment; imports the Stage5 harness, never its data runner."""
import os
import sys
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

WORK = Path(__file__).resolve().parent.parent
sys.dont_write_bytecode = True  # Keep the sibling source projects read-only.
sys.path[:0] = [str(WORK), str(WORK / 'msar-taps-recompute46')]
os.environ['INKLING_STAGE5_BASE'] = str(WORK / 'inkling2-quiet-msggate-eq3349')
import ablate_stage5_hydra46 as stage
from temporal_write import recompute


class RecomputedWrite(stage.EosMSARTemporalAug):
    def forward(self, raw, seg):
        return recompute(raw, seg, *self.taps)


class RecomputedH4(stage.HydraStage5Inkling):
    """Only replace temporal writes; inherit the untouched eager routing for this control."""
    def __init__(self, cfg):
        super().__init__(cfg, 'H4_msar_4stream')
        self.msar_initial = RecomputedWrite(self.c['hidden'])
        self.msar_writes = torch.nn.ModuleList(RecomputedWrite(self.c['hidden']) for _ in self.msar_writes)


class CheckpointH4(RecomputedH4):
    replay_keys = False
    def _depth_block(self, start, stop, hidden0, seg, log_scale, s1, s2, s3, ds, de, cu, *history):
        # Interleaved, immutable (source, key) history; repeated inputs across blocks are
        # the very same tensors. Let autograd sum all consumer paths, including through keys.
        first = max(1, start)
        queries = torch.stack([self.msar_reads[i - 1].query for i in range(first, stop)])
        sources = history if self.replay_keys else history[::2]
        keys = tuple(stage._msar_source_key(src) for src in sources) if self.replay_keys else history[1::2]
        retrieved, lse = stage._msar_completed_read(queries, sources, keys)
        raw = partial = None
        for step in range(start, stop):
            if step == 0:
                h = hidden0
            else:
                rd = self.msar_reads[step - 1]
                streams = retrieved[step - first]
                if partial is not None:
                    streams = stage._msar_merge_partial(streams, lse[step - first], partial,
                                                        stage._msar_source_key(partial), rd.query)
                h = rd(streams)
            layer = self.layers[step // 2]
            if step % 2 == 0:
                delta = self._run_attn_branch(layer, h, h, h, log_scale, s1, s2, s3, ds, de, cu)
            else:
                delta = self._run_mlp_branch(layer, h, s1, s2, s3, torch.float32)
            if step == 2 * len(self.layers) - 1:
                return stage.MB.rms_norm_f32(h + delta, self.norm, self.c['eps'])
            raw = delta if raw is None else raw + delta
            partial = self.msar_writes[step](raw, seg)
        return (partial,) if self.replay_keys else (partial, stage._msar_source_key(partial))

    def hidden(self, ids, cu, max_seqlen=0, num_passes=None):
        assert not ids.is_cuda and all(n == 3 for n in self.msar_block_sizes)
        c = self.c
        idx = torch.arange(ids.numel(), dtype=torch.int32, device=cu.device)
        seg = torch.searchsorted(cu[1:], idx, right=True)
        ds, de = cu[seg], cu[seg + 1]
        scale = 1 + c['log_scaling_alpha'] * (((idx - ds + 1).float() / c['log_scaling_n_floor']).clamp(min=1).log())
        masks = tuple((seg[k:] == seg[:-k]).float()[:, None] for k in (1, 2, 3))
        h0 = stage.MB.rms_norm(self.embed(ids), self.embed_norm, c['eps'])
        src = self.msar_initial(h0, seg)
        history = (src,) if self.replay_keys else (src, stage._msar_source_key(src))
        for start in range(0, 2 * len(self.layers), 6):
            result = checkpoint(self._depth_block, start, start + 6, h0 if start == 0 else None,
                                seg, scale, *masks, ds, de, cu, *history, use_reentrant=False)
            if start + 6 == 2 * len(self.layers):
                return result
            history += result


class KeyReplayH4(CheckpointH4):
    replay_keys = True
