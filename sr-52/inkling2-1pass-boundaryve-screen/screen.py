"""CPU cross-site sharing screen. Builds-on: sr-52@862198d5; sr-46@83ffa107 (nanotb/351)."""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import math

parent = Path(__file__).resolve().parents[1] / 'inkling2-nextt-1pass-60m' / 'screen.py'
spec = importlib.util.spec_from_file_location('nextt_screen', parent)
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
torch, nn, F = S.torch, S.nn, S.F
SITES = (2, 5, 8, 11)  # donor exit rule, not the BlockAttnRes start marker


class LexMix(nn.Module):
    def __init__(self, blk, weight):
        super().__init__()
        self.weight = nn.Parameter(weight.clone())
        self.gate = nn.Parameter(torch.zeros(blk.KV * 32))  # donor: Adam, not a Muon matrix
        self.bias = nn.Parameter(torch.full((blk.KV,), -1.5))

    def forward(self, raw, v_in, x0):
        k = self.bias.numel()
        sig = F.linear(v_in[:, :32], self.gate.view(k, 32), self.bias).sigmoid().unsqueeze(-1)
        ve = F.linear(x0, self.weight).reshape(len(raw), k, -1)
        return ((2 * (1 - sig)) * raw.view_as(ve) + (2 * sig) * ve).reshape_as(raw)


class BoundaryModel(S.ScreenedNextTInkling):
    @torch.no_grad()
    def init_weights(self, seed):
        super().init_weights(seed)
        # Register each distinct parameter exactly once on a layer so the parent
        # optimizer visits projection matrices once and routes vectors to Adam.
        digest = hashlib.sha256()
        for p in self.base.parameters():
            digest.update(p.detach().numpy().tobytes())
        self.trunk_sha = digest.hexdigest()
        if self.mode == 'ctrl':
            return
        assert self.mode in ('tied', 'untied')
        g = torch.Generator().manual_seed(seed + 77777)
        blk = self.base.layers[SITES[0]]
        w = torch.empty_like(blk.v_proj.weight)
        nn.init.trunc_normal_(w, 0., 1., -3., 3., generator=g)
        w /= math.sqrt(w.size(1))
        # Deliberate departure from donor independent draws: same initial function.
        for i in (SITES[:1] if self.mode == 'tied' else SITES):
            self.base.layers[i].lex = LexMix(self.base.layers[i], w)

    def _value_input(self, blk, v_in, x0):
        raw = super()._value_input(blk, v_in, x0)
        if self.mode == 'ctrl' or blk.layer_idx not in SITES:
            return raw
        owner = self.base.layers[SITES[0]] if self.mode == 'tied' else blk
        return owner.lex(raw, v_in, x0)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', required=True, type=int, choices=(42, 137))
    seed = ap.parse_args().seed
    payload = S.build_windows()
    digest = hashlib.sha256()
    for key in ('pb_lens', 'train_wins', 'val_wins'):
        if key == 'pb_lens':
            digest.update(payload[key].tobytes())
        else:
            for ids, cats in payload[key]:
                digest.update(ids.tobytes()); digest.update(cats.tobytes())
    print('seed', seed, 'windows train/heldout', len(payload['train_wins']), len(payload['val_wins']),
          'candidate repos', payload['n_seen_repos'], payload['n_unseen_repos'], 'payload_sha256', digest.hexdigest(), flush=True)
    for name, mode in [('N0_ctrl', 'ctrl'), ('B1_tied', 'tied'), ('B4_untied', 'untied')]:
        s0, seen, unseen, n = S.run_arm(S.ArmCfg(name, 12, 3, mode, 36), seed, payload, BoundaryModel)
        print(f'seed={seed} arm={name} params={n} initial_loss={s0:.9f} seen={seen:.9f} heldout={unseen:.9f}', flush=True)
