"""Exercise the positive rendered-copy gate on made-up repetitive sessions."""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import torch

import model
import rendercopy


def check(path):
    torch.manual_seed(48)
    torch.set_num_threads(1)
    base = model.load(path, 'cpu')
    assert getattr(base, 'bonus', None) is None
    docs = []
    for i in range(10):
        text = (f'alpha {i} "beta"\n' * 4).strip()
        call = json.dumps({'name': 'edit', 'arguments': {'file_text': text}})
        docs.append('<tool_response>' + text + '</tool_response><|start_header_id|>assistant<|end_header_id|>\n\n<tool_call>\n' + call + '\n</tool_call><|eot_id|>')
    weights, info = rendercopy.fit_rendercopy_bonus(base, base.tok, docs, base.context,
                                                   torch.device('cpu'), 0, 1, False,
                                                   eos_id=base.eos_id, smoke_mode=True)
    assert info['enabled'] and weights is not None, info
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / 'checkpoint'
        shutil.copytree(path, out)
        cfg_file = out / 'config.json'
        cfg = json.loads(cfg_file.read_text())
        cfg.update(rendercopy=info, bonus_weights=weights)
        cfg_file.write_text(json.dumps(cfg))
        fitted = model.load(str(out), 'cpu')
        ids = torch.tensor([base.tok.encode(docs[0])[:base.context]])
        z = base.logits(ids)
        ref = rendercopy.apply_bonus(ids[0], base.tok, z[0], fitted.bonus, eos_id=base.eos_id)[None]
        got = fitted.logits(ids)
        assert torch.isfinite(got).all() and torch.equal(got, ref)
        changed = (got != z).any(-1)[0].nonzero().flatten()
        active = [int(q) for q in changed if int(q) + 1 < ids.shape[1]]
        assert active
        worst = 0.
        for q in active:
            perturbed = ids.clone()
            perturbed[:, q+1:] = 97
            diff = (fitted.logits(perturbed)[:, :q+1] - got[:, :q+1]).abs().max().item()
            worst = max(worst, diff)
        assert worst <= 1e-4
        from test_copy_isolation import check as check_isolation
        check_isolation(str(out))
        print(f'active_render_cuts={len(active)} max_diff={worst:.8g}')
        print(f"fit_positions={info['fit_positions']} val_positions={info['val_positions']} reload_diff=0")


if __name__ == '__main__':
    check(sys.argv[1])
