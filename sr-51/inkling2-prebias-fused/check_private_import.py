"""Regression for the scorer's unregistered exec_module; synthetic CPU inputs only."""
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import torch
from tokenizers import Tokenizer, models

RECIPE = Path(__file__).resolve().parent / 'recipe'
PRIVATE = 'nanotb_submission_model'


def test_private_import():
    sys.path.insert(0, str(RECIPE))
    assert PRIVATE not in sys.modules and 'model' not in sys.modules
    spec = importlib.util.spec_from_file_location(PRIVATE, RECIPE / 'model.py')
    private = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(private)
    assert PRIVATE not in sys.modules and 'model' not in sys.modules
    ordinary = importlib.import_module('model')

    for m in (ordinary, private):
        assert m.dynamic_sconv is m._inkling_sconv.dynamic_sconv
        if m._HAS_TRITON:
            assert m._BLOCK_AR is m._inkling_attnres.block_attn_res
            assert m._FUSED_SLIDE_ATTN is m._inkling_attn_fused.inkling_attn_fused
    assert private.Block is not ordinary.Block

    cfg = dict(ordinary.CONFIG, hidden=32, inter=48, vocab=64, heads=2, kv_heads=1,
               head_dim=16, d_rel=8, rel_extent=16, sliding_window_size=16,
               loop_gate_rank=4, seq_len=32)
    net = ordinary.Inkling2Mini(cfg)
    net.init_weights(11)
    net.marginal_bias.copy_(torch.linspace(-2, 2, cfg['vocab']))
    ids = torch.tensor([[3, 1, 7, 2, 5, 9, 1, 6]])
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        torch.save(net.state_dict(), root / 'model.pt')
        (root / 'config.json').write_text(json.dumps({'model': cfg}))
        Tokenizer(models.WordLevel({'a': 0})).save(str(root / 'tokenizer.json'))
        a, b = (m.load(temp, 'cpu') for m in (ordinary, private))
        expected = a.logits(ids)
        assert torch.isfinite(expected).all() and torch.equal(expected, b.logits(ids))
        # Also exercise the installed scorer's real import + load, not its dataset driver.
        sys.path.append('/task')
        from nanotb.score import load_model
        assert torch.equal(expected, load_model(str(RECIPE), temp, 'cpu').logits(ids))
        assert PRIVATE not in sys.modules

    # A snapshot of globals could match eager logits yet break late compile_blocks
    # rebinding. Count full-layer calls specifically from inside the split checkpoint.
    for m, loaded in ((ordinary, a), (private, b)):
        cu, mx = m.doc_boundaries(ids)
        stats = m._inkling_ckpt.STATS
        before = stats['split_visits']
        with patch.object(m, '_FULL_PRE', wraps=m._FULL_PRE) as stage:
            h = loaded.model.hidden(ids.flatten(), cu, mx)
            assert stats['split_visits'] - before == 18
            assert stage.call_count == 4  # layer 5 three times, layer 11 once
            h.float().square().sum().backward()
        if m is ordinary:
            expected_h = h.detach()
        else:
            assert torch.equal(expected_h, h)
    ga, gb = (dict(obj.model.named_parameters()) for obj in (a, b))
    assert ga.keys() == gb.keys() and ga['embed.weight'].grad is not None
    for name in ga:
        x, y = ga[name].grad, gb[name].grad
        assert (x is None and y is None) or (x is not None and y is not None and torch.equal(x, y)), name


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    test_private_import()
    print('Private exec, scorer load/logits, live patches and training gradients: PASS')
