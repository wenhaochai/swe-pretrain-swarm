"""Exercise saved-checkpoint scoring on synthetic packed windows, without dev data."""
import importlib.util
import json
import sys
from pathlib import Path

import torch


def test(source, checkpoint):
    spec = importlib.util.spec_from_file_location('judge_model', Path(source) / 'model.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    lm = m.load(checkpoint, 'cpu').eval()
    rng = torch.Generator().manual_seed(5517)
    errors = {}

    def check(name, actual, expect, exact=False):
        errors[name] = (actual - expect).abs().max().item()
        torch.testing.assert_close(actual, expect, atol=0 if exact else 1e-5, rtol=0 if exact else 1e-5)

    ids = torch.randint(0, 128, (2, 32), generator=rng)
    ids[0, [0, 1, 17, 31]] = lm.eos_id
    orig = lm.logits(ids)
    # Whole-window changes in row 0 must not affect row 1, even though rows are flattened internally.
    altered = ids.clone(); altered[0] = torch.randint(0, 128, (32,), generator=rng)
    check('other_window', lm.logits(altered)[1], orig[1])
    check('separate_call', lm.logits(ids[1:])[0], orig[1])
    # Preserve the boundary token, but replace the preceding document (including its boundary layout).
    altered = ids.clone(); altered[0, :17] = 52
    check('prior_document', lm.logits(altered)[0, 18:], orig[0, 18:])
    for end in (1, 2, 16, 17, 18, 31):
        altered = ids.clone(); altered[:, end:] = 93
        check('prefix_' + str(end), lm.logits(altered)[:, :end], orig[:, :end])
    check('repeat_after_unrelated', lm.logits(ids), orig, exact=True)
    return errors


if __name__ == '__main__':
    torch.set_num_threads(1)
    print(json.dumps(test(*sys.argv[1:])))
