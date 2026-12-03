"""Synthetic segmented input for an untimed v2 inference check (no tokenizer/data reads)."""
import torch


def make_ids(vocab, eos, window, device):
    # One short document, then one that extends past the near-attention window.
    assert vocab >= 2 and 0 <= eos < vocab and window > 0
    short, long = 41, window + 65
    ids = torch.arange(short + long, device=device) % (vocab - 1)
    ids = ids + (ids >= eos).long()
    ids[short-1] = eos
    return ids[None, :]


if __name__ == '__main__':
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'kernel-v2-control/job'))
    import model as M
    for eos in (0, 1, 255, 32767):
        ids = make_ids(32768, eos, 1024, 'cpu')
        cu, mx = M.doc_boundaries(ids, eos_id=eos)
        assert cu.tolist() == [0, 41, 1130] and mx == 1089
        assert (ids == eos).sum().item() == 1
        assert ids.min() >= 0 and ids.max() < 32768
    print('Verified stock document boundaries [0, 41, 1130], max document length 1089, four EOS IDs.')
