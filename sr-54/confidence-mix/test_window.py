"""Standalone CPU regression for truncated and adjacent tool calls."""
import torch
from confidence import apply_window
from reference import calibrate


def test_prefixes():
    enter = 3
    resets = {4, 5, 6}  # closing tag, turn end, document end
    ids = torch.tensor([1,4,2,3,7,8,9,3,2,4,3,5,8,3,8,6,9,3,8,7])
    active = [(3,7), (7,9), (10,11), (13,15), (17,20)]
    rows = torch.randn(len(ids), 16, generator=torch.Generator().manual_seed(54))
    expected = rows.clone()
    for a,b in active:
        expected[a:b] = calibrate(rows[a:b], ids, torch.arange(a,b))
    for n in range(1,len(ids)+1):
        for chunk in (1,2,3,64):
            out = apply_window(rows[:n].clone(), ids[:n], ids[:n].tolist(), enter, resets, chunk)
            torch.testing.assert_close(out, expected[:n], atol=2e-6, rtol=1e-6)
    # A window beginning inside an unobserved call cannot infer the missing open.
    sub = apply_window(rows[4:9].clone(), ids[4:9], ids[4:9].tolist(), enter, resets)
    torch.testing.assert_close(sub[:3], rows[4:7], atol=0, rtol=0)
    torch.testing.assert_close(sub[3:], expected[7:9], atol=2e-6, rtol=1e-6)


if __name__ == '__main__':
    test_prefixes()
    print('80 prefix/chunk combinations and mid-call window reset passed')
