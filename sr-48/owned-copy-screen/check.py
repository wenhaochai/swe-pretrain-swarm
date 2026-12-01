"""Linux CPU diagnostic. From any cwd: python -I /absolute/path/to/check.py

Loads only two hash-pinned modules from the adjacent git checkout; their blobs
are identical in both copy follow-ups. No archives, checkpoint, tokenizer or data.
"""
import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve()
ARM = HERE.parents[1] / 'bpe-pointer-followup'


def load(name, digest):
    path = ARM / (name + '.py')
    src = path.read_bytes()
    assert hashlib.sha256(src).hexdigest() == digest
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(src, str(path), 'exec'), mod.__dict__)
    return mod


P = load('pointer', '1e06455299287c37697fff801a988baa4dfc6b14e88c1040b0e3434210d8f753')
R = load('rendercopy', '1ebd473409c05795d6a7c6316849883c628afaa498e0da5563aee782cdda62fa')
ENTER, LEAVE, RESP, END, EOT, EOS = range(128, 134)


class ASCII:
    special_tokens = dict(zip(('<tool_call>', '</tool_call>', '<tool_response>',
                               '</tool_response>', '<|eot_id|>'), range(128, 133)))
    pb = [bytes([i]) for i in range(128)] + [b''] * 6
    eos_id = EOS

    def encode(self, s):
        return list(s.encode('ascii'))

    def decode(self, ids):
        return b''.join(self.pb[i] for i in ids).decode('ascii')


tok = ASCII()
markers = (ENTER, LEAVE, EOT, EOS)


def owned_pointer(ids, h, dst, head):
    # Private writable slice of the scorer's *new* dense output, not a public
    # tensor-in/tensor-out API. No live reader, overlapping strides, grad or
    # cross-row alias. A borrowed tensor (including detach()) is NOT safe here.
    pos = P.call_positions(ids, *markers)
    if not pos.numel():
        return
    state = head.prepare(ids, h, eos_id=EOS)
    for start in range(0, len(pos), 512):
        z = pos[start:start + 512]  # nonzero of 1-D mask: distinct, monotone
        base = dst.index_select(0, z)  # gather before overwriting these rows
        dst[z] = head(ids, h, z, base, state, target=None)


def owned_bonus(ids, dst, net):
    # Run after pointer completes. Each position emitted once, each valid ID
    # distinct by candidates' best dict. Padded ID 0 is not an extra write.
    pos, cc, ff = R.candidates(ids, tok, eos_id=EOS)
    for start in range(0, len(pos), 512):
        sl = slice(start, start + 512)
        z, c, f = map(torch.as_tensor, (pos[sl], cc[sl], ff[sl]))
        rows = dst.index_select(0, z)  # full post-pointer rows for lse etc.
        fe, lse, lp = R.enrich(rows, c, f)
        b = net(fe)
        r, k = torch.where(f[:, :, 0] != 0)
        dst[z[r], c[r, k]] = lse[r, 0] + torch.logaddexp(lp[r, k], b[r, k])


def fixture(t, v, dense=False, dtype=torch.bfloat16):
    torch.manual_seed(48)
    doc = [RESP, *b'abc"xyz', END, ENTER, *b'abc\\"xyzabc', LEAVE, EOT]
    seq = doc + [EOS] + doc
    if dense:
        seq += [ENTER] + list(b'abc' * 175) + [LEAVE]
    assert len(seq) <= t <= 1024 and 134 <= v <= 4096
    ids = torch.tensor(seq + [32] * (t - len(seq)))
    h = torch.randn(t, 16).to(dtype)
    raw = torch.randn(t, v)
    a = torch.arange(v)
    head = P.SessionPointer(16, a, torch.stack((a, (a + 1) % v, (a + 2) % v))).eval()
    net = R.Bonus().eval()
    # Avoid constant gates/bonus. Render features should sense their logit source.
    for layer in (head.mix[-1], net.net[-1]):
        layer.weight.normal_(0, .15)
    return ids, h, raw, head, net


def bits(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def apply(mode, ids, h, dst, head, net):
    if mode == 'owned':
        owned_pointer(ids, h, dst, head)
        owned_bonus(ids, dst, net)
    else:
        dst[:] = head.apply_to_logits(ids, h, dst, *markers)
        dst[:] = R.apply_bonus(ids, tok, dst, net, eos_id=EOS)


def compare(ids, h, base, head, net):
    # Nonmutating frozen reference; separately test wrapper-style assignments
    # in the memory worker. Simulate freshly filled batched output with guards.
    inputs = [ids, h, base, *head.state_dict().values(), *net.state_dict().values()]
    snapshots = [a.clone() for a in inputs]
    p = head.apply_to_logits(ids, h, base, *markers)
    p0 = p.clone()
    ref = R.apply_bonus(ids, tok, p, net, eos_id=EOS)
    bits(p, p0)
    buf = torch.full((3, *base.shape), 9.25)
    d = buf[1]
    d.copy_(base)
    owned_pointer(ids, h, d, head)
    bits(p, d)
    owned_bonus(ids, d, net)
    bits(ref, d)
    assert torch.isfinite(d).all() and (buf[0] == 9.25).all() and (buf[2] == 9.25).all()
    for a, snapshot in zip(inputs, snapshots):
        bits(a, snapshot)
    bits(F.cross_entropy(d[:-1], ids[1:], reduction='none'),
         F.cross_entropy(ref[:-1], ids[1:], reduction='none'))
    pp = P.call_positions(ids, *markers)
    untouched = torch.ones(len(ids), dtype=torch.bool)
    untouched[pp] = False
    bits(d[untouched], base[untouched])
    rp, cc, ff = R.candidates(ids, tok, eos_id=EOS)
    assert set(rp) <= set(pp.tolist())
    mask = torch.zeros_like(base, dtype=torch.bool)
    r, k = (ff[:, :, 0] != 0).nonzero()
    mask[rp[r], cc[r, k]] = True
    bits(p[~mask], d[~mask])
    if len(rp):
        # A real escaped-source candidate changed on top of a changed pointer row.
        r, k = (ff[:, :, 2] > 0).nonzero()
        z, c = rp[r], cc[r, k]
        assert ((d[z, c] != p[z, c]) & (p[z, c] != base[z, c])).any()
        wrong_source = R.apply_bonus(ids, tok, base, net, eos_id=EOS)
        assert not torch.equal(d[z, c], wrong_source[z, c])
    else:
        assert not len(pp) and p is base and ref is p
    return d, (len(pp), len(rp))


def equivalence():
    for dtype in (torch.float32, torch.bfloat16):
        ids, h, base, head, net = fixture(96, 256, dtype=dtype)
        full, counts = compare(ids, h, base, head, net)
        cuts = []
        for cut in (5, 13, 20, 39, 48):
            # Change future content/hidden/base at fixed length; preserve marker
            # layout so kernel batch shapes aren't an incidental variable.
            alt, ah, ab = ids.clone(), h.clone(), base.clone()
            alt[cut:] = torch.where(ids[cut:] < 128, (ids[cut:] + 1) % 128, ids[cut:])
            ah[cut:].neg_(); ab[cut:].neg_()
            changed = ab.clone()
            apply('owned', alt, ah, changed, head, net)
            expected = ab.clone()
            apply('frozen', alt, ah, expected, head, net)
            bits(changed, expected)
            bits(full[:cut], changed[:cut]); cuts.append(cut)
        eos = ids.tolist().index(EOS)
        a, b, c = ids.clone(), h.clone(), base.clone()
        a[:eos] = torch.where(ids[:eos] < 128, 32, ids[:eos]); b[:eos].neg_(); c[:eos].neg_()
        apply('owned', a, b, c, head, net)
        bits(full[eos + 1:], c[eos + 1:])
        compare(torch.zeros_like(ids), h, base, head, net)
        print('pass', dtype, 'pointer/render', counts, 'suffix cuts', cuts, 'EOS', eos)
    _, counts = compare(*fixture(600, 256, dense=True))
    assert min(counts) > 512
    print('pass multi-chunk pointer/render', counts)


def rss():
    return {k: int(v.split()[0]) for k, v in
            (line.split(':', 1) for line in Path('/proc/self/status').read_text().splitlines())
            if k in ('VmRSS', 'VmHWM')}  # Linux KiB


def memory(mode, profile):
    ids, h, dst, head, net = fixture(1024, 4096)
    before = rss()
    if profile:
        # Signed allocation events relative to the already-live inputs/output.
        # CPU PyTorch allocator only; not RSS or Python/native library workspace.
        with torch.autograd.profiler.profile(use_kineto=True, profile_memory=True,
                                             use_cpu=True, record_shapes=True) as prof:
            apply(mode, ids, h, dst, head, net)
        events = sorted((e for e in prof.kineto_results.events() if e.name() == '[memory]'),
                        key=lambda e: e.start_ns())
        live = peak = 0
        for e in events:
            live += e.nbytes()
            peak = max(peak, live)
        clones = sum(e.name == 'aten::clone' and e.input_shapes[0] == list(dst.shape)
                     for e in prof.function_events)
        assert events and live == 0 and clones == (2 if mode == 'frozen' else 0)
        print(json.dumps(dict(mode=mode, extra_peak_bytes=peak, full_clones=clones)))
    else:
        apply(mode, ids, h, dst, head, net)
        print(json.dumps(dict(mode=mode, before_KiB=before, after_KiB=rss())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', choices=('frozen', 'owned'))
    parser.add_argument('--profile', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with torch.no_grad():
        if args.worker:
            memory(args.worker, args.profile)
        else:
            print('torch', torch.__version__, 'CPU threads', torch.get_num_threads(), flush=True)
            equivalence()
            sys.stdout.flush()
            for flag in ([], ['--profile']):
                peaks = []
                for mode in ('frozen', 'owned'):
                    result = subprocess.check_output([sys.executable, '-I', str(HERE), '--worker', mode, *flag], text=True)
                    print(result.strip(), flush=True)
                    if flag:
                        peaks.append(json.loads(result)['extra_peak_bytes'])
                if flag:
                    assert peaks[0] - peaks[1] == 1024 * 4096 * 4
