"""Tiny synthetic H0/H2a/H2b regressions: python -IB /path/to/test_hydramem.py."""
import importlib.util
import math
import os
from pathlib import Path
import sys
import unittest

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
sys.dont_write_bytecode = True
import torch
import torch.nn.functional as F

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import model as M
from optim_zero1 import ShardedInklingMuonH

# The control is read-only. Both copies intentionally share the unchanged custom-op module
# (loading the registration twice would conflict). No tokenizer or training entrypoint imported.
spec = importlib.util.spec_from_file_location('unloop_control', ROOT.with_name('inkling2-hydra-unloop-60m') / 'model.py')
BASE = importlib.util.module_from_spec(spec)
spec.loader.exec_module(BASE)
CFG = dict(vocab=32, eos_id=31, hidden=16, inter=32, layers=6, heads=2, kv_heads=1, head_dim=8,
           d_rel=4, rel_extent=8, sliding_window_size=8, ngram_rows=32, ngram_dim=8,
           emb_drop=0., checkpoint_interior=False)
# Includes a one-token document (adjacent EOS), and a window break NOT preceded by EOS.
IDS = torch.tensor([[3, 7, 31, 31, 6, 12, 4, 19], [2, 5, 1, 31, 8, 9, 11, 10]])
X = IDS.flatten()
CU, _ = M.doc_boundaries(IDS, eos_id=31)


def make(mode, module=M):
    model = module.Inkling2Mini(dict(CFG, hydramem_mode=mode))
    model.init_weights(123)
    return model


def memory_ref(memory, dtype=torch.float32):
    # Scalar, per-document oracle for the four screen hash heads; not derived from production indices.
    multipliers = [(1000003, 999983), (1300021, 1299989),
                   (1600033, 1599997, 1599991), (1900009, 1899997, 1899991)]
    parts = []
    for table, rows, mult in zip(memory.tables, (31, 29, 23, 19), multipliers):
        assert tuple(table.weight.shape) == (rows, CFG['ngram_dim'] // 4)
        indices = []
        for start, end in zip(CU.tolist(), CU.tolist()[1:]):
            for i in range(start, end):
                code = int(X[i]) * mult[0]
                for lag, prime in enumerate(mult[1:], 1):
                    prev = int(X[i-lag]) if i-lag >= start else CFG['vocab']
                    code += (prev+1) * prime
                indices.append(code % rows)
        parts.append(table.weight[indices])
    z = torch.cat(parts, -1)
    z = F.rms_norm(z, (z.size(-1),), eps=1e-6)
    return F.linear(z.to(dtype), memory.ngram_proj.weight.to(dtype))


def injection_ref(m, mode, mem):
    # Reuse UNCHANGED control block arithmetic, not the candidate's hidden() injection logic.
    b = make('none', BASE)
    if mode == 'source':
        b.layers[0].attn_res_query = torch.nn.Parameter(torch.zeros_like(m.layers[0].attn_res_query))
    b.load_state_dict({k:v for k,v in m.state_dict().items() if not k.startswith('memory.')})
    eps = b.c['eps']
    meta = (*BASE.build_doc_meta(CU, X.numel(), b.c['log_scaling_n_floor'], b.c['log_scaling_alpha']), CU, None, None)
    x = BASE.rms_norm(b.embed(X), b.embed_norm, eps).bfloat16()
    # The raw projected vector is NOT RMS-normalized. At t=0 its zero softmax slot still exists.
    states = [mem.bfloat16()] if mode == 'source' else []
    if mode == 'embed':
        x = (x.float() + mem.bfloat16().float()).bfloat16()
    for layer in b.layers:
        x, completed = layer(x, states, meta)
        if completed is not None:
            states = [*states, completed]
    return BASE.rms_norm_f32(BASE._BLOCK_AR(states, x, b.final_input_query, eps), b.norm, eps)


class HydraMemTest(unittest.TestCase):
    @torch.no_grad()
    def test_h0_and_quiet_initialization(self):
        control = make('none', BASE)
        h0 = control.hidden(X, CU)
        for mode in ('none', 'embed', 'source'):
            with self.subTest(mode=mode):
                m = make(mode)
                for name, val in control.state_dict().items():
                    self.assertTrue(torch.equal(val, m.state_dict()[name]), name)
                h = m.hidden(X, CU)
                if mode == 'none':
                    self.assertEqual(m.state_dict().keys(), control.state_dict().keys())
                else:
                    proj = m.memory.ngram_proj.weight
                    self.assertEqual(proj.count_nonzero().item(), 0)
                    self.assertEqual(len(m.memory.tables), 4)
                    for t in m.memory.tables:
                        self.assertGreater(t.weight.std().item(), 0)
                    if mode == 'source':
                        self.assertEqual(m.layers[0].attn_res_query.count_nonzero().item(), 0)
                        # Screen tolerance on this fixture, not a general identity against H0.
                        self.assertLess((h - h0).abs().max().item(), 5e-5)
                        self.assertTrue(torch.equal(h, injection_ref(m, mode, memory_ref(m.memory))))
                if mode != 'source':
                    self.assertTrue(torch.equal(h, h0))

    @torch.no_grad()
    def test_live_hash_injection_and_masks(self):
        self.assertEqual(CU.tolist(), [0, 3, 4, 8, 12, 16])
        masks = M.build_doc_meta(CU, X.numel(), 8, .1)[3:5]
        for mode in ('source', 'embed'):
            with self.subTest(mode=mode):
                m = make(mode)
                m.memory.ngram_proj.weight.normal_(std=.07, generator=torch.Generator().manual_seed(7))
                mem = memory_ref(m.memory)
                torch.testing.assert_close(m.memory(X, *masks, torch.float32), mem)
                h = m.hidden(X, CU)
                self.assertTrue(torch.equal(h, injection_ref(m, mode, memory_ref(m.memory, torch.bfloat16))))
                for cut in (4, 8, 12):  # EOS and non-EOS window boundaries
                    changed = X.clone()
                    changed[:cut] = (changed[:cut]+7) % CFG['vocab']
                    self.assertTrue(torch.equal(h[cut:], m.hidden(changed, CU)[cut:]))
                changed = X.clone()
                changed[14:] += 3
                self.assertTrue(torch.equal(h[:14], m.hidden(changed, CU)[:14]))

    def test_quiet_adam_first_update(self):
        for mode in ('source', 'embed'):
            with self.subTest(mode=mode):
                m = make(mode)
                # Nonzero embed decay catches accidental inheritance by memory; disable clipping
                # here to give first-step Adam a closed-form, coordinatewise oracle.
                opt = ShardedInklingMuonH(m, max_grad_norm=1e12, emb_wd=.1)
                groups = {id(p):g for g in opt.adam.param_groups for p in g['params']}
                tables = [t.weight for t in m.memory.tables]
                proj = m.memory.ngram_proj.weight
                scale = .5 / math.sqrt(CFG['ngram_dim'])
                for p, expected in [(proj, scale)] + [(t, 1.) for t in tables]:
                    self.assertEqual(groups[id(p)]['lr_scale'], expected)
                    self.assertEqual(groups[id(p)]['weight_decay'], 0.)
                before = [p.detach().clone() for p in tables]
                def backward():
                    opt.zero_grads()
                    logits = m.lm_head(m.hidden(X, CU))
                    F.cross_entropy(logits, (X+1) % CFG['vocab']).backward()
                backward()
                grad = proj.grad.clone()
                self.assertTrue(torch.isfinite(grad).all() and grad.abs().max() > 0)
                self.assertTrue(all(t.grad.count_nonzero() == 0 for t in tables))
                lr = .01
                opt.step(.001, lr, m.lm_head.weight.grad, [])
                expected = -lr * scale * grad / (grad.abs() + groups[id(proj)]['eps'])
                torch.testing.assert_close(proj, expected, rtol=1e-5, atol=1e-9)
                for p, old in zip(tables, before):
                    self.assertTrue(torch.equal(p, old))
                backward()  # The first real projection update must unlock all four tables.
                for p in tables:
                    self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().max() > 0)

    @unittest.skipUnless(os.getenv('HYDRAMEM_TEST_COMPILE') == '1', 'set HYDRAMEM_TEST_COMPILE=1 for AOTAutograd')
    def test_compiled_memory_read(self):
        from unittest.mock import patch
        mem = make('embed').memory
        with torch.no_grad():
            mem.ngram_proj.weight.normal_(std=.07, generator=torch.Generator().manual_seed(7))
        masks = M.build_doc_meta(CU, X.numel(), 8, .1)[3:5]
        def run():
            y = mem(X, *masks, torch.bfloat16)
            return (y, *torch.autograd.grad(y.float().square().mean(), mem.parameters()))
        reference = run()
        # Capture the train-time memory helper and its backward; no Inductor build on CPU.
        with patch.object(M, '_HYDRA_READ', torch.compile(M._hydra_read, backend='aot_eager', fullgraph=True)):
            for got, want in zip(run(), reference):
                torch.testing.assert_close(got, want)

    @unittest.skipUnless(M._HAS_TRITON and torch.cuda.is_available(), 'CUDA/Triton not available')
    def test_fused_source_read(self):
        device = 'cuda'
        rng = torch.Generator(device=device).manual_seed(22)
        # H2a adds a depth slot for layer 0, middle blocks and the final read.
        for nstates, qshape in [(1, (64,)), (4, (3,1,64))]:
            tensors = [torch.randn(9,64, device=device, generator=rng, dtype=torch.bfloat16)
                       for _ in range(nstates+1)]
            tensors.append(torch.randn(qshape, device=device, generator=rng))
            def run(fn):
                *states, x, q = [v.detach().requires_grad_() for v in tensors]
                out = fn(states, x, q, 1e-6)
                out = out if isinstance(out, torch.Tensor) else torch.stack(out)
                return (out, *torch.autograd.grad(out.square().mean(), (*states, x, q)))
            for got, want in zip(run(M._IAR.block_attn_res), run(M._block_attn_res_impl)):
                torch.testing.assert_close(got, want, rtol=.02, atol=2e-5)


if __name__ == '__main__':
    torch.set_num_interop_threads(1)
    unittest.main(verbosity=2)
