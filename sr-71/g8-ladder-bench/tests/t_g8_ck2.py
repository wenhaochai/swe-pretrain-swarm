# CPU (TRITON_INTERPRET=1) integration check of the G8 model hooks: grads with G8 on vs off, fp32 activations.
import os, sys, torch
os.environ["TRITON_INTERPRET"] = "1"
sys.path.insert(0, sys.argv[1])
import model as M
M._fused_ar = lambda x: True
if os.environ.get("AOT"): M.compile_blocks(backend="aot_eager")
torch.manual_seed(0)
cfg = dict(hidden=64, inter=128, heads=4, kv_heads=2, head_dim=16, vocab=512, bos_id=500, eos_id=501,
           sliding_window_size=16, rel_extent=16, seq_len=64)
cfg["checkpoint_loop"] = bool(os.environ.get("CKPT")); m = M.Inkling2Mini(cfg)
m.init_weights(1)
IA = M._IAR2
CNT = {"take": 0, "acc": 0}
_t0, _b0 = IA._g8_take, IA._g8_db_bufs
def _t(*a):
    r = _t0(*a); CNT["take"] += r is not None; return r
def _b(*a):
    r = _b0(*a); CNT["acc"] += r[1]; return r
IA._g8_take, IA._g8_db_bufs = _t, _b
with torch.no_grad():
    for p in m.parameters():
        p.add_(torch.randn_like(p) * 0.05)   # non-zero queries so every AttnRes path is live
ids = torch.randint(0, 500, (64,))
ids[20] = 501
cu, mx = M.doc_boundaries(ids.view(1, -1), eos_id=501)
params = [p for p in m.parameters() if p.requires_grad]
names = [n for n, p in m.named_parameters() if p.requires_grad]
cot = None
res = []
for on in (False, True):
    M.G8_ACCUM = on
    h = m.hidden(ids, cu, mx)
    if cot is None:
        cot = torch.randn_like(h.float())
    gs = torch.autograd.grad((h.float() * cot).sum(), params, allow_unused=True)
    res.append(gs)
nbad = 0
for n, a, b in zip(names, *res):
    if (a is None) != (b is None) or (a is not None and not torch.equal(a, b)):
        nbad += 1
        print("DIFF", n, None if a is None or b is None else (a - b).abs().max().item())
print("engaged:", CNT); print("model grads:", "ALL BIT-EXACT" if nbad == 0 else f"{nbad} differ", "| G2_EPILOGUE", M.G2_EPILOGUE)
