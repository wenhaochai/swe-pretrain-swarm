import os, sys, importlib.util, torch
os.environ["TRITON_INTERPRET"] = "1"
spec = importlib.util.spec_from_file_location("iar", sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
torch.manual_seed(0)
N, D = int(os.environ.get("N", 37)), 64
DT = getattr(torch, os.environ.get("DT", "float32"))
leaves = {
    "x": torch.randn(N, D), "W0": torch.randn(D, D) / 8, "W1": torch.randn(D, D) / 8, "W2": torch.randn(D, D) / 8,
    "q1": torch.randn(D), "q3": torch.randn(3, 1, D), "qf": torch.randn(D), "qm": torch.randn(D),
    "ln1": 1 + torch.randn(D) / 4, "lq": 1 + torch.randn(D) / 4, "lk": 1 + torch.randn(D) / 4, "lv": 1 + torch.randn(D) / 4,
    "ln2": 1 + torch.randn(D) / 4, "G": torch.randn(D, D) / 8,
}
leaves = {k: v.clone().requires_grad_(True) for k, v in leaves.items()}

def run(g8):
    L = leaves
    sink = M.g8_sink if g8 else (lambda t: t)
    tap = (lambda t, tp: M.g8_tap(t, tp)) if g8 else (lambda t, tp: t)
    mk = (lambda: M.G8Tap()) if g8 else (lambda: None)
    h = L["x"].to(DT)
    b0 = sink(M.unweighted_rms_norm_bf16(h @ L["W0"].to(DT), out_dtype=DT))
    b1 = sink(M.unweighted_rms_norm_bf16(torch.tanh(h @ L["W1"].to(DT)), out_dtype=DT))
    blocks = [b0, b1]
    for j in range(int(os.environ.get("NBLK", 2)) - 2):
        blocks.append(sink(M.unweighted_rms_norm_bf16(torch.sin((j + 2) * (h @ L["W1"].to(DT))), out_dtype=DT)))
    # 1-way attention AR at a non-boundary layer
    tp, ty = mk(), mk()
    q_in = M.block_attn_res_rms_norm(blocks, h, L["q1"], L["ln1"], out_dtype=DT, dp_tap=tp, dy_tap=ty)
    a = torch.sigmoid(q_in @ L["W2"].to(DT))                    # PRE consumer
    o = a * tap(q_in, ty) + tap(h, tp)                          # o_gate + residual consumers
    # 3-way attention AR
    tp3, ty3 = mk(), mk()
    qq, kk, vv = M.block_attn_res_rms_norm_3way(blocks, o, L["q3"], L["lq"], L["lk"], L["lv"], out_dtype=DT, dp_tap=tp3, dy_tap=ty3)
    a3 = torch.softmax(qq @ kk.T / 8, -1) @ vv
    o3 = a3 * tap(qq, ty3) + tap(o, tp3)
    # MLP AR with fp32 residual tap
    r32 = o3.float()
    tr = mk()
    m_in = M.block_attn_res_rms_norm(blocks, r32, L["qm"], L["ln2"], out_dtype=DT, dp_tap=tr)
    r2 = tap(r32, tr) + torch.relu(m_in @ L["G"].to(DT)).float()
    # final AR (first consumer of the blocks in backward)
    fin = M.block_attn_res(blocks, r2, L["qf"])
    loss = (fin.float() ** 2).mean() + (r2.float().sin()).mean()
    for v in L.values():
        v.grad = None
    loss.backward()
    return {k: v.grad.clone() for k, v in L.items()}

ref = run(False); g8 = run(True)
bad = 0
for k in ref:
    d = (ref[k].float() - g8[k].float()).abs().max().item()
    eq = torch.equal(ref[k], g8[k])
    print(f"{k:4s} equal={eq} maxdiff={d:.3e}")
    bad += not eq
print("ALL BIT-EXACT" if bad == 0 else f"{bad} MISMATCH")
