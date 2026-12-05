"""Rule 12(e) verification: exact state_dict keys & tensor shapes across all 4 ladder shapes vs /opt/start/mainline/v1_130m."""
from __future__ import annotations

import importlib.util
import sys


def load_mod(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


SHAPES = {
    "130m": dict(layers=12, hidden=512, inter=576, heads=8, kv_heads=2, head_dim=64, act_ckpt=0),
    "300m": dict(layers=12, hidden=768, inter=2688, heads=12, kv_heads=4, head_dim=64, act_ckpt=0),
    "520m": dict(layers=24, hidden=1024, inter=3328, heads=16, kv_heads=4, head_dim=64, act_ckpt=0),
    "1_2b": dict(layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128, act_ckpt=1),
}


def make_cfg(m, sp: dict) -> dict:
    L = int(sp["layers"])
    return dict(
        m.CONFIG,
        vocab=32768,
        bos_id=128000,
        eos_id=128001,
        eot_id=128009,
        layers=L,
        hidden=sp["hidden"],
        inter=sp["inter"],
        heads=sp["heads"],
        kv_heads=sp["kv_heads"],
        head_dim=sp["head_dim"],
        qk_l2_clip_threshold=16.0,
        seq_len=32768,
        sliding_window_size=1024,
        d_rel=16,
        rel_extent=1024,
        sconv_kernel_size=4,
        loop_start=3,
        loop_end=L,
        loop_num_passes=1,
        n_layers_per_attn_res_block=3,
        checkpoint_loop=bool(sp["act_ckpt"]),
        full_attn_every=6,
        full_attn_offset=3,
        use_split_band=True,
        use_smear=True,
        indep_head=True,
        sublayer_scale=True,
        attn_out_scale_init=2.0,
        mlp_out_scale_init=0.5,
        emb_drop=0.0,
    )


sys.path.insert(0, "/opt/start/mainline/v1_130m")
m_ref = load_mod("ref_model", "/opt/start/mainline/v1_130m/model.py")
ref_sds = {}
for k, sp in SHAPES.items():
    sd = m_ref.Inkling2Mini(make_cfg(m_ref, sp)).state_dict()
    ref_sds[k] = {kk: (tuple(vv.shape), vv.dtype) for kk, vv in sd.items()}

target_dirs = sys.argv[1:] or [
    "/workspace/a3_v3_prod",
    "/workspace/a3_partabc_v3_smoke",
    "/workspace/a3_partabc_v3_200",
    "/workspace/a3_v2_prod",
]
for sub_dir in target_dirs:
    for mod_k in list(sys.modules):
        if mod_k.startswith(("inkling_", "sr20_", "sr46_", "sr53_", "sr72_", "lexical", "cuda_kernels")):
            sys.modules.pop(mod_k, None)
    sys.path[0] = sub_dir
    m_cand = load_mod("cand_model", f"{sub_dir}/model.py")
    for k, sp in SHAPES.items():
        sd = m_cand.Inkling2Mini(make_cfg(m_cand, sp)).state_dict()
        cand_meta = {kk: (tuple(vv.shape), vv.dtype) for kk, vv in sd.items()}
        assert cand_meta == ref_sds[k], f"Mismatch in {sub_dir} {k}"
    print(f"RULE_12E_CKPT_KEYS_OK {sub_dir}: " + ", ".join(f"{k}={len(ref_sds[k])}" for k in SHAPES))
