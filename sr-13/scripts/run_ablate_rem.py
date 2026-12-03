import sys
sys.path.insert(0, "/workspace")
import pickle, time, torch
import ablate_exp11_data_v1 as AB

torch.set_num_threads(2)
with open("/tmp/sr13_ablate_tok_v1.pkl", "rb") as f:
    pkg = pickle.load(f)
ctok_ref, tag_ref, tr_ref, ev_ref, ex_ref_a, ex_ref_all = pkg["ref"]
ctok_camel, tag_camel, tr_camel, ev_camel, ex_camel_all = pkg["camel"]

base_tot, base_syn, base_cpy = 2.10113, 1.40375, 2.72459
arms = [
    ("A2_res0_synth",    dict(tr=tr_ref, ev=ev_ref, ex=ex_ref_a, ctok=ctok_ref, tag=tag_ref, win_mode="blind",   syn_pps=False, res0_synth_down=True,  use_extra_norm=False, nonskip_cursor=False, late_res1_clean=True)),
    ("A3_tok_tc45_cml",  dict(tr=tr_camel, ev=ev_camel, ex=ex_camel_all[:len(ex_ref_a)], ctok=ctok_camel, tag=tag_camel, win_mode="blind", syn_pps=False, res0_synth_down=False, use_extra_norm=False, nonskip_cursor=False, late_res1_clean=False)),
    ("A4_extra_norm",    dict(tr=tr_ref, ev=ev_ref, ex=ex_ref_all, ctok=ctok_ref, tag=tag_ref, win_mode="blind", syn_pps=False, res0_synth_down=False, use_extra_norm=True,  nonskip_cursor=True,  late_res1_clean=False)),
    ("A5_stack_ref_tok", dict(tr=tr_ref, ev=ev_ref, ex=ex_ref_all, ctok=ctok_ref, tag=tag_ref, win_mode="syn_qmc", syn_pps=True, res0_synth_down=True,  use_extra_norm=True,  nonskip_cursor=True,  late_res1_clean=True)),
    ("A6_stack_all",     dict(tr=tr_camel, ev=ev_camel, ex=ex_camel_all, ctok=ctok_camel, tag=tag_camel, win_mode="syn_qmc", syn_pps=True, res0_synth_down=True, use_extra_norm=True, nonskip_cursor=True, late_res1_clean=True)),
]

for name, kw in arms:
    t_a = time.perf_counter()
    vals = []
    for sd in (101, 202):
        vals.append(AB.run_arm(
            name, kw["tr"], kw["ev"], kw["ex"], kw["ctok"], kw["tag"],
            seed=sd, win_mode=kw["win_mode"], syn_pps=kw["syn_pps"],
            res0_synth_down=kw["res0_synth_down"], use_extra_norm=kw["use_extra_norm"],
            nonskip_cursor=kw["nonskip_cursor"], late_res1_clean=kw["late_res1_clean"],
        ))
    m_tot = sum(x[0] for x in vals) / 2.0
    m_syn = sum(x[1] for x in vals) / 2.0
    m_cpy = sum(x[2] for x in vals) / 2.0
    print(
        f"[{name:16s}] s101={vals[0][0]:.5f} s202={vals[1][0]:.5f} | mean={m_tot:.5f} ({m_tot-base_tot:+.5f}) "
        f"| syn={m_syn:.5f} ({m_syn-base_syn:+.5f}) cpy={m_cpy:.5f} ({m_cpy-base_cpy:+.5f}) [{time.perf_counter()-t_a:.1f}s]",
        flush=True,
    )
