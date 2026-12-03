"""Materialize an offline v2 diagnostic from the sibling stock control into a NEW directory."""
import argparse
import ast
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
STOCK = HERE.parent / 'kernel-v2-control/job'


def build(dst):
    text = (STOCK/'train.py').read_text()
    def sub(a,b):
        nonlocal text
        if text.count(a) != 1:
            raise ValueError(f'non-unique or missing trainer insertion: {a!r}')
        text = text.replace(a,b)
    anchor = '            base_scale = (512.0 / m_hidden) ** 0.5 * m_lr_mult'
    sub(anchor, '''            import arms as cut_arms, gate as cut_gate, score_gate, time_update, cycle_stats
            from route_probe import verify_route
            import setup_clock
            cut_gate_start = setup_clock.start(device)
            arms = cut_arms.make_arms(M)
            cut_rows = []
            cut_region = cut_gate.check(arms['A'], arms['B'], device)
            cut_logits = score_gate.check_logits(M, model, ctok, [arms['A'], arms['B']], device)
            gate_seconds = setup_clock.finish(cut_gate_start, device)
            probe_arm = None
''' + anchor)
    anchor = '            init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}'
    sub(anchor, '            warm_start = setup_clock.start(device)\n' + anchor)
    anchor = '            cur_stage_idx = 0'
    sub(anchor, '''            warm_seconds = setup_clock.finish(warm_start, device)
            setup_sections = dict(gate_seconds=gate_seconds, warmup_and_restore_seconds=warm_seconds)
            if rank == 0:
                print('[cut_setup_sections] ' + json.dumps(setup_sections), flush=True)
''' + anchor)
    sub('                h = model.hidden(ids, cu, mx)', '''                if probe_arm is None:
                    h = model.hidden(ids, cu, mx)
                else:
                    with verify_route(M, probe_arm, len(model.layers)):
                        h = model.hidden(ids, cu, mx)''')
    anchor = '                    run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf)'
    sub(anchor, '''                    try:
                        for probe_arm in arms.values():
                            M._MLP_POST_NORMED = probe_arm
                            run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf)
                    finally:
                        M._MLP_POST_NORMED = arms['A']
                        probe_arm = None''')
    sub('                loss, st = run_step(\n                    batch_cur,', '''                arm_name_cut = cycle_stats.ORDER[(stage_steps - 1) % 8]
                (loss, st), cut_stats = time_update.measure(M, arms[arm_name_cut], device, lambda: run_step(
                    batch_cur,''')
    sub('step_idx=step, fball_radius_scale=fball_s_cur,\n                )', '''step_idx=step, fball_radius_scale=fball_s_cur,
                ))
                cut_rows.append((cur_stage_idx+1, cur_T, cur_B, stage_steps, arm_name_cut, *cut_stats))''')
    anchor = '            mean_step_s = t_train_done / max(1, step)'
    sub(anchor, '''            if rank == 0:
                timings = cycle_stats.summarize(cut_rows)
                print('[cut_pair] ' + json.dumps(timings), flush=True)
                with open(os.path.join(args.out, f'cut_pair_{m_idx}.json'), 'w') as f:
                    json.dump(dict(region=cut_region, logits=cut_logits, ckpt=mcfg['checkpoint_loop'],
                                   split_ckpt=args.split_checkpoint_loop, setup_sections=setup_sections, timings=timings, rows=cut_rows), f)
''' + anchor)
    ast.parse(text)
    dst.mkdir(exist_ok=False)
    for src in STOCK.iterdir():
        if src.suffix in ('.py','.json') and src.name != 'train.py':
            shutil.copyfile(src, dst/src.name)
    (dst/'train.py').write_text(text)
    for name in ('arms','gate','score_gate','route_probe','score_fixture','time_update','cycle_stats','setup_clock'):
        shutil.copyfile(HERE/f'{name}.py', dst/f'{name}.py')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    build(parser.parse_args().destination)
