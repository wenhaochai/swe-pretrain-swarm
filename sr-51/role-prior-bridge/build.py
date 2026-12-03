"""Materialize into an empty scratch directory; never touch the official pair."""
from pathlib import Path
import hashlib,shutil,sys
here=Path(__file__).resolve().parent
src=here.parent/'inkling2-unloop24-args8-60m'/'recipe'
def build(out):
    p=src/'train.py';assert hashlib.sha256(p.read_bytes()).hexdigest()=='a45341b38c702866e5618dd4e59d700274c4e9816ec581a32cd26f407c2b0664';code=p.read_text();out.mkdir(exist_ok=False)
    for f in src.glob('*'):
        if f.is_file() and f!=p:shutil.copyfile(f,out/f.name)
    shutil.copyfile(here/'role_prior.py',out/'role_prior.py')
    a='        args_stats_out = [';b='''        from role_prior import packed_counts, project
        T_probe = stages[0][0]
        role_counts = packed_counts(epoch_cache[(T_probe, 0)][0], T_probe, toks, cats_mmap,
            ctok.bos_id, ctok.eos_id, ctok.vocab_size, args.seed, device, rank, world,
            assemble_and_tag_bin_fast, build_dense_targets)
''';assert code.count(a)==1;code=code.replace(a,b+a)
    a='            w_tot = w_lut_cur.index_select';b='''            ce_ws.bias = project(role_counts, w_lut_cur, conj_cat_lut, phi_lut_gpu,
                                 beta_conj_cur, model.marginal_bias)
''';assert code.count(a)==1;code=code.replace(a,b+a);compile(code,'train.py','exec');(out/'train.py').write_text(code)
if __name__=='__main__':build(Path(sys.argv[1]))
