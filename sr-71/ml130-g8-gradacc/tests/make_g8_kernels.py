"""Apply sr-71 G7 (in-kernel autograd accumulation) to sr-53's G5 inkling_attnres_v2.py."""
import re, sys

src = open(sys.argv[1]).read()
out_path = sys.argv[2]

HELPERS = '''
    # sr-71 G7: fold autograd's gradient accumulation into the AttnRes backward. Each helper repeats exactly the
    # rounding of the eager path: the term is rounded to the buffer dtype, then added in fp32 and rounded once.
    @triton.jit
    def _g7_st(ptr, off, v, mask, ACC: tl.constexpr):
        if ACC:
            v = tl.load(ptr + off, mask=mask, other=0.0).to(tl.float32) + v.to(ptr.dtype.element_ty).to(tl.float32)
        tl.store(ptr + off, v, mask=mask)

    @triton.jit
    def _g7_st_dp(DP_ptr, DPG_ptr, off, v, mask, ACC: tl.constexpr):
        if ACC:
            v = tl.load(DPG_ptr + off, mask=mask, other=0.0).to(tl.float32) + v.to(DP_ptr.dtype.element_ty).to(tl.float32)
        tl.store(DP_ptr + off, v, mask=mask)

    @triton.jit
    def _g7_ld_dy(DY_ptr, DYG_ptr, off, mask, ACC: tl.constexpr):
        dy = tl.load(DY_ptr + off, mask=mask, other=0.0).to(tl.float32)
        if ACC:
            g = tl.load(DYG_ptr + off, mask=mask, other=0.0).to(tl.float32)
            dy = (dy + g).to(DY_ptr.dtype.element_ty).to(tl.float32)
        return dy

'''
SIG_ADD = "        DPG_ptr, DYG_ptr, ACC_DB: tl.constexpr, ACC_DP: tl.constexpr, ACC_DY: tl.constexpr,\n"


def patch_kernel(src, name, dy_var, dy_ptr, dy_stride, n_copies, nb_max):
    start = src.index(f"    def {name}(")
    deco = src.rindex("    @triton.jit", 0, start)
    end = src.index("    @triton.jit", start)
    body = src[deco:end]
    sig_end = body.index("    ):\n")
    body = body[:sig_end] + SIG_ADD + body[sig_end:]
    body, n_db = re.subn(r"tl\.store\((DB\d+_ptr) \+ db_off, (.*), mask=mask_d\)$",
                         r"_g7_st(\1, db_off, \2, mask_d, ACC_DB)", body, flags=re.M)
    body, n_dp = re.subn(r"tl\.store\(DP_ptr \+ row \* stride_dpn \+ offs_d, (.*), mask=mask_d\)$",
                         r"_g7_st_dp(DP_ptr, DPG_ptr, row * stride_dpn + offs_d, \1, mask_d, ACC_DP)", body, flags=re.M)
    pat = (rf"{dy_var} = tl\.load\({dy_ptr} \+ row \* {dy_stride} \+ offs_d, mask=mask_d, other=0\.0\)\.to\(tl\.float32\)")
    body, n_dy = re.subn(pat, f"{dy_var} = _g7_ld_dy({dy_ptr}, DYG_ptr, row * {dy_stride} + offs_d, mask_d, ACC_DY)", body)
    assert (n_db, n_dp, n_dy) == (n_copies * nb_max, n_copies, n_copies), (name, n_db, n_dp, n_dy)
    return src[:deco] + body + src[end:]


nb_max = int(re.search(r"^MAX_FUSED_BLOCKS = (\d+)", src, re.M).group(1))
src = patch_kernel(src, "_ar1_bwd_kernel", "dy", "DY_ptr", "stride_dyn", 3, nb_max)
src = patch_kernel(src, "_ar3_bwd_kernel", "dy0", "DY0_ptr", "stride_dy0n", 2, nb_max)
i = src.index("    @triton.jit\n    def _ar1_bwd_kernel(")
src = src[:i] + HELPERS.lstrip("\n") + src[i:]

open(out_path, "w").write(src)
print("kernels patched")
