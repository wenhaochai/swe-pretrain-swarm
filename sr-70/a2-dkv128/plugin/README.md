# A2 Part B plug-in for sr-53's shared harness (origin/sr-53/a2-dq128-2cta@b1885d908)

- `sr70_attn_dkv128.py`: `_bwd_dkv_kernel_s70` (STG / PIPE version; STG=2, PIPE=0 == the kernel of jobs 15 / 16).
- `sr70_a2_dkv.py`: `IAF.register_a2_candidate("dkv", "s70_n4m32", ...)` (wrapper named `_dkv_s70_n4m32`, DR != 16 raises
  -> `_gl_check` skips it).
- Merge = sr-53 harness + these two files + one line in train.py after `import inkling_static_sconv`:
  `import sr70_a2_dkv  # noqa: F401`. Local package: /workspace/a2/pkg7. Checked: the import registers
  `[('s70_n4m32', '_dkv_s70_n4m32')]`.
