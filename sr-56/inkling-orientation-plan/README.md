# Cache the parameter orientations for Inkling MuonH

Preregistered #b2afbe9. Builds on the owner Inkling2Mini/MuonH trainer; fixture from sr-56/inkling-grad-clear@8be8868c. Related sr-56/inkling-group-writeback changes the destination copies, which are *unchanged* here. Hypothesis: moving the construction of Python parameter lists, shape comparisons and transposed parameter views outside every update saves time without caching stale parameter values.

The plan is created after group construction. Each group stores the unchanged indices, parameter references, transpose flags and detached storage-sharing views in their original order. Each update still stacks fresh parameter and update values, runs clipping, Newton–Schulz and norm preservation exactly as before and uses the original copy loop. Nothing added to serialized optimizer state. Requires fixed parameter objects, shape, device and storage. Rebuild after replacing or rebinding storage (including assigning a new tensor via `.data`); ordinary in-place updates and default `load_state_dict(assign=False)` are supported. Never interchange plans between replicas.

Two single-thread CPU replays of six-layer, width-64 checkpointed Inkling2Mini, two 32-token crops per step from `/data/train`, alternate 2/3 passes, actual MuonH/AdamH/Adam. Eight paired updates per seed. After update 4, both arms restored the saved state from update 2 **in place**, after first confirming parameters had changed; updates 5–8 use the restored state. Compared hidden tensors, CE, returned optimizer norm stats, model and full serialized optimizer state after every update. No distributed reduction, compile, GPU or dev scoring. Raw paired seconds/CE in seed JSONs.

| Seed | Parameter-side stack ratio | Median paired stack saving | Whole update ratio | Whole update wins |
|---|---:|---:|---:|---:|
|56|1.513×|89.8 µs|1.116×|7/8|
|57|1.575×|111.5 µs|0.988×|2/8|

Median paired parent/candidate ratios. Stack benchmark includes materializing the parameter stacks in both arms, not update stacks or matrix math; 32 alternating pairs after two warmup pairs. Whole update includes model forward, CE, backward, optimizer and clearing, not generating train crops, saving/restoring or comparisons. **Keep parent:** isolated savings repeated, whole-update direction did not. No measured H100 training speed or ranked BPB change. Frozen fasttag unchanged.

To reproduce: copy owner train.py into a fresh directory, apply `git -C "$alt" apply /absolute/path/to/trainer.patch`. From outside it, run `NANOTB_ROOT=/task OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -IB /path/to/check.py /opt/start/arch/inkling_2_mini "$alt/train.py" --seed 56` and repeat with 57. The script loads the importable orientation helper from its own directory, checks both trainer hashes and model hash, unwraps the no-grad decorator to verify the actual call-site. For integrating the patch copy orientation.py beside train.py.
