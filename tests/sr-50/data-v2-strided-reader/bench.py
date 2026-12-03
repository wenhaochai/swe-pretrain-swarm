"""Benchmark single-rank strided gzip line-selection strategies in extra_stream.py with exact byte-line parity."""
import gzip
import hashlib
import io
import json
import os
import sys
import tempfile
import time
import zlib
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import pyarrow as pa

sha = lambda b: hashlib.sha256(b).hexdigest()


def native_pa_buffered(path: str, target_rem: int, mod: int, k: int):
    if mod <= 0 or not (0 <= target_rem < mod) or k <= 0:
        return []
    out = []
    line_idx = 0
    with pa.input_stream(path, compression="gzip") as raw:
        buf = io.BufferedReader(raw, buffer_size=4 * 1024 * 1024)
        for line in buf:
            if (line_idx % mod) == target_rem:
                out.append(line)
                if len(out) >= k:
                    break
            line_idx += 1
    return out


def pa_chunk_find_only(path: str, target_rem: int, mod: int, k: int, chunk_sz: int = 4 << 20):
    if mod <= 0 or not (0 <= target_rem < mod) or k <= 0:
        return []
    out = []
    rem_parts = []
    need_skip = target_rem
    with pa.input_stream(path, compression="gzip") as raw:
        while len(out) < k:
            chunk = raw.read(chunk_sz)
            if not chunk:
                if need_skip == 0 and rem_parts:
                    out.append(b"".join(rem_parts))
                break
            pos = 0
            n_len = len(chunk)
            while pos < n_len and len(out) < k:
                if need_skip == 0:
                    nl = chunk.find(b"\n", pos)
                    if nl < 0:
                        rem_parts.append(chunk[pos:])
                        break
                    if rem_parts:
                        rem_parts.append(chunk[pos : nl + 1])
                        out.append(b"".join(rem_parts))
                        rem_parts.clear()
                    else:
                        out.append(chunk[pos : nl + 1])
                    pos = nl + 1
                    need_skip = mod - 1
                else:
                    nl = chunk.find(b"\n", pos)
                    if nl < 0:
                        break
                    pos = nl + 1
                    need_skip -= 1
    return out


def pa_chunk_count_skip(path: str, target_rem: int, mod: int, k: int, chunk_sz: int = 4 << 20):
    if mod <= 0 or not (0 <= target_rem < mod) or k <= 0:
        return []
    out = []
    rem_parts = []
    need_skip = target_rem
    with pa.input_stream(path, compression="gzip") as raw:
        while len(out) < k:
            chunk = raw.read(chunk_sz)
            if not chunk:
                if need_skip == 0 and rem_parts:
                    out.append(b"".join(rem_parts))
                break
            pos = 0
            n_len = len(chunk)
            while pos < n_len and len(out) < k:
                if need_skip == 0:
                    nl = chunk.find(b"\n", pos)
                    if nl < 0:
                        rem_parts.append(chunk[pos:])
                        break
                    if rem_parts:
                        rem_parts.append(chunk[pos : nl + 1])
                        out.append(b"".join(rem_parts))
                        rem_parts.clear()
                    else:
                        out.append(chunk[pos : nl + 1])
                    pos = nl + 1
                    need_skip = mod - 1
                else:
                    if pos == 0:
                        c_nl = chunk.count(b"\n")
                        if c_nl < need_skip:
                            need_skip -= c_nl
                            break
                    while need_skip > 0:
                        nl = chunk.find(b"\n", pos)
                        if nl < 0:
                            pos = n_len
                            break
                        pos = nl + 1
                        need_skip -= 1
    return out


def stdlib_zlib_chunk(path: str, target_rem: int, mod: int, k: int, in_chunk: int = 1 << 20, out_max: int = 4 << 20):
    if mod <= 0 or not (0 <= target_rem < mod) or k <= 0:
        return []
    out = []
    rem_parts = []
    need_skip = target_rem
    dec_obj = zlib.decompressobj(16 + zlib.MAX_WBITS)
    pending_in = b""
    with open(path, "rb") as f:
        eof = False
        while len(out) < k:
            if not dec_obj.eof and dec_obj.unconsumed_tail:
                buf_in = dec_obj.unconsumed_tail
                chunk = dec_obj.decompress(buf_in, out_max)
            elif dec_obj.eof:
                unused = dec_obj.unused_data
                dec_obj = zlib.decompressobj(16 + zlib.MAX_WBITS)
                buf_in = unused or pending_in or f.read(in_chunk)
                pending_in = b""
                if not buf_in:
                    eof = True
                    chunk = b""
                else:
                    chunk = dec_obj.decompress(buf_in, out_max)
            else:
                buf_in = pending_in or f.read(in_chunk)
                pending_in = b""
                if not buf_in:
                    chunk = dec_obj.flush()
                    eof = True
                else:
                    chunk = dec_obj.decompress(buf_in, out_max)
            if not chunk:
                if eof:
                    if need_skip == 0 and rem_parts:
                        out.append(b"".join(rem_parts))
                    break
                continue
            pos = 0
            n_len = len(chunk)
            while pos < n_len and len(out) < k:
                if need_skip == 0:
                    nl = chunk.find(b"\n", pos)
                    if nl < 0:
                        rem_parts.append(chunk[pos:])
                        break
                    if rem_parts:
                        rem_parts.append(chunk[pos : nl + 1])
                        out.append(b"".join(rem_parts))
                        rem_parts.clear()
                    else:
                        out.append(chunk[pos : nl + 1])
                    pos = nl + 1
                    need_skip = mod - 1
                else:
                    nl = chunk.find(b"\n", pos)
                    if nl < 0:
                        break
                    pos = nl + 1
                    need_skip -= 1
            if eof:
                if len(out) < k and need_skip == 0 and rem_parts:
                    out.append(b"".join(rem_parts))
                break
    return out


ARMS = {
    "native_pa_buffered": native_pa_buffered,
    "pa_chunk_find_only": pa_chunk_find_only,
    "pa_chunk_count_skip": pa_chunk_count_skip,
    "stdlib_zlib_chunk": stdlib_zlib_chunk,
}


def verify_synthetic_fixtures():
    checked = 0
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        gz_path = Path(td) / "fixture.jsonl.gz"
        # Multi-member concatenated gzip with empty lines, >5 MiB giant line spanning chunks, and no trailing newline.
        lines = [
            b'{"i":0}\n',
            b"\n",
            b'{"i":2,"big":"' + (b"x" * ((5 << 20) + 37)) + b'"}\n',
            b'{"i":3}\n',
            b'{"i":4,"mid":"' + (b"y" * 70000) + b'"}\n',
        ]
        part1 = gzip.compress(b"".join(lines[:3]), compresslevel=1)
        part2 = gzip.compress(b"".join(lines[3:]) + b'{"i":5,"unterminated":true}', compresslevel=1)
        gz_path.write_bytes(part1 + part2)
        expected_all = lines + [b'{"i":5,"unterminated":true}']

        for mod in (1, 2, 3, 5, 16):
            for rem in (0, 1, mod - 1, mod):
                exp = [expected_all[i] for i in range(len(expected_all)) if 0 <= rem < mod and (i % mod) == rem]
                for k in (1, 2, 10):
                    exp_k = exp[:k]
                    for name, fn in ARMS.items():
                        got = fn(str(gz_path), rem, mod, k)
                        assert got == exp_k, f"{name} failed synthetic mod={mod} rem={rem} k={k}"
                        checked += 1
    return checked


def main():
    runtime_dir, cache_tok, out_json = map(Path, sys.argv[1:4])
    assert not out_json.exists()
    assert sha((runtime_dir / "train.py").read_bytes()) == "3075ca5e2eafcb6cb1a456118b671c88bbdd9a94b00dd66925ec9d146feead31"
    assert sha((runtime_dir / "extra_stream.py").read_bytes()) == "afb09f76f98c7180cd93f31963a2f42610c2d694675984039b1e492ca67ce6b0"
    assert sha(cache_tok.read_bytes()) == "2aa59302a5ab2fb5a7c16fc770bbbdb09d28efb989302838a7c7d1aad1abf937"

    sys.path.insert(0, str(runtime_dir))
    import extra_stream as es
    import train as tr

    synth_checks = verify_synthetic_fixtures()
    info = es.auto_discover_subsets("/data/train")

    # 1. End-to-end ExtraWindowStream CPU decomposition on 96 kept docs (rank 1, world 8).
    tok = tr.M.CopyTikTok.load(str(cache_tok))
    tag = tr.ToolArgsTokenTagger(tok)
    s = es.ExtraWindowStream("/data/train", tok, tag, rank=1, world=8, seed=31337, discovered_info=info, target_T=32768)
    iters = {k: s._iter_subset_docs(k) for k, _ in info["weights"]}
    sched = [k for k, w in info["weights"] for _ in range(w)]
    t_iter = t_enc = t_tag = 0.0
    try:
        for i in range(96):
            sub = sched[i % len(sched)]
            t0 = time.process_time()
            txt = next(iters[sub])
            t1 = time.process_time()
            ids = s._encode_one(txt)
            t2 = time.process_time()
            L = len(ids)
            if L >= 32768:
                off = L // 3
                _ = s._tag_doc_slice(ids, off, off + 32768)
            else:
                _ = s._tag_doc_slice(ids, 0, L)
            t3 = time.process_time()
            t_iter += t1 - t0
            t_enc += t2 - t1
            t_tag += t3 - t2
    finally:
        for it in iters.values():
            it.close()
    tot_stage = t_iter + t_enc + t_tag
    decomposition = {
        "n_kept_docs": 96,
        "cpu_s": {"reader_iter": round(t_iter, 6), "encode": round(t_enc, 6), "tag_slice": round(t_tag, 6), "total": round(tot_stage, 6)},
        "share_pct": {
            "reader_iter": round(100.0 * t_iter / tot_stage, 2),
            "encode": round(100.0 * t_enc / tot_stage, 2),
            "tag_slice": round(100.0 * t_tag / tot_stage, 2),
        },
    }

    # 2. Exact byte-line parity + balanced forward/reverse multi-subset benchmark across all 4 auto subsets.
    panel_specs = []
    panel_digests = {}
    total_selected_bytes = 0
    total_decompressed_lines = 0
    total_decompressed_bytes = 0
    for idx, (sub, _) in enumerate(sorted(info["weights"])):
        p = info["paths"][sub]
        mod = 8 * (2 if sub in info["lang_sorted"] else 1)
        rem = (1 + idx) % mod
        k_sel = 16
        # Measure exact underlying raw lines traversed for k_sel selections.
        raw_all = native_pa_buffered(p, 0, 1, (k_sel - 1) * mod + rem + 1)
        total_decompressed_lines += len(raw_all)
        total_decompressed_bytes += sum(len(x) for x in raw_all)

        ref_lines = native_pa_buffered(p, rem, mod, k_sel)
        assert len(ref_lines) == k_sel
        digest = sha(b"".join(hashlib.sha256(x).digest() for x in ref_lines))
        panel_digests[sub] = digest
        total_selected_bytes += sum(len(x) for x in ref_lines)
        for name, fn in ARMS.items():
            got = fn(p, rem, mod, k_sel)
            assert got == ref_lines, f"real-data parity mismatch on {sub} in {name}"
        panel_specs.append((sub, p, rem, mod, k_sel))

    # Warm once on 4 lines per subset.
    for fn in ARMS.values():
        for _, p, rem, mod, _ in panel_specs:
            fn(p, rem, mod, 4)

    arm_names = list(ARMS.keys())
    orders = [
        arm_names,
        arm_names[::-1],
        arm_names,
        arm_names[::-1],
    ]
    runs = []
    for blk, order in enumerate(orders):
        specs = panel_specs[::-1] if blk >= 2 else panel_specs
        for name in order:
            fn = ARMS[name]
            c0 = time.process_time()
            w0 = time.monotonic()
            n_sel = 0
            for _, p, rem, mod, k_sel in specs:
                n_sel += len(fn(p, rem, mod, k_sel))
            runs.append({
                "block": blk,
                "reverse_subsets": blk >= 2,
                "arm": name,
                "cpu_s": time.process_time() - c0,
                "wall_s": time.monotonic() - w0,
                "selected_lines": n_sel,
            })

    summary = {}
    base_cpu = float(np.mean([r["cpu_s"] for r in runs if r["arm"] == "native_pa_buffered"]))
    for name in arm_names:
        vals = [r for r in runs if r["arm"] == name]
        m_cpu = float(np.mean([v["cpu_s"] for v in vals]))
        m_wall = float(np.mean([v["wall_s"] for v in vals]))
        summary[name] = {
            "mean_cpu_s": round(m_cpu, 6),
            "mean_wall_s": round(m_wall, 6),
            "rel_cpu_pct_vs_native": round(100.0 * (m_cpu - base_cpu) / base_cpu, 2),
            "cpus": [round(v["cpu_s"], 6) for v in vals],
            "walls": [round(v["wall_s"], 6) for v in vals],
        }

    result = {
        "synthetic_checks": synth_checks,
        "panel_subsets": [s[0] for s in panel_specs],
        "panel_digests": panel_digests,
        "panel_selected_lines": sum(s[4] for s in panel_specs),
        "panel_selected_bytes": total_selected_bytes,
        "panel_decompressed_lines": total_decompressed_lines,
        "panel_decompressed_bytes": total_decompressed_bytes,
        "mean_decompressed_line_bytes": round(total_decompressed_bytes / max(1, total_decompressed_lines), 1),
        "feeder_cpu_decomposition": decomposition,
        "reader_summary": summary,
        "reader_runs": runs,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps({
        "synthetic_checks": synth_checks,
        "mean_decompressed_line_bytes": result["mean_decompressed_line_bytes"],
        "feeder_cpu_decomposition": decomposition,
        "reader_summary": summary,
    }, indent=2))


if __name__ == "__main__":
    main()
