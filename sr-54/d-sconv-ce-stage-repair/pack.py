#!/usr/bin/env python3
"""Deterministic submission archive builder & non-extracting verifier for `sr-54/d-inkling-sconv-ce-h100`."""
import argparse
import gzip
import hashlib
import io
import json
import os
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
JOB_DIR = os.path.join(HERE, "job")

FILES = (
    "bench_h100.py",
    "budget.json",
    "inkling_attn_fused.py",
    "inkling_attnres.py",
    "inkling_ckpt.py",
    "inkling_inplace_ce.py",
    "inkling_sconv.py",
    "inkling_static_sconv.py",
    "model.py",
    "nanotb_common.py",
    "train.py",
)


def build_archive(out_path: str) -> tuple[int, str]:
    actual = tuple(sorted(f for f in os.listdir(JOB_DIR) if not f.startswith(".") and f != "__pycache__"))
    assert actual == FILES, f"Unexpected job/ files: {actual} != {FILES}"

    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=9, mtime=0) as gz:
        with tarfile.open(mode="w", fileobj=gz, format=tarfile.PAX_FORMAT) as tf:
            for name in FILES:
                src = os.path.join(JOB_DIR, name)
                with open(src, "rb") as f:
                    data = f.read()
                ti = tarfile.TarInfo(name=name)
                ti.size = len(data)
                ti.mtime = 0
                ti.mode = 0o644
                ti.uid = 0
                ti.gid = 0
                ti.uname = ""
                ti.gname = ""
                tf.addfile(ti, io.BytesIO(data))

    raw = buf.getvalue()
    assert len(raw) <= 64 * 1024 * 1024, f"Archive exceeds 64 MiB cap: {len(raw)}"

    # Non-extracting verification
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        names = tuple(m.name for m in tf.getmembers())
        assert names == FILES, f"Archive members mismatch: {names}"
        btxt = tf.extractfile("budget.json").read().decode("utf-8")
        bobj = json.loads(btxt)
        assert bobj == {"test_time_adaptation": False}, f"Unexpected budget.json: {bobj}"
        for m in tf.getmembers():
            txt = tf.extractfile(m).read().decode("utf-8")
            assert "/data/dev" not in txt, f"Forbidden dev path substring in {m.name}"

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(raw)
    sha = hashlib.sha256(raw).hexdigest()
    return len(raw), sha


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/sr54_d_inkling_sconv_ce_h100.tar.gz")
    args = ap.parse_args()
    size_b, sha = build_archive(args.out)
    print(json.dumps({"archive": args.out, "bytes": size_b, "sha256": sha, "files": list(FILES)}))


if __name__ == "__main__":
    main()
