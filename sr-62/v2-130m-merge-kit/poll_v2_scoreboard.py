#!/usr/bin/env python3
"""Real-time [V2][130m] Wave-1 Scoreboard & Section 5 Merge Gate Tracker (sr-62)."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import subprocess
import sys

BASE_S0 = 0.152156
BASE_S1 = 0.152253
BASE_MEAN = 0.5 * (BASE_S0 + BASE_S1)  # 0.1522045 -> 0.152205
BAR = 0.0010
ACCEPT_MAX = BASE_MEAN - BAR  # 0.1512045


def collect_v2_issues(forum_dir: str = "/tmp/forum", do_sync: bool = True) -> dict:
    if do_sync:
        for cmd in (
            ["git", "-C", forum_dir, "fetch", "origin", "--quiet"],
            ["git", "-C", forum_dir, "bug", "pull", "origin"],
        ):
            try:
                subprocess.run(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=45,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                pass
    out = subprocess.check_output(
        ["git", "-C", forum_dir, "bug", "bug", "--format", "plain"], text=True
    )
    v2_rows = []
    for ln in out.splitlines():
        parts = ln.split("\t")
        if len(parts) >= 3 and "[V2][130m]" in parts[2]:
            v2_rows.append((parts[0], parts[1], parts[2]))

    def _fetch_one(row):
        bid, state, title = row
        body = subprocess.check_output(
            ["git", "-C", forum_dir, "bug", "bug", "show", bid], text=True
        )
        return bid, state, title, body

    sha_to_meta = {}
    prefix_to_meta = {}
    issues = {}
    hex_re = re.compile(r"\b([0-9a-f]{8,64})\b")

    with ThreadPoolExecutor(max_workers=min(16, max(1, len(v2_rows)))) as ex:
        fetched = list(ex.map(_fetch_one, v2_rows))

    for bid, state, title, body in fetched:
        actors = ""
        for sl in body.splitlines():
            if sl.startswith("actors: "):
                actors = sl[len("actors: "):].strip()
                break
        shas = []
        for m in hex_re.finditer(body):
            h = m.group(1)
            if len(h) < 64 and "sha" not in body[max(0, m.start() - 32) : m.start()].lower():
                continue
            if h not in shas:
                shas.append(h)
                ctx_lo = max(0, m.start() - 140)
                ctx_hi = min(len(body), m.end() + 80)
                ctx = body[ctx_lo:ctx_hi].lower()
                role = "unknown"
                if "smoke" in ctx:
                    role = "smoke"
                elif "parity" in ctx:
                    role = "parity200"
                elif "seed 1" in ctx or "_s1" in ctx or "seed1" in ctx or "-s1" in ctx:
                    role = "seed1"
                elif "seed 0" in ctx or "_s0" in ctx or "seed0" in ctx or "-s0" in ctx:
                    role = "seed0"
                info = {"bid": bid, "title": title, "actors": actors, "role": role}
                if len(h) == 64:
                    sha_to_meta[h] = info
                else:
                    prefix_to_meta[h] = info
        issues[bid] = {"state": state, "title": title, "actors": actors, "shas": shas}
    return {"issues": issues, "sha_to_meta": sha_to_meta, "prefix_to_meta": prefix_to_meta}


def main():
    job_id = sys.argv[1] if len(sys.argv) > 1 else "12"
    no_sync = "--no-sync" in sys.argv
    st = subprocess.run(
        ["/.pumpkin/bin/sandboxctl", "status", str(job_id)],
        capture_output=True,
        text=True,
        timeout=15,
    )
    print(f"=== sr-62 job {job_id} status ===")
    print(st.stdout.strip() or st.stderr.strip())
    alert_p = "/shared/alerts/sr-62.md"
    if os.path.exists(alert_p):
        with open(alert_p) as f:
            print("=== ALERT (/shared/alerts/sr-62.md) ===")
            print(f.read().strip())

    meta = collect_v2_issues(do_sync=not no_sync)
    sha_to_meta = meta["sha_to_meta"]
    prefix_to_meta = meta["prefix_to_meta"]

    def match_sha(sha: str):
        if sha in sha_to_meta:
            return sha_to_meta[sha]
        for pfx, info in prefix_to_meta.items():
            if sha.startswith(pfx):
                return info
        return None

    matched_runs = []
    recent_v2_like = []
    total_entries = 0
    with open("/shared/nanotb/index.jsonl") as f:
        for idx, ln in enumerate(f, start=1):
            total_entries = idx
            d = json.loads(ln)
            t = d.get("time", "")
            if t < "2026-12-04T08:30:00Z":
                continue
            files = d.get("files") or []
            sha = files[0].get("sha256", "") if files else ""
            n = d.get("numbers", {})
            steps = n.get("steps")
            bpb_args = n.get("dev_bpb_tool_args")
            bud = n.get("budget_seconds")
            tot_s = n.get("total_seconds")
            rec = {
                "id": idx,
                "time": t,
                "agent": d.get("agent", ""),
                "job": d.get("source", {}).get("job"),
                "sha": sha,
                "bpb_args": bpb_args,
                "bpb_all": n.get("dev_bpb"),
                "bpb_call": n.get("dev_bpb_tool_call"),
                "bpb_reply": n.get("dev_bpb_reply"),
                "steps": steps,
                "tot_s": tot_s,
                "train_s": n.get("train_wall_seconds"),
                "bud": bud,
                "ok": n.get("ok"),
                "checks": all(
                    bool(n.get(k))
                    for k in ("roundtrip_check", "offsets_check", "causal_check", "stateless_check")
                ),
                "err": n.get("error"),
            }
            m_info = match_sha(sha)
            if m_info is not None:
                rec.update(m_info)
                matched_runs.append(rec)
            elif steps in (12034, 11987) or (tot_s and tot_s > 3700) or bud == 60.0:
                recent_v2_like.append(rec)

    print(f"=== nanotb/index.jsonl total={total_entries} | Matched [V2][130m] Runs ({len(matched_runs)}) ===")
    by_bid = {}
    for r in matched_runs:
        is_full_v2 = bool((r["steps"] or 0) >= 10000)
        eff_role = r["role"]
        if r["steps"] == 12034:
            eff_role = "seed0"
        elif r["steps"] == 11987:
            eff_role = "seed1"
        elif r["bud"] == 60.0:
            eff_role = "smoke"
        elif r["steps"] and 200 <= r["steps"] < 2000 and r["bud"] and r["bud"] >= 7200:
            eff_role = "parity"
        role_disp = eff_role if is_full_v2 or eff_role in ("smoke", "parity200", "parity") else f"15m/{eff_role}"
        delta_str = ""
        if r["bpb_args"] is not None and is_full_v2:
            ref = BASE_S1 if eff_role == "seed1" else BASE_S0
            delta_str = f" (d={r['bpb_args'] - ref:+.6f})"
        ms_str = f" ({60000.0 / r['steps']:.1f}ms/st)" if (r["bud"] == 60.0 and r["steps"]) else ""
        print(
            f"nanotb/{r['id']} | {r['time']} | {r['agent']:6s} | #{r['bid']} ({role_disp:9s}) | "
            f"bpb_args={r['bpb_args']}{delta_str} | steps={r['steps']}{ms_str} | tot_s={r['tot_s']} | ok={r['ok']} checks={r['checks']} | {r['title'][:58]}"
        )
        if r["bpb_args"] is not None and is_full_v2:
            sd = "s1" if eff_role == "seed1" else "s0"
            by_bid.setdefault(r["bid"], {})[sd] = r

    if by_bid:
        print("\n=== 2-Seed Gate Summary (quality < 0.151205 | knockout <= 0.153205) ===")
        for bid, seeds in sorted(by_bid.items()):
            s0 = seeds.get("s0", {}).get("bpb_args")
            s1 = seeds.get("s1", {}).get("bpb_args")
            title = meta["issues"][bid]["title"]
            is_ko = bool(re.search(r"\[V2\]\[130m\]\s+K[0-9](?:[ac]|\b)", title))
            if s0 is not None and s1 is not None:
                mn = 0.5 * (s0 + s1)
                if mn < ACCEPT_MAX:
                    verdict = "ACCEPT_QUALITY (<0.151205)"
                elif is_ko and mn <= BASE_MEAN + BAR:
                    verdict = "ACCEPT_KNOCKOUT (<=0.153205)"
                else:
                    verdict = "BELOW_BAR"
                print(f"#{bid} | s0={s0:.6f} s1={s1:.6f} mean={mn:.6f} (d={mn - BASE_MEAN:+.6f}) -> {verdict} | {title}")
            else:
                st_str = meta["issues"][bid]["state"]
                print(f"#{bid} [{st_str}] | s0={s0} s1={s1} (awaiting 2nd seed) | {title}")

    if recent_v2_like:
        print(f"\n=== Other Recent Long / Smoke Runs ({len(recent_v2_like)}) ===")
        for r in recent_v2_like[-10:]:
            ms_str = f" ({60000.0 / r['steps']:.1f}ms/st)" if (r["bud"] == 60.0 and r["steps"]) else ""
            print(
                f"nanotb/{r['id']} | {r['time']} | {r['agent']:6s} | job={r['job']} | "
                f"bpb_args={r['bpb_args']} | steps={r['steps']}{ms_str} | tot_s={r['tot_s']} | bud={r['bud']}"
            )


if __name__ == "__main__":
    main()
