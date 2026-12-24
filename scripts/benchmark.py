#!/usr/bin/env python3
"""Benchmark runner for placer3d across ICCAD 2022 Problem B testcases and
committed synthetic benchmarks.

Supports:
  - Official evaluator validation (Problem B_evaluator_0719) when present
  - Internal legality/HPWL validation via --metrics-json for synthetic/fresh clones
  - Machine-readable JSON & CSV export with full reproducibility metadata
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time

# Tuple: (name, tc_path, final_rank1, final_rank3, beta_rank1, liao2023_wl)
CONTEST_TESTCASES = [
    ("case1",        "testcase/public/Problem B_case1_0506.txt",   97,        106,       100,       None),
    ("case2",        "testcase/public/Problem B_case2_0516.txt",   1960913,   2062029,   2189151,   1944656),
    ("case2_hidden", "testcase/hidden/Problem B_case2_hidden.txt", 2555461,   2644791,   2958953,   2462553),
    ("case3",        "testcase/public/Problem B_case3_0516.txt",   30247740,  30969011,  36191154,  30062713),
    ("case3_hidden", "testcase/hidden/Problem B_case3_hidden.txt", 27650329,  28372567,  31911473,  26727327),
    ("case4",        "testcase/public/Problem B_case4_0524.txt",   274026678, 281378079, 328483651, 267400694),
    ("case4_hidden", "testcase/hidden/Problem B_case4_hidden.txt", 301193374, 308359159, 361787452, 289245272),
]

SYNTHETIC_TESTCASES = [
    ("tiny_hetero_8",    "benchmarks/synthetic/tiny_hetero_8.txt",    None, None, None, None),
    ("synth_hetero_200", "benchmarks/synthetic/synth_hetero_200.txt", None, None, None, None),
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, universal_newlines=True).strip()
    except Exception:
        return "unknown"


def get_cpu_model():
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def get_compiler_version():
    try:
        return subprocess.check_output(["g++", "--version"],
                                       stderr=subprocess.DEVNULL, universal_newlines=True).splitlines()[0].strip()
    except Exception:
        return "unknown"


def run_eval(evaluator, tc_path, out_path):
    p = subprocess.run([evaluator, tc_path, out_path],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    txt = p.stdout + "\n" + p.stderr
    m = re.search(r"Total HPWL for this design is\s+(\d+)", txt)
    if m and "Not legal" not in txt and p.returncode == 0:
        return True, int(m.group(1)), txt
    return False, None, txt


def count_terminals(out_path):
    try:
        with open(out_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("NumTerminals "):
                    return int(line.split()[1])
    except Exception:
        pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="./build/placer3d")
    ap.add_argument("--evaluator", default="./Problem B_evaluator_0719")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--mode", default="portfolio")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--time-limit", type=float, default=0.0)
    ap.add_argument("--synthetic", action="store_true", help="Run committed synthetic benchmarks")
    ap.add_argument("--cases", nargs="*", default=None, help="Subset of case names to run")
    ap.add_argument("--extra", nargs="*", default=[], help="Extra flags passed to placer3d")
    ap.add_argument("--json-out", default=None, help="Write machine-readable JSON results")
    ap.add_argument("--csv-out", default=None, help="Write machine-readable CSV results")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    pool = SYNTHETIC_TESTCASES if args.synthetic else CONTEST_TESTCASES
    selected = [t for t in pool if args.cases is None or t[0] in args.cases]

    has_official_eval = os.path.isfile(args.evaluator) and os.access(args.evaluator, os.X_OK)
    meta = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_sha": get_git_sha(),
        "cpu_model": get_cpu_model(),
        "compiler": get_compiler_version(),
        "binary": args.binary,
        "mode": args.mode,
        "threads": args.threads,
        "seed": args.seed,
        "time_limit": args.time_limit,
        "extra": args.extra,
        "synthetic": args.synthetic,
        "official_evaluator_present": has_official_eval,
    }

    print(f"{'Case':<17} {'Status':<8} {'Verify':<8} {'Time(s)':>8} {'Our HPWL':>13} {'HBTs':>7} {'Final #1':>13} {'vs Final#1':>11}")
    print("-" * 92)

    total_ours = 0
    total_f1 = 0
    total_time = 0.0
    all_ok = True
    rows = []

    for name, tc_path, f1, f3, b1, liao_wl in selected:
        if not os.path.isfile(tc_path):
            print(f"{name:<17} {'MISSING':<8} {'-':<8} {'-':>8} {'N/A':>13} {'-':>7} {(f'{f1:13,d}' if f1 else '-'):>13} {'-':>11}")
            all_ok = False
            continue

        out_path = os.path.join(args.out_dir, f"{name}.out")
        fd, metrics_path = tempfile.mkstemp(prefix="placer3d_m_", suffix=".json")
        os.close(fd)

        cmd = [
            args.binary, tc_path, out_path,
            "--threads", str(args.threads),
            "--mode", args.mode,
            "--seed", str(args.seed),
            "--metrics-json", metrics_path,
        ]
        if args.time_limit > 0:
            cmd += ["--time-limit", str(args.time_limit)]
        cmd += args.extra
        if not args.verbose:
            cmd.append("--quiet")

        t0 = time.time()
        if args.verbose:
            p = subprocess.run(cmd)
        else:
            p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        dt = time.time() - t0
        total_time += dt

        internal_metrics = {}
        try:
            with open(metrics_path, "r", encoding="utf-8") as mf:
                internal_metrics = json.load(mf)
        except Exception:
            pass
        finally:
            if os.path.exists(metrics_path):
                os.remove(metrics_path)

        if p.returncode != 0:
            all_ok = False
            print(f"{name:<17} {'CRASH':<8} {'-':<8} {dt:8.2f} {'N/A':>13} {'-':>7} {(f'{f1:13,d}' if f1 else '-'):>13} {'N/A':>11}")
            if not args.verbose and p.stderr:
                print("  STDERR:", p.stderr.strip()[:300])
            rows.append({
                "case": name, "status": "CRASH", "verification": "NONE",
                "runtime_s": round(dt, 4), "hpwl": None, "hbts": None,
                "winner": internal_metrics.get("winner"), "input_sha256": sha256_file(tc_path),
            })
            continue

        verify_src = "INTERNAL"
        legal = bool(internal_metrics.get("legal", False))
        hpwl = internal_metrics.get("hpwl")
        hbts = internal_metrics.get("num_terms")
        if hbts is None:
            hbts = count_terminals(out_path)

        if has_official_eval:
            verify_src = "OFFICIAL"
            legal, off_hpwl, eval_txt = run_eval(args.evaluator, tc_path, out_path)
            if not legal:
                all_ok = False
                print(f"{name:<17} {'ILLEGAL':<8} {verify_src:<8} {dt:8.2f} {'N/A':>13} {'-':>7} {(f'{f1:13,d}' if f1 else '-'):>13} {'N/A':>11}")
                print("  EVAL:", eval_txt.strip()[-400:])
                rows.append({
                    "case": name, "status": "ILLEGAL", "verification": verify_src,
                    "runtime_s": round(dt, 4), "hpwl": None, "hbts": hbts,
                    "winner": internal_metrics.get("winner"), "input_sha256": sha256_file(tc_path),
                })
                continue
            hpwl = off_hpwl
        elif not legal or hpwl is None:
            all_ok = False
            print(f"{name:<17} {'ILLEGAL':<8} {verify_src:<8} {dt:8.2f} {'N/A':>13} {'-':>7} {'-':>13} {'N/A':>11}")
            continue

        ratio = (hpwl / f1) if f1 else None
        total_ours += hpwl
        if f1:
            total_f1 += f1
        f1_str = f"{f1:13,d}" if f1 else f"{'-':>13}"
        ratio_str = f"{ratio:10.4f}x" if ratio is not None else f"{'-':>11}"
        hbt_str = f"{hbts:7,d}" if hbts is not None else f"{'-':>7}"
        print(f"{name:<17} {'LEGAL':<8} {verify_src:<8} {dt:8.2f} {hpwl:13,d} {hbt_str} {f1_str} {ratio_str}")

        rows.append({
            "case": name,
            "status": "LEGAL",
            "verification": verify_src,
            "runtime_s": round(dt, 4),
            "hpwl": hpwl,
            "hbts": hbts,
            "winner": internal_metrics.get("winner"),
            "final_rank1": f1,
            "final_rank3": f3,
            "beta_rank1": b1,
            "liao2023_wl": liao_wl,
            "vs_final1": round(ratio, 6) if ratio is not None else None,
            "input_sha256": sha256_file(tc_path),
        })

    print("-" * 92)
    if all_ok and total_f1 > 0:
        print(f"{'TOTAL':<17} {'ALL OK':<8} {'':<8} {total_time:8.2f} {total_ours:13,d} {'':>7} {total_f1:13,d} {total_ours / total_f1:10.4f}x")
    elif all_ok:
        print(f"{'TOTAL':<17} {'ALL OK':<8} {'':<8} {total_time:8.2f} {total_ours:13,d}")

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as jf:
            json.dump({"meta": meta, "results": rows}, jf, indent=2)

    if args.csv_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv_out)), exist_ok=True)
        fields = ["case", "status", "verification", "runtime_s", "hpwl", "hbts",
                  "winner", "final_rank1", "vs_final1", "liao2023_wl", "input_sha256"]
        with open(args.csv_out, "w", newline="", encoding="utf-8") as cf:
            w = csv.DictWriter(cf, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)

    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
