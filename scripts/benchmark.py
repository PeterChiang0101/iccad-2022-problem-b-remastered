#!/usr/bin/env python3
"""Benchmark runner for placer3d across all ICCAD 2022 Problem B public & hidden testcases.
Validates every result with the official Problem B_evaluator_0719 binary and compares
against Alpha/Beta contest reference rankings.
"""
import argparse
import os
import re
import subprocess
import sys
import time

# Tuple: (name, tc_path, final_rank1, final_rank3, beta_rank1)
TESTCASES = [
    ("case1",        "testcase/public/Problem B_case1_0506.txt",   97,        106,       100),
    ("case2",        "testcase/public/Problem B_case2_0516.txt",   1960913,   2062029,   2189151),
    ("case2_hidden", "testcase/hidden/Problem B_case2_hidden.txt", 2555461,   2644791,   2958953),
    ("case3",        "testcase/public/Problem B_case3_0516.txt",   30247740,  30969011,  36191154),
    ("case3_hidden", "testcase/hidden/Problem B_case3_hidden.txt", 27650329,  28372567,  31911473),
    ("case4",        "testcase/public/Problem B_case4_0524.txt",   274026678, 281378079, 328483651),
    ("case4_hidden", "testcase/hidden/Problem B_case4_hidden.txt", 301193374, 308359159, 361787452),
]

def run_eval(evaluator, tc_path, out_path):
    p = subprocess.run([evaluator, tc_path, out_path],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    txt = p.stdout + "\n" + p.stderr
    m = re.search(r"Total HPWL for this design is\s+(\d+)", txt)
    if m and "Not legal" not in txt and p.returncode == 0:
        return True, int(m.group(1)), txt
    return False, None, txt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="./build/placer3d")
    ap.add_argument("--evaluator", default="./Problem B_evaluator_0719")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--cases", nargs="*", default=None, help="Subset of case names to run")
    ap.add_argument("--extra", nargs="*", default=[], help="Extra flags passed to placer3d")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    selected = [t for t in TESTCASES if args.cases is None or t[0] in args.cases]

    print(f"{'Case':<14} {'Status':<7} {'Time(s)':>8} {'Our HPWL':>13} {'Final #1':>13} {'vs Final#1':>11} {'Beta #1':>13}")
    print("-" * 86)

    total_ours = 0
    total_f1 = 0
    all_ok = True

    for name, tc_path, f1, f3, b1 in selected:
        out_path = os.path.join(args.out_dir, f"{name}.out")
        cmd = [args.binary, tc_path, out_path, "--threads", str(args.threads)] + args.extra
        if not args.verbose:
            cmd.append("--quiet")

        t0 = time.time()
        if args.verbose:
            p = subprocess.run(cmd)
        else:
            p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        dt = time.time() - t0

        if p.returncode != 0:
            all_ok = False
            print(f"{name:<14} {'CRASH':<7} {dt:8.2f} {'N/A':>13} {f1:13,d} {'N/A':>11} {b1:13,d}")
            if not args.verbose and p.stderr:
                print("  STDERR:", p.stderr.strip()[:300])
            continue

        legal, hpwl, eval_txt = run_eval(args.evaluator, tc_path, out_path)
        if not legal:
            all_ok = False
            print(f"{name:<14} {'ILLEGAL':<7} {dt:8.2f} {'N/A':>13} {f1:13,d} {'N/A':>11} {b1:13,d}")
            print("  EVAL:", eval_txt.strip()[-400:])
            continue

        ratio = hpwl / f1
        total_ours += hpwl
        total_f1 += f1
        print(f"{name:<14} {'LEGAL':<7} {dt:8.2f} {hpwl:13,d} {f1:13,d} {ratio:10.4f}x {b1:13,d}")

    print("-" * 86)
    if all_ok and total_f1 > 0:
        print(f"{'TOTAL':<14} {'ALL OK':<7} {'':>8} {total_ours:13,d} {total_f1:13,d} {total_ours/total_f1:10.4f}x")
    sys.exit(0 if all_ok else 1)

if __name__ == "__main__":
    main()
