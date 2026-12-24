#!/usr/bin/env python3
"""Deterministic synthetic benchmark generator for ICCAD 2022 Problem B format.
Produces valid heterogeneous 2-die designs with clustered netlist topology,
multi-pin nets, duplicate-instance pins, tight utilization windows, and valid
hybrid bonding terminal rules.
"""
import argparse
import math
import os
import random


def generate_design(num_insts: int, num_nets: int, seed: int,
                    top_util: int, bot_util: int, hetero: bool = True,
                    include_dup_pins: bool = True) -> str:
    rng = random.Random(seed)

    # Library cells: TechB (Bottom, larger) and TechA (Top, smaller if hetero)
    lib_specs_bot = [
        ("MC1", 10, 12, [("P1", 2, 3), ("P2", 8, 9), ("P3", 5, 6)]),
        ("MC2", 14, 12, [("P1", 3, 2), ("P2", 11, 10), ("P3", 7, 4), ("P4", 7, 8)]),
        ("MC3", 18, 12, [("P1", 2, 6), ("P2", 9, 2), ("P3", 16, 6), ("P4", 9, 10)]),
        ("MC4", 8,  12, [("P1", 2, 6), ("P2", 6, 6)]),
    ]
    if hetero:
        lib_specs_top = [
            ("MC1", 7,  9, [("P1", 1, 2), ("P2", 6, 7), ("P3", 4, 5)]),
            ("MC2", 10, 9, [("P1", 2, 2), ("P2", 8, 7), ("P3", 5, 3), ("P4", 5, 6)]),
            ("MC3", 13, 9, [("P1", 2, 4), ("P2", 6, 2), ("P3", 11, 4), ("P4", 6, 7)]),
            ("MC4", 6,  9, [("P1", 1, 4), ("P2", 5, 4)]),
        ]
    else:
        lib_specs_top = list(lib_specs_bot)

    inst_libs = [rng.randint(0, len(lib_specs_bot) - 1) for _ in range(num_insts)]
    total_bot_area = sum(lib_specs_bot[k][1] * lib_specs_bot[k][2] for k in inst_libs)
    total_top_area = sum(lib_specs_top[k][1] * lib_specs_top[k][2] for k in inst_libs)

    # Size die so that partitioning around 50-65% on Top fits comfortably within both util caps
    # target_die_area * (top_util/100) ~ 0.68 * total_top_area (or balanced if same tech)
    if hetero:
        f_mid = 0.60
    else:
        f_mid = 0.50
    need_top = (f_mid * total_top_area) / (top_util / 100.0)
    need_bot = ((1.0 - f_mid) * total_bot_area) / (bot_util / 100.0)
    die_area = max(need_top, need_bot) * 1.18

    row_h_bot = lib_specs_bot[0][2]
    row_h_top = lib_specs_top[0][2]
    side = math.sqrt(die_area)
    n_rows_bot = max(2, int(math.ceil(side / row_h_bot)))
    die_h = n_rows_bot * row_h_bot
    n_rows_top = max(2, die_h // row_h_top)
    die_h = max(n_rows_bot * row_h_bot, n_rows_top * row_h_top)
    # Ensure exact divisibility for both row heights (lcm(9,12)=36)
    lcm_h = (row_h_bot * row_h_top) // math.gcd(row_h_bot, row_h_top)
    die_h = max(lcm_h * 2, int(math.ceil(die_h / lcm_h)) * lcm_h)
    n_rows_bot = die_h // row_h_bot
    n_rows_top = die_h // row_h_top
    die_w = max(24, int(math.ceil(die_area / die_h)))

    # Terminal rules: enough capacity for all nets
    term_size = 4 if num_insts >= 100 else 2
    term_spacing = 2 if num_insts >= 100 else 2
    pitch = term_size + term_spacing
    cols = max(1, (die_w - 2 * term_spacing - term_size) // pitch + 1)
    rows = max(1, (die_h - 2 * term_spacing - term_size) // pitch + 1)
    while cols * rows < max(4, num_nets) and term_size > 1:
        term_size -= 1
        term_spacing = max(1, term_spacing - 1)
        pitch = term_size + term_spacing
        cols = max(1, (die_w - 2 * term_spacing - term_size) // pitch + 1)
        rows = max(1, (die_h - 2 * term_spacing - term_size) // pitch + 1)

    lines = []
    techs = [("TA", lib_specs_top), ("TB", lib_specs_bot)] if hetero else [("TA", lib_specs_bot)]
    lines.append(f"NumTechnologies {len(techs)}")
    for tname, specs in techs:
        lines.append(f"Tech {tname} {len(specs)}")
        for cname, cw, ch, pins in specs:
            lines.append(f"LibCell {cname} {cw} {ch} {len(pins)}")
            for pname, px, py in pins:
                lines.append(f"Pin {pname} {px} {py}")

    lines.append(f"DieSize 0 0 {die_w} {die_h}")
    lines.append(f"TopDieMaxUtil {top_util}")
    lines.append(f"BottomDieMaxUtil {bot_util}")
    lines.append(f"TopDieRows 0 0 {die_w} {row_h_top} {n_rows_top}")
    lines.append(f"BottomDieRows 0 0 {die_w} {row_h_bot} {n_rows_bot}")
    lines.append("TopDieTech TA")
    lines.append(f"BottomDieTech {'TB' if hetero else 'TA'}")
    lines.append(f"TerminalSize {term_size} {term_size}")
    lines.append(f"TerminalSpacing {term_spacing}")

    lines.append(f"NumInstances {num_insts}")
    for i in range(num_insts):
        lines.append(f"Inst C{i + 1} {lib_specs_bot[inst_libs[i]][0]}")

    # Build clustered netlist + a couple high-degree nets + optional duplicate instance pins
    num_clusters = max(1, min(8, num_insts // 16))
    clusters = [[] for _ in range(num_clusters)]
    for i in range(num_insts):
        clusters[i % num_clusters].append(i)

    lines.append(f"NumNets {num_nets}")
    for n in range(num_nets):
        if n == 0 and num_insts >= 40:
            deg = min(num_insts, 18)
            members = rng.sample(range(num_insts), deg)
            pin_refs = []
            for idx in members:
                pname = lib_specs_bot[inst_libs[idx]][3][0][0]
                pin_refs.append((idx, pname))
        elif include_dup_pins and n == 1 and num_insts >= 4:
            # Explicit net with duplicate pins on the same instance (tests FDA & partitioner!)
            a = 0
            b = 1
            c = 2
            pin_refs = [
                (a, lib_specs_bot[inst_libs[a]][3][0][0]),
                (a, lib_specs_bot[inst_libs[a]][3][1][0]),
                (b, lib_specs_bot[inst_libs[b]][3][0][0]),
                (c, lib_specs_bot[inst_libs[c]][3][0][0]),
            ]
        else:
            r = rng.random()
            if r < 0.65:
                deg = 2
            elif r < 0.90:
                deg = 3
            else:
                deg = rng.randint(4, min(6, num_insts))
            cl = clusters[rng.randrange(num_clusters)]
            cross_cluster = (rng.random() < 0.25)
            members = []
            if not cross_cluster and len(cl) >= deg:
                members = rng.sample(cl, deg)
            else:
                members = rng.sample(range(num_insts), deg)
            pin_refs = []
            for idx in members:
                pcount = len(lib_specs_bot[inst_libs[idx]][3])
                pname = lib_specs_bot[inst_libs[idx]][3][rng.randrange(pcount)][0]
                pin_refs.append((idx, pname))

        lines.append(f"Net N{n + 1} {len(pin_refs)}")
        for idx, pname in pin_refs:
            lines.append(f"Pin C{idx + 1}/{pname}")

    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--insts", type=int, default=200)
    ap.add_argument("--nets", type=int, default=220)
    ap.add_argument("--seed", type=int, default=2022)
    ap.add_argument("--top-util", type=int, default=70)
    ap.add_argument("--bot-util", type=int, default=76)
    ap.add_argument("--homo", action="store_true")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    txt = generate_design(args.insts, args.nets, args.seed,
                          args.top_util, args.bot_util, hetero=not args.homo)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(txt)
    print(f"Generated {args.out} ({args.insts} insts, {args.nets} nets, seed={args.seed})")


if __name__ == "__main__":
    main()
