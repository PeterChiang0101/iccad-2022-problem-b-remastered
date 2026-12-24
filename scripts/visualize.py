#!/usr/bin/env python3
"""Zero-dependency SVG floorplan visualizer for placer3d outputs.

Generates a clean 3-panel SVG showing:
  1. TopDie standard cells colored by pin degree
  2. BottomDie standard cells colored by pin degree
  3. Crossing-net HBT terminals overlaid on a die density heatmap
"""
import argparse
import html
import os


def parse_design(path):
    with open(path, "r", encoding="utf-8") as f:
        tokens = f.read().split()
    it = iter(tokens)

    def nxt():
        return next(it)

    assert nxt() == "NumTechnologies"
    num_techs = int(nxt())
    tech_cells = {}
    for _ in range(num_techs):
        assert nxt() == "Tech"
        tname = nxt()
        lcnt = int(nxt())
        cells = {}
        for _ in range(lcnt):
            assert nxt() == "LibCell"
            cname = nxt()
            cw, ch, pcnt = int(nxt()), int(nxt()), int(nxt())
            for _ in range(pcnt):
                assert nxt() == "Pin"
                nxt(); nxt(); nxt()
            cells[cname] = (cw, ch)
        tech_cells[tname] = cells

    assert nxt() == "DieSize"
    die_lx, die_ly, die_ux, die_uy = int(nxt()), int(nxt()), int(nxt()), int(nxt())
    assert nxt() == "TopDieMaxUtil"
    top_util = int(nxt())
    assert nxt() == "BottomDieMaxUtil"
    bot_util = int(nxt())
    assert nxt() == "TopDieRows"
    top_row = [int(nxt()) for _ in range(5)]
    assert nxt() == "BottomDieRows"
    bot_row = [int(nxt()) for _ in range(5)]
    assert nxt() == "TopDieTech"
    top_tech = nxt()
    assert nxt() == "BottomDieTech"
    bot_tech = nxt()
    assert nxt() == "TerminalSize"
    tsx, tsy = int(nxt()), int(nxt())
    assert nxt() == "TerminalSpacing"
    tsp = int(nxt())

    assert nxt() == "NumInstances"
    n_insts = int(nxt())
    inst_lib = {}
    inst_deg = {}
    for _ in range(n_insts):
        assert nxt() == "Inst"
        iname, lname = nxt(), nxt()
        inst_lib[iname] = lname
        inst_deg[iname] = 0

    assert nxt() == "NumNets"
    n_nets = int(nxt())
    for _ in range(n_nets):
        assert nxt() == "Net"
        nxt()
        npins = int(nxt())
        for _ in range(npins):
            assert nxt() == "Pin"
            ref = nxt()
            iname = ref.split("/", 1)[0]
            if iname in inst_deg:
                inst_deg[iname] += 1

    return {
        "die": (die_lx, die_ly, die_ux, die_uy),
        "top_util": top_util,
        "bot_util": bot_util,
        "top_tech": top_tech,
        "bot_tech": bot_tech,
        "tech_cells": tech_cells,
        "inst_lib": inst_lib,
        "inst_deg": inst_deg,
        "term_size": (tsx, tsy),
        "term_spacing": tsp,
        "num_insts": n_insts,
        "num_nets": n_nets,
    }


def parse_placement(path):
    with open(path, "r", encoding="utf-8") as f:
        tokens = f.read().split()
    it = iter(tokens)

    def nxt():
        return next(it)

    top_insts = []
    assert nxt() == "TopDiePlacement"
    for _ in range(int(nxt())):
        assert nxt() == "Inst"
        top_insts.append((nxt(), int(nxt()), int(nxt())))

    bot_insts = []
    assert nxt() == "BottomDiePlacement"
    for _ in range(int(nxt())):
        assert nxt() == "Inst"
        bot_insts.append((nxt(), int(nxt()), int(nxt())))

    terms = []
    assert nxt() == "NumTerminals"
    for _ in range(int(nxt())):
        assert nxt() == "Terminal"
        terms.append((nxt(), int(nxt()), int(nxt())))

    return top_insts, bot_insts, terms


def deg_color(deg, max_deg, palette="top"):
    t = min(1.0, max(0.0, (deg - 1) / max(1, min(max_deg, 10) - 1)))
    if palette == "top":
        # Light terracotta -> deep crimson
        r = int(235 - 55 * t)
        g = int(175 - 125 * t)
        b = int(145 - 115 * t)
    else:
        # Soft sky -> deep royal blue
        r = int(165 - 135 * t)
        g = int(200 - 115 * t)
        b = int(235 - 65 * t)
    return f"#{r:02x}{g:02x}{b:02x}"


def render_svg(design, top_insts, bot_insts, terms, out_path, title=None):
    lx, ly, ux, uy = design["die"]
    dw = max(1, ux - lx)
    dh = max(1, uy - ly)
    die_area = float(dw * dh)

    panel_w = 340
    panel_h = int(round(panel_w * dh / dw))
    panel_h = max(240, min(400, panel_h))
    sx = panel_w / dw
    sy = panel_h / dh

    pad_x = 28
    gap = 26
    top_margin = 62
    bot_margin = 44
    total_w = pad_x * 2 + panel_w * 3 + gap * 2
    total_h = top_margin + panel_h + bot_margin

    max_deg = max(design["inst_deg"].values()) if design["inst_deg"] else 1
    top_cells = design["tech_cells"][design["top_tech"]]
    bot_cells = design["tech_cells"][design["bot_tech"]]

    top_area = sum(top_cells[design["inst_lib"][n]][0] * top_cells[design["inst_lib"][n]][1]
                   for n, _, _ in top_insts)
    bot_area = sum(bot_cells[design["inst_lib"][n]][0] * bot_cells[design["inst_lib"][n]][1]
                   for n, _, _ in bot_insts)

    def map_x(px, x0):
        return x0 + (px - lx) * sx

    def map_y(py):
        return top_margin + panel_h - (py - ly) * sy

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" height="{total_h}" viewBox="0 0 {total_w} {total_h}">',
        '<rect width="100%" height="100%" fill="#f8fafc"/>',
        '<style>',
        '  .title { font: 700 16px system-ui, -apple-system, sans-serif; fill: #0f172a; }',
        '  .subtitle { font: 600 12px system-ui, -apple-system, sans-serif; fill: #334155; }',
        '  .meta { font: 400 11px system-ui, -apple-system, sans-serif; fill: #64748b; }',
        '</style>',
    ]
    main_title = title or f"placer3d Layout ({design['num_insts']:,} instances, {design['num_nets']:,} nets, {len(terms):,} HBTs)"
    lines.append(f'<text x="{pad_x}" y="26" class="title">{html.escape(main_title)}</text>')

    panels = [
        (0, f"TopDie ({design['top_tech']}): {len(top_insts):,} cells | {100.0 * top_area / die_area:.1f}% / {design['top_util']}% max"),
        (1, f"BottomDie ({design['bot_tech']}): {len(bot_insts):,} cells | {100.0 * bot_area / die_area:.1f}% / {design['bot_util']}% max"),
        (2, f"HBT Terminals ({len(terms):,}) + Combined Density"),
    ]

    for idx, heading in panels:
        x0 = pad_x + idx * (panel_w + gap)
        lines.append(f'<text x="{x0}" y="{top_margin - 10}" class="subtitle">{html.escape(heading)}</text>')
        lines.append(f'<rect x="{x0}" y="{top_margin}" width="{panel_w}" height="{panel_h}" fill="#ffffff" stroke="#94a3b8" stroke-width="1.2"/>')

    # Cap individual rectangles for huge designs to keep SVG compact
    max_rects = 15000

    # Panel 1: TopDie
    x0_top = pad_x
    step_t = max(1, len(top_insts) // max_rects)
    for n, px, py in top_insts[::step_t]:
        cw, ch = top_cells[design["inst_lib"][n]]
        rx = map_x(px, x0_top)
        ry = map_y(py + ch)
        rw = max(0.8, cw * sx)
        rh = max(0.8, ch * sy)
        col = deg_color(design["inst_deg"].get(n, 1), max_deg, "top")
        lines.append(f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{rw:.1f}" height="{rh:.1f}" fill="{col}" fill-opacity="0.88" stroke="#7c2d12" stroke-width="0.3"/>')

    # Panel 2: BottomDie
    x0_bot = pad_x + panel_w + gap
    step_b = max(1, len(bot_insts) // max_rects)
    for n, px, py in bot_insts[::step_b]:
        cw, ch = bot_cells[design["inst_lib"][n]]
        rx = map_x(px, x0_bot)
        ry = map_y(py + ch)
        rw = max(0.8, cw * sx)
        rh = max(0.8, ch * sy)
        col = deg_color(design["inst_deg"].get(n, 1), max_deg, "bot")
        lines.append(f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{rw:.1f}" height="{rh:.1f}" fill="{col}" fill-opacity="0.88" stroke="#1e3a8a" stroke-width="0.3"/>')

    # Panel 3: Density grid + HBT terminals
    x0_hbt = pad_x + 2 * (panel_w + gap)
    grid_n = 16
    den = [[0.0] * grid_n for _ in range(grid_n)]
    for insts, cells in ((top_insts, top_cells), (bot_insts, bot_cells)):
        for n, px, py in insts:
            cw, ch = cells[design["inst_lib"][n]]
            cx = px + 0.5 * cw - lx
            cy = py + 0.5 * ch - ly
            gx = min(grid_n - 1, max(0, int(cx * grid_n / dw)))
            gy = min(grid_n - 1, max(0, int(cy * grid_n / dh)))
            den[gy][gx] += cw * ch
    max_d = max(max(row) for row in den) if den else 1.0
    bw = panel_w / grid_n
    bh = panel_h / grid_n
    for gy in range(grid_n):
        for gx in range(grid_n):
            v = den[gy][gx] / max(1e-9, max_d)
            if v <= 0.01:
                continue
            alpha = 0.08 + 0.42 * v
            rx = x0_hbt + gx * bw
            ry = top_margin + panel_h - (gy + 1) * bh
            lines.append(f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="#0f766e" fill-opacity="{alpha:.2f}"/>')

    tsx, tsy = design["term_size"]
    step_h = max(1, len(terms) // 8000)
    for _, tx, ty in terms[::step_h]:
        rw = max(2.0, tsx * sx)
        rh = max(2.0, tsy * sy)
        rx = map_x(tx - 0.5 * tsx, x0_hbt)
        ry = map_y(ty + 0.5 * tsy)
        lines.append(f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{rw:.1f}" height="{rh:.1f}" fill="#0f172a" fill-opacity="0.82" stroke="#facc15" stroke-width="0.4"/>')

    # Legend
    ly_leg = top_margin + panel_h + 22
    lines.append(f'<text x="{pad_x}" y="{ly_leg}" class="meta">Color intensity scales with instance pin degree. Yellow-outlined dark squares denote D2D hybrid bonding terminals (HBTs).</text>')
    lines.append("</svg>\n")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Wrote {out_path} ({len(top_insts)} top, {len(bot_insts)} bot, {len(terms)} terminals)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("design", help="Input design file (ICCAD 2022 format)")
    ap.add_argument("placement", help="Output placement file from placer3d")
    ap.add_argument("output_svg", help="Destination SVG path")
    ap.add_argument("--title", default=None)
    args = ap.parse_args()

    design = parse_design(args.design)
    top_insts, bot_insts, terms = parse_placement(args.placement)
    render_svg(design, top_insts, bot_insts, terms, args.output_svg, title=args.title)


if __name__ == "__main__":
    main()
