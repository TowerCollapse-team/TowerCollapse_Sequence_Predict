"""Build the grouped target-tower dataset and offline visual catalogue."""

import csv
import html
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from export_gif import rotate
from pipeline import Action, DEPTH, HEIGHT, WIDTHS, advance

OUT = Path(__file__).with_name("dataset_v2")
HEIGHTS = ((4, 5), (6, 7), (8, 9, 10))
FAMILIES = ("constant", "ramp", "delayed", "late_return", "turns", "return_to_center")
PALETTE = dict(zip(WIDTHS, ("#4875a7", "#4e998e", "#9278bd", "#cc9453", "#3b5c81")))


def proposals():
    rng = np.random.default_rng(20261211)
    for band, heights in enumerate(HEIGHTS):
        for group in range(60):
            n = heights[group % len(heights)]
            family = FAMILIES[(group // len(heights)) % len(FAMILIES)]
            # Reserve one compound path family for the held-out test partition.
            mode = ("direction", "amplitude", "endpoint")[group % 3]
            amplitude = float(rng.uniform(0.35, 2.6 if band == 0 else 2.1 if band == 1 else 1.45))
            heading = (0, 15, 30, 45, 60, 75, 90, 135, 180, 225, 270, 315)[group % 12]
            u = np.linspace(0, 1, n)
            for variant in range(4):
                angles = np.full(n - 1, heading + (30 * variant if mode == "direction" else 0), float)
                step_size = amplitude * (0.65 + 0.24 * variant if mode == "amplitude" else 1)
                steps = np.full(n - 1, step_size)
                if family == "ramp":
                    steps *= np.linspace(0.45, 1.40, n - 1)
                elif family == "delayed":
                    steps[:2] = 0
                elif family == "late_return":
                    angles[-2:] += 180
                elif family == "turns":
                    angles += np.resize([0, 45, -30, 75], n - 1)
                elif family == "return_to_center":
                    steps = np.diff(np.sin(np.pi * u)) * step_size * (n - 1) / 3
                    angles += np.resize([0, 45, -45], n - 1)
                radians = np.deg2rad(angles)
                points = np.vstack(([0, 0], np.cumsum(steps[:, None] *
                     np.column_stack((np.cos(radians), np.sin(radians))), axis=0)))
                if family == "return_to_center":
                    points -= u[:, None] * points[-1].copy()
                if mode == "endpoint":
                    angle = np.deg2rad(heading + 90)
                    points += (np.sin(np.pi*u) * (variant - 1.5) * amplitude)[:, None] * [
                        np.cos(angle), np.sin(angle)
                    ]
                yield dict(id=f"T{band+1}-{group:02d}-{variant}", group=f"{band}-{group}",
                           height_band=band, layers=n, family=family, pair=mode,
                           heading_deg=int(heading + (30 * variant if mode == "direction" else 0)) % 360,
                           target_xy_cm=points.round(3).tolist())


def simulate(actions, target):
    state, accepted = None, []
    for i, action in enumerate(actions):
        next_state, failure = advance(accepted, state, action, final=i == len(actions)-1)
        if failure:
            break
        state = next_state
        accepted.append(action)
    poses = [] if state is None else state[0].tolist()
    xy = (100 * np.asarray(poses)[:, :2]).tolist() if poses else []
    error = float(np.linalg.norm(np.asarray(xy)-target, axis=1).mean()) if len(xy) == len(target) else None
    return dict(actions=[asdict(a) for a in accepted], attempted_actions=[asdict(a) for a in actions],
                poses=poses, actual_xy_cm=xy, mean_error_cm=error,
                status="complete" if error is not None else failure)


def assess(case):
    points = np.asarray(case["target_xy_cm"])
    n = len(points)
    patterns = ["E"*n, "".join("EDCBA"[4 * i // (n-1)] for i in range(n)), "C"*n]
    runs = [simulate([Action(b, *xy) for b, xy in zip(pattern, points)], points) for pattern in patterns]
    def qualified(run):
        return run["mean_error_cm"] is not None and run["mean_error_cm"] <= 0.75
    valid = [r for r in runs if qualified(r)]
    if not valid:
        for scale in (0.97, 1.03):
            runs.append(simulate([Action(b, *xy) for b, xy in zip(patterns[1], points*scale)], points))
        valid = [r for r in runs if qualified(r)]
    case["trials"] = [{k: r[k] for k in ("status", "mean_error_cm")} for r in runs]
    if not valid:
        case["reference"] = max(runs, key=lambda r: (len(r["poses"]), -(r["mean_error_cm"] or 0)))
        return False
    ref = min(valid, key=lambda r: r["mean_error_cm"])
    actions = [Action(**a) for a in ref["actions"]]
    layer = n // 2
    probes = []
    original = actions[layer]
    for changed in (Action("A" if original.block != "A" else "E", original.x_cm, original.y_cm),
                    Action(original.block, original.x_cm, original.y_cm + 0.5)):
        trial = actions.copy()
        trial[layer] = changed
        probes.append(simulate(trial, points))
    case["probes"] = [{k: r[k] for k in ("status", "mean_error_cm")} for r in probes]
    case["difficulty"] = ("hard" if any(r["status"] != "complete" for r in probes)
                          else "easy" if sum(qualified(r) for r in runs[:3]) >= 2 else "medium")
    case["reference"] = ref
    return True


def screen(case):
    return assess(case), case


def draw_case(case, output):
    image = Image.new("RGB", (900, 470), "#edf2f7")
    d = ImageDraw.Draw(image)
    def label(x, y, text, size=16, fill="#23364d"):
        d.text((x, y), text, font=ImageFont.load_default(size=size), fill=fill)
    d.rounded_rectangle((16, 78, 443, 416), 15, fill="white")
    d.rounded_rectangle((457, 78, 884, 416), 15, fill="white")
    ref = case["reference"]
    label(24, 14, f'{case["id"]}   /   {case["family"].replace("_"," ").title()}', 24)
    detail = case.get("difficulty", "unverified")
    if case["split"] == "pressure":
        detail = (f'{ref["status"]} at layer {len(ref["poses"])+1}'
                  if ref["status"] != "complete" else "completed outside tolerance")
    label(25, 46, f'{case["layers"]} layers   |   {case["split"]}   |   {detail}', 15)
    label(34, 91, "Reference tower", 18)
    label(475, 91, "Top view / XY in cm", 18)
    points = np.asarray(case["target_xy_cm"])
    extent = max(6, np.abs(points).max(), np.abs(ref["actual_xy_cm"]).max() if ref["actual_xy_cm"] else 0)
    scale = min(750, 260/(case["layers"]*HEIGHT+0.04), 158/(extent/100*1.5+0.09))
    def project(point):
        x,y,z=point
        return 225+scale*(x+0.5*y), 395-scale*(z+0.28*y)
    faces = ((0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3))
    surfaces = []
    for pose, action in zip(ref["poses"], ref["actions"]):
        block = action["block"]
        half = (WIDTHS[block]/200, DEPTH/2, HEIGHT/2)
        vertices = [rotate(pose, tuple(a*b for a,b in zip(signs,half)))
                    for signs in product((-1,1), repeat=3)]
        for i,face in enumerate(faces):
            verts = [vertices[j] for j in face]
            rgb = tuple(int(PALETTE[block][k:k+2], 16) for k in (1,3,5))
            color = tuple(min(255, round(c*(0.82 + 0.075*i))) for c in rgb)
            surfaces.append((sum(y-0.5*x-0.28*z for x,y,z in verts), verts, color))
    d.line((46, 395, 413, 395), fill="#cbd5e1", width=2)
    for _, verts, color in sorted(surfaces, key=lambda face: face[0], reverse=True):
        d.polygon([project(v) for v in verts], fill=color, outline="#293a50")
    for i,(x,y) in enumerate(points):
        px,py = project((x/100,y/100,HEIGHT*(i+0.5)))
        d.ellipse((px-4,py-4,px+4,py+4), fill="#e36b32", outline="white")
    s = 118/(extent+1)
    d.line((500, 265, 850, 265), fill="#d5dde7")
    d.line((670, 133, 670, 397), fill="#d5dde7")
    tick = max(1, round(extent / 3))
    for value in range(tick, int(extent) + 1, tick):
        for sign in (-1, 1):
            x, y = 670 + sign*value*s, 265 - sign*value*s
            d.line((x, 262, x, 269), fill="#a3afc0")
            d.line((667, y, 674, y), fill="#a3afc0")
            label(x-5, 271, str(sign*value), 10, "#64748b")
            label(650, y-7, str(sign*value), 10, "#64748b")
    label(846, 270, "+x", 12); label(678, 132, "+y", 12)
    for series,color in ((points,"#e36b32"),(ref["actual_xy_cm"],"#27698a")):
        pixels = [(670+x*s,265-y*s) for x,y in series]
        if len(pixels)>1:
            d.line(pixels, fill=color, width=3)
        for i,(x,y) in enumerate(pixels):
            d.ellipse((x-4,y-4,x+4,y+4), fill=color)
            if series is points and (i == 0 or np.linalg.norm(points[i]-points[i-1])*s > 10):
                label(x+6,y-14,str(i+1),11,color)
    label(24, 435, "Blocks", 14)
    for i,(block,color) in enumerate(PALETTE.items()):
        x = 80+i*51
        d.rounded_rectangle((x,435,x+14,449),3,fill=color)
        label(x+19,434,block,14)
    label(475, 435, "Orange / target", 14, "#c25423")
    label(625, 435, "Blue / simulated", 14, "#27698a")
    image.save(output)


def export(cases):
    images = OUT/"images"
    images.mkdir(parents=True, exist_ok=True)
    columns = ("id", "split", "layers", "family", "pair", "heading_deg", "difficulty",
               "reference_error_cm", "image")
    table = []
    splits_by_group = {}
    targets = set()
    for c in cases:
        if c["split"] != "pressure":
            first_split = splits_by_group.setdefault(c["group"], c["split"])
            if first_split != c["split"]:
                raise ValueError(f'Group {c["group"]} crosses the main split')
            points_key = tuple(map(tuple, c["target_xy_cm"]))
            if points_key in targets:
                raise ValueError(f'Duplicate target: {c["id"]}')
            targets.add(points_key)
            if c["reference"]["status"] != "complete" or c["reference"]["mean_error_cm"] > 0.75:
                raise ValueError(f'Unverified main case: {c["id"]}')
        c["image"] = f'images/{c["id"]}.png'
        vectors = np.diff(np.asarray(c["target_xy_cm"]), axis=0)
        distances = np.linalg.norm(vectors, axis=1)
        c["steps"] = [
            dict(delta_xy_cm=vec.round(3).tolist(), distance_cm=round(float(distance), 4),
                 heading_deg=round(float(np.degrees(np.arctan2(vec[1], vec[0])) % 360), 3)
                 if distance > 0 else None)
            for vec, distance in zip(vectors, distances)
        ]
        draw_case(c, OUT/c["image"])
        err = c["reference"]["mean_error_cm"]
        table.append([*(c.get(name, "") for name in columns[:7]),
                      "" if err is None else f"{err:.3f}", c["image"]])
    (OUT/"cases.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")
    with (OUT/"catalogue.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(table)
    body = []
    for row in table:
        cells = "".join(f"<td>{html.escape(str(v))}</td>" for v in row[:-1])
        path = row[-1]
        body.append(f'<tr>{cells}<td><a href="{path}"><img loading="lazy" src="{path}" alt="{row[0]}"></a></td></tr>')
    headings = "".join(f"<th>{name}</th>" for name in columns)
    (OUT/"index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Tower target catalogue</title>'
        '<style>body{font:15px system-ui;background:#edf2f7;color:#23364d;margin:32px}'
        'table{border-collapse:collapse;width:100%;background:white}'
        'th,td{padding:7px 12px;border-bottom:1px solid #e1e8f0;text-align:left}'
        'th{position:sticky;top:0;background:#23364d;color:white}img{width:180px;border-radius:7px}'
        'tbody tr:nth-child(even){background:#f7f9fc}</style>'
        '<h1>Tower target catalogue</h1><p>Click any image to view the full-size figure.</p>'
        '<label>Filter by ID, split, height, path or difficulty '
        '<input id="filter" type="search" placeholder="e.g. test turns"></label> '
        '<output id="count"></output>'
        f'<table><thead><tr>{headings}</tr></thead><tbody>{"".join(body)}</tbody></table>'
        '<script>const rows=[...document.querySelectorAll("tbody tr")];'
        'const input=document.querySelector("#filter"),count=document.querySelector("#count");'
        'function filter(){const terms=input.value.toLowerCase().trim().split(/\\s+/);'
        'let n=0;for(const row of rows){row.hidden=!terms.every(t=>row.textContent.toLowerCase().includes(t));'
        'if(!row.hidden)n++;}count.value=n+" / "+rows.length;}input.addEventListener("input",filter);filter();</script>',
        encoding="utf-8")


def assign_splits(selected):
    release_groups = defaultdict(list)
    for case in selected:
        release_groups[case["group"]].append(case)
    for band in range(3):
        remaining = [g for g in release_groups.values() if g[0]["height_band"] == band]
        held_out = [g for g in remaining if g[0]["family"] == "return_to_center"]
        remaining = [g for g in remaining if g not in held_out]
        counts = Counter(c["family"] for g in held_out for c in g)
        while sum(counts.values()) < 27 and remaining:
            group = min(remaining, key=lambda g: (counts[g[0]["family"]], g[0]["group"]))
            remaining.remove(group)
            held_out.append(group)
            counts[group[0]["family"]] += len(group)
        for split, partition in (("test", held_out), ("development", remaining)):
            for group in partition:
                for case in group:
                    case["split"] = split


def main():
    OUT.mkdir(exist_ok=True)
    groups = defaultdict(list)
    failed = []
    pool = list(proposals())
    if len({tuple(map(tuple, c["target_xy_cm"])) for c in pool}) != len(pool):
        raise ValueError("Duplicate target coordinates in candidate pool")
    with ProcessPoolExecutor(max_workers=4) as workers:
        for i, (accepted, case) in enumerate(workers.map(screen, pool, chunksize=6), start=1):
            if accepted:
                groups[case["group"]].append(case)
            else:
                failed.append(case)
            if i % 60 == 0:
                print(f"Screened {i}/720", flush=True)
    selected = []
    for band in range(3):
        candidates = [g for g in groups.values() if g[0]["height_band"] == band]
        ordered = []
        # Interleave shape families and prioritize intact comparison groups.
        for family in FAMILIES:
            subset = [g for g in candidates if g[0]["family"] == family]
            subset.sort(key=lambda g: (-len(g), -sum(c["difficulty"] == "hard" for c in g)))
            ordered.append(subset)
        quota = 80
        while quota and any(ordered):
            for group_list in ordered:
                if group_list and quota:
                    group = group_list.pop(0)
                    selected.extend(group[:quota])
                    quota -= min(quota, len(group))
        if quota:
            raise RuntimeError(f"Height band {band} is short by {quota}")
    assign_splits(selected)
    pressure = []
    for band in range(3):
        eligible = [c for c in failed if c["height_band"] == band]
        pressure.extend(eligible[::max(1, len(eligible)//8)][:8])
    for case in pressure:
        case["split"] = "pressure"
    export([*selected, *pressure])
    (OUT/"screening.json").write_text(json.dumps(dict(
        proposed=720, passed=sum(map(len, groups.values())), failed=len(failed),
        published=dict(Counter(c["split"] for c in [*selected,*pressure])),
    ), indent=2), encoding="utf-8")
    print(Counter(c["split"] for c in [*selected,*pressure]), flush=True)


if __name__ == "__main__":
    main()
