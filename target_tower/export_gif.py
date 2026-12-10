"""Convert a generated tower replay into an animated GIF."""

import argparse
import json
from itertools import product
from pathlib import Path

from PIL import Image, ImageDraw


def rotate(pose, corner):
    px, py, pz, w, a, b, c = pose
    x, y, z = corner
    tx, ty, tz = 2 * (b*z-c*y), 2 * (c*x-a*z), 2 * (a*y-b*x)
    return (px+x+w*tx+b*tz-c*ty, py+y+w*ty+c*tx-a*tz, pz+z+w*tz+a*ty-b*tx)


def render(replay, frame, index, scale):
    image = Image.new("RGB", (640, 480), "#f2f6fa")
    draw = ImageDraw.Draw(image)
    project = lambda x, y, z: (320 + scale*(x + 0.5*y), 418 - scale*(z + 0.28*y))
    draw.line((35, 418, 605, 418), fill="#aab7c5", width=2)
    faces = [(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)]
    shades = ["#4979a0", "#6699bf", "#a2c5dc", "#497f9f", "#335978", "#81b6d5"]
    surfaces = []
    for block, pose in enumerate(frame):
        halves = (replay["widths"][block]/2, replay["depth"]/2, replay["height"]/2)
        vertices = [rotate(pose, tuple(s*h for s, h in zip(signs, halves)))
                    for signs in product((-1, 1), repeat=3)]
        for face, color in zip(faces, shades):
            points = [vertices[i] for i in face]
            depth = sum(y - 0.5*x - 0.28*z for x, y, z in points)
            surfaces.append((depth, points, color))
    for _, points, color in sorted(surfaces, key=lambda face: face[0], reverse=True):
        draw.polygon([project(*point) for point in points], fill=color, outline="#213b51")
    for i, (x, y) in enumerate(replay["target"]):
        px, py = project(x/100, y/100, replay["height"]*(i+0.5))
        draw.ellipse((px-4, py-4, px+4, py+4), fill="#ef681f", outline="white")
    draw.text((20, 18), "MuJoCo tower replay  |  Orange: targets", fill="#203449")
    draw.text((20, 445), f"{index/replay['fps']:.2f} s  |  {len(frame)} blocks", fill="#203449")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    source = args.replay.read_text(encoding="utf-8")
    replay, _ = json.JSONDecoder().raw_decode(source.split("const replay = ", 1)[1])
    replay["target"] = [p if isinstance(p, list) else [p, 0] for p in replay["target"]]
    frames = replay["frames"]
    if not frames:
        parser.error("Replay does not contain any simulated frames")
    stride = max(1, round(replay["fps"] / 12))
    indices = sorted(set(range(0, len(frames), stride)) | {len(frames) - 1})
    poses = [pose for frame in frames for pose in frame]
    horizontal = max(abs(x + 0.5*y) for x, y, *_ in poses)
    vertical = max(max(z + 0.28*y for _, y, z, *_ in poses),
                   replay["height"] * len(replay["target"]))
    scale = min(850, 290/(horizontal + 0.12), 365/(vertical + 0.08))
    images = [render(replay, frames[i], i, scale) for i in indices]
    delay = round(1000 * stride / replay["fps"])
    images[0].save(args.out, save_all=True, append_images=images[1:],
                   duration=[delay]*(len(images)-1) + [1400], loop=0, disposal=2)


if __name__ == "__main__":
    main()
