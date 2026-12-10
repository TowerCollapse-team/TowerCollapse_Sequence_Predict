"""Build and evaluate towers against signed per-layer targets (centimetres)."""

import argparse
import html
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np


def load_mujoco():
    if os.environ.get("TARGET_TOWER_CORE_ONLY") != "1":
        import mujoco
        return mujoco

    import ctypes
    import importlib.util
    import warnings

    package = importlib.util.find_spec("mujoco")
    if package is None:
        raise ModuleNotFoundError("Install mujoco in the active Python environment")
    plugins = Path(package.origin).parent / "plugin"
    original = ctypes.CDLL

    def load_library(name, *args, **kwargs):
        if isinstance(name, (str, os.PathLike)):
            path = Path(name)
            if path.is_absolute() and path.is_relative_to(plugins):
                return None
        return original(name, *args, **kwargs)

    warnings.warn("Skipping bundled MuJoCo plugins for target tower simulation", stacklevel=2)
    ctypes.CDLL = load_library
    try:
        import mujoco
        return mujoco
    finally:
        ctypes.CDLL = original


mujoco = load_mujoco()

WIDTHS = dict(A=7, B=9, C=11, D=13, E=15)
STATE_FPS = 60
HEIGHT = 0.07
DEPTH = 0.10
SUBSTEPS = 8
PLACEMENT_SECONDS = 1
FINAL_SECONDS = 6
TOLERANCE_CM = 3


@dataclass(frozen=True)
class Action:
    block: str
    x_cm: float
    y_cm: float = 0


def build_model(actions, release_z):
    spec = mujoco.MjSpec()
    spec.option.timestep = 1 / (STATE_FPS * SUBSTEPS)
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[10, 10, 0.1],
                            friction=[0.6, 0.005, 0.0001])
    for i, action in enumerate(actions):
        z = release_z if i == len(actions) - 1 else HEIGHT * (i + 0.5)
        body = spec.worldbody.add_body(
            name=f"block_{i}", pos=[action.x_cm / 100, action.y_cm / 100, z]
        )
        body.add_freejoint()
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=[WIDTHS[action.block] / 200, DEPTH / 2, HEIGHT / 2],
                      density=600, friction=[0.6, 0.005, 0.0001])
    model = spec.compile()
    return model, mujoco.MjData(model)


def release_height(actions, state, action):
    """Return the candidate centre height, or None if geometrically invalid."""
    xy = np.array([action.x_cm, action.y_cm]) / 100
    width = WIDTHS[action.block] / 100
    if state is None:
        if np.any(xy != 0):
            return None
        support_z = 0.0
    else:
        qpos, _ = state
        top = qpos[-1]
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, top[3:])
        rotation = rotation.reshape(3, 3)
        half = np.array([WIDTHS[actions[-1].block] / 200, DEPTH / 2, HEIGHT / 2])
        extent = np.abs(rotation) @ half
        if np.any(np.abs(xy - top[:2]) >= np.array([width, DEPTH]) / 2 + extent[:2]):
            return None
        support_z = top[2] + extent[2]

    return support_z + HEIGHT / 2 + 0.0001


def advance(actions, state, action, final=False, record=None):
    """Release one block and return the simulated state and any failure."""
    z = release_height(actions, state, action)
    if z is None:
        return None, "invalid_placement"
    model, data = build_model([*actions, action], z)
    poses = data.qpos.reshape(-1, 7)
    velocities = data.qvel.reshape(-1, 6)
    if state is not None:
        poses[:-1], velocities[:-1] = state
    mujoco.mj_forward(model, data)
    if record is not None:
        record(poses)
    start = poses.copy()
    holds = np.zeros(len(poses), dtype=int)
    limits = 0.5 * HEIGHT
    seconds = FINAL_SECONDS if final else PLACEMENT_SECONDS
    for _ in range(seconds * STATE_FPS):
        mujoco.mj_step(model, data, nstep=SUBSTEPS)
        if not np.isfinite(poses).all() or not np.isfinite(velocities).all():
            return None, "simulation_error"
        if record is not None:
            record(poses)
        shift = np.linalg.norm(poses[:, :3] - start[:, :3], axis=1)
        orientation = np.abs(np.sum(poses[:, 3:] * start[:, 3:], axis=1))
        moving = (shift > limits) | (orientation < math.cos(math.radians(15)))
        holds = np.where(moving, holds + 1, 0)
        if np.any(holds >= round(0.1 * STATE_FPS)):
            return None, "collapse"
    if np.any(np.diff(poses[:, 2]) < HEIGHT / 2):
        return None, "collapse"
    return (poses.copy(), velocities.copy()), None


def validate_target(target):
    points = np.asarray(target, dtype=float)
    if points.ndim == 1:
        points = np.column_stack((points, np.zeros(len(points))))
    if (points.ndim != 2 or points.shape[1] != 2 or not 4 <= len(points) <= 10
            or np.any(points[0] != 0) or not np.isfinite(points).all()):
        raise ValueError("Expected 4–10 finite offsets starting at the origin")
    return points


def read_target(request):
    if "target_xy_cm" in request:
        points = np.asarray(request["target_xy_cm"], dtype=float)
        if points.ndim != 2:
            raise ValueError("target_xy_cm must contain [x, y] pairs")
        return points
    return request["target_x_cm"]


def result(target, actions, state, status):
    points = validate_target(target)
    actual = np.empty((0, 2)) if state is None else 100 * state[0][:, :2]
    delta = actual[1:] - points[1:len(actual)]
    error = (np.abs(delta[:, 0]) if np.ndim(target) == 1
             else np.linalg.norm(delta, axis=1))
    complete = status == "complete"
    failed_layer = len(actions) + 1 if status not in ("complete", "incomplete") else None
    return dict(status=status, failed_layer=failed_layer,
                completed_layers=len(actions), target_layers=len(target),
                actions=[asdict(action) for action in actions],
                actual_x_cm=actual[:, 0].tolist(), actual_xy_cm=actual.tolist(),
                score=float(100 * np.maximum(0, 1 - error / TOLERANCE_CM).mean())
                if complete else 0.0,
                mean_error_cm=float(np.mean(error)) if complete else None)


def evaluate(target, plan, frames=None):
    """Replay a submitted plan in order; no unstable action can be undone."""
    validate_target(target)
    if len(plan) > len(target):
        raise ValueError("A plan cannot exceed the target layer count")
    accepted, state = [], None
    for action in plan:
        if (action.block not in WIDTHS or not math.isfinite(action.x_cm)
                or not math.isfinite(action.y_cm) or (np.ndim(target) == 1 and action.y_cm != 0)):
            return result(target, accepted, state, "invalid_placement")
        record = None if frames is None else lambda poses: frames.append(poses.tolist())
        next_state, failure = advance(accepted, state, action,
                                      final=len(accepted) + 1 == len(target), record=record)
        if failure:
            return result(target, accepted, state, failure)
        accepted.append(action)
        state = next_state
    status = "complete" if len(accepted) == len(target) else "incomplete"
    return result(target, accepted, state, status)


def plan_with_simulation(target):
    """Greedy baseline selecting the closest position with a stable rollout."""
    points = validate_target(target)
    shifts = [(i, 0) for i in range(-2, 3)]
    if np.ndim(target) == 2:
        shifts = [(i, j) for i, j in product(range(-2, 3), repeat=2) if i*i + j*j <= 4]
    actions, state = [], None
    for layer, (tx, ty) in enumerate(points):
        offsets = [(0, 0)] if layer == 0 else sorted(
            {(tx + dx, ty + dy) for dx, dy in shifts} | {(0, 0)},
            key=lambda xy: (math.dist(xy, (tx, ty)), xy),
        )
        for (x, y), block in product(offsets, reversed(WIDTHS)):
            action = Action(block, x, y)
            next_state, failure = advance(actions, state, action,
                                          final=layer + 1 == len(target))
            if failure is None:
                actions.append(action)
                state = next_state
                break
        else:
            break
    return actions


def generate_cases():
    """Create deterministic targets with a verified stable reference plan."""
    cases = []
    for layers, family in product(range(4, 7), ("straight", "offset", "turn")):
        offsets = {
            "straight": [0] * layers,
            "offset": list(range(layers)),
            "turn": [0, 1, 2, 1, 0, -1][:layers],
        }[family]
        for direction in ([1] if family == "straight" else [-1, 1]):
            target = [x * direction for x in offsets]
            plan = [Action("E", x) for x in target]
            reference = evaluate(target, plan)
            if reference["status"] != "complete" or reference["score"] < 90:
                raise RuntimeError(f"Reference did not meet the target: {target}, {reference}")
            cases.append(dict(id=f"{family}_{layers}_{direction:+d}", target_x_cm=target,
                              reference=reference))
    return cases


def benchmark(cases):
    reports = {}
    for name, planner in (
        ("center", lambda target: [Action("E", 0) for _ in target]),
        ("exact_target", lambda target: [Action("E", *xy) for xy in validate_target(target)]),
        ("simulation_greedy", plan_with_simulation),
    ):
        rows = [{"id": case["id"], **evaluate(target, planner(target))}
                for case in cases for target in [read_target(case)]]
        completed = [row for row in rows if row["status"] == "complete"]
        reports[name] = dict(
            stable_completion_rate=len(completed) / len(rows),
            collapse_rate=sum(row["status"] == "collapse" for row in rows) / len(rows),
            mean_score=float(np.mean([row["score"] for row in rows])),
            mean_completed_layers=float(np.mean([row["completed_layers"] for row in rows])),
            mean_error_cm=float(np.mean([row["mean_error_cm"] for row in completed]))
            if completed else None,
            cases=rows,
        )
    return reports


def stress_test(directions=("x",)):
    """Cross tower height, target geometry and prescribed block sequences."""
    rows = []
    for layers, step, family, direction in product(
        (5, 7, 10), (1, 2, 3, 4, 5, 6), ("offset", "turn"), directions,
    ):
        target = [step * (i if family == "offset" else min(i, layers - 1 - i))
                  for i in range(layers)]
        fields = {"target_x_cm": target}
        if len(directions) > 1:
            unit = {"x": (1, 0), "y": (0, 1), "diagonal": (2**-0.5, 2**-0.5)}[direction]
            fields = {"target_xy_cm": [[v * u for u in unit] for v in target]}
        points = validate_target(read_target(fields))
        patterns = {
            **{block: block * layers for block in WIDTHS},
            "wide_to_narrow": "".join("EDCBA"[4 * i // (layers - 1)] for i in range(layers)),
            "narrow_to_wide": "".join("ABCDE"[4 * i // (layers - 1)] for i in range(layers)),
            "alternating": "EAEAEAEAEA"[:layers],
        }
        for label, blocks in patterns.items():
            actions = [Action(block, *xy) for block, xy in zip(blocks, points)]
            outcome = evaluate(read_target(fields), actions)
            rows.append(dict(layer_count=layers, step_cm=step, family=family,
                             pattern=label, direction=direction, **fields,
                             planned_actions=[asdict(action) for action in actions], **outcome))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("generate")
    generate.add_argument("output", type=Path)
    evaluate_cmd = sub.add_parser("evaluate")
    evaluate_cmd.add_argument("input", type=Path)
    evaluate_cmd.add_argument("--replay", type=Path, help="write a standalone HTML replay")
    evaluate_cmd.add_argument("--planner", choices=("simulation", "predictor"), default="simulation")
    evaluate_cmd.add_argument("--checkpoint", type=Path, default=Path(__file__).resolve().parents[1]
                              / "weights" / "v2_distill_so2.pt")
    evaluate_cmd.add_argument("--device", default="cpu")
    evaluate_cmd.add_argument("--lambda", dest="risk_weight", type=float, default=0.5)
    bench = sub.add_parser("benchmark")
    bench.add_argument("input", type=Path)
    bench.add_argument("--out", type=Path)
    stress = sub.add_parser("stress", help="batch-test taller and more offset towers")
    stress.add_argument("output", type=Path)
    stress.add_argument("--xy", action="store_true", help="compare x, y and diagonal directions")
    args = parser.parse_args()
    if args.command == "generate":
        cases = generate_cases()
        args.output.write_text(json.dumps(cases, indent=2), encoding="utf-8")
        print(f"Wrote {len(cases)} verified targets to {args.output}")
    elif args.command == "evaluate":
        request = json.loads(args.input.read_text(encoding="utf-8-sig"))
        target = read_target(request)
        frames = [] if args.replay else None
        if "actions" in request:
            if args.planner == "predictor":
                parser.error("Remove explicit actions to let the predictor choose placements")
            actions = [Action(**action) for action in request["actions"]]
        elif args.planner == "predictor":
            try:
                from predictor_planner import plan
            except ModuleNotFoundError as exc:
                if exc.name != "torch":
                    raise
                parser.error("Predictor mode requires PyTorch in the active Python environment")
            if not 0 <= args.risk_weight <= 1:
                parser.error("--lambda must be between 0 and 1")
            actions, outcome = plan(target, args.checkpoint, args.device, frames,
                                    risk_weight=args.risk_weight)
        else:
            actions = plan_with_simulation(target)
        if args.planner == "simulation":
            outcome = evaluate(target, actions, frames)
        if args.replay:
            template = Path(__file__).with_name("replay.html").read_text(encoding="utf-8")
            points = validate_target(target).tolist()
            payload = dict(frames=frames, widths=[WIDTHS.get(a.block, 0) / 100 for a in actions],
                           depth=DEPTH, height=HEIGHT, fps=STATE_FPS, target=points,
                           score=outcome["score"], status=outcome["status"])
            summary = html.escape(
                f"目标偏移 {points} cm · 得分 {outcome['score']:.2f} · "
                f"已完成 {outcome['completed_layers']}/{len(target)} 层"
            )
            page = template.replace("/* REPLAY_DATA */", json.dumps(payload))
            page = page.replace("<!-- REPLAY_SUMMARY -->", summary)
            markers = "".join(
                f'<circle cx="{425 + (x + 0.5*y) * 9}" '
                f'cy="{455 - HEIGHT * (i + 0.5) * 900 - 2.52*y}" r="5"/>'
                for i, (x, y) in enumerate(points)
            )
            page = page.replace("<!-- TARGET_MARKERS -->", markers)
            args.replay.write_text(page, encoding="utf-8")
        print(json.dumps(outcome, indent=2))
    elif args.command == "stress":
        rows = stress_test(("x", "y", "diagonal") if args.xy else ("x",))
        args.output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"Wrote {len(rows)} runs to {args.output}")
        for layers in sorted({row["layer_count"] for row in rows}):
            for step in sorted({row["step_cm"] for row in rows}):
                group = [row for row in rows
                         if row["layer_count"] == layers and row["step_cm"] == step]
                counts = {status: sum(row["status"] == status for row in group)
                          for status in ("complete", "collapse", "invalid_placement", "simulation_error")}
                print(f"{layers:2d} layers | {step} cm/step | {counts}")
    else:
        cases = json.loads(args.input.read_text(encoding="utf-8-sig"))
        if not cases:
            parser.error("Benchmark input must contain at least one case")
        reports = benchmark(cases)
        if args.out:
            args.out.write_text(json.dumps(reports, indent=2), encoding="utf-8")
        print(json.dumps({name: {k: v for k, v in report.items() if k != "cases"}
                          for name, report in reports.items()}, indent=2))


if __name__ == "__main__":
    sys.modules["pipeline"] = sys.modules[__name__]
    main()
