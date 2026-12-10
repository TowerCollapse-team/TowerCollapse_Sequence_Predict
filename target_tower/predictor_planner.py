"""Select placements with PredictorV2 and execute only the selected action."""

import sys
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np

from pipeline import (Action, DEPTH, FINAL_SECONDS, HEIGHT, PLACEMENT_SECONDS,
                      TOLERANCE_CM, WIDTHS, advance, release_height, result,
                      validate_target)

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "seqpred"), str(ROOT / "planner")]

from infer_api_v2 import PredictorV2
from risk import risk_score


def candidate_spec(actions, state, action, z):
    poses = [] if state is None else state[0].tolist()
    poses.append([action.x_cm / 100, action.y_cm / 100, z, 1, 0, 0, 0])
    return dict(
        blocks=[
            dict(dims=[WIDTHS[item.block] / 100, DEPTH, HEIGHT], pos=pose[:3],
                 quat_wxyz=pose[3:], layer=i)
            for i, (item, pose) in enumerate(zip([*actions, action], poses))
        ],
        density=600, friction=0.6, ground_friction=0.6, gravity=9.81, material="wood",
    )


def plan(target, checkpoint, device, frames=None, *, risk_weight=0.5, predictor=None):
    points = validate_target(target)
    if not 0 <= risk_weight <= 1:
        raise ValueError("lambda must be between 0 and 1")
    if predictor is None:
        predictor = PredictorV2(str(checkpoint), device=device)
    if device == "cpu":
        predictor.torch.set_num_threads(1)
    shifts = [(0, 0), (-1, 0), (1, 0)]
    if np.ndim(target) == 2:
        shifts += [(0, -1), (0, 1)]
    actions, state, trace = [], None, []
    status = "incomplete"
    attempted = None
    record = None if frames is None else lambda poses: frames.append(poses.tolist())
    for layer, (x, y) in enumerate(points, start=1):
        offsets = {(0, 0)} if layer == 1 else {(x + dx, y + dy) for dx, dy in shifts}
        candidates, specs = [], []
        for (cx, cy), block in product(sorted(offsets), WIDTHS):
            action = Action(block, cx, cy)
            z = release_height(actions, state, action)
            if z is not None:
                candidates.append(dict(action=action))
                specs.append(candidate_spec(actions, state, action, z))

        row = dict(layer=layer, model_scored=len(candidates), selected=None)
        trace.append(row)
        if not candidates:
            break

        final = layer == len(points)
        for candidate, prediction in zip(candidates, predictor.predict_batch(specs)):
            horizon = FINAL_SECONDS if final else PLACEMENT_SECONDS
            t = prediction["t"]
            index = min(int(np.searchsorted(t, horizon)), len(t) - 1)
            predicted_xy = 100 * prediction["pos"][index, :, :2]
            error = float(np.linalg.norm(predicted_xy - points[:layer], axis=1).mean())
            candidate.update(p_collapse=prediction["collapse"],
                             max_disp=prediction["max_disp_3s"], goal_error_cm=error,
                             prediction_time_s=float(t[index]))

        def cost(pair):
            risk, candidate = pair
            return risk_weight * risk + (1 - risk_weight) * min(
                candidate["goal_error_cm"] / TOLERANCE_CM, 1
            )

        reference = max(candidate["max_disp"] for candidate in candidates)
        scored = [(risk_score(c["p_collapse"], c["max_disp"], reference), c)
                  for c in candidates]
        risk, selected = min(scored, key=cost)
        attempted = selected["action"]
        row["selected"] = dict(
            **asdict(attempted), risk=risk, p_collapse=selected["p_collapse"],
            predicted_mean_error_cm=selected["goal_error_cm"],
            prediction_time_s=selected["prediction_time_s"], cost=cost((risk, selected)),
        )
        next_state, failure = advance(actions, state, attempted, final=final, record=record)
        row["execution"] = failure or "stable"
        if failure:
            status = failure
            break
        actions.append(attempted)
        attempted = None
        state = next_state
        if final:
            status = "complete"

    outcome = result(target, actions, state, status)
    outcome["predictor_trace"] = trace
    outcome["total_error_cm"] = (
        float(np.linalg.norm(100 * state[0][:, :2] - points, axis=1).sum())
        if status == "complete" else None
    )
    return [*actions, attempted] if attempted is not None else actions, outcome
