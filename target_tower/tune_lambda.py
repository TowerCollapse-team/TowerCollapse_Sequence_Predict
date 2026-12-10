"""Generate a diverse target benchmark and tune the v2 risk weight."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from pipeline import Action, evaluate
from predictor_planner import ROOT, PredictorV2, plan


FAMILIES = {
    "straight": [(0, 0)],
    "x_offset": [(1, 0)],
    "y_offset": [(0, 1)],
    "diagonal": [(1, 1)],
    "return": [(1, 0), (-1, 0)],
    "corner": [(1, 0), (0, 1)],
    "zigzag": [(1, 1), (-1, 1), (1, -1)],
}
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)


def target_path(family, layers, magnitude, variant):
    directions = FAMILIES[family]
    point = np.zeros(2)
    target = [point.tolist()]
    for i in range(layers - 1):
        segment = (i % len(directions) if family == "zigzag"
                   else i * len(directions) // (layers - 1))
        dx, dy = directions[segment]
        if variant % 2:
            dx = -dx
        if variant >= 2:
            dy = -dy
        length = math.hypot(dx, dy) or 1
        point = point + magnitude * np.array([dx, dy]) / length
        target.append(point.round(3).tolist())
    return target


def generate_cases():
    cases = []
    for f, family in enumerate(FAMILIES):
        for variant in range(4):
            split = "development" if variant < 2 else "test"
            layers = 4 + (f + (0, 2, 4, 6)[variant]) % 7
            sizes = [
                "E" * layers,
                "".join("EDCBA"[4 * i // (layers - 1)] for i in range(layers)),
                "DDDDDDDDDD"[:layers],
            ]
            # Use the strongest offset with a verified, reasonably accurate reference.
            magnitudes = [0] if family == "straight" else (
                [2.5, 2, 1.5, 1, 0.5, 0.25, 0.125] if variant % 2
                else [1.5, 1, 0.5, 0.25, 0.125]
            )
            for magnitude in magnitudes:
                target = target_path(family, layers, magnitude, variant)
                references = []
                for blocks in sizes:
                    actions = [Action(block, *xy) for block, xy in zip(blocks, target)]
                    outcome = evaluate(target, actions)
                    if outcome["status"] == "complete" and outcome["mean_error_cm"] <= 0.75:
                        references.append(outcome)
                if references:
                    reference = min(references, key=lambda item: item["mean_error_cm"])
                    cases.append(dict(
                        id=f"{family}-{variant}", family=family, split=split,
                        layer_count=layers, target_xy_cm=target, step_cm=magnitude,
                        reference=dict(actions=reference["actions"],
                                       mean_error_cm=reference["mean_error_cm"]),
                    ))
                    break
            else:
                raise RuntimeError(f"No verified reference for {family}-{variant}")
    geometries = {
        split: {tuple(tuple(xy) for xy in c["target_xy_cm"]) for c in cases if c["split"] == split}
        for split in ("development", "test")
    }
    if geometries["development"] & geometries["test"]:
        raise RuntimeError("Identical targets appear in development and test")
    return cases


def metrics(rows):
    successes = [row for row in rows if row["status"] == "complete"]
    return dict(
        episodes=len(rows), successes=len(successes),
        collapses=sum(row["status"] == "collapse" for row in rows),
        other_failures=len(rows) - len(successes) - sum(row["status"] == "collapse" for row in rows),
        success_rate=len(successes) / len(rows),
        mean_error_cm=float(np.mean([row["total_error_cm"] / row["target_layers"]
                                    for row in successes])) if successes else None,
    )


def run_split(cases, predictor, weight):
    rows = []
    families = defaultdict(list)
    for case in cases:
        _, outcome = plan(case["target_xy_cm"], None, predictor.device,
                          risk_weight=weight, predictor=predictor)
        row = dict(id=case["id"], family=case["family"], **outcome)
        rows.append(row)
        families[case["family"]].append(row)
    return dict(risk_weight=weight, **metrics(rows),
                by_family={family: metrics(group) for family, group in families.items()}, cases=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=ROOT/"weights/v2_distill_so2.pt")
    parser.add_argument("--all-test-weights", action="store_true",
                        help="also report exploratory test runs for the other weights")
    args = parser.parse_args()
    cases = generate_cases()
    args.dataset.write_text(json.dumps(cases, indent=2), encoding="utf-8")
    predictor = PredictorV2(str(args.checkpoint), device="cpu")
    dev = [case for case in cases if case["split"] == "development"]
    test = [case for case in cases if case["split"] == "test"]
    development = []
    for weight in WEIGHTS:
        row = run_split(dev, predictor, weight)
        development.append(row)
        print(f"dev lambda={weight:g}: {row['successes']}/{row['episodes']}, "
              f"mean error = {row['mean_error_cm']}", flush=True)

    def selection_key(row):
        error = row["mean_error_cm"]
        return (-row["successes"], math.inf if error is None else error,
                abs(row["risk_weight"] - 0.5), row["risk_weight"])

    selected = min(development, key=selection_key)["risk_weight"]
    primary = {0.0, 0.5, selected}
    test_weights = WEIGHTS if args.all_test_weights else sorted(primary)
    testing = [run_split(test, predictor, weight) for weight in test_weights]
    for row in testing:
        if row["risk_weight"] not in primary:
            row["supplementary"] = True
        print(f"test lambda={row['risk_weight']:g}: {row['successes']}/{row['episodes']}, "
              f"mean error = {row['mean_error_cm']}", flush=True)
    args.report.write_text(json.dumps(dict(selected_lambda=selected, development=development,
                                            test=testing), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
