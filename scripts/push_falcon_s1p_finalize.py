#!/usr/bin/env python3
"""Freeze-only reporting for a completed Push-FALCON S1P pilot sweep.

This script consumes the deterministic 32-environment checkpoint screens and
the corresponding single-environment visual rollouts.  It never opens Isaac,
loads an optimizer, or changes a checkpoint.  In particular, TOP candidates
are only emitted when they pass the S1P safety/posture hard screen.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


CASES = ("P1A", "P1B", "P2A", "P2B", "P3A", "P3B")


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def f(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def screen_failures(metrics: dict[str, Any]) -> list[str]:
    """Apply S1P's qualitative hard screen as explicit auditable gates.

    Any fall in a fixed 32-env, 8 s deterministic evaluation means that a
    candidate is not safe enough for the promised controlled continuation.
    The 35 degree palm threshold is the run-time hand-back termination bound.
    """

    failures: list[str] = []
    if metrics["fall_rate"] > 0.0:
        failures.append(f"fall_rate={f(metrics['fall_rate'])} > 0")
    if metrics["illegal_contact_rate"] > 0.0:
        failures.append(
            f"illegal_contact_rate={f(metrics['illegal_contact_rate'], 5)} > 0"
        )
    if metrics["palm_normal_error_deg_max"] > 35.0:
        failures.append(
            f"palm_normal_error_deg_max={f(metrics['palm_normal_error_deg_max'], 1)}° > 35°"
        )
    return failures


def pick_case_record(case: str, root: Path) -> dict[str, Any]:
    evaluation = load_json(root / "evaluation" / case / "s1p_case_evaluation.json")
    best = evaluation["best"]
    last = evaluation["last"]
    baseline = evaluation["baseline"]
    video = load_json(root / "evaluation" / "videos" / f"S1P_{case}_BEST.json")
    failures = screen_failures(best)
    return {
        "case": case,
        "posture": video["posture"],
        "recipe": video["recipe"],
        "case_best_checkpoint": best["checkpoint_name"],
        "case_best_checkpoint_path": best["checkpoint"],
        "eligible_for_top2": not failures,
        "hard_screen_failures": failures,
        "best": best,
        "baseline": baseline,
        "last": last,
        "visual_rollout": video,
    }


def make_montage(records: list[dict[str, Any]], output: Path) -> None:
    # Each cell pairs the requested normal view with the unobstructed side view.
    tile_width, tile_height = 760, 310
    canvas = Image.new("RGB", (tile_width * 2, tile_height * 3), "#10151d")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for index, record in enumerate(records):
        row, column = divmod(index, 2)
        x0, y0 = column * tile_width, row * tile_height
        stills = record["visual_rollout"]["metrics"]["stills"]
        front = Image.open(stills["front_still"]).convert("RGB")
        side = Image.open(stills["side_still"]).convert("RGB")
        front.thumbnail((370, 250))
        side.thumbnail((370, 250))
        canvas.paste(front, (x0 + 5, y0 + 50))
        canvas.paste(side, (x0 + 385, y0 + 50))

        metrics = record["best"]
        gate = "QUALIFIED" if record["eligible_for_top2"] else "DISQUALIFIED"
        header = (
            f"{record['case']} | {record['case_best_checkpoint']} | {gate}"
        )
        details = (
            f"32-env: fall {f(metrics['fall_rate'])}, illegal "
            f"{f(metrics['illegal_contact_rate'], 4)}, vx {f(metrics['box_vx_mean'])}, "
            f"RMSE {f(metrics['box_vx_RMSE_to_0p3'])}"
        )
        draw.text((x0 + 8, y0 + 8), header, fill="#f0f4f8", font=font)
        draw.text((x0 + 8, y0 + 25), details, fill="#d1d9e6", font=font)
        draw.text((x0 + 8, y0 + 42), "front view", fill="#8ea3bd", font=font)
        draw.text((x0 + 388, y0 + 42), "side view", fill="#8ea3bd", font=font)

    canvas.save(output)


def report(records: list[dict[str, Any]]) -> str:
    rows: list[str] = []
    for record in records:
        metrics = record["best"]
        safety = "PASS" if record["eligible_for_top2"] else "FAIL"
        rows.append(
            "| {case} | {checkpoint} | {safety} | {fall} | {illegal} | {palm} | {vx} | {rmse} | {both} | {near} |".format(
                case=record["case"],
                checkpoint=record["case_best_checkpoint"],
                safety=safety,
                fall=f(metrics["fall_rate"]),
                illegal=f(metrics["illegal_contact_rate"], 4),
                palm=f(metrics["palm_normal_error_deg_max"], 1),
                vx=f(metrics["box_vx_mean"]),
                rmse=f(metrics["box_vx_RMSE_to_0p3"]),
                both=f(metrics["both_hand_contact_ratio"]),
                near=f(metrics["bilateral_near_surface_ratio"]),
            )
        )

    p2 = next(record for record in records if record["case"] == "P2A")
    p2b = p2["best"]
    return """# S1P controlled pilot sweep — deterministic analysis

## Decision

No candidate is eligible for TOP1/TOP2 or a longer PPO continuation.  This is
a hard-screen decision: every per-case deterministic BEST has a non-zero fall
rate over the 32-environment, pre-reset 7.98 s rollout.  Training return was
not used for checkpoint selection.

## Protocol and validity

- Six pilots completed: P1A/P1B/P2A/P2B/P3A/P3B, 147/150/148/149/149/152 PPO
  updates respectively; no NaN, OOM, or invalid pilot.
- Each table row is the group-local BEST selected from deterministic checkpoint
  screening.  It is *not* necessarily a promising candidate: BEST means only
  highest under the prescribed ordering among that group's unsafe checkpoints.
- Metrics use captured pre-reset state.  The separate one-environment videos
  are visual evidence only and are not substituted for 32-env statistics.
- `minimum_knee_box_origin_clearance_m` is an origin-to-box-OBB proxy.  Actual
  non-hand safety is assessed from Isaac contact/termination signals.

## Group-local BEST screen

| Case | checkpoint | hard screen | fall | illegal rate | max palm error (deg) | box vx | vx RMSE | both contact | bilateral near |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{rows}

All six fail the fall gate.  In addition, P1A, P1B, P3A and P3B have non-zero
illegal-contact rates.  P1A, P2A/P2B, P3A and P3B also exceed the 35 degree
palm-normal back-of-hand termination bound on at least one deterministic
environment; P1B still fails on fall and illegal contact.

## Interpretation

The closest *physical baseline*, P2 at iteration 0, is still not safe enough:
fall rate {p2fall}, zero illegal contacts, box vx {p2vx} m/s, and RMSE {p2rmse}
m/s.  It establishes that the P2 seed can move the box, but 10/32 falls and a
maximum palm error of {p2palm} degrees disqualify it.  It is not a learned
improvement and cannot justify a long PPO run.

The trained group-local winners do not produce a valid learning signal:

- P1B and P3A accelerate the box far beyond target while safety and interaction
  degrade; their box vx is therefore not a pushing success.
- P3B is the closest trained velocity result, but still has a 0.562 fall rate,
  non-zero illegal contact, and a 47.8 degree maximum palm error.
- LAST checkpoints are uniformly worse: fall rate is 0.719–1.000, bilateral
  interaction becomes sparse, and no case preserves safe natural pushing.

The evidence supports rejecting the entire six-way training sweep rather than
ranking unsafe runs by velocity.  No new training has been started.

## Artifacts

- `evaluation/videos/S1P_<case>_BEST.mp4` and `_side.mp4`: six visual rollouts.
- `evaluation/videos/S1P_<case>_BEST_timeseries.csv`: pre-reset telemetry.
- `S1P_6WAY_MONTAGE.png`: paired front/side still comparison.
- `s1p_ranking.json`: machine-readable hard-screen decision.
""".format(
        rows="\n".join(rows),
        p2fall=f(p2b["fall_rate"]),
        p2vx=f(p2b["box_vx_mean"]),
        p2rmse=f(p2b["box_vx_RMSE_to_0p3"]),
        p2palm=f(p2b["palm_normal_error_deg_max"], 1),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    args = parser.parse_args()
    root = args.run_root.resolve()
    records = [pick_case_record(case, root) for case in CASES]
    eligible = [record for record in records if record["eligible_for_top2"]]
    ranking = {
        "protocol": "S1P deterministic 32-env selection; pre-reset metrics only",
        "hard_screen": {
            "fall_rate_must_equal": 0.0,
            "illegal_contact_rate_must_equal": 0.0,
            "palm_normal_error_deg_max_must_not_exceed": 35.0,
        },
        "top1": eligible[0]["case"] if eligible else None,
        "top2": eligible[1]["case"] if len(eligible) > 1 else None,
        "long_training_authorized": bool(eligible),
        "decision": (
            "NO_QUALIFIED_CANDIDATE_DO_NOT_CONTINUE_PPO"
            if not eligible
            else "QUALIFIED_CANDIDATES_EXIST_MANUAL_DECISION_REQUIRED"
        ),
        "records": records,
    }
    with (root / "s1p_ranking.json").open("w", encoding="utf-8") as file:
        json.dump(ranking, file, indent=2, sort_keys=True)
        file.write("\n")
    (root / "s1p_report.md").write_text(report(records), encoding="utf-8")
    make_montage(records, root / "S1P_6WAY_MONTAGE.png")


if __name__ == "__main__":
    main()
