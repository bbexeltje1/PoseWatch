#!/usr/bin/env python3
"""Deterministic sanity checks for the procedural football locomotion pose."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pose_viewer_3 as pose


def main() -> None:
    ctrl = pose.ControllerConfig()
    cfg = pose.PoseConfig()
    state = pose.ControllerState()
    pose._phase_freeze = False
    pose._manual_joint_offsets = {}

    ankle_heights = [[], []]
    knee_forward = [[], []]
    arm_swing = [[], []]
    max_abs_foot_pitch = 0.0
    max_abs_torso_lean = 0.0
    for _ in range(240):
        pose.step_controller(state, ctrl, "Run", None, 1.0 / 60.0, False)
        data = pose.build_pose(state, ctrl, cfg)
        max_abs_foot_pitch = max(max_abs_foot_pitch, *(abs(float(v)) for v in data["foot_pitch"]))
        max_abs_torso_lean = max(max_abs_torso_lean, abs(float(data["torso_lean"])))
        for key in ("pelvis", "chest", "head", "hips", "knees", "ankles", "wrists"):
            values = data[key]
            if isinstance(values, list):
                assert all(np.isfinite(v).all() for v in values), f"non-finite {key}"
            else:
                assert np.isfinite(values).all(), f"non-finite {key}"
        for side in range(2):
            ankle_heights[side].append(float(data["ankles"][side][1]))
            knee_forward[side].append(float(data["knees"][side][2]))
            arm_swing[side].append(float(data["wrists"][side][2]))

    speed = float(np.linalg.norm(state.velocity[[0, 2]]))
    assert abs(speed - ctrl.run_speed) < 0.12, f"run speed did not converge: {speed:.3f}"
    for side in range(2):
        height_range = max(ankle_heights[side]) - min(ankle_heights[side])
        knee_range = max(knee_forward[side]) - min(knee_forward[side])
        arm_range = max(arm_swing[side]) - min(arm_swing[side])
        assert height_range > 0.10, f"leg {side} has insufficient ankle travel: {height_range:.3f}"
        assert knee_range > 0.12, f"leg {side} has insufficient knee motion: {knee_range:.3f}"
        assert arm_range > 0.08, f"arm {side} has insufficient counter-swing: {arm_range:.3f}"

    assert max_abs_foot_pitch < 0.42, f"foot pitch is too extreme: {max_abs_foot_pitch:.3f}"
    assert max_abs_torso_lean < 0.45, f"torso lean is too extreme: {max_abs_torso_lean:.3f}"

    templates = pose.build_part_templates()
    for name, (triangles, _) in templates.items():
        assert triangles, f"empty mesh template: {name}"
        for a, b, c, normal in triangles:
            assert all(np.isfinite(v).all() for v in (a, b, c, normal)), f"non-finite mesh data: {name}"

    mats = pose.build_bone_transforms(pose.build_pose(state, ctrl, cfg), state.facing_yaw, cfg.forearm_radius_z)
    assert all(np.isfinite(m).all() for m in mats.values()), "non-finite bone transform"
    print(f"PASS: stable run at {speed:.2f} m/s; restrained pose, mesh templates and bone transforms validate.")
    

if __name__ == "__main__":
    main()
