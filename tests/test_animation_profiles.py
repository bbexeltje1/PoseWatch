import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import pose_viewer_3 as viewer


class AnimationProfileTests(unittest.TestCase):
    def test_profile_blending_interpolates_all_fields(self):
        walk = viewer.GaitProfile(stride_scale=1.0, arm_swing_scale=1.0)
        run = viewer.GaitProfile(stride_scale=1.4, arm_swing_scale=2.0)
        middle = viewer.blend_gait_profiles(walk, run, 0.5)
        self.assertAlmostEqual(middle.stride_scale, 1.2)
        self.assertAlmostEqual(middle.arm_swing_scale, 1.5)

    def test_preset_loads_controller_pose_and_animation_values(self):
        data = {
            "schemaVersion": 2,
            "controller": {"walkSpeedMetersPerSecond": 2.8},
            "pose": {"strideLengthMeters": 1.6, "armSwingInvert": False},
            "animations": {
                "transitions": {"walkToRunStartScale": 0.9},
                "gaits": {"run": {"strideScale": 1.42, "stepHeightScale": 1.1}},
            },
            "manualJointOffsets": {"knees[0]": [0.01, 0.02, 0.03]},
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            old_dir = viewer.VIEWER_DIR
            try:
                viewer.VIEWER_DIR = Path(temp_dir)
                (Path(temp_dir) / "pose_preset.json").write_text(json.dumps(data), encoding="utf-8")
                ctrl = viewer.ControllerConfig()
                pose = viewer.PoseConfig()
                warnings = viewer.load_preset_if_present(ctrl, pose)
            finally:
                viewer.VIEWER_DIR = old_dir

        self.assertEqual(warnings, [])
        self.assertAlmostEqual(ctrl.walk_speed, 2.8)
        self.assertAlmostEqual(pose.stride_length_m, 1.6)
        self.assertFalse(pose.arm_swing_invert)
        self.assertAlmostEqual(pose.animations.walk_to_run_start_scale, 0.9)
        self.assertAlmostEqual(pose.animations.gaits["run"].stride_scale, 1.42)
        self.assertEqual(viewer._manual_joint_offsets["knees[0]"], [0.01, 0.02, 0.03])

    def test_legacy_schema_one_preset_still_loads(self):
        data = {"schemaVersion": 1, "pose": {"strideLengthMeters": 1.55}}
        with tempfile.TemporaryDirectory() as temp_dir:
            old_dir = viewer.VIEWER_DIR
            try:
                viewer.VIEWER_DIR = Path(temp_dir)
                (Path(temp_dir) / "pose_preset.json").write_text(json.dumps(data), encoding="utf-8")
                pose = viewer.PoseConfig()
                warnings = viewer.load_preset_if_present(viewer.ControllerConfig(), pose)
            finally:
                viewer.VIEWER_DIR = old_dir
        self.assertEqual(warnings, [])
        self.assertAlmostEqual(pose.stride_length_m, 1.55)
        self.assertIn("run", pose.animations.gaits)

    def test_cplusplus_overrides_can_layer_on_preset_config(self):
        base_ctrl = viewer.ControllerConfig(walk_speed=2.8)
        base_pose = viewer.PoseConfig(stride_length_m=1.6)
        ctrl, pose, report = viewer.parse_cpp_overrides(
            "config.walkSpeedMetersPerSecond = 3.2; config.strideLengthMeters = 1.8;",
            base_ctrl,
            base_pose,
        )
        self.assertTrue(report.ok)
        self.assertAlmostEqual(ctrl.walk_speed, 3.2)
        self.assertAlmostEqual(pose.stride_length_m, 1.8)

    def test_step_height_setting_changes_the_foot_trajectory(self):
        ctrl = viewer.ControllerConfig()
        state = viewer.ControllerState()
        state.velocity = np.array([0.0, 0.0, -ctrl.walk_speed], dtype=np.float64)
        state.walking = True
        state.distance_travelled = 0.65
        normal = viewer.build_pose(state, ctrl, viewer.PoseConfig())
        high_step_config = viewer.PoseConfig(step_height_m=0.36)
        high_step = viewer.build_pose(state, ctrl, high_step_config)
        normal_height = max(float(point[1]) for point in normal["ankles"])
        high_height = max(float(point[1]) for point in high_step["ankles"])
        self.assertGreater(high_height, normal_height + 0.05)

    def test_pose_solver_returns_finite_joints_for_each_gait(self):
        ctrl = viewer.ControllerConfig()
        cfg = viewer.PoseConfig()
        cases = (
            ("walk", True, False, ctrl.walk_speed),
            ("run", False, False, ctrl.run_speed),
            ("sprint", False, True, ctrl.sprint_speed),
        )
        for name, walking, sprinting, speed in cases:
            state = viewer.ControllerState()
            state.velocity = np.array([0.0, 0.0, -speed], dtype=np.float64)
            state.walking = walking
            state.sprinting = sprinting
            pose = viewer.build_pose(state, ctrl, cfg)
            for key in ("pelvis", "knees", "ankles", "elbows", "wrists"):
                values = np.asarray(pose[key], dtype=np.float64)
                self.assertTrue(np.all(np.isfinite(values)), f"non-finite {key} in {name} gait")


if __name__ == "__main__":
    unittest.main()
