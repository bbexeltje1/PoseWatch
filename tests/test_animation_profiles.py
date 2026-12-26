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

    def test_world_space_stance_anchor_is_fixed_while_root_moves(self):
        contact = viewer.FootTrajectoryState()
        root = np.zeros(3, dtype=np.float64)
        velocity = np.array([0.0, 0.0, -2.0], dtype=np.float64)
        acceleration = np.zeros(3, dtype=np.float64)
        args = dict(
            velocity=velocity, acceleration=acceleration, yaw=0.0, turn_rate=0.0,
            speed=2.0, stance_fraction=0.62, stride_m=1.6, side_sign=-1.0,
            hip_offset=0.135, ankle_height_m=0.068, swing_height_m=0.18, grounded=True,
        )
        first, _, phase = viewer.sample_world_foot_target(
            contact, root_position=root, side_phase=0.10, **args
        )
        self.assertEqual(phase, "stance")
        anchor = first.copy()
        moved_root = np.array([0.0, 0.0, -0.20], dtype=np.float64)
        second, _, phase = viewer.sample_world_foot_target(
            contact, root_position=moved_root, side_phase=0.18, **args
        )
        self.assertEqual(phase, "stance")
        np.testing.assert_allclose(second, anchor, atol=1e-10)
        np.testing.assert_allclose(contact.planted_position, anchor, atol=1e-10)

    def test_stance_fraction_is_latched_until_the_foot_lifts(self):
        contact = viewer.FootTrajectoryState()
        root = np.zeros(3, dtype=np.float64)
        velocity = np.array([0.0, 0.0, -2.0], dtype=np.float64)
        args = dict(
            root_position=root, velocity=velocity, acceleration=np.zeros(3), yaw=0.0,
            turn_rate=0.0, speed=2.0, stride_m=1.6, side_sign=1.0, hip_offset=0.135,
            ankle_height_m=0.068, swing_height_m=0.18, grounded=True,
        )
        viewer.sample_world_foot_target(contact, side_phase=0.20, stance_fraction=0.62, **args)
        viewer.sample_world_foot_target(contact, side_phase=0.40, stance_fraction=0.40, **args)
        self.assertAlmostEqual(contact.stance_fraction, 0.62)
        self.assertTrue(contact.in_stance)

    def test_swing_uses_captured_hermite_target_and_lands_without_retargeting(self):
        contact = viewer.FootTrajectoryState()
        root = np.zeros(3, dtype=np.float64)
        velocity = np.array([0.0, 0.0, -2.0], dtype=np.float64)
        args = dict(
            root_position=root, velocity=velocity, acceleration=np.zeros(3), yaw=0.0,
            turn_rate=0.0, speed=2.0, stance_fraction=0.62, stride_m=1.6,
            side_sign=-1.0, hip_offset=0.135, ankle_height_m=0.068,
            swing_height_m=0.18, grounded=True,
        )
        initial, _, phase = viewer.sample_world_foot_target(contact, side_phase=0.0, **args)
        self.assertEqual(phase, "stance")
        for phase_step in (0.16, 0.32, 0.48, 0.60, 0.63):
            lift_off, _, phase = viewer.sample_world_foot_target(contact, side_phase=phase_step, **args)
        self.assertEqual(phase, "swing")
        np.testing.assert_allclose(contact.swing_start, initial, atol=1e-10)
        target = contact.swing_target.copy()
        mid, _, phase = viewer.sample_world_foot_target(contact, side_phase=0.81, **args)
        self.assertEqual(phase, "swing")
        self.assertGreater(float(mid[1]), 0.068 + 0.05)
        np.testing.assert_allclose(contact.swing_target, target, atol=1e-10)
        landed, _, phase = viewer.sample_world_foot_target(contact, side_phase=0.02, **args)
        self.assertEqual(phase, "stance")
        np.testing.assert_allclose(landed, target, atol=1e-10)

    def test_gait_stride_does_not_change_until_cycle_boundary(self):
        state = viewer.ControllerState()
        first = viewer.compute_gait_phase(state, 2.0)
        self.assertAlmostEqual(first, 0.0)
        state.distance_travelled = 0.8
        mid = viewer.compute_gait_phase(state, 3.0)
        self.assertAlmostEqual(mid, 0.4)
        self.assertAlmostEqual(state.gait_cycle_stride_m, 2.0)
        state.distance_travelled = 2.05
        after = viewer.compute_gait_phase(state, 3.0)
        self.assertAlmostEqual(state.gait_cycle_stride_m, 3.0)
        self.assertAlmostEqual(after, 0.05 / 3.0, places=6)

    def test_android_mesh_and_skin_weights_are_valid(self):
        pose = viewer.build_pose(viewer.ControllerState(), viewer.ControllerConfig(), viewer.PoseConfig())
        mesh = viewer.build_humanoid(pose)
        self.assertGreater(len(mesh.bind_vertices), 1000)
        self.assertEqual(mesh.faces.shape[1], 3)
        self.assertTrue(np.all(np.isfinite(mesh.bind_vertices)))
        self.assertTrue(np.all(np.isfinite(mesh.weights)))
        np.testing.assert_allclose(mesh.weights.sum(axis=1), 1.0, atol=1e-5)
        self.assertTrue(np.all((mesh.bind_colors >= 0.0) & (mesh.bind_colors <= 1.0)))

        # A limb must not borrow weights from the opposite side or the axial
        # torso chain. Cross-chain influences visibly stretch the skin when
        # the arms swing and the legs pass each other.
        names = list(mesh.bone_names)
        vertices = mesh.bind_vertices
        x, y = vertices[:, 0], vertices[:, 1]
        for sign, prefix in ((-1.0, "L"), (1.0, "R")):
            arm_mask = (y > 1.02) & (sign * x > 0.17)
            leg_mask = (y < 0.94) & (sign * x > 0.065)
            opposite = "R" if prefix == "L" else "L"
            own_arm = [
                i for i, name in enumerate(names)
                if name in {prefix + "_upperarm", prefix + "_forearm", prefix + "_hand"}
            ]
            opposite_arm = [
                i for i, name in enumerate(names)
                if name in {opposite + "_upperarm", opposite + "_forearm", opposite + "_hand"}
            ]
            opposite_leg = [
                i for i, name in enumerate(names)
                if name in {opposite + "_thigh", opposite + "_calf", opposite + "_foot"}
            ]
            self.assertGreater(int(np.count_nonzero(arm_mask)), 0)
            self.assertGreater(int(np.count_nonzero(leg_mask)), 0)
            self.assertGreater(
                float(mesh.weights[arm_mask][:, own_arm].sum(axis=1).mean()),
                0.20,
                f"{prefix} arm surface is not driven by its own arm chain",
            )
            self.assertLess(float(mesh.weights[arm_mask][:, opposite_arm].max()), 1e-6)
            self.assertLess(float(mesh.weights[leg_mask][:, opposite_leg].max()), 1e-6)

        # The ivory pelvis/hip/leg shells are separate surfaces. No vertex on
        # those panels may inherit an upper-arm, forearm or hand influence.
        colors = mesh.bind_colors
        ivory_mask = (
            (vertices[:, 1] > 0.72)
            & (vertices[:, 1] < 1.30)
            & (np.abs(x) > 0.08)
            & (colors[:, 0] > 0.35)
            & (colors[:, 1] > colors[:, 0] * 0.72)
            & (colors[:, 2] > colors[:, 0] * 0.72)
        )
        all_arm_ids = [
            i for i, name in enumerate(names)
            if name.endswith("_upperarm") or name.endswith("_forearm") or name.endswith("_hand")
        ]
        self.assertGreater(int(np.count_nonzero(ivory_mask)), 0)
        self.assertLess(
            float(mesh.weights[ivory_mask][:, all_arm_ids].max()),
            1e-6,
            "ivory hip/pelvis shells are being pulled by arm bones",
        )

        skinned, normals = viewer.skin_humanoid(mesh, pose)
        self.assertTrue(np.all(np.isfinite(skinned)))
        self.assertTrue(np.all(np.isfinite(normals)))

if __name__ == "__main__":
    unittest.main()
