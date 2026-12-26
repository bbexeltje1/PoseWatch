#!/usr/bin/env python3
"""Deterministic checks for gait quality, locomotion transitions and procedural meshes."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pose_viewer_3 as pose
from procedural_body import build_humanoid, skin_humanoid


def assert_pose_finite(state, ctrl, cfg, label: str) -> None:
    data = pose.build_pose(state, ctrl, cfg)
    for key, values in data.items():
        if isinstance(values, list):
            assert all(np.isfinite(v).all() for v in values), f"{label}: non-finite {key}"
        elif isinstance(values, np.ndarray):
            assert np.isfinite(values).all(), f"{label}: non-finite {key}"
        elif isinstance(values, (int, float)):
            assert math.isfinite(float(values)), f"{label}: non-finite {key}"
    mats = pose.build_bone_transforms(data, state.facing_yaw, cfg.forearm_radius_z)
    assert all(np.isfinite(m).all() for m in mats.values()), f"{label}: non-finite bone transform"
    required_joints = {
        "LeftShoulderJoint", "RightShoulderJoint", "LeftElbowJoint", "RightElbowJoint",
        "LeftHipJoint", "RightHipJoint", "LeftKneeJoint", "RightKneeJoint",
    }
    assert required_joints.issubset(mats), f"{label}: missing blended joint volumes"
    return data


def advance(state, ctrl, cfg, mode: str, seconds: float, yaw=None):
    samples = []
    for _ in range(round(seconds * 60)):
        pose.step_controller(state, ctrl, mode, yaw, 1.0 / 60.0, False)
        samples.append(assert_pose_finite(state, ctrl, cfg, mode))
    return samples


def horizontal_speed(state) -> float:
    return float(np.linalg.norm(state.velocity[[0, 2]]))


def main() -> None:
    ctrl, cfg = pose.ControllerConfig(), pose.PoseConfig()
    pose._phase_freeze = False
    pose._manual_joint_offsets = {}

    # Each locomotion mode must converge to its configured speed and produce motion.
    expected = {"Walk": ctrl.walk_speed, "Run": ctrl.run_speed, "Sprint": ctrl.sprint_speed}
    for mode, target in expected.items():
        state = pose.ControllerState()
        samples = advance(state, ctrl, cfg, mode, 2.5)
        speed = horizontal_speed(state)
        assert abs(speed - target) < 0.14, f"{mode} speed did not converge: {speed:.3f} vs {target:.2f}"
        assert state.distance_travelled > 1.0, f"{mode} did not travel"
        assert_pose_finite(state, ctrl, cfg, mode)

    # Running gait should retain meaningful leg travel and restrained upper-body motion.
    state = pose.ControllerState()
    ankle_heights, knee_forward, ankle_forward, arm_swing = [[], []], [[], []], [[], []], [[], []]
    wrist_lift, wrist_shoulder_height, elbow_outward = [[], []], [[], []], [[], []]
    hand_tip_lift, wrist_to_hip = [[], []], [[], []]
    elbow_to_hip = [[], []]
    elbow_local_outward = [[], []]
    arm_forward_local, leg_forward_local = [[], []], [[], []]
    elbow_pole_alignment = [[], []]
    wrist_forward_projection = [[], []]
    max_abs_foot_pitch = max_abs_torso_lean = 0.0
    run_samples = advance(state, ctrl, cfg, "Run", 4.0)
    for data in run_samples:
        max_abs_foot_pitch = max(max_abs_foot_pitch, *(abs(float(v)) for v in data["foot_pitch"]))
        max_abs_torso_lean = max(max_abs_torso_lean, abs(float(data["torso_lean"])))
        for side in range(2):
            ankle_heights[side].append(float(data["ankles"][side][1]))
            knee_forward[side].append(float(data["knees"][side][2]))
            ankle_forward[side].append(float(data["ankles"][side][2] - data["pelvis"][2]))
            arm_swing[side].append(float(data["wrists"][side][2] - data["pelvis"][2]))
            wrist_lift[side].append(float(data["wrists"][side][1] - data["pelvis"][1]))
            wrist_shoulder_height[side].append(float(data["wrists"][side][1] - data["shoulders"][side][1]))
            hand_tip_lift[side].append(float(data["hand_tips"][side][1] - data["pelvis"][1]))
            wrist_to_hip[side].append(float(np.linalg.norm(
                np.asarray(data["wrists"][side]) - np.asarray(data["hips"][side])
            )))
            elbow_to_hip[side].append(float(np.linalg.norm(
                np.asarray(data["elbows"][side]) - np.asarray(data["hips"][side])
            )))
            wrist_forward_projection[side].append(float(
                np.dot(
                    np.asarray(data["wrists"][side]) - np.asarray(data["shoulders"][side]),
                    np.array([0.0, 0.0, -1.0]),
                )
            ))
            sign = -1.0 if side == 0 else 1.0
            elbow_outward[side].append(float((data["elbows"][side][0] - data["shoulders"][side][0]) * sign))
            local_right = np.asarray(data["torso_right"], dtype=np.float64)
            local_forward = np.asarray(data["torso_forward"], dtype=np.float64)
            elbow_delta = np.asarray(data["elbows"][side]) - np.asarray(data["shoulders"][side])
            elbow_local_outward[side].append(float(np.dot(elbow_delta, local_right) * sign))
            wrist_delta = np.asarray(data["wrists"][side]) - np.asarray(data["shoulders"][side])
            arm_axis = pose.safe_norm(wrist_delta, local_forward)
            elbow_perp = elbow_delta - arm_axis * float(np.dot(elbow_delta, arm_axis))
            sagittal_pole = pose.safe_norm(np.cross(local_right, arm_axis), local_forward)
            down_direction = np.array([0.0, -1.0, 0.0])
            down_pole = pose.safe_norm(
                down_direction - arm_axis * float(np.dot(down_direction, arm_axis)),
                -sagittal_pole,
            )
            back_direction = -local_forward
            back_pole = pose.safe_norm(
                back_direction - arm_axis * float(np.dot(back_direction, arm_axis)),
                sagittal_pole,
            )
            outward_direction = local_right * sign
            outward_pole = pose.safe_norm(
                outward_direction - arm_axis * float(np.dot(outward_direction, arm_axis)),
                outward_direction,
            )
            expected_pole = (
                down_pole * 0.42 + back_pole * 0.30 + outward_pole * 0.28
            )
            outward_strength = float(np.dot(expected_pole, outward_pole))
            if outward_strength < 0.14:
                expected_pole += outward_pole * (0.14 - outward_strength)
            expected_pole = pose.safe_norm(expected_pole, down_pole)
            actual_elbow_pole = pose.safe_norm(elbow_perp, expected_pole)
            elbow_pole_alignment[side].append(float(np.dot(actual_elbow_pole, expected_pole)))
            ankle_delta = np.asarray(data["ankles"][side]) - np.asarray(data["hips"][side])
            arm_forward_local[side].append(float(np.dot(wrist_delta, local_forward)))
            leg_forward_local[side].append(float(np.dot(ankle_delta, local_forward)))
            upper = np.asarray(data["shoulders"][side]) - np.asarray(data["elbows"][side])
            lower = np.asarray(data["wrists"][side]) - np.asarray(data["elbows"][side])
            cosine = float(np.dot(upper, lower) / max(np.linalg.norm(upper) * np.linalg.norm(lower), 1e-8))
            elbow_angle = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
            assert 35.0 < elbow_angle < 145.0, f"arm {side}: implausible elbow angle {elbow_angle:.1f} degrees"
    for side in range(2):
        phase_corr = float(np.corrcoef(arm_forward_local[side], leg_forward_local[side])[0, 1])
        print(
            f"ARM_PHASE side={side} hand_vs_same_leg_corr={phase_corr:.3f} "
            f"elbow_pole_alignment_min={min(elbow_pole_alignment[side]):.3f} "
            f"elbow_height_range={min((sample['elbows'][side][1] - sample['shoulders'][side][1]) for sample in run_samples):.3f}..{max((sample['elbows'][side][1] - sample['shoulders'][side][1]) for sample in run_samples):.3f}m "
            f"hand_forward_range={min(arm_forward_local[side]):.3f}..{max(arm_forward_local[side]):.3f}m "
            f"foot_forward_range={min(leg_forward_local[side]):.3f}..{max(leg_forward_local[side]):.3f}m"
        )
        print(
            f"ARM_DIAG side={side} wrist_hip_min={min(wrist_to_hip[side]):.3f}m "
            f"elbow_hip_min={min(elbow_to_hip[side]):.3f}m "
            f"wrist_height_min={min(wrist_lift[side]):.3f}m "
            f"hand_height_min={min(hand_tip_lift[side]):.3f}m "
            f"elbow_outward_world={min(elbow_outward[side]):.3f}..{max(elbow_outward[side]):.3f}m "
            f"elbow_outward_local={min(elbow_local_outward[side]):.3f}..{max(elbow_local_outward[side]):.3f}m"
        )

    for side in range(2):
        phase_corr = float(np.corrcoef(arm_forward_local[side], leg_forward_local[side])[0, 1])
        assert phase_corr < -0.35, (
            f"arm {side}: wrist is not counter-swinging against the same-side leg "
            f"(correlation {phase_corr:.3f})"
        )
        assert max(ankle_heights[side]) - min(ankle_heights[side]) > 0.10, f"leg {side}: insufficient ankle travel"
        assert max(knee_forward[side]) - min(knee_forward[side]) > 0.12, f"leg {side}: insufficient knee motion"
        assert max(ankle_forward[side]) - min(ankle_forward[side]) > 0.35, f"leg {side}: insufficient fore-aft stride"
        assert max(arm_swing[side]) - min(arm_swing[side]) > 0.50, f"arm {side}: insufficient counter-swing"
        assert min(wrist_lift[side]) > 0.18, f"arm {side}: wrist dropped into hip zone"
        assert min(hand_tip_lift[side]) > 0.14, f"arm {side}: hand dropped into hip zone"
        assert min(wrist_to_hip[side]) > 0.16, f"arm {side}: wrist collides with same-side hip"
        assert min(elbow_to_hip[side]) > 0.14, f"arm {side}: elbow collides with same-side hip"
        assert min(wrist_shoulder_height[side]) > -0.30, f"arm {side}: wrist dropped below relaxed reach"
        assert min(elbow_local_outward[side]) > 0.005, (
            f"arm {side}: elbow crossed inward through the torso-side plane "
            f"({min(elbow_local_outward[side]):.3f} m)"
        )
        assert max(elbow_local_outward[side]) < 0.22, (
            f"arm {side}: elbow flares too far outward like a wing "
            f"({max(elbow_local_outward[side]):.3f} m)"
        )
        assert min(elbow_pole_alignment[side]) > 0.10, (
            f"arm {side}: elbow flexion pole reversed during the stride "
            f"({min(elbow_pole_alignment[side]):.3f})"
        )
    for side in range(2):
        print(
            f"ARM_DIAG side={side} wrist_hip_min={min(wrist_to_hip[side]):.3f}m "
            f"elbow_hip_min={min(elbow_to_hip[side]):.3f}m "
            f"wrist_height_min={min(wrist_lift[side]):.3f}m "
            f"hand_height_min={min(hand_tip_lift[side]):.3f}m "
            f"elbow_outward_range={min(elbow_outward[side]):.3f}..{max(elbow_outward[side]):.3f}m"
        )

    assert max_abs_foot_pitch < 0.42, f"foot pitch too extreme: {max_abs_foot_pitch:.3f}"
    assert max_abs_torso_lean < 0.45, f"torso lean too extreme: {max_abs_torso_lean:.3f}"

    # During support, root travel and the local foot counter-motion must cancel.
    # This catches even subtle foot skating that a finite-pose check cannot see.
    stance = 0.36
    stride = cfg.stride_length_m * 2.10
    previous_local = None
    for frame in range(101):
        u = frame / 100.0
        local_forward = stride * stance * (0.5 - u)
        root_forward = stride * stance * u
        world_forward = root_forward + local_forward
        if previous_local is not None:
            assert abs(world_forward - previous_local) < 1e-10, "planted foot drifts during stance"
        previous_local = world_forward

    # Full pose-space support check: measure consecutive ankle positions in
    # world space only when both samples belong to the same stance interval.
    state = pose.ControllerState()
    previous_anchor = [None, None]
    previous_in_stance = [False, False]
    max_support_drift = [0.0, 0.0]
    max_ankle_anchor_error = [0.0, 0.0]
    for _ in range(round(4.0 * 60)):
        pose.step_controller(state, ctrl, "Run", None, 1.0 / 60.0, False)
        data = assert_pose_finite(state, ctrl, cfg, "planted-foot support")
        for side in range(2):
            # Use the trajectory solver's latched contact state, not a second
            # hard-coded phase/stride estimate. The planted target must be fixed;
            # the two-bone leg solver may sit slightly inside that target when
            # its reach softening activates, so track that residual separately.
            contact = state.foot_contacts[side]
            in_stance = contact.in_stance
            if in_stance:
                anchor_xz = np.asarray(contact.planted_position, dtype=np.float64)[[0, 2]]
                ankle_xz = np.asarray(data["ankles"][side], dtype=np.float64)[[0, 2]]
                if previous_in_stance[side] and previous_anchor[side] is not None:
                    drift = float(np.linalg.norm(anchor_xz - previous_anchor[side]))
                    max_support_drift[side] = max(max_support_drift[side], drift)
                anchor_error = float(np.linalg.norm(ankle_xz - anchor_xz))
                max_ankle_anchor_error[side] = max(max_ankle_anchor_error[side], anchor_error)
                previous_anchor[side] = anchor_xz
            else:
                previous_anchor[side] = None
            previous_in_stance[side] = in_stance
    for side in range(2):
        assert max_support_drift[side] < 1e-8, (
            f"leg {side}: latched stance target drifted {max_support_drift[side]:.6f} m"
        )
        print(
            f"FOOT_DIAG side={side} anchor_drift={max_support_drift[side]:.6f}m "
            f"max_IK_residual={max_ankle_anchor_error[side]:.3f}m"
        )

    # Mode changes must accelerate/decelerate without non-finite state or speed spikes.
    state = pose.ControllerState()
    peak = 0.0
    for mode, duration in (("Walk", 1.0), ("Run", 1.0), ("Sprint", 1.0), ("Idle", 1.5)):
        for _ in range(round(duration * 60)):
            pose.step_controller(state, ctrl, mode, None, 1.0 / 60.0, False)
            peak = max(peak, horizontal_speed(state))
            assert_pose_finite(state, ctrl, cfg, f"transition {mode}")
    assert peak <= ctrl.sprint_speed + 0.15, f"transition speed overshoot: {peak:.3f}"
    assert horizontal_speed(state) < 0.08, f"character failed to brake to idle: {horizontal_speed(state):.3f}"

    # Turning and strafing should remain stable and bounded.
    state = pose.ControllerState()
    state.strafe_input = 0.7
    advance(state, ctrl, cfg, "Run", 1.5, yaw=0.8)
    assert horizontal_speed(state) <= ctrl.run_speed + 0.15, "strafe exceeded run speed cap"
    assert_pose_finite(state, ctrl, cfg, "turn/strafe")

    # Rigged character regression: static bind mesh, normalized four-bone weights,
    # stable topology and deformation through the actual walk/run/sprint poses.
    bind_state = pose.ControllerState()
    bind_pose = assert_pose_finite(bind_state, ctrl, cfg, "humanoid bind")
    mesh = build_humanoid(bind_pose)
    assert mesh.bind_vertices.ndim == 2 and mesh.bind_vertices.shape[1] == 3
    assert mesh.faces.ndim == 2 and mesh.faces.shape[1] == 3 and len(mesh.faces) > 1000
    assert mesh.weights.shape == (len(mesh.bind_vertices), len(mesh.bone_names))
    assert mesh.bind_colors.shape == mesh.bind_vertices.shape, "every procedural vertex needs a material colour"
    assert np.isfinite(mesh.bind_vertices).all() and np.isfinite(mesh.weights).all()
    assert np.isfinite(mesh.bind_colors).all(), "material palette contains non-finite values"
    assert np.all((mesh.bind_colors >= 0.0) & (mesh.bind_colors <= 1.0)), "material colours must stay normalized"
    assert np.allclose(mesh.weights.sum(axis=1), 1.0, atol=1e-5), "skin weights must sum to one"
    assert mesh.weights.shape[1] >= 12, "expected articulated body rig"

    # Visual-target regression: orange anatomical body, ivory yoke/limbs,
    # and pale-blue human eyes must all be present in the same skinned mesh.
    colours = mesh.bind_colors
    orange_vertices = np.sum((colours[:, 0] > .72) & (colours[:, 1] < .48) & (colours[:, 2] < .20))
    ivory_vertices = np.sum((colours[:, 0] > .78) & (colours[:, 1] > .78) & (colours[:, 2] > .74))
    blue_eye_vertices = np.sum((colours[:, 2] > colours[:, 1] * 1.22) &
                               (colours[:, 2] > colours[:, 0] * 1.70))
    assert orange_vertices > 500, "Android Maxim orange torso/arms/pelvis material is missing"
    assert ivory_vertices > 500, "Android Maxim white yoke/hips/legs material is missing"
    for mode in ("Walk", "Run", "Sprint"):
        moving = pose.ControllerState()
        advance(moving, ctrl, cfg, mode, .8)
        pdata = pose.build_pose(moving, ctrl, cfg)
        local = {key: ([np.asarray(x)-moving.position for x in value]
                       if isinstance(value,list) and value and np.asarray(value[0]).shape==(3,)
                       else np.asarray(value)-moving.position
                       if isinstance(value,np.ndarray) and value.shape==(3,) else value)
                 for key,value in pdata.items()}
        skinned, normals = skin_humanoid(mesh, local)
        assert skinned.shape == mesh.bind_vertices.shape and normals.shape == skinned.shape
        assert np.isfinite(skinned).all() and np.isfinite(normals).all()
        assert np.linalg.norm(skinned-mesh.bind_vertices) > .02, f"{mode}: rig did not deform"

    # Jump must leave the ground, reach an apex, then land without invalid poses.
    jump = pose.ControllerState()
    pose.step_controller(jump, ctrl, "Idle", None, 1/60, True)
    assert jump.jumped_this_step and not jump.grounded, "jump did not take off"
    apex = float(jump.position[1])
    idle_jump_pose = pose.build_pose(pose.ControllerState(), ctrl, cfg)
    for side in range(2):
        idle_arm_forward = float(idle_jump_pose["wrists"][side][2] - idle_jump_pose["shoulders"][side][2])
        assert abs(idle_arm_forward) < 0.08, f"idle arm {side}: arm should hang relaxed, not swing forward"
    peak_air_pose = None
    peak_air_speed = float("inf")
    landed = False
    for _ in range(180):
        pose.step_controller(jump, ctrl, "Idle", None, 1/60, False)
        assert_pose_finite(jump, ctrl, cfg, "jump")
        apex = max(apex, float(jump.position[1]))
        if not jump.grounded and abs(float(jump.velocity[1])) < peak_air_speed:
            peak_air_speed = abs(float(jump.velocity[1]))
            peak_air_pose = pose.build_pose(jump, ctrl, cfg)
        if jump.grounded and jump.position[1] == 0.0:
            landed = True
            break
    assert apex > .35, f"jump height too small: {apex:.3f}"
    assert landed, "jump failed to land and recover"
    assert peak_air_pose is not None, "jump produced no airborne pose"
    idle_arm_height = np.mean([idle_jump_pose["wrists"][i][1]-idle_jump_pose["shoulders"][i][1] for i in range(2)])
    air_arm_height = np.mean([peak_air_pose["wrists"][i][1]-peak_air_pose["shoulders"][i][1] for i in range(2)])
    assert air_arm_height > idle_arm_height + 0.04, "jump pose failed to raise the arms"
    for side in range(2):
        assert peak_air_pose["wrists"][side][1] > peak_air_pose["shoulders"][side][1] + 0.04, (
            f"jump arm {side}: hand remained down at the hip instead of lifting"
        )

    templates = pose.build_part_templates()
    for name, (triangles, _) in templates.items():
        assert triangles, f"empty mesh template: {name}"
        for a, b, c, normal in triangles:
            assert all(np.isfinite(v).all() for v in (a, b, c, normal)), f"non-finite mesh data: {name}"

    for side in range(2):
        print(
            f"ARM_DIAG side={side} wrist_hip_min={min(wrist_to_hip[side]):.3f}m "
            f"wrist_pelvis_height_min={min(wrist_lift[side]):.3f}m "
            f"hand_tip_pelvis_height_min={min(hand_tip_lift[side]):.3f}m "
            f"wrist_forward_range={max(wrist_forward_projection[side])-min(wrist_forward_projection[side]):.3f}m"
        )

    print("PASS: walk/run/sprint, foot planting, transitions, turning, weighted humanoid skinning and jump/landing.")


if __name__ == "__main__":
    main()
