from __future__ import annotations
#!/usr/bin/env python3
"""
Fast GPU-accelerated Character Pose, Skeleton & Mesh Viewer (Pygame + PyOpenGL).

Controls:
  RMB / MMB drag : Orbit camera
  Mouse wheel    : Zoom
  Shift+LMB drag : Select & drag joint (green highlight)
  Mouse wheel*   : Adjust selected joint depth while dragging/selected
  Backspace      : Clear selected joint offset (Shift+Backspace clears all)
  T              : Freeze / Unfreeze gait phase
  [ / ]          : Scrub gait phase backward / forward
  1 / 2 / 3 / 4  : Idle / Walk / Run / Sprint
  Space          : Jump
  G              : Toggle Active-Ragdoll / Stumble tension impulse
  Q / E          : Yaw left / right
  P              : Pause / Resume
  M              : Toggle Mesh
  W              : Toggle Wireframe
  S              : Toggle Skeleton
  C              : Toggle Capsule & Grid
  H              : Toggle on-screen controls HUD
  R              : Reset character state
  L              : Paste or load C++ file
  F9             : Export pose_preset.json & last_loaded_overrides.cpp
"""

import argparse
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pygame
from pygame.locals import DOUBLEBUF, OPENGL, RESIZABLE
from OpenGL.GL import (
    GL_BLEND,
    GL_COLOR_BUFFER_BIT,
    GL_COLOR_MATERIAL,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_TEST,
    GL_FILL,
    GL_FRONT_AND_BACK,
    GL_LIGHT0,
    GL_LIGHTING,
    GL_LINE,
    GL_LINES,
    GL_LINEAR,
    GL_MODELVIEW,
    GL_MODELVIEW_MATRIX,
    GL_NORMALIZE,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_POSITION,
    GL_PROJECTION,
    GL_PROJECTION_MATRIX,
    GL_QUADS,
    GL_RGBA,
    GL_SMOOTH,
    GL_SRC_ALPHA,
    GL_TEXTURE_2D,
    GL_TEXTURE_MAG_FILTER,
    GL_TEXTURE_MIN_FILTER,
    GL_TRIANGLES,
    GL_UNSIGNED_BYTE,
    GL_VIEWPORT,
    glBegin,
    glBindTexture,
    glBlendFunc,
    glClear,
    glClearColor,
    glColor3f,
    glColor4f,
    glDeleteTextures,
    glDisable,
    glEnable,
    glEnd,
    glGenTextures,
    glGetDoublev,
    glGetIntegerv,
    glLightfv,
    glLineWidth,
    glLoadIdentity,
    glMatrixMode,
    glMultMatrixf,
    glNormal3f,
    glOrtho,
    glPolygonMode,
    glPopMatrix,
    glPushMatrix,
    glShadeModel,
    glTexCoord2f,
    glTexImage2D,
    glTexParameteri,
    glTranslatef,
    glVertex2f,
    glVertex3f,
    glViewport,
)
from OpenGL.GLU import (
    GLU_FILL,
    GLU_SMOOTH,
    gluLookAt,
    gluNewQuadric,
    gluPerspective,
    gluProject,
    gluQuadricDrawStyle,
    gluQuadricNormals,
    gluSphere,
    gluUnProject,
)

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, scrolledtext
except Exception:  # pragma: no cover
    tk = None
    filedialog = None
    messagebox = None
    scrolledtext = None

VIEWER_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(VIEWER_DIR / "tools"))
from procedural_body import build_humanoid, skin_humanoid  # noqa: E402

EMBEDDED_CPP_DEFAULT = r"""
// Paste CharacterController.cpp, CharacterPose.cpp, or CharacterProceduralMesh.cpp here.
config.radiusMeters = 0.34;
config.standingHeightMeters = 1.82;
config.walkSpeedMetersPerSecond = 2.1;
config.runSpeedMetersPerSecond = 4.2;
config.sprintSpeedMetersPerSecond = 6.2;
config.strideLengthMeters = 1.35;
config.stepHeightMeters = 0.18;
config.torsoLeanScale = 0.36;
config.armSwingScale = 0.95;
config.pelvisBobMeters = 0.032;
config.idlePelvisLiftMeters = 0.015;
config.idleKneeBendBias = 0.08;
config.idleElbowFlex = 0.22;
config.kneePoleSide = 0.0;
constexpr double kCharacterHandTipForearmFraction = 0.24;
constexpr double kCharacterHandTipForwardOffsetMeters = 0.0;
constexpr float kForearmBoneRadiusZ = 0.050F;
"""


@dataclass
class ControllerConfig:
    radius_m: float = 0.34
    standing_height_m: float = 1.82
    room_half_extent_m: float = 8.0
    walk_speed: float = 2.1
    run_speed: float = 4.2
    sprint_speed: float = 6.2
    ground_accel: float = 20.0
    braking: float = 18.0
    air_accel: float = 5.0
    ground_friction: float = 4.5
    air_drag: float = 0.35
    gravity: float = 19.62
    jump_speed: float = 6.6
    jump_buffer_s: float = 0.12
    coyote_time_s: float = 0.10
    turn_speed: float = 2.2


@dataclass
class GaitProfile:
    """Shape controls for one gait; shared IK and mesh remain unchanged."""

    stride_scale: float = 1.0
    stance_scale: float = 1.0
    step_height_scale: float = 1.0
    knee_lift_scale: float = 1.0
    arm_swing_scale: float = 1.0
    elbow_flex_radians: float = 0.44
    torso_lean_scale: float = 1.0
    torso_twist_scale: float = 1.0
    pelvis_bob_scale: float = 1.0
    swing_lift_exponent: float = 0.72
    heel_lift_exponent: float = 0.72


def default_gait_profiles() -> Dict[str, GaitProfile]:
    """Neutral profiles retain the tuned PoseWatch gait until edited."""
    return {
        "idle": GaitProfile(elbow_flex_radians=0.22, step_height_scale=0.0),
        "walk": GaitProfile(elbow_flex_radians=0.44),
        "run": GaitProfile(elbow_flex_radians=0.90),
        "sprint": GaitProfile(elbow_flex_radians=0.94),
    }


@dataclass
class AnimationConfig:
    walk_to_run_start_scale: float = 0.85
    run_to_sprint_start_offset: float = 0.20
    gaits: Dict[str, GaitProfile] = field(default_factory=default_gait_profiles)

@dataclass
class PoseConfig:
    animations: AnimationConfig = field(default_factory=AnimationConfig)
    stride_length_m: float = 1.35
    step_height_m: float = 0.18
    stance_fraction: float = 0.62
    double_support_fraction: float = 0.18
    leg_stride_scale: float = 1.0
    arm_swing_scale: float = 0.95
    knee_flex_scale: float = 1.0
    elbow_flex_scale: float = 1.0
    pelvis_bob_m: float = 0.032
    torso_lean_scale: float = 0.36
    hand_tip_forearm_fraction: float = 0.30
    hand_tip_forward_offset_m: float = 0.0
    forearm_radius_z: float = 0.050
    idle_pelvis_lift_m: float = 0.015
    idle_knee_bend_bias: float = 0.08
    idle_elbow_flex: float = 0.22
    knee_pole_side: float = 0.0
    arm_swing_invert: bool = True
    flip_arms: bool = False
    show_mesh_override: Optional[bool] = None
    show_skel_override: Optional[bool] = None
    show_caps_override: Optional[bool] = None


@dataclass
class FootTrajectoryState:
    """Latched world-space stance and predicted swing state for one foot."""

    initialized: bool = False
    in_stance: bool = True
    last_side_phase: float = 0.0
    stance_fraction: float = 0.62
    planted_position: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    planted_yaw: float = 0.0
    swing_start: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    swing_target: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    swing_start_yaw: float = 0.0
    swing_target_yaw: float = 0.0
    swing_stride_m: float = 1.0
    swing_stance_fraction: float = 0.62
    settling: bool = False
    settle_start: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    settle_target: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    settle_start_yaw: float = 0.0
    settle_target_yaw: float = 0.0
    settle_start_time: float = 0.0


@dataclass
class ControllerState:
    position: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    acceleration: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    facing_yaw: float = 0.0
    grounded: bool = True
    walking: bool = False
    sprinting: bool = False
    distance_travelled: float = 0.0
    jump_buffer_rem: float = 0.0
    time_since_grounded: float = 0.0
    jumped_this_step: bool = False
    land_impact: float = 0.0
    relax_timer: float = 0.0
    stumble_active: bool = False
    stumble_time: float = 0.0
    lean_spring: float = 0.0
    lean_vel: float = 0.0
    side_lean_spring: float = 0.0
    side_lean_vel: float = 0.0
    strafe_input: float = 0.0
    turn_rate: float = 0.0
    simulation_time: float = 0.0
    gait_cycle_start_distance: float = 0.0
    gait_cycle_stride_m: float = 0.0
    gait_cycle_initialized: bool = False
    foot_contacts: List[FootTrajectoryState] = field(default_factory=lambda: [FootTrajectoryState(), FootTrajectoryState()])


@dataclass
class ParseReport:
    ok: bool
    matched: List[str]
    warnings: List[str]
    errors: List[str]

    def summary(self) -> str:
        tag = "ERR" if self.errors else ("WARN" if self.warnings else "OK")
        if self.errors:
            return f"[{tag}] {self.errors[0]}"
        if self.warnings:
            return f"[{tag}] {len(self.matched)} params | {self.warnings[0]}"
        return f"[{tag}] {len(self.matched)} params loaded"


JOINT_KEYS = (
    "pelvis",
    "spine_01",
    "spine_02",
    "chest",
    "hips",
    "knees",
    "ankles",
    "toes",
    "clavicles",
    "shoulders",
    "elbows",
    "wrists",
)
_selected_joint: Optional[str] = None
_manual_joint_offsets: Dict[str, List[float]] = {}
_drag_active: bool = False
_drag_depth_win: float = 0.5
_last_projected_joints: Dict[str, Tuple[float, float, float]] = {}
_phase_freeze: bool = False
_phase_override: float = 0.72


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)



def blend_gait_profiles(a: GaitProfile, b: GaitProfile, weight: float) -> GaitProfile:
    """Blend every gait control without switching pose solvers."""
    t = clamp(weight, 0.0, 1.0)
    values = {
        name: getattr(a, name) + (getattr(b, name) - getattr(a, name)) * t
        for name in GaitProfile.__dataclass_fields__
    }
    return GaitProfile(**values)


def compute_gait_phase(state: ControllerState, requested_stride_m: float, forced_phase: Optional[float] = None) -> float:
    """Latch stride length for the active left-right cycle; retune only at its wrap."""
    if forced_phase is not None:
        return wrap_unit(forced_phase)
    requested_stride_m = max(float(requested_stride_m), 0.1)
    travelled = max(0.0, float(state.distance_travelled))
    if not state.gait_cycle_initialized:
        state.gait_cycle_initialized = True
        state.gait_cycle_stride_m = requested_stride_m
        completed = math.floor(travelled / requested_stride_m)
        state.gait_cycle_start_distance = completed * requested_stride_m
    else:
        active_stride = max(state.gait_cycle_stride_m, 0.1)
        distance_in_cycle = travelled - state.gait_cycle_start_distance
        if distance_in_cycle < -1e-6:
            state.gait_cycle_start_distance = travelled
            state.gait_cycle_stride_m = requested_stride_m
            distance_in_cycle = 0.0
        if distance_in_cycle >= active_stride:
            completed = math.floor(distance_in_cycle / active_stride)
            state.gait_cycle_start_distance += completed * active_stride
            state.gait_cycle_stride_m = requested_stride_m
    return wrap_unit((travelled - state.gait_cycle_start_distance) / max(state.gait_cycle_stride_m, 0.1))


def predict_foot_landing(
    root: np.ndarray, velocity: np.ndarray, acceleration: np.ndarray, yaw: float, turn_rate: float,
    speed: float, stride_m: float, stance_fraction: float, side_sign: float, hip_offset: float, ankle_height_m: float
) -> Tuple[np.ndarray, float]:
    """Predict touchdown from root travel, bounded acceleration, and future heading."""
    swing_distance = max(0.0, stride_m * (1.0 - stance_fraction))
    swing_time = swing_distance / max(speed, 0.35)
    horizontal_velocity = np.array([velocity[0], 0.0, velocity[2]], dtype=np.float64)
    horizontal_acceleration = np.array([acceleration[0], 0.0, acceleration[2]], dtype=np.float64)
    acceleration_lead = 0.5 * horizontal_acceleration * swing_time * swing_time
    max_acceleration_lead = max(0.02, stride_m * 0.22)
    lead_length = float(np.linalg.norm(acceleration_lead))
    if lead_length > max_acceleration_lead:
        acceleration_lead *= max_acceleration_lead / lead_length
    predicted_root = root + horizontal_velocity * swing_time + acceleration_lead
    predicted_yaw = wrap_angle(yaw + clamp(turn_rate, -3.0, 3.0) * swing_time)
    future_forward = np.array([math.sin(predicted_yaw), 0.0, -math.cos(predicted_yaw)])
    future_right = np.array([math.cos(predicted_yaw), 0.0, math.sin(predicted_yaw)])
    target = (
        predicted_root + future_forward * (0.5 * stride_m * stance_fraction)
        + future_right * (side_sign * hip_offset) + np.array([0.0, ankle_height_m, 0.0])
    )
    return target, predicted_yaw



def sample_foot_swing(foot_state: FootTrajectoryState, side_phase: float, swing_height_m: float) -> Tuple[np.ndarray, float]:
    stance = foot_state.swing_stance_fraction
    t = clamp((side_phase - stance) / max(1.0 - stance, 1e-5), 0.0, 1.0)
    t2, t3 = t * t, t * t * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h01 = -2.0 * t3 + 3.0 * t2
    target = foot_state.swing_start * h00 + foot_state.swing_target * h01
    target[1] += max(0.0, swing_height_m) * 16.0 * t2 * (1.0 - t) * (1.0 - t)
    yaw_delta = wrap_angle(foot_state.swing_target_yaw - foot_state.swing_start_yaw)
    swing_yaw = wrap_angle(foot_state.swing_start_yaw + yaw_delta * smoothstep(0.0, 1.0, t))
    return target, swing_yaw

def sample_world_foot_target(
    foot_state: FootTrajectoryState, root_position: np.ndarray, velocity: np.ndarray, acceleration: np.ndarray,
    yaw: float, turn_rate: float, speed: float, side_phase: float, stance_fraction: float, stride_m: float,
    side_sign: float, hip_offset: float, ankle_height_m: float, swing_height_m: float, grounded: bool = True,
    simulation_time: float = 0.0,
) -> Tuple[np.ndarray, float, str]:
    """Sample a latched world-space stance point or zero-tangent Hermite swing path."""
    root = np.asarray(root_position, dtype=np.float64)
    velocity = np.asarray(velocity, dtype=np.float64)
    acceleration = np.asarray(acceleration, dtype=np.float64)
    phase = wrap_unit(side_phase)
    yaw = wrap_angle(float(yaw))
    forward = np.array([math.sin(yaw), 0.0, -math.cos(yaw)])
    right = np.array([math.cos(yaw), 0.0, math.sin(yaw)])

    if not grounded:
        foot_state.initialized = False
        foot_state.settling = False
        return root + right * (side_sign * hip_offset) + np.array([0.0, ankle_height_m + 0.12, 0.0]), yaw, "air"

    if speed < 0.08:
        resting = root + right * (side_sign * hip_offset) + forward * (side_sign * 0.055)
        resting += np.array([0.0, ankle_height_m, 0.0])
        if not foot_state.settling:
            if foot_state.initialized and foot_state.in_stance:
                current_position = foot_state.planted_position.copy()
                current_yaw = foot_state.planted_yaw
            elif foot_state.initialized:
                current_position, current_yaw = sample_foot_swing(
                    foot_state, foot_state.last_side_phase, swing_height_m
                )
            else:
                current_position = resting.copy()
                current_yaw = yaw
            foot_state.settling = True
            foot_state.settle_start = current_position
            foot_state.settle_target = resting.copy()
            foot_state.settle_start_yaw = current_yaw
            foot_state.settle_target_yaw = yaw
            foot_state.settle_start_time = simulation_time
        settle_t = clamp((simulation_time - foot_state.settle_start_time) / 0.14, 0.0, 1.0)
        settle_weight = smoothstep(0.0, 1.0, settle_t)
        settled_position = foot_state.settle_start * (1.0 - settle_weight) + foot_state.settle_target * settle_weight
        yaw_delta = wrap_angle(foot_state.settle_target_yaw - foot_state.settle_start_yaw)
        settled_yaw = wrap_angle(foot_state.settle_start_yaw + yaw_delta * settle_weight)
        if settle_t >= 1.0:
            foot_state.initialized = False
            foot_state.settling = False
        return settled_position, settled_yaw, "settle"

    if foot_state.settling:
        foot_state.settling = False
        foot_state.initialized = False

    if foot_state.initialized:
        previous = foot_state.last_side_phase
        wrapped_forward = phase < previous - 0.5
        scrubbed_backward = phase < previous - 1e-4 and not wrapped_forward
        scrubbed_forward = phase - previous > 0.45
        if scrubbed_backward or scrubbed_forward:
            foot_state.initialized = False

    if not foot_state.initialized:
        foot_state.initialized = True
        foot_state.stance_fraction = clamp(stance_fraction, 0.32, 0.82)
        foot_state.last_side_phase = phase
        foot_state.in_stance = phase < foot_state.stance_fraction
        foot_state.planted_yaw = yaw
        if foot_state.in_stance:
            u = phase / max(foot_state.stance_fraction, 1e-5)
            foot_state.planted_position = (
                root + right * (side_sign * hip_offset)
                + forward * (stride_m * foot_state.stance_fraction * (0.5 - u))
                + np.array([0.0, ankle_height_m, 0.0])
            )
        else:
            foot_state.swing_stance_fraction = foot_state.stance_fraction
            foot_state.swing_stride_m = stride_m
            foot_state.swing_start = (
                root - forward * (0.5 * stride_m * foot_state.stance_fraction)
                + right * (side_sign * hip_offset) + np.array([0.0, ankle_height_m, 0.0])
            )
            foot_state.swing_start_yaw = yaw
            foot_state.swing_target, foot_state.swing_target_yaw = predict_foot_landing(
                root, velocity, acceleration, yaw, turn_rate, speed, stride_m,
                foot_state.stance_fraction, side_sign, hip_offset, ankle_height_m
            )
    else:
        previous = foot_state.last_side_phase
        if phase < previous - 0.5:
            foot_state.in_stance = True
            foot_state.planted_position = foot_state.swing_target.copy()
            foot_state.planted_yaw = foot_state.swing_target_yaw
            foot_state.stance_fraction = clamp(stance_fraction, 0.32, 0.82)
        elif foot_state.in_stance and phase >= foot_state.stance_fraction:
            foot_state.in_stance = False
            foot_state.swing_start = foot_state.planted_position.copy()
            foot_state.swing_start_yaw = foot_state.planted_yaw
            foot_state.swing_stride_m = stride_m
            foot_state.swing_stance_fraction = foot_state.stance_fraction
            foot_state.swing_target, foot_state.swing_target_yaw = predict_foot_landing(
                root, velocity, acceleration, yaw, turn_rate, speed, foot_state.swing_stride_m,
                foot_state.swing_stance_fraction, side_sign, hip_offset, ankle_height_m
            )
        foot_state.last_side_phase = phase

    if foot_state.in_stance:
        return foot_state.planted_position.copy(), foot_state.planted_yaw, "stance"

    target, swing_yaw = sample_foot_swing(foot_state, phase, swing_height_m)
    return target, swing_yaw, "swing"

def soft_limit(val: float, limit: float, softness: float = 0.22) -> float:
    if limit <= 1e-6:
        return 0.0
    s = abs(val) / limit
    if s <= 1.0 - softness:
        return val
    sign = 1.0 if val >= 0.0 else -1.0
    excess = max(0.0, s - (1.0 - softness))
    curved = (1.0 - softness) + softness * (1.0 - math.exp(-excess * 3.2))
    return sign * limit * min(curved, 1.08)


def _strip_cpp_comments_and_strings(text: str) -> str:
    no_block = re.sub(r"/\*.*?\*/", " ", text, flags=re.DOTALL)
    no_line = re.sub(r"//[^\n]*", " ", no_block)
    return re.sub(r'"(?:\\.|[^"\\])*"', '""', no_line)


def parse_cpp_overrides(
    cpp_text: str,
    base_ctrl: Optional[ControllerConfig] = None,
    base_pose: Optional[PoseConfig] = None,
) -> Tuple[ControllerConfig, PoseConfig, ParseReport]:
    ctrl = ControllerConfig(**vars(base_ctrl)) if base_ctrl is not None else ControllerConfig()
    pose = PoseConfig(**vars(base_pose)) if base_pose is not None else PoseConfig()
    matched: List[str] = []
    warnings: List[str] = []
    errors: List[str] = []

    if not cpp_text.strip():
        errors.append("C++ input is empty.")
        return ctrl, pose, ParseReport(False, matched, warnings, errors)

    scan = _strip_cpp_comments_and_strings(cpp_text)
    for open_ch, close_ch, label in (("{", "}", "braces"), ("(", ")", "parentheses")):
        depth = 0
        for ch in scan:
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth < 0:
                    errors.append(f"Unmatched '{close_ch}' ({label}).")
                    break
        if depth > 0:
            errors.append(f"Unclosed '{open_ch}' ({label}).")

    bad_num = re.findall(
        r"\b([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:NAN|NaN|nan|INFINITY|Inf|inf)\b",
        scan,
    )
    if bad_num:
        errors.append(f"Non-finite assignment: {', '.join(sorted(set(bad_num))[:4])}")

    patterns: Dict[str, Tuple[str, str, float, float]] = {
        "radiusMeters": ("ctrl", "radius_m", 0.05, 2.0),
        "standingHeightMeters": ("ctrl", "standing_height_m", 0.5, 4.0),
        "roomHalfExtentMeters": ("ctrl", "room_half_extent_m", 1.0, 5000.0),
        "walkSpeedMetersPerSecond": ("ctrl", "walk_speed", 0.0, 20.0),
        "runSpeedMetersPerSecond": ("ctrl", "run_speed", 0.0, 30.0),
        "sprintSpeedMetersPerSecond": ("ctrl", "sprint_speed", 0.0, 40.0),
        "groundAccelerationMetersPerSecondSquared": ("ctrl", "ground_accel", 0.0, 200.0),
        "brakingMetersPerSecondSquared": ("ctrl", "braking", 0.0, 200.0),
        "airControlAccelerationMetersPerSecondSquared": ("ctrl", "air_accel", 0.0, 100.0),
        "groundFrictionPerSecond": ("ctrl", "ground_friction", 0.0, 50.0),
        "airDragPerSecond": ("ctrl", "air_drag", 0.0, 20.0),
        "gravityMetersPerSecondSquared": ("ctrl", "gravity", 0.0, 100.0),
        "jumpSpeedMetersPerSecond": ("ctrl", "jump_speed", 0.0, 40.0),
        "turnSpeedRadiansPerSecond": ("ctrl", "turn_speed", 0.0, 100.0),
        "strideLengthMeters": ("pose", "stride_length_m", 0.1, 5.0),
        "stepHeightMeters": ("pose", "step_height_m", 0.0, 1.5),
        "stanceFraction": ("pose", "stance_fraction", 0.05, 0.99),
        "doubleSupportFraction": ("pose", "double_support_fraction", 0.0, 0.8),
        "legStrideScale": ("pose", "leg_stride_scale", 0.05, 4.0),
        "armSwingScale": ("pose", "arm_swing_scale", 0.0, 4.0),
        "kneeFlexScale": ("pose", "knee_flex_scale", 0.2, 3.0),
        "elbowFlexScale": ("pose", "elbow_flex_scale", 0.2, 3.0),
        "pelvisBobMeters": ("pose", "pelvis_bob_m", 0.0, 0.5),
        "torsoLeanScale": ("pose", "torso_lean_scale", 0.0, 1.5),
        "kCharacterHandTipForearmFraction": ("pose", "hand_tip_forearm_fraction", 0.0, 2.0),
        "kCharacterHandTipForwardOffsetMeters": ("pose", "hand_tip_forward_offset_m", -1.0, 1.0),
        "idlePelvisLiftMeters": ("pose", "idle_pelvis_lift_m", -0.25, 0.35),
        "idleKneeBendBias": ("pose", "idle_knee_bend_bias", -1.0, 1.0),
        "idleElbowFlex": ("pose", "idle_elbow_flex", -1.0, 2.5),
        "kneePoleSide": ("pose", "knee_pole_side", -2.5, 2.5),
        "kForearmBoneRadiusZ": ("pose", "forearm_radius_z", 0.005, 0.5),
    }

    for cpp_name, (target, attr, lo, hi) in patterns.items():
        m = re.search(rf"\b{re.escape(cpp_name)}\b\s*=\s*([+-]?\d+(?:\.\d+)?)[fF]?", scan)
        if not m:
            continue
        val = float(m.group(1))
        if not math.isfinite(val):
            errors.append(f"{cpp_name} is not finite.")
            continue
        if val < lo or val > hi:
            warnings.append(f"{cpp_name} clamped to [{lo:g}, {hi:g}].")
            val = clamp(val, lo, hi)
        if target == "ctrl":
            setattr(ctrl, attr, val)
        else:
            setattr(pose, attr, val)
        matched.append(f"{cpp_name}={val:g}")

    if ctrl.walk_speed > ctrl.run_speed:
        warnings.append("walkSpeed > runSpeed.")
    if ctrl.run_speed > ctrl.sprint_speed:
        warnings.append("runSpeed > sprintSpeed.")
    if not matched:
        warnings.append("No overrides matched; defaults kept.")

    flag_patterns = {
        "armSwingInvert": "arm_swing_invert",
        "flipArms": "flip_arms",
        "invertArms": "arm_swing_invert",
        "showMesh": "show_mesh_override",
        "showSkeleton": "show_skel_override",
        "showCapsule": "show_caps_override",
    }
    for cpp_name, attr in flag_patterns.items():
        m = re.search(rf"\b{re.escape(cpp_name)}\b\s*=\s*(true|false|0|1)\b", scan, re.IGNORECASE)
        if not m:
            continue
        val = m.group(1).lower() in ("true", "1")
        setattr(pose, attr, val)
        matched.append(f"{cpp_name}={val}")

    return ctrl, pose, ParseReport(len(errors) == 0, matched, warnings, errors)


def smoothstep(e0: float, e1: float, x: float) -> float:
    if e1 <= e0:
        return 1.0 if x >= e1 else 0.0
    t = clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def wrap_unit(x: float) -> float:
    r = x - math.floor(x)
    return r + 1.0 if r < 0.0 else r


def wrap_angle(rad: float) -> float:
    tau = 2.0 * math.pi
    r = math.fmod(rad + math.pi, tau)
    if r < 0.0:
        r += tau
    return r - math.pi


def safe_norm(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if (math.isfinite(n) and n > 1e-10) else fallback.copy()


def cubic_hermite(p0: float, p1: float, m0: float, m1: float, t: float) -> float:
    t = clamp(t, 0.0, 1.0)
    t2 = t * t
    t3 = t2 * t
    return (
        (2.0 * t3 - 3.0 * t2 + 1.0) * p0
        + (t3 - 2.0 * t2 + t) * m0
        + (-2.0 * t3 + 3.0 * t2) * p1
        + (t3 - t2) * m1
    )


def fit_two_bone_target(root: np.ndarray, target: np.ndarray, l1: float, l2: float) -> np.ndarray:
    delta = target - root
    dist = float(np.linalg.norm(delta))
    direction = safe_norm(delta, np.array([0.0, -1.0, 0.0]))
    min_d = abs(l1 - l2) + 1e-5
    max_d = max(min_d, l1 + l2 - 1e-5)
    return root + direction * clamp(dist, min_d, max_d)


def solve_two_bone_middle(
    root: np.ndarray, target: np.ndarray, l1: float, l2: float, bend_dir: np.ndarray
) -> np.ndarray:
    delta = target - root
    dist = clamp(float(np.linalg.norm(delta)), abs(l1 - l2) + 1e-5, l1 + l2 - 1e-5)
    direction = safe_norm(delta, np.array([0.0, -1.0, 0.0]))
    along = (l1 * l1 - l2 * l2 + dist * dist) / (2.0 * dist)
    height = math.sqrt(max(l1 * l1 - along * along, 0.0))
    bend = bend_dir - direction * float(np.dot(bend_dir, direction))
    if float(np.linalg.norm(bend)) < 1e-8:
        fb = np.array([0.0, 1.0, 0.0]) if abs(direction[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        bend = fb - direction * float(np.dot(fb, direction))
    bend = safe_norm(bend, np.array([1.0, 0.0, 0.0]))
    return root + direction * along + bend * height


def solve_two_bone_ozz(
    root: np.ndarray,
    target: np.ndarray,
    l1: float,
    l2: float,
    hinge_axis: np.ndarray,
    pole_dir: np.ndarray,
    soften_ratio: float = 0.96,
    weight: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    axis = safe_norm(hinge_axis, np.array([1.0, 0.0, 0.0]))
    delta = target - root
    raw_dist = float(np.linalg.norm(delta))
    reach_dir = safe_norm(delta, np.array([0.0, -1.0, 0.0]))

    max_reach = max(1e-4, l1 + l2 - 1e-4)
    min_reach = abs(l1 - l2) + 1e-4
    soft_start = max_reach * clamp(soften_ratio, 0.5, 0.995)

    if raw_dist > soft_start:
        excess = raw_dist - soft_start
        span = max(1e-4, max_reach - soft_start)
        soft_dist = soft_start + span * (1.0 - math.exp(-excess / (span * 0.45)))
    else:
        soft_dist = raw_dist
    dist = clamp(soft_dist, min_reach, max_reach)
    soft_target = root + reach_dir * dist

    pole_proj = pole_dir - axis * float(np.dot(pole_dir, axis))
    bend_dir = safe_norm(pole_proj, np.array([0.0, 0.0, -1.0]))

    along = (l1 * l1 - l2 * l2 + dist * dist) / (2.0 * dist)
    mid_h = math.sqrt(max(l1 * l1 - along * along, 0.0))
    ik_mid = root + reach_dir * along + bend_dir * mid_h

    if weight < 1.0:
        t_frac = l1 / max(l1 + l2, 1e-5)
        straight_mid = root + (soft_target - root) * t_frac
        mid = straight_mid * (1.0 - weight) + ik_mid * weight
    else:
        mid = ik_mid
    return mid, soft_target


# Running keeps a substantial support phase; flight and toe-off are restrained for a grounded feel.
# Smooth swing recovery avoids exaggerated knee snaps and excessive heel lift.
def gait_subphase_curves(
    side_phase: float, stance: float, run_blend: float, sprint_blend: float, profile: GaitProfile
) -> Tuple[float, float, float, float, float]:
    stance = clamp(stance, 0.25, 0.85)
    if side_phase < stance:
        u = side_phase / max(stance, 1e-5)
        push = smoothstep(0.56, 1.0, u)
        foot_fwd_norm = 0.5 - u
        load_dip = math.sin(math.pi * clamp(u / 0.45, 0.0, 1.0)) * (0.008 + 0.010 * run_blend)
        ankle_lift_m = 0.055 - load_dip + push * (0.035 + 0.035 * sprint_blend)
        swing_flex = 0.10 * push * (0.45 + 0.45 * run_blend)
        toe_off = push
        pitch_rad = (
            (1.0 - smoothstep(0.0, 0.18, u)) * 0.16
            - smoothstep(0.20, 0.55, u) * 0.035
            - push * (0.30 + 0.075 * sprint_blend)
        )
        return foot_fwd_norm, ankle_lift_m, swing_flex, toe_off, pitch_rad

    u = (side_phase - stance) / max(1.0 - stance, 1e-5)
    lift_exp = clamp(profile.swing_lift_exponent, 0.2, 2.0)
    heel_exp = clamp(profile.heel_lift_exponent, 0.2, 2.0)
    tuck_env = math.sin(math.pi * (u ** lift_exp))
    drive_env = smoothstep(0.15, 0.85, u)
    foot_fwd_norm = cubic_hermite(-0.5, 0.5, -1.05, -0.82, u)
    heel_raise = (0.045 + 0.070 * run_blend + 0.085 * sprint_blend) * profile.knee_lift_scale * math.sin(math.pi * (u ** heel_exp))
    knee_arc = (0.045 + 0.105 * run_blend + 0.135 * sprint_blend) * profile.knee_lift_scale * tuck_env
    ankle_lift_m = 0.055 + heel_raise + knee_arc * 0.45
    swing_flex = clamp(tuck_env * (0.68 + 0.16 * run_blend + 0.14 * sprint_blend) + 0.10 * drive_env, 0.0, 1.0)
    toe_off = max(0.0, 1.0 - u * 2.2)
    pitch_rad = (
        (1.0 - smoothstep(0.0, 0.35, u)) * 0.12
        + tuck_env * 0.12 + smoothstep(0.70, 1.0, u) * 0.10
    )
    return foot_fwd_norm, ankle_lift_m, swing_flex, toe_off, pitch_rad


def rot_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = safe_norm(axis, np.array([0.0, 1.0, 0.0]))
    c, s = math.cos(angle), math.sin(angle)
    x, y, z = axis
    return np.array(
        [
            [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
            [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
            [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
        ],
        dtype=np.float64,
    )


def orientation_from_bone_axis(axis_val: np.ndarray, preferred_forward: np.ndarray) -> np.ndarray:
    y_axis = safe_norm(axis_val, np.array([0.0, 1.0, 0.0]))
    z_axis = -preferred_forward - y_axis * float(np.dot(-preferred_forward, y_axis))
    if float(np.linalg.norm(z_axis)) < 1e-8:
        hint = np.array([1.0, 0.0, 0.0])
        hint -= y_axis * float(np.dot(hint, y_axis))
        if float(np.linalg.norm(hint)) < 1e-8:
            hint = np.array([0.0, 0.0, 1.0])
            hint -= y_axis * float(np.dot(hint, y_axis))
        z_axis = np.cross(hint, y_axis)
    z_axis = safe_norm(z_axis, np.array([0.0, 0.0, 1.0]))
    x_axis = safe_norm(np.cross(y_axis, z_axis), np.array([1.0, 0.0, 0.0]))
    z_axis = safe_norm(np.cross(x_axis, y_axis), z_axis)
    return np.column_stack([x_axis, y_axis, z_axis])


def make_transform(pos: np.ndarray, rot: np.ndarray, scale: np.ndarray) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = rot * scale[None, :]
    m[:3, 3] = pos
    return m


def _step_spring(val: float, vel: float, target: float, stiffness: float, damping: float, dt: float) -> Tuple[float, float]:
    force = (target - val) * stiffness - vel * damping
    vel += force * dt
    val += vel * dt
    return val, vel


def step_controller(
    state: ControllerState,
    cfg: ControllerConfig,
    mode: str,
    yaw_override: Optional[float],
    dt: float,
    jump_trigger: bool,
) -> None:
    dt = clamp(dt, 0.0, 0.1)
    if dt <= 0.0:
        return
    was_grounded = state.grounded
    state.simulation_time += dt
    prev_vy = float(state.velocity[1])
    state.jumped_this_step = False

    if jump_trigger:
        state.jump_buffer_rem = cfg.jump_buffer_s
    else:
        state.jump_buffer_rem = max(0.0, state.jump_buffer_rem - dt)
    if yaw_override is not None:
        state.facing_yaw = wrap_angle(yaw_override)

    yaw = state.facing_yaw
    forward = np.array([math.sin(yaw), 0.0, -math.cos(yaw)], dtype=np.float64)
    right = np.array([math.cos(yaw), 0.0, math.sin(yaw)], dtype=np.float64)
    walk, run, sprint = mode == "Walk", mode == "Run", mode == "Sprint"
    has_move = walk or run or sprint
    target_speed = cfg.walk_speed if walk else (cfg.sprint_speed if sprint else (cfg.run_speed if run else 0.0))
    target_vel = (forward if has_move else np.zeros(3)) * target_speed
    if has_move and abs(state.strafe_input) > 1e-4:
        target_vel += right * (target_speed * 0.62 * clamp(state.strafe_input, -1.0, 1.0))
        target_len = float(np.linalg.norm(target_vel))
        if target_len > target_speed:
            target_vel *= target_speed / target_len

    prev_vel = state.velocity.copy()
    horiz = np.array([state.velocity[0], 0.0, state.velocity[2]])
    if has_move:
        accel = cfg.ground_accel if state.grounded else cfg.air_accel
        err = target_vel - horiz
        ln = float(np.linalg.norm(err))
        if ln > 1e-12:
            horiz += err * min(1.0, accel * dt / ln)
    else:
        braking = cfg.braking if state.grounded else cfg.air_accel
        ln = float(np.linalg.norm(horiz))
        if ln > 1e-12:
            horiz -= horiz * min(1.0, braking * dt / ln)
        horiz *= math.exp(-(cfg.ground_friction if state.grounded else cfg.air_drag) * dt)
    state.velocity[0], state.velocity[2] = horiz[0], horiz[2]

    if state.grounded:
        state.time_since_grounded = 0.0
    else:
        state.time_since_grounded += dt

    if state.jump_buffer_rem > 0.0 and (state.grounded or state.time_since_grounded <= cfg.coyote_time_s):
        state.velocity[1] = cfg.jump_speed
        state.grounded = False
        state.time_since_grounded = cfg.coyote_time_s + dt
        state.jump_buffer_rem = 0.0
        state.jumped_this_step = True
        state.relax_timer = 0.25

    state.velocity[1] -= cfg.gravity * dt
    prev_pos = state.position.copy()
    state.position = state.position + state.velocity * dt

    if state.position[1] <= 0.0 and state.velocity[1] <= 0.0:
        if not was_grounded and prev_vy < -1.5:
            state.land_impact = clamp((-prev_vy - 1.5) / 8.5, 0.0, 1.0)
            state.relax_timer = 0.35
        state.position[1] = state.velocity[1] = 0.0
        state.grounded = True
        state.time_since_grounded = 0.0
    else:
        state.grounded = False

    if state.jumped_this_step or (not was_grounded and state.grounded):
        for foot_contact in state.foot_contacts:
            foot_contact.initialized = False
            foot_contact.settling = False

    state.land_impact *= math.exp(-11.0 * dt)
    state.relax_timer = max(0.0, state.relax_timer - dt)
    if state.stumble_active:
        state.stumble_time += dt

    travelled = state.position - prev_pos
    state.distance_travelled += math.hypot(travelled[0], travelled[2])
    state.acceleration = (state.velocity - prev_vel) / dt
    horiz_speed = math.hypot(state.velocity[0], state.velocity[2])
    state.walking = has_move and walk and horiz_speed > 0.1
    state.sprinting = has_move and sprint and horiz_speed > cfg.run_speed + 0.2

    lat_acc = float(np.dot(state.acceleration, right)) if state.grounded else 0.0
    signed_forward_accel = float(np.dot(state.acceleration, forward)) if state.grounded else 0.0
    turn_bank = state.turn_rate * horiz_speed / max(cfg.gravity, 1.0)
    target_lean = clamp(signed_forward_accel / max(cfg.ground_accel, 1.0), -1.0, 1.0) * 0.10
    target_side = clamp(
        (lat_acc / max(cfg.ground_accel, 1.0)) * 0.15
        + state.strafe_input * 0.11
        + turn_bank * 0.12,
        -0.24,
        0.24,
    )
    state.lean_spring, state.lean_vel = _step_spring(state.lean_spring, state.lean_vel, target_lean, 76.0, 15.0, dt)
    state.side_lean_spring, state.side_lean_vel = _step_spring(
        state.side_lean_spring, state.side_lean_vel, target_side, 76.0, 15.0, dt
    )


def _apply_joint_offsets(pose_dict: Dict[str, object], offsets: Dict[str, List[float]], weight: float = 1.0) -> None:
    if not offsets or weight <= 0.0:
        return
    for name, delta in offsets.items():
        d = np.asarray(delta, dtype=np.float64) * weight
        if "[" in name and name.endswith("]"):
            k, rest = name[:-1].split("[", 1)
            idx = int(rest)
            if k in pose_dict and isinstance(pose_dict[k], list) and idx < len(pose_dict[k]):
                pose_dict[k][idx] = np.asarray(pose_dict[k][idx], dtype=np.float64) + d
        elif name in pose_dict:
            pose_dict[name] = np.asarray(pose_dict[name], dtype=np.float64) + d


def build_pose(state: ControllerState, ctrl: ControllerConfig, cfg: PoseConfig) -> Dict[str, object]:
    feet = state.position.copy()
    speed = math.hypot(state.velocity[0], state.velocity[2])
    walk_spd = max(ctrl.walk_speed, 0.1)
    run_spd = max(ctrl.run_speed, walk_spd + 0.1)
    sprint_spd = max(ctrl.sprint_speed, run_spd)

    run_blend = 0.0 if state.walking else smoothstep(
        walk_spd * cfg.animations.walk_to_run_start_scale, run_spd, speed
    )
    sprint_blend = smoothstep(
        min(run_spd + cfg.animations.run_to_sprint_start_offset, sprint_spd), sprint_spd, speed
    ) if state.sprinting else 0.0
    gait_activity = smoothstep(0.05, 0.30, speed)
    air_blend = 0.0 if state.grounded else 1.0
    profiles = cfg.animations.gaits
    idle_profile = GaitProfile(**vars(profiles.get("idle", GaitProfile())))
    idle_profile.elbow_flex_radians = cfg.idle_elbow_flex
    walk_profile = profiles.get("walk", GaitProfile())
    run_profile = profiles.get("run", GaitProfile())
    sprint_profile = profiles.get("sprint", run_profile)
    profile = blend_gait_profiles(idle_profile, walk_profile, gait_activity)
    profile = blend_gait_profiles(profile, run_profile, run_blend)
    profile = blend_gait_profiles(profile, sprint_profile, sprint_blend)
    jump_rise = air_blend * smoothstep(0.0, 2.0, state.velocity[1])
    jump_apex = air_blend * (1.0 - clamp(abs(float(state.velocity[1])) / 2.8, 0.0, 1.0))

    stumble_env = 0.0
    stumble_impulse = 0.0
    if state.stumble_active:
        stumble_env = clamp(state.stumble_time / 1.4, 0.0, 1.0)
        stumble_impulse = math.sin(state.stumble_time * 7.5) * 0.16 * stumble_env

    # One gait cycle is a full left-right pair. Scale stride with speed so cadence
    # stays human (roughly 120 steps/min walking, 175 running, 195 sprinting)
    # instead of accelerating the legs into a rapid shuffle at higher speeds.
    stride_factor = 1.55 + 0.55 * run_blend + 0.70 * sprint_blend
    eff_stride = cfg.stride_length_m * stride_factor * profile.stride_scale
    min_walk_stance = 0.5 + 0.5 * cfg.double_support_fraction
    stance = clamp(
        (1.0 - sprint_blend) * ((1.0 - run_blend) * max(cfg.stance_fraction, min_walk_stance) + run_blend * 0.36)
        + sprint_blend * 0.30,
        0.38,
        0.82,
    )
    stance = clamp(stance * profile.stance_scale, 0.32, 0.82)
    gait_phase = compute_gait_phase(state, eff_stride, _phase_override if _phase_freeze else None)
    phase_angle = gait_phase * 2.0 * math.pi

    landing_dip = state.land_impact * 0.105
    pelvis_bob = (
        math.cos(phase_angle * 2.0) * (0.010 + 0.012 * run_blend + 0.006 * sprint_blend)
        + 0.012 * run_blend
        + 0.016 * sprint_blend
    ) * gait_activity * (cfg.pelvis_bob_m / 0.032) * profile.pelvis_bob_scale - landing_dip

    yaw = state.facing_yaw
    forward = np.array([math.sin(yaw), 0.0, -math.cos(yaw)])
    right = np.array([math.cos(yaw), 0.0, math.sin(yaw)])

    relax_soft = 1.0 + state.relax_timer * 0.6
    max_lean = clamp(max(cfg.torso_lean_scale * profile.torso_lean_scale, 0.28), 0.28, 0.42)
    raw_lean = (
        (0.025 * gait_activity + 0.085 * run_blend + 0.12 * sprint_blend + 0.055 * jump_rise)
        * profile.torso_lean_scale
        + state.lean_spring + stumble_env * 0.18 - air_blend * 0.05
    )
    torso_lean = soft_limit(raw_lean, max_lean * relax_soft, softness=0.25)

    support_weight = math.cos(phase_angle) * gait_activity
    cog_shift = (-support_weight * 0.030) * (1.0 - 0.55 * air_blend)
    raw_side_lean = state.side_lean_spring - support_weight * 0.026 + stumble_impulse * 0.55
    torso_side_lean = soft_limit(raw_side_lean, 0.25, softness=0.28)
    torso_twist = (
        math.sin(phase_angle) * (0.050 * gait_activity + 0.045 * run_blend + 0.050 * sprint_blend) * profile.torso_twist_scale
        + clamp(state.turn_rate, -2.2, 2.2) * 0.055 * clamp(speed / max(run_spd, 0.1), 0.0, 1.0)
        + state.strafe_input * 0.045
        + stumble_impulse * 0.75
    )

    torso_yaw = yaw + torso_twist
    torso_fwd = np.array([math.sin(torso_yaw), 0.0, -math.cos(torso_yaw)])
    torso_right = np.array([math.cos(torso_yaw), 0.0, math.sin(torso_yaw)])

    idle_factor = 1.0 - gait_activity
    pelvis = (
        feet
        + np.array([0.0, 0.980 + cfg.idle_pelvis_lift_m * idle_factor + pelvis_bob, 0.0])
        + right * cog_shift
    )

    # 4-point hip-to-chest spine chain: pelvis -> spine_01 -> spine_02 -> chest
    spine_01_base = feet + np.array([0.0, 1.18 + pelvis_bob, 0.0])
    spine_02_base = feet + np.array([0.0, 1.325 + pelvis_bob, 0.0])
    chest_base = feet + np.array([0.0, 1.47 + pelvis_bob, 0.0])

    spine_01 = spine_01_base + forward * (torso_lean * 0.14) + right * (torso_side_lean * 0.14)
    spine_02 = spine_02_base + forward * (torso_lean * 0.30) + right * (torso_side_lean * 0.30)
    chest = chest_base + forward * (torso_lean * 0.48) + right * (torso_side_lean * 0.48)

    neck = feet + np.array([0.0, 1.62 + pelvis_bob, 0.0]) + forward * (torso_lean * 0.92) + right * (torso_side_lean * 0.90)
    head = neck + np.array([0.0, 0.055, 0.0]) + torso_fwd * 0.012 + forward * (torso_lean * 0.04) + right * (torso_side_lean * 0.05)

    hip_offset = 0.135
    upper_leg, lower_leg = 0.53, 0.53 * cfg.knee_flex_scale
    upper_arm, lower_arm = 0.34, 0.32 * cfg.elbow_flex_scale
    cycle_stride = state.gait_cycle_stride_m if state.gait_cycle_initialized and not _phase_freeze else eff_stride
    stride = cycle_stride * cfg.leg_stride_scale
    step_scale = (0.85 + 0.10 * run_blend + 0.04 * sprint_blend) * profile.step_height_scale

    hips, knees, ankles, toes, foot_pitch, foot_yaw = [], [], [], [], [], []
    clavicles, shoulders, elbows, wrists, hand_tips = [], [], [], [], []

    elbow_flex = profile.elbow_flex_radians
    arm_amp = ((1.0 - run_blend) * 0.15 + run_blend * 0.25 + sprint_blend * 0.29) * cfg.arm_swing_scale * profile.arm_swing_scale

    for side in range(2):
        sign = -1.0 if side == 0 else 1.0
        side_phase = wrap_unit(gait_phase + (0.5 if side == 1 else 0.0))
        foot_state = state.foot_contacts[side]
        foot_stance = foot_state.stance_fraction if foot_state.initialized else stance
        foot_fwd_norm, ankle_lift_m, swing_flex, stance_toe_off, pitch_target = gait_subphase_curves(
            side_phase=side_phase, stance=foot_stance, run_blend=run_blend,
            sprint_blend=sprint_blend, profile=profile,
        )
        foot_fwd = stride * foot_stance * foot_fwd_norm * gait_activity * (1.0 - 0.35 * air_blend)
        ankle_h = ankle_lift_m * step_scale
        soft_pitch = soft_limit(pitch_target, 0.38, softness=0.24)

        hip = pelvis + right * (sign * hip_offset) + forward * (-torso_twist * sign * 0.28)
        vert_reach = abs(hip[1] - (feet[1] + ankle_h))
        max_leg_reach = upper_leg + lower_leg - 1e-4
        max_fwd_reach = math.sqrt(max(max_leg_reach * max_leg_reach - vert_reach * vert_reach - 2.5e-5, 0.0))
        act_swing, act_toe = swing_flex * gait_activity, stance_toe_off * gait_activity
        foot_fwd = clamp(foot_fwd, -max_fwd_reach * (1.0 - 0.22 * act_swing - 0.10 * act_toe), max_fwd_reach)
        flight_lift = (0.01 * run_blend + 0.02 * sprint_blend) * profile.knee_lift_scale * act_swing
        heel_tuck = (0.025 * gait_activity + 0.04 * run_blend + 0.05 * sprint_blend) * profile.knee_lift_scale * act_swing
        nbp_knee_lift = max(cfg.idle_knee_bend_bias, 0.0) * 0.09 * idle_factor
        air_tuck = air_blend * (0.16 + 0.10 * jump_apex + 0.025 * sign)
        ankle_h_eff = ((ankle_h + flight_lift + heel_tuck * 0.32) * gait_activity
                       + (0.085 + nbp_knee_lift) * idle_factor + air_tuck - landing_dip * 0.45)
        eff_foot_fwd = foot_fwd - heel_tuck * 0.22
        lateral_step = state.strafe_input * 0.035 * math.sin(phase_angle + (math.pi if side else 0.0))
        req_ankle = feet + right * (sign * hip_offset + lateral_step) + forward * eff_foot_fwd + np.array([0.0, ankle_h_eff, 0.0])
        sampled_yaw = yaw
        contact_kind = "air"
        if state.grounded:
            req_ankle, sampled_yaw, contact_kind = sample_world_foot_target(
                foot_state, feet, state.velocity, state.acceleration, yaw, state.turn_rate, speed,
                side_phase, stance, stride, sign, hip_offset, 0.068,
                cfg.step_height_m * profile.step_height_scale, grounded=True,
                simulation_time=state.simulation_time,
            )
            if contact_kind in ("stance", "swing"):
                foot_pitch.append(soft_pitch if contact_kind == "swing" else -0.30 * stance_toe_off * gait_activity)
            else:
                foot_pitch.append(0.0)
        else:
            sample_world_foot_target(
                foot_state, feet, state.velocity, state.acceleration, yaw, state.turn_rate, speed,
                side_phase, stance, stride, sign, hip_offset, 0.068, cfg.step_height_m, grounded=False,
                simulation_time=state.simulation_time,
            )
            foot_pitch.append(0.12)
        foot_yaw.append(sampled_yaw)
        pole_dir = forward * (0.38 + 1.25 * act_swing + 0.20 * sprint_blend + 0.12 * idle_factor) + np.array([0.0, -0.14, 0.0])
        ik_weight = clamp(0.20 + 0.65 * gait_activity + 0.15 * act_swing, 0.0, 1.0)
        knee, ankle = solve_two_bone_ozz(
            root=hip,
            target=req_ankle,
            l1=upper_leg,
            l2=lower_leg,
            hinge_axis=right,
            pole_dir=pole_dir,
            soften_ratio=0.94,
            weight=1.0 if state.grounded else ik_weight,
        )
        hips.append(hip)
        knees.append(knee)
        ankles.append(ankle)
        f_rot = rot_axis_angle(np.array([0.0, 1.0, 0.0]), -foot_yaw[-1]) @ rot_axis_angle(np.array([1.0, 0.0, 0.0]), foot_pitch[-1])
        toes.append(ankle + f_rot @ np.array([0.0, -0.068, -0.242], dtype=np.float64))

        # Arms oppose the same-side leg. Use a longer, speed-scaled gait cycle
        # and a wrist target far enough from the shoulder to preserve a natural
        # elbow angle; the previous compressed target forced the elbows outward.
        arm_dir = 1.0 if getattr(cfg, "arm_swing_invert", True) else -1.0
        arm_phase = phase_angle + (math.pi if side == 1 else 0.0)
        # Clavicle travel must share the same phase as the wrist target.
        # The old sine/cosine mismatch put the shoulder a quarter-cycle ahead
        # of the hand, causing the elbow to sweep sideways across the hips.
        arm_swing = (
            -arm_dir * math.cos(arm_phase) * arm_amp * gait_activity
            - clamp(state.turn_rate, -2.2, 2.2) * 0.025 * sign * clamp(speed / max(run_spd, 0.1), 0.0, 1.0)
            - state.strafe_input * 0.035 * sign
        )

        # Clavicles follow the torso with restrained protraction, not a lateral
        # shoulder shrug. This keeps the upper body connected during fast gait.
        clav_fwd = arm_swing * 0.13 + 0.010 * sprint_blend * gait_activity
        clav_lift = max(0.0, arm_swing) * 0.025 + (0.004 * run_blend + 0.007 * sprint_blend) * gait_activity
        clav_lift += air_blend * (0.012 + 0.012 * jump_rise)
        clavicle = chest + torso_right * (sign * 0.115) + torso_fwd * clav_fwd + np.array([0.0, clav_lift, 0.0])
        shoulder = clavicle + torso_right * (sign * 0.130) + torso_fwd * (0.010 * idle_factor)

        # Natural arm carriage: relaxed hands near the upper thigh at rest;
        # fore/aft swing grows with speed while the elbow remains flexed.
        walk_swing = 0.15
        run_swing = 0.30 * (1.0 - sprint_blend) + 0.33 * sprint_blend
        swing_amp = walk_swing * (1.0 - gait_activity) + run_swing * gait_activity
        # Foot placement is cosine-like over the cycle; arm swing must be
        # opposite the same-side leg, so use the inverse cosine phase.
        fore_aft = -arm_dir * math.cos(arm_phase) * swing_amp * cfg.arm_swing_scale * profile.arm_swing_scale * gait_activity
        fore_aft += -clamp(state.turn_rate, -2.2, 2.2) * 0.014 * sign
        rest_drop = 0.55
        gait_drop = 0.12 * (1.0 - run_blend) + 0.10 * run_blend
        wrist_drop = rest_drop * (1.0 - gait_activity) + gait_drop * gait_activity
        # Give the wrist a shallow elliptical path: it rises on the forward
        # stroke and has a little more vertical travel as it passes the side of
        # the body. This keeps the elbow flexed instead of folding the hand into
        # the shoulder when the fore/aft component crosses zero.
        swing_fraction = min(1.0, abs(math.cos(arm_phase)))
        # Lift slightly as the forearm passes beside the torso; the old
        # positive arc dropped the hand exactly where it crossed the hip.
        side_arc = -(1.0 - swing_fraction) * 0.035 * gait_activity
        wrist_drop += side_arc
        forward_lift = max(0.0, fore_aft) * 0.08 * gait_activity
        wrist_drop -= forward_lift
        # During a jump the hands reach forward and moderately upward.
        jump_reach = air_blend * (0.36 + 0.045 * jump_rise + 0.015 * jump_apex)
        wrist_drop = wrist_drop * (1.0 - air_blend) - air_blend * (0.10 + 0.035 * jump_rise)
        # Keep the hands between lower chest and waist height, clear of
        # the iliac crest and outer hip armor throughout the back-swing.
        wrist_drop = clamp(wrist_drop, -0.12, 0.28)
        lateral = sign * (0.082 + 0.018 * gait_activity + 0.006 * air_blend)
        req_wrist = (shoulder + torso_fwd * (fore_aft + jump_reach)
                     + torso_right * lateral + np.array([0.0, -wrist_drop, 0.0]))
        # Preserve the wrist target's actual swing direction, but keep its
        # radius from the shoulder long enough for a relaxed, visibly bent
        # elbow. The previous phase-sign fallback snapped the wrist sideways
        # at the middle of the stride and made the upper arm flare outward.
        min_run_reach = 0.25 * gait_activity * (1.0 - air_blend)
        wrist_offset = req_wrist - shoulder
        wrist_length = float(np.linalg.norm(wrist_offset))
        if wrist_length < min_run_reach:
            wrist_direction = safe_norm(wrist_offset, torso_fwd)
            req_wrist = shoulder + wrist_direction * min_run_reach
        wrist = fit_two_bone_target(shoulder, req_wrist, upper_arm, lower_arm)
        # Keep elbow flexion on one anatomical hinge side for the whole stride.
        # Project a mostly downward pole plus a smaller rearward component into
        # the upper-arm bend plane. This keeps the elbows below shoulder level
        # instead of lifting them above the chest, while retaining clearance.
        arm_axis = safe_norm(wrist - shoulder, torso_fwd)
        sagittal_bend = safe_norm(np.cross(torso_right, arm_axis), torso_fwd)
        outward_direction = torso_right * sign
        outward_bend = outward_direction - arm_axis * float(np.dot(outward_direction, arm_axis))
        outward_bend = safe_norm(outward_bend, outward_direction)
        downward_direction = np.array([0.0, -1.0, 0.0])
        downward_bend = downward_direction - arm_axis * float(np.dot(downward_direction, arm_axis))
        downward_bend = safe_norm(downward_bend, -sagittal_bend)
        rearward_direction = -torso_fwd
        rearward_bend = rearward_direction - arm_axis * float(np.dot(rearward_direction, arm_axis))
        rearward_bend = safe_norm(rearward_bend, outward_bend)
        arm_bend = safe_norm(
            downward_bend * 0.45 + rearward_bend * 0.55,
            downward_bend,
        )
        if air_blend > 0.0:
            arm_bend = safe_norm(
                arm_bend + torso_fwd * (0.18 * air_blend),
                arm_bend,
            )

        # Search the valid two-bone elbow arc for the best balance of natural
        # shoulder-relative height and lateral clearance. Every candidate lies
        # on the exact upper-arm/forearm intersection circle, so neither segment
        # is stretched by the visual correction.
        arm_delta = wrist - shoulder
        arm_distance = clamp(
            float(np.linalg.norm(arm_delta)),
            abs(upper_arm - lower_arm) + 1e-5,
            upper_arm + lower_arm - 1e-5,
        )
        arm_direction = safe_norm(arm_delta, torso_fwd)
        elbow_along = (
            upper_arm * upper_arm - lower_arm * lower_arm + arm_distance * arm_distance
        ) / (2.0 * arm_distance)
        elbow_height = math.sqrt(max(upper_arm * upper_arm - elbow_along * elbow_along, 0.0))

        outward_axis = safe_norm(torso_right * sign, torso_right)
        outward_perpendicular = (
            outward_axis - arm_direction * float(np.dot(outward_axis, arm_direction))
        )
        outward_length = float(np.linalg.norm(outward_perpendicular))
        if elbow_height > 1e-6 and outward_length > 1e-6:
            outward_basis = outward_perpendicular / outward_length
            sagittal_basis = safe_norm(
                np.cross(arm_direction, outward_basis),
                arm_bend,
            )
            reference_pole = safe_norm(
                arm_bend - arm_direction * float(np.dot(arm_bend, arm_direction)),
                sagittal_basis,
            )
            base_position = shoulder + arm_direction * elbow_along
            target_outward = 0.12
            target_elbow_y = shoulder[1] - (0.17 + 0.02 * gait_activity)
            best_elbow = None
            best_score = float("inf")

            # 96 angular candidates give a smooth, deterministic approximation
            # of the one-dimensional elbow hinge while remaining inexpensive.
            for sample_index in range(96):
                angle = (2.0 * math.pi * sample_index) / 96.0
                pole = (
                    outward_basis * math.cos(angle)
                    + sagittal_basis * math.sin(angle)
                )
                candidate = base_position + pole * elbow_height
                candidate_outward = float(np.dot(candidate - shoulder, outward_axis))
                candidate_height = float(candidate[1] - shoulder[1])

                outward_error = (candidate_outward - target_outward) / 0.04
                height_error = (candidate_height - (target_elbow_y - shoulder[1])) / 0.10
                reference_error = 0.12 * (
                    1.0 - float(np.clip(np.dot(pole, reference_pole), -1.0, 1.0))
                )
                boundary_penalty = 0.0
                if candidate_outward < 0.055:
                    boundary_penalty += 6.0 * ((0.055 - candidate_outward) / 0.025) ** 2
                elif candidate_outward > 0.16:
                    boundary_penalty += 6.0 * ((candidate_outward - 0.16) / 0.025) ** 2
                if candidate_height < -0.30:
                    boundary_penalty += 4.0 * ((-0.30 - candidate_height) / 0.04) ** 2
                elif candidate_height > 0.13:
                    boundary_penalty += 4.0 * ((candidate_height - 0.13) / 0.04) ** 2

                score = (
                    outward_error * outward_error
                    + height_error * height_error
                    + reference_error
                    + boundary_penalty
                )
                if score < best_score:
                    best_score = score
                    best_elbow = candidate

            elbow = best_elbow if best_elbow is not None else solve_two_bone_middle(
                shoulder, wrist, upper_arm, lower_arm, arm_bend
            )
        else:
            elbow = solve_two_bone_middle(
                shoulder, wrist, upper_arm, lower_arm, arm_bend
            )
        fore_dir = safe_norm(wrist - elbow, np.array([0.0, -1.0, 0.0]))
        tip = wrist + fore_dir * (lower_arm * cfg.hand_tip_forearm_fraction) + torso_fwd * cfg.hand_tip_forward_offset_m

        clavicles.append(clavicle)
        shoulders.append(shoulder)
        elbows.append(elbow)
        wrists.append(wrist)
        hand_tips.append(tip)

    pose_dict: Dict[str, object] = {
        "pelvis": pelvis,
        "spine_01": spine_01,
        "spine_02": spine_02,
        "chest": chest,
        "neck": neck,
        "head": head,
        "hips": hips,
        "knees": knees,
        "ankles": ankles,
        "toes": toes,
        "foot_pitch": foot_pitch,
        "foot_yaw": foot_yaw,
        "clavicles": clavicles,
        "shoulders": shoulders,
        "elbows": elbows,
        "wrists": wrists,
        "hand_tips": hand_tips,
        "torso_lean": torso_lean,
        "torso_twist": torso_twist,
        "torso_forward": torso_fwd.copy(),
        "torso_right": torso_right.copy(),
    }
    _apply_joint_offsets(pose_dict, _manual_joint_offsets, weight=1.0)
    return pose_dict


def build_loft_triangles(
    radii_y: List[Tuple[float, float, float]], segments: int = 16
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Create a closed loft with smooth analytic-style vertex normals."""
    rings: List[List[np.ndarray]] = []
    normal_rings: List[List[np.ndarray]] = []
    for ri, (t, rx, rz) in enumerate(radii_y):
        prev = radii_y[max(0, ri - 1)]
        nxt = radii_y[min(len(radii_y) - 1, ri + 1)]
        span = max(1e-6, nxt[0] - prev[0])
        drx = (nxt[1] - prev[1]) / span
        drz = (nxt[2] - prev[2]) / span
        ring, nring = [], []
        for si in range(segments):
            theta = 2.0 * math.pi * si / segments
            cs, sn = math.cos(theta), math.sin(theta)
            ring.append(np.array([rx * cs, t - 0.5, rz * sn], dtype=np.float32))
            normal = np.array([rz * cs, -drx * rz * cs * cs - drz * rx * sn * sn, rx * sn], dtype=np.float32)
            ln = float(np.linalg.norm(normal))
            nring.append(normal / max(ln, 1e-8))
        rings.append(ring)
        normal_rings.append(nring)

    tris: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        n0, n1 = normal_rings[i], normal_rings[i + 1]
        for si in range(segments):
            sj = (si + 1) % segments
            for ids in ((r0[si], r1[si], r1[sj], n0[si], n1[si], n1[sj]),
                        (r0[si], r1[sj], r0[sj], n0[si], n1[sj], n0[sj])):
                va, vb, vc, na, nb, nc = ids
                tris.append((va, vb, vc, (na + nb + nc) / 3.0))

    bot_c = np.array([0.0, -0.5, 0.0], dtype=np.float32)
    top_c = np.array([0.0, 0.5, 0.0], dtype=np.float32)
    for si in range(segments):
        sj = (si + 1) % segments
        tris.append((bot_c, rings[0][sj], rings[0][si], np.array([0.0, -1.0, 0.0], dtype=np.float32)))
        tris.append((top_c, rings[-1][si], rings[-1][sj], np.array([0.0, 1.0, 0.0], dtype=np.float32)))
    return tris

def build_uv_sphere_triangles(rings: int = 12, segments: int = 20) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Smooth ellipsoid-ready sphere with averaged vertex normals."""
    vertices: List[List[np.ndarray]] = []
    normals: List[List[np.ndarray]] = []
    for ri in range(rings + 1):
        phi = -0.5 * math.pi + math.pi * ri / rings
        row = []
        for si in range(segments):
            theta = 2.0 * math.pi * si / segments
            n = np.array([math.cos(phi) * math.cos(theta), math.sin(phi),
                          math.cos(phi) * math.sin(theta)], dtype=np.float32)
            row.append(n.copy())
        vertices.append(row)
        normals.append(row)
    tris = []
    for ri in range(rings):
        for si in range(segments):
            sj = (si + 1) % segments
            for ids in ((ri, si, ri + 1, si, ri + 1, sj),
                        (ri, si, ri + 1, sj, ri, sj)):
                a, b, c = (vertices[ids[k]][ids[k + 1]] for k in (0, 2, 4))
                na, nb, nc = (normals[ids[k]][ids[k + 1]] for k in (0, 2, 4))
                tris.append((a, b, c, (na + nb + nc) / 3.0))
    return tris


def build_part_templates() -> Dict[str, Tuple[List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], Tuple[float, float, float]]]:
    # Proportion-led athletic anatomy. Each section has its own longitudinal
    # muscle profile, but shares one skin material so overlaps read as one body.
    upper_arm = [(0.0, 0.72, 0.76), (0.10, 0.88, 0.88), (0.28, 1.02, 0.98),
                 (0.48, 1.08, 1.02), (0.68, 0.98, 0.96), (0.88, 0.82, 0.84), (1.0, 0.72, 0.76)]
    forearm = [(0.0, 0.72, 0.76), (0.12, 0.88, 0.88), (0.34, 0.96, 0.94),
               (0.58, 0.84, 0.84), (0.82, 0.70, 0.76), (1.0, 0.62, 0.68)]
    thigh = [(0.0, 0.70, 0.76), (0.10, 0.90, 0.92), (0.28, 1.08, 1.02),
             (0.48, 1.12, 1.04), (0.68, 1.00, 0.96), (0.86, 0.82, 0.84), (1.0, 0.70, 0.76)]
    calf = [(0.0, 0.68, 0.72), (0.12, 0.82, 0.86), (0.32, 1.00, 0.98),
            (0.52, 0.94, 0.92), (0.72, 0.78, 0.82), (0.90, 0.68, 0.72), (1.0, 0.62, 0.66)]
    torso = [(0.0, 0.76, 0.76), (0.10, 0.90, 0.86), (0.24, 0.88, 0.88),
             (0.42, 0.78, 0.82), (0.58, 0.82, 0.86), (0.76, 1.02, 0.96),
             (0.90, 1.12, 1.00), (1.0, 0.90, 0.88)]
    pelvis = [(0.0, 0.76, 0.78), (0.16, 0.94, 0.96), (0.42, 1.04, 1.02),
              (0.72, 0.96, 0.96), (1.0, 0.76, 0.78)]
    head = [(0.0, 0.42, 0.48), (0.14, 0.68, 0.74), (0.48, 0.84, 0.86),
            (0.80, 0.72, 0.74), (1.0, 0.30, 0.34)]
    foot = [(0.0, 0.48, 0.28), (0.22, 0.62, 0.26), (0.62, 0.78, 0.34), (0.86, 0.70, 0.30), (1.0, 0.32, 0.18)]
    skin = (0.78, 0.80, 0.83)
    return {
        "Pelvis": (build_loft_triangles(pelvis, 36), skin),
        "Torso": (build_loft_triangles(torso, 40), skin),
        "Neck": (build_loft_triangles(upper_arm, 28), skin),
        "Head": (build_loft_triangles(head, 36), (0.80, 0.82, 0.85)),
        "UpperArm": (build_loft_triangles(upper_arm, 32), skin),
        "Forearm": (build_loft_triangles(forearm, 32), skin),
        "Thigh": (build_loft_triangles(thigh, 36), skin),
        "Shin": (build_loft_triangles(calf, 36), skin),
        "Foot": (build_loft_triangles(foot, 28), skin),
        "Joint": (build_uv_sphere_triangles(16, 24), skin),
    }


def build_bone_transforms(pose: Dict[str, object], yaw: float, forearm_rz: float) -> Dict[str, np.ndarray]:
    rot_yaw = rot_axis_angle(np.array([0.0, 1.0, 0.0]), -yaw)
    fwd = np.array([math.sin(yaw), 0.0, -math.cos(yaw)])

    def seg_mat(a: np.ndarray, b: np.ndarray, rx: float, rz: float) -> np.ndarray:
        axis = b - a
        ln = float(np.linalg.norm(axis))
        if ln < 1e-5:
            return np.eye(4, dtype=np.float32)
        return make_transform((a + b) * 0.5, orientation_from_bone_axis(axis / ln, fwd), np.array([rx, ln, rz])).astype(np.float32)

    pelvis, chest, neck, head = pose["pelvis"], pose["chest"], pose["neck"], pose["head"]
    hips, knees, ankles = pose["hips"], pose["knees"], pose["ankles"]
    shoulders, elbows, wrists = pose["shoulders"], pose["elbows"], pose["wrists"]

    pelvis_rot = rot_yaw @ rot_axis_angle(np.array([0.0, 1.0, 0.0]), -pose["torso_twist"] * 0.35)
    head_rot = (
        rot_yaw
        @ rot_axis_angle(np.array([0.0, 1.0, 0.0]), -pose["torso_twist"] * 0.30)
        @ rot_axis_angle(np.array([1.0, 0.0, 0.0]), -pose["torso_lean"] * 0.55)
    )

    neck_start = chest + np.array([0.0, 0.06, 0.0])
    neck_end = head - np.array([0.0, 0.055, 0.0])

    mats: Dict[str, np.ndarray] = {
        "Pelvis": make_transform(pelvis, pelvis_rot, np.array([0.190, 0.150, 0.140])).astype(np.float32),
        "Torso": seg_mat(pelvis + np.array([0.0, 0.035, 0.0]), neck - np.array([0.0, 0.10, 0.0]), 0.255, 0.150),
        "Neck": seg_mat(neck_start, neck_end, 0.058, 0.056),
        "Head": make_transform(head, head_rot, np.array([0.128, 0.240, 0.120])).astype(np.float32),
        "LeftUpperArm": seg_mat(shoulders[0], elbows[0], 0.068, 0.064),
        "LeftForearm": seg_mat(elbows[0], wrists[0], 0.054, forearm_rz),
        "RightUpperArm": seg_mat(shoulders[1], elbows[1], 0.068, 0.064),
        "RightForearm": seg_mat(elbows[1], wrists[1], 0.054, forearm_rz),
        "LeftThigh": seg_mat(hips[0], knees[0], 0.108, 0.096),
        "LeftShin": seg_mat(knees[0], ankles[0], 0.078, 0.072),
        "RightThigh": seg_mat(hips[1], knees[1], 0.108, 0.096),
        "RightShin": seg_mat(knees[1], ankles[1], 0.078, 0.072),
    }

    foot_scale = np.array([0.066, 0.048, 0.180])
    ankle_pivot_local = np.array([0.0, 0.068 / foot_scale[1], 0.062 / foot_scale[2]])
    for side, name in enumerate(("LeftFoot", "RightFoot")):
        f_rot = rot_yaw @ rot_axis_angle(np.array([1.0, 0.0, 0.0]), pose["foot_pitch"][side])
        f_center = ankles[side] - f_rot @ (foot_scale * ankle_pivot_local)
        mats[name] = make_transform(f_center, f_rot, foot_scale).astype(np.float32)

    # Overlapping soft-tissue volumes conceal hard bone endpoints at every joint.
    joint_specs = {
        "LeftShoulderJoint": (shoulders[0], (0.092, 0.104, 0.088)),
        "RightShoulderJoint": (shoulders[1], (0.092, 0.104, 0.088)),
        "LeftElbowJoint": (elbows[0], (0.066, 0.070, 0.064)),
        "RightElbowJoint": (elbows[1], (0.066, 0.070, 0.064)),
        "LeftWristJoint": (wrists[0], (0.047, 0.050, 0.047)),
        "RightWristJoint": (wrists[1], (0.047, 0.050, 0.047)),
        "LeftHipJoint": (hips[0], (0.118, 0.116, 0.108)),
        "RightHipJoint": (hips[1], (0.118, 0.116, 0.108)),
        "LeftKneeJoint": (knees[0], (0.086, 0.088, 0.082)),
        "RightKneeJoint": (knees[1], (0.086, 0.088, 0.082)),
        "LeftAnkleJoint": (ankles[0], (0.060, 0.060, 0.060)),
        "RightAnkleJoint": (ankles[1], (0.060, 0.060, 0.060)),
    }
    for joint_name, (joint_pos, joint_scale) in joint_specs.items():
        mats[joint_name] = make_transform(joint_pos, rot_yaw, np.asarray(joint_scale)).astype(np.float32)
    return mats


def draw_grid_and_capsule(center_xz: Tuple[float, float], radius: float, height: float) -> None:
    glDisable(GL_LIGHTING)
    glLineWidth(1.0)
    glBegin(GL_LINES)
    glColor3f(0.28, 0.31, 0.36)
    cx, cz = center_xz
    gx, gz = math.floor(cx), math.floor(cz)
    for i in range(-12, 13):
        x, z = float(gx + i), float(gz + i)
        glVertex3f(x, 0.0, float(gz - 12)); glVertex3f(x, 0.0, float(gz + 12))
        glVertex3f(float(gx - 12), 0.0, z); glVertex3f(float(gx + 12), 0.0, z)
    glEnd()

    glColor3f(0.16, 0.78, 0.68)
    for y in (radius, max(radius, height - radius)):
        glBegin(GL_LINES)
        n = 24
        for i in range(n):
            a0 = 2.0 * math.pi * i / n
            a1 = 2.0 * math.pi * (i + 1) / n
            glVertex3f(cx + radius * math.cos(a0), y, cz + radius * math.sin(a0))
            glVertex3f(cx + radius * math.cos(a1), y, cz + radius * math.sin(a1))
        glEnd()
    glEnable(GL_LIGHTING)


class HudTextureOverlay:
    def __init__(self, font: pygame.font.Font) -> None:
        self.font = font
        self.tex_id = int(glGenTextures(1))
        self.last_signature: Optional[Tuple[str, ...]] = None
        self.tex_w = 0
        self.tex_h = 0

    def draw(self, win_w: int, win_h: int, lines: List[Tuple[str, Tuple[int, int, int]]]) -> None:
        sig = tuple(f"{txt}|{col}" for txt, col in lines)
        if sig != self.last_signature:
            self.last_signature = sig
            pad_x, pad_y, line_h = 12, 10, 20
            max_w = max((self.font.size(txt)[0] for txt, _ in lines), default=240)
            self.tex_w = max_w + pad_x * 2
            self.tex_h = len(lines) * line_h + pad_y * 2

            surf = pygame.Surface((self.tex_w, self.tex_h), pygame.SRCALPHA)
            surf.fill((14, 17, 23, 205))
            pygame.draw.rect(surf, (70, 82, 100, 220), surf.get_rect(), width=1)
            for idx, (txt, col) in enumerate(lines):
                img = self.font.render(txt, True, col)
                surf.blit(img, (pad_x, pad_y + idx * line_h))

            rgba = pygame.image.tostring(surf, "RGBA", True)
            glBindTexture(GL_TEXTURE_2D, self.tex_id)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            glTexImage2D(
                GL_TEXTURE_2D, 0, GL_RGBA, self.tex_w, self.tex_h, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba
            )

        glDisable(GL_LIGHTING)
        glDisable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glEnable(GL_TEXTURE_2D)
        glBindTexture(GL_TEXTURE_2D, self.tex_id)

        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        glLoadIdentity()
        glOrtho(0.0, float(win_w), 0.0, float(win_h), -1.0, 1.0)
        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        glLoadIdentity()

        x0, y1 = 12.0, float(win_h) - 12.0
        x1, y0 = x0 + float(self.tex_w), y1 - float(self.tex_h)
        glColor4f(1.0, 1.0, 1.0, 1.0)
        glBegin(GL_QUADS)
        glTexCoord2f(0.0, 0.0); glVertex2f(x0, y0)
        glTexCoord2f(1.0, 0.0); glVertex2f(x1, y0)
        glTexCoord2f(1.0, 1.0); glVertex2f(x1, y1)
        glTexCoord2f(0.0, 1.0); glVertex2f(x0, y1)
        glEnd()

        glPopMatrix()
        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glMatrixMode(GL_MODELVIEW)

        glDisable(GL_TEXTURE_2D)
        glDisable(GL_BLEND)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_LIGHTING)

    def destroy(self) -> None:
        if self.tex_id:
            glDeleteTextures([self.tex_id])
            self.tex_id = 0


def open_cpp_dialog(current_text: str) -> Optional[Tuple[str, str]]:
    if tk is None or scrolledtext is None:
        return None
    root = tk.Tk()
    root.title("Paste or Load C++ Code")
    root.geometry("780x540")
    txt = scrolledtext.ScrolledText(root, wrap=tk.WORD)
    txt.pack(fill=tk.BOTH, expand=True, padx=8, pady=(8, 4))
    txt.insert(tk.END, current_text)
    status = tk.StringVar(value="Paste C++ or load a file, then click Load Code.")
    tk.Label(root, textvariable=status, anchor="w").pack(fill=tk.X, padx=8, pady=(0, 6))

    result: List[Optional[Tuple[str, str]]] = [None]

    def load_file() -> None:
        if filedialog is None:
            return
        path = filedialog.askopenfilename(parent=root, filetypes=[("C++", "*.cpp *.hpp *.h *.cc"), ("All", "*.*")])
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                data = f.read()
        except OSError as exc:
            status.set(f"[ERR] {exc}")
            if messagebox is not None:
                messagebox.showerror("File Error", str(exc), parent=root)
            return
        txt.delete("1.0", tk.END)
        txt.insert(tk.END, data)
        status.set(f"Loaded {os.path.basename(path)} ({len(data)} chars)")

    def apply_code() -> None:
        content = txt.get("1.0", tk.END)
        _, _, report = parse_cpp_overrides(content)
        if not report.ok:
            status.set(report.summary())
            if messagebox is not None:
                messagebox.showerror("C++ Error", "\n".join(report.errors), parent=root)
            return
        if messagebox is not None:
            msg = report.summary() + ("\n" + "\n".join(report.warnings) if report.warnings else "")
            messagebox.showinfo("C++ Loaded", msg, parent=root)
        result[0] = (content, "pasted C++")
        root.destroy()

    bar = tk.Frame(root)
    bar.pack(fill=tk.X, padx=8, pady=(0, 8))
    tk.Button(bar, text="Load File...", command=load_file).pack(side=tk.LEFT, padx=(0, 6))
    tk.Button(bar, text="Load Code", command=apply_code).pack(side=tk.LEFT)
    tk.Button(bar, text="Cancel", command=root.destroy).pack(side=tk.RIGHT)
    root.mainloop()
    return result[0]


def _flatten_joints(pose_dict: Dict[str, object]) -> Dict[str, np.ndarray]:
    pts: Dict[str, np.ndarray] = {}
    for k in JOINT_KEYS:
        v = pose_dict.get(k)
        if v is None:
            continue
        if isinstance(v, list):
            for idx, arr in enumerate(v):
                pts[f"{k}[{idx}]"] = np.asarray(arr, dtype=np.float64)
        else:
            pts[k] = np.asarray(v, dtype=np.float64)
    return pts


def _project_joints(pose_dict: Dict[str, object], win_h: int) -> Dict[str, Tuple[float, float, float]]:
    model = glGetDoublev(GL_MODELVIEW_MATRIX)
    proj = glGetDoublev(GL_PROJECTION_MATRIX)
    view = glGetIntegerv(GL_VIEWPORT)
    projected: Dict[str, Tuple[float, float, float]] = {}
    for name, pt in _flatten_joints(pose_dict).items():
        sx, sy, sz = gluProject(float(pt[0]), float(pt[1]), float(pt[2]), model, proj, view)
        projected[name] = (float(sx), float(win_h - sy), float(sz))
    return projected


def _screen_to_world_at_depth(mx: int, my: int, win_h: int, win_z: float) -> Optional[np.ndarray]:
    model = glGetDoublev(GL_MODELVIEW_MATRIX)
    proj = glGetDoublev(GL_PROJECTION_MATRIX)
    view = glGetIntegerv(GL_VIEWPORT)
    wx, wy, wz = gluUnProject(float(mx), float(win_h - my), float(win_z), model, proj, view)
    if not (math.isfinite(wx) and math.isfinite(wy) and math.isfinite(wz)):
        return None
    return np.array([wx, wy, wz], dtype=np.float64)


def draw_joint_sphere(quadric, name: str, pos: np.ndarray, radius: float = 0.026, base_color=(1.0, 0.72, 0.05)) -> None:
    color = (0.10, 1.00, 0.25) if _selected_joint == name else base_color
    glColor3f(*color)
    glPushMatrix()
    glTranslatef(float(pos[0]), float(pos[1]), float(pos[2]))
    gluSphere(quadric, radius * (1.25 if _selected_joint == name else 1.0), 12, 10)
    glPopMatrix()


def build_preset_payload(ctrl_cfg: ControllerConfig, pose_cfg: PoseConfig) -> Dict[str, object]:
    payload: Dict[str, object] = {
        "schemaVersion": 2,
        "controller": {
            "radiusMeters": ctrl_cfg.radius_m,
            "standingHeightMeters": ctrl_cfg.standing_height_m,
            "roomHalfExtentMeters": ctrl_cfg.room_half_extent_m,
            "walkSpeedMetersPerSecond": ctrl_cfg.walk_speed,
            "runSpeedMetersPerSecond": ctrl_cfg.run_speed,
            "sprintSpeedMetersPerSecond": ctrl_cfg.sprint_speed,
            "groundAccelerationMetersPerSecondSquared": ctrl_cfg.ground_accel,
            "brakingMetersPerSecondSquared": ctrl_cfg.braking,
            "airControlAccelerationMetersPerSecondSquared": ctrl_cfg.air_accel,
            "groundFrictionPerSecond": ctrl_cfg.ground_friction,
            "airDragPerSecond": ctrl_cfg.air_drag,
            "gravityMetersPerSecondSquared": ctrl_cfg.gravity,
            "jumpSpeedMetersPerSecond": ctrl_cfg.jump_speed,
            "jumpBufferSeconds": ctrl_cfg.jump_buffer_s,
            "coyoteTimeSeconds": ctrl_cfg.coyote_time_s,
            "turnSpeedRadiansPerSecond": ctrl_cfg.turn_speed,
        },
        "pose": {
            "strideLengthMeters": pose_cfg.stride_length_m,
            "stepHeightMeters": pose_cfg.step_height_m,
            "stanceFraction": pose_cfg.stance_fraction,
            "doubleSupportFraction": pose_cfg.double_support_fraction,
            "legStrideScale": pose_cfg.leg_stride_scale,
            "armSwingScale": pose_cfg.arm_swing_scale,
            "kneeFlexScale": pose_cfg.knee_flex_scale,
            "elbowFlexScale": pose_cfg.elbow_flex_scale,
            "pelvisBobMeters": pose_cfg.pelvis_bob_m,
            "torsoLeanScale": pose_cfg.torso_lean_scale,
            "handTipForearmFraction": pose_cfg.hand_tip_forearm_fraction,
            "handTipForwardOffsetMeters": pose_cfg.hand_tip_forward_offset_m,
            "forearmBoneRadiusZ": pose_cfg.forearm_radius_z,
            "idlePelvisLiftMeters": pose_cfg.idle_pelvis_lift_m,
            "idleKneeBendBias": pose_cfg.idle_knee_bend_bias,
            "idleElbowFlex": pose_cfg.idle_elbow_flex,
            "kneePoleSide": pose_cfg.knee_pole_side,
            "armSwingInvert": pose_cfg.arm_swing_invert,
            "flipArms": pose_cfg.flip_arms,
        },
        "animations": {
            "transitions": {
                "walkToRunStartScale": pose_cfg.animations.walk_to_run_start_scale,
                "runToSprintStartOffsetMetersPerSecond": pose_cfg.animations.run_to_sprint_start_offset,
            },
            "gaits": {
                name: {
                    "strideScale": profile.stride_scale,
                    "stanceScale": profile.stance_scale,
                    "stepHeightScale": profile.step_height_scale,
                    "kneeLiftScale": profile.knee_lift_scale,
                    "armSwingScale": profile.arm_swing_scale,
                    "elbowFlexRadians": profile.elbow_flex_radians,
                    "torsoLeanScale": profile.torso_lean_scale,
                    "torsoTwistScale": profile.torso_twist_scale,
                    "pelvisBobScale": profile.pelvis_bob_scale,
                    "swingLiftExponent": profile.swing_lift_exponent,
                    "heelLiftExponent": profile.heel_lift_exponent,
                }
                for name, profile in pose_cfg.animations.gaits.items()
            },
        },
    }
    for key, value in (
        ("showMesh", pose_cfg.show_mesh_override),
        ("showSkeleton", pose_cfg.show_skel_override),
        ("showCapsule", pose_cfg.show_caps_override),
    ):
        if value is not None:
            payload["pose"][key] = value
    if _manual_joint_offsets:
        payload["manualJointOffsets"] = {
            k: [round(float(x), 5) for x in v] for k, v in _manual_joint_offsets.items()
        }
    return payload


def load_preset_if_present(ctrl_cfg: ControllerConfig, pose_cfg: PoseConfig) -> List[str]:
    """Load preset values over defaults; return non-fatal validation warnings.

    Schema version 1 presets remain supported. Missing keys retain the current
    defaults, so older and partially edited presets continue to work.
    """
    global _manual_joint_offsets
    preset_path = VIEWER_DIR / "pose_preset.json"
    warnings: List[str] = []
    if not preset_path.exists():
        return warnings

    controller_fields = {
        "radiusMeters": ("radius_m", 0.05, 2.0),
        "standingHeightMeters": ("standing_height_m", 0.5, 4.0),
        "roomHalfExtentMeters": ("room_half_extent_m", 1.0, 5000.0),
        "walkSpeedMetersPerSecond": ("walk_speed", 0.0, 20.0),
        "runSpeedMetersPerSecond": ("run_speed", 0.0, 30.0),
        "sprintSpeedMetersPerSecond": ("sprint_speed", 0.0, 40.0),
        "groundAccelerationMetersPerSecondSquared": ("ground_accel", 0.0, 200.0),
        "brakingMetersPerSecondSquared": ("braking", 0.0, 200.0),
        "airControlAccelerationMetersPerSecondSquared": ("air_accel", 0.0, 100.0),
        "groundFrictionPerSecond": ("ground_friction", 0.0, 50.0),
        "airDragPerSecond": ("air_drag", 0.0, 20.0),
        "gravityMetersPerSecondSquared": ("gravity", 0.0, 100.0),
        "jumpSpeedMetersPerSecond": ("jump_speed", 0.0, 40.0),
        "jumpBufferSeconds": ("jump_buffer_s", 0.0, 2.0),
        "coyoteTimeSeconds": ("coyote_time_s", 0.0, 2.0),
        "turnSpeedRadiansPerSecond": ("turn_speed", 0.0, 100.0),
    }
    pose_fields = {
        "strideLengthMeters": ("stride_length_m", 0.1, 5.0),
        "stepHeightMeters": ("step_height_m", 0.0, 1.5),
        "stanceFraction": ("stance_fraction", 0.05, 0.99),
        "doubleSupportFraction": ("double_support_fraction", 0.0, 0.8),
        "legStrideScale": ("leg_stride_scale", 0.05, 4.0),
        "armSwingScale": ("arm_swing_scale", 0.0, 4.0),
        "kneeFlexScale": ("knee_flex_scale", 0.2, 3.0),
        "elbowFlexScale": ("elbow_flex_scale", 0.2, 3.0),
        "pelvisBobMeters": ("pelvis_bob_m", 0.0, 0.5),
        "torsoLeanScale": ("torso_lean_scale", 0.0, 1.5),
        "handTipForearmFraction": ("hand_tip_forearm_fraction", 0.0, 2.0),
        "handTipForwardOffsetMeters": ("hand_tip_forward_offset_m", -1.0, 1.0),
        "forearmBoneRadiusZ": ("forearm_radius_z", 0.005, 0.5),
        "idlePelvisLiftMeters": ("idle_pelvis_lift_m", -0.25, 0.35),
        "idleKneeBendBias": ("idle_knee_bend_bias", -1.0, 1.0),
        "idleElbowFlex": ("idle_elbow_flex", -1.0, 2.5),
        "kneePoleSide": ("knee_pole_side", -2.5, 2.5),
    }
    gait_fields = {
        "strideScale": ("stride_scale", 0.1, 4.0),
        "stanceScale": ("stance_scale", 0.25, 1.5),
        "stepHeightScale": ("step_height_scale", 0.0, 3.0),
        "kneeLiftScale": ("knee_lift_scale", 0.0, 4.0),
        "armSwingScale": ("arm_swing_scale", 0.0, 4.0),
        "elbowFlexRadians": ("elbow_flex_radians", -1.0, 2.5),
        "torsoLeanScale": ("torso_lean_scale", 0.0, 3.0),
        "torsoTwistScale": ("torso_twist_scale", 0.0, 3.0),
        "pelvisBobScale": ("pelvis_bob_scale", 0.0, 3.0),
        "swingLiftExponent": ("swing_lift_exponent", 0.2, 2.0),
        "heelLiftExponent": ("heel_lift_exponent", 0.2, 2.0),
    }

    def apply_numeric_fields(target: object, section: object, field_map: Dict[str, Tuple[str, float, float]], label: str) -> None:
        if not isinstance(section, dict):
            if section is not None:
                warnings.append(f"Preset '{label}' section must be an object; defaults kept.")
            return
        for json_name, (attr, lo, hi) in field_map.items():
            if json_name not in section:
                continue
            value = section[json_name]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                warnings.append(f"Ignored invalid {label}.{json_name} value.")
                continue
            numeric = float(value)
            if numeric < lo or numeric > hi:
                warnings.append(f"Clamped {label}.{json_name} to [{lo:g}, {hi:g}].")
                numeric = clamp(numeric, lo, hi)
            setattr(target, attr, numeric)

    try:
        data = json.loads(preset_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return ["Preset root must be a JSON object; defaults kept."]
        apply_numeric_fields(ctrl_cfg, data.get("controller"), controller_fields, "controller")
        apply_numeric_fields(pose_cfg, data.get("pose"), pose_fields, "pose")

        pose_section = data.get("pose", {})
        if isinstance(pose_section, dict):
            for json_name, attr in (
                ("armSwingInvert", "arm_swing_invert"),
                ("flipArms", "flip_arms"),
                ("showMesh", "show_mesh_override"),
                ("showSkeleton", "show_skel_override"),
                ("showCapsule", "show_caps_override"),
            ):
                if json_name in pose_section:
                    value = pose_section[json_name]
                    if isinstance(value, bool):
                        setattr(pose_cfg, attr, value)
                    elif json_name in ("showMesh", "showSkeleton", "showCapsule") and value is None:
                        setattr(pose_cfg, attr, None)
                    else:
                        warnings.append(f"Ignored invalid pose.{json_name} value.")

        animation_section = data.get("animations", {})
        if isinstance(animation_section, dict):
            transitions = animation_section.get("transitions", {})
            apply_numeric_fields(
                pose_cfg.animations,
                transitions,
                {
                    "walkToRunStartScale": ("walk_to_run_start_scale", 0.1, 1.5),
                    "runToSprintStartOffsetMetersPerSecond": ("run_to_sprint_start_offset", 0.0, 10.0),
                },
                "animations.transitions",
            )
            raw_gaits = animation_section.get("gaits", {})
            if isinstance(raw_gaits, dict):
                for gait_name, raw_profile in raw_gaits.items():
                    if not isinstance(gait_name, str) or not isinstance(raw_profile, dict):
                        warnings.append("Ignored malformed animation gait entry.")
                        continue
                    profile = pose_cfg.animations.gaits.setdefault(gait_name, GaitProfile())
                    apply_numeric_fields(profile, raw_profile, gait_fields, f"animations.gaits.{gait_name}")
            elif raw_gaits is not None:
                warnings.append("Preset 'animations.gaits' must be an object; default gait profiles kept.")
        elif animation_section is not None:
            warnings.append("Preset 'animations' section must be an object; default animation profiles kept.")

        raw_offsets = data.get("manualJointOffsets")
        if isinstance(raw_offsets, dict):
            cleaned: Dict[str, List[float]] = {}
            for key, value in raw_offsets.items():
                if (
                    isinstance(value, list)
                    and len(value) == 3
                    and all(not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v)) for v in value)
                ):
                    cleaned[str(key)] = [float(value[0]), float(value[1]), float(value[2])]
                else:
                    warnings.append(f"Ignored invalid manual joint offset '{key}'.")
            _manual_joint_offsets = cleaned
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        warnings.append(f"Could not load {preset_path.name}: {exc}")
    return warnings



def export_pose_files(ctrl_cfg: ControllerConfig, pose_cfg: PoseConfig, cpp_text: Optional[str] = None) -> None:
    VIEWER_DIR.mkdir(parents=True, exist_ok=True)
    if cpp_text is not None:
        (VIEWER_DIR / "last_loaded_overrides.cpp").write_text(cpp_text, encoding="utf-8")
    preset_path = VIEWER_DIR / "pose_preset.json"
    preset_path.write_text(json.dumps(build_preset_payload(ctrl_cfg, pose_cfg), indent=2), encoding="utf-8")
    print(f"[EXPORT] Wrote {preset_path}")


def main() -> None:
    global _selected_joint, _manual_joint_offsets, _drag_active, _drag_depth_win
    global _last_projected_joints, _phase_freeze, _phase_override

    parser = argparse.ArgumentParser(description="GPU Character Pose Viewer")
    parser.add_argument("--file", type=str, default=None)
    args = parser.parse_args()

    cpp_text = EMBEDDED_CPP_DEFAULT
    label = "embedded"
    if args.file:
        try:
            with open(args.file, "r", encoding="utf-8", errors="replace") as f:
                cpp_text = f.read()
            label = os.path.basename(args.file)
        except OSError as exc:
            print(f"[ERR] {exc}", file=sys.stderr)
            sys.exit(1)

    if args.file:
        base_ctrl, base_pose = ControllerConfig(), PoseConfig()
        preset_warnings = load_preset_if_present(base_ctrl, base_pose)
        ctrl_cfg, pose_cfg, report = parse_cpp_overrides(cpp_text, base_ctrl, base_pose)
    else:
        ctrl_cfg, pose_cfg, report = parse_cpp_overrides(cpp_text)
        preset_warnings = load_preset_if_present(ctrl_cfg, pose_cfg)
    for warning in preset_warnings:
        print(f"[PRESET WARN] {warning}")
    print(f"[{'ERR' if report.errors else ('WARN' if report.warnings else 'OK')}] {label}: {report.summary()}")

    pygame.init()
    pygame.font.init()
    win_w, win_h = 1200, 800
    pygame.display.set_mode((win_w, win_h), DOUBLEBUF | OPENGL | RESIZABLE)
    pygame.display.set_caption("PoseWatch — Character Pose Viewer")
    font = pygame.font.SysFont("consolas", 15)
    hud = HudTextureOverlay(font)

    glEnable(GL_DEPTH_TEST)
    glEnable(GL_LIGHTING)
    glEnable(GL_LIGHT0)
    glEnable(GL_COLOR_MATERIAL)
    glEnable(GL_NORMALIZE)
    glShadeModel(GL_SMOOTH)
    glClearColor(0.11, 0.13, 0.16, 1.0)
    glLightfv(GL_LIGHT0, GL_POSITION, [4.0, 8.0, 6.0, 1.0])

    quadric = gluNewQuadric()
    gluQuadricDrawStyle(quadric, GLU_FILL)
    gluQuadricNormals(quadric, GLU_SMOOTH)

    state = ControllerState()
    bind_pose = build_pose(state, ctrl_cfg, pose_cfg)
    character_mesh = build_humanoid(bind_pose)

    modes = ("Idle", "Walk", "Run", "Sprint")
    mode_idx = 1
    playing = True
    show_mesh = True if pose_cfg.show_mesh_override is None else pose_cfg.show_mesh_override
    show_wire = False
    show_skel = True if pose_cfg.show_skel_override is None else pose_cfg.show_skel_override
    show_caps = True if pose_cfg.show_caps_override is None else pose_cfg.show_caps_override
    show_hud = True
    jump_queued = False
    status_line = f"{label}: {report.summary()}"
    status_color = (255, 110, 110) if report.errors else ((255, 205, 90) if report.warnings else (140, 235, 165))

    cam_yaw = -0.7
    cam_pitch = 0.25
    cam_dist = 3.2
    dragging = False
    last_mouse = (0, 0)
    clock = pygame.time.Clock()

    while True:
        dt = min(clock.tick(60) / 1000.0, 0.05)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                hud.destroy()
                pygame.quit()
                return
            if event.type == pygame.VIDEORESIZE:
                win_w, win_h = max(640, event.w), max(480, event.h)
                pygame.display.set_mode((win_w, win_h), DOUBLEBUF | OPENGL | RESIZABLE)
            if event.type == pygame.MOUSEWHEEL:
                mods = pygame.key.get_mods()
                if (mods & pygame.KMOD_SHIFT) and _selected_joint is not None:
                    cur = _manual_joint_offsets.get(_selected_joint, [0.0, 0.0, 0.0])
                    fwd = np.array([math.sin(state.facing_yaw), 0.0, -math.cos(state.facing_yaw)])
                    delta = fwd * (event.y * 0.03)
                    _manual_joint_offsets[_selected_joint] = [
                        cur[0] + float(delta[0]),
                        cur[1] + float(delta[1]),
                        cur[2] + float(delta[2]),
                    ]
                else:
                    cam_dist = clamp(cam_dist - event.y * 0.25, 1.1, 10.0)
            if event.type == pygame.MOUSEBUTTONDOWN:
                mods = pygame.key.get_mods()
                if event.button == 1 and (mods & pygame.KMOD_SHIFT):
                    mx, my = event.pos
                    best_name: Optional[str] = None
                    best_d2 = 24.0 * 24.0
                    for jname, (sx, sy, sz) in _last_projected_joints.items():
                        if 0.0 < sz < 1.0:
                            d2 = (sx - mx) ** 2 + (sy - my) ** 2
                            if d2 < best_d2:
                                best_d2 = d2
                                best_name = jname
                    _selected_joint = best_name
                    if best_name is not None:
                        _drag_active = True
                        _drag_depth_win = _last_projected_joints[best_name][2]
                        last_mouse = event.pos
                elif event.button in (2, 3):
                    dragging = True
                    last_mouse = event.pos
            if event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    _drag_active = False
                elif event.button in (2, 3):
                    dragging = False
            if event.type == pygame.MOUSEMOTION:
                if _drag_active and _selected_joint is not None:
                    prev_w = _screen_to_world_at_depth(last_mouse[0], last_mouse[1], win_h, _drag_depth_win)
                    curr_w = _screen_to_world_at_depth(event.pos[0], event.pos[1], win_h, _drag_depth_win)
                    last_mouse = event.pos
                    if prev_w is not None and curr_w is not None:
                        delta = curr_w - prev_w
                        cur = _manual_joint_offsets.get(_selected_joint, [0.0, 0.0, 0.0])
                        _manual_joint_offsets[_selected_joint] = [
                            cur[0] + float(delta[0]),
                            cur[1] + float(delta[1]),
                            cur[2] + float(delta[2]),
                        ]
                elif dragging:
                    dx = event.pos[0] - last_mouse[0]
                    dy = event.pos[1] - last_mouse[1]
                    last_mouse = event.pos
                    cam_yaw += dx * 0.008
                    cam_pitch = clamp(cam_pitch + dy * 0.008, -1.2, 1.35)
            if event.type == pygame.KEYDOWN:
                mods = pygame.key.get_mods()
                if event.key == pygame.K_1: mode_idx = 0
                elif event.key == pygame.K_2: mode_idx = 1
                elif event.key == pygame.K_3: mode_idx = 2
                elif event.key == pygame.K_4: mode_idx = 3
                elif event.key == pygame.K_p: playing = not playing
                elif event.key == pygame.K_t: _phase_freeze = not _phase_freeze
                elif event.key == pygame.K_LEFTBRACKET:
                    _phase_freeze = True
                    _phase_override = wrap_unit(_phase_override - 0.04)
                elif event.key == pygame.K_RIGHTBRACKET:
                    _phase_freeze = True
                    _phase_override = wrap_unit(_phase_override + 0.04)
                elif event.key == pygame.K_SPACE: jump_queued = True
                elif event.key == pygame.K_g:
                    state.stumble_active = not state.stumble_active
                    state.stumble_time = 0.0
                elif event.key == pygame.K_r:
                    state = ControllerState()
                    _phase_freeze = False
                elif event.key == pygame.K_BACKSPACE:
                    if mods & pygame.KMOD_SHIFT:
                        _manual_joint_offsets.clear()
                    elif _selected_joint in _manual_joint_offsets:
                        del _manual_joint_offsets[_selected_joint]
                elif event.key == pygame.K_m: show_mesh = not show_mesh
                elif event.key == pygame.K_w: show_wire = not show_wire
                elif event.key == pygame.K_s: show_skel = not show_skel
                elif event.key == pygame.K_c: show_caps = not show_caps
                elif event.key == pygame.K_h: show_hud = not show_hud
                elif event.key in (pygame.K_q, pygame.K_e): pass  # Continuous turn input is handled below.
                elif event.key == pygame.K_F9:
                    try:
                        export_pose_files(ctrl_cfg, pose_cfg, cpp_text)
                        status_line = "Exported pose_preset.json & overrides"
                        status_color = (140, 235, 165)
                    except Exception as exc:
                        print(f"[EXPORT ERR] {exc}")
                elif event.key == pygame.K_l:
                    dragging = False
                    _drag_active = False
                    res = open_cpp_dialog(cpp_text)
                    if res is not None:
                        cpp_text, src = res
                        new_ctrl, new_pose, rep = parse_cpp_overrides(cpp_text)
                        status_line = f"{src}: {rep.summary()}"
                        status_color = (255, 110, 110) if rep.errors else ((255, 205, 90) if rep.warnings else (140, 235, 165))
                        print(f"[{'ERR' if rep.errors else ('WARN' if rep.warnings else 'OK')}] {status_line}")
                        if rep.ok:
                            ctrl_cfg, pose_cfg = new_ctrl, new_pose
                            try:
                                export_pose_files(ctrl_cfg, pose_cfg, cpp_text)
                            except Exception as exc:
                                print(f"[EXPORT ERR] {exc}")
                            if pose_cfg.show_mesh_override is not None:
                                show_mesh = pose_cfg.show_mesh_override
                            if pose_cfg.show_skel_override is not None:
                                show_skel = pose_cfg.show_skel_override
                            if pose_cfg.show_caps_override is not None:
                                show_caps = pose_cfg.show_caps_override

        keys = pygame.key.get_pressed()
        state.strafe_input = float(bool(keys[pygame.K_d])) - float(bool(keys[pygame.K_a]))
        turn_input = float(bool(keys[pygame.K_e])) - float(bool(keys[pygame.K_q]))
        state.turn_rate = turn_input * min(ctrl_cfg.turn_speed, 2.2)
        if playing:
            state.facing_yaw = wrap_angle(state.facing_yaw + state.turn_rate * dt)
            step_controller(state, ctrl_cfg, modes[mode_idx], None, dt, jump_queued)
            jump_queued = False

        pose = build_pose(state, ctrl_cfg, pose_cfg)
        if pose_cfg.flip_arms:
            for key in ("clavicles", "shoulders", "elbows", "wrists", "hand_tips"):
                if key in pose and isinstance(pose[key], list):
                    pose[key] = list(reversed(pose[key]))

        # The interactive viewer and offline GIF captures share the same
        # procedural mesh, named rig, weights and material data.
        def to_root_local(value):
            if isinstance(value, np.ndarray) and value.shape == (3,):
                return value.astype(np.float64) - state.position
            if isinstance(value, list):
                return [to_root_local(item) for item in value]
            return value

        local_pose = {key: to_root_local(value) for key, value in pose.items()}
        skinned_vertices, skinned_normals = skin_humanoid(character_mesh, local_pose)
        skinned_vertices = skinned_vertices + state.position.astype(np.float32)

        glViewport(0, 0, win_w, win_h)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(48.0, win_w / float(win_h), 0.05, 100.0)

        target = state.position + np.array([0.0, 1.05, 0.0])
        eye = target + cam_dist * np.array([
            math.cos(cam_pitch) * math.sin(cam_yaw),
            math.sin(cam_pitch),
            math.cos(cam_pitch) * math.cos(cam_yaw),
        ])
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        gluLookAt(eye[0], eye[1], eye[2], target[0], target[1], target[2], 0.0, 1.0, 0.0)
        _last_projected_joints = _project_joints(pose, win_h)

        if show_caps:
            draw_grid_and_capsule(
                (float(state.position[0]), float(state.position[2])),
                ctrl_cfg.radius_m,
                ctrl_cfg.standing_height_m,
            )

        if show_mesh:
            glPolygonMode(GL_FRONT_AND_BACK, GL_LINE if show_wire else GL_FILL)
            glBegin(GL_TRIANGLES)
            for face in character_mesh.faces:
                for vertex_index in face:
                    colour = character_mesh.bind_colors[vertex_index]
                    normal = skinned_normals[vertex_index]
                    vertex = skinned_vertices[vertex_index]
                    glColor3f(float(colour[0]), float(colour[1]), float(colour[2]))
                    glNormal3f(float(normal[0]), float(normal[1]), float(normal[2]))
                    glVertex3f(float(vertex[0]), float(vertex[1]), float(vertex[2]))
            glEnd()
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)

        if show_skel:
            glDisable(GL_LIGHTING)
            glDisable(GL_DEPTH_TEST)
            glLineWidth(2.6)
            glColor3f(0.95, 0.22, 0.28)
            bones = [
                (pose["pelvis"], pose["spine_01"]),
                (pose["spine_01"], pose["spine_02"]),
                (pose["spine_02"], pose["chest"]),
                (pose["chest"], pose["neck"]),
                (pose["neck"], pose["head"]),
                (pose["pelvis"], pose["hips"][0]), (pose["hips"][0], pose["knees"][0]), (pose["knees"][0], pose["ankles"][0]), (pose["ankles"][0], pose["toes"][0]),
                (pose["pelvis"], pose["hips"][1]), (pose["hips"][1], pose["knees"][1]), (pose["knees"][1], pose["ankles"][1]), (pose["ankles"][1], pose["toes"][1]),
                (pose["chest"], pose["clavicles"][0]), (pose["clavicles"][0], pose["shoulders"][0]),
                (pose["shoulders"][0], pose["elbows"][0]), (pose["elbows"][0], pose["wrists"][0]), (pose["wrists"][0], pose["hand_tips"][0]),
                (pose["chest"], pose["clavicles"][1]), (pose["clavicles"][1], pose["shoulders"][1]),
                (pose["shoulders"][1], pose["elbows"][1]), (pose["elbows"][1], pose["wrists"][1]), (pose["wrists"][1], pose["hand_tips"][1]),
            ]
            glBegin(GL_LINES)
            for a, b in bones:
                glVertex3f(float(a[0]), float(a[1]), float(a[2]))
                glVertex3f(float(b[0]), float(b[1]), float(b[2]))
            glEnd()

            draw_joint_sphere(quadric, "pelvis", pose["pelvis"], 0.025)
            draw_joint_sphere(quadric, "spine_01", pose["spine_01"], 0.021)
            draw_joint_sphere(quadric, "spine_02", pose["spine_02"], 0.021)
            draw_joint_sphere(quadric, "chest", pose["chest"], 0.022)
            for idx, pt in enumerate(pose["hips"]):
                draw_joint_sphere(quadric, f"hips[{idx}]", pt, 0.024)
            for idx, pt in enumerate(pose["knees"]):
                draw_joint_sphere(quadric, f"knees[{idx}]", pt, 0.024)
            for idx, pt in enumerate(pose["ankles"]):
                draw_joint_sphere(quadric, f"ankles[{idx}]", pt, 0.024)
            for idx, pt in enumerate(pose["toes"]):
                draw_joint_sphere(quadric, f"toes[{idx}]", pt, 0.019)
            for idx, pt in enumerate(pose["clavicles"]):
                draw_joint_sphere(quadric, f"clavicles[{idx}]", pt, 0.020)
            for idx, pt in enumerate(pose["shoulders"]):
                draw_joint_sphere(quadric, f"shoulders[{idx}]", pt, 0.023)
            for idx, pt in enumerate(pose["elbows"]):
                draw_joint_sphere(quadric, f"elbows[{idx}]", pt, 0.022)
            for idx, pt in enumerate(pose["wrists"]):
                draw_joint_sphere(quadric, f"wrists[{idx}]", pt, 0.022)

            glColor3f(1.0, 0.72, 0.05)
            for pt in (pose["neck"], pose["head"], *pose["hand_tips"]):
                glPushMatrix()
                glTranslatef(float(pt[0]), float(pt[1]), float(pt[2]))
                gluSphere(quadric, 0.020, 10, 8)
                glPopMatrix()
            glEnable(GL_DEPTH_TEST)
            glEnable(GL_LIGHTING)

        if show_hud:
            speed_h = math.hypot(state.velocity[0], state.velocity[2])
            phase_txt = f"Phase: {_phase_override:.2f} [LOCK]" if _phase_freeze else "Phase: AUTO"
            sel_txt = f"Joint: {_selected_joint or 'none'} ({len(_manual_joint_offsets)} off)"
            stumble_txt = "STUMBLE:ON" if state.stumble_active else "STUMBLE:OFF"
            hud_lines = [
                ("CONTROLS [H to hide]", (145, 205, 255)),
                ("1/2/3/4 : Idle / Walk / Run / Sprint | A/D : Strafe", (232, 236, 242)),
                ("T / [/] : Freeze & Scrub Phase | G : Stumble", (232, 236, 242)),
                ("Shift+LMB Drag : Move Joint (Green)", (232, 236, 242)),
                ("Shift+Wheel : Depth | Bksp : Clear", (232, 236, 242)),
                ("Space/P/Q/E/R : Jump/Pause/Turn/Reset", (232, 236, 242)),
                ("M/W/S/C/L/F9 : Layers / C++ / Export", (232, 236, 242)),
                (
                    f"Mode: {modes[mode_idx]} ({speed_h:.2f} m/s) | {phase_txt} | {stumble_txt}",
                    (255, 215, 110),
                ),
                (f"{sel_txt} | {'PLAY' if playing else 'PAUSED'}", (180, 235, 195)),
                (status_line, status_color),
            ]
            hud.draw(win_w, win_h, hud_lines)

        pygame.display.flip()


if __name__ == "__main__":
    main()