#!/usr/bin/env python3
"""Render four-gait comparison from PoseWatch's real controller, pose and mesh builders."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from skimage.measure import marching_cubes


def _capsule_field(x, y, z, a, b, radius):
    ab = b - a
    denom = max(float(np.dot(ab, ab)), 1.0e-8)
    t = np.clip(((x-a[0])*ab[0] + (y-a[1])*ab[1] + (z-a[2])*ab[2]) / denom, 0.0, 1.0)
    dx, dy, dz = x-(a[0]+t*ab[0]), y-(a[1]+t*ab[1]), z-(a[2]+t*ab[2])
    return np.sqrt(dx*dx + dy*dy + dz*dz) - radius


def _ellipsoid_field(x, y, z, center, radii):
    qx, qy, qz = (x-center[0])/radii[0], (y-center[1])/radii[1], (z-center[2])/radii[2]
    k0 = np.sqrt(qx*qx + qy*qy + qz*qz)
    k1 = np.sqrt((qx/radii[0])**2 + (qy/radii[1])**2 + (qz/radii[2])**2)
    return k0*(k0-1.0)/np.maximum(k1, 1.0e-6)


def _smooth_union(a, b, width=0.075):
    h = np.clip(0.5 + 0.5*(b-a)/width, 0.0, 1.0)
    return b*(1.0-h) + a*h - width*h*(1.0-h)


def build_unified_body(pose_data, root_position, spacing=0.045):
    """Build one watertight athlete surface from pose-driven SDF primitives."""
    root = np.asarray(root_position, dtype=np.float64)
    local = lambda value: np.asarray(value, dtype=np.float64) - root
    x0, y0, z0 = -0.52, -0.08, -0.66
    xs = np.arange(x0, 0.52+spacing, spacing, dtype=np.float32)
    ys = np.arange(y0, 2.02+spacing, spacing, dtype=np.float32)
    zs = np.arange(z0, 0.66+spacing, spacing, dtype=np.float32)
    x, y, z = np.meshgrid(xs, ys, zs, indexing="ij")
    pelvis, chest, neck, head = (local(pose_data[k]) for k in ("pelvis", "chest", "neck", "head"))
    hips, knees, ankles, toes = ([local(v) for v in pose_data[k]] for k in ("hips", "knees", "ankles", "toes"))
    shoulders, elbows, wrists, hands = ([local(v) for v in pose_data[k]] for k in ("shoulders", "elbows", "wrists", "hand_tips"))
    field = _ellipsoid_field(x, y, z, pelvis, (0.225, 0.165, 0.155))
    field = _smooth_union(field, _capsule_field(x, y, z, pelvis+[0.0, 0.04, 0.0], chest, 0.175))
    field = _smooth_union(field, _capsule_field(x, y, z, chest, neck, 0.073))
    field = _smooth_union(field, _ellipsoid_field(x, y, z, head, (0.132, 0.225, 0.124)))
    for side in range(2):
        field = _smooth_union(field, _capsule_field(x, y, z, shoulders[side], elbows[side], 0.071))
        field = _smooth_union(field, _capsule_field(x, y, z, elbows[side], wrists[side], 0.056))
        field = _smooth_union(field, _ellipsoid_field(x, y, z, hands[side], (0.052, 0.072, 0.043)))
        field = _smooth_union(field, _capsule_field(x, y, z, hips[side], knees[side], 0.112))
        field = _smooth_union(field, _capsule_field(x, y, z, knees[side], ankles[side], 0.077))
        field = _smooth_union(field, _capsule_field(x, y, z, ankles[side], toes[side], 0.060))
    verts, faces, normals, _ = marching_cubes(field, level=0.0, spacing=(spacing, spacing, spacing), allow_degenerate=False)
    verts += np.array([x0, y0, z0], dtype=np.float32)
    return verts.astype(np.float32), faces.astype(np.int32), normals.astype(np.float32)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pose_viewer_3 as pose  # noqa: E402
from procedural_body import build_body_surface  # noqa: E402

pose._phase_override = 0.0
pose._phase_freeze = False
pose._manual_joint_offsets = {}

WIDTH, HEIGHT, FPS, FRAME_COUNT = 1600, 1040, 18, 48
# Increment this whenever animation, rig/mesh, camera, or capture layout changes.
CAPTURE_VERSION = "v0.14"
BG = (11, 16, 24)
PANEL = (19, 27, 39)
GRID = (39, 51, 67)
TEXT = (235, 241, 249)
MUTED = (145, 160, 180)
ACCENTS = {
    "IDLE": (95, 190, 225),
    "WALK": (111, 205, 157),
    "RUN": (255, 166, 82),
    "SPRINT": (235, 112, 118),
}
FONT_PATHS = {
    False: ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf"),
    True: ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "C:/Windows/Fonts/arialbd.ttf"),
}


def font(size: int, bold: bool = False):
    for path in FONT_PATHS[bold]:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


TITLE, LABEL, SMALL = font(28, True), font(21, True), font(15)

def camera_basis():
    eye = np.array([5.5, 2.30, -4.5], dtype=np.float64)
    target = np.array([0.0, 0.92, 0.0], dtype=np.float64)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return eye, right, up, forward


EYE, CAM_RIGHT, CAM_UP, CAM_FORWARD = camera_basis()


def shade(rgb, normal, accent):
    n = np.asarray(normal, dtype=np.float64)
    length = float(np.linalg.norm(n))
    if length > 1e-8:
        n /= length
    light = np.array([0.30, 0.82, -0.50], dtype=np.float64)
    light /= np.linalg.norm(light)
    intensity = 0.48 + 0.52 * max(0.0, float(np.dot(n, light)))
    tint = 0.78 + 0.22 * (sum(accent) / (3.0 * 255.0))
    return tuple(max(0, min(255, int(c * intensity * tint))) for c in rgb)


def render_mesh(draw, state, pose_data, templates, panel_box, accent):
    x0, y0, x1, y1 = panel_box
    cx, ground_y = (x0 + x1) // 2, y1 - 92
    draw.line((x0 + 34, ground_y, x1 - 34, ground_y), fill=GRID, width=2)
    draw.ellipse((cx - 66, ground_y - 4, cx + 66, ground_y + 7), fill=(18, 24, 33))

    vertices, faces, normals = build_unified_body(pose_data, state.position)
    focal, camera_distance = 1040.0, 5.35
    target_up = float(np.dot(np.array([0.0, 0.92, 0.0]), CAM_UP))
    camera = np.stack((vertices @ CAM_RIGHT, vertices @ CAM_UP, vertices @ CAM_FORWARD), axis=1)
    depths = camera[:, 2] + camera_distance
    valid = np.all(depths[faces] > 0.1, axis=1)
    faces = faces[valid]
    triangles = []
    skin = (0.66, 0.70, 0.75)
    for face in faces:
        points3 = camera[face]
        points = [(cx + focal*px/(pz+camera_distance),
                   ground_y - focal*(py-target_up)/(pz+camera_distance))
                  for px, py, pz in points3]
        normal = np.mean(normals[face], axis=0)
        color = shade(tuple(int(v*255) for v in skin), normal, accent)
        triangles.append((float(np.mean(depths[face])), points, color))
    triangles.sort(key=lambda item: item[0], reverse=True)
    for _, points, color in triangles:
        draw.polygon(points, fill=color)


def render():
    ctrl = pose.ControllerConfig()
    cfg = pose.PoseConfig()
    templates = None
    modes = [
        ("IDLE", "Idle", "Settled stance  •  subtle postural motion"),
        ("WALK", "Walk", "2.1 m/s  •  longer support  •  measured cadence"),
        ("RUN", "Run", "4.2 m/s  •  controlled stride  •  counter-swing"),
        ("SPRINT", "Sprint", "6.2 m/s  •  faster cadence  •  compact recovery"),
    ]
    states = {name: pose.ControllerState() for name, _, _ in modes}
    frames = []

    for frame_index in range(FRAME_COUNT):
        dt = 1.0 / FPS
        poses = {}
        for name, mode, _ in modes:
            state = states[name]
            pose.step_controller(state, ctrl, mode, None, dt, False)
            poses[name] = pose.build_pose(state, ctrl, cfg)

        image = Image.new("RGB", (WIDTH, HEIGHT), BG)
        draw = ImageDraw.Draw(image)
        draw.text((WIDTH // 2, 34), "POSEWATCH  /  LOCOMOTION STUDY",
                  font=TITLE, fill=TEXT, anchor="mm")
        draw.text((WIDTH // 2, 67), "Idle • walk • run • sprint  •  connected procedural loft meshes",
                  font=SMALL, fill=MUTED, anchor="mm")
        draw.rounded_rectangle((WIDTH - 176, 20, WIDTH - 28, 54),
                               radius=10, fill=(35, 48, 65), outline=GRID, width=1)
        draw.text((WIDTH - 102, 37), f"CAPTURE {CAPTURE_VERSION}",
                  font=SMALL, fill=TEXT, anchor="mm")

        margin_x, gap_x, top, gap_y = 34, 24, 100, 24
        panel_w = (WIDTH - 2 * margin_x - gap_x) // 2
        panel_h = (HEIGHT - top - 48 - gap_y) // 2
        for index, (name, _, description) in enumerate(modes):
            col, row = index % 2, index // 2
            x0 = margin_x + col * (panel_w + gap_x)
            y0 = top + row * (panel_h + gap_y)
            box = (x0, y0, x0 + panel_w, y0 + panel_h)
            accent = ACCENTS[name]
            draw.rounded_rectangle(box, radius=18, fill=PANEL, outline=GRID, width=2)
            draw.rounded_rectangle((x0 + 16, y0 + 15, x0 + 116, y0 + 49),
                                   radius=10, fill=accent)
            draw.text((x0 + 66, y0 + 32), name, font=LABEL, fill=(12, 18, 26), anchor="mm")
            draw.text((x0 + panel_w - 18, y0 + 32), description,
                      font=SMALL, fill=MUTED, anchor="rm")
            render_mesh(draw, states[name], poses[name],
                        (x0 + 12, y0 + 56, x0 + panel_w - 12, y0 + panel_h - 12), accent)
            speed = float(np.linalg.norm(states[name].velocity[[0, 2]]))
            draw.text((x0 + 24, y0 + panel_h - 26), f"{speed:0.2f} m/s",
                      font=SMALL, fill=accent, anchor="lm")

        frames.append(image)

    out = ROOT / "captures"
    out.mkdir(parents=True, exist_ok=True)
    versioned_gif = out / f"four-gait-comparison-{CAPTURE_VERSION}.gif"
    versioned_preview = out / f"four-gait-comparison-{CAPTURE_VERSION}-preview.png"
    frames[0].save(versioned_gif, save_all=True,
                   append_images=frames[1:], duration=round(1000 / FPS),
                   loop=0, optimize=True, disposal=2)
    frames[min(FRAME_COUNT - 1, FPS * 2)].save(versioned_preview, optimize=True)
    # Stable latest links remain convenient; versioned files preserve history.
    frames[0].save(out / "four-gait-comparison.gif", save_all=True,
                   append_images=frames[1:], duration=round(1000 / FPS),
                   loop=0, optimize=True, disposal=2)
    frames[min(FRAME_COUNT - 1, FPS * 2)].save(
        out / "four-gait-comparison-preview.png", optimize=True
    )
    print(f"Rendered {len(frames)} frames at {FPS} FPS: {CAPTURE_VERSION}")


if __name__ == "__main__":
    render()
