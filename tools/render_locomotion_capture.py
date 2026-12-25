#!/usr/bin/env python3
"""Render a focused, full-frame running cycle from PoseWatch's real pose and mesh builders."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pose_viewer_3 as pose  # noqa: E402

pose._phase_override = 0.0
pose._phase_freeze = False
pose._manual_joint_offsets = {}

WIDTH, HEIGHT, FPS, FRAME_COUNT = 1600, 1040, 24, 120
# Increment this whenever animation, rig/mesh, camera, or capture layout changes.
CAPTURE_VERSION = "v0.6"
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
BINDINGS = [
    ("Pelvis", "Pelvis"), ("Torso", "Torso"), ("Neck", "Neck"), ("Head", "Head"),
    ("UpperArm", "LeftUpperArm"), ("Forearm", "LeftForearm"),
    ("UpperArm", "RightUpperArm"), ("Forearm", "RightForearm"),
    ("Thigh", "LeftThigh"), ("Shin", "LeftShin"), ("Foot", "LeftFoot"),
    ("Thigh", "RightThigh"), ("Shin", "RightShin"), ("Foot", "RightFoot"),
]


def camera_basis():
    eye = np.array([5.8, 1.9, 0.65], dtype=np.float64)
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
    light = np.array([-0.35, 0.82, 0.45], dtype=np.float64)
    light /= np.linalg.norm(light)
    intensity = 0.48 + 0.52 * max(0.0, float(np.dot(n, light)))
    tint = 0.78 + 0.22 * (sum(accent) / (3.0 * 255.0))
    return tuple(max(0, min(255, int(c * intensity * tint))) for c in rgb)


def render_mesh(draw, state, pose_data, templates, panel_box, accent):
    x0, y0, x1, y1 = panel_box
    cx, ground_y = (x0 + x1) // 2, y1 - 92
    # Ground reference and a soft contact shadow keep foot placement readable.
    draw.line((x0 + 34, ground_y, x1 - 34, ground_y), fill=GRID, width=2)
    draw.ellipse((cx - 74, ground_y - 5, cx + 74, ground_y + 8), fill=(12, 18, 27))
    draw.ellipse((cx - 52, ground_y - 3, cx + 52, ground_y + 5), fill=(9, 14, 22))

    mats = pose.build_bone_transforms(pose_data, state.facing_yaw, 0.050)
    root = state.position.copy()
    focal = 1500.0
    camera_distance = 4.9
    target_up = float(np.dot(np.array([0.0, 0.92, 0.0]), CAM_UP))
    triangles = []

    for part_name, bone_name in BINDINGS:
        mesh_name = part_name
        tris, base_color = templates[mesh_name]
        matrix = mats[bone_name].astype(np.float64)
        for a, b, c, normal in tris:
            local = np.stack((a, b, c), axis=0).astype(np.float64)
            world = (matrix[:3, :3] @ local.T).T + matrix[:3, 3]
            world -= root
            camera = np.stack((
                world @ CAM_RIGHT,
                world @ CAM_UP,
                world @ CAM_FORWARD,
            ), axis=1)
            depth = camera[:, 2] + camera_distance
            if np.min(depth) <= 0.1:
                continue
            points = []
            for px, py, pz in camera:
                z = pz + camera_distance
                points.append((cx + focal * px / z, ground_y - focal * (py - target_up) / z))
            avg_depth = float(np.mean(depth))
            n_world = matrix[:3, :3] @ np.asarray(normal, dtype=np.float64)
            color = shade(tuple(int(v * 255) for v in base_color), n_world, accent)
            triangles.append((avg_depth, points, color))

    # Painter's order: far surfaces first. The actual PoseWatch loft meshes are used.
    triangles.sort(key=lambda item: item[0], reverse=True)
    for _, points, color in triangles:
        draw.polygon(points, fill=color)


def render():
    ctrl = pose.ControllerConfig()
    cfg = pose.PoseConfig()
    templates = pose.build_part_templates()
    state = pose.ControllerState()
    frames = []

    for frame_index in range(FRAME_COUNT):
        dt = 1.0 / FPS
        pose.step_controller(state, ctrl, "Run", None, dt, False)
        pose_data = pose.build_pose(state, ctrl, cfg)

        image = Image.new("RGB", (WIDTH, HEIGHT), BG)
        draw = ImageDraw.Draw(image)
        draw.text((WIDTH // 2, 42), "POSEWATCH  /  RUNNING CYCLE",
                  font=TITLE, fill=TEXT, anchor="mm")
        draw.text((WIDTH // 2, 78),
                  "Continuous forward run  •  full-body motion study  •  4.2 m/s",
                  font=SMALL, fill=MUTED, anchor="mm")
        draw.rounded_rectangle((WIDTH - 176, 20, WIDTH - 28, 54),
                               radius=10, fill=(35, 48, 65), outline=GRID, width=1)
        draw.text((WIDTH - 102, 37), f"RUN {CAPTURE_VERSION}",
                  font=SMALL, fill=TEXT, anchor="mm")
        draw.rounded_rectangle((70, 112, WIDTH - 70, HEIGHT - 70),
                               radius=24, fill=PANEL, outline=GRID, width=2)
        draw.text((102, 145), "RUN", font=LABEL, fill=ACCENTS["RUN"])
        render_mesh(draw, state, pose_data, templates,
                    (92, 170, WIDTH - 92, HEIGHT - 92), ACCENTS["RUN"])
        speed = float(np.linalg.norm(state.velocity[[0, 2]]))
        draw.text((104, HEIGHT - 112), f"{speed:0.2f} m/s",
                  font=SMALL, fill=ACCENTS["RUN"], anchor="lm")
        frames.append(image)

    out = ROOT / "captures"
    out.mkdir(parents=True, exist_ok=True)
    versioned_gif = out / f"running-cycle-{CAPTURE_VERSION}.gif"
    versioned_preview = out / f"running-cycle-{CAPTURE_VERSION}-preview.png"
    frames[0].save(versioned_gif, save_all=True,
                   append_images=frames[1:], duration=round(1000 / FPS),
                   loop=0, optimize=True, disposal=2)
    frames[min(FRAME_COUNT - 1, FPS * 2)].save(versioned_preview, optimize=True)
    frames[0].save(out / "running-cycle.gif", save_all=True,
                   append_images=frames[1:], duration=round(1000 / FPS),
                   loop=0, optimize=True, disposal=2)
    frames[min(FRAME_COUNT - 1, FPS * 2)].save(
        out / "running-cycle-preview.png", optimize=True
    )
    print(f"Rendered {len(frames)} full-frame running poses at {FPS} FPS: {CAPTURE_VERSION}")

if __name__ == "__main__":
    render()
