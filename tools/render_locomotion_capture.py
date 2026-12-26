#!/usr/bin/env python3
"""Render four-gait comparison from PoseWatch's real controller, pose and mesh builders."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pose_viewer_3 as pose  # noqa: E402
sys.path.insert(0, str(ROOT / "tools"))

from procedural_body import build_humanoid, skin_humanoid

WIDTH, HEIGHT, FPS, FRAME_COUNT = 1600, 1040, 18, 48
# Increment this whenever animation, rig/mesh, camera, or capture layout changes.
CAPTURE_VERSION = "v0.32"  # Android Maxim material/face mesh pass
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
    view = np.array([0.0, 0.18, 1.0], dtype=np.float64)
    view /= np.linalg.norm(view)
    half_vector = light + view
    half_vector /= max(float(np.linalg.norm(half_vector)), 1e-8)

    # Broad polymer highlights preserve sculpted anatomy without looking like chrome.
    diffuse = abs(float(np.dot(n, light)))
    specular = max(float(np.dot(n, half_vector)), 0.0) ** 24
    intensity = 0.50 + 0.50 * diffuse
    highlight = 34.0 * specular
    return tuple(max(0, min(255, int(c * intensity + highlight))) for c in rgb)


def render_mesh(draw, state, pose_data, mesh, panel_box, accent):
    x0, y0, x1, y1 = panel_box
    cx, ground_y = (x0 + x1) // 2, y1 - 92
    draw.line((x0 + 34, ground_y, x1 - 34, ground_y), fill=GRID, width=2)
    draw.ellipse((cx - 66, ground_y - 4, cx + 66, ground_y + 7), fill=(18, 24, 33))

    # A single bind-pose mesh is skinned by the same named rig for every frame.
    def to_root_local(value):
        if isinstance(value, np.ndarray) and value.shape == (3,):
            return value.astype(np.float64) - state.position
        if isinstance(value, list):
            return [to_root_local(item) for item in value]
        return value
    local_pose = {key: to_root_local(value) for key, value in pose_data.items()}
    vertices, normals = skin_humanoid(mesh, local_pose)
    faces = mesh.faces
    focal, camera_distance = 1040.0, 5.35
    target_up = 0.0
    camera = np.stack((vertices @ CAM_RIGHT, vertices @ CAM_UP, vertices @ CAM_FORWARD), axis=1)
    depths = camera[:, 2] + camera_distance
    valid = np.all(depths[faces] > 0.1, axis=1)
    faces = faces[valid]
    triangles = []
    # The same skinned mesh used by the interactive viewer carries per-vertex
    # material colours. Face averaging is deliberately per-vertex so colour
    # regions follow the anatomy rather than being assigned per body part.
    vertex_colors = mesh.bind_colors
    for face in faces:
        points3 = camera[face]
        points = [(cx + focal*px/(pz+camera_distance),
                   ground_y - focal*(py-target_up)/(pz+camera_distance))
                  for px, py, pz in points3]
        normal = np.mean(normals[face], axis=0)
        material = np.mean(vertex_colors[face], axis=0)
        base_rgb = tuple(int(max(0.0, min(1.0, float(v))) * 255) for v in material)
        color = shade(base_rgb, normal, accent)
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
    bind_pose = None
    character_mesh = None

    for frame_index in range(FRAME_COUNT):
        dt = 1.0 / FPS
        poses = {}
        for name, mode, _ in modes:
            state = states[name]
            pose.step_controller(state, ctrl, mode, None, dt, False)
            poses[name] = pose.build_pose(state, ctrl, cfg)
            if name == "IDLE" and bind_pose is None:
                bind_pose = poses[name]
                character_mesh = build_humanoid(bind_pose)

        image = Image.new("RGB", (WIDTH, HEIGHT), BG)
        draw = ImageDraw.Draw(image)
        draw.text((WIDTH // 2, 34), "POSEWATCH  /  LOCOMOTION STUDY",
                  font=TITLE, fill=TEXT, anchor="mm")
        draw.text((WIDTH // 2, 67), "Idle • walk • run • sprint  •  one rigged anatomical mesh  •  weighted skeletal deformation",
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
            render_mesh(draw, states[name], poses[name], character_mesh,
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
