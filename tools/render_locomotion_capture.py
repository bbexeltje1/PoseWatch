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
from procedural_body import build_body_surface  # noqa: E402

pose._phase_override = 0.0
pose._phase_freeze = False
pose._manual_joint_offsets = {}

WIDTH, HEIGHT, FPS, FRAME_COUNT = 1600, 1040, 18, 72
# Increment this whenever animation, rig/mesh, camera, or capture layout changes.
CAPTURE_VERSION = "v0.11"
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
    eye = np.array([4.8, 2.25, 5.8], dtype=np.float64)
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


def render_mesh(draw, state, pose_data, panel_box, accent):
    x0, y0, x1, y1 = panel_box
    cx, ground_y = (x0 + x1) // 2, y1 - 92
    draw.line((x0 + 34, ground_y, x1 - 34, ground_y), fill=GRID, width=2)
    draw.ellipse((cx - 66, ground_y - 4, cx + 66, ground_y + 8), fill=(15, 21, 29))
    draw.ellipse((cx - 43, ground_y - 2, cx + 43, ground_y + 5), fill=(11, 16, 24))

    # Build one watertight-style implicit surface from the animated anatomical
    # volumes. Recenter world-space pose points so the mesh stays origin-local.
    local_pose = dict(pose_data)
    root = state.position.copy()
    point_keys = ("pelvis", "spine_01", "spine_02", "chest", "neck", "head",
                  "hips", "knees", "ankles", "toes", "clavicles", "shoulders",
                  "elbows", "wrists", "hand_tips")
    for key in point_keys:
        value = pose_data[key]
        if isinstance(value, list):
            local_pose[key] = [np.asarray(v, dtype=np.float32) - root.astype(np.float32) for v in value]
        else:
            local_pose[key] = np.asarray(value, dtype=np.float32) - root.astype(np.float32)

    surface = build_body_surface(local_pose, resolution=(30, 66, 26))
    vertices = surface.vertices.astype(np.float64)
    camera = np.stack((vertices @ CAM_RIGHT, vertices @ CAM_UP, vertices @ CAM_FORWARD), axis=1)
    depths = camera[:, 2] + 5.35
    visible = depths > 0.1
    focal = 1120.0
    target_up = float(np.dot(np.array([0.0, 0.92, 0.0]), CAM_UP))
    screen = np.empty((len(vertices), 2), dtype=np.float64)
    screen[:, 0] = cx + focal * camera[:, 0] / np.maximum(depths, 0.1)
    screen[:, 1] = ground_y - focal * (camera[:, 1] - target_up) / np.maximum(depths, 0.1)

    light = np.array([-0.35, 0.82, 0.45], dtype=np.float64)
    light /= np.linalg.norm(light)
    tri_depth = depths[surface.faces].mean(axis=1)
    order = np.argsort(tri_depth)[::-1]
    for face_id in order:
        ids = surface.faces[face_id]
        if not np.all(visible[ids]):
            continue
        pts = [tuple(screen[i]) for i in ids]
        n = surface.normals[ids].mean(axis=0).astype(np.float64)
        n /= max(float(np.linalg.norm(n)), 1.0e-8)
        centroid = vertices[ids].mean(axis=0)
        height = float(centroid[1])
        lateral = abs(float(centroid[0]))
        if height < 0.14:
            base = np.array([0.075, 0.090, 0.115])       # running shoes
        elif height < 0.91 and lateral < 0.27:
            base = np.array([0.70, 0.43, 0.32])         # exposed skin
        elif height < 1.16:
            base = np.array([0.105, 0.125, 0.155])      # fitted shorts
        elif height < 1.59 and lateral < 0.31:
            base = np.array([0.48, 0.075, 0.105])       # reference-red training top
        elif height >= 1.59 or lateral > 0.31:
            base = np.array([0.72, 0.49, 0.38])         # head, neck and arms
        else:
            base = np.array([0.70, 0.43, 0.32])
        diffuse = 0.28 + 0.72 * max(0.0, float(np.dot(n, light)))
        view_dir = np.array([4.8, 2.25, 5.8], dtype=np.float64)
        view_dir /= np.linalg.norm(view_dir)
        rim = 0.10 * max(0.0, 1.0 - abs(float(np.dot(n, view_dir))))
        color = tuple(int(np.clip(v * (diffuse + rim) * 255.0, 0, 255)) for v in base)
        draw.polygon(pts, fill=color)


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
