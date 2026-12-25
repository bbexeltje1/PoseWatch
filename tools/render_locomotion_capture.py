#!/usr/bin/env python3
"""Render idle-versus-run GIF using PoseWatch's real controller and pose functions."""
from __future__ import annotations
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

WIDTH, HEIGHT, FPS, FRAME_COUNT = 1120, 620, 24, 96
SCALE, GROUND_Y = 235.0, 505
BG, PANEL, GRID = (14, 19, 28), (22, 30, 43), (39, 51, 67)
TEXT, MUTED = (235, 241, 249), (145, 160, 180)
IDLE, RUN, JOINT = (104, 190, 235), (255, 166, 82), (245, 232, 210)

def font(size, bold=False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default()

FONT_TITLE, FONT_LABEL, FONT_SMALL = font(27, True), font(19, True), font(14)

def project(point, root_z, center_x):
    x = center_x + ((root_z - float(point[2])) * 0.92 + float(point[0]) * 0.34) * SCALE
    y = GROUND_Y - float(point[1]) * SCALE
    return int(round(x)), int(round(y))

def draw_character(draw, data, root_z, center_x, accent, label):
    def p(name, index=None):
        value = data[name]
        if index is not None:
            value = value[index]
        return project(value, root_z, center_x)

    draw.ellipse((center_x - 74, GROUND_Y + 4, center_x + 74, GROUND_Y + 18), fill=(8, 12, 19))
    draw.line((center_x - 180, GROUND_Y + 1, center_x + 180, GROUND_Y + 1), fill=GRID, width=2)
    edges = [
        ("pelvis", None, "hips", 0), ("hips", 0, "knees", 0), ("knees", 0, "ankles", 0), ("ankles", 0, "toes", 0),
        ("pelvis", None, "hips", 1), ("hips", 1, "knees", 1), ("knees", 1, "ankles", 1), ("ankles", 1, "toes", 1),
        ("pelvis", None, "spine_01", None), ("spine_01", None, "spine_02", None),
        ("spine_02", None, "chest", None), ("chest", None, "neck", None), ("neck", None, "head", None),
        ("chest", None, "clavicles", 0), ("clavicles", 0, "shoulders", 0),
        ("shoulders", 0, "elbows", 0), ("elbows", 0, "wrists", 0), ("wrists", 0, "hand_tips", 0),
        ("chest", None, "clavicles", 1), ("clavicles", 1, "shoulders", 1),
        ("shoulders", 1, "elbows", 1), ("elbows", 1, "wrists", 1), ("wrists", 1, "hand_tips", 1),
    ]
    for a, ai, b, bi in edges:
        start = p(a, ai) if ai is not None else p(a)
        end = p(b, bi) if bi is not None else p(b)
        draw.line((start, end), fill=(7, 11, 17), width=17)
        draw.line((start, end), fill=accent, width=10)
        draw.line((start, end), fill=tuple(min(255, c + 32) for c in accent), width=3)

    joints = [p(k) for k in ("pelvis", "spine_01", "spine_02", "chest", "neck")]
    joints += [p("head")]
    for name in ("hips", "knees", "ankles", "shoulders", "elbows", "wrists"):
        joints.extend(p(name, i) for i in range(2))
    for x, y in joints:
        r = 5
        draw.ellipse((x-r, y-r, x+r, y+r), fill=JOINT, outline=(20, 26, 35), width=2)
    hx, hy = p("head")
    draw.ellipse((hx-16, hy-19, hx+16, hy+19), fill=(224, 194, 164), outline=(24, 29, 38), width=3)
    draw.text((center_x, 72), label, font=FONT_LABEL, fill=TEXT, anchor="mm")
    draw.text((center_x, 99), "PROCEDURAL SKELETON", font=FONT_SMALL, fill=MUTED, anchor="mm")

def render():
    ctrl, cfg = pose.ControllerConfig(), pose.PoseConfig()
    idle_state, run_state = pose.ControllerState(), pose.ControllerState()
    frames = []
    for _ in range(FRAME_COUNT):
        dt = 1.0 / FPS
        pose.step_controller(idle_state, ctrl, "Idle", None, dt, False)
        pose.step_controller(run_state, ctrl, "Run", None, dt, False)
        idle_pose = pose.build_pose(idle_state, ctrl, cfg)
        run_pose = pose.build_pose(run_state, ctrl, cfg)
        image = Image.new("RGB", (WIDTH, HEIGHT), BG)
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((24, 24, WIDTH//2-12, HEIGHT-24), radius=18, fill=PANEL, outline=GRID, width=2)
        draw.rounded_rectangle((WIDTH//2+12, 24, WIDTH-24, HEIGHT-24), radius=18, fill=PANEL, outline=GRID, width=2)
        draw.text((WIDTH//2, 39), "POSEWATCH  /  LOCOMOTION LAB", font=FONT_TITLE, fill=TEXT, anchor="mm")
        draw.line((WIDTH//2, 58, WIDTH//2, HEIGHT-48), fill=GRID, width=2)
        draw_character(draw, idle_pose, float(idle_state.position[2]), WIDTH//4, IDLE, "IDLE")
        draw_character(draw, run_pose, float(run_state.position[2]), WIDTH*3//4, RUN, "RUN")
        draw.text((WIDTH//4, HEIGHT-58), "Relaxed stance  |  subtle weight shift", font=FONT_SMALL, fill=MUTED, anchor="mm")
        draw.text((WIDTH*3//4, HEIGHT-58), "Distance-driven gait  |  foot IK  |  arm counter-swing", font=FONT_SMALL, fill=MUTED, anchor="mm")
        frames.append(image)
    out = ROOT / "captures"
    out.mkdir(parents=True, exist_ok=True)
    frames[0].save(out / "idle-vs-running.gif", save_all=True, append_images=frames[1:],
                   duration=round(1000/FPS), loop=0, optimize=True, disposal=2)
    frames[0].save(out / "idle-vs-running-preview.png", optimize=True)
    print(f"Rendered {len(frames)} frames at {FPS} FPS.")

if __name__ == "__main__":
    render()
