#!/usr/bin/env python3
"""Render a clean, single-character running cycle from PoseWatch's real rig."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import pose_viewer_3 as pose  # noqa: E402
from procedural_body import build_humanoid, skin_humanoid  # noqa: E402

WIDTH, HEIGHT = 1100, 1120
FPS, FRAME_COUNT = 30, 60
CAPTURE_VERSION = "v0.9"

BG_TOP = (13, 19, 28)
BG_BOTTOM = (22, 30, 42)
TEXT = (235, 241, 248)
MUTED = (140, 157, 177)
ACCENT = (245, 153, 78)
GRID = (42, 55, 72)

FONT_PATHS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "C:/Windows/Fonts/arial.ttf",
)
BOLD_FONT_PATHS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
)


def load_font(size: int, bold: bool = False):
    for path in (BOLD_FONT_PATHS if bold else FONT_PATHS):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


TITLE = load_font(31, True)
SUBTITLE = load_font(16)
LABEL = load_font(18, True)
SMALL = load_font(14)


def camera_basis():
    target = np.array([0.0, 0.98, 0.0], dtype=np.float64)
    eye = target + np.array([4.3, 1.20, -4.5], dtype=np.float64)
    delta = target - eye
    distance = float(np.linalg.norm(delta))
    forward = delta / distance
    right = np.cross(forward, np.array([0.0, 1.0, 0.0], dtype=np.float64))
    right /= max(float(np.linalg.norm(right)), 1e-9)
    up = np.cross(right, forward)
    up /= max(float(np.linalg.norm(up)), 1e-9)
    return target, distance, right, up, forward


TARGET, CAMERA_DISTANCE, CAM_RIGHT, CAM_UP, CAM_FORWARD = camera_basis()
LIGHT = np.array([-0.42, 0.78, -0.46], dtype=np.float64)
LIGHT /= np.linalg.norm(LIGHT)
VIEW = -CAM_FORWARD
HALF_VECTOR = LIGHT + VIEW
HALF_VECTOR /= max(float(np.linalg.norm(HALF_VECTOR)), 1e-9)


def make_background():
    rows = np.linspace(0.0, 1.0, HEIGHT, dtype=np.float32)[:, None, None]
    top = np.asarray(BG_TOP, dtype=np.float32)[None, None, :]
    bottom = np.asarray(BG_BOTTOM, dtype=np.float32)[None, None, :]
    row_colors = (top * (1.0 - rows) + bottom * rows).astype(np.uint8)
    pixels = np.repeat(row_colors, WIDTH, axis=1)
    return Image.fromarray(pixels, mode="RGB")


def shade(base_rgb, normal):
    n = np.asarray(normal, dtype=np.float64)
    length = float(np.linalg.norm(n))
    if length <= 1e-9:
        return tuple(int(v) for v in base_rgb)
    n /= length
    diffuse = max(float(np.dot(n, LIGHT)), 0.0)
    specular = max(float(np.dot(n, HALF_VECTOR)), 0.0) ** 36
    # Satin polymer: broad diffuse light with small, restrained highlights.
    intensity = 0.43 + 0.72 * diffuse
    highlight = 30.0 * specular
    return tuple(
        max(0, min(255, int(float(c) * intensity + highlight)))
        for c in base_rgb
    )


def to_root_local(value, root_position):
    if isinstance(value, np.ndarray) and value.shape == (3,):
        return value.astype(np.float64) - root_position
    if isinstance(value, list):
        return [to_root_local(item, root_position) for item in value]
    return value


def project_vertices(vertices, center_x, center_y, focal):
    relative = np.asarray(vertices, dtype=np.float64) - TARGET[None, :]
    camera_x = relative @ CAM_RIGHT
    camera_y = relative @ CAM_UP
    camera_z = relative @ CAM_FORWARD + CAMERA_DISTANCE
    safe_z = np.maximum(camera_z, 0.05)
    screen_x = center_x + focal * camera_x / safe_z
    screen_y = center_y - focal * camera_y / safe_z
    return np.column_stack((screen_x, screen_y)), camera_z


def render_character(draw, state, pose_data, mesh):
    local_pose = {
        key: to_root_local(value, state.position)
        for key, value in pose_data.items()
    }
    vertices, normals = skin_humanoid(mesh, local_pose)
    center_x, center_y, focal = WIDTH // 2, 600, 2630.0
    projected, depths = project_vertices(vertices, center_x, center_y, focal)

    faces = mesh.faces
    face_normals = normals[faces].mean(axis=1)
    facing = face_normals @ VIEW
    # Back faces are omitted; this prevents depth-sort artefacts through the
    # body and makes the silhouette read as one solid, continuous surface.
    visible = facing > -0.01
    visible &= np.all(depths[faces] > 0.05, axis=1)
    visible_indices = np.flatnonzero(visible)
    visible_faces = faces[visible_indices]

    triangle_order = np.argsort(depths[visible_faces].mean(axis=1))[::-1]
    vertex_colors = mesh.bind_colors
    for order_index in triangle_order:
        face = visible_faces[order_index]
        points = projected[face]
        if not np.isfinite(points).all():
            continue
        if (
            points[:, 0].max() < -4
            or points[:, 0].min() > WIDTH + 4
            or points[:, 1].max() < -4
            or points[:, 1].min() > HEIGHT + 4
        ):
            continue
        normal = face_normals[visible_indices[order_index]]
        material = vertex_colors[face].mean(axis=0)
        base = tuple(int(max(0.0, min(1.0, float(v))) * 255) for v in material)
        color = shade(base, normal)
        draw.polygon(
            [(float(point[0]), float(point[1])) for point in points],
            fill=color,
        )


def render_frame(state, pose_data, mesh, frame_index, stable_speed):
    image = make_background()
    draw = ImageDraw.Draw(image)

    # Minimal studio floor and a soft contact shadow; keep the character large.
    ground_relative = np.array([0.0, 0.0, 0.0]) - TARGET
    ground_x = WIDTH // 2 + 2630.0 * float(ground_relative @ CAM_RIGHT) / CAMERA_DISTANCE
    ground_y = 600 - 2630.0 * float(ground_relative @ CAM_UP) / CAMERA_DISTANCE
    shadow = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    shadow_draw = ImageDraw.Draw(shadow)
    shadow_draw.ellipse(
        (ground_x - 118, ground_y - 10, ground_x + 118, ground_y + 18),
        fill=(0, 0, 0, 112),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(15))
    image = Image.alpha_composite(image.convert("RGBA"), shadow).convert("RGB")
    draw = ImageDraw.Draw(image)
    draw.line(
        (80, ground_y + 18, WIDTH - 80, ground_y + 18),
        fill=GRID,
        width=2,
    )

    render_character(draw, state, pose_data, mesh)

    draw.text((WIDTH // 2, 37), "POSEWATCH  /  RUNNING CYCLE",
              font=TITLE, fill=TEXT, anchor="mm")
    draw.text((WIDTH // 2, 70), "Android Maxim-inspired procedural mesh  •  continuous skinned surface",
              font=SUBTITLE, fill=MUTED, anchor="mm")
    draw.rounded_rectangle((WIDTH - 158, 95, WIDTH - 38, 128),
                           radius=9, fill=(42, 54, 70), outline=GRID, width=1)
    draw.text((WIDTH - 98, 111), CAPTURE_VERSION.upper(),
              font=SMALL, fill=TEXT, anchor="mm")
    draw.rounded_rectangle((38, HEIGHT - 83, 242, HEIGHT - 35),
                           radius=12, fill=(31, 42, 57), outline=GRID, width=1)
    draw.text((56, HEIGHT - 59), "RUN", font=LABEL, fill=ACCENT, anchor="lm")
    draw.text((WIDTH - 42, HEIGHT - 59), f"{stable_speed:0.2f} m/s  •  {frame_index + 1:02d}/{FRAME_COUNT}",
              font=SMALL, fill=TEXT, anchor="rm")
    return image


def render():
    pose._phase_freeze = False
    pose._manual_joint_offsets = {}
    ctrl = pose.ControllerConfig()
    cfg = pose.PoseConfig()
    state = pose.ControllerState()

    # Build the body from the same bind pose and named rig as the interactive
    # viewer, then let the controller settle at full running speed before frame 1.
    bind_state = pose.ControllerState()
    bind_pose = pose.build_pose(bind_state, ctrl, cfg)
    character_mesh = build_humanoid(bind_pose)

    for _ in range(180):
        pose.step_controller(state, ctrl, "Run", None, 1.0 / 60.0, False)
    stable_speed = float(np.linalg.norm(state.velocity[[0, 2]]))
    if abs(stable_speed - ctrl.run_speed) > 0.15:
        raise RuntimeError(
            f"Run did not reach target speed: {stable_speed:.3f} m/s "
            f"(expected {ctrl.run_speed:.2f} m/s)"
        )

    frames = []
    for frame_index in range(FRAME_COUNT):
        pose.step_controller(state, ctrl, "Run", None, 1.0 / FPS, False)
        pose_data = pose.build_pose(state, ctrl, cfg)
        frames.append(render_frame(
            state, pose_data, character_mesh, frame_index, stable_speed
        ))

    output = ROOT / "captures"
    output.mkdir(parents=True, exist_ok=True)
    versioned_gif = output / f"running-cycle-{CAPTURE_VERSION}.gif"
    versioned_preview = output / f"running-cycle-{CAPTURE_VERSION}-preview.png"

    frames[0].save(
        versioned_gif,
        save_all=True,
        append_images=frames[1:],
        duration=round(1000 / FPS),
        loop=0,
        optimize=True,
        disposal=2,
    )
    preview = frames[FRAME_COUNT // 4]
    preview.save(versioned_preview, optimize=True)
    frames[0].save(
        output / "running-cycle.gif",
        save_all=True,
        append_images=frames[1:],
        duration=round(1000 / FPS),
        loop=0,
        optimize=True,
        disposal=2,
    )
    preview.save(output / "running-cycle-preview.png", optimize=True)

    print(
        f"Rendered {FRAME_COUNT} running-only frames at {FPS} FPS "
        f"({FRAME_COUNT / FPS:.2f}s), stable speed {stable_speed:.2f} m/s, "
        f"mesh {len(character_mesh.bind_vertices)} vertices / "
        f"{len(character_mesh.faces)} triangles: {CAPTURE_VERSION}"
    )


if __name__ == "__main__":
    render()
