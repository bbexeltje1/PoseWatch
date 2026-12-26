#!/usr/bin/env python3
"""Depth-buffered OpenGL capture of PoseWatch's continuously skinned runner.

This uses the same procedural SDF mesh and pose controller as PoseWatch.
OpenGL's depth buffer replaces the old painter's-order triangle rendering,
which could draw the far side of the arms and legs over the front surface.
"""
from __future__ import annotations

import ctypes
import math
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import pose_viewer_3 as pose  # noqa: E402
from procedural_body import build_humanoid, skin_humanoid  # noqa: E402

WIDTH, HEIGHT = 1100, 1120
FPS, FRAME_COUNT = 30, 60
CAPTURE_VERSION = "v0.14"
TARGET = np.array([0.0, 0.98, 0.0], dtype=np.float64)
EYE = TARGET + np.array([5.8, 1.15, -1.8], dtype=np.float64)

BG = (12, 18, 27)
TEXT = (235, 241, 248)
MUTED = (140, 157, 177)
ACCENT = (245, 153, 78)
GRID = (42, 55, 72)

def load_font(size: int, bold: bool = False):
    paths = (
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "C:/Windows/Fonts/arialbd.ttf")
        if bold else
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf")
    )
    for path in paths:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()

TITLE = load_font(31, True)
SUBTITLE = load_font(16)
LABEL = load_font(18, True)
SMALL = load_font(14)

def to_root_local(value, root_position):
    if isinstance(value, np.ndarray) and value.shape == (3,):
        return value.astype(np.float64) - root_position
    if isinstance(value, list):
        return [to_root_local(item, root_position) for item in value]
    return value


class GLRenderer:
    """Compatibility-profile OpenGL renderer with a real per-pixel Z buffer."""

    def __init__(self, mesh):
        # Pygame creates a hidden compatibility context under xvfb-run.
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        os.environ.setdefault("SDL_VIDEO_CENTERED", "1")
        import pygame
        from pygame.locals import DOUBLEBUF, HIDDEN, OPENGL
        from OpenGL.GL import (
            GL_AMBIENT, GL_AMBIENT_AND_DIFFUSE, GL_ARRAY_BUFFER, GL_BACK,
            GL_BLEND, GL_COLOR_ARRAY, GL_COLOR_BUFFER_BIT, GL_COLOR_MATERIAL,
            GL_DEPTH_BUFFER_BIT, GL_DEPTH_TEST, GL_DIFFUSE, GL_ELEMENT_ARRAY_BUFFER,
            GL_FALSE, GL_FLOAT, GL_FRONT_AND_BACK, GL_LIGHT0, GL_LIGHT1, GL_LIGHTING,
            GL_LINE, GL_LINES, GL_MODELVIEW, GL_NORMALIZE, GL_NORMAL_ARRAY,
            GL_ONE_MINUS_SRC_ALPHA, GL_POSITION, GL_PROJECTION, GL_RGB, GL_SHININESS,
            GL_SMOOTH, GL_SPECULAR, GL_SRC_ALPHA, GL_STREAM_DRAW, GL_TRIANGLES,
            GL_TRIANGLE_FAN, GL_TRUE, GL_UNSIGNED_BYTE, GL_UNSIGNED_INT, GL_VERTEX_ARRAY,
            GL_VIEWPORT, GL_FILL, GL_CULL_FACE, GL_LEQUAL,
            glBindBuffer, glBufferData, glClear, glClearColor, glClearDepth,
            glColor4f, glColor3f, glColorMaterial, glDeleteBuffers, glDepthFunc,
            glDepthMask, glDisable, glDrawElements, glEnable, glEnableClientState,
            glFinish, glGenBuffers, glLightfv, glLineWidth, glLoadIdentity,
            glMaterialf, glMaterialfv, glMatrixMode, glNormalPointer, glPixelStorei,
            glPolygonMode, glReadBuffer, glReadPixels, glShadeModel, glVertexPointer,
            glColorPointer, glViewport, glBlendFunc, glBegin, glEnd, glVertex3f,
        )
        from OpenGL.GLU import gluLookAt, gluPerspective

        self.pygame = pygame
        self.gl = {
            "GL_ARRAY_BUFFER": GL_ARRAY_BUFFER,
            "GL_ELEMENT_ARRAY_BUFFER": GL_ELEMENT_ARRAY_BUFFER,
            "GL_VERTEX_ARRAY": GL_VERTEX_ARRAY,
            "GL_NORMAL_ARRAY": GL_NORMAL_ARRAY,
            "GL_COLOR_ARRAY": GL_COLOR_ARRAY,
            "GL_FLOAT": GL_FLOAT,
            "GL_TRIANGLES": GL_TRIANGLES,
            "GL_UNSIGNED_INT": GL_UNSIGNED_INT,
            "GL_STREAM_DRAW": GL_STREAM_DRAW,
            "GL_DEPTH_BUFFER_BIT": GL_DEPTH_BUFFER_BIT,
            "GL_COLOR_BUFFER_BIT": GL_COLOR_BUFFER_BIT,
            "GL_DEPTH_TEST": GL_DEPTH_TEST,
            "GL_LEQUAL": GL_LEQUAL,
            "GL_LIGHTING": GL_LIGHTING,
            "GL_LIGHT0": GL_LIGHT0,
            "GL_LIGHT1": GL_LIGHT1,
            "GL_COLOR_MATERIAL": GL_COLOR_MATERIAL,
            "GL_AMBIENT_AND_DIFFUSE": GL_AMBIENT_AND_DIFFUSE,
            "GL_FRONT_AND_BACK": GL_FRONT_AND_BACK,
            "GL_SPECULAR": GL_SPECULAR,
            "GL_SHININESS": GL_SHININESS,
            "GL_SMOOTH": GL_SMOOTH,
            "GL_NORMALIZE": GL_NORMALIZE,
            "GL_POSITION": GL_POSITION,
            "GL_AMBIENT": GL_AMBIENT,
            "GL_DIFFUSE": GL_DIFFUSE,
            "GL_BLEND": GL_BLEND,
            "GL_SRC_ALPHA": GL_SRC_ALPHA,
            "GL_ONE_MINUS_SRC_ALPHA": GL_ONE_MINUS_SRC_ALPHA,
            "GL_TRIANGLE_FAN": GL_TRIANGLE_FAN,
            "GL_LINES": GL_LINES,
            "GL_FALSE": GL_FALSE,
            "GL_TRUE": GL_TRUE,
            "GL_BACK": GL_BACK,
            "GL_FILL": GL_FILL,
            "GL_LINE": GL_LINE,
            "GL_CULL_FACE": GL_CULL_FACE,
            "GL_RGB": GL_RGB,
            "GL_UNSIGNED_BYTE": GL_UNSIGNED_BYTE,
            "GL_MODELVIEW": GL_MODELVIEW,
            "GL_PROJECTION": GL_PROJECTION,
        }
        self.fn = locals().copy()
        self.gluLookAt = gluLookAt
        self.gluPerspective = gluPerspective

        pygame.init()
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 2)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 1)
        pygame.display.gl_set_attribute(pygame.GL_DOUBLEBUFFER, 1)
        pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
        self.window = pygame.display.set_mode(
            (WIDTH, HEIGHT), OPENGL | DOUBLEBUF | HIDDEN
        )
        pygame.display.set_caption("PoseWatch running capture")

        # Keep the function names used below local to this object.
        self.glEnable = glEnable
        self.glDisable = glDisable
        self.glClear = glClear
        self.glClearColor = glClearColor
        self.glClearDepth = glClearDepth
        self.glDepthFunc = glDepthFunc
        self.glDepthMask = glDepthMask
        self.glViewport = glViewport
        self.glMatrixMode = glMatrixMode
        self.glLoadIdentity = glLoadIdentity
        self.glLightfv = glLightfv
        self.glColorMaterial = glColorMaterial
        self.glMaterialfv = glMaterialfv
        self.glMaterialf = glMaterialf
        self.glShadeModel = glShadeModel
        self.glPixelStorei = glPixelStorei
        self.glReadBuffer = glReadBuffer
        self.glFinish = glFinish
        self.glBindBuffer = glBindBuffer
        self.glBufferData = glBufferData
        self.glGenBuffers = glGenBuffers
        self.glVertexPointer = glVertexPointer
        self.glNormalPointer = glNormalPointer
        self.glColorPointer = glColorPointer
        self.glEnableClientState = glEnableClientState
        self.glDrawElements = glDrawElements
        self.glDeleteBuffers = glDeleteBuffers
        self.glBlendFunc = glBlendFunc
        self.glColor4f = glColor4f
        self.glColor3f = glColor3f
        self.glLineWidth = glLineWidth
        self.glBegin = glBegin
        self.glEnd = glEnd
        self.glVertex3f = glVertex3f
        self.glPolygonMode = glPolygonMode

        g = self.gl
        self.glViewport(0, 0, WIDTH, HEIGHT)
        self.glClearColor(BG[0] / 255.0, BG[1] / 255.0, BG[2] / 255.0, 1.0)
        self.glClearDepth(1.0)
        self.glEnable(g["GL_DEPTH_TEST"])
        self.glDepthFunc(g["GL_LEQUAL"])
        self.glEnable(g["GL_NORMALIZE"])
        self.glEnable(g["GL_LIGHTING"])
        self.glEnable(g["GL_LIGHT0"])
        self.glEnable(g["GL_LIGHT1"])
        self.glEnable(g["GL_COLOR_MATERIAL"])
        self.glColorMaterial(g["GL_FRONT_AND_BACK"], g["GL_AMBIENT_AND_DIFFUSE"])
        self.glShadeModel(g["GL_SMOOTH"])
        self.glPolygonMode(g["GL_FRONT_AND_BACK"], g["GL_FILL"])

        self.glMaterialfv(g["GL_FRONT_AND_BACK"], g["GL_SPECULAR"], (0.22, 0.22, 0.22, 1.0))
        self.glMaterialf(g["GL_FRONT_AND_BACK"], g["GL_SHININESS"], 36.0)
        self.glLightfv(g["GL_LIGHT0"], g["GL_AMBIENT"], (0.28, 0.30, 0.34, 1.0))
        self.glLightfv(g["GL_LIGHT0"], g["GL_DIFFUSE"], (0.92, 0.91, 0.87, 1.0))
        self.glLightfv(g["GL_LIGHT0"], g["GL_SPECULAR"], (0.60, 0.60, 0.58, 1.0))
        self.glLightfv(g["GL_LIGHT1"], g["GL_AMBIENT"], (0.05, 0.06, 0.08, 1.0))
        self.glLightfv(g["GL_LIGHT1"], g["GL_DIFFUSE"], (0.28, 0.34, 0.43, 1.0))
        self.glPixelStorei(0x0D05, 1)  # GL_PACK_ALIGNMENT

        self.indices = np.ascontiguousarray(mesh.faces.reshape(-1), dtype=np.uint32)
        self.index_count = int(self.indices.size)
        self.vertex_buffer = int(glGenBuffers(1))
        self.index_buffer = int(glGenBuffers(1))
        self.glBindBuffer(g["GL_ELEMENT_ARRAY_BUFFER"], self.index_buffer)
        self.glBufferData(
            g["GL_ELEMENT_ARRAY_BUFFER"],
            self.indices.nbytes,
            self.indices,
            0x88E4,  # GL_STATIC_DRAW
        )
        self.glBindBuffer(g["GL_ARRAY_BUFFER"], self.vertex_buffer)
        self.glBufferData(g["GL_ARRAY_BUFFER"], 1, None, g["GL_STREAM_DRAW"])
        self.glEnableClientState(g["GL_VERTEX_ARRAY"])
        self.glEnableClientState(g["GL_NORMAL_ARRAY"])
        self.glEnableClientState(g["GL_COLOR_ARRAY"])
        stride = 9 * np.dtype(np.float32).itemsize
        self.glVertexPointer(3, g["GL_FLOAT"], stride, ctypes.c_void_p(0))
        self.glNormalPointer(g["GL_FLOAT"], stride, ctypes.c_void_p(12))
        self.glColorPointer(3, g["GL_FLOAT"], stride, ctypes.c_void_p(24))
        self.glBindBuffer(g["GL_ARRAY_BUFFER"], 0)
        self.glBindBuffer(g["GL_ELEMENT_ARRAY_BUFFER"], 0)
        self.glPixelStorei(0x0D05, 1)
        forward = TARGET - EYE
        forward /= max(float(np.linalg.norm(forward)), 1e-9)
        floor_right = np.cross(forward, np.array([0.0, 1.0, 0.0], dtype=np.float64))
        self.floor_right = floor_right / max(float(np.linalg.norm(floor_right)), 1e-9)
        self._closed = False

    def _draw_shadow_and_floor(self):
        g = self.gl
        self.glDisable(g["GL_LIGHTING"])
        self.glEnable(g["GL_BLEND"])
        self.glBlendFunc(g["GL_SRC_ALPHA"], g["GL_ONE_MINUS_SRC_ALPHA"])
        self.glDepthMask(g["GL_FALSE"])

        self.glColor4f(0.0, 0.0, 0.0, 0.28)
        self.glBegin(g["GL_TRIANGLE_FAN"])
        self.glVertex3f(0.0, 0.008, 0.0)
        for i in range(49):
            angle = 2.0 * math.pi * i / 48.0
            self.glVertex3f(0.38 * math.cos(angle), 0.008, 0.22 * math.sin(angle))
        self.glEnd()

        self.glDepthMask(g["GL_TRUE"])
        self.glDisable(g["GL_BLEND"])
        self.glColor3f(GRID[0] / 255.0, GRID[1] / 255.0, GRID[2] / 255.0)
        self.glLineWidth(1.2)
        self.glBegin(g["GL_LINES"])
        line_start = -2.2 * self.floor_right
        line_end = 2.2 * self.floor_right
        self.glVertex3f(float(line_start[0]), 0.0, float(line_start[2]))
        self.glVertex3f(float(line_end[0]), 0.0, float(line_end[2]))
        self.glEnd()
        self.glEnable(g["GL_LIGHTING"])

    def render(self, pose_data, root_position, mesh):
        g = self.gl
        self.glClear(g["GL_COLOR_BUFFER_BIT"] | g["GL_DEPTH_BUFFER_BIT"])

        self.glMatrixMode(g["GL_PROJECTION"])
        self.glLoadIdentity()
        self.gluPerspective(32.0, WIDTH / HEIGHT, 0.1, 35.0)

        self.glMatrixMode(g["GL_MODELVIEW"])
        self.glLoadIdentity()
        self.gluLookAt(
            float(EYE[0]), float(EYE[1]), float(EYE[2]),
            float(TARGET[0]), float(TARGET[1]), float(TARGET[2]),
            0.0, 1.0, 0.0,
        )
        # Directional lights are specified in eye space after the camera transform.
        self.glLightfv(g["GL_LIGHT0"], g["GL_POSITION"], (-0.45, 0.86, 0.75, 0.0))
        self.glLightfv(g["GL_LIGHT1"], g["GL_POSITION"], (0.70, 0.15, -0.65, 0.0))
        self._draw_shadow_and_floor()

        local_pose = {
            key: to_root_local(value, root_position)
            for key, value in pose_data.items()
        }
        vertices, normals = skin_humanoid(mesh, local_pose)
        interleaved = np.empty((len(vertices), 9), dtype=np.float32)
        interleaved[:, 0:3] = vertices
        interleaved[:, 3:6] = normals
        interleaved[:, 6:9] = mesh.bind_colors
        interleaved = np.ascontiguousarray(interleaved)

        self.glBindBuffer(g["GL_ARRAY_BUFFER"], self.vertex_buffer)
        self.glBufferData(
            g["GL_ARRAY_BUFFER"], interleaved.nbytes, interleaved, g["GL_STREAM_DRAW"]
        )
        self.glBindBuffer(g["GL_ELEMENT_ARRAY_BUFFER"], self.index_buffer)
        stride = 9 * np.dtype(np.float32).itemsize
        self.glVertexPointer(3, g["GL_FLOAT"], stride, ctypes.c_void_p(0))
        self.glNormalPointer(g["GL_FLOAT"], stride, ctypes.c_void_p(12))
        self.glColorPointer(3, g["GL_FLOAT"], stride, ctypes.c_void_p(24))
        self.glDrawElements(
            g["GL_TRIANGLES"], self.index_count, g["GL_UNSIGNED_INT"], ctypes.c_void_p(0)
        )
        self.glBindBuffer(g["GL_ARRAY_BUFFER"], 0)
        self.glBindBuffer(g["GL_ELEMENT_ARRAY_BUFFER"], 0)

        self.glFinish()
        self.glReadBuffer(g["GL_BACK"])
        pixels = self.fn["glReadPixels"](0, 0, WIDTH, HEIGHT, g["GL_RGB"], g["GL_UNSIGNED_BYTE"])
        image = Image.frombytes("RGB", (WIDTH, HEIGHT), pixels)
        image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        self.pygame.display.flip()
        return image

    def close(self):
        if self._closed:
            return
        try:
            self.glDeleteBuffers(2, [self.vertex_buffer, self.index_buffer])
        except Exception:
            pass
        self.pygame.display.quit()
        self.pygame.quit()
        self._closed = True


def overlay_ui(image, frame_index, stable_speed):
    draw = ImageDraw.Draw(image)
    draw.text((WIDTH // 2, 37), "POSEWATCH  /  RUNNING CYCLE",
              font=TITLE, fill=TEXT, anchor="mm")
    draw.text((WIDTH // 2, 70), "Android Maxim-inspired procedural mesh  •  continuous skinned anatomy",
              font=SUBTITLE, fill=MUTED, anchor="mm")
    draw.rounded_rectangle((WIDTH - 158, 95, WIDTH - 38, 128),
                           radius=9, fill=(42, 54, 70), outline=GRID, width=1)
    draw.text((WIDTH - 98, 111), CAPTURE_VERSION.upper(),
              font=SMALL, fill=TEXT, anchor="mm")
    draw.rounded_rectangle((38, HEIGHT - 83, 242, HEIGHT - 35),
                           radius=12, fill=(31, 42, 57), outline=GRID, width=1)
    draw.text((56, HEIGHT - 59), "RUN", font=LABEL, fill=ACCENT, anchor="lm")
    draw.text((WIDTH - 42, HEIGHT - 59),
              f"{stable_speed:0.2f} m/s  •  {frame_index + 1:02d}/{FRAME_COUNT}",
              font=SMALL, fill=TEXT, anchor="rm")
    return image


def render():
    pose._phase_freeze = False
    pose._manual_joint_offsets = {}
    ctrl = pose.ControllerConfig()
    cfg = pose.PoseConfig()
    state = pose.ControllerState()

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

    renderer = GLRenderer(character_mesh)
    frames = []
    try:
        for frame_index in range(FRAME_COUNT):
            pose.step_controller(state, ctrl, "Run", None, 1.0 / FPS, False)
            pose_data = pose.build_pose(state, ctrl, cfg)
            frame = renderer.render(pose_data, state.position, character_mesh)
            frames.append(overlay_ui(frame, frame_index, stable_speed))
    finally:
        renderer.close()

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
    frames[FRAME_COUNT // 4].save(versioned_preview, optimize=True)
    frames[0].save(
        output / "running-cycle.gif",
        save_all=True,
        append_images=frames[1:],
        duration=round(1000 / FPS),
        loop=0,
        optimize=True,
        disposal=2,
    )
    frames[FRAME_COUNT // 4].save(output / "running-cycle-preview.png", optimize=True)

    print(
        f"Rendered {FRAME_COUNT} depth-buffered OpenGL frames at {FPS} FPS "
        f"({FRAME_COUNT / FPS:.2f}s), stable speed {stable_speed:.2f} m/s, "
        f"mesh {len(character_mesh.bind_vertices)} vertices / "
        f"{len(character_mesh.faces)} triangles: {CAPTURE_VERSION}"
    )


if __name__ == "__main__":
    render()
