"""Unified procedural human surface for PoseWatch.

The surface is generated from named anatomical volumes and the shared pose skeleton.
The same volume recipe, dimensions (metres), and joint names are intended to be
reimplemented in C++/Vulkan; this module is a reference implementation, not a
Python-only animation format.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
import numpy as np
from skimage.measure import marching_cubes


@dataclass
class BodySurface:
    vertices: np.ndarray
    normals: np.ndarray
    faces: np.ndarray


def _ellipsoid_sdf(points: np.ndarray, center: np.ndarray, radii: tuple[float, float, float]) -> np.ndarray:
    r = np.asarray(radii, dtype=np.float32)
    q = (points - center) / r
    k0 = np.linalg.norm(q, axis=-1)
    k1 = np.linalg.norm(q / r, axis=-1)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1.0e-6)


def _capsule_sdf(points: np.ndarray, a: np.ndarray, b: np.ndarray, radius: float) -> np.ndarray:
    ba = b - a
    denom = max(float(np.dot(ba, ba)), 1.0e-8)
    h = np.clip(np.sum((points - a) * ba, axis=-1) / denom, 0.0, 1.0)
    closest = a + h[..., None] * ba
    return np.linalg.norm(points - closest, axis=-1) - radius


def _smooth_min(a: np.ndarray, b: np.ndarray, k: float = 0.055) -> np.ndarray:
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def build_body_surface(pose: dict, resolution: tuple[int, int, int] = (34, 76, 30)) -> BodySurface:
    """Create one continuous, smooth full-body mesh for the supplied animated pose.

    Resolution is (x, y, z). Coordinates and anatomical dimensions are metres.
    """
    nx, ny, nz = resolution
    xs = np.linspace(-0.60, 0.60, nx, dtype=np.float32)
    ys = np.linspace(-0.04, 1.96, ny, dtype=np.float32)
    zs = np.linspace(-0.90, 0.90, nz, dtype=np.float32)
    z, y, x = np.meshgrid(zs, ys, xs, indexing="ij")
    points = np.stack((x, y, z), axis=-1)
    field = np.full(points.shape[:-1], 10.0, dtype=np.float32)

    def add_ell(center, radii):
        nonlocal field
        field = _smooth_min(field, _ellipsoid_sdf(points, np.asarray(center, dtype=np.float32), radii))

    def add_capsule(a, b, radius):
        nonlocal field
        field = _smooth_min(field, _capsule_sdf(points, np.asarray(a, dtype=np.float32),
                                                np.asarray(b, dtype=np.float32), radius))

    # Core silhouette: broad clavicle/chest taper, abdominal transition and pelvis.
    add_ell(pose["pelvis"], (0.205, 0.155, 0.145))
    add_ell(pose["spine_01"], (0.155, 0.205, 0.115))
    add_ell(pose["spine_02"], (0.185, 0.205, 0.125))
    add_ell(pose["chest"], (0.265, 0.205, 0.145))
    # Sculpt pectorals, abdominal wall and glute transitions into the continuous surface.
    chest = np.asarray(pose["chest"], dtype=np.float32)
    for side in (-1.0, 1.0):
        add_ell(chest + np.array([side * 0.105, 0.005, -0.075], dtype=np.float32), (0.145, 0.105, 0.082))
        add_ell(np.asarray(pose["pelvis"], dtype=np.float32) + np.array([side * 0.105, -0.005, 0.025], dtype=np.float32), (0.112, 0.125, 0.112))
        for row_y in (1.245, 1.325, 1.405):
            add_ell(np.array([side * 0.046, row_y, -0.112], dtype=np.float32), (0.043, 0.052, 0.035))
    add_ell(pose["neck"], (0.073, 0.115, 0.072))
    add_ell(pose["head"], (0.132, 0.235, 0.122))

    # Clavicles, deltoids and arms blend into the torso instead of ending in caps.
    for i in range(2):
        add_capsule(pose["clavicles"][i], pose["shoulders"][i], 0.083)
        add_ell(pose["shoulders"][i], (0.092, 0.105, 0.088))
        add_capsule(pose["shoulders"][i], pose["elbows"][i], 0.074)
        upper_mid = (np.asarray(pose["shoulders"][i]) + np.asarray(pose["elbows"][i])) * 0.5
        add_ell(upper_mid, (0.078, 0.125, 0.076))
        add_ell(pose["elbows"][i], (0.066, 0.070, 0.064))
        add_capsule(pose["elbows"][i], pose["wrists"][i], 0.058)
        add_ell(pose["wrists"][i], (0.052, 0.058, 0.052))
        add_capsule(pose["wrists"][i], pose["hand_tips"][i], 0.052)

    # Hip sockets, athletic thighs, knees, calves, ankles and feet.
    for i in range(2):
        hip = np.asarray(pose["hips"][i], dtype=np.float32)
        knee = np.asarray(pose["knees"][i], dtype=np.float32)
        ankle = np.asarray(pose["ankles"][i], dtype=np.float32)
        toe = np.asarray(pose["toes"][i], dtype=np.float32)
        add_ell(hip, (0.122, 0.145, 0.118))
        add_capsule(hip, knee, 0.116)
        thigh_mid = (hip + knee) * 0.5
        add_ell(thigh_mid, (0.119, 0.205, 0.112))
        add_ell(knee, (0.086, 0.094, 0.084))
        add_capsule(knee, ankle, 0.081)
        calf_mid = (knee + ankle) * 0.5
        add_ell(calf_mid, (0.084, 0.165, 0.083))
        add_ell(ankle, (0.064, 0.075, 0.064))
        add_capsule(ankle, toe, 0.071)
        add_ell(toe, (0.082, 0.060, 0.135))

    # marching_cubes returns z,y,x; reorder into the character's x,y,z basis.
    spacing = (float(zs[1] - zs[0]), float(ys[1] - ys[0]), float(xs[1] - xs[0]))
    verts_zyx, faces, normals_zyx, _ = marching_cubes(field, level=0.0, spacing=spacing,
                                                       allow_degenerate=False, step_size=1)
    verts = verts_zyx[:, [2, 1, 0]] + np.array([xs[0], ys[0], zs[0]], dtype=np.float32)
    normals = normals_zyx[:, [2, 1, 0]].astype(np.float32)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1.0e-8)
    return BodySurface(verts.astype(np.float32), normals, faces.astype(np.int32))
