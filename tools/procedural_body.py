"""Reference-driven procedural humanoid loft mesh and reusable weighted skinning rig.

Metres, +Y up, -Z forward. Geometry is generated once in bind pose.
The mesh stays asset-free; material regions are vertex colours skinned with the body.
"""
from dataclasses import dataclass
import numpy as np


# Warm orange anatomy, smooth ivory shells, pale human face and restrained details.
ORANGE = np.array((0.94, 0.235, 0.045), dtype=np.float32)
ORANGE_LIGHT = np.array((0.99, 0.315, 0.075), dtype=np.float32)
NECK_ORANGE = np.array((0.70, 0.105, 0.035), dtype=np.float32)
IVORY = np.array((0.91, 0.925, 0.91), dtype=np.float32)
FACE = np.array((0.91, 0.865, 0.79), dtype=np.float32)
SEAM = np.array((0.20, 0.17, 0.16), dtype=np.float32)
LIP = np.array((0.47, 0.27, 0.23), dtype=np.float32)
EYE_WHITE = np.array((0.96, 0.97, 0.94), dtype=np.float32)
IRIS_BLUE = np.array((0.29, 0.58, 0.82), dtype=np.float32)
PUPIL = np.array((0.075, 0.105, 0.13), dtype=np.float32)


@dataclass
class SkinnedHumanoid:
    bind_vertices: np.ndarray
    faces: np.ndarray
    bone_names: tuple
    weights: np.ndarray
    bind_matrices: np.ndarray
    bind_colors: np.ndarray


def _frame(a, b):
    y = np.asarray(b, float) - np.asarray(a, float)
    y /= max(np.linalg.norm(y), 1e-9)
    h = np.array([0., 0., -1.])
    if abs(y @ h) > .94:
        h = np.array([1., 0., 0.])
    x = np.cross(y, h)
    x /= max(np.linalg.norm(x), 1e-9)
    z = np.cross(x, y)
    z /= max(np.linalg.norm(z), 1e-9)
    return np.column_stack((x, y, z))


def _loft(vertices, faces, colors, points, radii, segments=32,
          cap_start=True, cap_end=True, ring_colors=None):
    """Append a smooth multi-ring tube. Optional ring colours create tiny seams."""
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 2 or len(points) != len(radii):
        raise ValueError("A loft needs matching point/radius profiles with at least two rings.")
    if ring_colors is None:
        ring_colors = [ORANGE] * len(points)
    if len(ring_colors) != len(points):
        raise ValueError("Loft ring colours must match the profile length.")

    rings = []
    for i, center in enumerate(points):
        tangent = points[min(i + 1, len(points) - 1)] - points[max(0, i - 1)]
        tangent /= max(np.linalg.norm(tangent), 1e-9)
        helper = np.array([0., 0., -1.])
        if abs(tangent @ helper) > .94:
            helper = np.array([1., 0., 0.])
        u = np.cross(tangent, helper)
        u /= max(np.linalg.norm(u), 1e-9)
        w = np.cross(tangent, u)
        ring = []
        for j in range(segments):
            theta = 2. * np.pi * j / segments
            ring.append(len(vertices))
            vertices.append(center + u * radii[i][0] * np.cos(theta)
                            + w * radii[i][1] * np.sin(theta))
            colors.append(np.asarray(ring_colors[i], dtype=np.float32))
        rings.append(ring)

    for k in range(len(rings) - 1):
        a, b = rings[k], rings[k + 1]
        for j in range(segments):
            nxt = (j + 1) % segments
            faces.extend(((a[j], a[nxt], b[nxt]), (a[j], b[nxt], b[j])))

    caps = []
    if cap_start:
        caps.append((rings[0], points[0], ring_colors[0], True))
    if cap_end:
        caps.append((rings[-1], points[-1], ring_colors[-1], False))
    for ring, center, color, reverse in caps:
        center_index = len(vertices)
        vertices.append(center.copy())
        colors.append(np.asarray(color, dtype=np.float32))
        for j in range(segments):
            nxt = (j + 1) % segments
            faces.append((center_index, ring[nxt], ring[j]) if reverse
                         else (center_index, ring[j], ring[nxt]))


def _ellipsoid(vertices, faces, colors, center, radii, color,
               rings=12, segments=24):
    """Append a closed, smoothly tessellated ellipsoid in the bind pose."""
    center = np.asarray(center, dtype=np.float64)
    rx, ry, rz = (float(x) for x in radii)
    rows = []
    for ri in range(rings + 1):
        phi = -0.5 * np.pi + np.pi * ri / rings
        cp, sp = np.cos(phi), np.sin(phi)
        row = []
        for si in range(segments):
            theta = 2. * np.pi * si / segments
            row.append(len(vertices))
            vertices.append(center + np.array(
                [rx * cp * np.cos(theta), ry * sp, rz * cp * np.sin(theta)],
                dtype=np.float64))
            colors.append(np.asarray(color, dtype=np.float32))
        rows.append(row)
    for ri in range(rings):
        for si in range(segments):
            sj = (si + 1) % segments
            a, b = rows[ri][si], rows[ri + 1][si]
            c, d = rows[ri + 1][sj], rows[ri][sj]
            faces.extend(((a, b, c), (a, c, d)))


def _bones(p):
    bones = [
        ("root", p["pelvis"], p["spine_01"], .19),
        ("spine", p["spine_01"], p["chest"], .18),
        ("neck", p["neck"], p["head"], .07),
        ("head", p["neck"], p["head"], .12),
    ]
    for side, prefix in enumerate(("L", "R")):
        bones.extend([
            (prefix + "_upperarm", p["shoulders"][side], p["elbows"][side], .075),
            (prefix + "_forearm", p["elbows"][side], p["wrists"][side], .055),
            (prefix + "_hand", p["wrists"][side], p["hand_tips"][side], .05),
            (prefix + "_thigh", p["hips"][side], p["knees"][side], .115),
            (prefix + "_calf", p["knees"][side], p["ankles"][side], .078),
            (prefix + "_foot", p["ankles"][side], p["toes"][side], .07),
        ])
    return bones


def _skin_weights(vertices, bones, material_colors=None):
    """Skin each arm from its own three-bone chain, with a soft shoulder seam.

    A global nearest-four-bones pass let the forearms/hands borrow pelvis and
    thigh influences when the hands passed the waist. That dragged the wrists
    back onto the hips even though the pose controller was moving them. This
    keeps the shoulder transition on the spine while the rest of each arm is
    driven only by that side's upper-arm, forearm and hand bones.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    bone_names = [item[0] for item in bones]
    bone_index = {name: index for index, name in enumerate(bone_names)}
    distances = []
    for _, start, end, radius in bones:
        start = np.asarray(start, dtype=np.float64)
        end = np.asarray(end, dtype=np.float64)
        axis = end - start
        t = np.clip(
            ((vertices - start) @ axis) / max(float(axis @ axis), 1e-9),
            0.0,
            1.0,
        )
        nearest = start + t[:, None] * axis
        distances.append(
            np.linalg.norm(vertices - nearest, axis=1) / max(radius, 0.035)
        )
    distance = np.stack(distances, axis=1)
    x, y = vertices[:, 0], vertices[:, 1]
    if material_colors is None:
        orange_surface = np.ones(len(vertices), dtype=bool)
    else:
        material_colors = np.asarray(material_colors, dtype=np.float64)
        # In this reference, the arms and hands are orange. Ivory hip plates,
        # pelvis shells and leg panels must never be dragged by arm deformers.
        orange_surface = (
            (material_colors[:, 0] > 0.58)
            & (material_colors[:, 0] > material_colors[:, 1] * 1.55)
            & (material_colors[:, 0] > material_colors[:, 2] * 2.4)
        )

    def assign_rows(rows, candidates):
        rows = np.asarray(rows, dtype=np.int64)
        candidates = np.asarray(candidates, dtype=np.int64)
        if rows.size == 0 or candidates.size == 0:
            return
        d = distance[np.ix_(rows, candidates)]
        count = min(4, len(candidates))
        selected = np.argpartition(d, count - 1, axis=1)[:, :count]
        selected_distance = np.take_along_axis(d, selected, axis=1)
        raw = 1.0 / np.maximum(selected_distance + 0.04, 1e-5) ** 3
        local = raw / np.maximum(raw.sum(axis=1, keepdims=True), 1e-9)
        selected_bones = candidates[selected]
        row_weights = np.zeros((len(rows), len(bones)), dtype=np.float32)
        np.put_along_axis(
            row_weights, selected_bones, local.astype(np.float32), axis=1
        )
        weights[rows] = row_weights

    # Before the global pass, forbid opposite-side limb deformers in each
    # limb's spatial region. Arm rows are later assigned more tightly below.
    for sign, prefix, opposite in ((-1.0, "L", "R"), (1.0, "R", "L")):
        opposite_arm_ids = [
            bone_index[name] for name in (
                opposite + "_upperarm", opposite + "_forearm", opposite + "_hand"
            ) if name in bone_index
        ]
        opposite_leg_ids = [
            bone_index[name] for name in (
                opposite + "_thigh", opposite + "_calf", opposite + "_foot"
            ) if name in bone_index
        ]
        arm_rows = np.flatnonzero((y > 0.92) & (sign * x > 0.16))
        leg_rows = np.flatnonzero((y < 0.94) & (sign * x > 0.065))
        if len(arm_rows) and opposite_arm_ids:
            distance[np.ix_(arm_rows, opposite_arm_ids)] = np.inf
        if len(leg_rows) and opposite_leg_ids:
            distance[np.ix_(leg_rows, opposite_leg_ids)] = np.inf

    # Start with a conservative global pass for the torso/head and as a
    # fallback for the fused shoulder, hip and knee transition vertices.
    influence_count = min(4, len(bones))
    ids = np.argpartition(distance, influence_count - 1, axis=1)[:, :influence_count]
    nearest = np.take_along_axis(distance, ids, axis=1)
    raw = 1.0 / np.maximum(nearest + 0.04, 1e-5) ** 3
    local = raw / np.maximum(raw.sum(axis=1, keepdims=True), 1e-9)
    weights = np.zeros((len(vertices), len(bones)), dtype=np.float32)
    np.put_along_axis(weights, ids, local.astype(np.float32), axis=1)

    spine_id = bone_index.get("spine")
    torso_ids = [
        bone_index[name] for name in ("root", "spine", "neck", "head")
        if name in bone_index
    ]

    for sign, prefix in ((-1.0, "L"), (1.0, "R")):
        arm_names = (prefix + "_upperarm", prefix + "_forearm", prefix + "_hand")
        arm_ids = [bone_index[name] for name in arm_names if name in bone_index]
        if len(arm_ids) != 3:
            continue

        arm_distance = np.min(distance[:, arm_ids], axis=1)
        torso_distance = np.min(distance[:, torso_ids], axis=1)
        # Include the hand through its lower swing near the waist. The distance
        # test prevents the outer torso from being classified as an arm.
        arm_mask = (
            orange_surface
            & (y > 0.84)
            & (sign * x > 0.16)
            & (arm_distance < 2.4)
            & (arm_distance <= torso_distance * 0.90 + 0.12)
        )
        arm_rows = np.flatnonzero(arm_mask)

        # The fused shoulder cap blends softly into the chest/spine. Below the
        # shoulder, no pelvis, thigh, opposite arm or torso bone may pull the arm.
        shoulder_rows = np.flatnonzero(
            arm_mask & (y > 1.32) & (sign * x < 0.34)
        )
        forearm_rows = np.setdiff1d(arm_rows, shoulder_rows, assume_unique=True)
        assign_rows(forearm_rows, arm_ids)
        if spine_id is not None:
            assign_rows(shoulder_rows, arm_ids + [spine_id])
        else:
            assign_rows(shoulder_rows, arm_ids)

    # Keep left/right leg deformers separate while allowing the root influence
    # to blend through the top of each thigh.
    for sign, prefix, opposite in ((-1.0, "L", "R"), (1.0, "R", "L")):
        leg_names = (prefix + "_thigh", prefix + "_calf", prefix + "_foot")
        opposite_names = (opposite + "_thigh", opposite + "_calf", opposite + "_foot")
        leg_ids = [bone_index[name] for name in leg_names if name in bone_index]
        opposite_ids = [bone_index[name] for name in opposite_names if name in bone_index]
        leg_rows = np.flatnonzero((y < 0.94) & (sign * x > 0.065))
        if len(leg_rows) and len(leg_ids):
            assign_rows(leg_rows, leg_ids + ([bone_index["root"]] if "root" in bone_index else []))
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)
    return weights

def build_humanoid(p):
    """Build one continuous, reference-driven Android Maxim surface.

    The body is a smooth union of anatomical SDF volumes, meshed once in bind
    pose. This avoids the disconnected overlapping lofts that caused visible
    holes, sharp intersections and detached-looking shells in the old preview.
    """
    from skimage.measure import marching_cubes

    # Each entry is (kind, first, second, radii, colour). Capsules use
    # (start, end, r_start, r_end) encoded in the same fields.
    groups = {
        "orange": [],
        "orange_light": [],
        "neck": [],
        "ivory": [],
        "face": [],
        "eye_white": [],
        "iris": [],
        "pupil": [],
        "lip": [],
    }

    def ell(group, center, radii, color):
        groups[group].append((
            "ellipsoid",
            np.asarray(center, dtype=np.float64),
            np.asarray(radii, dtype=np.float64),
            None,
            np.asarray(color, dtype=np.float32),
        ))

    def cap(group, a, b, radius_a, radius_b, color):
        groups[group].append((
            "capsule",
            np.asarray(a, dtype=np.float64),
            np.asarray(b, dtype=np.float64),
            np.asarray([radius_a, radius_b, 0.0], dtype=np.float64),
            np.asarray(color, dtype=np.float32),
        ))

    def ell_bone(group, a, b, radius_x, radius_z, end_extension, color):
        start = np.asarray(a, dtype=np.float64)
        end = np.asarray(b, dtype=np.float64)
        length = max(float(np.linalg.norm(end - start)), 1e-6)
        rotation = _frame(start, end)
        groups[group].append((
            "oriented_ellipsoid",
            (start + end) * 0.5,
            rotation,
            np.asarray([radius_x, length * 0.5 + end_extension, radius_z], dtype=np.float64),
            np.asarray(color, dtype=np.float32),
        ))

    pelvis = np.asarray(p["pelvis"], dtype=np.float64)
    chest = np.asarray(p["chest"], dtype=np.float64)
    neck = np.asarray(p["neck"], dtype=np.float64)
    head = np.asarray(p["head"], dtype=np.float64)
    shoulders = [np.asarray(v, dtype=np.float64) for v in p["shoulders"]]
    elbows = [np.asarray(v, dtype=np.float64) for v in p["elbows"]]
    wrists = [np.asarray(v, dtype=np.float64) for v in p["wrists"]]
    hands = [np.asarray(v, dtype=np.float64) for v in p["hand_tips"]]
    hips = [np.asarray(v, dtype=np.float64) for v in p["hips"]]
    knees = [np.asarray(v, dtype=np.float64) for v in p["knees"]]
    ankles = [np.asarray(v, dtype=np.float64) for v in p["ankles"]]
    toes = [np.asarray(v, dtype=np.float64) for v in p["toes"]]

    # Continuous orange anatomy: a shaped chest, narrower waist, abdomen,
    # central pelvis and connected arms/neck. Overlap is deliberately fused.
    ell("orange", (0.0, 1.285, 0.0), (0.205, 0.305, 0.142), ORANGE)
    ell("orange", (0.0, 1.435, -0.002), (0.238, 0.165, 0.151), ORANGE)
    ell("orange", (0.0, 1.185, 0.004), (0.174, 0.175, 0.124), ORANGE)
    ell("orange", pelvis + np.array([0.0, -0.005, 0.0]),
        (0.184, 0.142, 0.132), ORANGE)
    cap("neck", (0.0, 1.505, 0.0), neck + np.array([0.0, 0.025, 0.0]),
        0.057, 0.055, NECK_ORANGE)

    # Pectoral and abdominal relief is built into the same SDF surface.
    # These shallow volumes add anatomical definition without creating plates.
    for sign in (-1.0, 1.0):
        ell("orange_light", (sign * 0.095, 1.452, -0.126),
            (0.108, 0.071, 0.043), ORANGE_LIGHT)
        ell("orange_light", (sign * 0.050, 1.315, -0.132),
            (0.047, 0.066, 0.027), ORANGE_LIGHT)
        ell("orange_light", (sign * 0.049, 1.205, -0.122),
            (0.043, 0.050, 0.025), ORANGE_LIGHT)

    # Smooth orange upper arms, forearms, palms and hands. Joint transitions
    # overlap far enough that the final skin has no exposed tube ends.
    for side in range(2):
        ell_bone("orange", shoulders[side], elbows[side], 0.060, 0.052, 0.030, ORANGE)
        ell_bone("orange", elbows[side], wrists[side], 0.047, 0.042, 0.028, ORANGE)
        arm_axis = hands[side] - wrists[side]
        arm_length = max(float(np.linalg.norm(arm_axis)), 1e-6)
        hand_dir = arm_axis / arm_length
        # A compact, tapered mitten follows the wrist/hand axis. Avoid separate
        # finger lofts here: their blended skin weights produced sharp orange
        # fins at speed and distracted from the running silhouette.
        hand_end = hands[side] + hand_dir * 0.018
        ell_bone(
            "orange",
            wrists[side] + hand_dir * 0.006,
            hand_end,
            0.031,
            0.023,
            0.008,
            ORANGE,
        )

    # Ivory ceramic shoulder yoke, rounded caps, outer hip pieces, legs,
    # knee shells and shaped feet. Every piece is joined to its neighbour.
    ell("ivory", chest + np.array([0.0, 0.045, 0.0]),
        (0.246, 0.052, 0.132), IVORY)
    for side in range(2):
        sign = -1.0 if side == 0 else 1.0
        ell("ivory", shoulders[side] + np.array([0.0, 0.008, 0.0]),
            (0.078, 0.082, 0.082), IVORY)
        ell("ivory", hips[side] + np.array([sign * 0.026, 0.005, 0.0]),
            (0.061, 0.112, 0.091), IVORY)
        ell_bone("ivory", hips[side], knees[side], 0.096, 0.082, 0.032, IVORY)
        ell("ivory", knees[side] + np.array([0.0, 0.0, -0.018]),
            (0.073, 0.069, 0.054), IVORY)
        ell_bone("ivory", knees[side], ankles[side], 0.070, 0.062, 0.028, IVORY)
        foot_center = ankles[side] + (toes[side] - ankles[side]) * 0.48
        ell("ivory", foot_center, (0.082, 0.053, 0.158), IVORY)
        ell("ivory", ankles[side] + np.array([0.0, -0.012, -0.065]),
            (0.073, 0.046, 0.092), IVORY)

    # Head and face: a smooth pale face, small ears, readable nose and mouth.
    # Eyes are fused surface details rather than floating balls or a visor.
    face_center = head + np.array([0.0, 0.092, 0.0])
    ell("face", face_center, (0.118, 0.139, 0.105), FACE)
    ell("face", head + np.array([0.0, 0.025, -0.004]),
        (0.091, 0.075, 0.091), FACE)
    for sign in (-1.0, 1.0):
        ell("face", face_center + np.array([sign * 0.112, -0.004, 0.0]),
            (0.018, 0.044, 0.026), FACE)
        eye_center = face_center + np.array([sign * 0.043, 0.025, -0.096])
        ell("eye_white", eye_center, (0.025, 0.015, 0.012), EYE_WHITE)
        ell("iris", eye_center + np.array([0.0, 0.0, -0.011]),
            (0.010, 0.011, 0.006), IRIS_BLUE)
        ell("pupil", eye_center + np.array([0.0, 0.0, -0.015]),
            (0.0045, 0.0065, 0.003), PUPIL)
        ell("face", eye_center + np.array([0.0, 0.020, 0.002]),
            (0.029, 0.005, 0.007), FACE)
        ell("face", eye_center + np.array([0.0, 0.042, 0.004]),
            (0.031, 0.006, 0.007), FACE)
    ell("face", face_center + np.array([0.0, -0.030, -0.112]),
        (0.018, 0.038, 0.021), FACE)
    ell("face", face_center + np.array([0.0, -0.060, -0.118]),
        (0.023, 0.012, 0.014), FACE)
    ell("lip", face_center + np.array([0.0, -0.087, -0.108]),
        (0.024, 0.0045, 0.006), LIP)

    # Vectorised signed-distance primitives. Ellipsoid distance uses the
    # standard first-order exact-distance approximation; capsules are tapered.
    def eval_grid(shape, X, Y, Z):
        kind, first, second, radii, _ = shape
        if kind == "ellipsoid":
            cx, cy, cz = first
            rx, ry, rz = second
            dx, dy, dz = X - cx, Y - cy, Z - cz
            qx, qy, qz = dx / rx, dy / ry, dz / rz
            k0 = np.sqrt(qx * qx + qy * qy + qz * qz)
            k1 = np.sqrt((dx / (rx * rx)) ** 2
                         + (dy / (ry * ry)) ** 2
                         + (dz / (rz * rz)) ** 2)
            return (k0 * (k0 - 1.0) / np.maximum(k1, 1e-8)).astype(np.float32)
        if kind == "oriented_ellipsoid":
            cx, cy, cz = first
            rotation = second
            rx, ry, rz = radii
            dx, dy, dz = X - cx, Y - cy, Z - cz
            lx = dx * rotation[0, 0] + dy * rotation[1, 0] + dz * rotation[2, 0]
            ly = dx * rotation[0, 1] + dy * rotation[1, 1] + dz * rotation[2, 1]
            lz = dx * rotation[0, 2] + dy * rotation[1, 2] + dz * rotation[2, 2]
            qx, qy, qz = lx / rx, ly / ry, lz / rz
            k0 = np.sqrt(qx * qx + qy * qy + qz * qz)
            k1 = np.sqrt((lx / (rx * rx)) ** 2
                         + (ly / (ry * ry)) ** 2
                         + (lz / (rz * rz)) ** 2)
            return (k0 * (k0 - 1.0) / np.maximum(k1, 1e-8)).astype(np.float32)
        ax, ay, az = first
        bx, by, bz = second
        vx, vy, vz = bx - ax, by - ay, bz - az
        denom = max(vx * vx + vy * vy + vz * vz, 1e-9)
        t = np.clip(((X - ax) * vx + (Y - ay) * vy + (Z - az) * vz) / denom, 0.0, 1.0)
        dx, dy, dz = X - (ax + t * vx), Y - (ay + t * vy), Z - (az + t * vz)
        radius = radii[0] + (radii[1] - radii[0]) * t
        return (np.sqrt(dx * dx + dy * dy + dz * dz) - radius).astype(np.float32)

    def eval_points(shape, points):
        kind, first, second, radii, _ = shape
        if kind == "ellipsoid":
            delta = points - first[None, :]
            scaled = delta / second[None, :]
            k0 = np.linalg.norm(scaled, axis=1)
            k1 = np.linalg.norm(delta / (second[None, :] ** 2), axis=1)
            return k0 * (k0 - 1.0) / np.maximum(k1, 1e-8)
        if kind == "oriented_ellipsoid":
            delta = (points - first[None, :]) @ second
            scaled = delta / radii[None, :]
            k0 = np.linalg.norm(scaled, axis=1)
            k1 = np.linalg.norm(delta / (radii[None, :] ** 2), axis=1)
            return k0 * (k0 - 1.0) / np.maximum(k1, 1e-8)
        axis = second - first
        denom = max(float(axis @ axis), 1e-9)
        t = np.clip(((points - first[None, :]) @ axis) / denom, 0.0, 1.0)
        closest = first[None, :] + t[:, None] * axis[None, :]
        radius = radii[0] + (radii[1] - radii[0]) * t
        return np.linalg.norm(points - closest, axis=1) - radius

    def smooth_union(a, b, radius):
        h = np.clip(0.5 + 0.5 * (b - a) / radius, 0.0, 1.0)
        return b * (1.0 - h) + a * h - radius * h * (1.0 - h)

    def combine(values, radius):
        result = values[0]
        for value in values[1:]:
            result = smooth_union(result, value, radius)
        return result

    # A moderately dense grid gives a continuous, closed surface while keeping
    # first-run mesh generation practical on both Windows and GitHub runners.
    step = 0.012
    x_min, x_max = -0.56, 0.56
    y_min, y_max = -0.14, 2.02
    z_min, z_max = -0.43, 0.34
    xs = np.arange(x_min, x_max + step * 0.5, step, dtype=np.float32)
    ys = np.arange(y_min, y_max + step * 0.5, step, dtype=np.float32)
    zs = np.arange(z_min, z_max + step * 0.5, step, dtype=np.float32)
    Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")

    group_volumes = {}
    for group, shapes in groups.items():
        if not shapes:
            continue
        distances = [eval_grid(shape, X, Y, Z) for shape in shapes]
        group_volumes[group] = combine(distances, 0.018)

    overall = combine(list(group_volumes.values()), 0.016)
    if not (float(np.min(overall)) < 0.0 < float(np.max(overall))):
        raise RuntimeError("Procedural body SDF did not cross the zero surface.")

    # Marching cubes returns vertices in z,y,x array order; convert them to the
    # viewer's x,y,z world convention. The bounds leave padding around the skin.
    verts_zyx, faces, _, _ = marching_cubes(
        overall,
        level=0.0,
        spacing=(step, step, step),
        gradient_direction="ascent",
        allow_degenerate=False,
        method="lewiner",
    )
    vertices = np.column_stack((
        x_min + verts_zyx[:, 2],
        y_min + verts_zyx[:, 1],
        z_min + verts_zyx[:, 0],
    )).astype(np.float64)
    faces = np.asarray(faces, dtype=np.int32)

    # Evaluate each material group's SDF only at surface vertices. This keeps
    # the material layout continuous and prevents detached per-part colour blobs.
    point_groups = []
    group_names = list(group_volumes.keys())
    for group in group_names:
        point_distances = [eval_points(shape, vertices) for shape in groups[group]]
        point_groups.append(combine(point_distances, 0.018))
    distances = np.stack([np.abs(v) for v in point_groups], axis=1)
    material_weights = np.exp(-distances / 0.020)
    material_weights /= np.maximum(material_weights.sum(axis=1, keepdims=True), 1e-9)
    palette = np.stack([groups[name][0][4] for name in group_names], axis=0)
    colors = np.clip(material_weights @ palette, 0.0, 1.0).astype(np.float32)

    # Marching-cubes orientation changes when z,y,x is remapped to x,y,z.
    # Ensure outward winding before generating smooth vertex normals.
    tri = vertices[faces]
    face_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    radial = tri.mean(axis=1) - np.array([0.0, 0.98, 0.0])
    if float(np.mean(np.einsum("ij,ij->i", face_normals, radial))) < 0.0:
        faces = faces[:, [0, 2, 1]]

    bones = _bones(p)
    names = tuple(item[0] for item in bones)
    bind_matrices = []
    for _, start, end, _ in bones:
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = _frame(start, end)
        matrix[:3, 3] = start
        bind_matrices.append(matrix)
    weights = _skin_weights(vertices, bones, colors)

    return SkinnedHumanoid(
        vertices.astype(np.float32),
        faces,
        names,
        weights,
        np.asarray(bind_matrices, dtype=np.float32),
        colors,
    )

def _normals(vertices, faces):
    normals = np.zeros_like(vertices)
    triangles = vertices[faces]
    face_normals = np.cross(triangles[:, 1] - triangles[:, 0],
                            triangles[:, 2] - triangles[:, 0])
    for corner in range(3):
        np.add.at(normals, faces[:, corner], face_normals)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    return normals.astype(np.float32)


def skin_humanoid(mesh, p):
    current = {item[0]: (item[1], item[2]) for item in _bones(p)}
    matrices = []
    for name, bind in zip(mesh.bone_names, mesh.bind_matrices):
        start, end = current[name]
        old_axis = bind[:3, 1]
        new_axis = np.asarray(end, dtype=np.float64) - np.asarray(start, dtype=np.float64)
        new_axis /= max(np.linalg.norm(new_axis), 1e-9)
        cross = np.cross(old_axis, new_axis)
        sine = np.linalg.norm(cross)
        cosine = float(np.clip(old_axis @ new_axis, -1., 1.))
        if sine < 1e-8:
            rotation = np.eye(3) if cosine > 0 else _frame(start, end) @ bind[:3, :3].T
        else:
            axis = cross / sine
            skew = np.array([[0., -axis[2], axis[1]],
                             [axis[2], 0., -axis[0]],
                             [-axis[1], axis[0], 0.]])
            rotation = np.eye(3) + skew * sine + (skew @ skew) * (1. - cosine)
        current_matrix = np.eye(4, dtype=np.float64)
        current_matrix[:3, :3] = rotation @ bind[:3, :3]
        current_matrix[:3, 3] = start
        matrices.append(current_matrix @ np.linalg.inv(bind))

    homogeneous = np.column_stack((mesh.bind_vertices, np.ones(len(mesh.bind_vertices))))
    output = np.zeros((len(homogeneous), 3), dtype=np.float64)
    for index, matrix in enumerate(matrices):
        output += mesh.weights[:, index, None] * (homogeneous @ matrix.T)[:, :3]
    return output.astype(np.float32), _normals(output, mesh.faces)
