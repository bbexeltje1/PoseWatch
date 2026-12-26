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
    part_ids: np.ndarray
    part_names: tuple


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


def build_humanoid(p):
    """Build a modular, independently skinned Android-style character.

    Every limb segment and every mechanical joint is its own closed mesh
    component. Components overlap at their joint sockets so the silhouette
    stays connected, but their vertex buffers/topology and skin influences
    never merge with the torso or neighbouring limb segments.
    """
    bones = _bones(p)
    bone_names = tuple(item[0] for item in bones)
    bone_index = {name: index for index, name in enumerate(bone_names)}
    bind_matrices = []
    for _, start, end, _ in bones:
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = _frame(start, end)
        matrix[:3, 3] = start
        bind_matrices.append(matrix)

    all_vertices = []
    all_faces = []
    all_colors = []
    all_weights = []
    all_part_ids = []
    part_names = []

    pelvis = np.asarray(p["pelvis"], dtype=np.float64)
    chest = np.asarray(p["chest"], dtype=np.float64)
    neck = np.asarray(p["neck"], dtype=np.float64)
    head = np.asarray(p["head"], dtype=np.float64)
    shoulders = [np.asarray(v, dtype=np.float64) for v in p["shoulders"]]
    elbows = [np.asarray(v, dtype=np.float64) for v in p["elbows"]]
    wrists = [np.asarray(v, dtype=np.float64) for v in p["wrists"]]
    hand_tips = [np.asarray(v, dtype=np.float64) for v in p["hand_tips"]]
    hips = [np.asarray(v, dtype=np.float64) for v in p["hips"]]
    knees = [np.asarray(v, dtype=np.float64) for v in p["knees"]]
    ankles = [np.asarray(v, dtype=np.float64) for v in p["ankles"]]
    toes = [np.asarray(v, dtype=np.float64) for v in p["toes"]]

    def _append_component(name, local_vertices, local_faces, color, influences):
        if name in part_names:
            raise ValueError(f"Duplicate mesh component name: {name}")
        component_vertices = np.asarray(local_vertices, dtype=np.float64)
        component_faces = np.asarray(local_faces, dtype=np.int32)
        if component_vertices.ndim != 2 or component_vertices.shape[1] != 3:
            raise ValueError(f"{name}: invalid vertex array")
        if component_faces.ndim != 2 or component_faces.shape[1] != 3:
            raise ValueError(f"{name}: invalid triangle array")
        if component_faces.size and (
            int(component_faces.min()) < 0
            or int(component_faces.max()) >= len(component_vertices)
        ):
            raise ValueError(f"{name}: face references a vertex outside its component")
        if not influences:
            raise ValueError(f"{name}: a mesh component must have skin influences")

        row = np.zeros(len(bone_names), dtype=np.float32)
        for bone_name, weight in influences.items():
            if bone_name not in bone_index:
                raise ValueError(f"{name}: unknown skin bone {bone_name}")
            if weight < 0.0:
                raise ValueError(f"{name}: negative skin weight")
            row[bone_index[bone_name]] += float(weight)
        total = float(row.sum())
        if not np.isfinite(total) or abs(total - 1.0) > 1e-5:
            raise ValueError(f"{name}: component weights must sum to 1 (got {total})")
        row /= total

        vertex_offset = sum(len(item) for item in all_vertices)
        part_id = len(part_names)
        part_names.append(name)
        all_vertices.append(component_vertices.astype(np.float32))
        all_faces.append(component_faces + vertex_offset)
        all_colors.append(
            np.broadcast_to(np.asarray(color, dtype=np.float32), component_vertices.shape).copy()
        )
        all_weights.append(np.broadcast_to(row, (len(component_vertices), len(row))).copy())
        all_part_ids.append(np.full(len(component_vertices), part_id, dtype=np.int16))

    def ellipsoid_part(
        name, center, radii, color, influences, rotation=None,
        rings=12, segments=24,
    ):
        local_vertices, local_faces, local_colors = [], [], []
        _ellipsoid(
            local_vertices, local_faces, local_colors,
            np.zeros(3, dtype=np.float64), radii, color,
            rings=rings, segments=segments,
        )
        points = np.asarray(local_vertices, dtype=np.float64)
        if rotation is not None:
            points = points @ np.asarray(rotation, dtype=np.float64).T
        points += np.asarray(center, dtype=np.float64)[None, :]
        _append_component(name, points, local_faces, color, influences)

    def bone_part(
        name, start, end, radius_x, radius_z, color, influences,
        extension=0.025, rings=14, segments=28,
    ):
        start = np.asarray(start, dtype=np.float64)
        end = np.asarray(end, dtype=np.float64)
        axis = end - start
        length = max(float(np.linalg.norm(axis)), 1e-6)
        center = (start + end) * 0.5
        rotation = _frame(start, end)
        ellipsoid_part(
            name, center,
            (radius_x, length * 0.5 + extension, radius_z),
            color, influences, rotation=rotation,
            rings=rings, segments=segments,
        )

    def joint_part(name, center, radius, color, influences, elongation=None):
        rotation = None
        if np.isscalar(radius):
            radii = (float(radius), float(radius), float(radius))
        else:
            radii = tuple(float(value) for value in radius)
            if len(radii) != 3:
                raise ValueError(f"{name}: joint radii must be a scalar or three values")
        if elongation is not None:
            direction, axial_scale = elongation
            direction = np.asarray(direction, dtype=np.float64)
            if np.linalg.norm(direction) > 1e-8:
                rotation = _frame(np.zeros(3), direction)
            radii = (radii[0], radii[1] * float(axial_scale), radii[2])
        ellipsoid_part(
            name, center, radii, color, influences,
            rotation=rotation, rings=12, segments=24,
        )

    # Core body parts are separate closed meshes. The abdomen has a deliberate
    # waist taper; the chest and pelvis overlap only at their socket seams.
    ellipsoid_part(
        "pelvis_core", pelvis, (0.178, 0.135, 0.129), ORANGE,
        {"root": 1.0}, rings=15, segments=30,
    )
    abdomen_center = pelvis + np.array([0.0, 0.205, 0.004])
    ellipsoid_part(
        "abdomen_core", abdomen_center, (0.166, 0.212, 0.126), ORANGE,
        {"root": 0.20, "spine": 0.80}, rings=16, segments=32,
    )
    chest_center = chest + np.array([0.0, 0.015, 0.0])
    ellipsoid_part(
        "chest_core", chest_center, (0.224, 0.176, 0.145), ORANGE,
        {"spine": 1.0}, rings=16, segments=32,
    )
    ellipsoid_part(
        "chest_yoke", chest + np.array([0.0, 0.050, 0.0]),
        (0.245, 0.052, 0.132), IVORY, {"spine": 1.0},
        rings=12, segments=28,
    )

    # Subtle pectoral and abdominal relief remains separate geometry, but is
    # rigidly owned by the chest/spine instead of being fused into arm surfaces.
    for sign, side_name in ((-1.0, "L"), (1.0, "R")):
        ellipsoid_part(
            f"pectoral_{side_name}",
            chest + np.array([sign * 0.092, 0.028, -0.116]),
            (0.083, 0.064, 0.030), ORANGE_LIGHT, {"spine": 1.0},
            rings=10, segments=22,
        )

    # Neck and head are independent from the chest and each other.
    neck_start = np.array([0.0, chest[1] + 0.105, 0.0], dtype=np.float64)
    bone_part(
        "neck_segment", neck_start, neck + np.array([0.0, 0.028, 0.0]),
        0.052, 0.050, NECK_ORANGE, {"neck": 1.0},
        extension=0.020, rings=12, segments=24,
    )
    face_center = head + np.array([0.0, 0.092, 0.0])
    ellipsoid_part(
        "head_shell", face_center, (0.118, 0.139, 0.105), FACE,
        {"head": 1.0}, rings=16, segments=32,
    )
    ellipsoid_part(
        "jaw", head + np.array([0.0, 0.025, -0.004]),
        (0.091, 0.075, 0.090), FACE, {"head": 1.0},
        rings=12, segments=26,
    )
    for sign in (-1.0, 1.0):
        side_name = "L" if sign < 0.0 else "R"
        ellipsoid_part(
            f"ear_{side_name}", face_center + np.array([sign * 0.112, -0.004, 0.0]),
            (0.018, 0.044, 0.026), FACE, {"head": 1.0},
            rings=8, segments=16,
        )
        eye_center = face_center + np.array([sign * 0.043, 0.025, -0.096])
        ellipsoid_part(
            f"eye_white_{side_name}", eye_center, (0.025, 0.015, 0.012),
            EYE_WHITE, {"head": 1.0}, rings=8, segments=16,
        )
        ellipsoid_part(
            f"iris_{side_name}", eye_center + np.array([0.0, 0.0, -0.011]),
            (0.010, 0.011, 0.006), IRIS_BLUE, {"head": 1.0},
            rings=8, segments=16,
        )
        ellipsoid_part(
            f"pupil_{side_name}", eye_center + np.array([0.0, 0.0, -0.015]),
            (0.0045, 0.0065, 0.003), PUPIL, {"head": 1.0},
            rings=6, segments=12,
        )
    ellipsoid_part(
        "nose", face_center + np.array([0.0, -0.030, -0.112]),
        (0.018, 0.038, 0.021), FACE, {"head": 1.0},
        rings=8, segments=16,
    )
    ellipsoid_part(
        "mouth", face_center + np.array([0.0, -0.060, -0.118]),
        (0.023, 0.012, 0.014), LIP, {"head": 1.0},
        rings=8, segments=16,
    )

    # Each arm is a chain of six distinct surfaces: shoulder ball, upper arm,
    # elbow hinge, forearm, wrist cuff and palm. Fingers are separate hand parts.
    for side, sign in ((0, -1.0), (1, 1.0)):
        side_name = "L" if side == 0 else "R"
        upper = f"{side_name}_upperarm"
        fore = f"{side_name}_forearm"
        hand = f"{side_name}_hand"

        joint_part(
            f"shoulder_{side_name}", shoulders[side],
            (0.076, 0.081, 0.078), IVORY, {upper: 1.0},
        )
        bone_part(
            f"upperarm_{side_name}", shoulders[side], elbows[side],
            0.057, 0.050, ORANGE, {upper: 1.0},
            extension=0.032, rings=16, segments=30,
        )
        joint_part(
            f"elbow_{side_name}", elbows[side],
            (0.047, 0.047, 0.047), ORANGE_LIGHT,
            {upper: 0.50, fore: 0.50},
        )
        fore_axis = wrists[side] - elbows[side]
        bone_part(
            f"forearm_{side_name}", elbows[side], wrists[side],
            0.044, 0.039, ORANGE, {fore: 1.0},
            extension=0.030, rings=16, segments=30,
        )
        wrist_rotation = _frame(elbows[side], wrists[side])
        joint_part(
            f"wrist_{side_name}", wrists[side],
            (0.035, 0.035, 0.035), SEAM,
            {fore: 0.50, hand: 0.50},
        )

        hand_vector = hand_tips[side] - wrists[side]
        hand_length = max(float(np.linalg.norm(hand_vector)), 1e-6)
        hand_direction = hand_vector / hand_length
        hand_frame = _frame(wrists[side], hand_tips[side])
        palm_center = wrists[side] + hand_direction * (hand_length * 0.48)
        ellipsoid_part(
            f"hand_{side_name}", palm_center,
            (0.030, max(0.040, hand_length * 0.48), 0.023),
            ORANGE_LIGHT, {hand: 1.0}, rotation=hand_frame,
            rings=12, segments=24,
        )

        # Four short fingers fan forward from the palm; each remains owned by
        # the hand bone and has its own closed mesh for clear separation.
        finger_base = wrists[side] + hand_direction * (hand_length * 0.72)
        finger_spread = hand_frame[:, 0]
        for finger_index in range(4):
            spread = (finger_index - 1.5) * 0.012
            finger_start = finger_base + finger_spread * spread
            finger_end = (
                finger_start
                + hand_direction * (0.030 + 0.004 * (1.0 - abs(finger_index - 1.5)))
            )
            bone_part(
                f"finger_{side_name}_{finger_index}",
                finger_start, finger_end, 0.0075, 0.0065,
                ORANGE_LIGHT, {hand: 1.0}, extension=0.010,
                rings=8, segments=14,
            )
        thumb_start = palm_center + finger_spread * (sign * 0.024)
        thumb_end = thumb_start + hand_direction * 0.030 - finger_spread * (sign * 0.018)
        bone_part(
            f"thumb_{side_name}", thumb_start, thumb_end,
            0.010, 0.008, ORANGE, {hand: 1.0},
            extension=0.008, rings=8, segments=14,
        )

    # Pelvis/hip, thigh, knee, calf, ankle and foot are likewise separate
    # closed meshes, with the joint balls blended only across their two neighbours.
    for side, sign in ((0, -1.0), (1, 1.0)):
        side_name = "L" if side == 0 else "R"
        thigh = f"{side_name}_thigh"
        calf = f"{side_name}_calf"
        foot = f"{side_name}_foot"

        joint_part(
            f"hip_{side_name}", hips[side],
            (0.069, 0.086, 0.076), IVORY, {thigh: 1.0},
        )
        bone_part(
            f"thigh_{side_name}", hips[side], knees[side],
            0.087, 0.077, IVORY, {thigh: 1.0},
            extension=0.034, rings=16, segments=30,
        )
        joint_part(
            f"knee_{side_name}", knees[side],
            (0.061, 0.062, 0.059), IVORY,
            {thigh: 0.50, calf: 0.50},
        )
        bone_part(
            f"calf_{side_name}", knees[side], ankles[side],
            0.064, 0.057, IVORY, {calf: 1.0},
            extension=0.032, rings=16, segments=30,
        )
        joint_part(
            f"ankle_{side_name}", ankles[side],
            (0.044, 0.050, 0.047), SEAM,
            {calf: 0.50, foot: 0.50},
        )
        foot_vector = toes[side] - ankles[side]
        foot_length = max(float(np.linalg.norm(foot_vector)), 1e-6)
        foot_frame = _frame(ankles[side], toes[side])
        foot_center = ankles[side] + foot_vector * 0.47
        ellipsoid_part(
            f"foot_{side_name}", foot_center,
            (0.074, foot_length * 0.60, 0.070),
            IVORY, {foot: 1.0}, rotation=foot_frame,
            rings=14, segments=28,
        )

    vertices = np.concatenate(all_vertices, axis=0).astype(np.float32)
    faces = np.concatenate(all_faces, axis=0).astype(np.int32)
    colors = np.concatenate(all_colors, axis=0).astype(np.float32)
    weights = np.concatenate(all_weights, axis=0).astype(np.float32)
    part_ids = np.concatenate(all_part_ids, axis=0).astype(np.int16)

    # Guard the component contract at build time, rather than discovering a
    # cross-part face or missing joint later in the renderer.
    if len(vertices) != len(weights) or len(vertices) != len(part_ids):
        raise RuntimeError("Modular mesh arrays lost vertex alignment.")
    if not np.all(np.isfinite(vertices)) or not np.all(np.isfinite(weights)):
        raise RuntimeError("Modular mesh contains non-finite vertex or weight data.")
    if np.max(np.abs(weights.sum(axis=1) - 1.0)) > 1e-5:
        raise RuntimeError("Every modular mesh vertex must have normalized skin weights.")
    face_parts = part_ids[faces]
    if not np.all(face_parts == face_parts[:, :1]):
        raise RuntimeError("A triangle spans more than one independent mesh component.")

    return SkinnedHumanoid(
        vertices,
        faces,
        bone_names,
        weights,
        np.asarray(bind_matrices, dtype=np.float32),
        colors,
        part_ids,
        tuple(part_names),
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
