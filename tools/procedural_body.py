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


def _skin_weights(vertices, bones):
    distances = []
    for _, start, end, radius in bones:
        start = np.asarray(start, dtype=np.float64)
        end = np.asarray(end, dtype=np.float64)
        axis = end - start
        t = np.clip(((vertices - start) @ axis) / max(axis @ axis, 1e-9), 0., 1.)
        nearest = start + t[:, None] * axis
        distances.append(np.linalg.norm(vertices - nearest, axis=1) / max(radius, .035))
    distance = np.stack(distances, axis=1)
    ids = np.argpartition(distance, 4, axis=1)[:, :4]
    nearest = np.take_along_axis(distance, ids, axis=1)
    raw = 1. / np.maximum(nearest + .04, 1e-5) ** 3
    local = raw / raw.sum(axis=1, keepdims=True)
    weights = np.zeros((len(vertices), len(bones)), dtype=np.float32)
    np.put_along_axis(weights, ids, local.astype(np.float32), axis=1)
    return weights


def build_humanoid(p):
    vertices, faces, colors = [], [], []

    # Continuous orange anatomical trunk. The shoulder yoke is an overlay, not
    # a stack of chunky breastplate pieces.
    torso_y = [.76, .82, .89, .97, 1.05, 1.14, 1.23, 1.32, 1.41, 1.49, 1.56, 1.63]
    torso_rx = [.16, .18, .18, .16, .145, .148, .155, .17, .19, .215, .22, .17]
    torso_rz = [.12, .13, .13, .115, .105, .11, .115, .125, .14, .15, .145, .115]
    _loft(vertices, faces, colors, [(0., y, 0.) for y in torso_y],
          list(zip(torso_rx, torso_rz)), segments=40,
          ring_colors=[ORANGE, ORANGE, ORANGE_LIGHT, ORANGE, ORANGE,
                       ORANGE_LIGHT, ORANGE, ORANGE, ORANGE_LIGHT, ORANGE,
                       ORANGE, ORANGE])

    # Distinct burnt-orange neck, then the pale, human-shaped head.
    _loft(vertices, faces, colors,
          [(0., 1.53, 0.), (0., 1.59, 0.), (0., 1.66, 0.), (0., 1.74, 0.)],
          [(.062, .066), (.058, .060), (.062, .066), (.070, .075)],
          segments=32, ring_colors=[NECK_ORANGE, NECK_ORANGE, NECK_ORANGE, NECK_ORANGE])
    head_anchor = np.asarray(p["head"], dtype=np.float64)
    head_y = head_anchor[1]
    head_points = [
        (0., head_y - .005, 0.), (0., head_y + .055, 0.),
        (0., head_y + .12, 0.), (0., head_y + .19, 0.),
        (0., head_y + .255, 0.), (0., head_y + .29, 0.),
    ]
    head_radii = [(.064, .071), (.090, .095), (.106, .112),
                  (.105, .112), (.085, .092), (.047, .055)]
    _loft(vertices, faces, colors, head_points, head_radii,
          segments=40, ring_colors=[FACE] * len(head_points))

    # Human face: pale sclera, natural light-blue irises, small pupils, brow,
    # nose bridge and a restrained lip line. All details follow the head bone.
    for side in (-1., 1.):
        eye_x = side * .043
        eye_y = head_y + .165
        _ellipsoid(vertices, faces, colors, (eye_x, eye_y, -.098),
                   (.018, .012, .008), EYE_WHITE, rings=10, segments=24)
        _ellipsoid(vertices, faces, colors, (eye_x, eye_y, -.105),
                   (.0075, .0085, .0038), IRIS_BLUE, rings=10, segments=20)
        _ellipsoid(vertices, faces, colors, (eye_x, eye_y, -.108),
                   (.0032, .0050, .0020), PUPIL, rings=8, segments=16)
        _ellipsoid(vertices, faces, colors, (eye_x, head_y + .185, -.094),
                   (.022, .0045, .004), FACE, rings=8, segments=20)
        _ellipsoid(vertices, faces, colors, (side * .090, head_y + .105, -.003),
                   (.014, .030, .018), FACE, rings=10, segments=20)
    _ellipsoid(vertices, faces, colors, (0., head_y + .105, -.112),
               (.013, .032, .014), FACE, rings=12, segments=20)
    _ellipsoid(vertices, faces, colors, (0., head_y + .079, -.123),
               (.017, .011, .012), FACE, rings=10, segments=20)
    _ellipsoid(vertices, faces, colors, (0., head_y + .045, -.104),
               (.022, .0030, .0032), LIP, rings=8, segments=24)

    for side in range(2):
        sign = -1. if side == 0 else 1.
        sh = np.asarray(p["shoulders"][side], dtype=np.float64)
        el = np.asarray(p["elbows"][side], dtype=np.float64)
        wr = np.asarray(p["wrists"][side], dtype=np.float64)
        hand = np.asarray(p["hand_tips"][side], dtype=np.float64)
        hip = np.asarray(p["hips"][side], dtype=np.float64)
        knee = np.asarray(p["knees"][side], dtype=np.float64)
        ankle = np.asarray(p["ankles"][side], dtype=np.float64)
        toe = np.asarray(p["toes"][side], dtype=np.float64)

        # White shoulder cap. The underlying arm remains a continuous orange
        # tube so no gap appears when the arm swings.
        _ellipsoid(vertices, faces, colors, sh + np.array([0., .012, 0.]),
                   (.108, .125, .112), IVORY, rings=16, segments=32)

        # Orange arms with narrow dark seam rings at elbow and wrist.
        inward = sh.copy()
        inward[0] += (-1. if side == 0 else 1.) * .105
        arm_points = [
            inward, sh,
            sh + (el - sh) * .34,
            sh + (el - sh) * .88,
            el,
            el + (wr - el) * .14,
            el + (wr - el) * .82,
            wr,
            wr + (hand - wr) * .38,
            hand,
        ]
        arm_radii = [
            (.063, .063), (.082, .078), (.079, .074), (.066, .063),
            (.061, .059), (.055, .052), (.050, .049), (.047, .046),
            (.045, .044), (.038, .038),
        ]
        arm_colors = [ORANGE, ORANGE, ORANGE_LIGHT, SEAM, ORANGE,
                      ORANGE, ORANGE, SEAM, ORANGE, ORANGE]
        _loft(vertices, faces, colors, arm_points, arm_radii,
              segments=32, cap_start=False, cap_end=True, ring_colors=arm_colors)

        # White outer hip panels; orange remains visible down the centre.
        outer_hip = hip + np.array([sign * .073, -.005, -.004])
        _ellipsoid(vertices, faces, colors, outer_hip,
                   (.058, .145, .108), IVORY, rings=16, segments=28)

        # Pale, rounded knee caps with fine dark seam accents.
        _ellipsoid(vertices, faces, colors, knee + np.array([0., 0., -.012]),
                   (.079, .078, .043), IVORY, rings=14, segments=28)
        _ellipsoid(vertices, faces, colors, knee + np.array([0., 0., -.051]),
                   (.080, .004, .003), SEAM, rings=6, segments=24)

        # Continuous white thigh-to-foot silhouette. The knee caps and hip
        # panels sit over it as restrained overlapping shells.
        inner = hip.copy()
        inner[0] += (-1. if side == 0 else 1.) * .070
        inner[1] += .035
        leg_points = [inner, hip, hip + (knee - hip) * .48, knee,
                      knee + (ankle - knee) * .48, ankle,
                      ankle + (toe - ankle) * .50, toe]
        leg_radii = [
            (.084, .083), (.125, .117), (.117, .109), (.086, .083),
            (.075, .073), (.061, .061), (.073, .112), (.055, .102),
        ]
        _loft(vertices, faces, colors, leg_points, leg_radii,
              segments=36, cap_start=False, cap_end=True, ring_colors=[IVORY] * len(leg_points))

    # Broad white clavicle yoke, sitting above the pectoral anatomy.
    _ellipsoid(vertices, faces, colors, (0., 1.565, -.002),
               (.292, .060, .139), IVORY, rings=16, segments=40)

    # Convert once to arrays; all decorative surfaces use the same articulated
    # nearest-four-bone skinning as the anatomical base mesh.
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    colors = np.clip(np.asarray(colors, dtype=np.float32), 0., 1.)
    bones = _bones(p)
    names = tuple(item[0] for item in bones)
    bind_matrices = []
    for _, start, end, _ in bones:
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = _frame(start, end)
        matrix[:3, 3] = start
        bind_matrices.append(matrix)
    weights = _skin_weights(vertices, bones)
    return SkinnedHumanoid(
        vertices.astype(np.float32), faces, names, weights,
        np.asarray(bind_matrices, dtype=np.float32), colors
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
