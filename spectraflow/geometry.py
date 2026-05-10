"""Geometry generation for color space overlays."""

import numpy as np
from itertools import combinations

from .color_spaces import rgb_to_positions
from .config import HSL_SPACE_SCALE, HSV_SPACE_SCALE


def sample_color_space_points(color_space: str, levels: int = 17) -> np.ndarray:
    """Sample RGB cube and map into selected color space (used for stable bounds)."""
    vals = np.linspace(0.0, 255.0, levels, dtype=np.float32)
    rr, gg, bb = np.meshgrid(vals, vals, vals, indexing="ij")
    rgb = np.stack([rr, gg, bb], axis=-1).reshape(-1, 3).astype(np.uint8)
    return rgb_to_positions(rgb, color_space).astype(np.float32)


def convex_hull_face_polygons(points: np.ndarray, tolerance: float = 1e-5):
    """Return ordered hull face polygons for a small 3D point set."""
    points = np.asarray(points, dtype=np.float32)
    if points.shape[0] < 2:
        return []

    faces = []
    seen_faces = set()

    for i, j, k in combinations(range(points.shape[0]), 3):
        a = points[i]
        b = points[j]
        c = points[k]
        normal = np.cross(b - a, c - a)
        norm = float(np.linalg.norm(normal))
        if norm <= tolerance:
            continue

        normal /= norm
        signed = (points - a) @ normal
        if np.any(signed > tolerance) and np.any(signed < -tolerance):
            continue

        face_idx = tuple(np.flatnonzero(np.abs(signed) <= tolerance).tolist())
        if len(face_idx) < 3 or face_idx in seen_faces:
            continue

        seen_faces.add(face_idx)
        faces.append(face_idx)

    polygons = []

    for face_idx in faces:
        face_pts = points[list(face_idx)]
        face_center = face_pts.mean(axis=0)
        face_rel = face_pts - face_center

        if face_pts.shape[0] >= 3:
            _, _, vh = np.linalg.svd(face_rel, full_matrices=False)
            normal = vh[-1]
        else:
            continue

        normal_norm = float(np.linalg.norm(normal))
        if normal_norm <= tolerance:
            continue
        normal /= normal_norm

        ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if abs(float(np.dot(ref, normal))) > 0.9:
            ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        axis_x = np.cross(normal, ref)
        axis_x_norm = float(np.linalg.norm(axis_x))
        if axis_x_norm <= tolerance:
            continue
        axis_x /= axis_x_norm
        axis_y = np.cross(normal, axis_x)

        angles = np.arctan2(face_rel @ axis_y, face_rel @ axis_x)
        order = np.argsort(angles)
        ordered = [face_idx[idx] for idx in order]
        if len(ordered) >= 3:
            polygons.append(ordered)

    return polygons


def polygons_to_edges(polygons):
    """Convert polygon list to unique edges."""
    edge_set = set()
    for poly in polygons:
        for idx in range(len(poly)):
            u = int(poly[idx])
            v = int(poly[(idx + 1) % len(poly)])
            if u != v:
                edge_set.add((u, v) if u < v else (v, u))
    if not edge_set:
        return np.empty((0, 2), dtype=np.uint32)
    return np.array(sorted(edge_set), dtype=np.uint32)


def polygons_to_triangles(polygons):
    """Convert polygon list to triangle mesh faces."""
    tri_list = []
    for poly in polygons:
        if len(poly) < 3:
            continue
        root = int(poly[0])
        for i in range(1, len(poly) - 1):
            tri_list.append([root, int(poly[i]), int(poly[i + 1])])
    if not tri_list:
        return np.empty((0, 3), dtype=np.uint32)
    return np.array(tri_list, dtype=np.uint32)


def build_hsl_bicone_geometry(hue_segments: int = 48, lightness_segments: int = 17):
    """Return a curved HSL bicone as (vertices, edges, faces)."""
    hue_segments = max(12, int(hue_segments))
    lightness_segments = max(5, int(lightness_segments))

    verts = []
    ring_indices = []

    # Bottom and top poles.
    bottom_idx = 0
    top_idx = 1
    verts.append([0.0, 0.0, 0.0])
    verts.append([0.0, 0.0, 1.0])

    l_values = np.linspace(0.0, 1.0, lightness_segments, dtype=np.float32)
    theta = np.linspace(0.0, 2.0 * np.pi, hue_segments, endpoint=False, dtype=np.float32)
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)

    for l in l_values[1:-1]:
        radius = float(1.0 - abs(2.0 * float(l) - 1.0))
        if radius <= 1e-6:
            continue
        ring = []
        for i in range(hue_segments):
            ring.append(len(verts))
            verts.append([radius * float(cos_theta[i]), radius * float(sin_theta[i]), float(l)])
        ring_indices.append(ring)

    verts = np.asarray(verts, dtype=np.float32)
    verts *= float(HSL_SPACE_SCALE)

    if not ring_indices:
        edges = np.array([[bottom_idx, top_idx]], dtype=np.uint32)
        faces = np.empty((0, 3), dtype=np.uint32)
        return verts, edges, faces

    edges = []

    # Curved latitude rings.
    for ring in ring_indices:
        for i in range(hue_segments):
            u = ring[i]
            v = ring[(i + 1) % hue_segments]
            edges.append((u, v))

    # Curved meridians from bottom to top.
    for i in range(hue_segments):
        edges.append((bottom_idx, ring_indices[0][i]))
        for k in range(len(ring_indices) - 1):
            edges.append((ring_indices[k][i], ring_indices[k + 1][i]))
        edges.append((ring_indices[-1][i], top_idx))

    faces = []

    # Bottom cap triangles.
    first_ring = ring_indices[0]
    for i in range(hue_segments):
        a = first_ring[i]
        b = first_ring[(i + 1) % hue_segments]
        faces.append((bottom_idx, b, a))

    # Side quads split into triangles.
    for k in range(len(ring_indices) - 1):
        ring_a = ring_indices[k]
        ring_b = ring_indices[k + 1]
        for i in range(hue_segments):
            a0 = ring_a[i]
            a1 = ring_a[(i + 1) % hue_segments]
            b0 = ring_b[i]
            b1 = ring_b[(i + 1) % hue_segments]
            faces.append((a0, b1, b0))
            faces.append((a0, a1, b1))

    # Top cap triangles.
    last_ring = ring_indices[-1]
    for i in range(hue_segments):
        a = last_ring[i]
        b = last_ring[(i + 1) % hue_segments]
        faces.append((top_idx, a, b))

    return verts, np.asarray(edges, dtype=np.uint32), np.asarray(faces, dtype=np.uint32)


def build_hsv_cylinder_geometry(hue_segments: int = 48, value_segments: int = 17):
    """Return a curved HSV cylinder as (vertices, edges, faces)."""
    hue_segments = max(12, int(hue_segments))
    value_segments = max(2, int(value_segments))

    verts = []
    ring_indices = []

    theta = np.linspace(0.0, 2.0 * np.pi, hue_segments, endpoint=False, dtype=np.float32)
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    v_values = np.linspace(0.0, 1.0, value_segments, dtype=np.float32)

    center_bottom_idx = 0
    center_top_idx = 1
    verts.append([0.0, 0.0, 0.0])
    verts.append([0.0, 0.0, 1.0])

    for v in v_values:
        ring = []
        for i in range(hue_segments):
            ring.append(len(verts))
            verts.append([float(cos_theta[i]), float(sin_theta[i]), float(v)])
        ring_indices.append(ring)

    verts = np.asarray(verts, dtype=np.float32)
    verts *= float(HSV_SPACE_SCALE)

    edges = []
    for ring in ring_indices:
        for i in range(hue_segments):
            u = ring[i]
            w = ring[(i + 1) % hue_segments]
            edges.append((u, w))

    for i in range(hue_segments):
        for k in range(len(ring_indices) - 1):
            edges.append((ring_indices[k][i], ring_indices[k + 1][i]))

    for i in range(hue_segments):
        edges.append((center_bottom_idx, ring_indices[0][i]))
        edges.append((center_top_idx, ring_indices[-1][i]))

    faces = []

    # Bottom cap.
    bottom_ring = ring_indices[0]
    for i in range(hue_segments):
        a = bottom_ring[i]
        b = bottom_ring[(i + 1) % hue_segments]
        faces.append((center_bottom_idx, b, a))

    # Side wall.
    for k in range(len(ring_indices) - 1):
        ring_a = ring_indices[k]
        ring_b = ring_indices[k + 1]
        for i in range(hue_segments):
            a0 = ring_a[i]
            a1 = ring_a[(i + 1) % hue_segments]
            b0 = ring_b[i]
            b1 = ring_b[(i + 1) % hue_segments]
            faces.append((a0, b1, b0))
            faces.append((a0, a1, b1))

    # Top cap.
    top_ring = ring_indices[-1]
    for i in range(hue_segments):
        a = top_ring[i]
        b = top_ring[(i + 1) % hue_segments]
        faces.append((center_top_idx, a, b))

    return verts, np.asarray(edges, dtype=np.uint32), np.asarray(faces, dtype=np.uint32)


def build_space_overlay_geometry(color_space: str):
    """Return (vertices, wireframe_edges, mesh_faces) for the active color space."""
    if color_space == "HSL":
        return build_hsl_bicone_geometry()

    if color_space == "HSV":
        return build_hsv_cylinder_geometry()

    if color_space in ("OKLab", "YCbCr"):
        corner_rgb_255 = np.array([
            [0, 0, 0],
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [255, 255, 0],
            [255, 0, 255],
            [0, 255, 255],
            [255, 255, 255],
        ], dtype=np.uint8)
        verts = rgb_to_positions(corner_rgb_255, color_space).astype(np.float32)
        polygons = convex_hull_face_polygons(verts)
        edges = polygons_to_edges(polygons)
        faces = polygons_to_triangles(polygons)
        return verts, edges, faces

    # RGB is naturally bounded in a box, and CIELab uses a sampled box
    # to avoid visible out-of-bounds points.
    if color_space == "RGB":
        mn = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        mx = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    else:
        samples = sample_color_space_points(color_space)
        mn = samples.min(axis=0).astype(np.float32)
        mx = samples.max(axis=0).astype(np.float32)

    verts = np.array([
        [mn[0], mn[1], mn[2]],
        [mx[0], mn[1], mn[2]],
        [mx[0], mx[1], mn[2]],
        [mn[0], mx[1], mn[2]],
        [mn[0], mn[1], mx[2]],
        [mx[0], mn[1], mx[2]],
        [mx[0], mx[1], mx[2]],
        [mn[0], mx[1], mx[2]],
    ], dtype=np.float32)

    edges = np.array([
        [0, 1], [1, 2], [2, 3], [3, 0],
        [4, 5], [5, 6], [6, 7], [7, 4],
        [0, 4], [1, 5], [2, 6], [3, 7],
    ], dtype=np.uint32)

    faces = np.array([
        [0, 1, 2], [0, 2, 3],
        [4, 6, 5], [4, 7, 6],
        [0, 4, 5], [0, 5, 1],
        [1, 5, 6], [1, 6, 2],
        [2, 6, 7], [2, 7, 3],
        [3, 7, 4], [3, 4, 0],
    ], dtype=np.uint32)

    return verts, edges, faces
