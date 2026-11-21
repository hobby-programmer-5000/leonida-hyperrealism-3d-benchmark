#!/usr/bin/env python3
"""
Leonida v2 — Principal 3D Character Body, Tailored Streetwear & PBR Texture Generator (Iter 2)
Builds a seamless 1.68m anatomical contrapposto body + continuous sculpted jeans +
tailored cropped dark espresso-burgundy leather biker jacket (closed shoulder yoke,
crisp wide folded lapels, seamless sleeves) + ribbed off-white tank top + 2-tier 18k
gold necklace + cognac brown leather belt + 5-finger articulated hands (watch &
smartphone) + sleek grounded black lace-up combat boots.
"""

import io
import json
import math
import os
import struct
import time
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw

# ==============================================================================
# LOCKED SPATIAL CONTRACT (Millimeter Exact — Matches src/config.js)
# ==============================================================================
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_DIR = os.path.join(ROOT_DIR, "assets", "models")
TEXTURES_DIR = os.path.join(ROOT_DIR, "assets", "textures")
DEBUG_DIR = os.path.join(ROOT_DIR, "assets", "debug")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(TEXTURES_DIR, exist_ok=True)
os.makedirs(DEBUG_DIR, exist_ok=True)

NECK_SEAM_Y = 1.465
NECK_SEAM_CENTER = np.array([0.0, 1.465, -0.006], dtype=np.float64)
NECK_SEAM_RX = 0.0475
NECK_SEAM_RZ = 0.0505

# Exact shared warm olive-tan Latina skin (#c48760) locked 1:1 with face-hair at NECK_SEAM!
SKIN_BASE_RGB = np.array([196.0, 135.0, 96.0], dtype=np.float64)


# ==============================================================================
# UTILITY MATH & MESH INFRASTRUCTURE
# ==============================================================================
def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def lerp(a, b, t):
    return a * (1.0 - t) + b * t


def normalize(v, eps=1e-8):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


def compute_vertex_normals(verts, faces):
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts, dtype=np.float64)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    return normalize(vn)


def taubin_smooth(verts, faces, iterations=4, lam=0.42, mu=-0.44, weights=None):
    """Volume-preserving Taubin Laplacian smoothing with per-vertex lock weights."""
    n = len(verts)
    e0 = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    e1 = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    rows = np.concatenate([e0, e1])
    cols = np.concatenate([e1, e0])
    data = np.ones(len(rows), dtype=np.float64)
    adj = coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_deg = 1.0 / np.maximum(deg, 1.0)

    w = np.ones((n, 1), dtype=np.float64) if weights is None else weights.reshape(n, 1)
    v = verts.astype(np.float64).copy()
    for _ in range(iterations):
        avg = (adj @ v) * inv_deg[:, None]
        v = v + (lam * w) * (avg - v)
        avg = (adj @ v) * inv_deg[:, None]
        v = v + (mu * w) * (avg - v)
    return v


def weld_seam_normals(verts, nrms, tol=1e-5):
    """Average normals across duplicated UV-seam vertices so cylindrical wraps have ZERO seam crease."""
    tree = cKDTree(verts)
    pairs = tree.query_pairs(tol)
    if not pairs:
        return nrms
    out = nrms.copy()
    groups = {}
    for a, b in pairs:
        groups.setdefault(a, []).append(b)
        groups.setdefault(b, []).append(a)
    for k, nbrs in groups.items():
        idxs = [k] + nbrs
        avg = np.mean(nrms[idxs], axis=0)
        norm = np.linalg.norm(avg)
        if norm > 1e-8:
            out[k] = avg / norm
    return out


def split_uv_wrap_seams(verts, uvs, faces, nrms=None):
    """
    Eliminate horizontal UV wrap-around streaks on closed cylindrical/branched meshes:
    for any triangle crossing the u=0/u=1 seam (u span > 0.5), duplicate the low-u
    vertices with u+1.0 while keeping identical 3D positions and smooth normals!
    """
    v_list = verts.tolist()
    uv_list = uvs.tolist()
    n_list = nrms.tolist() if nrms is not None else None
    new_faces = faces.copy()
    dup_cache = {}

    for fi in range(len(new_faces)):
        i0, i1, i2 = int(new_faces[fi, 0]), int(new_faces[fi, 1]), int(new_faces[fi, 2])
        us = (uv_list[i0][0], uv_list[i1][0], uv_list[i2][0])
        if max(us) - min(us) > 0.5:
            for ci, idx in enumerate((i0, i1, i2)):
                if uv_list[idx][0] < 0.5:
                    if idx not in dup_cache:
                        dup_cache[idx] = len(v_list)
                        v_list.append(v_list[idx])
                        uv_list.append([uv_list[idx][0] + 1.0, uv_list[idx][1]])
                        if n_list is not None:
                            n_list.append(n_list[idx])
                    new_faces[fi, ci] = dup_cache[idx]

    out_v = np.array(v_list, dtype=np.float64)
    out_uv = np.array(uv_list, dtype=np.float64)
    out_n = np.array(n_list, dtype=np.float64) if n_list is not None else None
    return out_v, out_uv, new_faces, out_n


def build_grid_faces(n_rings, n_cols, closed_u=True, flip=False):
    faces = []
    u_count = n_cols if closed_u else n_cols - 1
    for r in range(n_rings - 1):
        r0 = r * n_cols
        r1 = (r + 1) * n_cols
        for c in range(u_count):
            cn = (c + 1) % n_cols
            a, b, d, e = r0 + c, r0 + cn, r1 + c, r1 + cn
            if not flip:
                faces.append([a, b, e])
                faces.append([a, e, d])
            else:
                faces.append([a, e, b])
                faces.append([a, d, e])
    return np.array(faces, dtype=np.uint32)


def ensure_outward_winding(verts, faces, center_ref=None):
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    if center_ref is None:
        center_ref = np.mean(verts, axis=0)
    tri_c = (v0 + v1 + v2) / 3.0
    score = np.sum(np.einsum("ij,ij->i", fn, tri_c - center_ref))
    if score < 0:
        return faces[:, [0, 2, 1]].copy()
    return faces


def make_tube_along_curve(pts, radii, n_seg=18, cap_start=True, cap_end=True,
                          uv_v_scale=1.0, twist=0.0, radius_fn=None, closed_loop=False):
    """Sweep a smooth parallel-transport frame tube along 3D polyline pts."""
    pts = np.asarray(pts, dtype=np.float64)
    n_pts = len(pts)
    if np.ndim(radii) == 0:
        radii = np.full(n_pts, float(radii), dtype=np.float64)
    else:
        radii = np.asarray(radii, dtype=np.float64)

    tangents = np.zeros_like(pts)
    if closed_loop and n_pts > 2:
        tangents[0] = pts[1] - pts[-2]
        tangents[-1] = tangents[0]
        tangents[1:-1] = pts[2:] - pts[:-2]
    else:
        tangents[0] = pts[1] - pts[0]
        tangents[-1] = pts[-1] - pts[-2]
        if n_pts > 2:
            tangents[1:-1] = pts[2:] - pts[:-2]
    tangents = normalize(tangents)

    ref = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(tangents[0], ref)) > 0.9:
        ref = np.array([1.0, 0.0, 0.0])
    n0 = normalize(ref - tangents[0] * np.dot(ref, tangents[0]))
    b0 = np.cross(tangents[0], n0)

    normals = np.zeros_like(pts)
    binormals = np.zeros_like(pts)
    normals[0] = n0
    binormals[0] = b0
    for i in range(1, n_pts):
        t_prev = tangents[i - 1]
        t_curr = tangents[i]
        axis = np.cross(t_prev, t_curr)
        sin_a = np.linalg.norm(axis)
        cos_a = np.clip(np.dot(t_prev, t_curr), -1.0, 1.0)
        if sin_a > 1e-7:
            axis = axis / sin_a
            angle = math.atan2(sin_a, cos_a)
            v = normals[i - 1]
            nv = v * math.cos(angle) + np.cross(axis, v) * math.sin(angle) + axis * np.dot(axis, v) * (1.0 - math.cos(angle))
            normals[i] = normalize(nv - t_curr * np.dot(nv, t_curr))
        else:
            normals[i] = normalize(normals[i - 1] - t_curr * np.dot(normals[i - 1], t_curr))
        binormals[i] = np.cross(t_curr, normals[i])

    seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg_lens)])
    arc_norm = arc / max(arc[-1], 1e-8)

    angles = np.linspace(0.0, 2.0 * math.pi, n_seg + 1)
    verts, uvs = [], []
    for i in range(n_pts):
        t_frac = arc_norm[i]
        for j, a in enumerate(angles):
            aa = a + twist * t_frac
            r = radii[i]
            if radius_fn is not None:
                rx, ry = radius_fn(t_frac, aa, r)
            else:
                rx = ry = r
            pos = pts[i] + normals[i] * (rx * math.cos(aa)) + binormals[i] * (ry * math.sin(aa))
            verts.append(pos)
            uvs.append([j / n_seg, t_frac * uv_v_scale])

    verts = np.array(verts, dtype=np.float64)
    uvs = np.array(uvs, dtype=np.float64)
    nc = n_seg + 1
    faces = []
    for i in range(n_pts - 1):
        r0 = i * nc
        r1 = (i + 1) * nc
        for j in range(n_seg):
            a, b, d, e = r0 + j, r0 + j + 1, r1 + j, r1 + j + 1
            # Right-handed outward CCW winding: (da) x (dt) = +outward radial normal!
            faces.append([a, b, e])
            faces.append([a, e, d])

    if cap_start:
        ci = len(verts)
        verts = np.vstack([verts, pts[0:1]])
        uvs = np.vstack([uvs, [[0.5, 0.0]]])
        for j in range(n_seg):
            faces.append([ci, j + 1, j])
    if cap_end:
        ci = len(verts)
        verts = np.vstack([verts, pts[-1:]])
        uvs = np.vstack([uvs, [[0.5, uv_v_scale]]])
        r_last = (n_pts - 1) * nc
        for j in range(n_seg):
            faces.append([ci, r_last + j, r_last + j + 1])

    faces = np.array(faces, dtype=np.uint32)
    return verts, uvs, faces


def make_box(sx, sy, sz, bevel=0.0):
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    if bevel <= 0.0:
        face_defs = [
            ([(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]),
            ([(hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz)]),
            ([(hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz)]),
            ([(-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz)]),
            ([(-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz)]),
            ([(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)]),
        ]
        verts, uvs, faces = [], [], []
        for idx, quad in enumerate(face_defs):
            base = idx * 4
            verts.extend(quad)
            uvs.extend([[0, 1], [1, 1], [1, 0], [0, 0]])
            faces.append([base, base + 1, base + 2])
            faces.append([base, base + 2, base + 3])
        return np.array(verts, dtype=np.float64), np.array(uvs, dtype=np.float64), np.array(faces, dtype=np.uint32)
    else:
        nu, nv = 24, 16
        u = np.linspace(0, 2 * math.pi, nu + 1)
        v = np.linspace(-math.pi * 0.5, math.pi * 0.5, nv)
        uu, vv = np.meshgrid(u, v)
        p = 0.25
        def spow(x, e):
            return np.sign(x) * (np.abs(x) ** e)
        x = hx * spow(np.cos(vv), p) * spow(np.cos(uu), p)
        y = hy * spow(np.sin(vv), p)
        z = hz * spow(np.cos(vv), p) * spow(np.sin(uu), p)
        verts = np.stack([x, y, z], axis=-1).reshape(-1, 3)
        uvs = np.stack([uu / (2 * math.pi), 0.5 - vv / math.pi], axis=-1).reshape(-1, 2)
        faces = build_grid_faces(nv, nu + 1, closed_u=False, flip=True)
        faces = ensure_outward_winding(verts, faces, np.zeros(3))
        return verts, uvs, faces


def make_cylinder(r_bot, r_top, height, n_seg=24, cap=True):
    angles = np.linspace(0, 2 * math.pi, n_seg + 1)
    verts, uvs, faces = [], [], []
    for y, r, v_uv in [(-height * 0.5, r_bot, 1.0), (height * 0.5, r_top, 0.0)]:
        for j, a in enumerate(angles):
            verts.append([r * math.cos(a), y, r * math.sin(a)])
            uvs.append([j / n_seg, v_uv])
    nc = n_seg + 1
    for j in range(n_seg):
        faces.append([j, j + 1, nc + j + 1])
        faces.append([j, nc + j + 1, nc + j])
    verts = np.array(verts, dtype=np.float64)
    uvs = np.array(uvs, dtype=np.float64)
    if cap:
        bi = len(verts)
        verts = np.vstack([verts, [[0, -height * 0.5, 0]]])
        uvs = np.vstack([uvs, [[0.5, 0.5]]])
        for j in range(n_seg):
            faces.append([bi, j + 1, j])
        ti = len(verts)
        verts = np.vstack([verts, [[0, height * 0.5, 0]]])
        uvs = np.vstack([uvs, [[0.5, 0.5]]])
        for j in range(n_seg):
            faces.append([ti, nc + j, nc + j + 1])
    faces = np.array(faces, dtype=np.uint32)
    faces = ensure_outward_winding(verts, faces, np.zeros(3))
    return verts, uvs, faces


def make_sphere(rx, ry, rz, nu=20, nv=14):
    u = np.linspace(0, 2 * math.pi, nu + 1)
    v = np.linspace(0.02, math.pi - 0.02, nv)
    uu, vv = np.meshgrid(u, v)
    x = rx * np.sin(vv) * np.cos(uu)
    y = ry * np.cos(vv)
    z = rz * np.sin(vv) * np.sin(uu)
    verts = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    uvs = np.stack([uu / (2 * math.pi), vv / math.pi], axis=-1).reshape(-1, 2)
    faces = build_grid_faces(nv, nu + 1, closed_u=False)
    ti = len(verts)
    verts = np.vstack([verts, [[0, ry, 0]], [[0, -ry, 0]]])
    uvs = np.vstack([uvs, [[0.5, 0.0]], [[0.5, 1.0]]])
    bi = ti + 1
    cap_f = []
    nc = nu + 1
    for j in range(nu):
        cap_f.append([ti, j + 1, j])
        cap_f.append([bi, (nv - 1) * nc + j, (nv - 1) * nc + j + 1])
    faces = np.vstack([faces, np.array(cap_f, dtype=np.uint32)])
    faces = ensure_outward_winding(verts, faces, np.zeros(3))
    return verts, uvs, faces


def merge_meshes(mesh_list):
    all_v, all_uv, all_f = [], [], []
    offset = 0
    for v, uv, f in mesh_list:
        if len(v) == 0 or len(f) == 0:
            continue
        all_v.append(v.astype(np.float64))
        all_uv.append(uv.astype(np.float64))
        all_f.append(f.astype(np.uint32) + offset)
        offset += len(v)
    if not all_v:
        return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 3), dtype=np.uint32)
    return np.vstack(all_v), np.vstack(all_uv), np.vstack(all_f)


def transform_mesh(verts, pos=(0, 0, 0), rot_xyz=(0, 0, 0), scale=(1, 1, 1)):
    v = verts.copy() * np.asarray(scale, dtype=np.float64)
    rx, ry, rz = rot_xyz
    if rx != 0:
        c, s = math.cos(rx), math.sin(rx)
        v = v @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]]).T
    if ry != 0:
        c, s = math.cos(ry), math.sin(ry)
        v = v @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T
    if rz != 0:
        c, s = math.cos(rz), math.sin(rz)
        v = v @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T
    v += np.asarray(pos, dtype=np.float64)
    return v


def project_points_to_surface(pts, surf_verts, surf_normals, offset=0.0018):
    tree = cKDTree(surf_verts)
    dists, idxs = tree.query(pts, k=4)
    w = 1.0 / np.maximum(dists, 1e-6)
    w /= w.sum(axis=1, keepdims=True)
    snapped = np.sum(surf_verts[idxs] * w[:, :, None], axis=1)
    nrm = normalize(np.sum(surf_normals[idxs] * w[:, :, None], axis=1))
    return snapped + nrm * offset, nrm


# ==============================================================================
# PROCEDURAL 2048x2048 PBR TEXTURE STUDIO (COLOR-CALIBRATED TO REF_01 & REF_02!)
# ==============================================================================
def fbm_2d(h, w, octaves=(8, 16, 32, 64), weights=(0.45, 0.28, 0.17, 0.10), seed=42):
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), dtype=np.float32)
    for freq, wt in zip(octaves, weights):
        grid = rng.random((freq, freq)).astype(np.float32)
        im = Image.fromarray((grid * 255).astype(np.uint8)).resize((w, h), Image.Resampling.BICUBIC)
        acc += (np.asarray(im, dtype=np.float32) / 255.0) * wt
    acc -= acc.min()
    acc /= max(acc.max(), 1e-6)
    return acc


def height_to_normal_map(height, strength=1.8):
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * strength
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5 * strength
    nx = -dx
    ny = dy
    nz = np.ones_like(height, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgb = np.stack([
        (nx * inv_len * 0.5 + 0.5) * 255.0,
        (ny * inv_len * 0.5 + 0.5) * 255.0,
        (nz * inv_len * 0.5 + 0.5) * 255.0,
    ], axis=-1)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def pack_metallic_roughness(rough_f, metal_f=None, ao_f=None):
    h, w = rough_f.shape
    r = np.full((h, w), 255, dtype=np.uint8) if ao_f is None else np.clip(ao_f * 255.0, 0, 255).astype(np.uint8)
    g = np.clip(rough_f * 255.0, 0, 255).astype(np.uint8)
    b = np.zeros((h, w), dtype=np.uint8) if metal_f is None else np.clip(metal_f * 255.0, 0, 255).astype(np.uint8)
    return np.stack([r, g, b], axis=-1)


def generate_penner_skin_sss_lut(size=256):
    """
    Eric Penner — Pre-Integrated Skin Shading (GPU Pro 2, 2011)
    Offline numerical ring-integral of Jorge Jimenez's 6-Gaussian RGB skin diffusion
    profile over N·L in [-1, 1] (U) and curvature 1/r in [0, 0.28 mm^-1] (V).
    Returns linear uint8 RGB array (size, size, 3) for NoColorSpace sampling.
    """
    # Jimenez / d'Eon & Irving 6-Gaussian skin diffusion variances (mm^2) & RGB weights
    variances = np.array([0.0064, 0.0484, 0.187, 0.567, 1.99, 7.41], dtype=np.float64)
    weights = np.array([
        [0.233, 0.455, 0.649],
        [0.100, 0.336, 0.344],
        [0.118, 0.198, 0.000],
        [0.113, 0.007, 0.007],
        [0.358, 0.004, 0.000],
        [0.078, 0.000, 0.000],
    ], dtype=np.float64)

    # Integration angle x in [-pi/2, pi/2] (high accuracy 513 samples)
    xs = np.linspace(-math.pi * 0.5, math.pi * 0.5, 513, dtype=np.float64)
    sin_half = np.sin(np.abs(xs) * 0.5)  # chord factor

    us = np.linspace(0.0, 1.0, size, dtype=np.float64)
    nl_vals = np.clip(us * 2.0 - 1.0, -1.0, 1.0)
    thetas = np.arccos(nl_vals)  # [pi .. 0]
    # cos(theta + x) for every (u, x) -> shape (size, 513)
    cos_tx = np.maximum(0.0, np.cos(thetas[:, None] + xs[None, :]))

    lut = np.zeros((size, size, 3), dtype=np.float64)
    # Textbook Eric Penner GPU Pro 2 curvature range: 1/r in [0.01, 1.0 mm^-1] (r = 100mm flat -> 1mm ear/lip/nose!)
    curvs = np.linspace(0.01, 1.0, size, dtype=np.float64)
    for row, curv in enumerate(curvs):
        r_mm = 1.0 / curv
        dist_mm = 2.0 * r_mm * sin_half  # chord distance on sphere of radius r_mm
        dist_sq = dist_mm * dist_mm
        # 1D normalized ring-integral Gaussians: G_1D(d, v) = exp(-d^2 / (2*v)) / sqrt(2*pi*v)
        prof = np.zeros((len(xs), 3), dtype=np.float64)
        for v_i, w_i in zip(variances, weights):
            g = np.exp(-dist_sq / (2.0 * v_i)) / math.sqrt(2.0 * math.pi * v_i)
            prof += g[:, None] * w_i[None, :]
        denom = np.maximum(np.sum(prof, axis=0), 1e-12)
        lut[row] = (cos_tx @ prof) / denom[None, :]

    return np.clip(lut * 255.0, 0.0, 255.0).astype(np.uint8)


def periodic_voronoi_2d(size, n_points, seed):
    """Generate toroidally seamless tileable Voronoi F1 and (F2 - F1) cellular fields."""
    rng = np.random.default_rng(seed)
    pts = rng.random((n_points, 2))
    tree = cKDTree(pts, boxsize=1.0)
    yy, xx = np.mgrid[0:size, 0:size]
    grid = np.stack([(xx.ravel() + 0.5) / size, (yy.ravel() + 0.5) / size], axis=-1)
    dists, _ = tree.query(grid, k=2)
    f1 = dists[:, 0].reshape(size, size).astype(np.float32)
    f2 = dists[:, 1].reshape(size, size).astype(np.float32)
    edge = np.clip((f2 - f1) * math.sqrt(n_points) * 1.45, 0.0, 1.0)
    cell = np.clip(f1 * math.sqrt(n_points) * 1.45, 0.0, 1.0)
    return cell, edge


def generate_seamless_micro_normals(size=512):
    """
    Generate 3 toroidally seamless 512x512 tangent-space micro-detail normal maps for
    Hill & Barre-Brisebois (2012) RNM + leather/boot clearcoatNormalMap:
      1. body_micro_skin_normal.png    (hexagonal skin pores + crisp micro-lines)
      2. body_micro_leather_normal.png (organic pebble-grain cowhide cellular domes)
      3. body_micro_cloth_normal.png   (crisp 45° diagonal 3x1 woven warp/weft twill)
    """
    out = {}

    # 1. Seamless Fine Hexagonal Skin Pores & Micro-Lines (biological fine pore relief)
    cell_s, edge_s = periodic_voronoi_2d(size, n_points=780, seed=701)
    cell_fine, _ = periodic_voronoi_2d(size, n_points=2600, seed=702)
    skin_creases = smoothstep(0.03, 0.28, edge_s)
    pore_pits = smoothstep(0.0, 0.28, cell_fine)
    skin_h = gaussian_filter(skin_creases * 0.52 + pore_pits * 0.48, sigma=0.95, mode="wrap")
    out["body_micro_skin_normal"] = height_to_normal_map(skin_h.astype(np.float32), strength=2.1)

    # 2. Seamless Organic Pebble-Grain Cowhide Leather (RNM + clearcoatNormalMap)
    cell_l, edge_l = periodic_voronoi_2d(size, n_points=340, seed=711)
    _, edge_l2 = periodic_voronoi_2d(size, n_points=980, seed=712)
    # Plump rounded pebble domes with deep narrow organic leather grain valleys
    pebble_dome = np.power(smoothstep(0.02, 0.52, edge_l), 0.58)
    pebble_sub = np.power(smoothstep(0.04, 0.45, edge_l2), 0.72)
    leather_h = gaussian_filter(pebble_dome * 0.78 + pebble_sub * 0.22 - cell_l * 0.14, sigma=0.85, mode="wrap")
    out["body_micro_leather_normal"] = height_to_normal_map(leather_h.astype(np.float32), strength=4.2)

    # 3. Seamless Crisp 45° Diagonal 3x1 Woven Warp/Weft Denim Twill Threads
    yy, xx = np.mgrid[0:size, 0:size]
    # Exact periodic 8-pixel twill unit cell (512 is divisible by 8 -> 100% seamless!)
    period = 8.0
    diag = ((xx + yy) % int(period)).astype(np.float32) / period
    # 3/1 twill: warp thread floats over 3 weft yarns, dips under 1
    warp_arch = np.where(diag < 0.75, np.sin((diag / 0.75) * math.pi), 0.12 * np.sin(((diag - 0.75) / 0.25) * math.pi))
    warp_cyl = 0.5 + 0.5 * np.cos((xx.astype(np.float32) / 4.0) * 2.0 * math.pi)
    weft_cyl = 0.5 + 0.5 * np.cos((yy.astype(np.float32) / 4.0) * 2.0 * math.pi)
    rng = np.random.default_rng(721)
    fiber_noise = gaussian_filter(rng.normal(0.0, 0.08, (size, size)).astype(np.float32), sigma=0.7, mode="wrap")
    cloth_h = warp_arch * (0.65 + 0.35 * warp_cyl) + (1.0 - warp_arch) * (0.30 + 0.30 * weft_cyl) + fiber_noise
    cloth_h = gaussian_filter(cloth_h, sigma=0.55, mode="wrap")
    out["body_micro_cloth_normal"] = height_to_normal_map(cloth_h.astype(np.float32), strength=3.6)

    return out


def generate_all_textures():
    """
    Pass 5 Texture Studio:
      - Offline 256x256 Eric Penner Pre-Integrated Skin BRDF LUT (Jimenez 6-Gaussian)
      - 3 seamless 512x512 RNM / clearcoat micro-detail normal maps (skin, leather, twill cloth)
      - 4K (4096x4096) denim & burgundy leather albedo + normal maps
      - 2048x2048 baked cavity AO maps (denim, leather, tank, boots)
      - Edge-wear leather roughness & scuffed combat-boot roughness
    Returns (full_textures_dict, glb_embedded_textures_dict).
    """
    t0 = time.time()
    textures = {}

    # ------------------------------------------------------------------
    # 0. PENNER PRE-INTEGRATED SKIN LUT (256x256) + 3 SEAMLESS MICRO NORMALS (512x512)
    # ------------------------------------------------------------------
    textures["body_skin_sss_lut"] = generate_penner_skin_sss_lut(256)
    textures.update(generate_seamless_micro_normals(512))

    # ------------------------------------------------------------------
    # 1. BODY SKIN (1024x1024 — exact #c48760, rough=0.48, thick=135/255 locked at Y=1.465!)
    # ------------------------------------------------------------------
    S = 1024
    sy_grid, _ = np.mgrid[0:S, 0:S]
    sv_skin = sy_grid.astype(np.float32) / S
    seam_fade = smoothstep(0.06, 0.24, sv_skin)
    n_macro = fbm_2d(S, S, (6, 14, 32), (0.55, 0.30, 0.15), seed=101)
    n_pores = fbm_2d(S, S, (128, 256), (0.55, 0.45), seed=102)
    skin_alb = np.zeros((S, S, 3), dtype=np.float32)
    mottle = (n_macro - 0.5) * 6.0 * seam_fade
    pore_mod = (n_pores - 0.5) * 2.2 * seam_fade
    warm_depth = smoothstep(0.22, 0.65, sv_skin) * 3.5
    skin_alb[:, :, 0] = SKIN_BASE_RGB[0] + mottle + pore_mod - warm_depth * 0.55
    skin_alb[:, :, 1] = SKIN_BASE_RGB[1] + mottle * 0.78 + pore_mod * 0.80 - warm_depth * 0.80
    skin_alb[:, :, 2] = SKIN_BASE_RGB[2] + mottle * 0.65 + pore_mod * 0.65 - warm_depth * 0.85
    textures["body_skin_albedo"] = np.clip(skin_alb, 0, 255).astype(np.uint8)
    skin_h = (n_pores * 0.5 + n_macro * 0.5) * seam_fade + 0.5 * (1.0 - seam_fade)
    textures["body_skin_normal"] = height_to_normal_map(skin_h.astype(np.float32), strength=0.28)
    skin_r = np.clip(0.48 + ((n_macro - 0.5) * 0.05 + (n_pores - 0.5) * 0.025) * seam_fade, 0.40, 0.56)
    textures["body_skin_roughness"] = pack_metallic_roughness(skin_r)
    skin_thick = np.clip(135.0 + (n_macro - 0.5) * 40.0 * seam_fade, 80, 215).astype(np.uint8)
    textures["body_skin_thickness"] = np.stack([skin_thick, skin_thick, skin_thick], axis=-1)

    # ------------------------------------------------------------------
    # 2. 4K (4096x4096) INDIGO TWILL DENIM + 2K BAKED CAVITY AO
    # ------------------------------------------------------------------
    D = 4096
    yy, xx = np.mgrid[0:D, 0:D]
    u = xx.astype(np.float32) / D
    v = yy.astype(np.float32) / D

    # Crisp 4K 45-degree 3x1 diagonal cotton denim twill weave
    twill_phase = (xx + yy) % 6
    twill_ridge = np.where(twill_phase < 4, 0.88, 0.14).astype(np.float32)
    twill_fine = (np.sin((xx + yy) * (2.0 * math.pi / 6.0)) * 0.5 + 0.5).astype(np.float32)
    rng = np.random.default_rng(208)
    warp_slub = gaussian_filter(rng.normal(0.0, 1.0, (1, D)).astype(np.float32), sigma=(0, 1.6))
    weft_slub = gaussian_filter(rng.normal(0.0, 1.0, (D, 1)).astype(np.float32), sigma=(1.6, 0))
    grain = fbm_2d(D, D, (16, 48, 128, 320), (0.32, 0.30, 0.22, 0.16), seed=209)
    micro_weave = fbm_2d(D, D, (256, 512), (0.55, 0.45), seed=210)

    front_dist = np.minimum(np.abs(u - 0.25), 1.0 - np.abs(u - 0.25))
    back_dist = np.minimum(np.abs(u - 0.75), 1.0 - np.abs(u - 0.75))

    thigh_v = np.exp(-((v - 0.43) / 0.21) ** 2)
    knee_v = np.exp(-((v - 0.62) / 0.085) ** 2) * 0.40
    front_fade = np.exp(-(front_dist / 0.115) ** 2) * np.clip(thigh_v + knee_v, 0.0, 1.0) * (0.82 + 0.36 * grain)
    back_fade = np.exp(-(back_dist / 0.14) ** 2) * np.exp(-((v - 0.18) / 0.095) ** 2) * 0.42

    whiskers = np.zeros_like(u)
    for w_v0, w_slope, w_amp in [(0.155, 0.16, 0.16), (0.185, 0.22, 0.20), (0.218, 0.26, 0.18), (0.252, 0.20, 0.12)]:
        line_dist = (v - (w_v0 + front_dist * w_slope)) / 0.0085
        whiskers += np.exp(-(line_dist ** 2)) * np.exp(-((front_dist - 0.065) / 0.055) ** 2) * w_amp

    knee_crease_dark = np.exp(-((v - 0.61) / 0.012) ** 2) * np.exp(-(front_dist / 0.09) ** 2) * 0.18
    knee_back_dark = np.exp(-((v - 0.625) / 0.025) ** 2) * np.exp(-(back_dist / 0.11) ** 2) * 0.24
    seam_dark = (np.exp(-(np.minimum(u, 1.0 - u) / 0.016) ** 2) + np.exp(-(np.abs(u - 0.5) / 0.020) ** 2)) * 0.36
    ankle_dark = smoothstep(0.72, 1.0, v) * 0.36
    waist_ao = (1.0 - smoothstep(0.0, 0.068, v)) * 0.30
    fly_dark = np.exp(-((u - 0.25) / 0.006) ** 2) * smoothstep(0.03, 0.06, v) * (1.0 - smoothstep(0.18, 0.23, v)) * 0.35

    fade_total = np.clip(
        front_fade * 0.72 + back_fade + whiskers + (grain - 0.5) * 0.16 + (micro_weave - 0.5) * 0.08
        - seam_dark - ankle_dark - waist_ao - fly_dark - knee_crease_dark - knee_back_dark,
        -0.48, 0.95
    )

    base_dark = np.array([17.0, 30.0, 52.0], dtype=np.float32)
    base_mid  = np.array([32.0, 54.0, 88.0], dtype=np.float32)
    base_fade = np.array([56.0, 84.0, 118.0], dtype=np.float32)

    t_mid = np.clip((fade_total + 0.42) / 0.62, 0.0, 1.0)
    t_hi = np.clip((fade_total - 0.16) / 0.76, 0.0, 1.0)
    denim_rgb = base_dark[None, None, :] * (1.0 - t_mid[:, :, None]) + base_mid[None, None, :] * t_mid[:, :, None]
    denim_rgb = denim_rgb * (1.0 - t_hi[:, :, None]) + base_fade[None, None, :] * t_hi[:, :, None]

    weft_fleck = (1.0 - twill_ridge) * (0.16 + 0.30 * np.clip(fade_total + 0.15, 0.0, 1.0))
    denim_rgb += weft_fleck[:, :, None] * np.array([34.0, 38.0, 44.0], dtype=np.float32)
    denim_rgb += (warp_slub * 4.5 + weft_slub * 3.4)[:, :, None]

    stitch_dash_v = ((yy // 16) % 2 == 0).astype(np.float32)
    fly_j_u = 0.236 + 0.014 * smoothstep(0.17, 0.215, v)
    fly_stitch = (np.abs(u - fly_j_u) < 0.0011).astype(np.float32) * ((v > 0.045) & (v < 0.215)).astype(np.float32) * stitch_dash_v
    outseam_st = ((np.abs(u - 0.005) < 0.0009) | (np.abs(u - 0.995) < 0.0009)).astype(np.float32) * stitch_dash_v * 0.45
    stitch_mask = np.clip(fly_stitch + outseam_st, 0.0, 1.0)
    ochre_thread = np.array([154.0, 116.0, 66.0], dtype=np.float32)
    denim_rgb = denim_rgb * (1.0 - stitch_mask[:, :, None] * 0.62) + ochre_thread[None, None, :] * (stitch_mask[:, :, None] * 0.62)

    textures["wardrobe_denim_albedo"] = np.clip(denim_rgb, 0, 255).astype(np.uint8)
    denim_h = twill_fine * 0.48 + grain * 0.26 + micro_weave * 0.16 + warp_slub * 0.05 + weft_slub * 0.05 + stitch_mask * 0.36 - seam_dark * 0.35 - fly_dark * 0.4
    textures["wardrobe_denim_normal"] = height_to_normal_map(denim_h.astype(np.float32), strength=3.0)

    # Baked Cavity AO for Denim (waistband/belt-loops, pockets, fly, inner thigh/crotch fold, knee creases)
    # Compute at 2048x2048 cleanly
    d_ao_4k = np.clip(
        1.0
        - waist_ao * 1.15
        - fly_dark * 1.05
        - seam_dark * 0.65
        - knee_back_dark * 0.85
        - knee_crease_dark * 0.55
        - ankle_dark * 0.45
        - np.exp(-((v - 0.27) / 0.045) ** 2) * np.exp(-((u - 0.50) / 0.08) ** 2) * 0.35,  # inner thigh/crotch cavity
        0.38, 1.0
    )
    denim_ao_2k = np.asarray(
        Image.fromarray((d_ao_4k * 255.0).astype(np.uint8)).resize((2048, 2048), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    textures["wardrobe_denim_ao"] = np.stack([denim_ao_2k, denim_ao_2k, denim_ao_2k], axis=-1)

    denim_r_4k = np.clip(0.88 - np.clip(fade_total, 0.0, 1.0) * 0.05 + (1.0 - twill_ridge) * 0.03, 0.80, 0.96)
    denim_mr_1k = pack_metallic_roughness(
        np.asarray(Image.fromarray((denim_r_4k * 255.0).astype(np.uint8)).resize((1024, 1024), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    )
    textures["wardrobe_denim_roughness"] = denim_mr_1k

    # ------------------------------------------------------------------
    # 3. 4K (4096x4096) ESPRESSO-BURGUNDY PEBBLE LEATHER + EDGE-WEAR ROUGHNESS + 2K CAVITY AO
    # ------------------------------------------------------------------
    L = 4096
    ly, lx = np.mgrid[0:L, 0:L]
    lu = lx.astype(np.float32) / L
    lv = ly.astype(np.float32) / L
    pebble_fine = fbm_2d(L, L, (320, 560, 880), (0.45, 0.35, 0.20), seed=305)
    pebble_domes = smoothstep(0.24, 0.68, np.power(np.clip(pebble_fine, 0.0, 1.0), 0.72))
    leather_macro = fbm_2d(L, L, (10, 28, 72), (0.50, 0.32, 0.18), seed=306)

    # Edge-wear / burnished polish zones: lapel fold edges (lu near 0/1), elbows/shoulders (lv ~ 0.18, 0.60), hem (lv ~ 0.95)
    edge_wear = np.clip(
        np.exp(-(np.minimum(lu, 1.0 - lu) / 0.055) ** 2) * 0.85
        + np.exp(-((lv - 0.16) / 0.09) ** 2) * 0.45
        + np.exp(-((lv - 0.62) / 0.08) ** 2) * 0.40
        + smoothstep(0.90, 0.99, lv) * 0.55,
        0.0, 1.0
    )

    l_dark = np.array([24.0, 13.0, 17.0], dtype=np.float32)
    l_mid  = np.array([48.0, 29.0, 35.0], dtype=np.float32)
    l_hi   = np.array([72.0, 45.0, 53.0], dtype=np.float32)

    t_l = np.clip(pebble_domes * 0.62 + leather_macro * 0.38 + edge_wear * 0.12, 0.0, 1.0)
    leather_rgb = l_dark[None, None, :] * (1.0 - t_l[:, :, None]) + l_mid[None, None, :] * t_l[:, :, None]
    hi_mask = smoothstep(0.60, 0.95, t_l)
    leather_rgb = leather_rgb * (1.0 - hi_mask[:, :, None] * 0.48) + l_hi[None, None, :] * (hi_mask[:, :, None] * 0.48)

    textures["wardrobe_leather_albedo"] = np.clip(leather_rgb, 0, 255).astype(np.uint8)
    textures["wardrobe_leather_normal"] = height_to_normal_map(
        (pebble_domes * 0.72 + leather_macro * 0.28).astype(np.float32), strength=2.8
    )

    # Realistic edge-wear roughness: burnished 0.28 on worn lapel/elbow/shoulder ridges vs 0.58 matte recesses!
    leather_r_4k = np.clip(
        0.58 - pebble_domes * 0.13 - edge_wear * 0.18 + (0.5 - leather_macro) * 0.06,
        0.28, 0.64
    )
    leather_mr_1k = pack_metallic_roughness(
        np.asarray(Image.fromarray((leather_r_4k * 255.0).astype(np.uint8)).resize((1024, 1024), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    )
    textures["wardrobe_leather_roughness"] = leather_mr_1k

    # Baked Cavity AO for Leather Jacket (lapel crease, collar recess, zipper track, princess seam & hem crevices)
    l_ao_4k = np.clip(
        1.0
        - (1.0 - pebble_domes) * 0.16
        - np.exp(-((lv - 0.04) / 0.03) ** 2) * 0.24               # collar/yoke fold shadow
        - np.exp(-((np.minimum(lu, 1.0 - lu) - 0.035) / 0.022) ** 2) * 0.22  # lapel/zipper crease
        - np.exp(-((np.abs(lu - 0.50)) / 0.025) ** 2) * 0.12       # back center seam
        - smoothstep(0.95, 1.0, lv) * 0.20,                        # bottom hem shadow
        0.48, 1.0
    )
    leather_ao_2k = np.asarray(
        Image.fromarray((l_ao_4k * 255.0).astype(np.uint8)).resize((2048, 2048), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    textures["wardrobe_leather_ao"] = np.stack([leather_ao_2k, leather_ao_2k, leather_ao_2k], axis=-1)

    # ------------------------------------------------------------------
    # 4. WARM OFF-WHITE IVORY RIBBED COTTON TANK TOP (2048x2048 + BAKED CAVITY AO)
    # ------------------------------------------------------------------
    T = 2048
    ty, tx = np.mgrid[0:T, 0:T]
    tu = tx.astype(np.float32) / T
    tv = ty.astype(np.float32) / T
    rib_wave = 0.5 + 0.5 * np.cos(tu * 2.0 * math.pi * 112.0)
    rib_shape = np.power(rib_wave, 0.65)
    knit_loop = 0.5 + 0.5 * np.sin(tv * 2.0 * math.pi * 240.0 + rib_wave * 1.8)
    cotton_fbm = fbm_2d(T, T, (10, 28, 84), (0.50, 0.30, 0.20), seed=401)

    front_u = np.minimum(np.abs(tu - 0.25), 1.0 - np.abs(tu - 0.25))
    side_jacket_ao = smoothstep(0.068, 0.165, front_u) * 0.20
    underbust_ao = np.exp(-((tv - 0.53) / 0.10) ** 2) * np.exp(-(front_u / 0.115) ** 2) * 0.13
    sternum_ao = np.exp(-((tv - 0.36) / 0.12) ** 2) * np.exp(-(front_u / 0.025) ** 2) * 0.06
    neck_trim = (1.0 - smoothstep(0.0, 0.032, tv)) * 0.10
    waist_tuck_ao = smoothstep(0.84, 1.0, tv) * 0.18

    tank_val = rib_shape * 0.82 + knit_loop * 0.08 + cotton_fbm * 0.10
    tank_rgb = np.zeros((T, T, 3), dtype=np.float32)
    tank_rgb[:, :, 0] = 182.0 + tank_val * 40.0
    tank_rgb[:, :, 1] = 174.0 + tank_val * 40.0
    tank_rgb[:, :, 2] = 161.0 + tank_val * 39.0
    textures["wardrobe_tank_albedo"] = np.clip(tank_rgb, 0, 255).astype(np.uint8)
    textures["wardrobe_tank_normal"] = height_to_normal_map(
        (rib_shape * 0.86 + knit_loop * 0.08 + cotton_fbm * 0.06).astype(np.float32), strength=4.2
    )
    t_r = np.clip(0.92 - rib_shape * 0.07, 0.82, 0.96)
    textures["wardrobe_tank_roughness"] = pack_metallic_roughness(
        np.asarray(Image.fromarray((t_r * 255.0).astype(np.uint8)).resize((1024, 1024), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    )
    t_ao = np.clip(1.0 - side_jacket_ao - underbust_ao - sternum_ao - neck_trim - waist_tuck_ao - (1.0 - rib_shape) * 0.08, 0.45, 1.0)
    t_ao_u8 = (t_ao * 255.0).astype(np.uint8)
    textures["wardrobe_tank_ao"] = np.stack([t_ao_u8, t_ao_u8, t_ao_u8], axis=-1)

    # ------------------------------------------------------------------
    # 5. OILED BLACK COMBAT BOOT LEATHER (2048x2048 + SCUFFED ROUGHNESS + BAKED CAVITY AO)
    # ------------------------------------------------------------------
    B = 2048
    by, bx = np.mgrid[0:B, 0:B]
    bu = bx.astype(np.float32) / B
    bv_uv = by.astype(np.float32) / B
    b_peb = fbm_2d(B, B, (180, 320, 520), (0.45, 0.35, 0.20), seed=505)
    b_domes = smoothstep(0.24, 0.66, np.power(b_peb, 0.70))
    b_crease = fbm_2d(B, B, (8, 22, 48), (0.50, 0.30, 0.20), seed=506)

    # Scuffed & burnished toe cap (bv_uv > 0.72, front bu~0.25) and heel counter (bu~0.75)
    boot_front = np.minimum(np.abs(bu - 0.25), 1.0 - np.abs(bu - 0.25))
    boot_back = np.minimum(np.abs(bu - 0.75), 1.0 - np.abs(bu - 0.75))
    toe_burnish = smoothstep(0.68, 0.94, bv_uv) * np.exp(-(boot_front / 0.18) ** 2)
    heel_burnish = smoothstep(0.66, 0.92, bv_uv) * np.exp(-(boot_back / 0.16) ** 2)
    ankle_flex = np.exp(-((bv_uv - 0.50) / 0.10) ** 2)

    boot_rgb = np.zeros((B, B, 3), dtype=np.float32)
    bv = 13.0 + b_domes * 8.0 + (b_crease - 0.5) * 4.5 + (toe_burnish + heel_burnish) * 4.0
    boot_rgb[:, :, 0] = bv
    boot_rgb[:, :, 1] = bv
    boot_rgb[:, :, 2] = bv + 1.2
    textures["wardrobe_boots_albedo"] = np.clip(boot_rgb, 9, 32).astype(np.uint8)
    textures["wardrobe_boots_normal"] = height_to_normal_map(
        (b_domes * 0.65 + b_crease * 0.35).astype(np.float32), strength=1.8
    )
    # Oiled matte-satin contrast: 0.36 burnished toe/heel vs 0.56 matte vamp/ankle creases!
    b_rough = np.clip(0.52 - b_domes * 0.08 - (toe_burnish + heel_burnish) * 0.12 + ankle_flex * 0.08 + (0.5 - b_crease) * 0.06, 0.34, 0.60)
    textures["wardrobe_boots_roughness"] = pack_metallic_roughness(
        np.asarray(Image.fromarray((b_rough * 255.0).astype(np.uint8)).resize((1024, 1024), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    )
    # Recessed lace channel (front vamp) + ankle flex crease + welt sole seam AO
    b_ao = np.clip(
        1.0
        - np.exp(-(boot_front / 0.065) ** 2) * (1.0 - smoothstep(0.68, 0.85, bv_uv)) * 0.34  # lace/eyestay recess
        - ankle_flex * 0.16
        - smoothstep(0.90, 1.0, bv_uv) * 0.32,  # sole welt seam shadow
        0.40, 1.0
    )
    b_ao_u8 = (b_ao * 255.0).astype(np.uint8)
    textures["wardrobe_boots_ao"] = np.stack([b_ao_u8, b_ao_u8, b_ao_u8], axis=-1)

    # ------------------------------------------------------------------
    # 6. RICH DARK COGNAC-CHESTNUT LEATHER BELT (512x512 — ref_01!)
    # ------------------------------------------------------------------
    C = 512
    c_grain = fbm_2d(C, C, (18, 52, 140), (0.45, 0.35, 0.20), seed=605)
    cy, _ = np.mgrid[0:C, 0:C]
    cv = cy.astype(np.float32) / C
    c_edge = ((cv < 0.09) | (cv > 0.91)).astype(np.float32) * 0.30
    belt_rgb = np.zeros((C, C, 3), dtype=np.float32)
    belt_rgb[:, :, 0] = 68.0 + (c_grain - 0.5) * 18.0 - c_edge * 24.0
    belt_rgb[:, :, 1] = 35.0 + (c_grain - 0.5) * 10.0 - c_edge * 14.0
    belt_rgb[:, :, 2] = 19.0 + (c_grain - 0.5) * 6.0 - c_edge * 8.0
    textures["wardrobe_belt_albedo"] = np.clip(belt_rgb, 10, 105).astype(np.uint8)
    textures["wardrobe_belt_normal"] = height_to_normal_map(c_grain.astype(np.float32), strength=1.4)
    textures["wardrobe_belt_roughness"] = pack_metallic_roughness(np.clip(0.52 - (c_grain - 0.5) * 0.10, 0.40, 0.64))

    # ------------------------------------------------------------------
    # 7. SLEEK DARK-SLATE SMARTPHONE LOCKSCREEN (256x512)
    # ------------------------------------------------------------------
    img_ph = Image.new("RGB", (256, 512), (8, 11, 16))
    dr = ImageDraw.Draw(img_ph)
    for y in range(512):
        t = y / 511.0
        r = int(8 + 10 * (1 - t))
        g = int(12 + 16 * (1 - abs(t - 0.35)))
        b = int(18 + 26 * (1 - t * 0.5))
        dr.line([(0, y), (255, y)], fill=(r, g, b))
    dr.rounded_rectangle([32, 72, 224, 140], radius=16, fill=(14, 24, 34), outline=(44, 112, 138), width=2)
    dr.rounded_rectangle([32, 168, 196, 214], radius=12, fill=(24, 16, 28), outline=(112, 58, 92), width=1)
    dr.rounded_rectangle([58, 232, 224, 282], radius=12, fill=(14, 28, 38), outline=(46, 118, 138), width=1)
    dr.rounded_rectangle([96, 468, 160, 476], radius=4, fill=(68, 96, 112))
    textures["wardrobe_phone_screen"] = np.asarray(img_ph, dtype=np.uint8)

    # Save full-resolution 4K/2K/512/256 textures directly to assets/textures/
    for name, arr in textures.items():
        Image.fromarray(arr).save(os.path.join(TEXTURES_DIR, f"{name}.png"), optimize=True)

    # Build lean <=1024px embedded texture subset for fast-loading self-contained leonida_body.glb
    # (leonidaRig.js upgrades hero materials seamlessly to external 4K albedo/normal + 2K AO + 512 RNM!)
    embed_keys = [
        "body_skin_albedo", "body_skin_normal", "body_skin_roughness",
        "wardrobe_denim_albedo", "wardrobe_denim_normal", "wardrobe_denim_roughness",
        "wardrobe_leather_albedo", "wardrobe_leather_normal", "wardrobe_leather_roughness",
        "wardrobe_tank_albedo", "wardrobe_tank_normal", "wardrobe_tank_roughness",
        "wardrobe_boots_albedo", "wardrobe_boots_normal", "wardrobe_boots_roughness",
        "wardrobe_belt_albedo", "wardrobe_belt_normal", "wardrobe_belt_roughness",
        "wardrobe_phone_screen",
    ]
    glb_textures = {}
    for k in embed_keys:
        arr = textures[k]
        if arr.shape[0] > 1024 or arr.shape[1] > 1024:
            im = Image.fromarray(arr).resize((1024, 1024), Image.Resampling.LANCZOS)
            glb_textures[k] = np.asarray(im, dtype=np.uint8)
        else:
            glb_textures[k] = arr

    print(f"[Textures] Synthesized & saved {len(textures)} Pass 5 PBR/LUT/AO/RNM textures in {time.time() - t0:.2f}s")
    return textures, glb_textures


# ==============================================================================
# 1. CONTINUOUS SCULPTED JEANS (ZERO KNEE KINKS, ZERO GROIN TRIANGLES!)
# ==============================================================================
def eval_pelvis_profile(y, theta):
    cx = lerp(0.012, 0.004, smoothstep(0.84, 1.045, y))
    cz = lerp(-0.010, -0.004, smoothstep(0.84, 1.045, y))

    ys = np.array([0.785, 0.835, 0.885, 0.945, 0.995, 1.045])
    rxs = np.array([0.168, 0.174, 0.175, 0.160, 0.136, 0.128])
    rzf = np.array([0.088, 0.094, 0.098, 0.098, 0.094, 0.090])
    rzb = np.array([0.112, 0.125, 0.128, 0.114, 0.096, 0.088])

    rx = float(CubicSpline(ys, rxs)(y))
    zf = float(CubicSpline(ys, rzf)(y))
    zb = float(CubicSpline(ys, rzb)(y))

    ct = np.cos(theta)
    st = np.sin(theta)
    rz = np.where(st >= 0.0, zf, zb)

    front_flat = np.exp(-((theta - math.pi * 0.5) / 0.55) ** 2) * (0.006 * smoothstep(0.85, 1.02, y))
    glute_h = math.exp(-((y - 0.865) / 0.072) ** 2)
    glute_lobe = (
        np.exp(-((theta - (1.5 * math.pi - 0.44)) / 0.36) ** 2)
        + np.exp(-((theta - (1.5 * math.pi + 0.44)) / 0.36) ** 2)
    ) * 0.013 * glute_h
    cleft_h = math.exp(-((y - 0.855) / 0.068) ** 2)
    glute_cleft = np.exp(-((theta - 1.5 * math.pi) / 0.16) ** 2) * 0.012 * cleft_h

    tilt_y = 0.011 * ct * (1.0 - smoothstep(0.95, 1.045, y) * 0.38)
    fold = 0.0012 * np.sin(y * 92.0 + ct * 3.0) * smoothstep(0.80, 0.90, y) * (1.0 - smoothstep(0.94, 1.02, y))

    x = cx + (rx + fold) * ct
    z = cz + (rz - front_flat + glute_lobe - glute_cleft + fold) * st
    yy = np.full_like(x, y) + tilt_y
    return x, yy, z


def build_leg_splines(side):
    ys = np.array([0.155, 0.205, 0.275, 0.345, 0.420, 0.470, 0.545, 0.630, 0.715, 0.785])
    if side > 0:
        cxs = np.array([0.090, 0.090, 0.088, 0.086, 0.085, 0.085, 0.086, 0.088, 0.090, 0.090])
        czs = np.array([-0.015, -0.015, -0.014, -0.013, -0.002, 0.004, 0.005, 0.004, -0.001, -0.006])
    else:
        cxs = np.array([-0.140, -0.138, -0.133, -0.128, -0.121, -0.115, -0.105, -0.094, -0.083, -0.076])
        czs = np.array([0.024, 0.022, 0.018, 0.016, 0.022, 0.028, 0.024, 0.016, 0.007, -0.002])

    rxs = np.array([0.036, 0.041, 0.049, 0.056, 0.054, 0.056, 0.065, 0.075, 0.082, 0.086])
    rzs = np.array([0.040, 0.045, 0.053, 0.062, 0.057, 0.059, 0.068, 0.079, 0.088, 0.094])

    return (
        CubicSpline(ys, cxs),
        CubicSpline(ys, czs),
        CubicSpline(ys, rxs),
        CubicSpline(ys, rzs),
    )


def eval_leg_ring(y, thetas, splines, side):
    sp_cx, sp_cz, sp_rx, sp_rz = splines
    cx, cz = float(sp_cx(y)), float(sp_cz(y))
    rx, rz = float(sp_rx(y)), float(sp_rz(y))

    ct, st = np.cos(thetas), np.sin(thetas)

    knee_band = math.exp(-((y - 0.472) / 0.042) ** 2)
    patella = np.exp(-((st - 1.0) / 0.45) ** 2) * 0.0055 * knee_band
    popliteal = np.exp(-((st + 1.0) / 0.42) ** 2) * 0.0045 * knee_band

    calf_band = math.exp(-((y - 0.345) / 0.065) ** 2)
    gastroc = np.exp(-((st + 1.0) / 0.55) ** 2) * 0.0075 * calf_band
    calf_lat = np.exp(-((ct - side) / 0.55) ** 2) * 0.003 * calf_band

    back_mask = smoothstep(-0.2, -0.85, st)
    knee_folds = math.sin((y - 0.46) * 140.0) * 0.0018 * math.exp(-((y - 0.465) / 0.05) ** 2) * back_mask
    ankle_folds = math.sin((y - 0.22) * 165.0) * 0.0015 * math.exp(-((y - 0.225) / 0.035) ** 2)

    quad_band = math.exp(-((y - 0.64) / 0.095) ** 2)
    quad = np.exp(-((st - 0.92) / 0.55) ** 2) * 0.0045 * quad_band

    x = cx + (rx + calf_lat + ankle_folds) * ct
    z = cz + (rz + patella - popliteal + gastroc + quad + knee_folds + ankle_folds) * st
    return np.stack([x, np.full_like(x, y), z], axis=-1)


def build_continuous_jeans():
    N_TRUNK = 64
    K_BRIDGE = 6
    N_LEG = 32 + K_BRIDGE  # 38

    trunk_ys = np.linspace(1.045, 0.818, 18)
    trunk_thetas = np.linspace(0.0, 2.0 * math.pi, N_TRUNK, endpoint=False)

    verts, uvs, faces, lock_weights = [], [], [], []

    for r, y in enumerate(trunk_ys):
        x, yy, z = eval_pelvis_profile(y, trunk_thetas)
        bottom_t = smoothstep(0.89, 0.818, y)
        front_dip = np.exp(-((trunk_thetas - 0.5 * math.pi) / 0.28) ** 2) * 0.014 * bottom_t
        back_dip = np.exp(-((trunk_thetas - 1.5 * math.pi) / 0.28) ** 2) * 0.016 * bottom_t
        yy = yy - front_dip - back_dip

        v_coord = (1.045 - y) / (1.045 - 0.155)
        for c in range(N_TRUNK):
            verts.append([x[c], yy[c], z[c]])
            uvs.append([c / N_TRUNK, v_coord])
            lock_weights.append(0.0 if r <= 1 else 1.0)

    for r in range(len(trunk_ys) - 1):
        r0, r1 = r * N_TRUNK, (r + 1) * N_TRUNK
        for c in range(N_TRUNK):
            cn = (c + 1) % N_TRUNK
            faces.append([r0 + c, r0 + cn, r1 + cn])
            faces.append([r0 + c, r1 + cn, r1 + c])

    last_ring_off = (len(trunk_ys) - 1) * N_TRUNK
    p_front = np.array(verts[last_ring_off + 16])
    p_back = np.array(verts[last_ring_off + 48])

    bridge_ids = []
    for k in range(1, K_BRIDGE):
        t = k / K_BRIDGE
        bx = lerp(p_front[0], p_back[0], t) + 0.005 * math.sin(math.pi * t)
        bz = lerp(p_front[2], p_back[2], t)
        by = lerp(p_front[1], p_back[1], t) - 0.022 * math.sin(math.pi * t)
        bridge_ids.append(len(verts))
        verts.append([bx, by, bz])
        uvs.append([0.5, (1.045 - by) / (1.045 - 0.155)])
        lock_weights.append(1.0)

    left_start_loop = [last_ring_off + (48 + i) % N_TRUNK for i in range(33)] + bridge_ids
    right_start_loop = [last_ring_off + (16 + i) % N_TRUNK for i in range(33)] + list(reversed(bridge_ids))

    leg_ys = np.concatenate([
        np.linspace(0.790, 0.720, 6),
        np.linspace(0.700, 0.520, 11),
        np.linspace(0.505, 0.435, 8),
        np.linspace(0.415, 0.250, 11),
        np.linspace(0.232, 0.155, 6),
    ])

    for side, start_loop in [(+1, left_start_loop), (-1, right_start_loop)]:
        splines = build_leg_splines(side)
        start_pts = np.array([verts[idx] for idx in start_loop])
        c0_x, c0_z = float(splines[0](0.785)), float(splines[1](0.785))
        start_angles = np.unwrap(np.arctan2(start_pts[:, 2] - c0_z, start_pts[:, 0] - c0_x))
        dir_sign = 1.0 if (start_angles[-1] - start_angles[0]) >= 0 else -1.0
        uniform_angles = start_angles[0] + dir_sign * np.linspace(0.0, 2.0 * math.pi, N_LEG, endpoint=False)

        prev_loop = start_loop
        for ri, y in enumerate(leg_ys):
            blend = smoothstep(0.0, 5.0, float(ri))
            ring_angles = lerp(start_angles, uniform_angles, blend)
            ideal_pts = eval_leg_ring(y, ring_angles, splines, side)
            if ri < 4:
                sb = smoothstep(0.0, 4.0, float(ri + 1))
                blended = start_pts.copy()
                blended[:, 1] = y
                ideal_pts = lerp(blended, ideal_pts, sb)

            v_coord = (1.045 - y) / (1.045 - 0.155)
            curr_loop = []
            for j in range(N_LEG):
                a_wrap = (ring_angles[j] % (2.0 * math.pi)) / (2.0 * math.pi)
                curr_loop.append(len(verts))
                verts.append(ideal_pts[j].tolist())
                uvs.append([a_wrap, v_coord])
                lock_weights.append(0.0 if ri >= len(leg_ys) - 2 else 1.0)

            for j in range(N_LEG):
                jn = (j + 1) % N_LEG
                a, b, d, e = prev_loop[j], prev_loop[jn], curr_loop[j], curr_loop[jn]
                faces.append([a, b, e])
                faces.append([a, e, d])
            prev_loop = curr_loop

    verts = np.array(verts, dtype=np.float64)
    uvs = np.array(uvs, dtype=np.float64)
    faces = np.array(faces, dtype=np.uint32)
    lock_weights = np.array(lock_weights, dtype=np.float64)

    y_all = verts[:, 1]
    smooth_mask = np.clip(
        lock_weights * (
            0.55
            + 0.45 * np.exp(-((y_all - 0.80) / 0.09) ** 2)
            + 0.35 * np.exp(-((y_all - 0.47) / 0.06) ** 2)
        ), 0.0, 1.0
    )
    verts = taubin_smooth(verts, faces, iterations=6, lam=0.45, mu=-0.46, weights=smooth_mask)

    nrms = compute_vertex_normals(verts, faces)
    front_test = (verts[:, 1] > 0.90) & (verts[:, 1] < 1.00) & (verts[:, 2] > 0.07)
    if np.mean(nrms[front_test, 2]) < 0:
        faces = faces[:, [0, 2, 1]].copy()
        nrms = compute_vertex_normals(verts, faces)

    detail_meshes = []
    hw_meshes = []

    # Structured denim waistband collar
    wb_ys = np.array([1.014, 1.018, 1.032, 1.046, 1.050])
    wb_offs = np.array([0.000, 0.0038, 0.0042, 0.0038, -0.002])
    wb_thetas = np.linspace(0, 2 * math.pi, 65)
    wb_v, wb_uv = [], []
    for ri, (wy, off) in enumerate(zip(wb_ys, wb_offs)):
        px, py, pz = eval_pelvis_profile(min(wy, 1.045), wb_thetas)
        cx_p, cz_p = np.mean(px[:-1]), np.mean(pz[:-1])
        rad = normalize(np.stack([px - cx_p, np.zeros_like(px), pz - cz_p], axis=-1))
        for j in range(len(wb_thetas)):
            wb_v.append([px[j] + rad[j, 0] * off, wy + (py[j] - min(wy, 1.045)), pz[j] + rad[j, 2] * off])
            wb_uv.append([j / 64.0, 0.004 + ri * 0.008])
    wb_v, wb_uv = np.array(wb_v), np.array(wb_uv)
    wb_f = ensure_outward_winding(wb_v, build_grid_faces(len(wb_ys), 65, closed_u=False, flip=True), np.array([0.005, 1.032, -0.005]))
    detail_meshes.append((wb_v, wb_uv, wb_f))

    # 5 Tailored vertical denim belt loops snug over the leather belt (aligned straight vertically!)
    loop_angles = [math.pi * 0.28, math.pi * 0.72, math.pi * 1.15, math.pi * 1.50, math.pi * 1.85]
    for ang in loop_angles:
        lp_pts = []
        for t in np.linspace(0.0, 1.0, 9):
            ly = lerp(1.012, 1.049, t)
            px, py, pz = eval_pelvis_profile(min(ly, 1.045), np.array([ang]))
            # Snug over belt outer surface (belt outer ~0.0096)
            bulge = 0.0042 + 0.0072 * math.sin(math.pi * t) ** 0.55
            lp_pts.append([px[0] + math.cos(ang) * bulge, ly + (py[0] - min(ly, 1.045)), pz[0] + math.sin(ang) * bulge])
        lv, luv, lf = make_tube_along_curve(
            lp_pts, 0.0036, n_seg=8,
            radius_fn=lambda tf, aa, r: (r * 0.60, r * 1.55)
        )
        detail_meshes.append((lv, luv * 0.05 + 0.02, lf))

    # Front fly J-seam ridge (subtle realistic overlap)
    fly_pts = []
    for t in np.linspace(0.0, 1.0, 12):
        fy = lerp(1.016, 0.875, t)
        ang = math.pi * 0.5 - 0.07 - 0.055 * smoothstep(0.68, 1.0, t)
        px, py, pz = eval_pelvis_profile(fy, np.array([ang]))
        fly_pts.append([px[0], py[0], pz[0]])
    fly_pts, _ = project_points_to_surface(np.array(fly_pts), verts, nrms, offset=0.0018)
    fv, fuv, ff = make_tube_along_curve(fly_pts, 0.0024, n_seg=8)
    detail_meshes.append((fv, fuv * 0.06 + 0.18, ff))

    # Authentic curved 5-pocket front scoop openings (starting well away from center fly!) + brass rivets
    for sgn in (+1, -1):
        p_pts = []
        for t in np.linspace(0, 1, 12):
            # Starts near upper front hip (0.48 rad from center) curving smoothly to side outseam (1.32 rad)!
            th = 0.5 * math.pi - sgn * lerp(0.46, 1.32, t)
            py_t = lerp(1.010, 0.942, math.sin(t * math.pi * 0.5) ** 1.3)
            px, py, pz = eval_pelvis_profile(py_t, np.array([th]))
            p_pts.append([px[0], py[0], pz[0]])
        p_pts, _ = project_points_to_surface(np.array(p_pts), verts, nrms, offset=0.0020)
        wv, wuv, wf = make_tube_along_curve(p_pts, 0.0022, n_seg=8)
        detail_meshes.append((wv, wuv * 0.05 + 0.14, wf))
        # Subtle brass rivets at pocket ends
        for r_pt in [p_pts[0], p_pts[-1]]:
            rv, ruv, rf = make_sphere(0.0026, 0.0026, 0.0016, 10, 8)
            hw_meshes.append((transform_mesh(rv, pos=r_pt), ruv, rf))

    # Twin sculpted pentagonal back patch pockets projected onto glutes
    for sgn in (+1, -1):
        pu_n, pv_n = 11, 11
        pk_verts, pk_uvs = [], []
        for iv in range(pv_n):
            vf = iv / (pv_n - 1)
            for iu in range(pu_n):
                uf = iu / (pu_n - 1)
                y_bot = 0.848 - 0.018 * (1.0 - abs(uf - 0.5) * 2.0)
                y_top = 0.962 + 0.005 * (uf - 0.5) * sgn
                py_t = lerp(y_top, y_bot, vf)
                th = 1.5 * math.pi + sgn * (0.14 + uf * 0.50)
                px, py, pz = eval_pelvis_profile(py_t, np.array([th]))
                pk_verts.append([px[0], py[0], pz[0]])
                pk_uvs.append([0.66 + uf * 0.16, 0.08 + vf * 0.15])
        snapped, snrm = project_points_to_surface(np.array(pk_verts), verts, nrms, offset=0.0024)
        for iv in range(pv_n):
            for iu in range(pu_n):
                if iv == 0 or iv == pv_n - 1 or iu == 0 or iu == pu_n - 1:
                    idx = iv * pu_n + iu
                    snapped[idx] -= snrm[idx] * 0.0020
        pk_f = build_grid_faces(pv_n, pu_n, closed_u=False, flip=(sgn < 0))
        if np.mean(compute_vertex_normals(snapped, pk_f)[:, 2]) > 0:
            pk_f = pk_f[:, [0, 2, 1]]
        detail_meshes.append((snapped, np.array(pk_uvs), pk_f))

    # Eliminate UV wrap-around stripe along u=0/u=1 seam while keeping exact geometry!
    verts_clean, uvs_clean, faces_clean, _ = split_uv_wrap_seams(verts, uvs, faces)
    jeans_v, jeans_uv, jeans_f = merge_meshes([(verts_clean, uvs_clean, faces_clean)] + detail_meshes)
    hw_v, hw_uv, hw_f = merge_meshes(hw_meshes)
    return (jeans_v, jeans_uv, jeans_f), (hw_v, hw_uv, hw_f), (verts, nrms)


# ==============================================================================
# 2. COGNAC BROWN LEATHER BELT & SLEEK ANTIQUE BRASS BUCKLE (ref_01!)
# ==============================================================================
def build_belt():
    n_u = 72
    thetas = np.linspace(0.0, 2.0 * math.pi, n_u + 1)
    y_base = 1.030
    prof = [
        (-0.0145, 0.0038),
        (-0.0150, 0.0078),
        (-0.0120, 0.0092),
        (0.0000,  0.0096),
        (0.0120,  0.0092),
        (0.0150,  0.0078),
        (0.0145,  0.0038),
    ]
    b_verts, b_uvs = [], []
    for ri, (dy, dr) in enumerate(prof):
        px, py, pz = eval_pelvis_profile(min(y_base + dy, 1.045), thetas)
        cx_p, cz_p = np.mean(px[:-1]), np.mean(pz[:-1])
        rad = normalize(np.stack([px - cx_p, np.zeros_like(px), pz - cz_p], axis=-1))
        for j in range(n_u + 1):
            b_verts.append([px[j] + rad[j, 0] * dr, y_base + dy + (py[j] - min(y_base + dy, 1.045)), pz[j] + rad[j, 2] * dr])
            b_uvs.append([(j / n_u) * 4.0, ri / (len(prof) - 1)])
    b_verts, b_uvs = np.array(b_verts), np.array(b_uvs)
    b_faces = ensure_outward_winding(b_verts, build_grid_faces(len(prof), n_u + 1, closed_u=False, flip=True), np.array([0.004, y_base, -0.004]))

    # Sleek low-profile antique-brass buckle centered cleanly on front (less boxy, matching ref_01!)
    px0, py0, pz0 = eval_pelvis_profile(y_base, np.array([math.pi * 0.5]))
    bx, by, bz = px0[0], py0[0], pz0[0] + 0.0102
    bk_parts = []
    bw, bh, bt = 0.036, 0.031, 0.0036
    for pos, sz in [
        ((bx, by + bh * 0.5, bz), (bw, bt, bt)),
        ((bx, by - bh * 0.5, bz), (bw, bt, bt)),
        ((bx - bw * 0.5, by, bz), (bt, bh + bt, bt)),
        ((bx + bw * 0.5, by, bz), (bt, bh + bt, bt)),
        ((bx - bw * 0.16, by, bz - 0.0007), (bt * 0.68, bh, bt * 0.68)),
        ((bx + bw * 0.08, by, bz + 0.0010), (bw * 0.42, bt * 0.50, bt * 0.50)),
    ]:
        v, uv, f = make_box(sz[0], sz[1], sz[2], bevel=0.0010)
        bk_parts.append((transform_mesh(v, pos=pos), uv, f))

    kv, kuv, kf = make_box(0.009, 0.032, 0.011, bevel=0.0018)
    kv = transform_mesh(kv, pos=(bx + 0.029, by, bz - 0.0022), rot_xyz=(0, -0.22, 0))
    return merge_meshes([(b_verts, b_uvs, b_faces), (kv, kuv, kf)]), merge_meshes(bk_parts)


# ==============================================================================
# 3. RIBBED TANK TOP & ANATOMICAL NECK / CLAVICLES / 2-TIER GOLD NECKLACE
# ==============================================================================
def eval_torso_profile(y, theta):
    ys = np.array([1.015, 1.075, 1.135, 1.195, 1.242, 1.295, 1.345, 1.390])
    rxs = np.array([0.123, 0.116, 0.118, 0.132, 0.146, 0.152, 0.160, 0.152])
    rzf = np.array([0.087, 0.085, 0.090, 0.112, 0.125, 0.102, 0.078, 0.056])
    rzb = np.array([0.084, 0.082, 0.087, 0.098, 0.106, 0.108, 0.102, 0.082])
    czs = np.array([-0.004, -0.005, -0.007, -0.010, -0.012, -0.012, -0.010, -0.008])
    cxs = np.array([0.004, 0.003, 0.002, 0.001, 0.000, 0.000, 0.000, 0.000])

    rx = float(CubicSpline(ys, rxs)(y))
    zf = float(CubicSpline(ys, rzf)(y))
    zb = float(CubicSpline(ys, rzb)(y))
    cz = float(CubicSpline(ys, czs)(y))
    cx = float(CubicSpline(ys, cxs)(y))

    ct, st = np.cos(theta), np.sin(theta)
    rz = np.where(st >= 0.0, zf, zb)

    bust_h = math.exp(-((y - 1.232) / 0.056) ** 2)
    bust_mounds = (
        np.exp(-((theta - (0.5 * math.pi - 0.42)) / 0.34) ** 2)
        + np.exp(-((theta - (0.5 * math.pi + 0.42)) / 0.34) ** 2)
    ) * 0.018 * bust_h
    sternum_dip = np.exp(-((theta - 0.5 * math.pi) / 0.16) ** 2) * 0.009 * bust_h
    spine_dip = np.exp(-((theta - 1.5 * math.pi) / 0.18) ** 2) * 0.006 * smoothstep(1.06, 1.32, y)

    x = cx + rx * ct
    z = cz + (rz + bust_mounds - sternum_dip - spine_dip) * st
    return x, z


def build_tank_top():
    n_u, n_v = 64, 38
    thetas = np.linspace(0.0, 2.0 * math.pi, n_u + 1)
    front_scoop = np.exp(-((thetas - 0.5 * math.pi) / 0.50) ** 2)
    back_scoop = np.exp(-((thetas - 1.5 * math.pi) / 0.58) ** 2)
    y_top_curve = 1.385 - 0.073 * front_scoop - 0.044 * back_scoop
    y_bot = 1.016

    verts, uvs = [], []
    for iv in range(n_v):
        if iv == n_v - 1:
            t_y, rad_off = 0.992, -0.0030
        elif iv == n_v - 2:
            t_y, rad_off = 1.000, 0.0012
        else:
            t_y, rad_off = iv / (n_v - 3), 0.0018

        for j in range(n_u + 1):
            y = lerp(y_bot, y_top_curve[j], t_y)
            x, z = eval_torso_profile(min(y, 1.388), np.array([thetas[j]]))
            verts.append([x[0] + math.cos(thetas[j]) * rad_off, y, z[0] + math.sin(thetas[j]) * rad_off])
            uvs.append([j / n_u, 1.0 - t_y])

    verts, uvs = np.array(verts), np.array(uvs)
    faces = ensure_outward_winding(verts, build_grid_faces(n_v, n_u + 1, closed_u=False, flip=True), np.array([0.0, 1.20, -0.008]))
    return verts, uvs, faces


def build_neck_chest_and_necklace():
    n_u = 64
    thetas = np.linspace(0.0, 2.0 * math.pi, n_u + 1)
    ys = np.concatenate([
        np.linspace(1.275, 1.375, 14, endpoint=False),
        np.linspace(1.375, 1.418, 10, endpoint=False),
        np.linspace(1.418, NECK_SEAM_Y, 12),
    ])
    n_v = len(ys)

    verts, uvs = [], []
    ct, st = np.cos(thetas), np.sin(thetas)

    for iv, y in enumerate(ys):
        if y <= 1.375:
            tx, tz = eval_torso_profile(y, thetas)
            under_t = 1.0 - smoothstep(1.295, 1.355, y)
            x = tx * (1.0 - 0.018 * under_t)
            z = tz * (1.0 - 0.018 * under_t)
        else:
            s = (y - 1.375) / (NECK_SEAM_Y - 1.375)
            e = smoothstep(0.0, 0.78, s)
            bx, bz = eval_torso_profile(1.375, thetas)
            nx_ring = NECK_SEAM_CENTER[0] + NECK_SEAM_RX * ct
            nz_ring = NECK_SEAM_CENTER[2] + NECK_SEAM_RZ * st
            # Subtle lateral trapezius tucked cleanly under leather jacket shoulder yoke (zero shoulder poke-through!)
            trap_flare = math.exp(-((y - 1.392) / 0.018) ** 2) * (ct ** 2) * 0.008
            x = lerp(bx * 0.94, nx_ring, e) + np.sign(ct) * trap_flare * (1.0 - smoothstep(0.60, 0.92, s))
            z = lerp(bz * 0.95, nz_ring, e)

        seam_guard = 1.0 - smoothstep(1.448, NECK_SEAM_Y, y)
        notch = math.exp(-((y - 1.386) / 0.014) ** 2) * np.exp(-((thetas - 0.5 * math.pi) / 0.16) ** 2) * 0.0075 * seam_guard
        clav_y_target = 1.386 + 0.010 * (1.0 - np.exp(-((thetas - 0.5 * math.pi) / 0.42) ** 2))
        clav_lat = (
            np.exp(-((thetas - (0.5 * math.pi - 0.50)) / 0.34) ** 2)
            + np.exp(-((thetas - (0.5 * math.pi + 0.50)) / 0.34) ** 2)
        )
        clav_ridge = np.exp(-((y - clav_y_target) / 0.0085) ** 2) * clav_lat * 0.0062 * seam_guard
        clav_hollow = np.exp(-((y - (clav_y_target + 0.014)) / 0.010) ** 2) * clav_lat * 0.0038 * seam_guard

        if 1.382 <= y <= 1.460:
            t_scm = (y - 1.382) / (1.460 - 1.382)
            ang_l = 0.5 * math.pi - lerp(0.16, 1.05, t_scm)
            ang_r = 0.5 * math.pi + lerp(0.16, 1.05, t_scm)
            scm = (
                np.exp(-((thetas - ang_l) / 0.15) ** 2)
                + np.exp(-((thetas - ang_r) / 0.15) ** 2)
            ) * 0.0032 * math.sin(math.pi * t_scm) * seam_guard
        else:
            scm = 0.0

        disp = clav_ridge - clav_hollow - notch + scm
        x = x + ct * disp * 0.55
        z = z + st * disp

        if iv == n_v - 1:
            x = NECK_SEAM_CENTER[0] + NECK_SEAM_RX * ct
            z = NECK_SEAM_CENTER[2] + NECK_SEAM_RZ * st

        v_uv = (NECK_SEAM_Y - y) / (NECK_SEAM_Y - 1.275)
        for j in range(n_u + 1):
            verts.append([x[j], y, z[j]])
            uvs.append([j / n_u, v_uv])

    verts, uvs = np.array(verts), np.array(uvs)
    faces = ensure_outward_winding(verts, build_grid_faces(n_v, n_u + 1, closed_u=False, flip=True), np.array([0.0, 1.38, -0.006]))

    w = np.ones(len(verts))
    w[(n_v - 2) * (n_u + 1):] = 0.0
    w[: (n_u + 1)] = 0.0
    verts = taubin_smooth(verts, faces, iterations=2, lam=0.30, mu=-0.31, weights=w)

    top_start = (n_v - 1) * (n_u + 1)
    for j in range(n_u + 1):
        verts[top_start + j, 0] = NECK_SEAM_CENTER[0] + NECK_SEAM_RX * math.cos(thetas[j])
        verts[top_start + j, 1] = NECK_SEAM_Y
        verts[top_start + j, 2] = NECK_SEAM_CENTER[2] + NECK_SEAM_RZ * math.sin(thetas[j])

    skin_nrms = compute_vertex_normals(verts, faces)

    # Crisp 2-tier 18k gold layered chain necklace (surface-projected + 2.0mm, tucked cleanly inside collar at back!)
    chain_parts = []
    for y_dip, y_back, rad, lfreq in [
        (1.356, 1.390, 0.00148, 76.0),
        (1.334, 1.388, 0.00162, 90.0),
    ]:
        n_c = 96
        c_pts = []
        for k in range(n_c + 1):
            ang = 2.0 * math.pi * (k / n_c)
            front_w = 0.5 * (1.0 + math.sin(ang))
            cy = lerp(y_back, y_dip, front_w ** 1.45)
            rx_c = lerp(0.051, 0.088, front_w)
            rz_c = lerp(0.052, 0.092, front_w)
            c_pts.append([rx_c * math.cos(ang), cy, -0.006 + rz_c * math.sin(ang)])
        snapped, _ = project_points_to_surface(np.array(c_pts), verts, skin_nrms, offset=0.0020)
        for _ in range(4):
            prev_p = np.roll(snapped[:-1], 1, axis=0)
            next_p = np.roll(snapped[:-1], -1, axis=0)
            snapped[:-1] = 0.5 * snapped[:-1] + 0.25 * (prev_p + next_p)
            snapped[-1] = snapped[0]
        snapped, _ = project_points_to_surface(snapped, verts, skin_nrms, offset=0.0020)

        cv, cuv, cf = make_tube_along_curve(
            snapped, rad, n_seg=8, cap_start=False, cap_end=False, closed_loop=True,
            radius_fn=lambda tf, aa, r, lf=lfreq: (
                r * (1.0 + 0.24 * math.sin(tf * lf * 2.0 * math.pi)),
                r * (1.0 + 0.24 * math.cos(tf * lf * 2.0 * math.pi)),
            )
        )
        chain_parts.append((cv, cuv, cf))

    return (verts, uvs, faces), merge_meshes(chain_parts)


# ==============================================================================
# 4. TAILORED CROPPED LEATHER BIKER JACKET (CLOSED YOKE, SEAMLESS SLEEVES!)
# ==============================================================================
def build_arm_splines(side):
    """Smooth feminine C2 arm splines anchored sleekly inside jacket shoulder (matching ref_01!)."""
    if side > 0:
        # LEFT ARM (+X): bent cleanly outward, hand resting on left hip!
        ts = np.array([0.00, 0.22, 0.48, 0.70, 0.86, 1.00])
        pts = np.array([
            [0.138, 1.350, -0.010],  # sleeker shoulder anchor
            [0.218, 1.258, -0.024],  # mid upper arm
            [0.302, 1.142, -0.040],  # bent elbow apex
            [0.260, 1.084, -0.014],  # pushed-up jacket cuff
            [0.232, 1.052,  0.004],  # bare forearm above watch
            [0.208, 1.032,  0.020],  # wrist joint at hip
        ])
        r_skin = np.array([0.041, 0.038, 0.034, 0.029, 0.0245, 0.0225])
        sleeve_end_t = 0.71
    else:
        # RIGHT ARM (-X): relaxed down/slightly forward holding smartphone!
        ts = np.array([0.00, 0.25, 0.50, 0.71, 0.86, 1.00])
        pts = np.array([
            [-0.138, 1.350, -0.008],  # sleeker shoulder anchor
            [-0.193, 1.236, -0.018],  # mid upper arm
            [-0.221, 1.110, -0.022],  # gentle natural elbow bend
            [-0.238, 0.992, -0.002],  # pushed-up jacket cuff
            [-0.246, 0.935,  0.012],  # bare lower forearm
            [-0.250, 0.888,  0.024],  # right wrist
        ])
        r_skin = np.array([0.041, 0.038, 0.034, 0.029, 0.0245, 0.0225])
        sleeve_end_t = 0.72

    return (
        (CubicSpline(ts, pts[:, 0]), CubicSpline(ts, pts[:, 1]), CubicSpline(ts, pts[:, 2])),
        CubicSpline(ts, r_skin),
        sleeve_end_t,
    )


def build_biker_jacket():
    """
    Tailored cropped dark espresso-burgundy leather biker jacket (Iter 2):
      - CLOSED shoulder yoke sweeping smoothly up over trapezius right to the neck base
        (Y=1.046 cropped right to belt top -> Y=1.414 seamless neck collar base — ZERO shoulder gap!)
      - Crisp folded wide asymmetric biker lapels + structured moto stand collar
      - Seamless shoulder-integrated pushed-up sleeves with ZERO cuff-skin clipping!
      - Refined gunmetal/pewter zippers, lapel & collar snaps, epaulettes, hem buckles.
    """
    leather_parts = []
    metal_parts = []

    # ------------------------------------------------------------------
    # A. CLOSED-SHOULDER OPEN-FRONT JACKET TORSO & YOKE SHELL
    # ------------------------------------------------------------------
    # Rows 0..28: waist hem (Y=1.046, sitting cleanly right at top of belt!) -> shoulder crest (Y=1.388)
    # Rows 29..37: continuous shoulder yoke closing smoothly INWARD over trapezius -> neck collar base (Y=1.416)!
    n_body = 29
    n_yoke = 10
    n_v = n_body + n_yoke
    n_u = 68

    outer_grid = np.zeros((n_v, n_u, 3), dtype=np.float64)
    inner_grid = np.zeros((n_v, n_u, 3), dtype=np.float64)
    uv_grid = np.zeros((n_v, n_u, 2), dtype=np.float64)

    body_ys = np.linspace(1.046, 1.386, n_body)

    for iv in range(n_v):
        if iv < n_body:
            y = body_ys[iv]
            vf = iv / (n_body - 1)
            open_ang = 0.42 + 0.15 * smoothstep(0.15, 0.82, vf)
            th_start = 0.5 * math.pi + open_ang
            th_end = 2.5 * math.pi - open_ang
            thetas = np.linspace(th_start, th_end, n_u)
            ct, st = np.cos(thetas), np.sin(thetas)

            tx, tz = eval_torso_profile(min(y, 1.386), thetas)
            # Sleeker, softer feminine shoulder taper (matching ref_01!)
            sh_boost = smoothstep(0.70, 1.0, vf) * (ct ** 2) * 0.011
            hem_cinch = (1.0 - smoothstep(0.0, 0.14, vf)) * 0.004
            drape = 0.0014 * np.sin(vf * 20.0 + thetas * 2.0) * smoothstep(0.10, 0.35, vf) * (1.0 - smoothstep(0.75, 0.95, vf))
            clearance = 0.0105 + 0.0025 * smoothstep(0.25, 0.70, vf) + sh_boost - hem_cinch + drape
            thickness = 0.0048

            ox = tx + ct * (clearance + thickness)
            oz = tz + st * (clearance + thickness)
            ix = tx + ct * clearance
            iz = tz + st * clearance
            oy = np.full(n_u, y)
            iy = oy.copy()
            v_uv = 1.0 - vf * 0.85
        else:
            # SEAMLESS SHOULDER YOKE hugging neck SIDES & BACK with clean wide-open front V (ref_02!)
            yt = (iv - n_body + 1) / n_yoke  # 0.1 -> 1.0
            e = smoothstep(0.0, 1.0, yt)
            # Sweep front opening cleanly OUTWARD to neck sides (0.57 -> 1.08 rad) so ZERO leather flaps overhang front clavicles!
            open_ang = lerp(0.57, 1.08, e ** 0.90)
            th_start = 0.5 * math.pi + open_ang
            th_end = 2.5 * math.pi - open_ang
            thetas = np.linspace(th_start, th_end, n_u)
            ct, st = np.cos(thetas), np.sin(thetas)

            tx0, tz0 = eval_torso_profile(1.386, thetas)
            c0 = 0.0130 + (ct ** 2) * 0.011
            bx_o, bz_o = tx0 + ct * (c0 + 0.0048), tz0 + st * (c0 + 0.0048)
            bx_i, bz_i = tx0 + ct * c0, tz0 + st * c0

            # Snug neck-base ring along sides & back (x = +-0.055 at sides, z = -0.065 behind nape)
            nx_o = 0.058 * ct
            nz_o = -0.007 + 0.059 * st
            nx_i = 0.053 * ct
            nz_i = -0.007 + 0.054 * st

            ox = lerp(bx_o, nx_o, e ** 0.88)
            oz = lerp(bz_o, nz_o, e ** 0.88)
            ix = lerp(bx_i, nx_i, e ** 0.88)
            iz = lerp(bz_i, nz_i, e ** 0.88)

            # Continuous dome over shoulders & trapezius (ZERO skin poke-through!), resting flush into neck sides!
            arch_lift = 0.014 * math.sin(math.pi * yt)
            oy = np.full(n_u, 1.388 + 0.025 * (e ** 0.82) + arch_lift)
            iy = oy - 0.0045
            v_uv = 0.15 * (1.0 - yt)

        outer_grid[iv, :, 0] = ox
        outer_grid[iv, :, 1] = oy
        outer_grid[iv, :, 2] = oz
        inner_grid[iv, :, 0] = ix
        inner_grid[iv, :, 1] = iy
        inner_grid[iv, :, 2] = iz
        uv_grid[iv, :, 0] = np.linspace(0.0, 1.0, n_u)
        uv_grid[iv, :, 1] = v_uv

    n_one = n_v * n_u
    sh_verts = np.vstack([outer_grid.reshape(-1, 3), inner_grid.reshape(-1, 3)])
    sh_uvs = np.vstack([uv_grid.reshape(-1, 2), uv_grid.reshape(-1, 2)])
    sh_faces = []
    for r in range(n_v - 1):
        for c in range(n_u - 1):
            a = r * n_u + c
            b, d, e = a + 1, a + n_u, a + n_u + 1
            sh_faces.append([a, b, e]); sh_faces.append([a, e, d])
            ai = n_one + a
            bi, di, ei = ai + 1, ai + n_u, ai + n_u + 1
            sh_faces.append([ai, ei, bi]); sh_faces.append([ai, di, ei])
    for c in range(n_u - 1):
        o0, o1 = c, c + 1
        i0, i1 = n_one + c, n_one + c + 1
        sh_faces.append([o0, i1, o1]); sh_faces.append([o0, i0, i1])
        rb = (n_v - 1) * n_u
        o0, o1 = rb + c, rb + c + 1
        i0, i1 = n_one + rb + c, n_one + rb + c + 1
        sh_faces.append([o0, o1, i1]); sh_faces.append([o0, i1, i0])
    for r in range(n_v - 1):
        o0, o1 = r * n_u, (r + 1) * n_u
        i0, i1 = n_one + o0, n_one + o1
        sh_faces.append([o0, o1, i1]); sh_faces.append([o0, i1, i0])
        o0, o1 = r * n_u + (n_u - 1), (r + 1) * n_u + (n_u - 1)
        i0, i1 = n_one + o0, n_one + o1
        sh_faces.append([o0, i1, o1]); sh_faces.append([o0, i0, i1])

    sh_faces = np.array(sh_faces, dtype=np.uint32)
    sh_n = compute_vertex_normals(sh_verts, sh_faces)
    back_idx = (n_body // 2) * n_u + (n_u // 2)
    if sh_n[back_idx, 2] > 0:
        sh_faces = sh_faces[:, [0, 2, 1]].copy()
    leather_parts.append((sh_verts, sh_uvs, sh_faces))

    # ------------------------------------------------------------------
    # B. TAILORED STAND-AND-FOLD MOTO COLLAR (FOLDS CLEANLY OUTWARD & FLAT ONTO SHOULDERS — ref_02!)
    # ------------------------------------------------------------------
    # Strictly wraps around neck SIDES & BACK (1.08 rad from front center = side of neck!),
    # standing cleanly behind neck and folding OUTWARD & FLAT onto the shoulder/lapel line
    # (NEVER jutting inward over clavicles or gold chains!)
    col_n = 48
    col_thetas = np.linspace(0.5 * math.pi + 1.08, 2.5 * math.pi - 1.08, col_n)
    col_prof = [
        (-0.008,  0.000),  # anchored inside yoke neck seam
        ( 0.010,  0.001),  # clean vertical stand behind/beside neck
        ( 0.022,  0.006),  # crisp top fold crest
        ( 0.014,  0.020),  # folded outer leaf turning smoothly outward onto shoulder
        (-0.006,  0.036),  # flat outer collar edge resting flush on shoulder yoke!
        (-0.011,  0.032),  # underside leather thickness
        ( 0.008,  0.016),
        ( 0.004, -0.002),
    ]
    cv_list, cuv_list = [], []
    for ri, (dy, dr) in enumerate(col_prof):
        for j, th in enumerate(col_thetas):
            u_f = j / (col_n - 1)
            st = math.sin(th)
            ct = math.cos(th)
            # Smoothly taper collar into shoulder seam at very ends (u_f=0 and u_f=1)
            tip_taper = smoothstep(0.0, 0.12, u_f) * smoothstep(0.0, 0.12, 1.0 - u_f)
            # Outward fold direction pushes strictly OUTWARD (±X) and gently forward at collar wings — NEVER inward!
            out_dir = normalize(np.array([ct * 1.15, 0.0, st * 0.85]))
            bx = 0.058 * ct
            bz = -0.007 + 0.059 * st
            by = 1.412
            r_sc = 0.35 + 0.65 * tip_taper
            dy_sc = dy * (0.35 + 0.65 * tip_taper)
            cv_list.append([bx + out_dir[0] * dr * r_sc, by + dy_sc, bz + out_dir[2] * dr * r_sc])
            cuv_list.append([u_f, ri / (len(col_prof) - 1)])
    col_v, col_uv = np.array(cv_list), np.array(cuv_list)
    col_f = ensure_outward_winding(col_v, build_grid_faces(len(col_prof), col_n, closed_u=False), np.array([0.0, 1.412, -0.007]))
    leather_parts.append((col_v, col_uv, col_f))

    # ------------------------------------------------------------------
    # C. WIDE FLAT V-NOTCH FOLDED BIKER LAPELS (SWEEPING CLEANLY OUTWARD FROM NECK SIDES — ref_02!)
    # ------------------------------------------------------------------
    for side in (+1, -1):
        nu_l, nv_l = 14, 20
        lp_out = np.zeros((nv_l, nu_l, 3))
        lp_in = np.zeros((nv_l, nu_l, 3))
        lp_uv = np.zeros((nv_l, nu_l, 2))
        for iv in range(nv_l):
            vf = iv / (nv_l - 1)
            y_fold = lerp(1.196, 1.408, vf)
            # Crisp wide flat motorcycle lapel flaring outward across upper chest & collar notch (ref_02!)
            if vf < 0.72:
                flare = (vf / 0.72) ** 0.72
            else:
                flare = 1.0 - ((vf - 0.72) / 0.28) * 0.58
            w_lapel = 0.008 + 0.076 * flare

            # Inner fold line sweeps smoothly from front opening (0.50 rad) out to side of neck (1.06 rad) at top!
            th_fold = 0.5 * math.pi - side * lerp(0.50, 1.06, vf ** 1.25)
            if y_fold <= 1.386:
                fx, fz = eval_torso_profile(y_fold, np.array([th_fold]))
                p0 = np.array([fx[0] + math.cos(th_fold) * 0.014, y_fold, fz[0] + math.sin(th_fold) * 0.014])
            else:
                t_top = (y_fold - 1.386) / (1.408 - 1.386)
                fx0, fz0 = eval_torso_profile(1.386, np.array([th_fold]))
                p_low = np.array([fx0[0] + math.cos(th_fold) * 0.014, 1.386, fz0[0] + math.sin(th_fold) * 0.014])
                p_hi = np.array([0.059 * math.cos(th_fold), 1.408, -0.007 + 0.060 * math.sin(th_fold)])
                p0 = lerp(p_low, p_hi, t_top)

            for iu in range(nu_l):
                uf = iu / (nu_l - 1)
                th_u = th_fold - side * (uf * w_lapel * 4.0)
                y_u = min(y_fold - uf * 0.022 * flare, 1.396)
                ux, uz = eval_torso_profile(min(y_u, 1.386), np.array([th_u]))
                # Lay flat & flush right on top of jacket outer chest shell (ZERO hovering flaps!)
                lift = 0.0175 + 0.0032 * math.sin(math.pi * uf)
                out_p = np.array([ux[0] + math.cos(th_u) * lift, y_u, uz[0] + math.sin(th_u) * lift])
                pos = lerp(p0, out_p, smoothstep(0.0, 0.24, uf))
                nrm_est = normalize(np.array([math.cos(th_u), 0.16, math.sin(th_u)]))
                lp_out[iv, iu] = pos + nrm_est * 0.0026
                lp_in[iv, iu] = pos - nrm_est * 0.0018
                lp_uv[iv, iu] = [uf * 0.35, vf * 0.45]

        no = nv_l * nu_l
        lv = np.vstack([lp_out.reshape(-1, 3), lp_in.reshape(-1, 3)])
        luv = np.vstack([lp_uv.reshape(-1, 2), lp_uv.reshape(-1, 2)])
        lf = []
        for r in range(nv_l - 1):
            for c in range(nu_l - 1):
                a = r * nu_l + c
                b, d, e = a + 1, a + nu_l, a + nu_l + 1
                lf.append([a, b, e]); lf.append([a, e, d])
                ai = no + a
                bi, di, ei = ai + 1, ai + nu_l, ai + nu_l + 1
                lf.append([ai, ei, bi]); lf.append([ai, di, ei])
        for c in range(nu_l - 1):
            for rb, fl in [(0, True), ((nv_l - 1) * nu_l, False)]:
                o0, o1 = rb + c, rb + c + 1
                i0, i1 = no + o0, no + o1
                if fl:
                    lf.append([o0, i1, o1]); lf.append([o0, i0, i1])
                else:
                    lf.append([o0, o1, i1]); lf.append([o0, i1, i0])
        for r in range(nv_l - 1):
            for ci, fl in [(0, False), (nu_l - 1, True)]:
                o0, o1 = r * nu_l + ci, (r + 1) * nu_l + ci
                i0, i1 = no + o0, no + o1
                if fl:
                    lf.append([o0, i1, o1]); lf.append([o0, i0, i1])
                else:
                    lf.append([o0, o1, i1]); lf.append([o0, i1, i0])
        lf = np.array(lf, dtype=np.uint32)
        if np.mean(compute_vertex_normals(lv, lf)[:no, 2]) < 0:
            lf = lf[:, [0, 2, 1]]
        leather_parts.append((lv, luv, lf))

        # Crisp satin-silver snap button seated flush on lapel peak tip (ref_02!)
        tip_pos = lp_out[int(nv_l * 0.70), nu_l - 2] + np.array([side * 0.001, 0.0, 0.0020])
        sv, suv, sf = make_cylinder(0.0046, 0.0044, 0.0022, 16)
        sv = transform_mesh(sv, pos=tip_pos, rot_xyz=(math.pi * 0.46, side * 0.28, 0))
        metal_parts.append((sv, suv, sf))

        # Upper collar-wing snap button seated cleanly outward on upper lapel/collar wing (ref_02!)
        col_snap_pos = lp_out[int(nv_l * 0.86), int(nu_l * 0.65)] + np.array([side * 0.001, 0.001, 0.0020])
        sv2, suv2, sf2 = make_cylinder(0.0042, 0.0040, 0.0020, 14)
        sv2 = transform_mesh(sv2, pos=col_snap_pos, rot_xyz=(math.pi * 0.36, side * 0.30, 0))
        metal_parts.append((sv2, suv2, sf2))

        # Flush tailored shoulder epaulette strap resting cleanly along the softer shoulder slope!
        ep_pts = [
            [side * 0.086, 1.408, -0.007],
            [side * 0.114, 1.402, -0.008],
            [side * 0.140, 1.393, -0.009],
            [side * 0.162, 1.382, -0.010],
        ]
        ev, euv, ef = make_tube_along_curve(
            ep_pts, 0.0042, n_seg=10,
            radius_fn=lambda tf, aa, r: (r * 0.40, r * 1.9)
        )
        leather_parts.append((ev, euv * 0.2, ef))
        esv, esuv, esf = make_cylinder(0.0036, 0.0034, 0.0020, 14)
        esv = transform_mesh(esv, pos=(side * 0.095, 1.410, -0.007))
        metal_parts.append((esv, esuv, esf))

    # ------------------------------------------------------------------
    # D. REFINED DARK-PEWTER ZIPPERS & HEM TABS
    # ------------------------------------------------------------------
    for col_edge in [0, n_u - 1]:
        edge_pts = outer_grid[:int(n_body * 0.58), col_edge, :].copy()
        edge_pts[:, 2] += 0.0022
        zv, zuv, zf = make_tube_along_curve(edge_pts, 0.0024, n_seg=8, radius_fn=lambda tf, aa, r: (r * 0.65, r * 1.1))
        metal_parts.append((zv, zuv, zf))
        pv, puv, pf = make_box(0.005, 0.013, 0.0035, bevel=0.0006)
        pv = transform_mesh(pv, pos=edge_pts[0] + np.array([0, 0.006, 0.0025]))
        metal_parts.append((pv, puv, pf))

    # Diagonal chest zip pocket on right chest (-X)
    cz_pts = []
    for t in np.linspace(0, 1, 10):
        zy = lerp(1.272, 1.224, t)
        th = 0.5 * math.pi + lerp(0.76, 1.06, t)
        tx, tz = eval_torso_profile(zy, np.array([th]))
        cz_pts.append([tx[0] + math.cos(th) * 0.020, zy, tz[0] + math.sin(th) * 0.020])
    metal_parts.append(make_tube_along_curve(cz_pts, 0.0022, n_seg=8))

    # Twin angled waist zip pockets & subtle side buckle tabs
    for side in (+1, -1):
        wz_pts = []
        for t in np.linspace(0, 1, 10):
            wy = lerp(1.160, 1.078, t)
            th = 0.5 * math.pi - side * lerp(0.95, 1.18, t)
            tx, tz = eval_torso_profile(wy, np.array([th]))
            wz_pts.append([tx[0] + math.cos(th) * 0.0195, wy, tz[0] + math.sin(th) * 0.0195])
        metal_parts.append(make_tube_along_curve(wz_pts, 0.0022, n_seg=8))

        tb_v, tb_uv, tb_f = make_box(0.010, 0.018, 0.0045, bevel=0.0008)
        th_tab = 0.5 * math.pi - side * 1.38
        tx, tz = eval_torso_profile(1.064, np.array([th_tab]))
        tb_v = transform_mesh(tb_v, pos=(tx[0] + math.cos(th_tab) * 0.020, 1.064, tz[0] + math.sin(th_tab) * 0.020),
                              rot_xyz=(0, side * 1.25, 0))
        metal_parts.append((tb_v, tb_uv, tb_f))

    # ------------------------------------------------------------------
    # E. SEAMLESS SHOULDER-INTEGRATED PUSHED-UP SLEEVES (ZERO BALL BULGE, ZERO CUFF CLIP!)
    # ------------------------------------------------------------------
    for side in (+1, -1):
        (sp_x, sp_y, sp_z), sp_r, sleeve_end_t = build_arm_splines(side)
        n_s = 42
        ts = np.linspace(0.0, sleeve_end_t, n_s)
        pts = np.stack([sp_x(ts), sp_y(ts), sp_z(ts)], axis=-1)
        base_rs = sp_r(ts)

        # Sleek tailored leather sleeve (smooth fitted taper, subtle localized inner-elbow creases — ZERO puffy rings!)
        def sleeve_rad_fn(tf, aa, r_in):
            deltoid = 0.0045 * math.exp(-((tf - 0.12) / 0.16) ** 2)
            # Subtle, localized natural crease right in the elbow bend (NO Michelin-man bulbous ripples!)
            elbow_fold = 0.0010 * math.sin(tf * 28.0 + math.cos(aa) * 0.6) * math.exp(-((tf - 0.64) / 0.12) ** 2)
            cuff_fold = 0.0008 * math.sin(tf * 40.0 + math.sin(aa) * 0.5) * smoothstep(0.76, 0.96, tf)
            cuff_lip = 0.0012 * math.exp(-((tf - 0.98) / 0.025) ** 2)
            r_out = r_in + 0.0074 + deltoid + elbow_fold + cuff_fold + cuff_lip
            return r_out, r_out * 0.98

        sv, suv, sf = make_tube_along_curve(
            pts, base_rs, n_seg=28, cap_start=True, cap_end=False,
            uv_v_scale=1.2, radius_fn=sleeve_rad_fn
        )
        # Clean non-flipping rolled leather cuff torus directly centered at sleeve end
        p_end, p_prev = pts[-1], pts[-2]
        t_dir = normalize(p_end - p_prev)
        ref_v = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(t_dir, ref_v)) > 0.9:
            ref_v = np.array([1.0, 0.0, 0.0])
        c_n = normalize(ref_v - t_dir * np.dot(ref_v, t_dir))
        c_b = np.cross(t_dir, c_n)
        r_cuff_ring = float(base_rs[-1]) + 0.0072
        n_cr = 28
        ring_pts = [
            p_end + c_n * (r_cuff_ring * math.cos(2.0 * math.pi * k / n_cr))
                  + c_b * (r_cuff_ring * math.sin(2.0 * math.pi * k / n_cr))
            for k in range(n_cr + 1)
        ]
        cv_in, cuv_in, cf_in = make_tube_along_curve(
            ring_pts, 0.0030, n_seg=10, cap_start=False, cap_end=False, closed_loop=True
        )
        leather_parts.append((sv, suv, sf))
        leather_parts.append((cv_in, cuv_in * 0.25, cf_in))

    return merge_meshes(leather_parts), merge_meshes(metal_parts)


# ==============================================================================
# 5. BARE FOREARMS, ANATOMICAL 5-FINGER HANDS (HIP-SNAPPED!), SNUG WATCH & PHONE
# ==============================================================================
def build_finger(base_pos, d1, d2, d3, lengths, radii):
    p0 = np.asarray(base_pos, dtype=np.float64)
    d1, d2, d3 = normalize(np.asarray(d1, float)), normalize(np.asarray(d2, float)), normalize(np.asarray(d3, float))
    p1 = p0 + d1 * lengths[0]
    p2 = p1 + d2 * lengths[1]
    p3 = p2 + d3 * lengths[2]

    ts_j = np.array([0.0, 0.38, 0.72, 1.0])
    jp = np.stack([p0, p1, p2, p3], axis=0)
    ts = np.linspace(0.0, 1.0, 13)
    pts = np.stack([CubicSpline(ts_j, jp[:, i])(ts) for i in range(3)], axis=-1)
    r_base = CubicSpline(ts_j, np.array(radii))(ts)
    knuckle = 1.0 + 0.07 * np.exp(-((ts - 0.38) / 0.07) ** 2) + 0.05 * np.exp(-((ts - 0.72) / 0.07) ** 2)
    tip_taper = np.where(ts > 0.86, np.sqrt(np.clip(1.0 - ((ts - 0.86) / 0.145) ** 2, 0.10, 1.0)), 1.0)
    return make_tube_along_curve(pts, r_base * knuckle * tip_taper, n_seg=12, cap_start=True, cap_end=True)


def build_arms_hands_watch_phone(jeans_surf_verts, jeans_surf_nrms):
    skin_parts = []
    watch_parts = []
    phone_body_parts = []
    phone_screen_parts = []

    # A. Bare lower forearms emerging cleanly from cuffs (zero clipping!)
    for side in (+1, -1):
        (sp_x, sp_y, sp_z), sp_r, sleeve_end_t = build_arm_splines(side)
        ts = np.linspace(sleeve_end_t - 0.04, 1.0, 18)
        pts = np.stack([sp_x(ts), sp_y(ts), sp_z(ts)], axis=-1)
        rs = sp_r(ts)
        fv, fuv, ff = make_tube_along_curve(
            pts, rs, n_seg=22, cap_start=True, cap_end=True,
            radius_fn=lambda tf, aa, r: (r * 1.03, r * 0.90)
        )
        skin_parts.append((fv, fuv, ff))

    # B. SNUG SLIM DARK SPORTS WATCH ON LEFT WRIST (+X, zero air gap!)
    (lsp_x, lsp_y, lsp_z), lsp_r, _ = build_arm_splines(+1)
    t_w = 0.90
    w_pos = np.array([float(lsp_x(t_w)), float(lsp_y(t_w)), float(lsp_z(t_w))])
    w_rad = float(lsp_r(t_w))
    w_tan = normalize(np.array([
        float(lsp_x(t_w + 0.02)) - float(lsp_x(t_w - 0.02)),
        float(lsp_y(t_w + 0.02)) - float(lsp_y(t_w - 0.02)),
        float(lsp_z(t_w + 0.02)) - float(lsp_z(t_w - 0.02)),
    ]))
    # Orthogonalize watch frame cleanly to wrist tangent (exact circular-oval fit!)
    w_up = normalize(np.array([0.30, 0.84, 0.45]) - w_tan * np.dot(np.array([0.30, 0.84, 0.45]), w_tan))
    w_side = np.cross(w_tan, w_up)
    n_ws = 28
    strap_pts = []
    for k in range(n_ws + 1):
        a = 2.0 * math.pi * (k / n_ws)
        strap_pts.append(
            w_pos
            + w_up * ((w_rad * 0.96 + 0.0014) * math.cos(a))
            + w_side * ((w_rad * 0.96 + 0.0014) * math.sin(a))
        )
    wv, wuv, wf = make_tube_along_curve(
        strap_pts, 0.0040, n_seg=10, cap_start=False, cap_end=False, closed_loop=True,
        radius_fn=lambda tf, aa, r: (r * 0.45, r * 1.55)
    )
    watch_parts.append((wv, wuv, wf))
    # Round watch case & bezel seated directly against outer-dorsal wrist skin
    case_pos = w_pos + w_up * (w_rad * 0.96 + 0.0032)
    wc_v, wc_uv, wc_f = make_cylinder(0.0148, 0.0144, 0.0068, 24)
    R_w = np.column_stack([w_side, w_up, w_tan])
    wc_v = wc_v @ R_w.T + case_pos
    watch_parts.append((wc_v, wc_uv, wc_f))

    # C. ANATOMICAL 5-FINGER LEFT HAND RESTING GRACEFULLY ON LEFT HIP (+X, smooth feminine fingers!)
    l_wrist = np.array([float(lsp_x(1.0)), float(lsp_y(1.0)), float(lsp_z(1.0))])
    # Smooth wide sculpted palm cushion bridging wrist cleanly into metacarpal arch
    palm_pts = np.array([
        l_wrist - np.array([-0.008, -0.004, 0.006]),
        l_wrist + np.array([-0.015, -0.008, 0.014]),
        l_wrist + np.array([-0.034, -0.016, 0.032]),
        l_wrist + np.array([-0.044, -0.020, 0.042]),
    ])
    lp_v, lp_uv, lp_f = make_tube_along_curve(
        palm_pts, np.array([0.023, 0.026, 0.029, 0.024]), n_seg=20, cap_start=True, cap_end=True,
        radius_fn=lambda tf, aa, r: (r * 1.28, r * 0.54)
    )
    skin_parts.append((lp_v, lp_uv, lp_f))

    # 4 sleek gracefully curved feminine fingers resting flush along left hip denim contour!
    knuckle_base = palm_pts[2] + np.array([-0.004, -0.002, 0.004])
    l_finger_specs = [
        # (offset along knuckle line, 3 segment lengths, radii, subtle vertical fan)
        (np.array([0.002,  0.0155,  0.005]), [0.025, 0.018, 0.014], [0.0068, 0.0061, 0.0054, 0.0042],  0.08),  # index
        (np.array([0.000,  0.0048,  0.002]), [0.028, 0.020, 0.015], [0.0070, 0.0063, 0.0055, 0.0043],  0.01),  # middle
        (np.array([-0.002, -0.0058, -0.001]), [0.026, 0.018, 0.014], [0.0066, 0.0059, 0.0052, 0.0040], -0.06), # ring
        (np.array([-0.004, -0.0158, -0.004]), [0.021, 0.015, 0.012], [0.0058, 0.0052, 0.0045, 0.0035], -0.14), # pinky
    ]
    for off, lens, rads, sy in l_finger_specs:
        p0 = knuckle_base + off
        # Compute 4 smooth anatomical joint control points following the hip tangent!
        p1 = p0 + normalize(np.array([-0.68, -0.18 + sy, 0.71])) * lens[0]
        p2 = p1 + normalize(np.array([-0.82, -0.22 + sy * 0.5, 0.53])) * lens[1]
        p3 = p2 + normalize(np.array([-0.92, -0.25, 0.30])) * lens[2]
        # Gently snap ONLY distal joints (p2, p3) onto jeans surface + finger radius (no kink!)
        snap_j, _ = project_points_to_surface(np.stack([p1, p2, p3], axis=0), jeans_surf_verts, jeans_surf_nrms, offset=rads[1] + 0.0014)
        p1 = lerp(p1, snap_j[0], 0.35)
        p2 = lerp(p2, snap_j[1], 0.80)
        p3 = snap_j[2]
        ts_j = np.array([0.0, 0.38, 0.72, 1.0])
        jp = np.stack([p0, p1, p2, p3], axis=0)
        ts = np.linspace(0.0, 1.0, 14)
        f_pts = np.stack([CubicSpline(ts_j, jp[:, i])(ts) for i in range(3)], axis=-1)
        r_curve = CubicSpline(ts_j, np.array(rads))(ts)
        tip_taper = np.where(ts > 0.85, np.sqrt(np.clip(1.0 - ((ts - 0.85) / 0.155) ** 2, 0.10, 1.0)), 1.0)
        skin_parts.append(make_tube_along_curve(f_pts, r_curve * tip_taper, n_seg=12, cap_start=True, cap_end=True))

    # Left opposable thumb resting cleanly along upper belt/waist back edge
    l_thumb_base = l_wrist + np.array([-0.012, 0.006, -0.005])
    skin_parts.append(build_finger(
        l_thumb_base,
        [-0.68, 0.16, -0.71],
        [-0.84, 0.08, -0.53],
        [-0.92, -0.02, -0.38],
        [0.024, 0.020, 0.015],
        [0.0086, 0.0076, 0.0066, 0.0050],
    ))

    # D. ARTICULATED 5-FINGER RIGHT HAND HOLDING SLEEK SMARTPHONE (-X, matching ref_01!)
    (rsp_x, rsp_y, rsp_z), rsp_r, _ = build_arm_splines(-1)
    r_wrist = np.array([float(rsp_x(1.0)), float(rsp_y(1.0)), float(rsp_z(1.0))])

    # Sleek modern smartphone held cleanly in relaxed right hand close to outer thigh (matching ref_01!)
    phone_center = r_wrist + np.array([0.012, -0.068, 0.032])
    ph_y = normalize(np.array([-0.06, 0.88, 0.47]))   # slightly tilted vertical like ref_01
    ph_z = normalize(np.array([0.84, 0.18, 0.51]))    # screen facing inward-forward gently
    ph_z = normalize(ph_z - ph_y * np.dot(ph_z, ph_y))
    ph_x = np.cross(ph_y, ph_z)
    R_ph = np.column_stack([ph_x, ph_y, ph_z])

    pb_v, pb_uv, pb_f = make_box(0.068, 0.144, 0.0080, bevel=0.0018)
    pb_v = pb_v @ R_ph.T + phone_center
    phone_body_parts.append((pb_v, pb_uv, pb_f))

    cam_pos = phone_center + ph_x * 0.014 + ph_y * 0.044 - ph_z * 0.0050
    cb_v, cb_uv, cb_f = make_box(0.024, 0.026, 0.0030, bevel=0.0008)
    cb_v = cb_v @ R_ph.T + cam_pos
    phone_body_parts.append((cb_v, cb_uv, cb_f))

    sw, sh = 0.061, 0.134
    sc_local = np.array([
        [-sw * 0.5, -sh * 0.5, 0.0044],
        [ sw * 0.5, -sh * 0.5, 0.0044],
        [ sw * 0.5,  sh * 0.5, 0.0044],
        [-sw * 0.5,  sh * 0.5, 0.0044],
    ])
    sc_v = sc_local @ R_ph.T + phone_center
    sc_uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], dtype=np.float64)
    sc_f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    phone_screen_parts.append((sc_v, sc_uv, sc_f))

    # Right anatomical palm cradling outer-back edge of phone
    rp_pts = np.array([
        r_wrist,
        r_wrist + np.array([-0.006, -0.032, 0.014]),
        phone_center - ph_z * 0.015 - ph_x * 0.022 - ph_y * 0.004,
    ])
    rp_v, rp_uv, rp_f = make_tube_along_curve(
        rp_pts, np.array([0.022, 0.027, 0.026]), n_seg=18, cap_start=True, cap_end=True,
        radius_fn=lambda tf, aa, r: (r * 0.58, r * 1.20)
    )
    skin_parts.append((rp_v, rp_uv, rp_f))

    # 4 closely spaced right fingers gripping back & far edge of phone
    for y_off, lens, rads in [
        ( 0.018, [0.028, 0.021, 0.015], [0.0072, 0.0065, 0.0057, 0.0043]),
        ( 0.006, [0.031, 0.023, 0.016], [0.0074, 0.0067, 0.0059, 0.0044]),
        (-0.006, [0.028, 0.020, 0.015], [0.0070, 0.0063, 0.0055, 0.0042]),
        (-0.018, [0.022, 0.016, 0.012], [0.0060, 0.0054, 0.0047, 0.0036]),
    ]:
        base = phone_center - ph_z * 0.014 - ph_x * 0.023 + ph_y * y_off
        d1 = normalize(ph_x * 0.94 + ph_z * 0.08)
        d2 = normalize(ph_x * 0.72 + ph_z * 0.68)
        d3 = normalize(-ph_x * 0.15 + ph_z * 0.95)
        skin_parts.append(build_finger(base, d1, d2, d3, lens, rads))

    # Right thumb gripping upper front bezel edge
    r_thumb_base = r_wrist + np.array([0.005, -0.024, 0.020])
    skin_parts.append(build_finger(
        r_thumb_base,
        normalize(ph_z * 0.60 - ph_x * 0.45 + ph_y * 0.58),
        normalize(ph_z * 0.52 + ph_x * 0.34 + ph_y * 0.74),
        normalize(ph_z * 0.25 + ph_x * 0.68 + ph_y * 0.66),
        [0.024, 0.020, 0.015],
        [0.0088, 0.0078, 0.0066, 0.0050],
    ))

    return (
        merge_meshes(skin_parts),
        merge_meshes(watch_parts),
        merge_meshes(phone_body_parts),
        merge_meshes(phone_screen_parts),
        phone_center + ph_z * 0.032,
    )


# ==============================================================================
# 6. SLEEK SCULPTED BLACK LACE-UP LEATHER COMBAT BOOTS (EXACT Y = 0.0000!)
# ==============================================================================
def build_single_combat_boot(side):
    leather_parts = []
    sole_parts = []
    lace_hw_parts = []

    n_p = 64
    angs = np.linspace(0.0, 2.0 * math.pi, n_p + 1)

    def footprint_xz(a, scale_r=1.0):
        ca, sa = np.cos(a), np.sin(a)
        # Plump rounded classic combat-boot toe box (superellipse front cap — ZERO pointy diamond tip!)
        z_front = 0.160 * (np.maximum(sa, 0.0) ** 0.76)
        z_back = -0.062 * (np.maximum(-sa, 0.0) ** 0.86)
        z = np.where(sa >= 0.0, z_front, z_back)
        t_z = np.clip((z + 0.062) / 0.222, 0.0, 1.0)
        half_w = (
            0.036 * (1.0 - t_z)
            + 0.048 * np.exp(-((t_z - 0.66) / 0.28) ** 2) * 0.44
            + 0.034 * smoothstep(0.0, 0.45, t_z)
            - 0.005 * np.exp(-((t_z - 0.36) / 0.14) ** 2)
        )
        # Round out the front toe arc smoothly so forefoot & toe cap stay full and circular (ref_01!)
        ca_round = np.where(sa >= 0.0, np.sign(ca) * (np.abs(ca) ** 0.76), ca)
        arch_bias = side * (0.0032 * np.exp(-((t_z - 0.36) / 0.15) ** 2) - 0.0028 * smoothstep(0.75, 1.0, t_z))
        x = half_w * ca_round + arch_bias
        return x * scale_r, z * scale_r

    # Sleeker lugged commando sole (forefoot 2.4cm, stacked heel 3.3cm, distinct arch recess!)
    sole_levels = [
        (0.0000, 0.95, 1.0),  # EXACT Y = 0.0000 contact plane!
        (0.0070, 0.99, 1.0),
        (0.0130, 0.97, 0.2),
        (0.0220, 1.01, 0.0),  # Crisp stitched welt ledge
        (0.0260, 0.96, 0.0),
    ]
    sv_grid, suv_grid = [], []
    for ri, (sy, sc, lug_amt) in enumerate(sole_levels):
        fx, fz = footprint_xz(angs, sc)
        lug = np.where(np.sin(angs * 22.0) > 0.0, 0.0034, -0.0010) * lug_amt
        arch_recess = np.exp(-((fz - 0.012) / 0.022) ** 2) * (0.0075 if ri == 0 else 0.0)
        heel_lift = smoothstep(0.00, -0.038, fz) * (0.0095 if ri >= 3 else 0.0)
        toe_spring = smoothstep(0.144, 0.168, fz) * (0.0035 if ri == 0 else 0.0)

        for j in range(n_p + 1):
            rad_d = normalize(np.array([fx[j], 0.0, fz[j] - 0.04]))
            y_val = sy + arch_recess[j] + heel_lift[j] + toe_spring[j]
            if ri == 0:
                y_val = max(0.0, y_val)
            sv_grid.append([fx[j] + rad_d[0] * lug[j], y_val, fz[j] + rad_d[2] * lug[j]])
            suv_grid.append([j / n_p, ri / (len(sole_levels) - 1)])

    sv_grid, suv_grid = np.array(sv_grid), np.array(suv_grid)
    sf = build_grid_faces(len(sole_levels), n_p + 1, closed_u=False, flip=True)
    bi = len(sv_grid)
    sv_grid = np.vstack([sv_grid, [[0.0, 0.004, 0.04]], [[0.0, 0.026, 0.04]]])
    suv_grid = np.vstack([suv_grid, [[0.5, 0.5]], [[0.5, 0.5]]])
    ti = bi + 1
    nc = n_p + 1
    cap_f = []
    for j in range(n_p):
        cap_f.append([bi, j, j + 1])
        cap_f.append([ti, (len(sole_levels) - 1) * nc + j + 1, (len(sole_levels) - 1) * nc + j])
    sf = ensure_outward_winding(sv_grid, np.vstack([sf, np.array(cap_f, dtype=np.uint32)]), np.array([0.0, 0.014, 0.04]))
    sole_parts.append((sv_grid, suv_grid, sf))

    # Sleek tailored leather upper hugging the tucked ankle (matching ref_01!)
    n_u = 48
    u_angs = np.linspace(0.0, 2.0 * math.pi, n_u + 1)
    fx0, fz0 = footprint_xz(u_angs, 0.93)

    ys_up = np.concatenate([
        np.linspace(0.024, 0.084, 14, endpoint=False),
        np.linspace(0.084, 0.204, 20),
    ])
    n_v = len(ys_up)
    up_v, up_uv = [], []
    for iv, y in enumerate(ys_up):
        toe_t = smoothstep(0.024, 0.096, y)
        # Sleeker ankle waist tapering gently up to fitted collar!
        shaft_r_x = lerp(0.040, 0.0445, smoothstep(0.100, 0.204, y))
        shaft_r_z = lerp(0.046, 0.0495, smoothstep(0.100, 0.204, y))
        ankle_crease = 0.0016 * math.sin((y - 0.095) * 145.0) * math.exp(-((y - 0.112) / 0.024) ** 2)
        collar_pad = 0.0024 * math.exp(-((y - 0.200) / 0.008) ** 2)

        for j, a in enumerate(u_angs):
            ca, sa = math.cos(a), math.sin(a)
            sx = (shaft_r_x + collar_pad + ankle_crease) * ca
            sz = -0.004 + (shaft_r_z + collar_pad + ankle_crease) * sa
            front_m = smoothstep(-0.2, 0.9, sa)
            t_blend = smoothstep(0.024, 0.094 + 0.014 * front_m, y)
            dome_z = lerp(fz0[j], sz, t_blend ** 0.72)
            toe_puff = 0.010 * math.sin(math.pi * min(toe_t, 1.0)) * smoothstep(0.25, 0.95, sa)
            x = lerp(fx0[j], sx, t_blend ** 0.85)
            z = dome_z + toe_puff * max(sa, 0.0)
            y_col = y - 0.004 * smoothstep(0.175, 0.204, y) * smoothstep(0.6, 1.0, sa)
            up_v.append([x, y_col, z])
            up_uv.append([j / n_u, (0.204 - y) / 0.18])

    up_v, up_uv = np.array(up_v), np.array(up_uv)
    up_f = ensure_outward_winding(up_v, build_grid_faces(n_v, n_u + 1, closed_u=False, flip=True), np.array([0.0, 0.10, 0.01]))
    w_u = np.ones(len(up_v))
    w_u[:n_u + 1] = 0.0
    w_u[(n_v - 1) * (n_u + 1):] = 0.0
    # Weld seam before smoothing so NO vertical seam line appears on boot shaft!
    up_v = taubin_smooth(up_v, up_f, iterations=3, lam=0.34, mu=-0.35, weights=w_u)
    # Re-match seam column 0 and n_u identically!
    for iv in range(n_v):
        avg_p = 0.5 * (up_v[iv * (n_u + 1)] + up_v[iv * (n_u + 1) + n_u])
        up_v[iv * (n_u + 1)] = avg_p
        up_v[iv * (n_u + 1) + n_u] = avg_p
    leather_parts.append((up_v, up_uv, up_f))

    # Rolled collar lip & rear pull-tab loop (ref_01 side view!)
    col_ring = up_v[(n_v - 1) * (n_u + 1):]
    cv_b, cuv_b, cf_b = make_tube_along_curve(col_ring, 0.0038, n_seg=8, cap_start=False, cap_end=False, closed_loop=True)
    leather_parts.append((cv_b, cuv_b * 0.2, cf_b))

    tab_pts = [
        [0.0, 0.190, -0.052],
        [0.0, 0.210, -0.058],
        [0.0, 0.220, -0.053],
        [0.0, 0.210, -0.048],
        [0.0, 0.191, -0.049],
    ]
    tv, tuv, tf = make_tube_along_curve(tab_pts, 0.0044, n_seg=8, radius_fn=lambda tf, aa, r: (r * 1.5, r * 0.45))
    leather_parts.append((tv, tuv * 0.1, tf))

    # Twin eyestays, 8 pairs of eyelets & 3D criss-cross laces
    up_nrms = compute_vertex_normals(up_v, up_f)
    n_eyelets = 8
    left_eyes, right_eyes = [], []
    for i in range(n_eyelets):
        t = i / (n_eyelets - 1)
        ey = lerp(0.068, 0.190, t)
        ez = lerp(0.094, 0.045, t ** 0.78)
        ex = lerp(0.020, 0.0155, t)
        p_l, _ = project_points_to_surface(np.array([[ ex, ey, ez]]), up_v, up_nrms, offset=0.0028)
        p_r, _ = project_points_to_surface(np.array([[-ex, ey, ez]]), up_v, up_nrms, offset=0.0028)
        left_eyes.append(p_l[0])
        right_eyes.append(p_r[0])
        for ep in [p_l[0], p_r[0]]:
            ev, euv, ef = make_cylinder(0.0034, 0.0034, 0.0020, 10)
            ev = transform_mesh(ev, pos=ep, rot_xyz=(math.pi * 0.45, 0, 0))
            lace_hw_parts.append((ev, euv, ef))

    for eye_list in [left_eyes, right_eyes]:
        es_v, es_uv, es_f = make_tube_along_curve(eye_list, 0.0048, n_seg=8, radius_fn=lambda tf, aa, r: (r * 1.35, r * 0.48))
        leather_parts.append((es_v, es_uv * 0.15, es_f))

    def add_lace_seg(p_a, p_b, lift=0.0030):
        mid = 0.5 * (p_a + p_b)
        mid, _ = project_points_to_surface(mid[None, :], up_v, up_nrms, offset=0.0048 + lift)
        lv, luv, lf = make_tube_along_curve(np.array([p_a, mid[0], p_b]), 0.0020, n_seg=8)
        lace_hw_parts.append((lv, luv, lf))

    add_lace_seg(left_eyes[0], right_eyes[0], lift=0.0018)
    for i in range(n_eyelets - 1):
        add_lace_seg(left_eyes[i], right_eyes[i + 1], lift=0.0020)
        add_lace_seg(right_eyes[i], left_eyes[i + 1], lift=0.0034)

    knot_pos = 0.5 * (left_eyes[-1] + right_eyes[-1]) + np.array([0.0, 0.002, 0.0055])
    kv, kuv, kf = make_sphere(0.0050, 0.0040, 0.0044, 10, 8)
    lace_hw_parts.append((transform_mesh(kv, pos=knot_pos), kuv, kf))
    for sgn in (+1, -1):
        bow_pts = [knot_pos, knot_pos + np.array([sgn * 0.015, 0.003, 0.007]), knot_pos + np.array([sgn * 0.017, -0.017, 0.005])]
        lace_hw_parts.append(make_tube_along_curve(bow_pts, 0.0018, n_seg=7))

    l_v, l_uv, l_f = merge_meshes(leather_parts)
    s_v, s_uv, s_f = merge_meshes(sole_parts)
    h_v, h_uv, h_f = merge_meshes(lace_hw_parts)

    min_y = float(np.min(s_v[:, 1]))
    l_v[:, 1] -= min_y
    s_v[:, 1] -= min_y
    h_v[:, 1] -= min_y
    return (l_v, l_uv, l_f), (s_v, s_uv, s_f), (h_v, h_uv, h_f)


def build_combat_boots():
    placements = [
        (+1, (0.090, 0.0, -0.011),  math.radians(7.0)),
        (-1, (-0.138, 0.0, 0.026),  math.radians(-14.0)),
    ]
    all_leather, all_sole, all_hw = [], [], []
    for side, pos, yaw in placements:
        (lv, luv, lf), (sv, suv, sf), (hv, huv, hf) = build_single_combat_boot(side)
        all_leather.append((transform_mesh(lv, pos=pos, rot_xyz=(0, yaw, 0)), luv, lf))
        all_sole.append((transform_mesh(sv, pos=pos, rot_xyz=(0, yaw, 0)), suv, sf))
        all_hw.append((transform_mesh(hv, pos=pos, rot_xyz=(0, yaw, 0)), huv, hf))
    return merge_meshes(all_leather), merge_meshes(all_sole), merge_meshes(all_hw)


# ==============================================================================
# BINARY GLTF 2.0 (.GLB) EXPORTER WITH SEAM-WELDED NORMALS & EMBEDDED TEXTURES
# ==============================================================================
def encode_png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def export_glb(parts, materials_spec, textures_dict, out_path):
    bin_chunks = []
    bin_offset = 0

    def append_bytes(b):
        nonlocal bin_offset
        pad = (4 - (len(b) % 4)) % 4
        if pad:
            b = b + (b"\x00" * pad)
        start = bin_offset
        bin_chunks.append(b)
        bin_offset += len(b)
        return start, len(b) - pad

    buffer_views, accessors, images, textures_gltf = [], [], [], []
    samplers = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]

    tex_name_to_idx = {}
    for tname, arr in textures_dict.items():
        png_bytes = encode_png_bytes(arr)
        off, byte_len = append_bytes(png_bytes)
        bv_idx = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": off, "byteLength": byte_len})
        img_idx = len(images)
        images.append({"name": tname, "bufferView": bv_idx, "mimeType": "image/png"})
        t_idx = len(textures_gltf)
        textures_gltf.append({"sampler": 0, "source": img_idx})
        tex_name_to_idx[tname] = t_idx

    gltf_materials = []
    mat_name_to_idx = {}
    for mkey, spec in materials_spec.items():
        pbr = {
            "baseColorFactor": spec.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0]),
            "metallicFactor": spec.get("metallicFactor", 0.0),
            "roughnessFactor": spec.get("roughnessFactor", 0.5),
        }
        if "baseColorTexture" in spec and spec["baseColorTexture"] in tex_name_to_idx:
            pbr["baseColorTexture"] = {"index": tex_name_to_idx[spec["baseColorTexture"]]}
        if "metallicRoughnessTexture" in spec and spec["metallicRoughnessTexture"] in tex_name_to_idx:
            pbr["metallicRoughnessTexture"] = {"index": tex_name_to_idx[spec["metallicRoughnessTexture"]]}

        m_obj = {"name": mkey, "pbrMetallicRoughness": pbr, "doubleSided": spec.get("doubleSided", False)}
        if "normalTexture" in spec and spec["normalTexture"] in tex_name_to_idx:
            m_obj["normalTexture"] = {"index": tex_name_to_idx[spec["normalTexture"]], "scale": spec.get("normalScale", 1.0)}
        if "emissiveFactor" in spec:
            m_obj["emissiveFactor"] = spec["emissiveFactor"]
        if "emissiveTexture" in spec and spec["emissiveTexture"] in tex_name_to_idx:
            m_obj["emissiveTexture"] = {"index": tex_name_to_idx[spec["emissiveTexture"]]}

        mat_name_to_idx[mkey] = len(gltf_materials)
        gltf_materials.append(m_obj)

    meshes, nodes, root_children = [], [], []
    for part in parts:
        name = part["name"]
        verts = part["verts"].astype(np.float32)
        uvs = part["uvs"].astype(np.float32)
        faces = part["faces"].astype(np.uint32)
        nrms = compute_vertex_normals(part["verts"], part["faces"])
        if part.get("weld_normals", False):
            nrms = weld_seam_normals(part["verts"], nrms)
        if part.get("lock_neck_seam_normals", False):
            # Enforce exact pure horizontal radial outward vertex normals (x/rx, 0, z/rz)
            # at NECK_SEAM (Y=1.4650) matching face-hair 1:1 for ZERO shading step!
            seam_mask = np.abs(part["verts"][:, 1] - NECK_SEAM_Y) < 1e-4
            sp = part["verts"][seam_mask]
            rad_n = np.stack([
                (sp[:, 0] - NECK_SEAM_CENTER[0]) / NECK_SEAM_RX,
                np.zeros(len(sp), dtype=np.float64),
                (sp[:, 2] - NECK_SEAM_CENTER[2]) / NECK_SEAM_RZ,
            ], axis=-1)
            nrms[seam_mask] = normalize(rad_n)
        nrms = nrms.astype(np.float32)
        mat_idx = mat_name_to_idx[part["material"]]

        p_off, p_len = append_bytes(verts.tobytes())
        bv_p = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": p_off, "byteLength": p_len, "target": 34962})
        acc_p = len(accessors)
        accessors.append({
            "bufferView": bv_p, "componentType": 5126, "count": len(verts), "type": "VEC3",
            "min": verts.min(axis=0).tolist(), "max": verts.max(axis=0).tolist(),
        })

        n_off, n_len = append_bytes(nrms.tobytes())
        bv_n = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": n_off, "byteLength": n_len, "target": 34962})
        acc_n = len(accessors)
        accessors.append({"bufferView": bv_n, "componentType": 5126, "count": len(nrms), "type": "VEC3"})

        u_off, u_len = append_bytes(uvs.tobytes())
        bv_u = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": u_off, "byteLength": u_len, "target": 34962})
        acc_u = len(accessors)
        accessors.append({"bufferView": bv_u, "componentType": 5126, "count": len(uvs), "type": "VEC2"})

        indices_flat = faces.reshape(-1)
        i_off, i_len = append_bytes(indices_flat.tobytes())
        bv_i = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": i_off, "byteLength": i_len, "target": 34963})
        acc_i = len(accessors)
        accessors.append({"bufferView": bv_i, "componentType": 5125, "count": len(indices_flat), "type": "SCALAR"})

        m_idx = len(meshes)
        meshes.append({
            "name": name,
            "primitives": [{"attributes": {"POSITION": acc_p, "NORMAL": acc_n, "TEXCOORD_0": acc_u}, "indices": acc_i, "material": mat_idx}],
        })
        node_idx = len(nodes)
        nodes.append({"name": name, "mesh": m_idx})
        root_children.append(node_idx)

    root_idx = len(nodes)
    nodes.append({"name": "LeonidaBodyRoot", "children": root_children})

    gltf = {
        "asset": {"version": "2.0", "generator": "Leonida v2 Body-Wardrobe Sculpt Pipeline"},
        "scene": 0,
        "scenes": [{"name": "LeonidaBody", "nodes": [root_idx]}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": gltf_materials,
        "textures": textures_gltf,
        "images": images,
        "samplers": samplers,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": bin_offset}],
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    jpad = (4 - (len(json_bytes) % 4)) % 4
    if jpad:
        json_bytes += b" " * jpad

    bin_blob = b"".join(bin_chunks)
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total_len))
        f.write(struct.pack("<I4s", len(json_bytes), b"JSON"))
        f.write(json_bytes)
        f.write(struct.pack("<I4s", len(bin_blob), b"BIN\x00"))
        f.write(bin_blob)

    return total_len


# ==============================================================================
# PURE-PYTHON ORTHOGRAPHIC SOFTWARE RENDERER (VISUAL SELF-CHECK!)
# ==============================================================================
def load_glb_for_preview(glb_path):
    with open(glb_path, "rb") as f:
        magic, ver, _ = struct.unpack("<4sII", f.read(12))
        assert magic == b"glTF" and ver == 2
        jlen, jtype = struct.unpack("<I4s", f.read(8))
        gltf = json.loads(f.read(jlen).decode("utf-8"))
        blen, btype = struct.unpack("<I4s", f.read(8))
        blob = f.read(blen)

    def read_acc(idx):
        acc = gltf["accessors"][idx]
        bv = gltf["bufferViews"][acc["bufferView"]]
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        ct_map = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}
        nc_map = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
        arr = np.frombuffer(blob, dtype=ct_map[acc["componentType"]], count=acc["count"] * nc_map[acc["type"]], offset=off)
        return arr.reshape(acc["count"], nc_map[acc["type"]]) if nc_map[acc["type"]] > 1 else arr

    decoded_imgs = []
    for img in gltf.get("images", []):
        bv = gltf["bufferViews"][img["bufferView"]]
        im = Image.open(io.BytesIO(blob[bv["byteOffset"]:bv["byteOffset"] + bv["byteLength"]])).convert("RGB")
        if im.width > 512:
            im = im.resize((512, 512), Image.Resampling.BILINEAR)
        decoded_imgs.append(np.asarray(im, dtype=np.float32) / 255.0)

    loaded = []
    for mesh in gltf["meshes"]:
        prim = mesh["primitives"][0]
        pos = read_acc(prim["attributes"]["POSITION"]).astype(np.float32)
        nrm = read_acc(prim["attributes"]["NORMAL"]).astype(np.float32)
        uv = read_acc(prim["attributes"]["TEXCOORD_0"]).astype(np.float32)
        idx = read_acc(prim["indices"]).reshape(-1, 3)
        mat = gltf["materials"][prim["material"]]
        pbr = mat["pbrMetallicRoughness"]
        tex = decoded_imgs[gltf["textures"][pbr["baseColorTexture"]["index"]]["source"]] if "baseColorTexture" in pbr else None
        loaded.append({
            "name": mesh["name"], "pos": pos, "nrm": nrm, "uv": uv, "idx": idx,
            "color": np.array(pbr.get("baseColorFactor", [1, 1, 1, 1])[:3], dtype=np.float32),
            "rough": float(pbr.get("roughnessFactor", 0.5)),
            "metal": float(pbr.get("metallicFactor", 0.0)),
            "tex": tex,
        })
    return loaded


def render_ortho_view(meshes, yaw_deg, width=480, height=840, y_min=-0.05, y_max=1.56, x_center=0.0):
    bg = np.array([243.0, 237.0, 227.0], dtype=np.float32) / 255.0
    img = np.broadcast_to(bg, (height, width, 3)).copy()
    img = np.clip(img * np.linspace(1.02, 0.94, height, dtype=np.float32)[:, None, None], 0.0, 1.0)
    zbuf = np.full((height, width), -1e9, dtype=np.float32)

    rad = math.radians(yaw_deg)
    cy, sy = math.cos(rad), math.sin(rad)
    R = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)

    scale = height / (y_max - y_min)
    half_w = width * 0.5
    key_dir = normalize(np.array([0.45, 0.55, 0.70], dtype=np.float32))
    fill_dir = normalize(np.array([-0.65, 0.25, 0.55], dtype=np.float32))
    rim_dir = normalize(np.array([-0.30, 0.40, -0.85], dtype=np.float32))

    gy = int(round((y_max - 0.0) * scale))
    if 0 <= gy < height:
        img[gy, :, :] *= 0.86

    for m in meshes:
        P = m["pos"] @ R.T
        N = m["nrm"] @ R.T
        idx, uv = m["idx"], m["uv"]
        p0, p1, p2 = P[idx[:, 0]], P[idx[:, 1]], P[idx[:, 2]]
        sx0, sy0 = (p0[:, 0] - x_center) * scale + half_w, (y_max - p0[:, 1]) * scale
        sx1, sy1 = (p1[:, 0] - x_center) * scale + half_w, (y_max - p1[:, 1]) * scale
        sx2, sy2 = (p2[:, 0] - x_center) * scale + half_w, (y_max - p2[:, 1]) * scale

        area = (sx1 - sx0) * (sy2 - sy0) - (sx2 - sx0) * (sy1 - sy0)
        # Strict WebGL FrontSide backface culling: in screen space (x right, y down),
        # right-handed CCW outward triangles project to area < 0!
        valid = area < -0.15
        if not np.any(valid):
            continue

        vis_i = np.where(valid)[0]
        n0, n1, n2 = N[idx[vis_i, 0]], N[idx[vis_i, 1]], N[idx[vis_i, 2]]
        uv0, uv1, uv2 = uv[idx[vis_i, 0]], uv[idx[vis_i, 1]], uv[idx[vis_i, 2]]
        z0, z1, z2 = p0[vis_i, 2], p1[vis_i, 2], p2[vis_i, 2]
        x0v, y0v, x1v, y1v, x2v, y2v, areav = sx0[vis_i], sy0[vis_i], sx1[vis_i], sy1[vis_i], sx2[vis_i], sy2[vis_i], area[vis_i]

        x_min = np.maximum(0, np.floor(np.minimum(np.minimum(x0v, x1v), x2v)).astype(np.int32))
        x_max = np.minimum(width - 1, np.ceil(np.maximum(np.maximum(x0v, x1v), x2v)).astype(np.int32))
        y_min_b = np.maximum(0, np.floor(np.minimum(np.minimum(y0v, y1v), y2v)).astype(np.int32))
        y_max_b = np.minimum(height - 1, np.ceil(np.maximum(np.maximum(y0v, y1v), y2v)).astype(np.int32))

        tex = m["tex"]
        if tex is not None:
            th, tw, _ = tex.shape
        col = m["color"]
        spec_pow = 18.0 + (1.0 - m["rough"]) * 70.0
        spec_amp = 0.06 + (1.0 - m["rough"]) * 0.36 + m["metal"] * 0.35

        keep = (x_max >= x_min) & (y_max_b >= y_min_b)
        for k in np.where(keep)[0]:
            xa, xb, ya, yb = x_min[k], x_max[k], y_min_b[k], y_max_b[k]
            xs = np.arange(xa, xb + 1, dtype=np.float32) + 0.5
            ys_p = np.arange(ya, yb + 1, dtype=np.float32) + 0.5
            gx, gy_m = np.meshgrid(xs, ys_p)
            inv_a = 1.0 / areav[k]
            w0 = ((x1v[k] - gx) * (y2v[k] - gy_m) - (x2v[k] - gx) * (y1v[k] - gy_m)) * inv_a
            w1 = ((x2v[k] - gx) * (y0v[k] - gy_m) - (x0v[k] - gx) * (y2v[k] - gy_m)) * inv_a
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not np.any(inside):
                continue
            z_val = w0 * z0[k] + w1 * z1[k] + w2 * z2[k]
            zb_slice = zbuf[ya:yb + 1, xa:xb + 1]
            mask = inside & (z_val > zb_slice)
            if not np.any(mask):
                continue
            zb_slice[mask] = z_val[mask]
            mw0, mw1, mw2 = w0[mask], w1[mask], w2[mask]
            nn = mw0[:, None] * n0[k] + mw1[:, None] * n1[k] + mw2[:, None] * n2[k]
            nn = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-6)
            if tex is not None:
                muv = mw0[:, None] * uv0[k] + mw1[:, None] * uv1[k] + mw2[:, None] * uv2[k]
                tx_i = np.clip((muv[:, 0] % 1.0) * (tw - 1), 0, tw - 1).astype(np.int32)
                ty_i = np.clip((muv[:, 1] % 1.0) * (th - 1), 0, th - 1).astype(np.int32)
                alb = tex[ty_i, tx_i] * col
            else:
                alb = np.broadcast_to(col, (len(mw0), 3))

            nd_k = np.clip(nn @ key_dir, 0.0, 1.0)
            nd_f = np.clip(nn @ fill_dir, 0.0, 1.0)
            nd_r = np.clip(nn @ rim_dir, 0.0, 1.0)
            h_k = normalize(key_dir + np.array([0.0, 0.0, 1.0], dtype=np.float32))
            spec = np.power(np.clip(nn @ h_k, 0.0, 1.0), spec_pow) * spec_amp

            lit = (
                alb * (0.26 + 0.74 * nd_k[:, None] * np.array([1.03, 0.99, 0.95])
                       + 0.28 * nd_f[:, None] * np.array([0.96, 0.98, 1.04])
                       + 0.20 * nd_r[:, None] * np.array([1.05, 0.96, 0.90]))
                + spec[:, None] * (alb * m["metal"] + (1.0 - m["metal"]))
            )
            lit = lit / (lit + 0.35) * 1.24
            img[ya:yb + 1, xa:xb + 1][mask] = np.clip(lit, 0.0, 1.0)

    return (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)


def render_debug_sheets(glb_path):
    t0 = time.time()
    meshes = load_glb_for_preview(glb_path)

    views = [("FRONT (0°)", 0.0), ("3/4 VIEW (-34°)", -34.0), ("SIDE LEFT (-90°)", -90.0), ("BACK (180°)", 180.0)]
    sheet = Image.new("RGB", (480 * 4, 840), (243, 237, 227))
    for i, (label, yaw) in enumerate(views):
        im = Image.fromarray(render_ortho_view(meshes, yaw, width=480, height=840, y_min=-0.05, y_max=1.56))
        dr = ImageDraw.Draw(im)
        dr.rectangle([10, 10, 195, 36], fill=(32, 28, 26))
        dr.text((18, 16), label, fill=(245, 238, 228))
        sheet.paste(im, (i * 480, 0))
    out_preview = os.path.join(DEBUG_DIR, "body_preview.png")
    sheet.save(out_preview, optimize=True)

    crops = [
        ("UPPER TORSO / NECK / YOKE / LAPELS", 0.0, 0.96, 1.50, 0.0),
        ("UPPER 3/4 / SLEEVES / WATCH", -36.0, 0.94, 1.50, 0.02),
        ("JEANS HIPS / POCKETS / HANDS", 0.0, 0.56, 1.12, 0.0),
        ("BOOTS / KNEES / Y=0 GROUND", -22.0, -0.04, 0.56, -0.02),
    ]
    c_sheet = Image.new("RGB", (480 * 2, 560 * 2), (243, 237, 227))
    for idx, (label, yaw, ymin, ymax, xc) in enumerate(crops):
        im = Image.fromarray(render_ortho_view(meshes, yaw, width=480, height=560, y_min=ymin, y_max=ymax, x_center=xc))
        dr = ImageDraw.Draw(im)
        dr.rectangle([10, 10, 315, 36], fill=(32, 28, 26))
        dr.text((18, 16), label, fill=(245, 238, 228))
        c_sheet.paste(im, ((idx % 2) * 480, (idx // 2) * 560))
    c_sheet.save(os.path.join(DEBUG_DIR, "body_closeup.png"), optimize=True)
    print(f"[Preview] Rendered 4-view + close-up sheets in {time.time() - t0:.2f}s -> {out_preview}")


def main():
    t_start = time.time()
    print("=" * 72)
    # Strict WebGL-faithful backface culling in preview renderer (fn_z > 0.0!)
    # so any inverted normal would IMMEDIATELY show up as invisible in our self-check!
    print("LEONIDA v2 — BODY, STREETWEAR WARDROBE & 4K PBR/LUT/AO/RNM PIPELINE (PASS 5)")
    print("=" * 72)

    textures, glb_textures = generate_all_textures()
    (jeans_v, jeans_uv, jeans_f), (jhw_v, jhw_uv, jhw_f), (jeans_surf_v, jeans_surf_n) = build_continuous_jeans()
    (belt_v, belt_uv, belt_f), (buckle_v, buckle_uv, buckle_f) = build_belt()
    tank_v, tank_uv, tank_f = build_tank_top()
    (neck_v, neck_uv, neck_f), (gold_v, gold_uv, gold_f) = build_neck_chest_and_necklace()
    (jacket_v, jacket_uv, jacket_f), (jsilver_v, jsilver_uv, jsilver_f) = build_biker_jacket()
    (arms_v, arms_uv, arms_f), (watch_v, watch_uv, watch_f), (phone_v, phone_uv, phone_f), (screen_v, screen_uv, screen_f), phone_light_pos = build_arms_hands_watch_phone(jeans_surf_v, jeans_surf_n)
    (boot_l_v, boot_l_uv, boot_l_f), (boot_s_v, boot_s_uv, boot_s_f), (boot_h_v, boot_h_uv, boot_h_f) = build_combat_boots()

    brass_v, brass_uv, brass_f = merge_meshes([(jhw_v, jhw_uv, jhw_f), (buckle_v, buckle_uv, buckle_f)])

    boot_min_y = min(float(boot_l_v[:, 1].min()), float(boot_s_v[:, 1].min()))
    nt_pts = neck_v[np.abs(neck_v[:, 1] - NECK_SEAM_Y) < 1e-4]
    nt_cx = float(0.5 * (nt_pts[:, 0].min() + nt_pts[:, 0].max()))
    nt_cz = float(0.5 * (nt_pts[:, 2].min() + nt_pts[:, 2].max()))
    nt_rx = float(0.5 * (nt_pts[:, 0].max() - nt_pts[:, 0].min()))
    nt_rz = float(0.5 * (nt_pts[:, 2].max() - nt_pts[:, 2].min()))
    print(f"[Verify] Boot grounding min Y = {boot_min_y:.6f}m (target: 0.000000m)")
    print(f"[Verify] Neck seam @ Y={NECK_SEAM_Y:.3f}: center=({nt_cx:+.5f}, {NECK_SEAM_Y:.4f}, {nt_cz:+.5f}), rx={nt_rx:.5f}, rz={nt_rz:.5f}")
    assert abs(boot_min_y) < 1e-5
    assert abs(nt_rx - NECK_SEAM_RX) < 5e-4 and abs(nt_rz - NECK_SEAM_RZ) < 5e-4

    parts = [
        {"name": "NeckChestSkin",       "verts": neck_v,    "uvs": neck_uv,    "faces": neck_f,    "material": "BodySkin",        "weld_normals": True, "lock_neck_seam_normals": True},
        {"name": "ForearmsHandsSkin",   "verts": arms_v,    "uvs": arms_uv,    "faces": arms_f,    "material": "BodySkin",        "weld_normals": True},
        {"name": "GoldNecklace",        "verts": gold_v,    "uvs": gold_uv,    "faces": gold_f,    "material": "Gold18k"},
        {"name": "RibbedTankTop",       "verts": tank_v,    "uvs": tank_uv,    "faces": tank_f,    "material": "RibbedTank",      "weld_normals": True},
        {"name": "LeatherBikerJacket",  "verts": jacket_v,  "uvs": jacket_uv,  "faces": jacket_f,  "material": "BurgundyLeather"},
        {"name": "JacketSilverHardware","verts": jsilver_v, "uvs": jsilver_uv, "faces": jsilver_f, "material": "SilverMetal"},
        {"name": "ContinuousJeans",     "verts": jeans_v,   "uvs": jeans_uv,   "faces": jeans_f,   "material": "IndigoDenim",     "weld_normals": True},
        {"name": "LeatherBelt",         "verts": belt_v,    "uvs": belt_uv,    "faces": belt_f,    "material": "BrownBeltLeather","weld_normals": True},
        {"name": "BrassHardware",       "verts": brass_v,   "uvs": brass_uv,   "faces": brass_f,   "material": "BrushedBrass"},
        {"name": "CombatBootsUpper",    "verts": boot_l_v,  "uvs": boot_l_uv,  "faces": boot_l_f,  "material": "BlackBootLeather","weld_normals": True},
        {"name": "CombatBootsSole",     "verts": boot_s_v,  "uvs": boot_s_uv,  "faces": boot_s_f,  "material": "RubberSole"},
        {"name": "CombatBootsLaces",    "verts": boot_h_v,  "uvs": boot_h_uv,  "faces": boot_h_f,  "material": "BootLacesMetal"},
        {"name": "SportsWatch",         "verts": watch_v,   "uvs": watch_uv,   "faces": watch_f,   "material": "DarkWatch"},
        {"name": "SmartphoneChassis",   "verts": phone_v,   "uvs": phone_uv,   "faces": phone_f,   "material": "PhoneMetal"},
        {"name": "SmartphoneScreen",    "verts": screen_v,  "uvs": screen_uv,  "faces": screen_f,  "material": "PhoneScreen"},
    ]

    materials_spec = {
        "BodySkin": {
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "baseColorTexture": "body_skin_albedo",
            "normalTexture": "body_skin_normal", "normalScale": 0.40,
            "metallicRoughnessTexture": "body_skin_roughness",
            "metallicFactor": 0.0, "roughnessFactor": 1.0,
        },
        "RibbedTank": {
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "baseColorTexture": "wardrobe_tank_albedo",
            "normalTexture": "wardrobe_tank_normal", "normalScale": 1.38,
            "metallicRoughnessTexture": "wardrobe_tank_roughness",
            "metallicFactor": 0.0, "roughnessFactor": 1.0,
        },
        "BurgundyLeather": {
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "baseColorTexture": "wardrobe_leather_albedo",
            "normalTexture": "wardrobe_leather_normal", "normalScale": 1.15,
            "metallicRoughnessTexture": "wardrobe_leather_roughness",
            "metallicFactor": 0.0, "roughnessFactor": 1.0,
        },
        "IndigoDenim": {
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "baseColorTexture": "wardrobe_denim_albedo",
            "normalTexture": "wardrobe_denim_normal", "normalScale": 1.28,
            "metallicRoughnessTexture": "wardrobe_denim_roughness",
            "metallicFactor": 0.0, "roughnessFactor": 1.0,
        },
        "BrownBeltLeather": {
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "baseColorTexture": "wardrobe_belt_albedo",
            "normalTexture": "wardrobe_belt_normal", "normalScale": 0.78,
            "metallicRoughnessTexture": "wardrobe_belt_roughness",
            "metallicFactor": 0.0, "roughnessFactor": 1.0,
        },
        "BlackBootLeather": {
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "baseColorTexture": "wardrobe_boots_albedo",
            "normalTexture": "wardrobe_boots_normal", "normalScale": 0.85,
            "metallicRoughnessTexture": "wardrobe_boots_roughness",
            "metallicFactor": 0.0, "roughnessFactor": 1.0,
        },
        "RubberSole": {
            # True linear dark matte rubber (~#1d1d20 sRGB, rough rubber tread 0.88!)
            "baseColorFactor": [0.014, 0.014, 0.016, 1.0],
            "metallicFactor": 0.0, "roughnessFactor": 0.88,
        },
        "BootLacesMetal": {
            # Deep matte charcoal-black waxed cotton laces (~#19191c sRGB matching ref_01!)
            "baseColorFactor": [0.011, 0.011, 0.013, 1.0],
            "metallicFactor": 0.04, "roughnessFactor": 0.84,
        },
        "Gold18k": {
            # Rich warm 18k metallic gold (linear RGB — sparkles crisply on sun-kissed chest skin!)
            "baseColorFactor": [0.90, 0.60, 0.16, 1.0],
            "metallicFactor": 0.98, "roughnessFactor": 0.16,
        },
        "SilverMetal": {
            # Crisp satin silver biker snaps & zippers matching ref_02!
            "baseColorFactor": [0.62, 0.63, 0.66, 1.0],
            "metallicFactor": 0.92, "roughnessFactor": 0.24,
        },
        "BrushedBrass": {
            "baseColorFactor": [0.58, 0.39, 0.14, 1.0],
            "metallicFactor": 0.88, "roughnessFactor": 0.30,
        },
        "DarkWatch": {
            "baseColorFactor": [0.026, 0.028, 0.032, 1.0],
            "metallicFactor": 0.42, "roughnessFactor": 0.32,
        },
        "PhoneMetal": {
            "baseColorFactor": [0.022, 0.024, 0.028, 1.0],
            "metallicFactor": 0.45, "roughnessFactor": 0.46,
        },
        "PhoneScreen": {
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "baseColorTexture": "wardrobe_phone_screen",
            "emissiveTexture": "wardrobe_phone_screen",
            "emissiveFactor": [0.18, 0.24, 0.28],
            "metallicFactor": 0.04, "roughnessFactor": 0.18,
        },
    }

    total_verts = sum(len(p["verts"]) for p in parts)
    total_tris = sum(len(p["faces"]) for p in parts)
    glb_path = os.path.join(MODELS_DIR, "leonida_body.glb")
    glb_size = export_glb(parts, materials_spec, glb_textures, glb_path)
    print(f"[GLB] Exported {glb_path} ({glb_size / 1e6:.2f} MB) — {len(parts)} meshes, {total_verts:,} verts, {total_tris:,} tris")

    render_debug_sheets(glb_path)
    print(f"[Done] Total pipeline time: {time.time() - t_start:.2f}s")


if __name__ == "__main__":
    main()
