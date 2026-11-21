#!/usr/bin/env python3
"""
Leonida v2 — Hero Hard-Surface Vehicle & Streamline-Moderne Art Deco Prop Builder
Generates:
  - assets/models/muscle_car.glb      (1970s Metallic Sunset-Teal Muscle Car)
  - assets/models/art_deco_hotel.glb  (Curved Ocean Drive Art Deco Hotel + 3D Neon)
  - assets/debug/world_props_preview.png (4-panel shaded orthographic visual self-check)
"""

import json
import math
import os
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.interpolate import PchipInterpolator


ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "assets" / "models"
DEBUG_DIR = ROOT_DIR / "assets" / "debug"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
DEBUG_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Core Geometry & Spec-Compliant Binary glTF 2.0 Builder
# =============================================================================

class MeshPart:
    def __init__(self, name: str, material: str):
        self.name = name
        self.material = material
        self.verts = []   # list of (N, 3) float32
        self.norms = []   # list of (N, 3) float32
        self.uvs = []     # list of (N, 2) float32
        self.tris = []    # list of (M, 3) uint32
        self._vcount = 0

    def add_mesh(self, verts, tris, norms=None, uvs=None, flip=False):
        v = np.asarray(verts, dtype=np.float32)
        t = np.asarray(tris, dtype=np.uint32)
        if v.size == 0 or t.size == 0:
            return
        if flip:
            t = t[:, [0, 2, 1]]
        if norms is None:
            n = compute_vertex_normals(v, t)
        else:
            n = np.asarray(norms, dtype=np.float32)
            lens = np.linalg.norm(n, axis=1, keepdims=True)
            n = np.where(lens > 1e-8, n / np.maximum(lens, 1e-8), np.array([0, 1, 0], dtype=np.float32))
            if flip:
                n = -n
        if uvs is None:
            uv = np.stack([v[:, 0] * 0.5, v[:, 1] * 0.5], axis=1).astype(np.float32)
        else:
            uv = np.asarray(uvs, dtype=np.float32)

        self.verts.append(v)
        self.norms.append(n)
        self.uvs.append(uv)
        self.tris.append(t + np.uint32(self._vcount))
        self._vcount += len(v)

    def merged(self):
        if not self.verts:
            return None
        v = np.concatenate(self.verts, axis=0).astype(np.float32)
        n = np.concatenate(self.norms, axis=0).astype(np.float32)
        uv = np.concatenate(self.uvs, axis=0).astype(np.float32)
        t = np.concatenate(self.tris, axis=0).astype(np.uint32)
        return v, n, uv, t


def compute_vertex_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts, dtype=np.float64)
    np.add.at(vn, tris[:, 0], fn)
    np.add.at(vn, tris[:, 1], fn)
    np.add.at(vn, tris[:, 2], fn)
    lens = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = np.where(lens > 1e-9, vn / np.maximum(lens, 1e-9), np.array([0.0, 1.0, 0.0]))
    return vn.astype(np.float32)


def grid_to_mesh(P: np.ndarray, wrap_u=False, wrap_v=False, uv_scale=(1.0, 1.0), flip=False):
    """
    Convert structured surface grid P of shape (nu, nv, 3) into indexed triangle mesh.
    Winding: (i,j) -> (i+1,j) -> (i+1,j+1) and (i,j) -> (i+1,j+1) -> (i,j+1).
    """
    nu, nv, _ = P.shape
    verts = P.reshape(-1, 3).astype(np.float32)
    u_coords = np.linspace(0.0, uv_scale[0], nu, dtype=np.float32)
    v_coords = np.linspace(0.0, uv_scale[1], nv, dtype=np.float32)
    uu, vv = np.meshgrid(u_coords, v_coords, indexing="ij")
    uvs = np.stack([uu.ravel(), vv.ravel()], axis=1).astype(np.float32)

    i_end = nu if wrap_u else nu - 1
    j_end = nv if wrap_v else nv - 1
    ii = np.arange(i_end)
    jj = np.arange(j_end)
    I, J = np.meshgrid(ii, jj, indexing="ij")
    I0 = I.ravel()
    J0 = J.ravel()
    I1 = (I0 + 1) % nu
    J1 = (J0 + 1) % nv

    idx00 = I0 * nv + J0
    idx10 = I1 * nv + J0
    idx11 = I1 * nv + J1
    idx01 = I0 * nv + J1

    t1 = np.stack([idx00, idx10, idx11], axis=1)
    t2 = np.stack([idx00, idx11, idx01], axis=1)
    tris = np.concatenate([t1, t2], axis=0).astype(np.uint32)
    if flip:
        tris = tris[:, [0, 2, 1]]
    norms = compute_vertex_normals(verts, tris)
    return verts, tris, norms, uvs


def make_beveled_box(cx, cy, cz, sx, sy, sz, bevel=0.01):
    """Cleanly beveled rectangular prism (with flat crisp shading on faces)."""
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    b = min(bevel, hx * 0.35, hy * 0.35, hz * 0.35)
    # Build 6 faces + beveled edges using a 3-ring extruded profile along Z
    # Simpler high-quality approach: 6 crisp split faces if bevel <= 0, else rounded superellipsoid prism
    if b <= 1e-5:
        corners = np.array([
            [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
            [-hx, -hy,  hz], [hx, -hy,  hz], [hx, hy,  hz], [-hx, hy,  hz],
        ], dtype=np.float32) + np.array([cx, cy, cz], dtype=np.float32)
        faces = [
            ([4, 5, 6, 7], [0, 0, 1]),
            ([1, 0, 3, 2], [0, 0, -1]),
            ([5, 1, 2, 6], [1, 0, 0]),
            ([0, 4, 7, 3], [-1, 0, 0]),
            ([7, 6, 2, 3], [0, 1, 0]),
            ([0, 1, 5, 4], [0, -1, 0]),
        ]
        vs, ns, uvs, ts = [], [], [], []
        for idx4, nrm in faces:
            base = len(vs)
            for k, ci in enumerate(idx4):
                vs.append(corners[ci])
                ns.append(nrm)
                uvs.append([(k in (1, 2)), (k in (2, 3))])
            ts.append([base, base + 1, base + 2])
            ts.append([base, base + 2, base + 3])
        return np.array(vs, np.float32), np.array(ts, np.uint32), np.array(ns, np.float32), np.array(uvs, np.float32)

    # Rounded bevel box via smooth rounded-rectangle profile swept in Y with beveled caps
    def rounded_rect_2d(w, d, r, seg=4):
        pts = []
        hw, hd = w * 0.5 - r, d * 0.5 - r
        for cx0, cz0, a0 in [(hw, hd, 0), (-hw, hd, 0.5 * math.pi), (-hw, -hd, math.pi), (hw, -hd, 1.5 * math.pi)]:
            for k in range(seg + 1):
                a = a0 + (0.5 * math.pi) * k / seg
                pts.append((cx0 + r * math.cos(a), cz0 + r * math.sin(a)))
        return np.array(pts, dtype=np.float32)

    # Create rings along Y: bottom cap center -> bottom bevel -> top bevel -> top cap center
    y_rings = [
        (-hy, 0.0),
        (-hy, max(1e-4, 1.0 - b / max(hx, 1e-4))),
        (-hy + b * 0.35, max(1e-4, 1.0 - b * 0.35 / max(hx, 1e-4))),
        (-hy + b, 1.0),
        ( hy - b, 1.0),
        ( hy - b * 0.35, max(1e-4, 1.0 - b * 0.35 / max(hx, 1e-4))),
        ( hy, max(1e-4, 1.0 - b / max(hx, 1e-4))),
        ( hy, 0.0),
    ]
    base_prof = rounded_rect_2d(sx, sz, b, seg=3)
    M = len(base_prof)
    P = np.zeros((len(y_rings), M, 3), dtype=np.float32)
    for ri, (yr, sc) in enumerate(y_rings):
        # Shrink inset evenly by b rather than pure scaling so aspect stays clean
        inset = (1.0 - sc) * hx
        sx_r = max(1e-4, sx - 2 * inset)
        sz_r = max(1e-4, sz - 2 * inset)
        if sc == 0.0:
            P[ri, :, 0] = cx
            P[ri, :, 1] = cy + yr
            P[ri, :, 2] = cz
        else:
            prof_r = rounded_rect_2d(sx_r, sz_r, max(1e-4, b * min(1.0, sc)), seg=3)
            P[ri, :, 0] = cx + prof_r[:, 0]
            P[ri, :, 1] = cy + yr
            P[ri, :, 2] = cz + prof_r[:, 1]
    return grid_to_mesh(P, wrap_u=False, wrap_v=True, flip=False)


def make_revolved(profile_rz, axis="x", center=(0, 0, 0), segs=40, flip=False):
    """
    Revolve 2D profile [(r, a_coord), ...] around axis ('x', 'y', or 'z').
    For axis='x': (a_coord, r*cos(t), r*sin(t)).
    For axis='y': (r*cos(t), a_coord, r*sin(t)).
    For axis='z': (r*cos(t), r*sin(t), a_coord).
    """
    prof = np.asarray(profile_rz, dtype=np.float32)
    n_p = len(prof)
    angles = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False, dtype=np.float32)
    ca = np.cos(angles)
    sa = np.sin(angles)
    P = np.zeros((n_p, segs, 3), dtype=np.float32)
    cx, cy, cz = center
    for i, (r, a) in enumerate(prof):
        if axis == "x":
            P[i, :, 0] = cx + a
            P[i, :, 1] = cy + r * ca
            P[i, :, 2] = cz + r * sa
        elif axis == "y":
            P[i, :, 0] = cx + r * ca
            P[i, :, 1] = cy + a
            P[i, :, 2] = cz + r * sa
        else:
            P[i, :, 0] = cx + r * ca
            P[i, :, 1] = cy + r * sa
            P[i, :, 2] = cz + a
    return grid_to_mesh(P, wrap_u=False, wrap_v=True, flip=flip)


def make_tube(points, radius=0.015, radial_segs=10, closed=False, cap_ends=True):
    """Sweep a smooth circular tube along a 3D polyline using Parallel Transport frames."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 2:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint32), np.zeros((0, 3), np.float32), np.zeros((0, 2), np.float32)

    # Deduplicate consecutive identical points
    keep = [0]
    for i in range(1, len(pts)):
        if np.linalg.norm(pts[i] - pts[keep[-1]]) > 1e-6:
            keep.append(i)
    pts = pts[keep]
    if len(pts) < 2:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint32), np.zeros((0, 3), np.float32), np.zeros((0, 2), np.float32)

    N = len(pts)
    tangents = np.zeros_like(pts)
    for i in range(N):
        if closed:
            t = pts[(i + 1) % N] - pts[(i - 1) % N]
        elif i == 0:
            t = pts[1] - pts[0]
        elif i == N - 1:
            t = pts[-1] - pts[-2]
        else:
            t1 = pts[i] - pts[i - 1]
            t2 = pts[i + 1] - pts[i]
            t1 /= max(np.linalg.norm(t1), 1e-9)
            t2 /= max(np.linalg.norm(t2), 1e-9)
            t = t1 + t2
            if np.linalg.norm(t) < 1e-5:
                t = t2
        tangents[i] = t / max(np.linalg.norm(t), 1e-9)

    # Initial frame
    up = np.array([0.0, 1.0, 0.0]) if abs(tangents[0, 1]) < 0.92 else np.array([1.0, 0.0, 0.0])
    nrm = np.cross(tangents[0], up)
    nrm /= max(np.linalg.norm(nrm), 1e-9)
    binrm = np.cross(tangents[0], nrm)

    normals = np.zeros_like(pts)
    binormals = np.zeros_like(pts)
    normals[0] = nrm
    binormals[0] = binrm

    for i in range(1, N):
        t_prev = tangents[i - 1]
        t_curr = tangents[i]
        axis = np.cross(t_prev, t_curr)
        sin_a = np.linalg.norm(axis)
        cos_a = float(np.clip(np.dot(t_prev, t_curr), -1.0, 1.0))
        if sin_a > 1e-6:
            axis /= sin_a
            angle = math.atan2(sin_a, cos_a)
            # Rodrigues rotation
            c, s = math.cos(angle), math.sin(angle)
            v = normals[i - 1]
            nrm = v * c + np.cross(axis, v) * s + axis * np.dot(axis, v) * (1.0 - c)
        else:
            nrm = normals[i - 1]
        nrm -= tangents[i] * np.dot(nrm, tangents[i])
        nrm /= max(np.linalg.norm(nrm), 1e-9)
        normals[i] = nrm
        binormals[i] = np.cross(tangents[i], nrm)

    ang = np.linspace(0.0, 2.0 * math.pi, radial_segs, endpoint=False)
    ca = np.cos(ang)
    sa = np.sin(ang)

    rings = []
    if cap_ends and not closed:
        rings.append(np.tile(pts[0] - tangents[0] * (radius * 0.55), (radial_segs, 1)))
    for i in range(N):
        # Miter scale at sharp corners capped nicely
        r_eff = radius
        ring = pts[i][None, :] + r_eff * (ca[:, None] * normals[i][None, :] + sa[:, None] * binormals[i][None, :])
        rings.append(ring)
    if cap_ends and not closed:
        rings.append(np.tile(pts[-1] + tangents[-1] * (radius * 0.55), (radial_segs, 1)))

    P = np.stack(rings, axis=0).astype(np.float32)
    return grid_to_mesh(P, wrap_u=closed, wrap_v=True, flip=False)


def export_glb(filepath: Path, parts: list, material_defs: dict, scene_name: str):
    """Export list of MeshParts + PBR materials into a clean binary glTF 2.0 (.glb)."""
    bin_chunks = bytearray()
    buffer_views = []
    accessors = []
    meshes = []
    nodes = []

    mat_names = []
    materials_gltf = []
    extensions_used = set()

    def ensure_material(mname):
        if mname in mat_names:
            return mat_names.index(mname)
        mdef = material_defs[mname]
        mat = {
            "name": mname,
            "pbrMetallicRoughness": {
                "baseColorFactor": list(mdef.get("baseColorFactor", [0.8, 0.8, 0.8, 1.0])),
                "metallicFactor": float(mdef.get("metallicFactor", 0.0)),
                "roughnessFactor": float(mdef.get("roughnessFactor", 0.5)),
            },
            "doubleSided": bool(mdef.get("doubleSided", False)),
        }
        if "emissiveFactor" in mdef:
            mat["emissiveFactor"] = list(mdef["emissiveFactor"])
        if "alphaMode" in mdef:
            mat["alphaMode"] = mdef["alphaMode"]
        ext = {}
        if "emissiveStrength" in mdef:
            ext["KHR_materials_emissive_strength"] = {"emissiveStrength": float(mdef["emissiveStrength"])}
            extensions_used.add("KHR_materials_emissive_strength")
        if "clearcoat" in mdef:
            ext["KHR_materials_clearcoat"] = {
                "clearcoatFactor": float(mdef["clearcoat"]),
                "clearcoatRoughnessFactor": float(mdef.get("clearcoatRoughness", 0.08)),
            }
            extensions_used.add("KHR_materials_clearcoat")
        if ext:
            mat["extensions"] = ext
        idx = len(materials_gltf)
        mat_names.append(mname)
        materials_gltf.append(mat)
        return idx

    def append_buffer(data_bytes: bytes, target: int):
        # 4-byte align
        pad = (4 - (len(bin_chunks) % 4)) % 4
        if pad:
            bin_chunks.extend(b"\x00" * pad)
        offset = len(bin_chunks)
        bin_chunks.extend(data_bytes)
        bv_idx = len(buffer_views)
        buffer_views.append({
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": len(data_bytes),
            "target": target,
        })
        return bv_idx

    total_tris = 0
    total_verts = 0

    for part in parts:
        merged = part.merged()
        if merged is None:
            continue
        v, n, uv, t = merged
        # Sanitize NaNs
        v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        n = np.nan_to_num(n, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        uv = np.nan_to_num(uv, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        bv_v = append_buffer(v.tobytes(), 34962)
        acc_v = len(accessors)
        accessors.append({
            "bufferView": bv_v,
            "componentType": 5126,
            "count": int(len(v)),
            "type": "VEC3",
            "min": [float(x) for x in v.min(axis=0)],
            "max": [float(x) for x in v.max(axis=0)],
        })

        bv_n = append_buffer(n.tobytes(), 34962)
        acc_n = len(accessors)
        accessors.append({
            "bufferView": bv_n,
            "componentType": 5126,
            "count": int(len(n)),
            "type": "VEC3",
        })

        bv_uv = append_buffer(uv.tobytes(), 34962)
        acc_uv = len(accessors)
        accessors.append({
            "bufferView": bv_uv,
            "componentType": 5126,
            "count": int(len(uv)),
            "type": "VEC2",
        })

        idx_flat = t.ravel()
        if len(v) < 65535:
            idx_arr = idx_flat.astype(np.uint16)
            comp_type = 5123
        else:
            idx_arr = idx_flat.astype(np.uint32)
            comp_type = 5125
        bv_i = append_buffer(idx_arr.tobytes(), 34963)
        acc_i = len(accessors)
        accessors.append({
            "bufferView": bv_i,
            "componentType": comp_type,
            "count": int(len(idx_arr)),
            "type": "SCALAR",
        })

        mat_idx = ensure_material(part.material)
        mesh_idx = len(meshes)
        meshes.append({
            "name": part.name,
            "primitives": [{
                "attributes": {
                    "POSITION": acc_v,
                    "NORMAL": acc_n,
                    "TEXCOORD_0": acc_uv,
                },
                "indices": acc_i,
                "material": mat_idx,
                "mode": 4,
            }],
        })
        nodes.append({"name": part.name, "mesh": mesh_idx})
        total_tris += len(t)
        total_verts += len(v)

    # Pad binary buffer to 4-byte boundary
    pad_bin = (4 - (len(bin_chunks) % 4)) % 4
    if pad_bin:
        bin_chunks.extend(b"\x00" * pad_bin)

    gltf = {
        "asset": {"version": "2.0", "generator": "Leonida-v2-ViceCityWorld-Builder"},
        "scene": 0,
        "scenes": [{"name": scene_name, "nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials_gltf,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_chunks)}],
    }
    if extensions_used:
        gltf["extensionsUsed"] = sorted(extensions_used)

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    pad_json = (4 - (len(json_bytes) % 4)) % 4
    if pad_json:
        json_bytes += b" " * pad_json

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_chunks)
    header = struct.pack("<4sII", b"glTF", 2, total_len)
    chunk0 = struct.pack("<I4s", len(json_bytes), b"JSON") + json_bytes
    chunk1 = struct.pack("<I4s", len(bin_chunks), b"BIN\x00") + bytes(bin_chunks)

    with open(filepath, "wb") as f:
        f.write(header)
        f.write(chunk0)
        f.write(chunk1)

    return {
        "path": str(filepath),
        "bytes": total_len,
        "meshes": len(meshes),
        "triangles": total_tris,
        "vertices": total_verts,
    }


# =============================================================================
# HERO PROP 1: 1970s Metallic Sunset-Teal Muscle Car (Challenger R/T Inspired)
# =============================================================================

CAR_MATERIALS = {
    "CarBodyPaint": {
        "baseColorFactor": [0.055, 0.245, 0.305, 1.0],  # Rich sunset-teal linear
        "metallicFactor": 0.78,
        "roughnessFactor": 0.16,
        "clearcoat": 1.0,
        "clearcoatRoughness": 0.06,
        "doubleSided": True,
    },
    "CarChromeTrim": {
        "baseColorFactor": [0.88, 0.91, 0.94, 1.0],
        "metallicFactor": 0.97,
        "roughnessFactor": 0.07,
        "doubleSided": True,
    },
    "CarGrilleBlack": {
        "baseColorFactor": [0.028, 0.030, 0.036, 1.0],
        "metallicFactor": 0.25,
        "roughnessFactor": 0.62,
        "doubleSided": True,
    },
    "CarWheelWell": {
        "baseColorFactor": [0.016, 0.017, 0.020, 1.0],
        "metallicFactor": 0.08,
        "roughnessFactor": 0.88,
        "doubleSided": True,
    },
    "CarInteriorDark": {
        "baseColorFactor": [0.045, 0.042, 0.050, 1.0],
        "metallicFactor": 0.05,
        "roughnessFactor": 0.78,
        "doubleSided": True,
    },
    "CarWindshieldGlass": {
        "baseColorFactor": [0.07, 0.12, 0.16, 0.72],
        "metallicFactor": 0.15,
        "roughnessFactor": 0.04,
        "clearcoat": 1.0,
        "clearcoatRoughness": 0.03,
        "alphaMode": "BLEND",
        "doubleSided": True,
    },
    "CarHeadlightGlow": {
        "baseColorFactor": [1.0, 0.86, 0.50, 1.0],
        "metallicFactor": 0.0,
        "roughnessFactor": 0.10,
        "emissiveFactor": [1.0, 0.66, 0.18],
        "emissiveStrength": 5.8,
        "doubleSided": True,
    },
    "CarFogGlow": {
        "baseColorFactor": [1.0, 0.58, 0.10, 1.0],
        "metallicFactor": 0.0,
        "roughnessFactor": 0.14,
        "emissiveFactor": [1.0, 0.44, 0.04],
        "emissiveStrength": 5.2,
        "doubleSided": True,
    },
    "CarAmberMarker": {
        "baseColorFactor": [0.98, 0.44, 0.04, 1.0],
        "metallicFactor": 0.08,
        "roughnessFactor": 0.18,
        "emissiveFactor": [1.0, 0.36, 0.02],
        "emissiveStrength": 2.8,
    },
    "CarTailGlow": {
        "baseColorFactor": [0.95, 0.06, 0.08, 1.0],
        "metallicFactor": 0.05,
        "roughnessFactor": 0.18,
        "emissiveFactor": [1.0, 0.07, 0.09],
        "emissiveStrength": 4.4,
    },
    "CarTireRubber": {
        "baseColorFactor": [0.024, 0.025, 0.029, 1.0],
        "metallicFactor": 0.01,
        "roughnessFactor": 0.86,
        "doubleSided": True,
    },
    "CarRimChrome": {
        "baseColorFactor": [0.90, 0.92, 0.96, 1.0],
        "metallicFactor": 0.98,
        "roughnessFactor": 0.06,
        "doubleSided": True,
    },
    "CarRimDark": {
        "baseColorFactor": [0.035, 0.038, 0.044, 1.0],
        "metallicFactor": 0.45,
        "roughnessFactor": 0.42,
        "doubleSided": True,
    },
    "CarBrakeRotor": {
        "baseColorFactor": [0.42, 0.44, 0.47, 1.0],
        "metallicFactor": 0.85,
        "roughnessFactor": 0.36,
        "doubleSided": True,
    },
}


def build_muscle_car():
    """
    Build a genuinely sculpted curved 1970s muscle car (Challenger R/T silhouette):
      - Length: Z in [-2.36, +2.32] (4.68m), Front is +Z
      - Width:  X in [-0.95, +0.95] (1.90m)
      - Height: Y in [0.0000, 1.29] (tires touch exact Y = 0.0000!)
    """
    parts = {
        "body": MeshPart("CarBodyPaint", "CarBodyPaint"),
        "chrome": MeshPart("CarChromeTrim", "CarChromeTrim"),
        "grille": MeshPart("CarGrilleBlack", "CarGrilleBlack"),
        "wheelwell": MeshPart("CarWheelWell", "CarWheelWell"),
        "interior": MeshPart("CarInteriorDark", "CarInteriorDark"),
        "glass": MeshPart("CarWindshieldGlass", "CarWindshieldGlass"),
        "hl_glow": MeshPart("CarHeadlightGlow", "CarHeadlightGlow"),
        "fog_glow": MeshPart("CarFogGlow", "CarFogGlow"),
        "marker": MeshPart("CarAmberMarker", "CarAmberMarker"),
        "tail_glow": MeshPart("CarTailGlow", "CarTailGlow"),
        "tires": MeshPart("CarTireRubber", "CarTireRubber"),
        "rims": MeshPart("CarRimChrome", "CarRimChrome"),
        "rim_dark": MeshPart("CarRimDark", "CarRimDark"),
        "brakes": MeshPart("CarBrakeRotor", "CarBrakeRotor"),
    }

    # --- Longitudinal smooth splines (Z from rear -2.32 to front +2.30) ---
    z_knots = np.array([-2.32, -2.18, -1.75, -1.34, -0.82, -0.20, 0.45, 0.82, 1.40, 1.96, 2.22, 2.30])
    # Iconic Coke-bottle half-width at shoulder crease
    w_knots = np.array([ 0.89,  0.915, 0.945, 0.958, 0.930, 0.912, 0.918, 0.928, 0.948, 0.934, 0.910, 0.892])
    # Shoulder ridge height (kicks up dramatically over rear hip, long sleek flat-crowned front fender)
    ys_knots = np.array([0.855, 0.875, 0.915, 0.948, 0.928, 0.888, 0.892, 0.902, 0.888, 0.852, 0.826, 0.808])
    # Centerline height (hood crown -> cowl -> rear decklid -> subtle ducktail)
    yc_knots = np.array([0.875, 0.878, 0.908, 0.924, 0.922, 0.915, 0.918, 0.926, 0.905, 0.865, 0.834, 0.816])
    # Lower rocker height along length
    yr_knots = np.array([0.33,  0.30,  0.25,  0.22,  0.205, 0.200, 0.200, 0.205, 0.215, 0.235, 0.260, 0.285])

    sp_w = PchipInterpolator(z_knots, w_knots)
    sp_ys = PchipInterpolator(z_knots, ys_knots)
    sp_yc = PchipInterpolator(z_knots, yc_knots)
    sp_yr = PchipInterpolator(z_knots, yr_knots)

    # Wheel geometry constants (tires rest on exact Y = 0.0000)
    WHEEL_R = 0.340
    ARCH_R = 0.395
    Z_FRONT_W = 1.40
    Z_REAR_W = -1.36
    Y_WHEEL_C = WHEEL_R

    # Build dense Z sample vector with extra resolution around wheel arches & nose/tail
    z_list = np.unique(np.concatenate([
        np.linspace(-2.32, -1.80, 14),
        np.linspace(-1.80, -0.92, 34),  # rear wheel arch zone
        np.linspace(-0.92,  0.96, 26),  # door / cabin zone
        np.linspace( 0.96,  1.84, 34),  # front wheel arch zone
        np.linspace( 1.84,  2.30, 16),  # front nose zone
    ]))
    nz = len(z_list)

    def hood_scoop_bump(x_abs, z_val):
        """Dual raised Challenger R/T power-bulge scoops on the long hood."""
        if z_val < 0.82 or z_val > 2.08:
            return 0.0
        # Smooth longitudinal envelope from cowl (0.85) peaking near front scoop (1.92), dropping sharply at 2.02
        tz = (z_val - 0.84) / (1.96 - 0.84)
        if tz < 0.0:
            ez = 0.0
        elif tz <= 1.0:
            ez = math.sin(tz * math.pi * 0.5) ** 0.75 * (0.55 + 0.45 * tz)
        else:
            # Steep crisp front intake drop
            ez = max(0.0, 1.0 - ((z_val - 1.96) / 0.085) ** 2)
        # Dual lateral bulges centered at |x| = 0.30, width +/- 0.14
        dx = abs(x_abs - 0.30)
        if dx >= 0.155:
            ex = 0.0
        else:
            ex = 0.5 * (1.0 + math.cos(math.pi * dx / 0.155))
            ex = ex ** 0.8
        # Also subtle central power dome across hood |x| < 0.52
        dome = 0.014 * max(0.0, 1.0 - (x_abs / 0.56) ** 2) * max(0.0, math.sin(np.clip((z_val - 0.82) / 1.38, 0, 1) * math.pi))
        return 0.044 * ez * ex + dome

    # --- 1. UPPER DECK SURFACE (Hood, Fender Crowns, Rear Decklid) ---
    # u goes from -1.0 (right shoulder edge) to +1.0 (left shoulder edge)
    nu_top = 37
    u_top = np.linspace(-1.0, 1.0, nu_top)
    P_top = np.zeros((nz, nu_top, 3), dtype=np.float32)

    for iz, z in enumerate(z_list):
        w = float(sp_w(z))
        ys = float(sp_ys(z))
        yc = float(sp_yc(z))
        for iu, u in enumerate(u_top):
            ua = abs(u)
            x = u * w
            # Smooth cross-section from center crown -> gentle fender valley -> crowned fender shoulder -> rolled outer bevel
            if ua < 0.66:
                # Hood / trunk deck crown
                t = ua / 0.66
                y = yc - 0.018 * (t ** 2.2) + hood_scoop_bump(abs(x), z)
            elif ua < 0.84:
                # Fender top ridge (slightly proud above hood seam, classic 70s muscle fenders!)
                t = (ua - 0.66) / 0.18
                fender_crown = 0.012 * math.sin(t * math.pi)
                y_edge = yc - 0.018
                y = y_edge * (1.0 - t) + (ys + 0.012) * t + fender_crown
            else:
                # Smoothly rolled upper fender shoulder into vertical side crease
                t = (ua - 0.84) / 0.16
                y = (ys + 0.012) * math.cos(t * math.pi * 0.35) + (ys - 0.036) * (1.0 - math.cos(t * math.pi * 0.35))
                # Pull X subtly for rounded shoulder radius
                x = math.copysign(w * (0.84 + 0.16 * math.sin(t * math.pi * 0.5)), u)

            # Subtle forward brow dip at very front nose z > 2.18
            if z > 2.16:
                tf = (z - 2.16) / 0.14
                y -= 0.014 * (tf ** 2)
            # Subtle rear ducktail kick-up at z < -2.20
            if z < -2.18:
                tr = (-2.18 - z) / 0.14
                y += 0.018 * (tr ** 1.6) * (1.0 - 0.3 * ua)

            P_top[iz, iu] = (x, y, z)

    v, t, n, uv = grid_to_mesh(P_top, flip=True)
    # Metric world-space UVs (1 UV = 1.0m) so metallic pearl flake normal map is 100% uniform across hood & fenders!
    uv = np.stack([v[:, 2] * 1.0, v[:, 0] * 1.0], axis=1).astype(np.float32)
    parts["body"].add_mesh(v, t, n, uv)

    # Dual Hood Scoop Front Dark Intake Openings (recessed matte black slots)
    for sx_s in (-1.0, 1.0):
        bv, bt, bn, buv = make_beveled_box(sx_s * 0.30, 0.875, 1.985, 0.22, 0.036, 0.06, bevel=0.006)
        parts["grille"].add_mesh(bv, bt, bn, buv)
        # Thin chrome intake bezel around scoop mouth
        pts_sc = [
            (sx_s * 0.19, 0.858, 2.012), (sx_s * 0.41, 0.858, 2.012),
            (sx_s * 0.41, 0.892, 2.012), (sx_s * 0.19, 0.892, 2.012),
        ]
        tv, tt, tn, tuv = make_tube(pts_sc, radius=0.0055, radial_segs=6, closed=True)
        parts["chrome"].add_mesh(tv, tt, tn, tuv)

    # --- 2. LEFT & RIGHT SCULPTED SIDE PANELS WITH EXACT WHEEL-ARCH CUTOUTS ---
    nv_side = 16
    t_side = np.linspace(0.0, 1.0, nv_side)

    def wheel_arch_info(z):
        """Return (y_cutout, arch_flare_x) at longitudinal coordinate z."""
        y_cut = float(sp_yr(z))
        flare = 0.0
        for zw in (Z_FRONT_W, Z_REAR_W):
            dz = abs(z - zw)
            if dz < ARCH_R:
                y_arch = Y_WHEEL_C + math.sqrt(max(0.0, ARCH_R * ARCH_R - dz * dz))
                if y_arch > y_cut:
                    y_cut = y_arch
            # Smooth muscular fender flare halo around wheel arch
            if dz < ARCH_R + 0.16:
                u = dz / (ARCH_R + 0.16)
                flare = max(flare, 0.030 * (math.cos(u * math.pi * 0.5) ** 1.6))
        return y_cut, flare

    for side_sign in (-1.0, 1.0):
        P_side = np.zeros((nz, nv_side, 3), dtype=np.float32)
        for iz, z in enumerate(z_list):
            w = float(sp_w(z))
            # Match P_top outer shoulder edge vertex-for-vertex (zero seam gap!)
            iu_edge = (nu_top - 1) if side_sign > 0 else 0
            x_top_edge = float(P_top[iz, iu_edge, 0])
            ys_top = float(P_top[iz, iu_edge, 1])

            y_bot, flare = wheel_arch_info(z)
            y_bot = min(y_bot, ys_top - 0.065)

            for iv, tv_p in enumerate(t_side):
                # Smoothly interpolate from upper shoulder down to bottom arch/rocker edge
                y = ys_top * (1.0 - tv_p) + y_bot * tv_p
                # Authentic curved muscle-car tumblehome side bulge + tucked lower rocker
                mid_bulge = 0.042 * math.sin(tv_p * math.pi)
                rocker_tuck = -0.072 * (tv_p ** 2.3) * (1.0 - min(1.0, flare / 0.025) * 0.65)
                # Subtle horizontal body-side character line crease around tv_p = 0.34
                crease = 0.009 * math.exp(-((tv_p - 0.34) / 0.11) ** 2) * (1.0 - math.exp(-((tv_p) / 0.06) ** 2))
                # Arch lip roll-out smoothly starts at 0 at shoulder (tv_p=0) -> full flare at arch rim!
                lip_flare = flare * (tv_p ** 1.35)
                x = x_top_edge + side_sign * (mid_bulge + rocker_tuck + crease + lip_flare)
                P_side[iz, iv] = (x, y, z)

        v, t, n, uv = grid_to_mesh(P_side, flip=(side_sign < 0))
        uv = np.stack([v[:, 2] * 1.0, v[:, 1] * 1.0], axis=1).astype(np.float32)
        parts["body"].add_mesh(v, t, n, uv)

        # Chrome Wheel-Arch Trim Molding + Dark Recessed Wheel-Well Inner Liner
        for zw in (Z_FRONT_W, Z_REAR_W):
            arch_pts = []
            ang_a = np.linspace(-0.08 * math.pi, 1.08 * math.pi, 28)
            for a in ang_a:
                za = zw + ARCH_R * math.cos(a)
                ya = Y_WHEEL_C + ARCH_R * math.sin(a)
                if ya < 0.215:
                    ya = 0.215
                w_loc = float(sp_w(np.clip(za, -2.30, 2.28)))
                arch_pts.append((side_sign * (w_loc + 0.036), ya, za))
            tv, tt, tn, tuv = make_tube(arch_pts, radius=0.011, radial_segs=8, closed=False, cap_ends=True)
            parts["chrome"].add_mesh(tv, tt, tn, tuv)

            # Dark inner wheel-well drum housing (blocks see-through!)
            n_ang = 24
            ang_w = np.linspace(-0.05 * math.pi, 1.05 * math.pi, n_ang)
            P_well = np.zeros((2, n_ang, 3), dtype=np.float32)
            for k, a in enumerate(ang_w):
                za = zw + (ARCH_R - 0.008) * math.cos(a)
                ya = max(0.20, Y_WHEEL_C + (ARCH_R - 0.008) * math.sin(a))
                P_well[0, k] = (side_sign * 0.92, ya, za)
                P_well[1, k] = (side_sign * 0.50, ya, za)
            wv, wt, wn, wuv = grid_to_mesh(P_well, flip=(side_sign > 0))
            parts["wheelwell"].add_mesh(wv, wt, wn, wuv)
            # Inner flat bulkhead wall behind wheel
            bv, bt, bn, buv = make_beveled_box(side_sign * 0.52, 0.44, zw, 0.04, 0.54, 0.78, bevel=0.0)
            parts["wheelwell"].add_mesh(bv, bt, bn, buv)

        # Chrome Lower Rocker Sill Molding between wheels
        sill_pts = [
            (side_sign * 0.905, 0.225, Z_REAR_W + ARCH_R + 0.06),
            (side_sign * 0.890, 0.218, 0.0),
            (side_sign * 0.905, 0.225, Z_FRONT_W - ARCH_R - 0.06),
        ]
        tv, tt, tn, tuv = make_tube(sill_pts, radius=0.013, radial_segs=8, closed=False, cap_ends=True)
        parts["chrome"].add_mesh(tv, tt, tn, tuv)

        # Chrome Side Door Handle
        bv, bt, bn, buv = make_beveled_box(side_sign * 0.945, 0.805, -0.34, 0.028, 0.026, 0.14, bevel=0.007)
        parts["chrome"].add_mesh(bv, bt, bn, buv)

        # Side Amber Front Marker Light & Red Rear Marker Light (exact ref_03 placement!)
        bv, bt, bn, buv = make_beveled_box(side_sign * 0.935, 0.50, 1.94, 0.022, 0.042, 0.115, bevel=0.004)
        parts["chrome"].add_mesh(bv, bt, bn, buv)
        bv, bt, bn, buv = make_beveled_box(side_sign * 0.944, 0.50, 1.94, 0.014, 0.028, 0.095, bevel=0.002)
        parts["marker"].add_mesh(bv, bt, bn, buv)

        bv, bt, bn, buv = make_beveled_box(side_sign * 0.925, 0.52, -1.96, 0.022, 0.040, 0.11, bevel=0.004)
        parts["chrome"].add_mesh(bv, bt, bn, buv)
        bv, bt, bn, buv = make_beveled_box(side_sign * 0.934, 0.52, -1.96, 0.014, 0.026, 0.09, bevel=0.002)
        parts["tail_glow"].add_mesh(bv, bt, bn, buv)

    # Dark underbody chassis floor pan (cleanly tucked above lower rocker line!)
    bv, bt, bn, buv = make_beveled_box(0.0, 0.275, -0.02, 1.36, 0.055, 3.92, bevel=0.01)
    parts["wheelwell"].add_mesh(bv, bt, bn, buv)

    # --- 3. SCULPTED FRONT NOSE, RECESSED GRILLE BAY, QUAD HEADLIGHTS & CHROME BUMPER ---
    # Deep front grille surround bezel (body-colored outer frame curving smoothly forward)
    # Build curved front nose surround perimeter as swept rectangular ring from z=2.30 back to z=2.14
    n_arc = 10
    def rounded_nose_loop(hw, hh, r, cy_c, z_front, curve_z=0.055):
        pts = []
        corners = [
            ( hw - r, cy_c + hh - r, 0.0, 0.5 * math.pi),
            (-hw + r, cy_c + hh - r, 0.5 * math.pi, math.pi),
            (-hw + r, cy_c - hh + r, math.pi, 1.5 * math.pi),
            ( hw - r, cy_c - hh + r, 1.5 * math.pi, 2.0 * math.pi),
        ]
        for cx0, cy0, a0, a1 in corners:
            for k in range(n_arc):
                a = a0 + (a1 - a0) * k / n_arc
                x = cx0 + r * math.cos(a)
                y = cy0 + r * math.sin(a)
                # Subtle classic Challenger V-nose / curved front sweep
                z = z_front - curve_z * ((x / max(hw, 0.1)) ** 2)
                pts.append((x, y, z))
        return np.array(pts, dtype=np.float32)

    loop_outer_front = rounded_nose_loop(0.915, 0.172, 0.055, 0.658, 2.330, curve_z=0.068)
    loop_outer_back  = rounded_nose_loop(0.922, 0.178, 0.055, 0.658, 2.240, curve_z=0.062)
    loop_inner_front = rounded_nose_loop(0.858, 0.130, 0.036, 0.658, 2.318, curve_z=0.065)
    loop_inner_deep  = rounded_nose_loop(0.835, 0.122, 0.032, 0.658, 2.130, curve_z=0.055)

    P_nose_frame = np.stack([loop_outer_back, loop_outer_front, loop_inner_front, loop_inner_deep], axis=0)
    v, t, n, uv = grid_to_mesh(P_nose_frame, wrap_u=False, wrap_v=True, flip=False)
    uv = np.stack([v[:, 0] * 1.0, v[:, 1] * 1.0], axis=1).astype(np.float32)
    parts["body"].add_mesh(v, t, n, uv)

    # Bright chrome lip beading right along the front grille surround edge!
    tv, tt, tn, tuv = make_tube(loop_inner_front, radius=0.012, radial_segs=8, closed=True)
    parts["chrome"].add_mesh(tv, tt, tn, tuv)

    # Matte-black recessed grille backplate curving with the nose
    nx_g = 24
    ny_g = 8
    P_gb = np.zeros((ny_g, nx_g, 3), dtype=np.float32)
    for iy, y in enumerate(np.linspace(0.530, 0.785, ny_g)):
        for ix, x in enumerate(np.linspace(-0.845, 0.845, nx_g)):
            z = 2.135 - 0.055 * ((x / 0.855) ** 2)
            P_gb[iy, ix] = (x, y, z)
    v, t, n, uv = grid_to_mesh(P_gb, flip=False)
    parts["grille"].add_mesh(v, t, n, uv)

    # Center Chrome Inner Grille Frame + 6 Horizontal Matte Grille Louver Blades (exact ref_03!)
    center_g_loop = rounded_nose_loop(0.415, 0.086, 0.022, 0.660, 2.212, curve_z=0.016)
    tv, tt, tn, tuv = make_tube(center_g_loop, radius=0.009, radial_segs=7, closed=True)
    parts["chrome"].add_mesh(tv, tt, tn, tuv)
    for slat_y in np.linspace(0.598, 0.722, 6):
        slat_pts = [(x, slat_y, 2.186 - 0.016 * ((x / 0.415) ** 2)) for x in np.linspace(-0.405, 0.405, 11)]
        tv, tt, tn, tuv = make_tube(slat_pts, radius=0.0065, radial_segs=6, closed=False, cap_ends=True)
        parts["grille"].add_mesh(tv, tt, tn, tuv)

    # QUAD CIRCULAR HEADLIGHTS (2 pairs recessed inside black grille bay!)
    hl_xs = [-0.742, -0.548, 0.548, 0.742]
    for hx in hl_xs:
        hz = 2.185 - 0.055 * ((hx / 0.855) ** 2)
        hy = 0.660
        # Chrome outer cylindrical bezel ring
        bezel_prof = [
            (0.092, -0.025),
            (0.092,  0.036),
            (0.082,  0.044),
            (0.078,  0.018),
            (0.076, -0.025),
        ]
        rv, rt, rn, ruv = make_revolved(bezel_prof, axis="z", center=(hx, hy, hz), segs=28, flip=True)
        parts["chrome"].add_mesh(rv, rt, rn, ruv)

        # Warm amber-gold glowing parabolic inner reflector & lens dome
        glow_prof = [
            (0.001,  0.034),
            (0.036,  0.031),
            (0.064,  0.023),
            (0.079,  0.008),
            (0.079, -0.010),
        ]
        gv, gt, gn, guv = make_revolved(glow_prof, axis="z", center=(hx, hy, hz), segs=24, flip=False)
        parts["hl_glow"].add_mesh(gv, gt, gn, guv)

    # SCULPTED CURVED CHROME FRONT BUMPER (wraps smoothly around front fender corners!)
    # Build bumper centerline curve sweeping from right fender corner -> nose -> left fender corner
    n_bmp = 42
    bmp_t = np.linspace(-1.0, 1.0, n_bmp)
    bmp_pts = []
    for tb in bmp_t:
        at = abs(tb)
        if at <= 0.84:
            u = tb / 0.84
            x = u * 0.935
            z = 2.355 - 0.095 * (abs(u) ** 2.2)
        else:
            # Wrap cleanly around corner back along fender side
            tw = (at - 0.84) / 0.16
            x = math.copysign(0.935 + 0.024 * math.sin(tw * math.pi * 0.5), tb)
            z = 2.260 - 0.21 * tw
        bmp_pts.append((x, 0.478, z))
    # Extrude C-channel bumper cross-section along bmp_pts
    bmp_prof_yz = [(-0.045, -0.052), (-0.010, -0.055), (0.042, -0.040), (0.052, 0.0), (0.042, 0.040), (-0.010, 0.055), (-0.045, 0.052)]
    # Swept custom cross-section
    bmp_arr = np.array(bmp_pts, dtype=np.float64)
    P_bmp = np.zeros((n_bmp, len(bmp_prof_yz), 3), dtype=np.float32)
    for i in range(n_bmp):
        t_vec = bmp_arr[min(n_bmp - 1, i + 1)] - bmp_arr[max(0, i - 1)]
        t_vec[1] = 0.0
        t_vec /= max(np.linalg.norm(t_vec), 1e-9)
        # Outward horizontal normal pointing toward +Z / +/-X
        out_n = np.array([-t_vec[2], 0.0, t_vec[0]])
        if out_n[2] < -0.5 and abs(bmp_arr[i, 0]) < 0.5:
            out_n = -out_n
        for j, (out_d, dy) in enumerate(bmp_prof_yz):
            P_bmp[i, j] = bmp_arr[i] + out_n * out_d + np.array([0.0, dy, 0.0])
    v, t, n, uv = grid_to_mesh(P_bmp, wrap_u=False, wrap_v=True, flip=False)
    parts["chrome"].add_mesh(v, t, n, uv)

    # SCULPTED LOWER FRONT VALANCE / APRON (curved teal lower chin below bumper!)
    n_val_x = 28
    n_val_y = 8
    P_val = np.zeros((n_val_y, n_val_x, 3), dtype=np.float32)
    for iy, tv_y in enumerate(np.linspace(0.0, 1.0, n_val_y)):
        y = 0.465 * (1.0 - tv_y) + 0.245 * tv_y
        z_tuck = -0.175 * (tv_y ** 1.35)
        w_tuck = 1.0 - 0.065 * tv_y
        for ix, ux in enumerate(np.linspace(-1.0, 1.0, n_val_x)):
            x = ux * 0.915 * w_tuck
            z = 2.275 - 0.145 * (abs(ux) ** 2.2) + z_tuck
            P_val[iy, ix] = (x, y, z)
    v, t, n, uv = grid_to_mesh(P_val, flip=True)
    uv = np.stack([v[:, 0] * 1.0, v[:, 1] * 1.0], axis=1).astype(np.float32)
    parts["body"].add_mesh(v, t, n, uv)

    # Twin Recessed Lower Warm-Amber Fog / Turn Lamps proudly visible in front valance (exact ref_03!)
    for fx_s in (-1.0, 1.0):
        fx = fx_s * 0.56
        fy = 0.342
        fz_val = 2.275 - 0.145 * ((0.56 / 0.915) ** 2.2) - 0.088
        # Dark recessed pocket housing sitting cleanly flush on valance face
        bv, bt, bn, buv = make_beveled_box(fx, fy, fz_val + 0.012, 0.185, 0.082, 0.052, bevel=0.014)
        parts["grille"].add_mesh(bv, bt, bn, buv)
        # Glowing warm-amber oval fog/turn lamp lens clearly visible from front 3/4!
        fog_prof = [(0.001, 0.038), (0.032, 0.032), (0.048, 0.012), (0.048, -0.006)]
        gv, gt, gn, guv = make_revolved(fog_prof, axis="z", center=(fx, fy, fz_val + 0.018), segs=20, flip=False)
        gv[:, 0] = fx + (gv[:, 0] - fx) * 1.55
        parts["fog_glow"].add_mesh(gv, gt, gn, guv)

    # --- 4. SCULPTED FASTBACK COUPE GREENHOUSE (Windshield, Curved Roof, A/C Pillars, Side Glass) ---
    # Roof outer surface (smooth crowned coupe top)
    nz_rf = 18
    nx_rf = 18
    z_rf_knots = np.array([-0.92, -0.55, -0.15, 0.22])
    w_rf_knots = np.array([ 0.625, 0.655, 0.650, 0.618])
    y_rf_knots = np.array([ 1.245, 1.288, 1.298, 1.265])
    sp_wrf = PchipInterpolator(z_rf_knots, w_rf_knots)
    sp_yrf = PchipInterpolator(z_rf_knots, y_rf_knots)

    P_roof = np.zeros((nz_rf, nx_rf, 3), dtype=np.float32)
    z_rf_vec = np.linspace(-0.92, 0.22, nz_rf)
    for iz, z in enumerate(z_rf_vec):
        wr = float(sp_wrf(z))
        yr = float(sp_yrf(z))
        for ix, ux in enumerate(np.linspace(-1.0, 1.0, nx_rf)):
            x = ux * wr
            # Smooth lateral roof crown arch
            y = yr - 0.036 * (abs(ux) ** 2.2)
            P_roof[iz, ix] = (x, y, z)
    v, t, n, uv = grid_to_mesh(P_roof, flip=True)
    uv = np.stack([v[:, 2] * 1.0, v[:, 0] * 1.0], axis=1).astype(np.float32)
    parts["body"].add_mesh(v, t, n, uv)

    # Raked Curved Windshield Glass + Chrome Trim Surround
    P_ws = np.zeros((10, 22, 3), dtype=np.float32)
    for it, tv_w in enumerate(np.linspace(0.0, 1.0, 10)):
        # Bottom cowl (tv_w=0) -> Roof header (tv_w=1)
        z_mid = 0.775 * (1.0 - tv_w) + 0.215 * tv_w
        y_mid = 0.910 * (1.0 - tv_w) + 1.262 * tv_w
        w_ws = 0.745 * (1.0 - tv_w) + 0.612 * tv_w
        for ix, ux in enumerate(np.linspace(-1.0, 1.0, 22)):
            x = ux * w_ws
            # Wrap-around curved windshield glass bow
            z = z_mid - 0.068 * (ux ** 2.0)
            y = y_mid - 0.028 * (ux ** 2.0) * (0.4 + 0.6 * tv_w)
            P_ws[it, ix] = (x, y, z)
    v, t, n, uv = grid_to_mesh(P_ws, flip=False)
    parts["glass"].add_mesh(v, t, n, uv)

    # Chrome windshield surround frame (top, bottom, left, right)
    ws_perim = np.concatenate([P_ws[0, :], P_ws[1:, -1], P_ws[-1, -2::-1], P_ws[-2:0:-1, 0]], axis=0)
    tv, tt, tn, tuv = make_tube(ws_perim, radius=0.011, radial_segs=7, closed=True)
    parts["chrome"].add_mesh(tv, tt, tn, tuv)

    # Sculpted A-Pillars & Muscular Fastback C-Pillars + Chrome Drip Rail + Side Glass + Mirrors
    for sgn in (-1.0, 1.0):
        # A-pillar sculpted strut
        ap_pts = [
            (sgn * 0.765, 0.895, 0.715),
            (sgn * 0.700, 1.085, 0.445),
            (sgn * 0.625, 1.235, 0.195),
        ]
        tv, tt, tn, tuv = make_tube(ap_pts, radius=0.026, radial_segs=8, closed=False, cap_ends=True)
        parts["body"].add_mesh(tv, tt, tn, tuv)

        # Wide muscular 1970 Challenger fastback C-pillar lofted sail panel!
        P_cp = np.zeros((10, 6, 3), dtype=np.float32)
        for it, tv_c in enumerate(np.linspace(0.0, 1.0, 10)):
            # From roof rear edge down to rear quarter deck
            y_c = 1.215 * (1.0 - tv_c) + 0.915 * tv_c
            x_outer = sgn * (0.628 * (1.0 - tv_c) + 0.835 * tv_c + 0.022 * math.sin(tv_c * math.pi))
            z_front = -0.62 * (1.0 - tv_c) + (-0.98) * tv_c
            z_rear  = -0.92 * (1.0 - tv_c) + (-1.54) * tv_c
            for iu, u_c in enumerate(np.linspace(0.0, 1.0, 6)):
                z = z_front * (1.0 - u_c) + z_rear * u_c
                # Slight outer convex curvature across C-pillar sail width
                x = x_outer - sgn * 0.025 * (u_c ** 1.6)
                P_cp[it, iu] = (x, y_c, z)
        v, t, n, uv = grid_to_mesh(P_cp, flip=(sgn > 0))
        uv = np.stack([v[:, 2] * 1.0, v[:, 1] * 1.0], axis=1).astype(np.float32)
        parts["body"].add_mesh(v, t, n, uv)

        # Recessed Side Window Glass (between A-pillar and C-pillar)
        P_sw = np.zeros((8, 10, 3), dtype=np.float32)
        for it, tv_s in enumerate(np.linspace(0.0, 1.0, 8)):
            y_s = 0.895 * (1.0 - tv_s) + 1.235 * tv_s
            x_s = sgn * (0.785 * (1.0 - tv_s) + 0.625 * tv_s + 0.024 * math.sin(tv_s * math.pi))
            z_f = 0.695 * (1.0 - tv_s) + 0.195 * tv_s
            z_r = -0.98 * (1.0 - tv_s) + (-0.64) * tv_s
            for iz, uz in enumerate(np.linspace(0.0, 1.0, 10)):
                P_sw[it, iz] = (x_s, y_s, z_f * (1.0 - uz) + z_r * uz)
        v, t, n, uv = grid_to_mesh(P_sw, flip=(sgn < 0))
        parts["glass"].add_mesh(v, t, n, uv)

        # Chrome Roofline Drip-Rail Trim & Beltline Window Molding
        drip_pts = [
            (sgn * 0.77, 0.905, 0.71),
            (sgn * 0.635, 1.245, 0.20),
            (sgn * 0.655, 1.262, -0.25),
            (sgn * 0.640, 1.232, -0.78),
        ]
        tv, tt, tn, tuv = make_tube(drip_pts, radius=0.009, radial_segs=7, closed=False, cap_ends=True)
        parts["chrome"].add_mesh(tv, tt, tn, tuv)

        belt_pts = [
            (sgn * 0.81, 0.895, 0.72),
            (sgn * 0.80, 0.892, 0.0),
            (sgn * 0.82, 0.915, -0.98),
        ]
        tv, tt, tn, tuv = make_tube(belt_pts, radius=0.009, radial_segs=7, closed=False, cap_ends=True)
        parts["chrome"].add_mesh(tv, tt, tn, tuv)

        # Chrome Bullet/Sport Wing Mirror on door shoulder
        stalk = [(sgn * 0.87, 0.885, 0.50), (sgn * 0.94, 0.945, 0.48), (sgn * 0.99, 0.960, 0.46)]
        tv, tt, tn, tuv = make_tube(stalk, radius=0.011, radial_segs=7)
        parts["chrome"].add_mesh(tv, tt, tn, tuv)
        mir_prof = [(0.001, 0.045), (0.028, 0.032), (0.042, 0.005), (0.040, -0.040), (0.001, -0.042)]
        rv, rt, rn, ruv = make_revolved(mir_prof, axis="z", center=(sgn * 1.005, 0.968, 0.46), segs=16)
        rv[:, 0] = sgn * 1.005 + (rv[:, 0] - sgn * 1.005) * 1.35
        parts["chrome"].add_mesh(rv, rt, rn, ruv)

    # Rear Fastback Window Glass
    P_rw = np.zeros((8, 16, 3), dtype=np.float32)
    for it, tv_r in enumerate(np.linspace(0.0, 1.0, 8)):
        z_r = -0.90 * (1.0 - tv_r) + (-1.48) * tv_r
        y_r = 1.225 * (1.0 - tv_r) + 0.925 * tv_r
        w_r = 0.60 * (1.0 - tv_r) + 0.72 * tv_r
        for ix, ux in enumerate(np.linspace(-1.0, 1.0, 16)):
            P_rw[it, ix] = (ux * w_r, y_r - 0.020 * (ux ** 2), z_r + 0.035 * (ux ** 2))
    v, t, n, uv = grid_to_mesh(P_rw, flip=False)
    parts["glass"].add_mesh(v, t, n, uv)

    # Dark Interior Cabin Silhouette (Dashboard, Seats, Headrests, Steering Wheel)
    bv, bt, bn, buv = make_beveled_box(0.0, 0.85, 0.46, 1.42, 0.24, 0.42, bevel=0.04)
    parts["interior"].add_mesh(bv, bt, bn, buv)
    for sx_seat in (-0.36, 0.36):
        bv, bt, bn, buv = make_beveled_box(sx_seat, 0.78, -0.22, 0.46, 0.56, 0.16, bevel=0.04)
        parts["interior"].add_mesh(bv, bt, bn, buv)
        bv, bt, bn, buv = make_beveled_box(sx_seat, 1.07, -0.26, 0.24, 0.16, 0.11, bevel=0.035)
        parts["interior"].add_mesh(bv, bt, bn, buv)
    # Steering wheel on driver side (+X_local = driver's left when facing +Z!)
    sw_ang = np.linspace(0.0, 2.0 * math.pi, 22, endpoint=False)
    sw_pts = [(0.36 + 0.165 * math.cos(a), 0.91 + 0.155 * math.sin(a), 0.24 + 0.055 * math.sin(a)) for a in sw_ang]
    tv, tt, tn, tuv = make_tube(sw_pts, radius=0.015, radial_segs=7, closed=True)
    parts["interior"].add_mesh(tv, tt, tn, tuv)

    # --- 5. FULL SCULPTED REAR TAIL PANEL, TAILLIGHTS, REAR BUMPER & DUAL EXHAUST ---
    # Rear matte-black Challenger taillight panel
    P_rb = np.zeros((8, 20, 3), dtype=np.float32)
    for iy, y in enumerate(np.linspace(0.50, 0.84, 8)):
        for ix, x in enumerate(np.linspace(-0.88, 0.88, 20)):
            z = -2.315 + 0.035 * ((x / 0.88) ** 2)
            P_rb[iy, ix] = (x, y, z)
    v, t, n, uv = grid_to_mesh(P_rb, flip=True)
    parts["grille"].add_mesh(v, t, n, uv)

    # Iconic wide crimson Challenger taillights + chrome divider bezel
    for tx_s in (-1.0, 1.0):
        bv, bt, bn, buv = make_beveled_box(tx_s * 0.46, 0.675, -2.318, 0.68, 0.115, 0.032, bevel=0.010)
        parts["tail_glow"].add_mesh(bv, bt, bn, buv)
        # Chrome frame around rear taillight panel
        tl_loop = [
            (tx_s * 0.11, 0.61, -2.332), (tx_s * 0.81, 0.61, -2.310),
            (tx_s * 0.81, 0.74, -2.310), (tx_s * 0.11, 0.74, -2.332),
        ]
        tv, tt, tn, tuv = make_tube(tl_loop, radius=0.009, radial_segs=6, closed=True)
        parts["chrome"].add_mesh(tv, tt, tn, tuv)

    # Wrap-around Chrome Rear Bumper
    rbmp_pts = []
    for tb in np.linspace(-1.0, 1.0, 34):
        at = abs(tb)
        if at <= 0.85:
            u = tb / 0.85
            rbmp_pts.append((u * 0.915, 0.455, -2.385 + 0.065 * (abs(u) ** 2.2)))
        else:
            tw = (at - 0.85) / 0.15
            rbmp_pts.append((math.copysign(0.915 + 0.02 * tw, tb), 0.455, -2.320 + 0.22 * tw))
    tv, tt, tn, tuv = make_tube(rbmp_pts, radius=0.052, radial_segs=10, closed=False, cap_ends=True)
    parts["chrome"].add_mesh(tv, tt, tn, tuv)

    # Rear lower teal valance & dual chrome exhaust tips
    bv, bt, bn, buv = make_beveled_box(0.0, 0.34, -2.26, 1.72, 0.18, 0.14, bevel=0.03)
    parts["body"].add_mesh(bv, bt, bn, buv)
    for ex_s in (-1.0, 1.0):
        ex_prof = [(0.038, 0.0), (0.042, 0.02), (0.042, -0.18), (0.034, -0.18), (0.034, 0.0)]
        rv, rt, rn, ruv = make_revolved(ex_prof, axis="z", center=(ex_s * 0.46, 0.235, -2.24), segs=16)
        parts["chrome"].add_mesh(rv, rt, rn, ruv)

    # --- 6. FOUR DEEP-DISH 5-SPOKE CHROME MUSCLE WHEELS (exact Y_min = 0.0000!) ---
    wheel_specs = [
        (+0.825, Y_WHEEL_C, Z_FRONT_W, +1.0, -4.0),  # Front-Left (driver side, hero wheel in ref_03!)
        (-0.825, Y_WHEEL_C, Z_FRONT_W, -1.0, -4.0),  # Front-Right
        (+0.835, Y_WHEEL_C, Z_REAR_W,  +1.0,  0.0),  # Rear-Left
        (-0.835, Y_WHEEL_C, Z_REAR_W,  -1.0,  0.0),  # Rear-Right
    ]

    for wx, wy, wz, side_s, steer_deg in wheel_specs:
        steer_rad = math.radians(steer_deg)
        cs, sn = math.cos(steer_rad), math.sin(steer_rad)

        def xform_wheel(v_arr, n_arr):
            # Rotate local wheel around its center Y axis by steer_rad, then translate to (wx, wy, wz)
            v_out = v_arr.copy()
            n_out = n_arr.copy()
            vx, vz = v_arr[:, 0], v_arr[:, 2]
            v_out[:, 0] = vx * cs + vz * sn + wx
            v_out[:, 1] = v_arr[:, 1] + wy
            v_out[:, 2] = -vx * sn + vz * cs + wz
            nx, nz_n = n_arr[:, 0], n_arr[:, 2]
            n_out[:, 0] = nx * cs + nz_n * sn
            n_out[:, 2] = -nx * sn + nz_n * cs
            return v_out, n_out

        # Tire revolved profile around X axis (outer R = EXACT 0.3400 -> min_y = 0.0000!)
        # Profile (r, x_local) with rounded muscular sidewall bulge & subtle circumferential tread ribs
        half_w = 0.132
        tire_prof = [
            (0.210, -half_w * 0.88),
            (0.242, -half_w * 0.96),
            (0.285, -half_w * 1.03),
            (0.320, -half_w * 0.98),
            (0.337, -half_w * 0.82),
            (0.3400, -half_w * 0.56),
            (0.3355, -half_w * 0.44),  # tread groove
            (0.3400, -half_w * 0.34),
            (0.3400, -half_w * 0.08),
            (0.3355,  0.0),            # center tread groove
            (0.3400,  half_w * 0.08),
            (0.3400,  half_w * 0.34),
            (0.3355,  half_w * 0.44),  # tread groove
            (0.3400,  half_w * 0.56),
            (0.337,   half_w * 0.82),
            (0.320,   half_w * 0.98),
            (0.285,   half_w * 1.03),
            (0.242,   half_w * 0.96),
            (0.210,   half_w * 0.88),
        ]
        rv, rt, rn, ruv = make_revolved(tire_prof, axis="x", center=(0, 0, 0), segs=44, flip=True)
        rv, rn = xform_wheel(rv, rn)
        parts["tires"].add_mesh(rv, rt, rn, ruv)

        # Deep-dish stepped polished chrome outer barrel lip (facing outward = side_s!)
        s = side_s
        rim_prof = [
            (0.216, s * 0.118),
            (0.218, s * 0.125),
            (0.205, s * 0.122),
            (0.198, s * 0.095),
            (0.194, s * 0.052),
            (0.186, s * 0.042),
            (0.186, -s * 0.105),
            (0.212, -s * 0.112),
        ]
        rv, rt, rn, ruv = make_revolved(rim_prof, axis="x", center=(0, 0, 0), segs=36, flip=(s < 0))
        rv, rn = xform_wheel(rv, rn)
        parts["rims"].add_mesh(rv, rt, rn, ruv)

        # Dark recessed backing spider ring behind the 5 chrome spokes
        dark_prof = [
            (0.062, s * 0.036),
            (0.188, s * 0.036),
            (0.188, s * 0.022),
            (0.062, s * 0.022),
        ]
        rv, rt, rn, ruv = make_revolved(dark_prof, axis="x", center=(0, 0, 0), segs=28, flip=(s < 0))
        rv, rn = xform_wheel(rv, rn)
        parts["rim_dark"].add_mesh(rv, rt, rn, ruv)

        # Iconic 5-Spoke Sculpted Tapered Chrome Muscle Spokes (Magnum 500 / Cragar S/S style!)
        for k_sp in range(5):
            ang_sp = k_sp * (2.0 * math.pi / 5.0) + 0.18
            ca, sa = math.cos(ang_sp), math.sin(ang_sp)
            # Perpendicular tangent in YZ plane
            ta_y, ta_z = -sa, ca
            # Tapered 3D faceted chrome spoke from hub (r=0.055) out to dish barrel (r=0.194)
            r_steps = np.linspace(0.052, 0.194, 6)
            w_steps = np.array([0.024, 0.026, 0.023, 0.019, 0.017, 0.022])
            x_front = np.array([0.068, 0.064, 0.057, 0.050, 0.046, 0.045]) * s
            x_back  = np.array([0.036, 0.036, 0.035, 0.034, 0.034, 0.034]) * s
            P_sp = np.zeros((6, 6, 3), dtype=np.float32)
            for ri in range(6):
                r_val = r_steps[ri]
                hw_s = w_steps[ri]
                cy_s, cz_s = r_val * ca, r_val * sa
                xf, xb = x_front[ri], x_back[ri]
                # Crowned chrome spoke cross-section (beveled top ridge catches sharp highlights!)
                prof_s = [
                    (xb, -hw_s),
                    (xf - 0.005 * s, -hw_s * 0.85),
                    (xf + 0.004 * s,  0.0),
                    (xf - 0.005 * s,  hw_s * 0.85),
                    (xb,  hw_s),
                    (xb,  0.0),
                ]
                for pj, (px_s, pw_s) in enumerate(prof_s):
                    P_sp[ri, pj] = (px_s, cy_s + ta_y * pw_s, cz_s + ta_z * pw_s)
            sv, st, sn_v, suv = grid_to_mesh(P_sp, wrap_u=False, wrap_v=True, flip=(s < 0))
            sv, sn_v = xform_wheel(sv, sn_v)
            parts["rims"].add_mesh(sv, st, sn_v, suv)

        # Center Chrome Bullet Hubcap + 5 Chrome Lug Nuts
        hub_prof = [
            (0.001, s * 0.105),
            (0.028, s * 0.098),
            (0.048, s * 0.082),
            (0.062, s * 0.068),
            (0.062, s * 0.038),
        ]
        rv, rt, rn, ruv = make_revolved(hub_prof, axis="x", center=(0, 0, 0), segs=22, flip=(s < 0))
        rv, rn = xform_wheel(rv, rn)
        parts["rims"].add_mesh(rv, rt, rn, ruv)

        for k_lug in range(5):
            a_l = k_lug * (2.0 * math.pi / 5.0) + 0.18
            ly, lz = 0.044 * math.cos(a_l), 0.044 * math.sin(a_l)
            lug_prof = [(0.001, s * 0.085), (0.009, s * 0.083), (0.010, s * 0.064)]
            rv, rt, rn, ruv = make_revolved(lug_prof, axis="x", center=(0, ly, lz), segs=8, flip=(s < 0))
            rv, rn = xform_wheel(rv, rn)
            parts["rims"].add_mesh(rv, rt, rn, ruv)

        # Internal Brake Rotor Disc & Caliper (visible cleanly between the 5 spokes!)
        rot_prof = [
            (0.065, s * 0.015),
            (0.155, s * 0.015),
            (0.155, -s * 0.010),
            (0.065, -s * 0.010),
        ]
        rv, rt, rn, ruv = make_revolved(rot_prof, axis="x", center=(0, 0, 0), segs=28, flip=(s < 0))
        rv, rn = xform_wheel(rv, rn)
        parts["brakes"].add_mesh(rv, rt, rn, ruv)

    return list(parts.values())


# =============================================================================
# 3D Tubular Neon Vector Font Engine (Crisp Art Deco Uppercase Neon Tubes!)
# =============================================================================

# Stroke coordinates in normalized box x in [0..1], y in [0..1] (y=0 bottom, y=1 top)
NEON_FONT = {
    "V": [[(0.06, 0.98), (0.50, 0.02), (0.94, 0.98)]],
    "I": [[(0.24, 0.98), (0.76, 0.98)], [(0.50, 0.98), (0.50, 0.02)], [(0.24, 0.02), (0.76, 0.02)]],
    "C": [[(0.90, 0.84), (0.72, 0.98), (0.34, 0.98), (0.12, 0.78), (0.08, 0.50), (0.12, 0.22), (0.34, 0.02), (0.72, 0.02), (0.90, 0.16)]],
    "E": [[(0.88, 0.98), (0.14, 0.98), (0.14, 0.02), (0.88, 0.02)], [(0.14, 0.52), (0.74, 0.52)]],
    "O": [[(0.50, 0.98), (0.80, 0.92), (0.94, 0.70), (0.94, 0.30), (0.80, 0.08), (0.50, 0.02), (0.20, 0.08), (0.06, 0.30), (0.06, 0.70), (0.20, 0.92), (0.50, 0.98)]],
    "A": [[(0.06, 0.02), (0.50, 0.98), (0.94, 0.02)], [(0.23, 0.34), (0.77, 0.34)]],
    "N": [[(0.12, 0.02), (0.12, 0.98), (0.88, 0.02), (0.88, 0.98)]],
    "W": [[(0.04, 0.98), (0.24, 0.02), (0.50, 0.66), (0.76, 0.02), (0.96, 0.98)]],
    "L": [[(0.18, 0.98), (0.18, 0.02), (0.88, 0.02)]],
    "D": [[(0.14, 0.02), (0.14, 0.98), (0.56, 0.98), (0.84, 0.82), (0.92, 0.50), (0.84, 0.18), (0.56, 0.02), (0.14, 0.02)]],
    " ": [],
}


def subdivide_stroke(stroke, step=0.14):
    """Subdivide polyline strokes so wrapping onto curved surfaces stays smooth."""
    out = [stroke[0]]
    for i in range(1, len(stroke)):
        x0, y0 = stroke[i - 1]
        x1, y1 = stroke[i]
        dist = math.hypot(x1 - x0, y1 - y0)
        n_sub = max(1, int(math.ceil(dist / step)))
        for k in range(1, n_sub + 1):
            t = k / n_sub
            out.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
    return out


# =============================================================================
# HERO PROP 2: Curved Streamline-Moderne Miami Art Deco Hotel
# =============================================================================

HOTEL_MATERIALS = {
    "HotelStuccoCoral": {
        "baseColorFactor": [0.80, 0.55, 0.49, 1.0],  # Warm pastel coral-cream stucco
        "metallicFactor": 0.02,
        "roughnessFactor": 0.78,
        "doubleSided": True,
    },
    "HotelMintTrim": {
        "baseColorFactor": [0.22, 0.48, 0.41, 1.0],  # Iconic Miami seafoam-mint Deco trim
        "metallicFactor": 0.06,
        "roughnessFactor": 0.55,
        "doubleSided": True,
    },
    "HotelCreamLedge": {
        "baseColorFactor": [0.90, 0.81, 0.75, 1.0],  # Cantilevered Streamline-Moderne concrete eyebrow
        "metallicFactor": 0.04,
        "roughnessFactor": 0.62,
        "doubleSided": True,
    },
    "HotelDarkFrieze": {
        "baseColorFactor": [0.06, 0.14, 0.15, 1.0],  # Deep teal neon marquee frieze backing
        "metallicFactor": 0.12,
        "roughnessFactor": 0.50,
        "doubleSided": True,
    },
    "HotelBrassTrim": {
        "baseColorFactor": [0.76, 0.60, 0.36, 1.0],  # Warm champagne-brass Deco lobby mullions
        "metallicFactor": 0.78,
        "roughnessFactor": 0.28,
        "doubleSided": True,
    },
    "HotelLobbyWarmGlow": {
        "baseColorFactor": [1.0, 0.72, 0.36, 1.0],
        "metallicFactor": 0.0,
        "roughnessFactor": 0.35,
        "emissiveFactor": [1.0, 0.56, 0.18],
        "emissiveStrength": 2.85,
        "doubleSided": True,
    },
    "HotelLobbyCoral": {
        "baseColorFactor": [0.95, 0.44, 0.30, 1.0],
        "metallicFactor": 0.04,
        "roughnessFactor": 0.48,
        "emissiveFactor": [0.85, 0.32, 0.16],
        "emissiveStrength": 1.15,
        "doubleSided": True,
    },
    "HotelWindowGlass": {
        "baseColorFactor": [0.18, 0.12, 0.16, 0.56],
        "metallicFactor": 0.28,
        "roughnessFactor": 0.05,
        "clearcoat": 1.0,
        "clearcoatRoughness": 0.04,
        "emissiveFactor": [0.36, 0.18, 0.12],
        "emissiveStrength": 0.42,
        "alphaMode": "BLEND",
        "doubleSided": True,
    },
    "HotelSidewalk": {
        "baseColorFactor": [0.36, 0.33, 0.35, 1.0],
        "metallicFactor": 0.02,
        "roughnessFactor": 0.84,
        "doubleSided": True,
    },
    "HotelFoliage": {
        "baseColorFactor": [0.018, 0.055, 0.024, 1.0],
        "metallicFactor": 0.02,
        "roughnessFactor": 0.78,
        "doubleSided": True,
    },
    "NeonMagentaTube": {
        "baseColorFactor": [1.0, 0.22, 0.78, 1.0],
        "metallicFactor": 0.0,
        "roughnessFactor": 0.08,
        "emissiveFactor": [1.0, 0.08, 0.68],
        "emissiveStrength": 5.4,
    },
    "NeonCyanTube": {
        "baseColorFactor": [0.18, 0.96, 1.0, 1.0],
        "metallicFactor": 0.0,
        "roughnessFactor": 0.08,
        "emissiveFactor": [0.04, 0.94, 1.0],
        "emissiveStrength": 5.2,
    },
    "HotelGlobeWarm": {
        "baseColorFactor": [1.0, 0.92, 0.75, 1.0],
        "metallicFactor": 0.0,
        "roughnessFactor": 0.15,
        "emissiveFactor": [1.0, 0.76, 0.42],
        "emissiveStrength": 3.4,
    },
}


def build_art_deco_hotel():
    """
    Build the iconic Curved Streamline-Moderne Miami Ocean Drive Corner Hotel matching ref_03:
      - Local space:
        * Rounded corner center of curvature at (0, 0, 0), radius R = 2.40m
        * Left wing extends along -X (x from -2.8 to 0, front face at z = +R)
        * Curved 90-deg corner sweeps from theta = 90° (0, +R) to theta = 0° (+R, 0)
        * Right wing extends along -Z (z from 0 back to -3.6, right face at x = +R)
        * Vertical "LEONIDA" blade sign mounted at right corner edge (+R + 0.12, Y=1.55..3.72, z=-1.55)
      - Resting cleanly at Y = 0.0000!
    """
    parts = {
        "stucco": MeshPart("HotelStuccoCoral", "HotelStuccoCoral"),
        "mint": MeshPart("HotelMintTrim", "HotelMintTrim"),
        "cream": MeshPart("HotelCreamLedge", "HotelCreamLedge"),
        "frieze": MeshPart("HotelDarkFrieze", "HotelDarkFrieze"),
        "brass": MeshPart("HotelBrassTrim", "HotelBrassTrim"),
        "lobby_glow": MeshPart("HotelLobbyWarmGlow", "HotelLobbyWarmGlow"),
        "lobby_coral": MeshPart("HotelLobbyCoral", "HotelLobbyCoral"),
        "glass": MeshPart("HotelWindowGlass", "HotelWindowGlass"),
        "sidewalk": MeshPart("HotelSidewalk", "HotelSidewalk"),
        "foliage": MeshPart("HotelFoliage", "HotelFoliage"),
        "neon_m": MeshPart("NeonMagentaTube", "NeonMagentaTube"),
        "neon_c": MeshPart("NeonCyanTube", "NeonCyanTube"),
        "globes": MeshPart("HotelGlobeWarm", "HotelGlobeWarm"),
    }

    R = 2.40
    LEFT_EXT = 2.90   # left wing length along -X
    RIGHT_EXT = 3.80  # right wing length along -Z

    def sample_facade_path(s_arr, offset=0.0):
        """
        Parameterize the continuous hotel facade perimeter by arc-length s:
          s in [0, LEFT_EXT]:                    left wing wall facing +Z  (x = -LEFT_EXT + s, z = R + offset)
          s in [LEFT_EXT, LEFT_EXT + pi/2*R]:    curved 90° corner arc     (theta from pi/2 -> 0)
          s in [LEFT_EXT + pi/2*R, total]:       right wing wall facing +X (x = R + offset, z = -(s - s2))
        Returns (pts_xz, normals_xz) where normals point outward.
        """
        arc_len = 0.5 * math.pi * R
        s1 = LEFT_EXT
        s2 = LEFT_EXT + arc_len
        pts = np.zeros((len(s_arr), 2), dtype=np.float64)
        nrms = np.zeros((len(s_arr), 2), dtype=np.float64)
        r_eff = R + offset
        for i, s in enumerate(s_arr):
            if s <= s1:
                pts[i] = (-LEFT_EXT + s, r_eff)
                nrms[i] = (0.0, 1.0)
            elif s <= s2:
                u = (s - s1) / arc_len
                th = 0.5 * math.pi * (1.0 - u)
                pts[i] = (r_eff * math.cos(th), r_eff * math.sin(th))
                nrms[i] = (math.cos(th), math.sin(th))
            else:
                pts[i] = (r_eff, -(s - s2))
                nrms[i] = (1.0, 0.0)
        return pts, nrms

    ARC_LEN = 0.5 * math.pi * R  # ~3.77m
    S_TOTAL = LEFT_EXT + ARC_LEN + RIGHT_EXT  # ~10.47m
    S_VEC = np.concatenate([
        np.linspace(0.0, LEFT_EXT, 14, endpoint=False),
        np.linspace(LEFT_EXT, LEFT_EXT + ARC_LEN, 42, endpoint=False),
        np.linspace(LEFT_EXT + ARC_LEN, S_TOTAL, 18),
    ])

    def add_extruded_band(part_key, y0, y1, offset_inner, offset_outer, s_sub=None, cap_top=True, cap_bot=True):
        """Extrude a smooth curved horizontal band or wall along the hotel facade path with metric stucco UVs."""
        sv = S_VEC if s_sub is None else s_sub
        p_out, _ = sample_facade_path(sv, offset_outer)
        p_in, _  = sample_facade_path(sv, offset_inner)
        # Outer wall with exact metric world-scale UVs (1 UV = 2.0m x 2.0m -> stretch-free coastal stucco!)
        P_o = np.zeros((2, len(sv), 3), dtype=np.float32)
        P_o[0, :, 0], P_o[0, :, 1], P_o[0, :, 2] = p_out[:, 0], y0, p_out[:, 1]
        P_o[1, :, 0], P_o[1, :, 1], P_o[1, :, 2] = p_out[:, 0], y1, p_out[:, 1]
        v, t, n, _ = grid_to_mesh(P_o, flip=False)
        u_s = np.tile(sv.astype(np.float32) * 0.45, 2)
        v_y = np.concatenate([np.full(len(sv), y0 * 0.45, dtype=np.float32), np.full(len(sv), y1 * 0.45, dtype=np.float32)])
        uv = np.stack([u_s, v_y], axis=1)
        parts[part_key].add_mesh(v, t, n, uv)
        if cap_top:
            P_t = np.zeros((2, len(sv), 3), dtype=np.float32)
            P_t[0, :, 0], P_t[0, :, 1], P_t[0, :, 2] = p_out[:, 0], y1, p_out[:, 1]
            P_t[1, :, 0], P_t[1, :, 1], P_t[1, :, 2] = p_in[:, 0],  y1, p_in[:, 1]
            v, t, n, _ = grid_to_mesh(P_t, flip=False)
            uv = np.stack([v[:, 0] * 0.45, v[:, 2] * 0.45], axis=1).astype(np.float32)
            parts[part_key].add_mesh(v, t, n, uv)
        if cap_bot:
            P_b = np.zeros((2, len(sv), 3), dtype=np.float32)
            P_b[0, :, 0], P_b[0, :, 1], P_b[0, :, 2] = p_in[:, 0],  y0, p_in[:, 1]
            P_b[1, :, 0], P_b[1, :, 1], P_b[1, :, 2] = p_out[:, 0], y0, p_out[:, 1]
            v, t, n, _ = grid_to_mesh(P_b, flip=False)
            uv = np.stack([v[:, 0] * 0.45, v[:, 2] * 0.45], axis=1).astype(np.float32)
            parts[part_key].add_mesh(v, t, n, uv)

    # --- 1. SOLID INTERIOR BUILDING MASS & SIDEWALK PLINTH ---
    # Rear enclosing walls so building is solid from every camera angle
    add_extruded_band("stucco", 0.0, 4.05, -2.50, -0.35, cap_top=True, cap_bot=False)
    # Close rear box cleanly behind hotel
    bv, bt, bn, buv = make_beveled_box(-0.90, 2.02, -1.35, 3.90, 4.04, 4.90, bevel=0.0)
    parts["stucco"].add_mesh(bv, bt, bn, buv)

    # Raised Ocean Drive sidewalk porch plinth + curved entry step
    add_extruded_band("sidewalk", 0.0, 0.14, -1.8, 0.85, cap_top=True, cap_bot=False)
    add_extruded_band("sidewalk", 0.14, 0.24, -1.2, 0.42, s_sub=np.linspace(LEFT_EXT + 0.15, LEFT_EXT + ARC_LEN - 0.15, 30), cap_top=True, cap_bot=False)

    # --- 2. GROUND FLOOR: LEFT WING, RIGHT WING, RECESSED WARM LOBBY & FLUTED MINT PILASTERS ---
    s_lobby_start = LEFT_EXT + 0.55
    s_lobby_end   = LEFT_EXT + ARC_LEN - 0.55

    # Solid coral stucco ground walls outside the lobby opening
    s_left_wall = np.linspace(0.0, s_lobby_start, 20)
    s_right_wall = np.linspace(s_lobby_end, S_TOTAL, 26)
    add_extruded_band("stucco", 0.14, 2.05, -0.45, 0.0, s_sub=s_left_wall)
    add_extruded_band("stucco", 0.14, 2.05, -0.45, 0.0, s_sub=s_right_wall)
    # Mint base wainscot band along lower ground walls
    add_extruded_band("mint", 0.14, 0.42, -0.05, 0.045, s_sub=s_left_wall)
    add_extruded_band("mint", 0.14, 0.42, -0.05, 0.045, s_sub=s_right_wall)

    # Recessed Warm-Lit Ground-Floor Windows on Left & Right Wings
    for win_s0, win_s1 in [(0.55, 1.95), (LEFT_EXT + ARC_LEN + 0.35, LEFT_EXT + ARC_LEN + 1.25), (LEFT_EXT + ARC_LEN + 1.65, LEFT_EXT + ARC_LEN + 2.55)]:
        s_w = np.linspace(win_s0, win_s1, 6)
        add_extruded_band("lobby_glow", 0.58, 1.78, -0.10, -0.04, s_sub=s_w, cap_top=False, cap_bot=False)
        add_extruded_band("glass", 0.58, 1.78, -0.02, 0.015, s_sub=s_w, cap_top=False, cap_bot=False)
        # Mullion frame & horizontal Deco muntin bars
        p_w, n_w = sample_facade_path(np.array([win_s0, 0.5 * (win_s0 + win_s1), win_s1]), 0.03)
        for y_bar in (0.58, 1.00, 1.42, 1.78):
            pts_b = [(p[0], y_bar, p[1]) for p in p_w]
            tv, tt, tn, tuv = make_tube(pts_b, radius=0.018, radial_segs=6)
            parts["brass"].add_mesh(tv, tt, tn, tuv)
        for p in p_w:
            tv, tt, tn, tuv = make_tube([(p[0], 0.58, p[1]), (p[0], 1.78, p[1])], radius=0.020, radial_segs=6)
            parts["brass"].add_mesh(tv, tt, tn, tuv)

    # FLUTED VERTICAL SEAFOAM-MINT ART DECO PILASTERS flanking the curved lobby entrance!
    for s_pil in (s_lobby_start, s_lobby_end):
        p_c, n_c = sample_facade_path(np.array([s_pil]), 0.03)
        px, pz = p_c[0, 0], p_c[0, 1]
        nx, nz_n = n_c[0, 0], n_c[0, 1]
        base_ang = math.atan2(nz_n, nx)
        # Fluted half-column with 9 crisp vertical Art Deco reeds!
        n_flute = 42
        ang_f = np.linspace(base_ang - 0.58 * math.pi, base_ang + 0.58 * math.pi, n_flute)
        P_pil = np.zeros((2, n_flute, 3), dtype=np.float32)
        for k, a in enumerate(ang_f):
            # 9 crisp sinusoidal reeds across the half-column face
            r_fl = 0.245 + 0.022 * math.cos(18.0 * (a - base_ang))
            P_pil[0, k] = (px + r_fl * math.cos(a), 0.14, pz + r_fl * math.sin(a))
            P_pil[1, k] = (px + r_fl * math.cos(a), 2.04, pz + r_fl * math.sin(a))
        v, t, n, _ = grid_to_mesh(P_pil, flip=True)
        # Metric world-scale UVs along fluted pilaster circumference & height
        u_pil = np.tile(np.linspace(0.0, 0.55, n_flute, dtype=np.float32), 2)
        v_pil = np.concatenate([np.full(n_flute, 0.14 * 0.45, dtype=np.float32), np.full(n_flute, 2.04 * 0.45, dtype=np.float32)])
        parts["mint"].add_mesh(v, t, n, np.stack([u_pil, v_pil], axis=1))
        # Stepped Deco capital & base rings on pilaster
        for yc_r, rc_r in [(0.20, 0.285), (1.98, 0.285)]:
            cap_prof = [(rc_r, yc_r - 0.05), (rc_r + 0.02, yc_r), (rc_r, yc_r + 0.05)]
            rv, rt, rn, ruv = make_revolved(cap_prof, axis="y", center=(px, 0.0, pz), segs=22)
            parts["cream"].add_mesh(rv, rt, rn, ruv)

    # WARM-LIT RECESSED CURVED LOBBY INTERIOR (exact ref_03 golden-coral glow!)
    s_lob = np.linspace(s_lobby_start - 0.05, s_lobby_end + 0.05, 24)
    # Glowing warm interior rear wall recessed 1.15m behind glass
    add_extruded_band("lobby_glow", 0.24, 2.00, -1.25, -1.10, s_sub=s_lob, cap_top=True, cap_bot=False)
    # Warm salmon-coral Art Deco curved reception desk inside the lobby!
    add_extruded_band("lobby_coral", 0.24, 0.96, -1.02, -0.70, s_sub=np.linspace(s_lobby_start + 0.35, s_lobby_end - 0.35, 16), cap_top=True, cap_bot=False)
    # Warm glowing interior ceiling plane
    add_extruded_band("lobby_glow", 1.94, 2.00, -1.15, -0.15, s_sub=s_lob, cap_top=False, cap_bot=True)
    # Lobby glass storefront curtain wall (slightly recessed -0.18m)
    add_extruded_band("glass", 0.24, 2.02, -0.22, -0.18, s_sub=s_lob, cap_top=False, cap_bot=False)
    # Brass/champagne lobby door frames, double doors & transom mullions!
    door_s_positions = np.linspace(s_lobby_start + 0.14, s_lobby_end - 0.14, 5)
    p_d, _ = sample_facade_path(door_s_positions, -0.16)
    for p in p_d:
        tv, tt, tn, tuv = make_tube([(p[0], 0.24, p[1]), (p[0], 2.02, p[1])], radius=0.026, radial_segs=8)
        parts["brass"].add_mesh(tv, tt, tn, tuv)
    # Horizontal transom beam at Y = 1.62 & kickplate at Y = 0.28 + brass door push bars!
    p_tr, _ = sample_facade_path(s_lob, -0.16)
    for y_tr, r_tr in [(0.28, 0.032), (1.62, 0.028), (1.99, 0.030)]:
        pts_tr = [(p[0], y_tr, p[1]) for p in p_tr]
        tv, tt, tn, tuv = make_tube(pts_tr, radius=r_tr, radial_segs=8)
        parts["brass"].add_mesh(tv, tt, tn, tuv)
    # Twin vertical brass door handles right at center of lobby double doors
    s_mid_lob = 0.5 * (s_lobby_start + s_lobby_end)
    for ds_h in (-0.09, +0.09):
        ph, _ = sample_facade_path(np.array([s_mid_lob + ds_h]), -0.11)
        tv, tt, tn, tuv = make_tube([(ph[0, 0], 0.86, ph[0, 1]), (ph[0, 0], 1.24, ph[0, 1])], radius=0.014, radial_segs=7)
        parts["brass"].add_mesh(tv, tt, tn, tuv)

    # 2 Iconic Art Deco Entrance Bollards with Warm Frosted Globe Lamps + Low Side Railings & Shrubs
    for s_bol in (s_lobby_start - 0.28, s_lobby_end + 0.28):
        pb, _ = sample_facade_path(np.array([s_bol]), 0.58)
        bx, bz = pb[0, 0], pb[0, 1]
        bol_prof = [(0.145, 0.14), (0.145, 0.26), (0.125, 0.28), (0.125, 0.78), (0.140, 0.82), (0.090, 0.85)]
        rv, rt, rn, ruv = make_revolved(bol_prof, axis="y", center=(bx, 0.0, bz), segs=18)
        parts["stucco"].add_mesh(rv, rt, rn, ruv)
        # Warm frosted glass globe on top of bollard
        g_ang = np.linspace(-0.45 * math.pi, 0.5 * math.pi, 10)
        g_prof = [(max(0.002, 0.105 * math.cos(a)), 0.94 + 0.105 * math.sin(a)) for a in g_ang]
        rv, rt, rn, ruv = make_revolved(g_prof, axis="y", center=(bx, 0.0, bz), segs=18)
        parts["globes"].add_mesh(rv, rt, rn, ruv)

    # Low horizontal mint Deco patio railings + sculpted tropical patio planters on left & right wings
    for s_r0, s_r1 in [(0.10, s_lobby_start - 0.45), (s_lobby_end + 0.45, S_TOTAL - 0.30)]:
        p_rl, _ = sample_facade_path(np.linspace(s_r0, s_r1, 10), 0.54)
        for y_rail in (0.36, 0.54, 0.72):
            tv, tt, tn, tuv = make_tube([(p[0], y_rail, p[1]) for p in p_rl], radius=0.016, radial_segs=6)
            parts["cream"].add_mesh(tv, tt, tn, tuv)
        for p_post in p_rl[::3]:
            tv, tt, tn, tuv = make_tube([(p_post[0], 0.14, p_post[1]), (p_post[0], 0.75, p_post[1])], radius=0.022, radial_segs=6)
            parts["mint"].add_mesh(tv, tt, tn, tuv)

    # Delicate sculpted potted tropical fan-palm planters flanking the hotel entrance (sleek thin fronds, no chunky tubes!)
    for s_bush in (s_lobby_start - 0.65, s_lobby_end + 0.62, LEFT_EXT + ARC_LEN + 1.05):
        pb, _ = sample_facade_path(np.array([s_bush]), 0.34)
        bx0, bz0 = pb[0, 0], pb[0, 1]
        # Clean cylindrical Art Deco concrete planter pot
        pot_prof = [(0.14, 0.14), (0.175, 0.40), (0.185, 0.44), (0.145, 0.44), (0.135, 0.36)]
        pv, pt, pn, puv = make_revolved(pot_prof, axis="y", center=(bx0, 0.0, bz0), segs=16)
        parts["cream"].add_mesh(pv, pt, pn, puv)
        # 12 slender curved botanical palm-frond blades radiating gracefully from planter
        for k_leaf in range(12):
            a_l = k_leaf * (2.0 * math.pi / 12.0) + 0.25
            elev = 0.18 + 0.26 * ((k_leaf % 3) / 2.0)
            flen = 0.28 + 0.10 * ((k_leaf % 2))
            ca, sa = math.cos(a_l), math.sin(a_l)
            tx, tz = -sa, ca
            P_lf = np.zeros((6, 3, 3), dtype=np.float32)
            for ri, t_l in enumerate(np.linspace(0.0, 1.0, 6)):
                r_dist = t_l * flen
                y_l = 0.40 + math.sin(t_l * math.pi * 0.72) * (0.28 + elev * 0.25) - (t_l ** 2.2) * 0.16
                w_l = 0.042 * math.sin(t_l * math.pi)
                cx_l = bx0 + ca * r_dist
                cz_l = bz0 + sa * r_dist
                P_lf[ri, 0] = (cx_l - tx * w_l, y_l - 0.010, cz_l - tz * w_l)
                P_lf[ri, 1] = (cx_l,            y_l + 0.008, cz_l)
                P_lf[ri, 2] = (cx_l + tx * w_l, y_l - 0.010, cz_l + tz * w_l)
            lv, lt, ln, luv = grid_to_mesh(P_lf, flip=False)
            parts["foliage"].add_mesh(lv, lt, ln, luv)

    # --- 3. CANTILEVERED STREAMLINE-MODERNE EYEBROW CANOPY (Y = 2.02..2.18) ---
    add_extruded_band("cream", 2.02, 2.18, -0.20, 0.62, cap_top=True, cap_bot=True)
    # Recessed mint accent stripe along the canopy fascia lip
    add_extruded_band("mint", 2.05, 2.10, 0.58, 0.645, cap_top=True, cap_bot=True)

    # Warm glowing recessed soffit downlights under the curved eyebrow canopy!
    p_dl, _ = sample_facade_path(np.linspace(s_lobby_start + 0.25, s_lobby_end - 0.25, 4), 0.22)
    for p in p_dl:
        dl_prof = [(0.001, 2.005), (0.085, 2.008), (0.095, 2.022)]
        rv, rt, rn, ruv = make_revolved(dl_prof, axis="y", center=(p[0], 0.0, p[1]), segs=14, flip=True)
        parts["globes"].add_mesh(rv, rt, rn, ruv)

    # Continuous HOT-MAGENTA NEON UNDERLINE TUBE tracing the entire curved eyebrow canopy lip!
    p_ul, _ = sample_facade_path(S_VEC, 0.665)
    ul_pts = [(p[0], 2.11, p[1]) for p in p_ul]
    tv, tt, tn, tuv = make_tube(ul_pts, radius=0.022, radial_segs=8)
    parts["neon_m"].add_mesh(tv, tt, tn, tuv)

    # --- 4. CURVED MARQUEE FRIEZE & 3D TUBULAR NEON: "VICE === OCEAN VIEW" (Y = 2.18..2.66) ---
    # Deep seafoam-teal fluted marquee backing frieze behind the neon!
    add_extruded_band("frieze", 2.18, 2.68, -0.25, 0.34, cap_top=True, cap_bot=False)
    # Horizontal decorative mint speed-ribs across the marquee frieze
    for y_rib in (2.26, 2.38, 2.50, 2.62):
        add_extruded_band("mint", y_rib - 0.015, y_rib + 0.015, 0.32, 0.375, cap_top=True, cap_bot=True)

    def place_curved_neon_text(text, s_start, char_w, char_gap, y_base, char_h, offset, radius, part_key):
        s_cursor = s_start
        for ch in text:
            strokes = NEON_FONT.get(ch, [])
            for st in strokes:
                sub = subdivide_stroke(st, step=0.14)
                s_pts = np.array([s_cursor + x * char_w for (x, _) in sub])
                p_xy, _ = sample_facade_path(s_pts, offset)
                pts_3d = [(p_xy[k, 0], y_base + sub[k][1] * char_h, p_xy[k, 1]) for k in range(len(sub))]
                tv, tt, tn, tuv = make_tube(pts_3d, radius=radius, radial_segs=8, closed=False, cap_ends=True)
                parts[part_key].add_mesh(tv, tt, tn, tuv)
            s_cursor += (char_w * 0.45 if ch == " " else char_w + char_gap)
        return s_cursor

    # Place "VICE" cleanly framed on left wing leading into curve
    place_curved_neon_text("VICE", s_start=1.04, char_w=0.300, char_gap=0.072, y_base=2.23, char_h=0.38, offset=0.52, radius=0.022, part_key="neon_m")

    # Place 3 iconic horizontal ELECTRIC-CYAN NEON SPEED STRIPES ("===") across front-left curve!
    s_stripes = np.linspace(LEFT_EXT - 0.30, LEFT_EXT + 0.62, 18)
    p_st, _ = sample_facade_path(s_stripes, 0.52)
    for y_st in (2.29, 2.425, 2.56):
        pts_s = [(p[0], y_st, p[1]) for p in p_st]
        tv, tt, tn, tuv = make_tube(pts_s, radius=0.022, radial_segs=8, closed=False, cap_ends=True)
        parts["neon_c"].add_mesh(tv, tt, tn, tuv)

    # Pull "OCEAN VIEW" ~0.44m earlier along curve so the trailing "W" reads 100% clear of the LEONIDA blade!
    s_after_ov = place_curved_neon_text("OCEAN VIEW", s_start=LEFT_EXT + 0.80, char_w=0.205, char_gap=0.048, y_base=2.24, char_h=0.35, offset=0.52, radius=0.020, part_key="neon_m")

    # 3 short cyan accent stripes trailing right after "OCEAN VIEW" (cleanly before LEONIDA blade!)
    s_tail_st = np.linspace(s_after_ov + 0.05, s_after_ov + 0.36, 8)
    p_tst, _ = sample_facade_path(s_tail_st, 0.52)
    for y_st in (2.29, 2.41, 2.53):
        tv, tt, tn, tuv = make_tube([(p[0], y_st, p[1]) for p in p_tst], radius=0.018, radial_segs=7)
        parts["neon_c"].add_mesh(tv, tt, tn, tuv)

    # --- 5. UPPER FLOOR (Y = 2.68..4.05): CURVED DECO WINDOWS, SECOND EYEBROW & STEPPED PARAPET ---
    # Mint horizontal transition ledge above marquee
    add_extruded_band("mint", 2.68, 2.82, -0.25, 0.42, cap_top=True, cap_bot=False)
    # Recessed dark-tinted curved upper floor window gallery around the corner!
    s_up_win = np.linspace(LEFT_EXT + 0.15, LEFT_EXT + ARC_LEN - 0.15, 30)
    add_extruded_band("lobby_coral", 2.82, 3.62, -0.45, -0.34, s_sub=s_up_win, cap_top=False, cap_bot=False)
    add_extruded_band("glass", 2.82, 3.62, -0.14, -0.10, s_sub=s_up_win, cap_top=False, cap_bot=False)
    # Upper floor coral stucco wings flanking the curved corner window strip
    add_extruded_band("stucco", 2.82, 3.70, -0.45, 0.05, s_sub=np.linspace(0.0, LEFT_EXT + 0.18, 16))
    add_extruded_band("stucco", 2.82, 3.70, -0.45, 0.05, s_sub=np.linspace(LEFT_EXT + ARC_LEN - 0.18, S_TOTAL, 20))
    # Upper corner window vertical Deco mullions
    p_um, _ = sample_facade_path(np.linspace(LEFT_EXT + 0.20, LEFT_EXT + ARC_LEN - 0.20, 7), -0.06)
    for p in p_um:
        tv, tt, tn, tuv = make_tube([(p[0], 2.82, p[1]), (p[0], 3.64, p[1])], radius=0.028, radial_segs=7)
        parts["cream"].add_mesh(tv, tt, tn, tuv)

    # Recessed upper side-wing Deco windows on left & right wings
    for uw0, uw1 in [(0.70, 1.85), (LEFT_EXT + ARC_LEN + 0.45, LEFT_EXT + ARC_LEN + 1.30), (LEFT_EXT + ARC_LEN + 1.85, LEFT_EXT + ARC_LEN + 2.70)]:
        su = np.linspace(uw0, uw1, 6)
        add_extruded_band("glass", 2.92, 3.56, 0.05, 0.08, s_sub=su, cap_top=False, cap_bot=False)
        pu, _ = sample_facade_path(np.array([uw0, uw1]), 0.095)
        for yb in (2.92, 3.24, 3.56):
            tv, tt, tn, tuv = make_tube([(pu[0, 0], yb, pu[0, 1]), (pu[1, 0], yb, pu[1, 1])], radius=0.020, radial_segs=6)
            parts["cream"].add_mesh(tv, tt, tn, tuv)

    # Upper Streamline-Moderne Cantilevered Roof Eyebrow & Stepped Art Deco Parapet Cornice!
    add_extruded_band("cream", 3.64, 3.84, -0.45, 0.56, cap_top=True, cap_bot=True)
    add_extruded_band("stucco", 3.84, 4.18, -0.55, 0.16, cap_top=True, cap_bot=False)
    add_extruded_band("mint", 4.18, 4.30, -0.55, 0.22, cap_top=True, cap_bot=True)
    # Recessed upper Art Deco corner setback turret crowning the curve
    s_tur = np.linspace(LEFT_EXT - 0.35, LEFT_EXT + ARC_LEN + 0.35, 36)
    add_extruded_band("mint", 4.30, 4.78, -0.95, -0.22, s_sub=s_tur, cap_top=True, cap_bot=False)
    add_extruded_band("cream", 4.78, 4.92, -0.95, -0.14, s_sub=s_tur, cap_top=True, cap_bot=True)

    # --- 6. ICONIC VERTICAL "LEONIDA" NEON BLADE SIGN (Right edge framing Leonida!) ---
    # Mounted cleanly proud & behind the "OCEAN VIEW" marquee so ZERO letters ever overlap!
    bx = R + 0.68       # protrudes cleanly to right of the corner wall
    bz = -1.95          # positioned down the right wing cleanly past OCEAN VIEW
    by0, by1 = 1.50, 3.92
    bh = by1 - by0
    bw = 0.68

    # Architectural seafoam-teal backing fin + steel mounting brackets to right wall
    bv, bt, bn, buv = make_beveled_box(bx, 0.5 * (by0 + by1), bz, bw, bh, 0.16, bevel=0.03)
    parts["frieze"].add_mesh(bv, bt, bn, buv)
    # Mint outer housing trim fin behind the blade
    bv, bt, bn, buv = make_beveled_box(bx - 0.08, 0.5 * (by0 + by1) + 0.08, bz - 0.14, bw + 0.18, bh + 0.24, 0.18, bevel=0.025)
    parts["mint"].add_mesh(bv, bt, bn, buv)
    # Horizontal mounting struts connecting blade sign solidly to right hotel wall (x = R)
    for y_st in (1.92, 2.75, 3.45):
        tv, tt, tn, tuv = make_tube([(R - 0.05, y_st, bz), (bx - bw * 0.42, y_st, bz)], radius=0.032, radial_segs=8)
        parts["mint"].add_mesh(tv, tt, tn, tuv)

    # Double rounded-rectangle glowing ELECTRIC-CYAN NEON BORDER TUBES on front & rear faces!
    def rounded_rect_xy(cx0, cy0, w0, h0, r0, z_plane):
        pts = []
        hw, hh = w0 * 0.5 - r0, h0 * 0.5 - r0
        for x_c, y_c, a0 in [(hw, hh, 0), (-hw, hh, 0.5 * math.pi), (-hw, -hh, math.pi), (hw, -hh, 1.5 * math.pi)]:
            for k in range(6):
                a = a0 + 0.5 * math.pi * k / 5
                pts.append((cx0 + x_c + r0 * math.cos(a), cy0 + y_c + r0 * math.sin(a), z_plane))
        return pts

    cy_blade = 0.5 * (by0 + by1)
    for z_face in (bz + 0.095, bz - 0.095):
        # Outer cyan border tube
        b_pts1 = rounded_rect_xy(bx, cy_blade, bw - 0.04, bh - 0.04, 0.09, z_face)
        tv, tt, tn, tuv = make_tube(b_pts1, radius=0.020, radial_segs=8, closed=True)
        parts["neon_c"].add_mesh(tv, tt, tn, tuv)
        # Inner cyan border tube
        b_pts2 = rounded_rect_xy(bx, cy_blade, bw - 0.13, bh - 0.13, 0.06, z_face + (0.008 if z_face > bz else -0.008))
        tv, tt, tn, tuv = make_tube(b_pts2, radius=0.015, radial_segs=7, closed=True)
        parts["neon_c"].add_mesh(tv, tt, tn, tuv)

        # Stacked vertical glowing HOT-MAGENTA 3D NEON LETTERS: L E O N I D A
        letters = "LEONIDA"
        margin_top = 0.16
        margin_bot = 0.16
        usable_h = bh - margin_top - margin_bot
        slot_h = usable_h / len(letters)
        let_h = slot_h * 0.72
        let_w = 0.25
        for idx, ch in enumerate(letters):
            y_bot_ch = by1 - margin_top - (idx + 1) * slot_h + (slot_h - let_h) * 0.5
            x_left_ch = bx - let_w * 0.5
            z_let = z_face + (0.018 if z_face > bz else -0.018)
            for st in NEON_FONT[ch]:
                sub = subdivide_stroke(st, step=0.16)
                if z_face < bz:
                    pts_l = [(x_left_ch + (1.0 - x) * let_w, y_bot_ch + y * let_h, z_let) for (x, y) in sub]
                else:
                    pts_l = [(x_left_ch + x * let_w, y_bot_ch + y * let_h, z_let) for (x, y) in sub]
                tv, tt, tn, tuv = make_tube(pts_l, radius=0.019, radial_segs=8, closed=False, cap_ends=True)
                parts["neon_m"].add_mesh(tv, tt, tn, tuv)

    return list(parts.values())


# =============================================================================
# Fast Pure-Python Vectorized Orthographic Software Renderer (Visual Self-Check)
# =============================================================================

def render_ortho_panel(parts, mat_defs, cam_dir, up_hint, width, height, title, bg_rgb=(20, 18, 30)):
    """
    Fast vectorized NumPy triangle rasterizer with z-buffer, directional+rim Phong shading,
    clearcoat specular highlights, and additive bloom halo for emissive neon/headlights.
    """
    # Collect all vertices to compute bounding box
    all_v = []
    mesh_list = []
    for p in parts:
        m = p.merged()
        if m is None:
            continue
        v, n, uv, t = m
        all_v.append(v)
        mesh_list.append((v, n, t, mat_defs[p.material]))
    if not all_v:
        return Image.new("RGB", (width, height), bg_rgb)

    V_all = np.concatenate(all_v, axis=0)
    vmin = V_all.min(axis=0)
    vmax = V_all.max(axis=0)
    center = 0.5 * (vmin + vmax)

    # Camera orthonormal basis
    fwd = np.asarray(cam_dir, dtype=np.float64)
    fwd /= np.linalg.norm(fwd)  # direction FROM scene TOWARD camera
    up0 = np.asarray(up_hint, dtype=np.float64)
    right = np.cross(up0, fwd)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(fwd, right)
    up /= np.linalg.norm(up)

    # Project bounding corners to fit nicely with 10% margin
    rel_all = V_all - center[None, :]
    px_all = rel_all @ right
    py_all = rel_all @ up
    span_x = max(1e-3, float(px_all.max() - px_all.min()))
    span_y = max(1e-3, float(py_all.max() - py_all.min()))
    mid_x = 0.5 * float(px_all.max() + px_all.min())
    mid_y = 0.5 * float(py_all.max() + py_all.min())

    scale = min((width * 0.84) / span_x, (height * 0.80) / span_y)

    # Initialize sunset-gradient dark studio backdrop + zbuffer + emissive buffer
    img = np.zeros((height, width, 3), dtype=np.float32)
    grad = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    top_c = np.array([bg_rgb[0] / 255.0, bg_rgb[1] / 255.0, bg_rgb[2] / 255.0], dtype=np.float32)
    bot_c = np.array([min(1.0, top_c[0] * 1.9 + 0.08), min(1.0, top_c[1] * 1.5 + 0.04), min(1.0, top_c[2] * 1.3 + 0.06)], dtype=np.float32)
    img[:, :, :] = top_c[None, None, :] * (1.0 - grad[:, :, None]) + bot_c[None, None, :] * grad[:, :, None]

    # Subtle ground horizon line at Y = 0
    zbuf = np.full((height, width), -1e9, dtype=np.float32)
    emissive_buf = np.zeros((height, width, 3), dtype=np.float32)

    # Lighting directions (warm sunset key + cyan rim + soft sky fill)
    L_key = np.array([0.55, 0.62, 0.56], dtype=np.float64); L_key /= np.linalg.norm(L_key)
    L_rim = np.array([-0.68, 0.40, -0.60], dtype=np.float64); L_rim /= np.linalg.norm(L_rim)
    H_key = (L_key + fwd); H_key /= np.linalg.norm(H_key)

    for v, n, t, mdef in mesh_list:
        rel = v - center[None, :]
        sx = (rel @ right - mid_x) * scale + width * 0.5
        sy = height * 0.52 - (rel @ up - mid_y) * scale
        sz = rel @ fwd

        # Compute face shading (fast, crisp, clear automotive curves via per-triangle average normal!)
        p0, p1, p2 = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
        # Interpolate vertex normal for smooth automotive specular highlights!
        fn = (n[t[:, 0]] + n[t[:, 1]] + n[t[:, 2]])
        fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
        fn = np.where(fn_len > 1e-6, fn / np.maximum(fn_len, 1e-6), np.array([0, 1, 0]))

        # Flip normal for double-sided facing away
        ndotv = fn @ fwd
        flip_m = ndotv < 0
        if mdef.get("doubleSided", False):
            fn = np.where(flip_m[:, None], -fn, fn)
            ndotv = np.abs(ndotv)

        base_c = np.array(mdef.get("baseColorFactor", [0.8, 0.8, 0.8, 1.0])[:3], dtype=np.float32)
        # Convert linear to pleasant display gamma space inside lighting
        metal = float(mdef.get("metallicFactor", 0.0))
        rough = float(mdef.get("roughnessFactor", 0.5))
        clearcoat = float(mdef.get("clearcoat", 0.0))
        emis = np.array(mdef.get("emissiveFactor", [0.0, 0.0, 0.0]), dtype=np.float32) * float(mdef.get("emissiveStrength", 1.0))

        ndotl = np.clip(fn @ L_key, 0.0, 1.0)
        ndotr = np.clip(fn @ L_rim, 0.0, 1.0)
        ndoth = np.clip(fn @ H_key, 0.0, 1.0)
        fres = np.power(1.0 - np.clip(ndotv, 0.0, 1.0), 3.0)

        spec_pow = max(6.0, 140.0 * ((1.0 - rough) ** 2))
        spec = np.power(ndoth, spec_pow) * ((1.0 - rough) ** 1.6) * (0.45 + 0.95 * metal + 0.65 * clearcoat)
        # Smooth sunset environment reflection approximation (no hard horizon sawtooth!)
        t_sky = np.clip((fn[:, 1:2] + 0.18) / 0.55, 0.0, 1.0)
        t_sky = t_sky * t_sky * (3.0 - 2.0 * t_sky)
        sky_up = np.array([[0.98, 0.54, 0.42]]) * (1.0 - np.clip(fn[:, 1:2], 0, 1)) + np.array([[0.20, 0.15, 0.36]]) * np.clip(fn[:, 1:2], 0, 1)
        sky_dn = np.array([[0.08, 0.07, 0.12]])
        env_sky = sky_dn * (1.0 - t_sky) + sky_up * t_sky

        diff = base_c[None, :] * (1.0 - 0.65 * metal) * (0.28 + 0.88 * ndotl[:, None] * np.array([[1.05, 0.90, 0.78]]) + 0.28 * ndotr[:, None] * np.array([[0.45, 0.85, 1.0]]))
        refl_mix = (metal * 0.68 + clearcoat * 0.34 * (0.20 + 0.80 * fres))[:, None] * env_sky * (0.35 + 0.65 * base_c[None, :])
        col = diff + refl_mix + spec[:, None] * np.array([[1.0, 0.88, 0.75]]) + emis[None, :]

        # Sort triangles back-to-front only for alpha-blended glass; opaque uses z-buffer
        is_blend = mdef.get("alphaMode") == "BLEND"
        alpha = float(mdef.get("baseColorFactor", [1, 1, 1, 1])[3]) if is_blend else 1.0

        x0, y0, z0 = sx[t[:, 0]], sy[t[:, 0]], sz[t[:, 0]]
        x1, y1, z1 = sx[t[:, 1]], sy[t[:, 1]], sz[t[:, 1]]
        x2, y2, z2 = sx[t[:, 2]], sy[t[:, 2]], sz[t[:, 2]]

        minx = np.maximum(0, np.floor(np.minimum(np.minimum(x0, x1), x2)).astype(np.int32))
        maxx = np.minimum(width - 1, np.ceil(np.maximum(np.maximum(x0, x1), x2)).astype(np.int32))
        miny = np.maximum(0, np.floor(np.minimum(np.minimum(y0, y1), y2)).astype(np.int32))
        maxy = np.minimum(height - 1, np.ceil(np.maximum(np.maximum(y0, y1), y2)).astype(np.int32))

        area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        valid = (np.abs(area) > 1e-3) & (maxx >= minx) & (maxy >= miny)
        if not mdef.get("doubleSided", False):
            valid &= (ndotv > -0.05)

        idxs = np.nonzero(valid)[0]
        is_emis = float(emis.max()) > 0.5

        for k in idxs:
            xa, ya, za = x0[k], y0[k], z0[k]
            xb, yb, zb = x1[k], y1[k], z1[k]
            xc, yc, zc = x2[k], y2[k], z2[k]
            inv_a = 1.0 / area[k]
            xs = np.arange(minx[k], maxx[k] + 1, dtype=np.float32) + 0.5
            ys = np.arange(miny[k], maxy[k] + 1, dtype=np.float32) + 0.5
            gx, gy = np.meshgrid(xs, ys)
            w0 = ((xb - gx) * (yc - gy) - (yb - gy) * (xc - gx)) * inv_a
            w1 = ((xc - gx) * (ya - gy) - (yc - gy) * (xa - gx)) * inv_a
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not np.any(inside):
                continue
            zp = w0 * za + w1 * zb + w2 * zc
            sub_z = zbuf[miny[k]:maxy[k] + 1, minx[k]:maxx[k] + 1]
            mask = inside & (zp > sub_z)
            if not np.any(mask):
                continue
            sub_img = img[miny[k]:maxy[k] + 1, minx[k]:maxx[k] + 1]
            if is_blend:
                sub_img[mask] = sub_img[mask] * (1.0 - alpha) + col[k] * alpha
            else:
                sub_z[mask] = zp[mask]
                sub_img[mask] = col[k]
            if is_emis:
                sub_em = emissive_buf[miny[k]:maxy[k] + 1, minx[k]:maxx[k] + 1]
                sub_em[mask] = np.maximum(sub_em[mask], np.clip(emis, 0.0, 2.2))

    # Add soft emissive bloom halo
    if emissive_buf.max() > 0.05:
        em_u8 = np.clip(emissive_buf * 115.0, 0, 255).astype(np.uint8)
        em_pil = Image.fromarray(em_u8).filter(ImageFilter.GaussianBlur(radius=6.0))
        img += (np.asarray(em_pil, dtype=np.float32) / 255.0) * 0.85

    # Filmic ACES-like tone mapping + sRGB gamma
    img = (img * (2.51 * img + 0.03)) / (img * (2.43 * img + 0.59) + 0.14)
    img = np.power(np.clip(img, 0.0, 1.0), 1.0 / 2.2)
    out = Image.fromarray((img * 255.0).astype(np.uint8))

    # Draw subtle panel label banner
    draw = ImageDraw.Draw(out)
    draw.rectangle([0, 0, width, 26], fill=(12, 10, 20))
    draw.text((10, 7), title, fill=(240, 232, 224))
    return out


def bake_world_textures():
    """
    Pass 5 Tactile PBR Texture Baker (strictly matching ref_03_miami_dusk_scene.png):
      - assets/textures/world_car_flake_normal.png (512x512 seamless 1970s metallic pearl flake normal)
      - assets/textures/world_tire_normal.png      (512x512 seamless rubber sidewall ribs + tread grooves)
      - assets/textures/world_stucco_normal.png    (1024x1024 seamless Miami coastal stucco plaster normal)
      - assets/textures/world_stucco_roughness.png (1024x1024 seamless coastal stucco + rain-streak roughness)
      - assets/textures/world_asphalt_normal.png   (2048x2048 high-res fine tarmac aggregate normal)
      - assets/textures/world_asphalt_roughness.png(2048x2048 hero street wet-rim to coarse-stone roughness)
      - assets/textures/world_asphalt_albedo.png   (1024x1024 hero street + crosswalk)
      - assets/textures/world_puddle_mask.png      (1024x1024 organic rain-pool reflection mask)
    World street hero patch covers X in [-9, +9], Z in [-9, +9] (18m x 18m).
    """
    from scipy.ndimage import gaussian_filter

    tex_dir = ROOT_DIR / "assets" / "textures"
    tex_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(198604)

    def fbm_2d(size, sigmas_weights, tileable=False):
        mode = "wrap" if tileable else "reflect"
        acc = np.zeros((size, size), dtype=np.float32)
        wsum = 0.0
        for sig, w in sigmas_weights:
            n = rng.standard_normal((size, size)).astype(np.float32)
            acc += gaussian_filter(n, sigma=sig, mode=mode) * w
            wsum += w
        acc /= max(wsum, 1e-6)
        p2, p98 = np.percentile(acc, [2, 98])
        return np.clip((acc - p2) / max(p98 - p2, 1e-5), 0.0, 1.0)

    def height_to_normal_rgb(h_map, strength=2.6):
        gx = (np.roll(h_map, -1, axis=1) - np.roll(h_map, 1, axis=1)) * strength
        gy = (np.roll(h_map, -1, axis=0) - np.roll(h_map, 1, axis=0)) * strength
        gz = np.ones_like(gx)
        inv_l = 1.0 / np.sqrt(gx * gx + gy * gy + gz * gz)
        return np.stack([
            (gx * inv_l * 0.5 + 0.5),
            (-gy * inv_l * 0.5 + 0.5),
            (gz * inv_l * 0.5 + 0.5),
        ], axis=-1)

    # --- 1. Seamless 512x512 1970s Metallic Pearl Flake Normal Map (Muscle Car Paint!) ---
    F_SIZE = 512
    # Random angled micro-facet flake clusters (high-frequency sparkle + gentle clearcoat orange-peel)
    flake_x = rng.normal(0.0, 0.36, (F_SIZE, F_SIZE)).astype(np.float32)
    flake_y = rng.normal(0.0, 0.36, (F_SIZE, F_SIZE)).astype(np.float32)
    # Cluster tiny metallic platelets smoothly across 1.2-2.2px cells so mipmaps shimmer cleanly
    flake_mask = (rng.uniform(0.0, 1.0, (F_SIZE, F_SIZE)) > 0.38).astype(np.float32)
    fx = gaussian_filter(flake_x * flake_mask, sigma=0.72, mode="wrap")
    fy = gaussian_filter(flake_y * flake_mask, sigma=0.72, mode="wrap")
    # Subtle 1970s hand-sprayed automotive lacquer micro-wave ("orange peel")
    peel = fbm_2d(F_SIZE, [(6.0, 1.0), (14.0, 0.5)], tileable=True)
    px = (np.roll(peel, -1, axis=1) - np.roll(peel, 1, axis=1)) * 0.35
    py = (np.roll(peel, -1, axis=0) - np.roll(peel, 1, axis=0)) * 0.35
    nx_f = fx * 1.45 + px
    ny_f = fy * 1.45 + py
    nz_f = np.sqrt(np.maximum(0.20, 1.0 - np.clip(nx_f * nx_f + ny_f * ny_f, 0.0, 0.80)))
    inv_f = 1.0 / np.sqrt(nx_f * nx_f + ny_f * ny_f + nz_f * nz_f)
    flake_rgb = np.stack([(nx_f * inv_f) * 0.5 + 0.5, (ny_f * inv_f) * 0.5 + 0.5, (nz_f * inv_f) * 0.5 + 0.5], axis=-1)
    Image.fromarray(np.clip(flake_rgb * 255.0, 0, 255).astype(np.uint8)).save(tex_dir / "world_car_flake_normal.png")

    # --- 2. Seamless 512x512 Sculpted Rubber Tire Tread & Sidewall Normal Map ---
    # UV on revolved tire: u (axis 1) = width (sidewall -> tread -> sidewall), v (axis 0) = circumference
    T_SIZE = 512
    tu = np.linspace(0.0, 1.0, T_SIZE, dtype=np.float32)[None, :]
    tv = np.linspace(0.0, 1.0, T_SIZE, dtype=np.float32)[:, None]
    # Center tread band (u in 0.25..0.75): angled vintage muscle-car chevron tread blocks + sipes
    in_tread = np.clip((0.26 - np.abs(tu - 0.5)) / 0.05, 0.0, 1.0)
    chev = np.sin((tv * 42.0 + np.abs(tu - 0.5) * 14.0) * 2.0 * math.pi)
    ribs = np.sin((tu - 0.5) * 18.0 * math.pi)
    tread_h = in_tread * (0.55 * np.clip(chev, -0.4, 0.8) + 0.35 * np.clip(ribs, -0.6, 0.6))
    # Sidewall band (u < 0.24 or u > 0.76): radial scalloped ply ribs + rim protection ring
    in_side = 1.0 - in_tread
    radial_ribs = np.sin(tv * 72.0 * 2.0 * math.pi) * np.exp(-((np.abs(tu - 0.5) - 0.36) / 0.07) ** 2)
    ring_groove = np.exp(-((np.abs(tu - 0.5) - 0.31) / 0.015) ** 2) * 0.65
    rubber_grain = fbm_2d(T_SIZE, [(1.2, 1.0), (3.0, 0.5)], tileable=True) * 0.25
    h_tire = gaussian_filter(tread_h * 0.65 + in_side * (radial_ribs * 0.28 + ring_groove) + rubber_grain, sigma=0.9, mode="wrap")
    tire_rgb = height_to_normal_rgb(h_tire, strength=3.4)
    Image.fromarray(np.clip(tire_rgb * 255.0, 0, 255).astype(np.uint8)).save(tex_dir / "world_tire_normal.png")

    # --- 3. Seamless 1024x1024 Miami Coastal Art Deco Stucco Plaster Normal & Roughness ---
    ST_SIZE = 1024
    # Multi-scale trowel stucco stipple + fine coral-sand grit + subtle horizontal trowel arcs
    stucco_coarse = fbm_2d(ST_SIZE, [(28.0, 0.8), (11.0, 0.9), (4.2, 1.0)], tileable=True)
    stucco_grit = fbm_2d(ST_SIZE, [(1.6, 1.0), (0.85, 0.75)], tileable=True)
    # Subtle vertical tropical rain-streak coastal weathering (anisotropic blur along Y!)
    rain_raw = rng.standard_normal((ST_SIZE, ST_SIZE)).astype(np.float32)
    rain_streaks = gaussian_filter(rain_raw, sigma=(36.0, 2.8), mode="wrap")
    rp2, rp98 = np.percentile(rain_streaks, [5, 95])
    rain_streaks = np.clip((rain_streaks - rp2) / max(rp98 - rp2, 1e-5), 0.0, 1.0)

    h_stucco = 0.50 * stucco_coarse + 0.42 * stucco_grit + 0.08 * rain_streaks
    stucco_nrm = height_to_normal_rgb(h_stucco, strength=3.2)
    Image.fromarray(np.clip(stucco_nrm * 255.0, 0, 255).astype(np.uint8)).save(tex_dir / "world_stucco_normal.png")

    # Roughness: 0.70 on sun-worn painted peaks -> 0.90 inside porous stucco pits & damp rain streaks!
    stucco_rough = 0.71 + 0.14 * (1.0 - stucco_coarse) + 0.07 * (1.0 - stucco_grit) + 0.05 * rain_streaks
    stucco_rough = np.clip(stucco_rough, 0.68, 0.94)
    Image.fromarray(np.clip(stucco_rough * 255.0, 0, 255).astype(np.uint8)).save(tex_dir / "world_stucco_roughness.png")

    # --- 4. High-Res 2048x2048 Fine Tarmac Gravel Aggregate Normal Map ---
    N_SIZE = 2048
    # Sharp multi-scale crushed stone aggregate + micro-pebble sparkle + faint hairline road cracks
    h_macro = fbm_2d(N_SIZE, [(18.0, 0.45), (7.5, 0.65), (3.0, 0.95)], tileable=True)
    h_pebble = fbm_2d(N_SIZE, [(1.35, 1.0), (0.70, 0.85)], tileable=True)
    # Subtle dark hairline thermal asphalt micro-cracks via ridged noise
    crack_src = fbm_2d(N_SIZE, [(34.0, 1.0), (14.0, 0.6)], tileable=True)
    cracks = np.clip(1.0 - np.abs(crack_src - 0.50) * 32.0, 0.0, 1.0) ** 2.2
    h_gravel = gaussian_filter(0.38 * h_macro + 0.62 * h_pebble - 0.22 * cracks, sigma=0.55, mode="wrap")
    nrm_rgb = height_to_normal_rgb(h_gravel, strength=3.8)
    Image.fromarray(np.clip(nrm_rgb * 255.0, 0, 255).astype(np.uint8)).save(tex_dir / "world_asphalt_normal.png")

    # --- 5. Hero 2048x2048 Puddle Field -> Puddle Mask (1024) + Street Roughness (2048) + Albedo (1024) ---
    # UV convention on Three.js PlaneGeometry rotated -pi/2 around X:
    # u=0 -> X=-9, u=1 -> X=+9; v_img=0 (top of PNG, v_tex=1) -> Z=-9, v_img=1 (bot of PNG, v_tex=0) -> Z=+9
    S = 1024
    xs = np.linspace(-9.0, 9.0, S, dtype=np.float32)
    zs = np.linspace(-9.0, 9.0, S, dtype=np.float32)
    XX, ZZ = np.meshgrid(xs, zs)

    noise_macro = fbm_2d(S, [(48.0, 1.0), (22.0, 0.65), (9.0, 0.35), (3.5, 0.18)], tileable=False)
    noise_edge = fbm_2d(S, [(14.0, 1.0), (5.0, 0.55), (2.0, 0.28)], tileable=False)

    # Organic rain-puddle basins inspired 1:1 by ref_03_miami_dusk_scene.png:
    b_left = np.exp(-(((XX + 1.55) / 2.20) ** 2 + ((ZZ - 0.05) / 1.15) ** 2))
    b_right = np.exp(-(((XX - 1.65) / 2.35) ** 2 + ((ZZ + 0.70) / 1.85) ** 2))
    b_street = 0.80 * np.exp(-(((XX - 0.10) / 2.30) ** 2 + ((ZZ + 4.10) / 3.00) ** 2))
    b_xwalk = 0.72 * np.exp(-(((XX + 3.40) / 2.10) ** 2 + ((ZZ + 2.80) / 1.45) ** 2))
    b_rear_cut = np.clip((ZZ - 1.15) / 1.6, 0.0, 1.0) * 0.42

    # Crisp gritty dark damp-asphalt dry-ish island right under Leonida's boots (0, 0)!
    dry_boots = np.exp(-(((XX - 0.02) / 0.36) ** 2 + ((ZZ - 0.04) / 0.38) ** 2))

    puddle_field = np.maximum.reduce([b_left, b_right, b_street, b_xwalk])
    puddle_field = puddle_field * (0.62 + 0.78 * noise_macro) - 0.54 * dry_boots - b_rear_cut + 0.24 * (noise_edge - 0.5)
    puddle_mask = np.clip((puddle_field - 0.37) / 0.15, 0.0, 1.0)
    puddle_mask = puddle_mask * puddle_mask * (3.0 - 2.0 * puddle_mask)
    edge_fade = np.clip(1.0 - np.maximum(np.abs(XX) - 6.8, np.abs(ZZ) - 6.8) / 1.8, 0.0, 1.0)
    puddle_mask *= edge_fade
    Image.fromarray(np.clip(puddle_mask * 255.0, 0, 255).astype(np.uint8)).save(tex_dir / "world_puddle_mask.png")

    # --- 6. High-Res 2048x2048 Hero Wet-to-Dry Asphalt Aggregate Roughness Map ---
    # Upsample puddle_field smoothly to 2048x2048 and fuse with 2048x2048 sharp stone aggregate micro-roughness!
    pf_2048 = np.asarray(
        Image.fromarray(np.clip((puddle_field + 0.4) * 160.0, 0, 255).astype(np.uint8)).resize((2048, 2048), Image.BILINEAR),
        dtype=np.float32,
    ) / 160.0 - 0.4
    # Wet transition: glassy 0.12 wet puddle margin -> 0.42 damp tarmac -> 0.78 coarse exposed gravel stones!
    wet_rim = np.clip((pf_2048 - 0.16) / 0.24, 0.0, 1.0)
    wet_rim = wet_rim * wet_rim * (3.0 - 2.0 * wet_rim)
    # Stone peak glint: tiny specular stone facets in damp/dry gravel catch headlight & neon micro-sparkle!
    stone_micro = 0.62 + 0.22 * (1.0 - h_pebble) - 0.10 * np.clip((h_pebble - 0.68) * 3.2, 0.0, 1.0)
    asphalt_rough = stone_micro * (1.0 - wet_rim) + 0.13 * wet_rim
    asphalt_rough = np.clip(asphalt_rough, 0.10, 0.84)
    Image.fromarray(np.clip(asphalt_rough * 255.0, 0, 255).astype(np.uint8)).save(tex_dir / "world_asphalt_roughness.png")

    # --- 7. Hero 1024x1024 Dark Wet Charcoal Asphalt Albedo + Ocean Drive Crosswalk ---
    fine_grain = fbm_2d(S, [(1.2, 1.0), (3.0, 0.7), (10.0, 0.5), (32.0, 0.45)], tileable=False)
    wet_damp = np.clip((puddle_field - 0.20) / 0.28, 0.0, 1.0)
    base_val = (0.011 + 0.009 * fine_grain) * (1.0 - 0.52 * wet_damp)
    albedo = np.stack([
        base_val * 0.94,
        base_val * 0.94,
        base_val * 1.15,
    ], axis=-1)

    in_xwalk_x = (XX >= -6.4) & (XX <= -1.45)
    bar_wave = np.sin((ZZ + 4.25) * (math.pi * 2.0 / 0.56))
    in_xwalk_z = (ZZ >= -4.70) & (ZZ <= -1.95) & (bar_wave > 0.04)
    xwalk_mask = (in_xwalk_x & in_xwalk_z).astype(np.float32)
    xwalk_mask = gaussian_filter(xwalk_mask, sigma=1.3)
    xwalk_wear = np.clip(0.45 + 0.55 * fine_grain, 0.0, 1.0) * (1.0 - 0.42 * puddle_mask)
    paint_alpha = xwalk_mask * xwalk_wear * 0.68
    paint_col = np.array([0.36, 0.35, 0.39], dtype=np.float32)
    albedo = albedo * (1.0 - paint_alpha[:, :, None]) + paint_col[None, None, :] * paint_alpha[:, :, None]

    in_cline_z = np.clip((-1.7 - ZZ) / 0.8, 0.0, 1.0)
    cline_mask = (np.exp(-((XX + 0.22) / 0.045) ** 2) + np.exp(-((XX + 0.06) / 0.045) ** 2)) * in_cline_z
    cline_alpha = np.clip(cline_mask, 0.0, 1.0) * 0.26 * (1.0 - 0.45 * puddle_mask)
    albedo = albedo * (1.0 - cline_alpha[:, :, None]) + np.array([0.26, 0.19, 0.06])[None, None, :] * cline_alpha[:, :, None]

    albedo_srgb = np.power(np.clip(albedo, 0.0, 1.0), 1.0 / 2.2)
    Image.fromarray(np.clip(albedo_srgb * 255.0, 0, 255).astype(np.uint8)).save(tex_dir / "world_asphalt_albedo.png")
    print(f"      Baked Pass 5 tactile world textures (2048 asphalt + 1024 stucco + 512 car flake & tire) -> {tex_dir}")


def main():
    print("[1/5] Sculpting 1970s Metallic Sunset-Teal Muscle Car...")
    car_parts = build_muscle_car()
    car_stats = export_glb(MODELS_DIR / "muscle_car.glb", car_parts, CAR_MATERIALS, "MuscleCarScene")
    # Verify exact Y min on ground
    car_v_all = np.concatenate([p.merged()[0] for p in car_parts if p.merged() is not None], axis=0)
    print(f"      muscle_car.glb -> {car_stats['triangles']:,} tris | {car_stats['vertices']:,} verts | {car_stats['meshes']} meshes | {car_stats['bytes']:,} bytes")
    print(f"      car bounds: X=[{car_v_all[:,0].min():.4f}, {car_v_all[:,0].max():.4f}], Y=[{car_v_all[:,1].min():.4f}, {car_v_all[:,1].max():.4f}], Z=[{car_v_all[:,2].min():.4f}, {car_v_all[:,2].max():.4f}]")

    print("[2/5] Sculpting Curved Streamline-Moderne Art Deco Hotel + 3D Neon...")
    hotel_parts = build_art_deco_hotel()
    hotel_stats = export_glb(MODELS_DIR / "art_deco_hotel.glb", hotel_parts, HOTEL_MATERIALS, "ArtDecoHotelScene")
    hotel_v_all = np.concatenate([p.merged()[0] for p in hotel_parts if p.merged() is not None], axis=0)
    print(f"      art_deco_hotel.glb -> {hotel_stats['triangles']:,} tris | {hotel_stats['vertices']:,} verts | {hotel_stats['meshes']} meshes | {hotel_stats['bytes']:,} bytes")
    print(f"      hotel bounds: X=[{hotel_v_all[:,0].min():.4f}, {hotel_v_all[:,0].max():.4f}], Y=[{hotel_v_all[:,1].min():.4f}, {hotel_v_all[:,1].max():.4f}], Z=[{hotel_v_all[:,2].min():.4f}, {hotel_v_all[:,2].max():.4f}]")

    print("[3/5] Baking photoreal dark wet asphalt, micro-gravel normal & puddle reflection mask...")
    bake_world_textures()

    print("[4/5] Rendering 4-panel orthographic visual self-check (assets/debug/world_props_preview.png)...")
    PW, PH = 640, 420
    # Panel 1: Muscle Car Hero Front 3/4 (exact ref_03 angle: looking at +Z front & +X driver side!)
    p1 = render_ortho_panel(car_parts, CAR_MATERIALS, cam_dir=[0.62, 0.16, 0.80], up_hint=[0, 1, 0],
                            width=PW, height=PH, title="MUSCLE CAR - FRONT 3/4 HERO (Ref 03 Angle)", bg_rgb=(28, 18, 42))
    # Panel 2: Muscle Car Side Profile (driver +X side)
    p2 = render_ortho_panel(car_parts, CAR_MATERIALS, cam_dir=[1.0, 0.03, 0.0], up_hint=[0, 1, 0],
                            width=PW, height=PH, title="MUSCLE CAR - SIDE PROFILE (Y=0.0000 Ground Check)", bg_rgb=(22, 18, 34))
    # Panel 3: Muscle Car Top-Down Planform (check Coke-bottle hips & twin hood scoops)
    p3 = render_ortho_panel(car_parts, CAR_MATERIALS, cam_dir=[0.0, 1.0, 0.01], up_hint=[0, 0, -1],
                            width=PW, height=PH, title="MUSCLE CAR - TOP PLANFORM (Coke-Bottle & Hood Scoops)", bg_rgb=(20, 18, 30))
    # Panel 4: Art Deco Hotel Front 3/4 Hero (showing curved corner, VICE === OCEAN VIEW, LEONIDA blade!)
    p4 = render_ortho_panel(hotel_parts, HOTEL_MATERIALS, cam_dir=[0.52, 0.10, 0.85], up_hint=[0, 1, 0],
                            width=PW, height=PH, title="ART DECO HOTEL - FRONT 3/4 HERO (VICE === OCEAN VIEW + LEONIDA)", bg_rgb=(28, 16, 40))

    sheet = Image.new("RGB", (PW * 2, PH * 2), (10, 10, 14))
    sheet.paste(p1, (0, 0))
    sheet.paste(p2, (PW, 0))
    sheet.paste(p3, (0, PH))
    sheet.paste(p4, (PW, PH))
    preview_path = DEBUG_DIR / "world_props_preview.png"
    sheet.save(preview_path)
    print(f"[5/5] Saved visual preview -> {preview_path}")


if __name__ == "__main__":
    main()
