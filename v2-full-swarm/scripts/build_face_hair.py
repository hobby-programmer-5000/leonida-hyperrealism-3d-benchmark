#!/usr/bin/env python3
"""
Leonida v2 — Principal 3D Character Head, Facial Anatomy & Crown-Braided Hair Sculptor
Pass 2 (Closed-Loop Live WebGL Fix Pass addressing ALL Art Director Pass 1 findings):
  1. Soulful Deep Espresso Eyes & Zero Chalky Lids:
     - Rich dark espresso fibrous iris + jet-black pupil + strong upper-lid AO shadow
     - True LINEAR glTF baseColorFactor on LeonidaEyelidSkin ([0.33, 0.145, 0.072]) and
       LeonidaEyelashes ([0.008, 0.005, 0.004])
     - Blink eyelid shells cleanly tucked behind upper orbital crease at rest (blink=0)
  2. Youthful Oval-Heart Jawline, Full Cheeks & Plush Cupid's-Bow Lips:
     - Eliminated pinched horizontal jaw shelf & cheek hollow; smooth feminine oval-heart
       jawline tapering cleanly into neck seam (y=-0.020, rx=0.0475, rz=0.0505 locked!)
     - Narrowed mouth from 49mm to anatomical 42.4mm with lush pillowy Cupid's-bow lips
     - Fixed horizontal tan lip stripe by switching projection visibility mask from pinched
       per-texel NZ3 to smooth macro facial hemisphere orientation (cosT)
  3. Natural Feathered Hairline, Rich Dark Espresso Hair & Zero Flap Behind Ear:
     - Lowered forehead hairline ~7.5mm with narrow natural center part + combed hair relief
     - Added 36 soft feathered alpha-cutout hairline/temple baby-hair wisps breaking up the edge
     - Pulled HairScalp lower-side perimeter tightly inside skull behind ears (100% eliminates
       the grey polygonal flap behind left gold hoop earring in 03_portrait_34!)
     - Deepened hair albedo to rich dark Latina espresso-chestnut (ref_02, never milk-brown!)
     - Smoothed hair alpha card opacity (zero sawtooth notches) & expanded to 136 lush
       high-segment (n_seg=28) layered wavy locks for full natural back & side volume!
"""

import io
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import PchipInterpolator, CubicSpline
from scipy.ndimage import gaussian_filter

# ---------------------------------------------------------------------------
# Paths & Locked Spatial Constants
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
REF_PORTRAIT = ROOT / "assets" / "refs" / "ref_02_portrait_closeup.png"
OUT_GLB = ROOT / "assets" / "models" / "leonida_head_hair.glb"
TEX_DIR = ROOT / "assets" / "textures"
DEBUG_DIR = ROOT / "assets" / "debug"

TEX_DIR.mkdir(parents=True, exist_ok=True)
DEBUG_DIR.mkdir(parents=True, exist_ok=True)
OUT_GLB.parent.mkdir(parents=True, exist_ok=True)

# Exact locked spatial contract (Head-Pivot Local Coords -> world headPivot = (0, 1.485, -0.006))
NECK_SEAM_Y = -0.020
NECK_SEAM_RX = 0.0475
NECK_SEAM_RZ = 0.0505
NECK_BOTTOM_Y = -0.055
CHIN_Y = -0.009
EYE_Y = 0.0910
EYE_X = 0.0310
EYE_Z = 0.0720
EYE_RADIUS = 0.0120
CROWN_Y = 0.195

# Exact shared warm sun-kissed olive-tan skin locked 1:1 with body-wardrobe (#c48760)
BASE_SKIN_RGB = np.array([196.0, 135.0, 96.0], dtype=np.float32)

# Measured Front Portrait Calibration (from ref_02_portrait_closeup.png left half)
REF_CX = 340.0
REF_EYE_PY = 270.0
REF_SX = 0.0620 / 137.0       # m / px horizontally (0.00045255)
REF_SY = 0.2040 / 471.0       # m / px vertically   (0.00043312)


# ---------------------------------------------------------------------------
# Utility Math Helpers
# ---------------------------------------------------------------------------
def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def gauss(dx, sx):
    return np.exp(-0.5 * (dx / sx) ** 2)


def gauss2d(dx, dy, sx, sy):
    return np.exp(-0.5 * ((dx / sx) ** 2 + (dy / sy) ** 2))


def srgb_to_linear_rgb(r255, g255, b255):
    """Exact sRGB [0..255] -> glTF linear [0..1] conversion."""
    out = []
    for c in (r255 / 255.0, g255 / 255.0, b255 / 255.0):
        out.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return out


def compute_vertex_normals(verts, faces):
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts, dtype=np.float64)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    lens = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = np.where(lens > 1e-12, vn / np.maximum(lens, 1e-12), np.array([0.0, 0.0, 1.0]))
    return vn.astype(np.float32)


def taubin_smooth(verts, faces, iterations=4, lam=0.35, mu=-0.36, lock_mask=None):
    n = len(verts)
    e01 = faces[:, [0, 1]]
    e12 = faces[:, [1, 2]]
    e20 = faces[:, [2, 0]]
    edges = np.vstack([e01, e12, e20, e01[:, ::-1], e12[:, ::-1], e20[:, ::-1]])
    keys = edges[:, 0].astype(np.int64) * n + edges[:, 1].astype(np.int64)
    _, uniq_idx = np.unique(keys, return_index=True)
    edges = edges[uniq_idx]
    src, dst = edges[:, 0], edges[:, 1]
    deg = np.bincount(src, minlength=n).astype(np.float64)
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)[:, None]

    w = np.ones((n, 1), dtype=np.float64) if lock_mask is None else (1.0 - lock_mask[:, None])
    v = verts.astype(np.float64).copy()
    for _ in range(iterations):
        for factor in (lam, mu):
            acc = np.zeros_like(v)
            np.add.at(acc, src, v[dst])
            lap = acc * inv_deg - v
            v = v + factor * w * lap
    return v.astype(np.float32)


def eye_aperture_curves(x_abs):
    """
    Composed, soulful almond Latina palpebral aperture matching ref_02:
      - Inner canthus: (0.0176, 0.0897)
      - Pupil center:  (0.0310, 0.0910) -> upper lid overlaps top ~22% of iris
      - Outer canthus: (0.0450, 0.0917)
    """
    x_in = 0.0176
    x_out = 0.0450
    t = np.clip((x_abs - x_in) / (x_out - x_in), 0.0, 1.0)
    y_base = 0.0897 + 0.0020 * t
    upper_arch = np.maximum(np.sin(np.pi * (t ** 0.84)), 0.0) ** 1.12
    y_upper = y_base + 0.0040 * upper_arch
    lower_arch = np.maximum(np.sin(np.pi * (t ** 1.08)), 0.0) ** 1.18
    y_lower = y_base - 0.0036 * lower_arch
    return y_upper, y_lower, t


def eye_signed_distance(x, y):
    xa = np.abs(x)
    x_in, x_out = 0.0176, 0.0450
    y_up, y_lo, _ = eye_aperture_curves(xa)
    y_mid = 0.5 * (y_up + y_lo)
    half_h = np.maximum(0.5 * (y_up - y_lo), 1e-4)

    dx_out = np.maximum(np.maximum(x_in - xa, xa - x_out), 0.0)
    dy = np.abs(y - y_mid) - half_h
    inside_x = (xa >= x_in) & (xa <= x_out)
    d_in_x = np.minimum(xa - x_in, x_out - xa)
    sd = np.where(
        inside_x,
        np.where(dy < 0.0, np.maximum(dy, -d_in_x * 0.7), dy),
        np.sqrt(dx_out ** 2 + np.maximum(y - y_up, np.maximum(y_lo - y, 0.0)) ** 2),
    )
    return sd


# ---------------------------------------------------------------------------
# 1. Anatomical Head & Neck Sculpting (Soft Oval-Heart Jaw, Full Cheeks, Plush Lips!)
# ---------------------------------------------------------------------------
def build_head_base_grid(nv=104, nu=124):
    """
    Smooth, youthful Latina head & neck manifold with:
      - Full soft oval-heart cheeks & natural jawline (ZERO pinched horizontal shelf, ZERO cheek hollow!)
      - Natural upper-neck taper flowing seamlessly into exact locked NECK_SEAM (y=-0.020, rx=0.0475, rz=0.0505)
      - Plush anatomical 42.4mm-wide Cupid's-bow lips & slender rounded feminine nose
      - Deep orbital cavities with almond palpebral opening
    """
    s_u = np.linspace(-1.0, 1.0, nu + 1)
    theta_1d = np.pi * (0.58 * s_u + 0.42 * (np.abs(s_u) ** 2.15) * np.sign(s_u))
    u_1d = 0.5 * (s_u + 1.0)

    v_1d = np.linspace(0.0, 1.0, nv + 1)
    seam_idx = int(np.argmin(np.abs(v_1d - 0.08)))
    v_1d = np.concatenate([
        np.linspace(0.0, 0.08, seam_idx + 1),
        np.linspace(0.08, 1.0, nv - seam_idx + 1)[1:],
    ])

    v_ctrl = np.array([
        0.000, 0.040, 0.080,  # Neck base -> mid -> LOCKED NECK SEAM (y=-0.020)
        0.115, 0.155, 0.195,  # Smooth cervicomental transition -> clean submental floor
        0.228, 0.268, 0.312,  # Soft rounded chin bottom -> chin apex -> labiomental curve
        0.348, 0.382, 0.416,  # Lower lip base -> lower lip pillow -> stomion
        0.450, 0.484, 0.530,  # Upper lip pillow -> Cupid's bow -> philtrum
        0.570, 0.615, 0.675,  # Subnasale -> nose tip -> mid nasal bridge
        0.735, 0.785, 0.845,  # Nasion -> brow ridge -> mid forehead
        0.895, 0.940, 0.975, 1.000,
    ])

    y_front_ctrl = np.array([
        -0.0550, -0.0375, -0.0200,
        -0.0115, -0.0102, -0.0096,
        -0.0090,  0.0024,  0.0138,
         0.0200,  0.0246,  0.0290,
         0.0330,  0.0360,  0.0432,
         0.0498,  0.0588,  0.0745,
         0.0928,  0.1095,  0.1335,
         0.1545,  0.1715,  0.1818, 0.1855,
    ])

    z_front_ctrl = np.array([
        0.0485, 0.0498, 0.0505,
        0.0522, 0.0655, 0.0790,
        0.0868, 0.0932, 0.0952,
        0.0962, 0.0968, 0.0968,
        0.0966, 0.0962, 0.0958,
        0.0956, 0.0950, 0.0942,
        0.0938, 0.0962, 0.0928,
        0.0810, 0.0595, 0.0310, 0.0000,
    ])

    y_back_ctrl = np.array([
        -0.0550, -0.0375, -0.0200,
        -0.0060,  0.0080,  0.0220,
         0.0360,  0.0500,  0.0640,
         0.0760,  0.0880,  0.0980,
         0.1080,  0.1180,  0.1280,
         0.1380,  0.1470,  0.1555,
         0.1635,  0.1705,  0.1765,
         0.1810,  0.1838,  0.1852, 0.1855,
    ])
    z_back_ctrl = np.array([
        -0.0485, -0.0498, -0.0505,
        -0.0506, -0.0518, -0.0555,
        -0.0628, -0.0715, -0.0785,
        -0.0835, -0.0865, -0.0875,
        -0.0875, -0.0862, -0.0835,
        -0.0798, -0.0748, -0.0685,
        -0.0610, -0.0520, -0.0415,
        -0.0305, -0.0195, -0.0095, 0.0000,
    ])

    # Youthful soft oval-heart Latina face widths — smooth continuous taper from zygoma down to soft jaw!
    # Upper throat gently slims to 0.0462 right under jaw before locking to exact 0.0475 at NECK_SEAM!
    rx_ctrl = np.array([
        0.0455, 0.0468, 0.0475,   # LOCKED NECK_SEAM_RX = 0.0475
        0.0464, 0.0468, 0.0482,   # Gentle graceful throat -> mandible transition
        0.0504, 0.0526, 0.0548,   # Soft full lower jaw (NO pinched shelf!)
        0.0568, 0.0586, 0.0600,   # Plump youthful lower cheeks!
        0.0614, 0.0626, 0.0636,   # Mid cheek
        0.0644, 0.0650, 0.0654,   # Soft zygomatic cheekbone
        0.0650, 0.0650, 0.0644,   # Temple -> frontal
        0.0585, 0.0460, 0.0255, 0.0000,
    ])

    y_side_ctrl = np.array([
        -0.0550, -0.0375, -0.0200,
        -0.0105, -0.0020,  0.0068,
         0.0155,  0.0245,  0.0335,
         0.0420,  0.0500,  0.0580,
         0.0660,  0.0740,  0.0825,
         0.0910,  0.1000,  0.1100,
         0.1200,  0.1315,  0.1450,
         0.1595,  0.1725,  0.1818, 0.1855,
    ])

    yf_s = PchipInterpolator(v_ctrl, y_front_ctrl)(v_1d)
    zf_s = PchipInterpolator(v_ctrl, z_front_ctrl)(v_1d)
    yb_s = PchipInterpolator(v_ctrl, y_back_ctrl)(v_1d)
    zb_s = PchipInterpolator(v_ctrl, z_back_ctrl)(v_1d)
    ys_s = PchipInterpolator(v_ctrl, y_side_ctrl)(v_1d)
    rx_s = PchipInterpolator(v_ctrl, rx_ctrl)(v_1d)

    TH = theta_1d[None, :]
    VV = v_1d[:, None]
    cosT = np.cos(TH)
    sinT = np.sin(TH)

    w_front = np.clip(cosT, 0.0, 1.0) ** 1.30
    w_back = np.clip(-cosT, 0.0, 1.0) ** 1.30
    w_side = 1.0 - w_front - w_back
    Y = w_front * yf_s[:, None] + w_side * ys_s[:, None] + w_back * yb_s[:, None]

    neck_lock = 1.0 - smoothstep(0.080, 0.118, VV)
    Y = neck_lock * yf_s[:, None] + (1.0 - neck_lock) * Y

    # Gentle oval-heart chin contour lifting smoothly along jaw ramus (ZERO lower-cheek crease!)
    chin_arc_band = smoothstep(0.12, 0.24, VV) * (1.0 - smoothstep(0.32, 0.50, VV))
    Y += 0.0034 * chin_arc_band * (np.abs(sinT) ** 1.40) * smoothstep(-0.15, 0.40, cosT)

    z_center = 0.5 * (zf_s + zb_s)[:, None]
    rz_front = zf_s[:, None] - z_center
    rz_back = z_center - zb_s[:, None]
    is_front = smoothstep(-0.15, 0.15, cosT)
    rz_local = is_front * rz_front + (1.0 - is_front) * rz_back

    # Ultra-soft youthful oval-heart chin rounding restricted strictly to front chin (ZERO 3/4 cheek-jaw crease!)
    chin_band = smoothstep(0.12, 0.22, VV) * (1.0 - smoothstep(0.28, 0.44, VV))
    chin_taper = 1.0 - 0.025 * chin_band * (np.clip(cosT, 0.0, 1.0) ** 2.2) * np.exp(-0.5 * ((np.abs(TH) - 0.48) / 0.45) ** 2)
    menton_soft = 1.0 - 0.075 * smoothstep(0.14, 0.22, VV) * (1.0 - smoothstep(0.25, 0.34, VV)) * (np.clip(cosT, 0.0, 1.0) ** 2.6)

    face_plane_band = smoothstep(0.18, 0.44, VV) * (1.0 - smoothstep(0.84, 0.93, VV)) * smoothstep(0.0, 0.5, cosT)
    corner_factor = (np.abs(sinT) * np.abs(cosT)) ** 1.10
    cheek_plane_boost = 1.0 + 0.062 * face_plane_band * corner_factor

    X = rx_s[:, None] * sinT * chin_taper * menton_soft * cheek_plane_boost
    Z = z_center + rz_local * cosT * (1.0 + 0.025 * face_plane_band * corner_factor)

    # Smooth natural submental sweep kept under jawline (ZERO lower-cheek furrow!)
    submental_zone = smoothstep(0.105, 0.145, VV) * (1.0 - smoothstep(0.175, 0.220, VV))
    submental_front = smoothstep(0.05, 0.55, cosT)
    Z -= 0.0018 * submental_zone * submental_front * (np.abs(sinT) ** 1.8)
    Y += 0.0010 * submental_zone * submental_front * (np.abs(sinT) ** 1.8)

    exact_neck_mask = VV <= 0.0805
    X = np.where(exact_neck_mask, rx_s[:, None] * sinT, X)
    Y = np.where(exact_neck_mask, yf_s[:, None] * np.ones_like(TH), Y)
    Z = np.where(exact_neck_mask, zf_s[:, None] * cosT, Z)

    # --- 3D Anatomical Sculpting Pass ---
    front_mask = smoothstep(-0.08, 0.32, cosT) * smoothstep(0.088, 0.150, VV) * (1.0 - smoothstep(0.93, 0.98, VV))
    xa = np.abs(X)

    # 1. Plump Youthful Latina Cheeks & Seamless Lower Cheek-to-Jaw Fullness (ZERO 3/4 diagonal hollow!)
    zygoma = gauss2d(xa - 0.040, Y - 0.072, 0.0190, 0.0170)
    # Broad continuous cheek fullness flowing effortlessly down to the jaw angle (eliminates 3/4 shadow trough!)
    cheek_jaw_bridge = gauss2d(xa - 0.036, Y - 0.032, 0.0265, 0.0360)
    lower_cheek_fill = gauss2d(xa - 0.034, Y - 0.016, 0.0220, 0.0185)
    temple_hollow = gauss2d(xa - 0.056, Y - 0.114, 0.011, 0.015)

    Z += (0.0032 * zygoma + 0.0046 * cheek_jaw_bridge + 0.0028 * lower_cheek_fill - 0.0014 * temple_hollow) * front_mask
    X += np.sign(X) * (0.0018 * zygoma + 0.0038 * cheek_jaw_bridge + 0.0024 * lower_cheek_fill - 0.0011 * temple_hollow) * front_mask

    # 2. Supraorbital Brow Ridge & Deeply Recessed Natural Orbital Sockets
    y_brow_curve = 0.1055 + 0.0056 * gauss(xa - 0.037, 0.014) - 0.0024 * smoothstep(0.038, 0.055, xa)
    brow_ridge = gauss(Y - y_brow_curve, 0.0068) * smoothstep(0.004, 0.015, xa) * (1.0 - smoothstep(0.046, 0.059, xa))
    Z += 0.0028 * brow_ridge * front_mask

    # Keep orbital cavity clean without over-indenting above outer upper lid (prevents eyeball poke-through!)
    orbit_bowl = gauss2d(xa - 0.0305, Y - 0.0910, 0.0150, 0.0108)
    medial_pocket = gauss2d(xa - 0.0165, Y - 0.0908, 0.0056, 0.0074)
    Z -= (0.0096 * orbit_bowl + 0.0042 * medial_pocket) * front_mask

    y_up, y_lo, _ = eye_aperture_curves(xa)
    in_eye_x = smoothstep(0.0135, 0.0185, xa) * (1.0 - smoothstep(0.0435, 0.0495, xa))
    # Smooth protective upper eyelid fold & gentle crease (never dips below eyeball dome!)
    upper_lid_hood = gauss(Y - (y_up + 0.0026), 0.0030) * in_eye_x
    upper_lid_crease = gauss(Y - (y_up + 0.0064), 0.0020) * in_eye_x
    lower_lid_roll = gauss(Y - (y_lo - 0.0024), 0.0028) * in_eye_x
    Z += (0.0046 * upper_lid_hood - 0.0012 * upper_lid_crease + 0.0026 * lower_lid_roll) * front_mask

    # 3. Soft Rounded Feminine Latina Nose
    nose_v = np.clip((0.0935 - Y) / (0.0935 - 0.0585), 0.0, 1.0)
    bridge_w = 0.0059 + 0.0024 * (nose_v ** 1.75)
    bridge_x_prof = np.exp(-0.5 * (xa / bridge_w) ** 2.05)
    wall_x_prof = np.exp(-0.5 * (xa / (bridge_w * 1.85)) ** 2.0)

    nose_proj = (
        0.0014
        + 0.0120 * (nose_v ** 0.94)
        + 0.0018 * gauss(Y - 0.0608, 0.0072)
    ) * smoothstep(0.0485, 0.0592, Y) * smoothstep(0.099, 0.0885, Y)
    nose_dz = nose_proj * (0.60 * bridge_x_prof + 0.40 * wall_x_prof)

    tip_lobule = 0.0042 * gauss2d(xa, Y - 0.0592, 0.0082, 0.0068)
    columella = 0.0030 * gauss2d(xa, Y - 0.0532, 0.0036, 0.0045)

    alar_wing = 0.0058 * gauss2d(xa - 0.0112, Y - 0.0548, 0.0050, 0.0040)
    alar_crease = -0.0014 * gauss2d(xa - 0.0162, Y - 0.0558, 0.0024, 0.0042)
    nx_rot = (xa - 0.0078) * 0.85 + (Y - 0.0518) * 0.52
    ny_rot = -(xa - 0.0078) * 0.52 + (Y - 0.0518) * 0.85
    nostril_cav = -0.0036 * np.exp(-0.5 * ((nx_rot / 0.0029) ** 2 + (ny_rot / 0.0016) ** 2))

    Z += (nose_dz + tip_lobule + columella + alar_wing + alar_crease + nostril_cav) * front_mask
    X += np.sign(X) * (0.0018 * gauss2d(xa - 0.0118, Y - 0.0548, 0.0046, 0.0038)) * front_mask
    Y -= (0.0008 * gauss2d(xa, Y - 0.0555, 0.0078, 0.0055)) * front_mask

    # 4. Fuller Soft Pillowy Cupid's-Bow Lips — ZERO Outer Mouth-Corner Pinch!
    philtrum_y = smoothstep(0.0360, 0.0396, Y) * (1.0 - smoothstep(0.0468, 0.0505, Y))
    philtrum_dip = -0.0010 * gauss(xa, 0.0032) * philtrum_y
    philtrum_cols = 0.0008 * gauss(xa - 0.0058, 0.0024) * philtrum_y

    mouth_t = np.clip(xa / 0.0212, 0.0, 1.2)
    mouth_env = np.clip(1.0 - mouth_t ** 2.0, 0.0, 1.0)
    y_stomion = 0.0290 - 0.00025 * gauss(xa, 0.0055) + 0.00020 * gauss(xa - 0.011, 0.0065)
    cupid_bow = 0.0017 * gauss(xa - 0.0060, 0.0040) - 0.0007 * gauss(xa, 0.0035)
    y_upper_lip = y_stomion + (0.0078 + cupid_bow) * (mouth_env ** 0.72)
    y_lower_lip = y_stomion - 0.0108 * (mouth_env ** 0.68)

    # Fade parting groove cleanly BEFORE mouth corners (eliminates modiolus pinch line completely!)
    in_mouth_x = smoothstep(0.0195, 0.0130, xa)
    u_mid = 0.5 * (y_stomion + y_upper_lip)
    u_rad = np.maximum(0.5 * (y_upper_lip - y_stomion), 0.0016)
    upper_lip_pillow = np.clip(1.0 - ((Y - u_mid) / u_rad) ** 2, 0.0, 1.0) ** 0.75 * (mouth_env ** 0.80)
    upper_tubercle = 0.0016 * gauss2d(xa, Y - (y_stomion + 0.0032), 0.0056, 0.0035)

    l_mid = 0.5 * (y_stomion + y_lower_lip)
    l_rad = np.maximum(0.5 * (y_stomion - y_lower_lip), 0.0016)
    lower_lip_pillow = np.clip(1.0 - ((Y - l_mid) / l_rad) ** 2, 0.0, 1.0) ** 0.70 * (mouth_env ** 0.75)

    # Gentle central parting crease only (ZERO corner_tuck pinch!) + soft modiolus pad blending into cheeks!
    parting_crease = -0.0011 * gauss(Y - y_stomion, 0.0016) * in_mouth_x * (0.25 + 0.75 * mouth_env)
    modiolus_soft = 0.0010 * gauss2d(xa - 0.0225, Y - (y_stomion + 0.0005), 0.0065, 0.0065)
    vermilion_rim_up = 0.0007 * gauss(Y - y_upper_lip, 0.0016) * (mouth_env ** 0.85)

    Z += (
        philtrum_dip + philtrum_cols
        + 0.0072 * upper_lip_pillow + upper_tubercle + vermilion_rim_up
        + 0.0076 * lower_lip_pillow
        + parting_crease + modiolus_soft
    ) * front_mask

    # 5. Soft Rounded Feminine Chin Pad & Gentle Labiomental Curve (strictly localized to midline — never smears onto 3/4 cheek!)
    chin_pad = 0.0046 * gauss2d(xa, Y - 0.0018, 0.0125, 0.0088)
    labio_dip = -0.0020 * gauss2d(xa, Y - 0.0142, 0.0110, 0.0040)
    Z += (chin_pad + labio_dip) * front_mask

    # 6. Hug Eyelid Margin Tightly onto Recessed Eyeball Sphere
    sd_eye = eye_signed_distance(X, Y)
    ex = np.where(X >= 0.0, EYE_X, -EYE_X)
    r2_xy = (X - ex) ** 2 + (Y - EYE_Y) ** 2
    r_hug = EYE_RADIUS + 0.00075
    z_sphere = EYE_Z + np.sqrt(np.maximum(r_hug ** 2 - r2_xy, 0.0))
    hug_w = (1.0 - smoothstep(-0.0005, 0.0046, sd_eye)) * (cosT > 0.35)
    tuck_in = (1.0 - smoothstep(-0.0015, 0.0012, sd_eye)) * (cosT > 0.35)
    Z = (1.0 - hug_w) * Z + hug_w * (z_sphere - 0.0012 * tuck_in)

    U_grid = np.broadcast_to(u_1d[None, :], (nv + 1, nu + 1))
    V_grid = np.broadcast_to((v_1d * 0.84)[:, None], (nv + 1, nu + 1))
    verts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3).astype(np.float32)
    uvs = np.stack([U_grid, V_grid], axis=-1).reshape(-1, 2).astype(np.float32)

    lock_2d = np.zeros((nv + 1, nu + 1), dtype=np.float64)
    lock_2d[v_1d <= 0.085, :] = 1.0
    lock_2d[v_1d >= 0.985, :] = 1.0
    lock_2d[:, 0] = 1.0
    lock_2d[:, -1] = 1.0
    eye_rim_lock = (1.0 - smoothstep(0.0, 0.0038, np.abs(sd_eye))) * (cosT > 0.35)
    lip_lock = gauss(Y - y_stomion, 0.0024) * in_mouth_x * (cosT > 0.35)
    nostril_lock = np.exp(-0.5 * ((nx_rot / 0.0040) ** 2 + (ny_rot / 0.0026) ** 2)) * (cosT > 0.35)
    lock_2d = np.clip(np.maximum.reduce([lock_2d, eye_rim_lock, lip_lock * 0.65, nostril_lock * 0.78]), 0.0, 1.0)

    faces = []
    stride = nu + 1
    sd_flat = sd_eye.reshape(-1)
    cos_flat = np.broadcast_to(cosT, (nv + 1, nu + 1)).reshape(-1)
    for j in range(nv):
        for i in range(nu):
            a = j * stride + i
            b = j * stride + (i + 1)
            c = (j + 1) * stride + (i + 1)
            d = (j + 1) * stride + i
            if cos_flat[a] > 0.4:
                if (sd_flat[a] + sd_flat[b] + sd_flat[c]) / 3.0 >= -0.00015:
                    faces.append([a, b, c])
                if (sd_flat[a] + sd_flat[c] + sd_flat[d]) / 3.0 >= -0.00015:
                    faces.append([a, c, d])
            else:
                faces.append([a, b, c])
                faces.append([a, c, d])
    faces = np.array(faces, dtype=np.int32)

    # Extra-smooth Taubin smoothing (12 iters) for baby-smooth seamless youthful cheeks & jaw!
    verts = taubin_smooth(verts, faces, iterations=12, lam=0.36, mu=-0.37, lock_mask=lock_2d.reshape(-1))

    v3 = verts.reshape(nv + 1, nu + 1, 3)

    # CRITICAL PASS 4 FIX — HARD MATHEMATICAL EYEBALL NON-INTERSECTION CLEARANCE!
    # Guarantees ZERO eyeball sclera or cornea sliver can EVER poke through the upper-outer
    # eyelid crease or outer corner from front OR 3/4 angles!
    vx_f, vy_f, vz_f = v3[:, :, 0], v3[:, :, 1], v3[:, :, 2]
    sd_post = eye_signed_distance(vx_f, vy_f)
    ex_post = np.where(vx_f >= 0.0, EYE_X, -EYE_X)
    r2_post = (vx_f - ex_post) ** 2 + (vy_f - EYE_Y) ** 2
    # Required minimum spherical clearance outside eyeball+cornea (r_cor_max = 0.01276):
    # Right at aperture lip (sd_post <= 0.0008): 0.01285m; on upper orbital fold (sd_post >= 0.0022): 0.01385m!
    r_clear = EYE_RADIUS + 0.00085 + 0.00105 * smoothstep(0.0005, 0.0026, sd_post)
    in_eye_dome = (r2_post < r_clear ** 2) & (cosT > 0.35) & (sd_post > -0.0004)
    z_min_clear = EYE_Z + np.sqrt(np.maximum(r_clear ** 2 - r2_post, 0.0))
    v3[:, :, 2] = np.where(in_eye_dome, np.maximum(vz_f, z_min_clear), vz_f)

    avg_seam = 0.5 * (v3[:, 0, :] + v3[:, -1, :])
    v3[:, 0, :] = avg_seam
    v3[:, -1, :] = avg_seam
    v3[seam_idx, :, 0] = NECK_SEAM_RX * np.sin(theta_1d)
    v3[seam_idx, :, 1] = NECK_SEAM_Y
    v3[seam_idx, :, 2] = NECK_SEAM_RZ * np.cos(theta_1d)
    verts = v3.reshape(-1, 3).astype(np.float32)

    return verts, uvs, faces, seam_idx, nv, nu, theta_1d


# ---------------------------------------------------------------------------
# 1b. Smooth Anatomical Eyelid Rim Collars (Tucked Cleanly at Corners — ZERO Sliver!)
# ---------------------------------------------------------------------------
def build_eyelid_rim_collar(side=+1.0):
    n_loop, n_prof = 64, 12
    s = np.linspace(0.0, 1.0, n_loop + 1)
    x_in, x_out = 0.0176, 0.0450

    t_upper = np.clip(s * 2.0, 0.0, 1.0)
    t_lower = np.clip((1.0 - s) * 2.0, 0.0, 1.0)
    is_upper = s <= 0.5
    t_x = np.where(is_upper, t_upper, t_lower)
    x_abs = x_in + t_x * (x_out - x_in)
    y_up, y_lo, _ = eye_aperture_curves(x_abs)
    y_loop = np.where(is_upper, y_up, y_lo)
    x_loop = side * x_abs

    out_y = np.where(is_upper, 1.0, -1.0) * (0.25 + 0.75 * np.maximum(np.sin(np.pi * t_x), 0.0))
    out_x = side * (t_x - 0.5) * 1.4
    olen = np.sqrt(out_x ** 2 + out_y ** 2) + 1e-6
    out_x /= olen
    out_y /= olen

    p = np.linspace(0.0, 1.0, n_prof + 1)
    # Tight inner seal against eyeball -> smooth roll -> deep recessed tuck inside HeadMesh orbital wall!
    off_out_p = np.interp(p, [0.0, 0.22, 0.45, 0.72, 1.0], [-0.0005, 0.0000, 0.0008, 0.0022, 0.0038])
    off_z_p = np.interp(p, [0.0, 0.22, 0.45, 0.72, 1.0], [-0.0010, 0.0003, 0.0008, 0.0003, -0.0012])

    V = np.zeros((n_loop + 1, n_prof + 1, 3), dtype=np.float32)
    UV = np.zeros((n_loop + 1, n_prof + 1, 2), dtype=np.float32)
    r_hug = EYE_RADIUS + 0.00052

    for j in range(n_loop + 1):
        # Smoothly taper protrusion down toward inner & outer corners so outer canthus stays 100% seamless!
        corner_fade = 0.40 + 0.60 * (max(math.sin(math.pi * float(t_x[j])), 0.0) ** 0.55)
        thick_scale = (1.15 if is_upper[j] else 0.85) * corner_fade
        for i in range(n_prof + 1):
            vx = x_loop[j] + out_x[j] * off_out_p[i] * thick_scale
            vy = y_loop[j] + out_y[j] * off_out_p[i] * thick_scale
            r2 = (vx - side * EYE_X) ** 2 + (vy - EYE_Y) ** 2
            vz = EYE_Z + math.sqrt(max(r_hug * r_hug - r2, 1e-6)) + off_z_p[i] * thick_scale
            V[j, i] = [vx, vy, vz]
            UV[j, i, 0] = 0.46 + 0.08 * (1.0 if is_upper[j] else 0.0)
            UV[j, i, 1] = 0.875 + 0.105 * p[i]

    faces = []
    stride = n_prof + 1
    for j in range(n_loop):
        for i in range(n_prof):
            a = j * stride + i
            b = j * stride + (i + 1)
            c = (j + 1) * stride + (i + 1)
            d = (j + 1) * stride + i
            if side > 0:
                faces.append([a, c, b]); faces.append([a, d, c])
            else:
                faces.append([a, b, c]); faces.append([a, c, d])
    return V.reshape(-1, 3), UV.reshape(-1, 2), np.array(faces, dtype=np.int32)


# ---------------------------------------------------------------------------
# 2. Refined Sculpted External Ears (Cleanly Embedded — Zero Protruding Back Flap!)
# ---------------------------------------------------------------------------
def build_ear_mesh(side=+1.0):
    nr, na = 24, 48
    r_1d = np.linspace(0.0, 1.0, nr + 1)
    phi_1d = np.linspace(0.0, 2.0 * np.pi, na + 1)
    RR, PP = np.meshgrid(r_1d, phi_1d, indexing="ij")
    cosP, sinP = np.cos(PP), np.sin(PP)

    r_front = np.minimum(RR / 0.66, 1.0)
    back_t = np.clip((RR - 0.66) / 0.34, 0.0, 1.0)
    r_eff = np.where(RR <= 0.66, r_front, 1.0 - 0.72 * (back_t ** 1.10))

    width_mod = 1.0 + 0.22 * sinP - 0.14 * cosP
    z_ear = 0.0110 * r_eff * cosP * width_mod - 0.0022 * (1.0 - r_eff)
    y_ear = 0.0192 * r_eff * sinP + 0.0018 * r_eff * cosP

    is_front = RR <= 0.66
    concha_dip = -0.0052 * np.exp(-0.5 * (r_front / 0.36) ** 2.2)
    antihelix = 0.0038 * gauss(r_front - 0.56, 0.10) * smoothstep(0.55, -0.35, cosP) * smoothstep(-0.75, -0.15, sinP)
    scapha = -0.0022 * gauss(r_front - 0.76, 0.075) * smoothstep(0.50, -0.25, cosP) * smoothstep(-0.65, -0.05, sinP)
    helix_rim = 0.0044 * gauss(r_front - 0.92, 0.085) * (1.0 - 0.65 * smoothstep(0.35, 0.85, cosP) * smoothstep(0.15, -0.65, sinP))
    earlobe = 0.0022 * smoothstep(-0.42, -0.88, sinP) * smoothstep(0.25, 0.85, r_front)
    tragus = 0.0032 * gauss(r_front - 0.46, 0.13) * smoothstep(0.42, 0.88, cosP) * gauss(sinP + 0.12, 0.24)

    vertical_tuck = 0.38 + 0.62 * smoothstep(-0.85, 0.65, sinP)
    base_cup = (0.0022 + 0.0050 * r_front * smoothstep(0.70, -0.70, cosP)) * vertical_tuck
    x_front = base_cup + concha_dip + antihelix + scapha + helix_rim + earlobe + tragus
    x_back = (1.0 - smoothstep(0.0, 0.75, back_t)) * (base_cup + 0.0010) - 0.0105 * (back_t ** 0.82)
    x_out = np.where(is_front, x_front, x_back)

    yaw_flare = 0.14
    x_rot = x_out * math.cos(yaw_flare) - z_ear * math.sin(yaw_flare)
    z_rot = x_out * math.sin(yaw_flare) + z_ear * math.cos(yaw_flare)
    tilt = -0.18
    y_rot = y_ear * math.cos(tilt) - z_rot * math.sin(tilt)
    z_rot2 = y_ear * math.sin(tilt) + z_rot * math.cos(tilt)

    X = side * (0.0604 + x_rot - 0.0025 * smoothstep(-0.15, -0.90, sinP))
    Y = 0.0685 + y_rot
    Z = -0.0085 + z_rot2

    verts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3).astype(np.float32)
    u_center = 0.78 if side > 0 else 0.22
    U = u_center + 0.14 * (z_ear / 0.013) * side
    V = 0.925 + 0.048 * (y_ear / 0.021)
    uvs = np.stack([np.clip(U, 0.02, 0.98), np.clip(V, 0.865, 0.99)], axis=-1).reshape(-1, 2).astype(np.float32)

    faces = []
    stride = na + 1
    for j in range(nr):
        for i in range(na):
            a = j * stride + i
            b = j * stride + (i + 1)
            c = (j + 1) * stride + (i + 1)
            d = (j + 1) * stride + i
            if side > 0:
                faces.append([a, b, c]); faces.append([a, c, d])
            else:
                faces.append([a, c, b]); faces.append([a, d, c])
    faces = np.array(faces, dtype=np.int32)
    verts = taubin_smooth(verts, faces, iterations=2, lam=0.25, mu=-0.26)
    return verts, uvs, faces


def merge_meshes(mesh_list):
    all_v, all_uv, all_f = [], [], []
    offset = 0
    for v, uv, f in mesh_list:
        all_v.append(v); all_uv.append(uv); all_f.append(f + offset)
        offset += len(v)
    return np.vstack(all_v).astype(np.float32), np.vstack(all_uv).astype(np.float32), np.vstack(all_f).astype(np.int32)


# ---------------------------------------------------------------------------
# 3. Soulful Eyes, Corneas, Cleanly Tucked Blink Eyelids & Snug Dark Lashes
# ---------------------------------------------------------------------------
def build_eyeball_meshes():
    n_lat, n_lon = 28, 40
    alpha = np.linspace(0.0, np.pi, n_lat + 1)
    phi = np.linspace(0.0, 2.0 * np.pi, n_lon + 1)
    AA, PP = np.meshgrid(alpha, phi, indexing="ij")

    r_in = EYE_RADIUS - 0.00015
    iris_flat = smoothstep(0.50, 0.12, AA)
    verts_in = np.stack([
        r_in * np.sin(AA) * np.cos(PP),
        r_in * np.sin(AA) * np.sin(PP),
        r_in * np.cos(AA) - 0.00045 * iris_flat,
    ], axis=-1).reshape(-1, 3).astype(np.float32)

    r_uv = np.minimum(AA / (0.62 * np.pi), 0.495)
    uvs_in = np.stack([0.5 + r_uv * np.cos(PP), 0.5 + r_uv * np.sin(PP)], axis=-1).reshape(-1, 2).astype(np.float32)

    r_cor = EYE_RADIUS + 0.00018
    cornea_bulge = 0.00058 * np.exp(-0.5 * (AA / 0.35) ** 2.4)
    verts_c = np.stack([
        r_cor * np.sin(AA) * np.cos(PP),
        r_cor * np.sin(AA) * np.sin(PP),
        (r_cor + cornea_bulge) * np.cos(AA),
    ], axis=-1).reshape(-1, 3).astype(np.float32)

    faces = []
    stride = n_lon + 1
    for j in range(n_lat):
        for i in range(n_lon):
            a = j * stride + i
            b = j * stride + (i + 1)
            c = (j + 1) * stride + (i + 1)
            d = (j + 1) * stride + i
            faces.append([a, c, b]); faces.append([a, d, c])
    faces = np.array(faces, dtype=np.int32)
    return (verts_in, uvs_in, faces), (verts_c, uvs_in.copy(), faces.copy())


def build_upper_eyelid_and_lashes(side=+1.0):
    """
    1. Upper blink eyelid cap (`r_lid = EYE_RADIUS + 0.00024`, strictly INSIDE HeadMesh's
       upper orbital skin fold when open at rest `rotation.x = 0`, sweeping down smoothly
       over the iris when blinking `rotation.x -> +0.62 rad` — ZERO visible cap at rest!).
    2. Snug jet-espresso curved upper lash line + 28 fanning lashes sitting tight against
       the upper almond eyelid rim with ZERO floating gap!
    """
    nu, nv = 28, 12
    t_u = np.linspace(0.0, 1.0, nu + 1)
    t_v = np.linspace(0.0, 1.0, nv + 1)
    TU, TV = np.meshgrid(t_u, t_v, indexing="ij")

    x_abs = 0.0176 + TU * (0.0450 - 0.0176)
    y_up, _, _ = eye_aperture_curves(x_abs)
    x_loc_edge = side * (x_abs - EYE_X)
    # Tuck the resting lower rim cleanly UP (+1.6mm, +2.2mm at outer corner!) behind HeadMesh's upper eyelid margin!
    outer_tuck = 0.0007 * smoothstep(0.60, 0.95, TU)
    y_loc_edge = (y_up - EYE_Y) + 0.0016 + outer_tuck

    r_lid = EYE_RADIUS + 0.00014  # Strictly tucked 0.6mm inside HeadMesh rim (ZERO outer-corner sliver!)
    z_edge = np.sqrt(np.maximum(r_lid ** 2 - x_loc_edge ** 2 - y_loc_edge ** 2, 1e-6))
    az = np.arctan2(x_loc_edge, z_edge)
    el_edge = np.arcsin(np.clip(y_loc_edge / r_lid, -0.95, 0.95))

    corner_taper = np.maximum(np.sin(np.pi * TU), 0.0) ** 0.35
    el = el_edge + TV * (0.58 * corner_taper + 0.08)
    r_shell = r_lid + 0.00018 * np.sin(np.pi * np.clip(TV * 1.4, 0.0, 1.0)) * corner_taper

    verts_lid = np.stack([
        r_shell * np.cos(el) * np.sin(az),
        r_shell * np.sin(el),
        r_shell * np.cos(el) * np.cos(az),
    ], axis=-1).reshape(-1, 3).astype(np.float32)
    uvs_lid = np.stack([0.48 + 0.04 * TU, 0.48 + 0.04 * TV], axis=-1).reshape(-1, 2).astype(np.float32)

    faces_lid = []
    stride = nv + 1
    for i in range(nu):
        for j in range(nv):
            a = i * stride + j
            b = (i + 1) * stride + j
            c = (i + 1) * stride + (j + 1)
            d = i * stride + (j + 1)
            if side > 0:
                faces_lid.append([a, b, c]); faces_lid.append([a, c, d])
            else:
                faces_lid.append([a, c, b]); faces_lid.append([a, d, c])
    faces_lid = np.array(faces_lid, dtype=np.int32)

    # Snug Dark Espresso Upper Eyelash Line + Natural Upward-Curling Lashes
    lash_meshes = []
    r_lash = EYE_RADIUS + 0.00058  # Anchored directly INTO the upper eyelid margin!
    n_base = 28
    tb = np.linspace(0.06, 0.96, n_base + 1)
    xb_abs = 0.0176 + tb * (0.0450 - 0.0176)
    yb_up, _, _ = eye_aperture_curves(xb_abs)
    xb_l = side * (xb_abs - EYE_X)
    yb_l = (yb_up - EYE_Y) - 0.00005
    zb_l = np.sqrt(np.maximum(r_lash ** 2 - xb_l ** 2 - yb_l ** 2, 1e-6))

    strip_v, strip_uv, strip_f = [], [], []
    for k in range(n_base + 1):
        thick = 0.00055 + 0.00050 * smoothstep(0.15, 0.85, tb[k])
        p0 = np.array([xb_l[k], yb_l[k] - 0.00018, zb_l[k] - 0.00025])
        p1 = np.array([xb_l[k] + side * 0.00022 * tb[k], yb_l[k] + thick * 0.48, zb_l[k] + thick * 0.95])
        strip_v.extend([p0, p1])
        strip_uv.extend([[tb[k], 0.0], [tb[k], 1.0]])
    for k in range(n_base):
        a, b, c, d = 2 * k, 2 * k + 1, 2 * (k + 1) + 1, 2 * (k + 1)
        strip_f.extend([[a, b, c], [a, c, d], [a, c, b], [a, d, c]])
    lash_meshes.append((np.array(strip_v, dtype=np.float32), np.array(strip_uv, dtype=np.float32), np.array(strip_f, dtype=np.int32)))

    n_lashes = 28
    rng = np.random.default_rng(42 if side > 0 else 43)
    for k in range(n_lashes):
        tk = 0.12 + 0.84 * (k / (n_lashes - 1))
        xa_k = 0.0176 + tk * (0.0450 - 0.0176)
        yu_k, _, _ = eye_aperture_curves(np.array([xa_k]))
        x0 = side * (xa_k - EYE_X)
        y0 = float(yu_k[0]) - EYE_Y
        z0 = math.sqrt(max((r_lash - 0.0001) ** 2 - x0 * x0 - y0 * y0, 1e-6))

        length = (0.0020 + 0.0025 * (max(math.sin(math.pi * tk ** 0.72), 0.0) ** 0.9) + 0.0008 * tk) * rng.uniform(0.92, 1.08)
        base_w = 0.00024
        fan_x = side * (0.18 + 0.56 * tk)
        n_seg = 4
        lv, luv, lf = [], [], []
        for s in range(n_seg + 1):
            fs = s / n_seg
            px = x0 + length * fs * fan_x * 0.45
            py = y0 + length * (0.08 * fs + 0.62 * (fs ** 1.85))
            pz = z0 + length * (0.85 * fs - 0.16 * (fs ** 2.2))
            w_s = base_w * (1.0 - 0.88 * fs)
            lv.append([px - w_s, py, pz]); lv.append([px + w_s, py, pz])
            luv.append([0.0, fs]); luv.append([1.0, fs])
        for s in range(n_seg):
            a, b, c, d = 2 * s, 2 * s + 1, 2 * (s + 1) + 1, 2 * (s + 1)
            lf.extend([[a, b, c], [a, c, d], [a, c, b], [a, d, c]])
        lash_meshes.append((np.array(lv, dtype=np.float32), np.array(luv, dtype=np.float32), np.array(lf, dtype=np.int32)))

    return (verts_lid, uvs_lid, faces_lid), merge_meshes(lash_meshes)


# ---------------------------------------------------------------------------
# 4. Hero Crown-Braided Wavy Hair (`HairRoot`)
#    - Lower natural hairline (-7.5mm) + narrow crisp center part + combed lock relief
#    - Tightly tucked lower-side scalp perimeter (ZERO grey flap behind left ear/hoop!)
#    - 36 soft feathered alpha-cutout forehead/temple baby-hair wisps breaking up the edge!
#    - Prominent twin 3-strand French crown braids + 136 lush high-segment wavy strands!
# ---------------------------------------------------------------------------
def body_collision_push(pts):
    p = pts.copy()
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    mask_h = (y > 0.005) & (y < 0.110)
    if np.any(mask_h):
        xh, yh, zh = x[mask_h].copy(), y[mask_h] - 0.088, z[mask_h] + 0.006
        rx, ry, rz = 0.068, 0.095, 0.088
        d = np.sqrt((xh / rx) ** 2 + (yh / ry) ** 2 + (zh / rz) ** 2)
        hit = d < 1.0
        if np.any(hit):
            scale = 1.0 / np.maximum(d, 1e-4)
            p[mask_h, 0] = np.where(hit, xh * scale, xh)
            p[mask_h, 1] = np.where(hit, yh * scale + 0.088, y[mask_h])
            p[mask_h, 2] = np.where(hit, zh * scale - 0.006, z[mask_h])

    mask_n = (y <= 0.02) & (y >= -0.085)
    if np.any(mask_n):
        xn, zn = p[mask_n, 0], p[mask_n, 2]
        rx, rz = 0.055, 0.057
        d = np.sqrt((xn / rx) ** 2 + (zn / rz) ** 2)
        hit = d < 1.0
        if np.any(hit):
            scale = 1.0 / np.maximum(d, 1e-4)
            p[mask_n, 0] = np.where(hit, xn * scale, xn)
            p[mask_n, 2] = np.where(hit, zn * scale, zn)

    mask_s = y < -0.065
    if np.any(mask_s):
        xs, ys, zs = p[mask_s, 0], p[mask_s, 1], p[mask_s, 2]
        t_sh = np.clip((-0.065 - ys) / 0.10, 0.0, 1.0)
        rx_s = 0.068 + 0.125 * smoothstep(0.0, 1.0, t_sh)
        rz_s = 0.064 + 0.048 * smoothstep(0.0, 1.0, t_sh)
        zc = zs + 0.010
        d = np.sqrt((xs / rx_s) ** 2 + (zc / rz_s) ** 2)
        hit = d < 1.0
        if np.any(hit):
            scale = 1.0 / np.maximum(d, 1e-4)
            p[mask_s, 0] = np.where(hit, xs * scale, xs)
            p[mask_s, 2] = np.where(hit, zc * scale - 0.010, zs)
    return p


def build_hair_scalp_cap(head_verts=None):
    """
    Realistic CENTER-PARTED combed dark-espresso scalp cap matching ref_02 Left & Right:
      - True 3D recessed center hair part descending cleanly to the forehead (x=0),
        dipping cleanly below HeadMesh along a crisp 1.6mm part slit to reveal real warm
        scalp skin in the part groove (just like ref_02!)
      - Twin softly voluminous parted hair halves flanking the part, sculpted with
        DIAGONAL combed lock grooves sweeping outward & back into the twin French braids
        (ZERO horizontal headband banding!)
      - Exact spherical-map skull-clearance enforcement against `head_verts` so HeadMesh
        can NEVER poke through HairScalp near the upper-left/right parietal braid edge!
      - Diagonal combed UVs (`U` across locks, `V` flowing diagonally back into braids!)
      - Soft organic undulating feminine hairline + curved sideburn sweep toward ears!
    """
    nu, nv = 116, 64
    s_part = np.linspace(0.0, 1.0, nv + 1)
    s_lat = np.linspace(-1.0, 1.0, nu + 1)
    SP, SL = np.meshgrid(s_part, s_lat, indexing="ij")
    sla = np.abs(SL)
    sgn = np.sign(SL)

    # Natural forehead center-part hairline (0.1485) rising smoothly into exact crown dome (y ~ 0.1950m!)
    # Flush front-edge profile hugging HeadMesh closely from y=0.1485..0.165 (ZERO forehead ledge or dark band!)
    sp_k = np.array([0.0, 0.05, 0.14, 0.28, 0.46, 0.66, 0.84, 1.0])
    ys_k = np.array([0.1485, 0.1590, 0.1755, 0.1882, 0.1908, 0.1742, 0.1150, 0.0150])
    zs_k = np.array([0.0862, 0.0804, 0.0658, 0.0355, -0.0100, -0.0620, -0.0950, -0.0800])
    ys = PchipInterpolator(sp_k, ys_k)(s_part)[:, None]
    zs = PchipInterpolator(sp_k, zs_k)(s_part)[:, None]

    # Soft feminine temple & sideburn curve hugging cleanly over the ear (SP<=0.46)
    # and tucking tightly behind nape below earlobe (SP>=0.66 -> ZERO flap behind hoop!)
    yp_k = np.array([0.1170, 0.1090, 0.0960, 0.0820, 0.0690, 0.0540, 0.0340, 0.0120])
    zp_k = np.array([0.0460, 0.0380, 0.0230, 0.0050, -0.0140, -0.0350, -0.0560, -0.0660])
    xp_k = np.array([0.0628, 0.0665, 0.0686, 0.0690, 0.0672, 0.0595, 0.0460, 0.0360])
    yp = PchipInterpolator(sp_k, yp_k)(s_part)[:, None]
    zp = PchipInterpolator(sp_k, zp_k)(s_part)[:, None]
    xp = PchipInterpolator(sp_k, xp_k)(s_part)[:, None]

    arc = np.sin(0.5 * np.pi * sla)
    # TRUE 3D CENTER HAIR PART: sharp narrow trough descending all the way to forehead (SP=0)
    part_len = 1.0 - smoothstep(0.42, 0.68, SP)
    part_trough = -0.0056 * np.exp(-0.5 * (sla / 0.019) ** 2) * part_len
    # Distinct twin softly rounded parted hair halves flanking the part (gradual ramp from SP=0 -> ZERO step!)
    part_flank_lift = 0.0046 * np.exp(-0.5 * ((sla - 0.19) / 0.17) ** 2) * part_len * smoothstep(0.0, 0.16, SP)
    crown_dome = 0.0044 * np.sin(np.pi * sla) * (1.0 - 0.52 * SP) * smoothstep(0.0, 0.18, SP)

    # Soft natural feminine hairline shape matching ref_02 (rounded forehead arch, soft temples!)
    hairline_undul = (
        -0.0010 * np.exp(-0.5 * ((sla - 0.22) / 0.14) ** 2)
        + 0.0014 * np.exp(-0.5 * ((sla - 0.56) / 0.16) ** 2)
        + 0.0004 * np.sin(sla * 22.0 + 0.6) * np.sin(np.pi * sla)
    ) * (1.0 - smoothstep(0.0, 0.24, SP))

    # DIAGONAL COMBED HAIR-LOCK GROOVES radiating backward & outward right from hairline roots into twin braids!
    diag_coord = SP * 1.15 - sla * 0.72
    comb_relief = (
        0.0014 * np.sin(diag_coord * 46.0)
        + 0.0009 * np.sin(diag_coord * 86.0 + 1.2)
        + 0.0005 * np.sin((SP * 0.5 - sla * 1.25) * 64.0)
    ) * smoothstep(0.022, 0.10, sla) * smoothstep(0.0, 0.055, SP)

    X = sgn * (xp * (arc ** 0.94) + (0.0064 * np.sin(np.pi * sla) * smoothstep(0.0, 0.16, SP) * (0.20 + 0.80 * np.sin(np.pi * SP)) + 0.65 * comb_relief) * (1.0 - 0.45 * smoothstep(0.55, 1.0, SP)))
    arch_y_t = sla ** 1.70
    # Match rounded frontal cranium curvature (sla**2.15 instead of flat chord sla**1.56) so HairScalp emerges right at the hairline across the entire forehead (ZERO exposed flat painted headband!)
    arch_z_t = sla ** 2.15
    Y = (1.0 - arch_y_t) * ys + arch_y_t * yp + crown_dome * (1.0 - 0.55 * SP) + part_flank_lift + part_trough + hairline_undul + 0.75 * comb_relief
    Z = (1.0 - arch_z_t) * zs + arch_z_t * zp - 0.0062 * np.sin(np.pi * sla) * smoothstep(0.30, 0.95, SP) + part_trough * 0.55 * (1.0 - smoothstep(0.15, 0.45, SP))

    # Razor-smooth flush root taper right at forehead/temple emergence (NO shadow ledge and NO submerged band!)
    front_tuck = np.exp(-0.5 * (SP / 0.016) ** 2)
    Z -= 0.0012 * front_tuck * (1.0 - 0.15 * sla)
    X -= sgn * 0.0012 * front_tuck * sla

    verts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3).astype(np.float64)

    # PASS 5 MATHEMATICAL SKULL-CLEARANCE PROJECTION:
    # Eliminates Pass 4's faint upper-left/right parietal braid-edge skull poke-through (03_portrait_34) 100%!
    if head_verts is not None:
        c_skull = np.array([0.0, 0.088, -0.008], dtype=np.float64)
        hv = head_verts.astype(np.float64)
        # Keep only cranial dome vertices above jaw/ear base for clean spherical heightfield
        hv_d = hv - c_skull[None, :]
        hr = np.linalg.norm(hv_d, axis=1)
        hth = np.arctan2(hv_d[:, 0], hv_d[:, 2])  # [-pi, pi]
        hph = np.arcsin(np.clip(hv_d[:, 1] / np.maximum(hr, 1e-6), -1.0, 1.0))  # [-pi/2, pi/2]

        nth, nph = 180, 90
        r_map = np.zeros((nph, nth), dtype=np.float64)
        ith = np.clip(((hth + np.pi) / (2.0 * np.pi) * (nth - 1)).astype(np.int32), 0, nth - 1)
        iph = np.clip(((hph + 0.5 * np.pi) / np.pi * (nph - 1)).astype(np.int32), 0, nph - 1)
        np.maximum.at(r_map, (iph, ith), hr)
        # Dilate + smooth slightly to bridge mesh quads without sharp facets
        from scipy.ndimage import maximum_filter
        r_map = maximum_filter(r_map, size=3, mode="nearest")
        r_map = gaussian_filter(r_map, sigma=1.1, mode="nearest")

        sv_d = verts - c_skull[None, :]
        sr = np.linalg.norm(sv_d, axis=1)
        sth = np.arctan2(sv_d[:, 0], sv_d[:, 2])
        sph = np.arcsin(np.clip(sv_d[:, 1] / np.maximum(sr, 1e-6), -1.0, 1.0))
        fth = np.clip((sth + np.pi) / (2.0 * np.pi) * (nth - 1), 0.0, nth - 1.001)
        fph = np.clip((sph + 0.5 * np.pi) / np.pi * (nph - 1), 0.0, nph - 1.001)
        t0 = np.floor(fth).astype(np.int32); t1 = np.minimum(t0 + 1, nth - 1); ft = fth - t0
        p0 = np.floor(fph).astype(np.int32); p1 = np.minimum(p0 + 1, nph - 1); fp = fph - p0
        r_head_at_s = (
            (r_map[p0, t0] * (1.0 - ft) + r_map[p0, t1] * ft) * (1.0 - fp)
            + (r_map[p1, t0] * (1.0 - ft) + r_map[p1, t1] * ft) * fp
        )

        sp_f = SP.reshape(-1)
        sla_f = sla.reshape(-1)
        # Preserve narrow center-part trough (sla < 0.032) AND flush forehead root tuck (SP < 0.025)
        # AND nape tuck behind earlobe (SP > 0.72, sla > 0.85), while guaranteeing +2.4mm..+3.2mm clearance across crown & parietal!
        part_keep = smoothstep(0.024, 0.068, sla_f) + smoothstep(0.45, 0.65, sp_f)
        part_keep = np.clip(part_keep, 0.0, 1.0)
        front_ramp = smoothstep(0.015, 0.085, sp_f)
        nape_fade = 1.0 - smoothstep(0.72, 0.94, sp_f) * smoothstep(0.76, 0.96, sla_f)
        clear_margin = (0.0024 + 0.0010 * np.sin(np.pi * np.clip(sla_f, 0.0, 1.0))) * part_keep * front_ramp * nape_fade
        r_target = r_head_at_s + clear_margin
        # Apply smooth radial push ONLY where scalp falls below target clearance
        push = np.maximum(0.0, r_target - sr) * part_keep * front_ramp * nape_fade
        # Keep combed relief intact on top of pushed skull clearance!
        verts = c_skull[None, :] + sv_d * ((sr + push) / np.maximum(sr, 1e-6))[:, None]

    verts = verts.astype(np.float32)

    # DIAGONAL COMBED UVs: U varies across diagonal locks, V runs along hair sweep from center part -> braids!
    # Eliminates horizontal headband stripes in face_hair_albedo & face_hair_normal 100%!
    U_hair = (SP * 3.2 - sla * 1.9)
    V_hair = np.clip(sla * 0.85 + SP * 0.45, 0.0, 1.0)
    uvs = np.stack([U_hair, V_hair], axis=-1).reshape(-1, 2).astype(np.float32)

    faces = []
    stride = nu + 1
    for j in range(nv):
        for i in range(nu):
            a = j * stride + i
            b = j * stride + (i + 1)
            c = (j + 1) * stride + (i + 1)
            d = (j + 1) * stride + i
            faces.append([a, b, c]); faces.append([a, c, d])
    faces = np.array(faces, dtype=np.int32)
    verts = taubin_smooth(verts, faces, iterations=1, lam=0.20, mu=-0.21)
    return verts, uvs, faces


def build_three_strand_crown_braid(side=+1.0):
    """
    Sculpted, prominent 3-strand French/Dutch crown braid starting tightly near the front center part
    (clearly framing both upper forehead corners in Front & 3/4 views just like ref_02!)
    and sweeping back behind the ear into the cascading waves.
    """
    ctrl = np.array([
        [side * 0.013, 0.165,  0.064],   # Nestled smoothly into front hair dome flanking center part
        [side * 0.036, 0.176,  0.049],   # Woven cleanly into upper-front crown dome (ZERO far-side 3/4 bump!)
        [side * 0.055, 0.172,  0.026],   # Upper temple arch
        [side * 0.066, 0.155, -0.004],   # Parietal sweep
        [side * 0.070, 0.131, -0.025],   # Above & behind ear
        [side * 0.068, 0.100, -0.044],   # Behind upper ear
        [side * 0.061, 0.068, -0.058],   # Behind earlobe
        [side * 0.047, 0.032, -0.072],   # Merging cleanly into back waves
        [side * 0.031, 0.002, -0.080],   # Tucked tail
    ], dtype=np.float64)

    t_k = np.linspace(0.0, 1.0, len(ctrl))
    spl_x = CubicSpline(t_k, ctrl[:, 0])
    spl_y = CubicSpline(t_k, ctrl[:, 1])
    spl_z = CubicSpline(t_k, ctrl[:, 2])

    n_steps, n_ring = 114, 10
    ts = np.linspace(0.0, 1.0, n_steps + 1)
    pts = np.stack([spl_x(ts), spl_y(ts), spl_z(ts)], axis=-1)
    tang = np.stack([spl_x(ts, 1), spl_y(ts, 1), spl_z(ts, 1)], axis=-1)
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-8)

    head_c = np.array([0.0, 0.092, -0.010])
    rad = pts - head_c[None, :]
    N = rad - np.sum(rad * tang, axis=1, keepdims=True) * tang
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-8)
    B = np.cross(tang, N)
    B /= np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-8)

    freq = 2.0 * np.pi * 9.5
    braid_meshes = []

    for strand_k in range(3):
        phase = strand_k * (2.0 * np.pi / 3.0)
        taper = smoothstep(0.0, 0.24, ts) * (1.0 - 0.70 * smoothstep(0.76, 1.0, ts))
        amp_B = (0.0050 + 0.0012 * np.sin(np.pi * ts)) * (0.22 + 0.78 * taper)
        amp_N = (0.0022 + 0.0007 * np.sin(np.pi * ts)) * (0.22 + 0.78 * taper)

        off_B = amp_B * np.sin(freq * ts + phase)
        off_N = amp_N * np.sin(2.0 * freq * ts + 2.0 * phase) - 0.0003 * taper - 0.0030 * (1.0 - taper)
        center_k = pts + B * off_B[:, None] + N * off_N[:, None]

        dt = np.gradient(center_k, axis=0)
        dt /= np.maximum(np.linalg.norm(dt, axis=1, keepdims=True), 1e-8)
        n_loc = N - np.sum(N * dt, axis=1, keepdims=True) * dt
        n_loc /= np.maximum(np.linalg.norm(n_loc, axis=1, keepdims=True), 1e-8)
        b_loc = np.cross(dt, n_loc)
        b_loc /= np.maximum(np.linalg.norm(b_loc, axis=1, keepdims=True), 1e-8)

        ang = np.linspace(0.0, 2.0 * np.pi, n_ring + 1)
        r_wide = (0.0058 + 0.0013 * np.sin(np.pi * ts)) * (0.28 + 0.72 * taper)
        r_thick = (0.0038 + 0.0007 * np.sin(np.pi * ts)) * (0.28 + 0.72 * taper)

        V_s = np.zeros((n_steps + 1, n_ring + 1, 3), dtype=np.float32)
        UV_s = np.zeros((n_steps + 1, n_ring + 1, 2), dtype=np.float32)
        for j in range(n_steps + 1):
            V_s[j] = center_k[j] + (r_wide[j] * np.cos(ang))[:, None] * b_loc[j] + (r_thick[j] * np.sin(ang))[:, None] * n_loc[j]
            UV_s[j, :, 0] = ang / (2.0 * np.pi)
            UV_s[j, :, 1] = ts[j] * 4.5

        faces_s = []
        stride = n_ring + 1
        for j in range(n_steps):
            for i in range(n_ring):
                a = j * stride + i
                b = j * stride + (i + 1)
                c = (j + 1) * stride + (i + 1)
                d = (j + 1) * stride + i
                faces_s.append([a, b, c]); faces_s.append([a, c, d])
        braid_meshes.append((V_s.reshape(-1, 3), UV_s.reshape(-1, 2), np.array(faces_s, dtype=np.int32)))

    return merge_meshes(braid_meshes)


def build_wavy_ribbon_strand(root_pos, length, width, yaw, tilt_back, wave_amp, wave_freq, wave_phase,
                             flare_x=0.0, out_arch=0.018, camber=0.0035, n_seg=28, n_w=4):
    """High-resolution (n_seg=28) silky curved wavy ribbon strand (ZERO polygonal kinks!)."""
    ts = np.linspace(0.0, 1.0, n_seg + 1)
    us = np.linspace(-1.0, 1.0, n_w + 1)

    wave_env = smoothstep(0.14, 0.48, ts) * (1.0 - 0.10 * ts)
    w_lat = wave_amp * wave_env * np.sin(wave_freq * ts + wave_phase)
    w_depth = 0.48 * wave_amp * wave_env * np.cos(wave_freq * ts + wave_phase + 0.65)

    emerge = smoothstep(0.0, 0.28, ts)
    cx = root_pos[0] + flare_x * (ts ** 1.15) + w_lat * math.cos(yaw)
    cy = root_pos[1] - length * (ts ** 1.02)
    cz = root_pos[2] - out_arch * emerge - tilt_back * (ts ** 1.16) + w_lat * math.sin(yaw) + w_depth
    cz = np.minimum(cz, -0.018)

    spine = np.stack([cx, cy, cz], axis=-1)
    pushed = body_collision_push(spine)
    push_w = smoothstep(0.12, 0.30, ts)[:, None]
    spine = spine * (1.0 - push_w) + pushed * push_w
    spine[:, 2] = np.minimum(spine[:, 2], -0.016)

    tang = np.gradient(spine, axis=0)
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-8)

    out_dir = np.stack([spine[:, 0], np.zeros_like(spine[:, 1]), spine[:, 2] + 0.015], axis=-1)
    out_len = np.linalg.norm(out_dir, axis=1, keepdims=True)
    out_dir = np.where(out_len > 1e-4, out_dir / np.maximum(out_len, 1e-4), np.array([0.0, 0.0, -1.0]))
    N = out_dir - np.sum(out_dir * tang, axis=1, keepdims=True) * tang
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-8)
    B = np.cross(tang, N)
    B /= np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-8)

    root_taper = 0.22 + 0.78 * smoothstep(0.0, 0.18, ts)
    tip_taper = 1.0 - 0.56 * (ts ** 2.3)
    w_prof = width * root_taper * tip_taper

    V = np.zeros((n_seg + 1, n_w + 1, 3), dtype=np.float32)
    UV = np.zeros((n_seg + 1, n_w + 1, 2), dtype=np.float32)
    for j in range(n_seg + 1):
        camber_off = camber * (1.0 - us ** 2) * root_taper[j] * (1.0 - 0.50 * ts[j])
        V[j] = spine[j] + (0.5 * w_prof[j] * us)[:, None] * B[j] + camber_off[:, None] * N[j]
        UV[j, :, 0] = 0.5 * (us + 1.0)
        UV[j, :, 1] = ts[j]

    faces = []
    stride = n_w + 1
    for j in range(n_seg):
        for i in range(n_w):
            a = j * stride + i
            b = j * stride + (i + 1)
            c = (j + 1) * stride + (i + 1)
            d = (j + 1) * stride + i
            faces.append([a, b, c]); faces.append([a, c, d])
    return V.reshape(-1, 3), UV.reshape(-1, 2), np.array(faces, dtype=np.int32)


def build_all_hair_strands():
    """
    136 lush, full-volume layered wavy dark espresso locks (44 behind-ear framing curls
    + 92 fuller cascading back wave layers!) with smooth high-segment curves & zero
    sawtooth edge notches!
    """
    rng = np.random.default_rng(2026)
    left_strands, right_strands, back_strands = [], [], []

    # 1. Behind-ear framing wavy curls peeking softly beside jaw & gold hoops (22 per side = 44)
    for side in (+1.0, -1.0):
        target_list = left_strands if side > 0 else right_strands
        for k in range(22):
            fk = k / 21.0
            rx = side * (0.052 + 0.008 * math.sin(fk * math.pi) + rng.uniform(-0.004, 0.004))
            ry = 0.086 - 0.058 * fk + rng.uniform(-0.007, 0.007)
            rz = -0.026 - 0.044 * fk + rng.uniform(-0.005, 0.005)
            length = 0.21 + 0.12 * fk + rng.uniform(-0.02, 0.025)
            width = 0.029 + 0.013 * (1.0 - 0.35 * fk) + rng.uniform(-0.003, 0.004)
            flare_x = side * (0.036 + 0.022 * (1.0 - fk) + rng.uniform(-0.005, 0.008))
            tilt_back = 0.042 + 0.032 * fk + rng.uniform(-0.005, 0.008)
            target_list.append(build_wavy_ribbon_strand(
                (rx, ry, rz), length, width, side * (0.28 + 0.40 * fk), tilt_back,
                wave_amp=0.009 + 0.006 * rng.uniform(0.5, 1.2),
                wave_freq=rng.uniform(8.5, 12.5), wave_phase=rng.uniform(0, 6.28),
                flare_x=flare_x, out_arch=0.014, camber=0.004,
            ))

    # 2. Lush Full-Volume Back Cascading Waves (92 overlapping strands in 4 tiers -> rich back hair in 05!)
    # Tier A: Deep broad inner under-curtain (28 broad waves)
    for k in range(28):
        ang = np.interp(k / 27.0, [0.0, 1.0], [-1.32, 1.32])
        r_occ = 0.062
        rx = r_occ * math.sin(ang) * 0.86
        rz = -r_occ * math.cos(ang) - 0.006
        ry = 0.105 - 0.035 * abs(math.sin(ang)) + rng.uniform(-0.010, 0.010)
        back_strands.append(build_wavy_ribbon_strand(
            (rx, ry, rz), length=0.33 + 0.07 * math.cos(ang), width=0.046,
            yaw=ang * 0.42, tilt_back=0.046 + 0.016 * math.cos(ang),
            wave_amp=rng.uniform(0.008, 0.013), wave_freq=rng.uniform(8.0, 11.5),
            wave_phase=rng.uniform(0, 6.28), flare_x=0.056 * math.sin(ang),
            out_arch=0.020, camber=0.005,
        ))

    # Tier B: Mid-depth lush wavy hero locks (28 strands)
    for k in range(28):
        ang = np.interp(k / 27.0, [0.0, 1.0], [-1.38, 1.38])
        r_occ = 0.066
        rx = r_occ * math.sin(ang) * 0.88 + rng.uniform(-0.004, 0.004)
        rz = -r_occ * math.cos(ang) - 0.008
        ry = 0.114 - 0.038 * abs(math.sin(ang)) + rng.uniform(-0.012, 0.012)
        back_strands.append(build_wavy_ribbon_strand(
            (rx, ry, rz), length=0.35 + 0.06 * math.cos(ang), width=0.034,
            yaw=ang * 0.46, tilt_back=0.055 + 0.018 * math.cos(ang),
            wave_amp=rng.uniform(0.010, 0.016), wave_freq=rng.uniform(9.5, 13.5),
            wave_phase=rng.uniform(0, 6.28), flare_x=0.066 * math.sin(ang),
            out_arch=0.023, camber=0.0045,
        ))

    # Tier C: Upper-back sculpted S-wave ribbons cascading below braids (20 strands)
    for k in range(20):
        ang = np.interp(k / 19.0, [0.0, 1.0], [-1.30, 1.30])
        r_occ = 0.068
        rx = r_occ * math.sin(ang) * 0.90
        rz = -r_occ * math.cos(ang) - 0.010
        ry = 0.095 - 0.030 * abs(math.sin(ang)) + rng.uniform(-0.012, 0.012)
        back_strands.append(build_wavy_ribbon_strand(
            (rx, ry, rz), length=0.30 + 0.07 * math.cos(ang), width=0.026,
            yaw=ang * 0.48, tilt_back=0.064 + 0.020 * math.cos(ang),
            wave_amp=rng.uniform(0.012, 0.019), wave_freq=rng.uniform(10.0, 14.5),
            wave_phase=rng.uniform(0, 6.28), flare_x=0.074 * math.sin(ang),
            out_arch=0.025, camber=0.004,
        ))

    # Tier D: Outer soft wavy surface locks (16 strands)
    for k in range(16):
        ang = np.interp(k / 15.0, [0.0, 1.0], [-1.42, 1.42])
        r_occ = 0.070
        rx = r_occ * math.sin(ang) * 0.92
        rz = -r_occ * math.cos(ang) - 0.012
        ry = 0.080 - 0.026 * abs(math.sin(ang)) + rng.uniform(-0.012, 0.012)
        back_strands.append(build_wavy_ribbon_strand(
            (rx, ry, rz), length=0.27 + 0.08 * math.cos(ang), width=0.020,
            yaw=ang * 0.50, tilt_back=0.070 + 0.022 * math.cos(ang),
            wave_amp=rng.uniform(0.013, 0.020), wave_freq=rng.uniform(10.5, 14.5),
            wave_phase=rng.uniform(0, 6.28), flare_x=0.082 * math.sin(ang),
            out_arch=0.026, camber=0.0035,
        ))

    return merge_meshes(left_strands), merge_meshes(right_strands), merge_meshes(back_strands)


# ---------------------------------------------------------------------------
# 5. Pierced 18k Gold Hoop Earrings
# ---------------------------------------------------------------------------
def build_gold_hoop_earring(side=+1.0, R=0.0140, r_tube=0.00095):
    nu, nv = 48, 12
    u = np.linspace(0.0, 2.0 * np.pi, nu + 1)
    v = np.linspace(0.0, 2.0 * np.pi, nv + 1)
    UU, VV = np.meshgrid(u, v, indexing="ij")

    cy = -R + (R + r_tube * np.cos(VV)) * np.cos(UU)
    cz = (R + r_tube * np.cos(VV)) * np.sin(UU)
    cx = r_tube * np.sin(VV)

    tilt = side * 0.10
    X = cx * math.cos(tilt) - cy * math.sin(tilt)
    Y = cx * math.sin(tilt) + cy * math.cos(tilt)
    Z = cz

    verts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3).astype(np.float32)
    uvs = np.stack([UU / (2.0 * np.pi), VV / (2.0 * np.pi)], axis=-1).reshape(-1, 2).astype(np.float32)

    faces = []
    stride = nv + 1
    for i in range(nu):
        for j in range(nv):
            a = i * stride + j
            b = (i + 1) * stride + j
            c = (i + 1) * stride + (j + 1)
            d = i * stride + (j + 1)
            faces.append([a, b, c]); faces.append([a, c, d])
    return verts, uvs, np.array(faces, dtype=np.int32)


# ---------------------------------------------------------------------------
# 6. Photorealistic Reference-Guided 4K (4096x4096) PBR Texture Baker
#    - 4K face_albedo.png, face_normal.png (anatomical pore zones + lips + brows),
#      face_roughness.png (Jimenez GDC 2013 anatomical sebum zones),
#      face_ao.png (baked cavity AO, 1.0 pure white at NECK_SEAM),
#      and 2K face_thickness.png (exact 135/255 at NECK_SEAM).
# ---------------------------------------------------------------------------
def bake_face_pbr_textures(head_verts, head_uvs, head_faces, head_nv, head_nu, theta_1d, tex_size=4096):
    t0 = time.time()
    print(f"Baking {tex_size}x{tex_size} Pass 5 4K PBR face textures (albedo, pore-zone normal, Jimenez sebum roughness, cavity AO, thickness)...")

    ref_img = np.array(Image.open(REF_PORTRAIT).convert("RGB"), dtype=np.float32)
    H_ref, _, _ = ref_img.shape
    left_panel = ref_img[:, :682, :]

    py_grid, px_grid = np.mgrid[0:H_ref, 0:682].astype(np.float32)
    rx_m = (px_grid - REF_CX) * REF_SX
    ry_m = EYE_Y - (py_grid - REF_EYE_PY) * REF_SY

    skin_like = (
        (left_panel[:, :, 0] > 95) & (left_panel[:, :, 0] > left_panel[:, :, 2] * 1.15)
        & (np.abs(rx_m) < 0.062) & (ry_m > -0.010) & (ry_m < 0.152)
    ).astype(np.float32)
    in_eye_ref = eye_signed_distance(rx_m, ry_m) < 0.005
    in_brow_ref = (np.abs(ry_m - (0.106 + 0.005 * gauss(np.abs(rx_m) - 0.037, 0.015))) < 0.007) & (np.abs(rx_m) > 0.010) & (np.abs(rx_m) < 0.056)
    in_lip_ref = (np.abs(rx_m) < 0.025) & (ry_m > 0.018) & (ry_m < 0.038)
    clean_skin = skin_like * (~in_eye_ref) * (~in_brow_ref) * (~in_lip_ref)

    blur_rgb = np.zeros_like(left_panel)
    blur_w = gaussian_filter(clean_skin, sigma=30.0) + 1e-5
    for c in range(3):
        blur_rgb[:, :, c] = gaussian_filter(left_panel[:, :, c] * clean_skin, sigma=30.0) / blur_w

    target_skin = BASE_SKIN_RGB[None, None, :]
    gain = np.clip(target_skin / np.maximum(blur_rgb, 45.0), 0.72, 1.42)
    delit_panel = np.clip(left_panel * (0.18 + 0.82 * gain), 0.0, 255.0)

    # Gently brighten subtle residual lower-cheek lateral shadow in ref_02 so 3/4 cheeks read radiant & plump
    lower_cheek_ref = (
        gauss2d(np.abs(rx_m) - 0.038, ry_m - 0.030, 0.016, 0.018) * clean_skin
    )
    delit_panel = np.clip(
        delit_panel * (1.0 - 0.22 * lower_cheek_ref[:, :, None]) + target_skin * (0.22 * lower_cheek_ref[:, :, None]),
        0.0, 255.0,
    )

    # Gently soften ONLY the bright specular highlight strictly inside LOWER lip vermilion
    lower_lip_mask = (np.abs(rx_m) < 0.018) & (ry_m > 0.0205) & (ry_m < 0.0272)
    lip_luma = 0.299 * delit_panel[:, :, 0] + 0.587 * delit_panel[:, :, 1] + 0.114 * delit_panel[:, :, 2]
    lip_spec = lower_lip_mask & (lip_luma > 165.0)
    if np.any(lip_spec):
        lip_non_spec = (lower_lip_mask & (~lip_spec) & (lip_luma > 95.0))
        if np.any(lip_non_spec):
            rosy_lip_col = delit_panel[lip_non_spec].mean(axis=0)
            spec_w = gaussian_filter(smoothstep(152.0, 185.0, lip_luma) * lower_lip_mask.astype(np.float32), sigma=1.4)
            delit_panel = delit_panel * (1.0 - 0.82 * spec_w[:, :, None]) + rosy_lip_col[None, None, :] * (0.82 * spec_w[:, :, None])

    # Subtle edge-preserving detail boost on ref panel before 4K sampling (keeps freckles & lash roots crisp!)
    delit_blur = np.stack([gaussian_filter(delit_panel[:, :, c], sigma=1.4) for c in range(3)], axis=-1)
    delit_panel = np.clip(delit_panel + 0.24 * (delit_panel - delit_blur), 0.0, 255.0)

    n_head_verts = (head_nv + 1) * (head_nu + 1)
    hv = head_verts[:n_head_verts].reshape(head_nv + 1, head_nu + 1, 3)

    u_tex = np.linspace(0.0, 1.0, tex_size, dtype=np.float32)
    v_tex = np.linspace(0.0, 1.0, tex_size, dtype=np.float32)
    gv = np.clip(v_tex / 0.84, 0.0, 1.0) * head_nv
    gu = u_tex * head_nu
    j0 = np.floor(gv).astype(np.int32)
    j1 = np.minimum(j0 + 1, head_nv)
    fj = (gv - j0)[:, None]
    i0 = np.floor(gu).astype(np.int32)
    i1 = np.minimum(i0 + 1, head_nu)
    fi = (gu - i0)[None, :]

    def interp_grid(arr):
        a00 = arr[j0][:, i0]; a01 = arr[j0][:, i1]
        a10 = arr[j1][:, i0]; a11 = arr[j1][:, i1]
        return (a00 * (1 - fi) + a01 * fi) * (1 - fj) + (a10 * (1 - fi) + a11 * fi) * fj

    X3 = interp_grid(hv[:, :, 0])
    Y3 = interp_grid(hv[:, :, 1])
    Z3 = interp_grid(hv[:, :, 2])
    XA3 = np.abs(X3)

    # Smooth macro azimuth cos(theta) across front face (ZERO horizontal tan lip stripe!)
    theta_tex = np.interp(gu, np.arange(head_nu + 1), theta_1d).astype(np.float32)
    COS_MACRO = np.cos(theta_tex)[None, :]

    px_sample = REF_CX + X3 / REF_SX
    py_sample = REF_EYE_PY - (Y3 - EYE_Y) / REF_SY
    px0 = np.clip(np.floor(px_sample).astype(np.int32), 0, 680)
    py0 = np.clip(np.floor(py_sample).astype(np.int32), 0, H_ref - 2)
    fx = np.clip(px_sample - px0, 0.0, 1.0)[:, :, None]
    fy = np.clip(py_sample - py0, 0.0, 1.0)[:, :, None]
    proj_rgb = (
        (delit_panel[py0, px0] * (1 - fx) + delit_panel[py0, px0 + 1] * fx) * (1 - fy)
        + (delit_panel[py0 + 1, px0] * (1 - fx) + delit_panel[py0 + 1, px0 + 1] * fx) * fy
    )
    del px_sample, py_sample, px0, py0, fx, fy

    # Clean anatomical face projection boundary
    y_hair_bound = 0.145 - 0.036 * np.clip(XA3 / 0.056, 0.0, 1.4) ** 2.1
    y_jaw_bound = -0.0060 + 0.056 * np.clip(XA3 / 0.054, 0.0, 1.3) ** 1.85
    x_face_bound = 0.0545 - 0.009 * smoothstep(0.045, 0.010, Y3) - 0.005 * smoothstep(0.112, 0.144, Y3)

    mask_hair = 1.0 - smoothstep(y_hair_bound - 0.012, y_hair_bound + 0.001, Y3)
    mask_jaw = smoothstep(y_jaw_bound - 0.002, y_jaw_bound + 0.015, Y3)
    mask_lat = 1.0 - smoothstep(x_face_bound - 0.015, x_face_bound + 0.002, XA3)
    mask_front = smoothstep(0.24, 0.56, COS_MACRO) * smoothstep(0.016, 0.044, Z3)
    w_proj = mask_hair * mask_jaw * mask_lat * mask_front

    # Multi-scale native 4K organic skin grain + realistic sebaceous dimple pores!
    rng = np.random.default_rng(108)
    n_low = gaussian_filter(rng.standard_normal((512, 512)).astype(np.float32), sigma=4.5)
    n_low = np.array(Image.fromarray(n_low).resize((tex_size, tex_size), Image.BICUBIC))
    n_mid = gaussian_filter(rng.standard_normal((1024, 1024)).astype(np.float32), sigma=1.8)
    n_mid = np.array(Image.fromarray(n_mid).resize((tex_size, tex_size), Image.BICUBIC))
    # Medium sebaceous pores (nose bridge/alar/inner cheek dimples — negative pit spikes!)
    p_med_raw = gaussian_filter(rng.standard_normal((2048, 2048)).astype(np.float32), sigma=1.15)
    p_med_pits = -np.maximum(p_med_raw - 0.55, 0.0) ** 1.35 + 0.24 * p_med_raw
    n_pores_med = np.array(Image.fromarray(p_med_pits).resize((tex_size, tex_size), Image.BILINEAR))
    del p_med_raw, p_med_pits
    # Ultra-fine native 4K skin micro-pores & delicate skin cell grain (fast separable box/gauss approximation!)
    p_fine_raw = rng.standard_normal((tex_size, tex_size)).astype(np.float32)
    n_pores_fine = gaussian_filter(p_fine_raw, sigma=1.15)
    del p_fine_raw
    n_pores_pits_fine = -np.maximum(n_pores_fine - 0.65, 0.0) ** 1.30 + 0.30 * n_pores_fine

    base_skin = np.empty((tex_size, tex_size, 3), dtype=np.float32)
    base_skin[:, :, 0] = BASE_SKIN_RGB[0] + 3.4 * n_low + 2.0 * n_mid + 1.4 * n_pores_med + 0.9 * n_pores_fine
    base_skin[:, :, 1] = BASE_SKIN_RGB[1] + 2.2 * n_low + 1.4 * n_mid + 1.0 * n_pores_med + 0.7 * n_pores_fine
    base_skin[:, :, 2] = BASE_SKIN_RGB[2] + 1.7 * n_low + 1.1 * n_mid + 0.8 * n_pores_med + 0.6 * n_pores_fine

    # Exact shared neck zone lock (#c48760 smoothly across y <= -0.008 so neck matches body-wardrobe 1:1!)
    neck_exact_w = 1.0 - smoothstep(-0.008, 0.006, Y3)
    base_skin = base_skin * (1.0 - neck_exact_w[:, :, None]) + BASE_SKIN_RGB[None, None, :] * neck_exact_w[:, :, None]
    albedo = base_skin * (1.0 - w_proj[:, :, None]) + proj_rgb * w_proj[:, :, None]
    del base_skin, proj_rgb

    # Add ultra-subtle native 4K skin micro-tonal breakup over projected face (prevents low-res photo smoothness!)
    front_face = COS_MACRO > 0.35
    face_micro_col = (0.75 * n_pores_fine + 0.45 * n_pores_med) * (1.0 - neck_exact_w) * w_proj
    albedo[:, :, 0] += 1.4 * face_micro_col
    albedo[:, :, 1] += 1.0 * face_micro_col
    albedo[:, :, 2] += 0.8 * face_micro_col
    del face_micro_col

    # Clean Smooth Eyelid Margin & Tight Lash-Line
    sd_e = eye_signed_distance(X3, Y3)
    lid_skin_col = np.array([154.0, 102.0, 74.0], dtype=np.float32)
    lash_line_col = np.array([24.0, 15.0, 11.0], dtype=np.float32)
    eye_clean_lo = gaussian_filter(((sd_e[::2, ::2] < 0.0008) & front_face[:, ::2]).astype(np.float32), sigma=5.0)
    eye_clean_w = np.array(Image.fromarray(eye_clean_lo).resize((tex_size, tex_size), Image.BILINEAR))
    del eye_clean_lo
    upper_lash_w = gauss(sd_e - 0.0005, 0.00105) * front_face * smoothstep(0.0888, 0.0910, Y3)
    lower_lash_w = gauss(sd_e - 0.0005, 0.00085) * front_face * (1.0 - smoothstep(0.0888, 0.0910, Y3))
    albedo = albedo * (1.0 - eye_clean_w[:, :, None]) + lid_skin_col[None, None, :] * eye_clean_w[:, :, None]
    albedo = albedo * (1.0 - 0.80 * upper_lash_w[:, :, None]) + lash_line_col[None, None, :] * (0.80 * upper_lash_w[:, :, None])
    albedo = albedo * (1.0 - 0.36 * lower_lash_w[:, :, None]) + lash_line_col[None, None, :] * (0.36 * lower_lash_w[:, :, None])

    # Subtle recessed nostril shadowing
    nx_r = (XA3 - 0.0078) * 0.85 + (Y3 - 0.0518) * 0.52
    ny_r = -(XA3 - 0.0078) * 0.52 + (Y3 - 0.0518) * 0.85
    nostril_dark = np.exp(-0.5 * ((nx_r / 0.0026) ** 2 + (ny_r / 0.0015) ** 2)) * (COS_MACRO > 0.20)
    nostril_col = np.array([50.0, 28.0, 21.0], dtype=np.float32)
    albedo = albedo * (1.0 - 0.60 * nostril_dark[:, :, None]) + nostril_col[None, None, :] * (0.60 * nostril_dark[:, :, None])

    # CRISP NATIVE 4K INDIVIDUAL FINE EYEBROW HAIRS (local contrast + directional fine brow fiber strokes!)
    y_br_c = 0.1058 + 0.0056 * gauss(XA3 - 0.037, 0.0135) - 0.0022 * smoothstep(0.038, 0.054, XA3)
    brow_h = 0.0036 * (1.0 - 0.52 * smoothstep(0.034, 0.054, XA3))
    brow_arch_mask = (
        np.exp(-0.5 * (np.abs(Y3 - y_br_c) / np.maximum(brow_h, 0.0014)) ** 2.2)
        * smoothstep(0.009, 0.014, XA3) * (1.0 - smoothstep(0.048, 0.055, XA3)) * front_face
    )
    brow_tilt = 0.80 - 0.42 * smoothstep(0.012, 0.046, XA3)
    brow_flow = (XA3 * brow_tilt - (Y3 - y_br_c) * np.sqrt(np.maximum(1.0 - brow_tilt ** 2, 0.1)))
    brow_hair_tex = (
        0.50 * np.sin(brow_flow * 4800.0 + 1.8 * n_mid)
        + 0.35 * np.sin(brow_flow * 8200.0 + 2.2 * n_pores_med)
        + 0.15 * np.sin(brow_flow * 13000.0 + 1.6 * n_pores_fine)
    )
    brow_stroke_dark = np.clip((0.5 + 0.5 * brow_hair_tex), 0.0, 1.0) ** 1.42 * brow_arch_mask
    brow_espresso = np.array([24.0, 15.0, 10.0], dtype=np.float32)
    albedo = albedo * (1.0 - 0.58 * brow_stroke_dark[:, :, None]) + brow_espresso[None, None, :] * (0.58 * brow_stroke_dark[:, :, None])

    # NATURAL CENTER-PARTED HAIRLINE & SOFT ANISOTROPIC FEATHERED BABY-HAIR ROOTS!
    sla_est = np.clip(XA3 / 0.062, 0.0, 1.0)
    hl_undul = (
        -0.0010 * np.exp(-0.5 * ((sla_est - 0.22) / 0.14) ** 2)
        + 0.0014 * np.exp(-0.5 * ((sla_est - 0.56) / 0.16) ** 2)
    )
    y_hl = (1.0 - sla_est ** 1.70) * 0.1490 + (sla_est ** 1.70) * 0.1170 + hl_undul

    n_hair_fine = rng.standard_normal((1024, 1024)).astype(np.float32)
    n_hair_fine = gaussian_filter(n_hair_fine, sigma=(2.4, 0.72))
    n_hair_fine = np.array(Image.fromarray(n_hair_fine).resize((tex_size, tex_size), Image.BILINEAR))
    edge_irreg = 0.0016 * n_mid + 0.0012 * n_hair_fine

    scalp_hidden = smoothstep(y_hl + 0.0018 + edge_irreg, y_hl + 0.0055 + edge_irreg, Y3)
    baby_zone = smoothstep(y_hl - 0.0032 + edge_irreg, y_hl + 0.0018 + edge_irreg, Y3) * (1.0 - scalp_hidden)
    wisp_density = np.clip(0.42 + 0.40 * n_hair_fine + 0.22 * n_mid, 0.0, 1.0) * baby_zone * (COS_MACRO > 0.05)
    back_scalp = smoothstep(-0.026, -0.046, Z3) * smoothstep(0.005, 0.032, Y3)

    scalp_w = np.clip(np.maximum(scalp_hidden, back_scalp), 0.0, 1.0)
    part_skin = np.exp(-0.5 * (XA3 / 0.0015) ** 2) * smoothstep(-0.01, 0.055, Z3) * smoothstep(0.145, 0.155, Y3)
    scalp_w = scalp_w * (1.0 - 0.90 * part_skin)
    wisp_density = wisp_density * (1.0 - 0.88 * part_skin)

    hair_root_col = np.array([24.0, 15.0, 11.0], dtype=np.float32)
    albedo = albedo * (1.0 - 0.34 * wisp_density[:, :, None]) + hair_root_col[None, None, :] * (0.34 * wisp_density[:, :, None])
    albedo = albedo * (1.0 - 0.90 * scalp_w[:, :, None]) + hair_root_col[None, None, :] * (0.90 * scalp_w[:, :, None])

    # Upper UV Band (v_tex >= 0.85): Ears & Eyelid Rim Collars
    ear_band = v_tex[:, None] >= 0.85
    ear_skin = np.empty((tex_size, tex_size, 3), dtype=np.float32)
    ear_skin[:, :, 0] = BASE_SKIN_RGB[0] + 2.0 + 2.4 * n_mid + 1.0 * n_pores_fine
    ear_skin[:, :, 1] = BASE_SKIN_RGB[1] - 4.0 + 1.6 * n_mid + 0.8 * n_pores_fine
    ear_skin[:, :, 2] = BASE_SKIN_RGB[2] - 5.0 + 1.2 * n_mid + 0.6 * n_pores_fine
    eu_d = np.minimum(np.abs(u_tex[None, :] - 0.22), np.abs(u_tex[None, :] - 0.78)) / 0.14
    ev_d = (v_tex[:, None] - 0.925) / 0.045
    ear_concha_ao = np.exp(-0.5 * ((eu_d / 0.50) ** 2 + (ev_d / 0.48) ** 2))
    ear_skin *= (1.0 - 0.22 * ear_concha_ao[:, :, None])

    rim_patch = ear_band & (u_tex[None, :] >= 0.42) & (u_tex[None, :] <= 0.58)
    p_rim = np.clip((v_tex[:, None] - 0.875) / 0.105, 0.0, 1.0)
    is_up_rim = smoothstep(0.49, 0.51, u_tex[None, :])
    rim_lash = gauss(p_rim - 0.34, 0.16) * (0.48 + 0.46 * is_up_rim)
    rim_col = (
        np.array([144.0, 96.0, 68.0], dtype=np.float32)[None, None, :] * (1.0 - rim_lash[:, :, None])
        + np.array([24.0, 15.0, 11.0], dtype=np.float32)[None, None, :] * rim_lash[:, :, None]
    )
    ear_skin = np.where(rim_patch[:, :, None], rim_col, ear_skin)
    albedo = np.where(ear_band[:, :, None], ear_skin, albedo)
    albedo_img = Image.fromarray(np.clip(albedo[::-1], 0, 255).astype(np.uint8))
    albedo_img.save(TEX_DIR / "face_albedo.png", compress_level=6)
    del albedo, ear_skin

    # --- Anatomical Zones Shared by Roughness, Normal & Cavity AO ---
    lid_rough_w = (1.0 - smoothstep(0.001, 0.011, sd_e)) * front_face
    mouth_t_tex = np.clip(XA3 / 0.0212, 0.0, 1.2)
    mouth_env_tex = np.clip(1.0 - mouth_t_tex ** 2.0, 0.0, 1.0)
    y_stom_tex = 0.0290 - 0.00025 * gauss(XA3, 0.0055) + 0.00020 * gauss(XA3 - 0.011, 0.0065)
    cupid_tex = 0.0017 * gauss(XA3 - 0.0060, 0.0040) - 0.0007 * gauss(XA3, 0.0035)
    y_up_lip_t = y_stom_tex + (0.0078 + cupid_tex) * (mouth_env_tex ** 0.72)
    y_lo_lip_t = y_stom_tex - 0.0108 * (mouth_env_tex ** 0.68)
    lip_zone = (
        smoothstep(y_lo_lip_t - 0.0014, y_lo_lip_t + 0.0014, Y3)
        * (1.0 - smoothstep(y_up_lip_t - 0.0014, y_up_lip_t + 0.0014, Y3))
        * (1.0 - smoothstep(0.0175, 0.0222, XA3)) * front_face
    )
    lip_pillow_center = gauss2d(XA3, Y3 - 0.0255, 0.0125, 0.0055) * lip_zone

    # Lip vertical micro-lines (reused in normal & roughness for natural specular breakup!)
    lip_lines = (
        0.55 * np.sin(X3 * 2250.0 + 0.65 * n_mid)
        + 0.30 * np.sin(X3 * 4300.0 + 1.1 * n_pores_med)
        + 0.15 * np.sin(X3 * 7600.0 + 0.9 * n_pores_fine)
    )

    # 1. 4K Roughness Map — Jimenez GDC 2013 Anatomical Sebum Zones + Exact 0.48 NECK_SEAM Lock!
    # Base outer cheeks, jaw & locked neck = 0.48 (exact 122/255 match with @body-wardrobe!)
    rough = np.full((tex_size, tex_size), 0.48, dtype=np.float32) + 0.020 * n_mid + 0.014 * n_pores_med + 0.009 * n_pores_fine
    # Nose tip/bridge & inner cheekbone highlights -> 0.32..0.36
    nose_oil = gauss2d(XA3, Y3 - 0.066, 0.0115, 0.020) * front_face
    inner_cheek_oil = gauss2d(XA3 - 0.032, Y3 - 0.072, 0.014, 0.0115) * front_face
    chin_oil = gauss2d(XA3, Y3 - 0.002, 0.011, 0.0075) * front_face
    # Forehead center T-zone -> 0.38..0.42
    forehead_tzone = gauss2d(XA3, Y3 - 0.124, 0.026, 0.0155) * front_face

    oil_strong = np.clip(nose_oil + 0.82 * inner_cheek_oil + 0.55 * chin_oil, 0.0, 1.0)
    # Apply Jimenez sebum zones cleanly without over-glossing outer cheeks/jaw
    rough = rough * (1.0 - oil_strong) + (0.34 + 0.018 * n_pores_med) * oil_strong
    rough = rough * (1.0 - 0.80 * forehead_tzone * (1.0 - oil_strong)) + (0.40 + 0.015 * n_pores_fine) * (0.80 * forehead_tzone * (1.0 - oil_strong))

    # Velvety matte eyelids, eyebrows & hairline roots -> 0.64..0.68
    matte_zone = np.clip(lid_rough_w + 0.95 * brow_arch_mask + 0.85 * wisp_density, 0.0, 1.0)
    rough = rough * (1.0 - matte_zone) + (0.66 + 0.015 * n_mid) * matte_zone

    # Hydrated satin lips -> 0.22 (center cushion) .. 0.26 (border) + subtle vertical crease breakup
    lip_r_target = 0.26 - 0.04 * lip_pillow_center + 0.020 * np.abs(lip_lines)
    rough = rough * (1.0 - lip_zone) + lip_r_target * lip_zone

    # Hidden scalp matte + ears + eyelid rims
    rough = rough * (1.0 - scalp_w) + 0.82 * scalp_w
    rough = np.where(ear_band, 0.46 + 0.02 * n_mid, rough)
    rough = np.where(rim_patch, 0.66, rough)
    # LOCKED NECK SEAM: exact 0.48 (122/255, std=0.0!)
    rough = rough * (1.0 - neck_exact_w) + 0.48 * neck_exact_w
    rough_img = Image.fromarray(np.clip(rough[::-1] * 255.0, 0, 255).astype(np.uint8))
    rough_img.save(TEX_DIR / "face_roughness.png", compress_level=6)
    del rough, lip_r_target

    # 2. 4K Baked Cavity AO Map (`face_ao.png` — applied as `aoMap` with `aoMapIntensity: 0.65`)
    # Strictly 1.0 (255) pure white at NECK_SEAM so ZERO darkening band appears at neck!
    ao = np.ones((tex_size, tex_size), dtype=np.float32)
    # Nostril cavities (0.20) + alar wing crease (0.72) + gentle subnasale shadow (0.84)
    alar_crease_ao = gauss2d(XA3 - 0.0160, Y3 - 0.0558, 0.0026, 0.0046) * front_face
    subnasale_ao = gauss2d(XA3, Y3 - 0.0495, 0.0110, 0.0032) * front_face
    ao *= (1.0 - 0.80 * nostril_dark)
    ao *= (1.0 - 0.28 * alar_crease_ao)
    ao *= (1.0 - 0.16 * subnasale_ao)

    # Upper eye-socket crease (0.66), inner tear duct / medial canthus (0.50), lash-line roots (0.58/0.76)
    y_up_tex, _, _ = eye_aperture_curves(XA3)
    in_eye_x_t = smoothstep(0.014, 0.019, XA3) * (1.0 - smoothstep(0.043, 0.049, XA3)) * front_face
    upper_crease_ao = gauss(Y3 - (y_up_tex + 0.0062), 0.0024) * in_eye_x_t
    canthus_ao = gauss2d(XA3 - 0.0172, Y3 - 0.0902, 0.0034, 0.0034) * front_face
    ao *= (1.0 - 0.34 * upper_crease_ao)
    ao *= (1.0 - 0.50 * canthus_ao)
    ao *= (1.0 - 0.42 * upper_lash_w)
    ao *= (1.0 - 0.24 * lower_lash_w)

    # Lip parting line (0.38, fading cleanly before corners!) + gentle under-lip crease (0.86)
    in_mouth_ao = smoothstep(0.0192, 0.0128, XA3) * front_face
    lip_part_ao = gauss(Y3 - y_stom_tex, 0.0014) * in_mouth_ao
    under_lip_ao = gauss2d(XA3, Y3 - 0.0155, 0.0125, 0.0034) * front_face
    ao *= (1.0 - 0.62 * lip_part_ao)
    ao *= (1.0 - 0.14 * under_lip_ao)

    # Hairline root transition occlusion (0.62) + scalp under-hair shadow (0.45) — keep center part bright!
    hairline_root_ao = gauss(Y3 - (y_hl + 0.0008), 0.0036) * (COS_MACRO > 0.05) * (1.0 - 0.85 * part_skin)
    ao *= (1.0 - 0.36 * hairline_root_ao)
    ao *= (1.0 - 0.50 * scalp_w)

    # Ear concha (0.36) & helix/antihelix fold occlusion (0.60) in upper ear UV band + eyelid rim collar
    ear_r = np.sqrt(eu_d ** 2 + ev_d ** 2)
    ear_helix_fold = gauss(ear_r - 0.82, 0.11)
    ear_ao = np.clip(1.0 - 0.64 * ear_concha_ao - 0.36 * ear_helix_fold, 0.25, 1.0)
    ao = np.where(ear_band, ear_ao, ao)
    ao = np.where(rim_patch, 0.66 - 0.20 * rim_lash, ao)

    # STRICT NECK_SEAM LOCK: 1.0 (255) pure white for y <= -0.008!
    ao = ao * (1.0 - neck_exact_w) + 1.0 * neck_exact_w
    ao_img = Image.fromarray(np.clip(ao[::-1] * 255.0, 0, 255).astype(np.uint8))
    ao_img.save(TEX_DIR / "face_ao.png", compress_level=6)
    del ao, ear_ao

    # 3. 2K Thickness / SSS Map (`face_thickness.png` — EXACT shared 135/255 = 0.5294 across NECK_SEAM!)
    NECK_THICK_SHARED = 135.0 / 255.0
    thick = np.full((tex_size, tex_size), 0.42, dtype=np.float32)
    thick += 0.14 * gauss2d(XA3 - 0.036, Y3 - 0.062, 0.022, 0.022) * (COS_MACRO > 0.2) + 0.14 * lid_rough_w
    thick += 0.42 * gauss2d(XA3, Y3 - 0.057, 0.016, 0.010) * (COS_MACRO > 0.2)
    thick = thick * (1.0 - lip_zone) + 0.74 * lip_zone
    ear_thick = 0.72 + 0.22 * np.clip(ear_r, 0.0, 1.0)
    thick = np.where(ear_band, ear_thick, thick)
    thick = np.where(rim_patch, 0.46, thick)
    thick *= (1.0 - 0.85 * scalp_w)
    thick = thick * (1.0 - neck_exact_w) + NECK_THICK_SHARED * neck_exact_w
    thick_u8 = np.clip(thick[::-1] * 255.0, 0, 255).astype(np.uint8)
    thick_img = Image.fromarray(thick_u8).resize((2048, 2048), Image.BILINEAR)
    thick_img.save(TEX_DIR / "face_thickness.png", compress_level=6)
    del thick, thick_u8

    # 4. 4K Tangent-Space Normal Map (`face_normal.png` — Anatomical Macro + Directional Micro-Pores + Lips + Brows!)
    # Pore scale zones: slightly larger pores on nose bridge/tip/alar, medium on inner cheeks, finer on forehead/outer cheeks
    nose_pore_zone = gauss2d(XA3, Y3 - 0.064, 0.0145, 0.022) * front_face
    inner_cheek_pore = gauss2d(XA3 - 0.030, Y3 - 0.066, 0.016, 0.016) * front_face
    forehead_zone = gauss2d(XA3, Y3 - 0.125, 0.034, 0.018) * front_face
    # Fine subtle horizontal neck micro-creases strictly above neck_exact_w lock (fades cleanly to 0 before y=-0.008!)
    neck_crease_zone = smoothstep(0.000, 0.012, Y3) * (1.0 - smoothstep(0.020, 0.036, Y3)) * (COS_MACRO > -0.2)
    neck_creases = np.sin(Y3 * 1350.0 + 1.2 * n_low + 0.4 * n_mid) * 0.00038 * neck_crease_zone

    # Subtle macro anatomical normal cues (philtrum rim, nasolabial soft fold, vermilion edge, eyelid micro-folds)
    nasolabial_cue = -0.00055 * gauss2d(XA3 - (0.020 + 0.28 * np.clip(0.056 - Y3, 0.0, 0.035)), Y3 - 0.044, 0.0032, 0.0115) * front_face
    lid_micro_fold = 0.00042 * np.sin((Y3 - y_up_tex) * 1650.0 + 0.5 * n_mid) * gauss(Y3 - (y_up_tex + 0.0036), 0.0032) * in_eye_x_t
    forehead_micro = 0.00022 * np.sin(Y3 * 1100.0 + 1.4 * n_low) * forehead_zone

    pore_mask = (1.0 - 0.72 * lid_rough_w) * (1.0 - scalp_w) * (1.0 - lip_zone) * (1.0 - neck_exact_w)
    pore_height = (
        (0.00062 * n_pores_pits_fine + 0.00034 * n_mid) * (1.0 + 0.55 * forehead_zone)
        + (0.00088 * n_pores_med) * (0.28 + 1.15 * nose_pore_zone + 0.75 * inner_cheek_pore)
    ) * pore_mask

    height = pore_height + (nasolabial_cue + lid_micro_fold + forehead_micro + neck_creases) * (1.0 - scalp_w) * (1.0 - neck_exact_w)
    # Delicate vertical micro-creases on full vermilion lips
    height += 0.00145 * lip_lines * lip_zone
    # Crisp raised directional individual eyebrow hair strokes!
    height += 0.0026 * brow_hair_tex * brow_arch_mask
    # Ensure exact neutral flat tangent normal (0, 0, 1) across NECK_SEAM (y <= -0.008) & clean ears
    height = np.where(ear_band, 0.00028 * n_mid * (1.0 - rim_patch), height)
    height *= (1.0 - neck_exact_w)

    # Scale gradient cleanly for 4K resolution (tex_size / 2048 factor -> sharp crisp micro-pores!)
    grad_scale = 235.0 * (tex_size / 2048.0)
    du = np.gradient(height, axis=1) * grad_scale
    dv = np.gradient(height, axis=0) * grad_scale
    del height, pore_height
    nx, ny, nz = -du, -dv, np.ones_like(du)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz)
    norm_u8 = np.clip(
        np.stack([(nx / nlen) * 0.5 + 0.5, (ny / nlen) * 0.5 + 0.5, (nz / nlen) * 0.5 + 0.5], axis=-1)[::-1] * 255.0,
        0, 255,
    ).astype(np.uint8)
    del du, dv, nx, ny, nz, nlen
    norm_img = Image.fromarray(norm_u8)
    norm_img.save(TEX_DIR / "face_normal.png", compress_level=6)
    del norm_u8

    print(f"  Baked {tex_size}x{tex_size} 4K face PBR maps + AO + 2K thickness in {time.time() - t0:.2f}s")
    return albedo_img, norm_img, rough_img, ao_img, thick_img


def bake_eye_texture(size=1024):
    """
    Deep, soulful, rich dark-espresso Latina iris matching ref_02:
      - Deep espresso stroma (RGB 26..48, 13..26, 8..16), jet-black pupil, crisp dark limbal ring
      - Natural warm-ivory sclera (never blinding bright white!)
      - Strong smooth upper-eyelid AO shadow across top of iris & sclera for soulful depth!
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx / (size - 1)) - 0.5
    v = (yy / (size - 1)) - 0.5
    r = np.sqrt(u * u + v * v)
    ang = np.arctan2(v, u)

    r_pupil = 0.105
    r_iris = 0.292

    rng = np.random.default_rng(77)
    n_ang = 512
    ang_idx = ((ang + np.pi) / (2.0 * np.pi) * n_ang).astype(np.int32) % n_ang
    f1 = gaussian_filter(rng.standard_normal(n_ang), sigma=1.2, mode="wrap")
    f2 = gaussian_filter(rng.standard_normal(n_ang), sigma=3.5, mode="wrap")
    f3 = gaussian_filter(rng.standard_normal(n_ang), sigma=0.6, mode="wrap")
    fibers = 0.45 * f1[ang_idx] + 0.35 * f2[ang_idx] + 0.20 * f3[ang_idx]
    wavy = np.sin(r * 130.0 + fibers * 4.0) * 0.12 + fibers * 0.36

    # Soft natural warm-ivory sclera (slightly deeper so eyes never glow white!)
    sclera = np.empty((size, size, 3), dtype=np.float32)
    outer_pink = smoothstep(0.30, 0.47, r)
    cap_noise = gaussian_filter(rng.standard_normal((size // 2, size // 2)).astype(np.float32), sigma=1.4)
    cap_noise = np.array(Image.fromarray(cap_noise).resize((size, size), Image.BICUBIC))
    sclera[:, :, 0] = 212.0 - 14.0 * outer_pink + 4.0 * cap_noise * outer_pink
    sclera[:, :, 1] = 200.0 - 28.0 * outer_pink - 3.5 * np.abs(cap_noise) * outer_pink
    sclera[:, :, 2] = 192.0 - 30.0 * outer_pink - 3.5 * np.abs(cap_noise) * outer_pink

    # Deep rich chestnut-espresso Latina iris with crisp jet-black #040202 pupil (matches ref_02!)
    t_ir = np.clip((r - r_pupil) / (r_iris - r_pupil), 0.0, 1.0)
    collarette = gauss(t_ir - 0.32, 0.17)
    iris_col = np.empty((size, size, 3), dtype=np.float32)
    iris_col[:, :, 0] = 30.0 + 30.0 * collarette + 15.0 * wavy - 18.0 * (t_ir ** 2.2)
    iris_col[:, :, 1] = 16.0 + 16.0 * collarette + 8.0 * wavy - 10.0 * (t_ir ** 2.2)
    iris_col[:, :, 2] = 10.0 + 8.0 * collarette + 4.5 * wavy - 7.0 * (t_ir ** 2.2)

    limbal = gauss(r - (r_iris - 0.012), 0.016)
    iris_col *= (1.0 - 0.80 * limbal[:, :, None])

    w_iris = 1.0 - smoothstep(r_iris - 0.010, r_iris + 0.009, r)
    img = sclera * (1.0 - w_iris[:, :, None]) + iris_col * w_iris[:, :, None]

    # Deep jet-black pupil (#040202)!
    w_pupil = 1.0 - smoothstep(r_pupil - 0.007, r_pupil + 0.006, r)
    img = img * (1.0 - w_pupil[:, :, None]) + np.array([4.0, 2.0, 2.0])[None, None, :] * w_pupil[:, :, None]

    # Strong natural upper-eyelid cast shadow across top of iris & sclera + soft corner AO!
    top_ao = smoothstep(-0.04, 0.22, v) * 0.48
    corner_ao = smoothstep(0.24, 0.46, np.abs(u)) * 0.30
    img *= (1.0 - np.clip(top_ao + corner_ao, 0.0, 0.62)[:, :, None])

    eye_img = Image.fromarray(np.clip(img[::-1], 0, 255).astype(np.uint8))
    eye_img.save(TEX_DIR / "face_eye_albedo.png", compress_level=4)
    return eye_img


def bake_hair_textures(size=2048):
    """
    Pass 5 2K (2048x2048) Rich DEEP DARK ESPRESSO-CHESTNUT hair strand textures matching ref_02:
      - Deep espresso base with fine multi-scale warm chestnut strand highlight variation
      - Crisp high-resolution tangent normal strand relief for dual-lobe Marschner/Kajiya-Kay shading
      - Smooth continuous silky strand alpha (ZERO jagged sawtooth cutouts!) with soft tapered tips
    """
    rng = np.random.default_rng(314)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / (size - 1)
    v = yy / (size - 1)  # 0 = root, 1 = tip

    col_ultra = gaussian_filter(rng.standard_normal(size), sigma=0.75, mode="wrap")
    col_hi = gaussian_filter(rng.standard_normal(size), sigma=1.9, mode="wrap")
    col_mid = gaussian_filter(rng.standard_normal(size), sigma=6.5, mode="wrap")
    col_lo = gaussian_filter(rng.standard_normal(size), sigma=22.0, mode="wrap")
    shift = (5.0 * np.sin(v * 12.0 + col_lo[None, :] * 1.8)).astype(np.int32)
    xi = (xx.astype(np.int32) + shift) % size
    fiber = 0.28 * col_ultra[xi] + 0.34 * col_hi[xi] + 0.26 * col_mid[xi] + 0.12 * col_lo[xi]
    v_sheen = 0.88 + 0.20 * np.sin(v * np.pi) + 0.06 * np.sin(v * 14.0 + col_lo[xi])

    # Deep rich dark Latina espresso-brown with delicate warm chestnut strand highlight streaks (ref_02!)
    albedo = np.empty((size, size, 3), dtype=np.float32)
    strand_val = np.clip(0.45 + 0.32 * fiber, 0.0, 1.0)
    warm_highlight = np.clip(col_mid[xi] * 0.65 + col_hi[xi] * 0.45 - 0.35, 0.0, 1.0)
    tip_warm = smoothstep(0.42, 0.96, v)
    albedo[:, :, 0] = (12.0 + 28.0 * strand_val + 14.0 * warm_highlight + 9.0 * tip_warm) * v_sheen
    albedo[:, :, 1] = (7.2 + 16.8 * strand_val + 8.5 * warm_highlight + 5.2 * tip_warm) * v_sheen
    albedo[:, :, 2] = (5.2 + 10.6 * strand_val + 4.8 * warm_highlight + 3.0 * tip_warm) * v_sheen

    # SILKY SMOOTH ALPHA CARD (ZERO sawtooth holes!)
    strand_len = 0.78 + 0.21 * np.clip(0.5 + 0.48 * col_mid[xi] + 0.25 * col_hi[xi], 0.0, 1.0)
    edge_dist = np.minimum(u, 1.0 - u)
    side_alpha = smoothstep(0.01, 0.10 + 0.05 * np.abs(col_mid[xi]), edge_dist)
    root_alpha = smoothstep(0.00, 0.07 + 0.03 * np.abs(col_mid[xi]), v)
    tip_alpha = 1.0 - smoothstep(strand_len - 0.18, strand_len, v)
    tip_region = smoothstep(0.62, 0.92, v)
    tip_strands = smoothstep(-0.75, 0.25, col_mid[xi] * 0.7 + col_hi[xi] * 0.5)
    body_cont = 1.0 - tip_region * (1.0 - tip_strands) * 0.75
    alpha = np.clip(side_alpha * root_alpha * tip_alpha * body_cont, 0.0, 1.0)
    alpha = gaussian_filter(alpha, sigma=1.2)

    nx = -np.gradient(fiber, axis=1) * 2.15
    ny = -0.18 * np.cos(v * 12.0 + col_lo[xi] * 1.8)
    nz = np.ones_like(nx)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz)
    norm = np.stack([(nx / nlen) * 0.5 + 0.5, (ny / nlen) * 0.5 + 0.5, (nz / nlen) * 0.5 + 0.5], axis=-1)

    hair_albedo_img = Image.fromarray(np.clip(albedo, 0, 255).astype(np.uint8))
    hair_alpha_img = Image.fromarray(np.clip(alpha * 255.0, 0, 255).astype(np.uint8))
    hair_norm_img = Image.fromarray(np.clip(norm * 255.0, 0, 255).astype(np.uint8))

    hair_albedo_img.save(TEX_DIR / "face_hair_albedo.png", compress_level=6)
    hair_alpha_img.save(TEX_DIR / "face_hair_alpha.png", compress_level=6)
    hair_norm_img.save(TEX_DIR / "face_hair_normal.png", compress_level=6)
    return hair_albedo_img, hair_alpha_img, hair_norm_img


# ---------------------------------------------------------------------------
# 7. Binary glTF 2.0 (.glb) Writer
# ---------------------------------------------------------------------------
class GLBBuilder:
    def __init__(self):
        self.bin_chunks = bytearray()
        self.buffer_views = []
        self.accessors = []
        self.images = []
        self.textures = []
        self.samplers = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]
        self.materials = []
        self.meshes = []
        self.nodes = []

    def _pad4(self):
        rem = len(self.bin_chunks) % 4
        if rem:
            self.bin_chunks.extend(b"\x00" * (4 - rem))

    def add_buffer_view(self, raw_bytes, target=None):
        self._pad4()
        offset = len(self.bin_chunks)
        self.bin_chunks.extend(raw_bytes)
        bv = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw_bytes)}
        if target is not None:
            bv["target"] = target
        idx = len(self.buffer_views)
        self.buffer_views.append(bv)
        return idx

    def add_accessor(self, arr, comp_type, acc_type, target=None, include_minmax=False):
        raw = np.ascontiguousarray(arr).tobytes()
        bv_idx = self.add_buffer_view(raw, target=target)
        acc = {"bufferView": bv_idx, "componentType": comp_type, "count": int(len(arr)), "type": acc_type}
        if include_minmax:
            acc["min"] = [float(x) for x in arr.min(axis=0)]
            acc["max"] = [float(x) for x in arr.max(axis=0)]
        idx = len(self.accessors)
        self.accessors.append(acc)
        return idx

    def add_image_texture(self, pil_img, wrap_clamp=False):
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG", compress_level=4)
        bv_idx = self.add_buffer_view(buf.getvalue())
        img_idx = len(self.images)
        self.images.append({"bufferView": bv_idx, "mimeType": "image/png"})
        sampler_idx = 0
        if wrap_clamp:
            if len(self.samplers) == 1:
                self.samplers.append({"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071})
            sampler_idx = 1
        tex_idx = len(self.textures)
        self.textures.append({"sampler": sampler_idx, "source": img_idx})
        return tex_idx

    def add_material(self, mat_dict):
        idx = len(self.materials)
        self.materials.append(mat_dict)
        return idx

    def add_mesh(self, name, verts, uvs, faces, mat_idx, normals=None):
        if normals is None:
            normals = compute_vertex_normals(verts, faces)
        pos_acc = self.add_accessor(verts.astype(np.float32), 5126, "VEC3", target=34962, include_minmax=True)
        norm_acc = self.add_accessor(normals.astype(np.float32), 5126, "VEC3", target=34962)
        uv_acc = self.add_accessor(uvs.astype(np.float32), 5126, "VEC2", target=34962)
        idx_acc = self.add_accessor(faces.astype(np.uint32).reshape(-1), 5125, "SCALAR", target=34963)
        mesh_idx = len(self.meshes)
        self.meshes.append({
            "name": name,
            "primitives": [{
                "attributes": {"POSITION": pos_acc, "NORMAL": norm_acc, "TEXCOORD_0": uv_acc},
                "indices": idx_acc, "material": mat_idx,
            }],
        })
        return mesh_idx

    def add_node(self, name, mesh_idx=None, translation=None, children=None):
        node = {"name": name}
        if mesh_idx is not None:
            node["mesh"] = mesh_idx
        if translation is not None:
            node["translation"] = [float(x) for x in translation]
        if children:
            node["children"] = list(children)
        idx = len(self.nodes)
        self.nodes.append(node)
        return idx

    def export(self, out_path, root_nodes):
        self._pad4()
        gltf = {
            "asset": {"version": "2.0", "generator": "Leonida v2 Sculptor Pass 2 (Python numpy+scipy+PIL)"},
            "scene": 0,
            "scenes": [{"name": "LeonidaHeadHair", "nodes": list(root_nodes)}],
            "nodes": self.nodes, "meshes": self.meshes, "materials": self.materials,
            "textures": self.textures, "images": self.images, "samplers": self.samplers,
            "accessors": self.accessors, "bufferViews": self.buffer_views,
            "buffers": [{"byteLength": len(self.bin_chunks)}],
        }
        json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
        rem = len(json_bytes) % 4
        if rem:
            json_bytes += b" " * (4 - rem)
        total_len = 12 + 8 + len(json_bytes) + 8 + len(self.bin_chunks)
        with open(out_path, "wb") as f:
            f.write(struct.pack("<4sII", b"glTF", 2, total_len))
            f.write(struct.pack("<I4s", len(json_bytes), b"JSON") + json_bytes)
            f.write(struct.pack("<I4s", len(self.bin_chunks), b"BIN\x00") + bytes(self.bin_chunks))
        return total_len


# ---------------------------------------------------------------------------
# 8. Solid Z-Buffered Orthographic Phong + Textured Software Renderer
# ---------------------------------------------------------------------------
def rasterize_scene_ortho(render_items, width=380, height=420, yaw_deg=0.0, pitch_deg=0.0,
                          center=(0.0, 0.068, 0.0), scale_m=0.33, bg_rgb=(172, 165, 155),
                          clay_mode=False):
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    Ry = np.array([[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]], dtype=np.float32)
    Rx = np.array([[1, 0, 0], [0, cp, sp], [0, -sp, cp]], dtype=np.float32)
    R = Rx @ Ry

    L_key = np.array([0.36, 0.42, 0.83], dtype=np.float32); L_key /= np.linalg.norm(L_key)
    L_fill = np.array([-0.55, 0.15, 0.82], dtype=np.float32); L_fill /= np.linalg.norm(L_fill)
    L_rim = np.array([-0.28, 0.55, -0.78], dtype=np.float32); L_rim /= np.linalg.norm(L_rim)
    V_dir = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    H_key = L_key + V_dir; H_key /= np.linalg.norm(H_key)

    color_buf = np.full((height, width, 3), bg_rgb, dtype=np.float32)
    z_buf = np.full((height, width), -1e9, dtype=np.float32)

    px_per_m = height / scale_m
    cx_img, cy_img = width * 0.5, height * 0.5
    ctr = np.array(center, dtype=np.float32)

    for item in render_items:
        verts = (item["verts"] - ctr) @ R.T
        norms = item["normals"] @ R.T
        uvs = item["uvs"]
        faces = item["faces"]
        albedo_arr = None if clay_mode else item.get("albedo_arr")
        alpha_arr = item.get("alpha_arr")
        base_col = np.array([196.0, 186.0, 176.0], dtype=np.float32) if clay_mode else np.array(item.get("color", [200, 145, 110]), dtype=np.float32)
        spec_pow = 24.0 if clay_mode else item.get("spec_pow", 28.0)
        spec_str = 0.14 if clay_mode else item.get("spec_str", 0.22)
        double_sided = item.get("double_sided", False)
        alpha_cutoff = item.get("alpha_cutoff", 0.28)

        sx = cx_img + verts[:, 0] * px_per_m
        sy_p = cy_img - verts[:, 1] * px_per_m
        sz = verts[:, 2]

        f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
        x0, x1, x2 = sx[f0], sx[f1], sx[f2]
        y0, y1, y2 = sy_p[f0], sy_p[f1], sy_p[f2]
        z0, z1, z2 = sz[f0], sz[f1], sz[f2]

        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        vis = (np.abs(area) > 0.05) if double_sided else (area < -0.02)
        idx_vis = np.nonzero(vis)[0]
        if len(idx_vis) == 0:
            continue

        bx0 = np.clip(np.floor(np.minimum.reduce([x0[idx_vis], x1[idx_vis], x2[idx_vis]])).astype(np.int32), 0, width - 1)
        bx1 = np.clip(np.ceil(np.maximum.reduce([x0[idx_vis], x1[idx_vis], x2[idx_vis]])).astype(np.int32), 0, width - 1)
        by0 = np.clip(np.floor(np.minimum.reduce([y0[idx_vis], y1[idx_vis], y2[idx_vis]])).astype(np.int32), 0, height - 1)
        by1 = np.clip(np.ceil(np.maximum.reduce([y0[idx_vis], y1[idx_vis], y2[idx_vis]])).astype(np.int32), 0, height - 1)

        if albedo_arr is not None:
            th, tw, _ = albedo_arr.shape
        if alpha_arr is not None:
            ah, aw = alpha_arr.shape

        for k_i in range(len(idx_vis)):
            ti = idx_vis[k_i]
            x_min, x_max = bx0[k_i], bx1[k_i]
            y_min, y_max = by0[k_i], by1[k_i]
            if x_max < x_min or y_max < y_min:
                continue

            i0, i1, i2 = f0[ti], f1[ti], f2[ti]
            ax, ay, az = x0[ti], y0[ti], z0[ti]
            bx, by, bz = x1[ti], y1[ti], z1[ti]
            cx_v, cy_v, cz = x2[ti], y2[ti], z2[ti]
            inv_a = 1.0 / area[ti]

            px = np.arange(x_min, x_max + 1, dtype=np.float32) + 0.5
            py = np.arange(y_min, y_max + 1, dtype=np.float32) + 0.5
            PX, PY = np.meshgrid(px, py)

            w0 = ((bx - PX) * (cy_v - PY) - (cx_v - PX) * (by - PY)) * inv_a
            w1 = ((cx_v - PX) * (ay - PY) - (ax - PX) * (cy_v - PY)) * inv_a
            w2 = 1.0 - w0 - w1

            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not np.any(inside):
                continue

            z_sub = z_buf[y_min:y_max + 1, x_min:x_max + 1]
            z_val = w0 * az + w1 * bz + w2 * cz
            mask = inside & (z_val > z_sub)
            if not np.any(mask):
                continue

            w0m, w1m, w2m = w0[mask], w1[mask], w2[mask]

            if albedo_arr is not None or alpha_arr is not None:
                u_val = w0m * uvs[i0, 0] + w1m * uvs[i1, 0] + w2m * uvs[i2, 0]
                v_val = w0m * uvs[i0, 1] + w1m * uvs[i1, 1] + w2m * uvs[i2, 1]
                u_wrap = np.mod(u_val, 1.0)
                v_wrap = np.clip(v_val, 0.0, 0.9999)

            if alpha_arr is not None:
                ai = np.clip((u_wrap * (aw - 1)).astype(np.int32), 0, aw - 1)
                aj = np.clip((v_wrap * (ah - 1)).astype(np.int32), 0, ah - 1)
                keep = alpha_arr[aj, ai] >= alpha_cutoff
                if not np.any(keep):
                    continue
                ys_m, xs_m = np.nonzero(mask)
                ys_m, xs_m = ys_m[keep], xs_m[keep]
                w0m, w1m, w2m = w0m[keep], w1m[keep], w2m[keep]
                if albedo_arr is not None:
                    u_wrap, v_wrap = u_wrap[keep], v_wrap[keep]
                z_pass = z_val[mask][keep]
            else:
                ys_m, xs_m = np.nonzero(mask)
                z_pass = z_val[mask]

            z_buf[y_min + ys_m, x_min + xs_m] = z_pass

            n_pix = w0m[:, None] * norms[i0] + w1m[:, None] * norms[i1] + w2m[:, None] * norms[i2]
            n_pix /= np.maximum(np.linalg.norm(n_pix, axis=1, keepdims=True), 1e-6)
            if double_sided:
                n_pix = np.where(n_pix[:, 2:3] < 0, -n_pix, n_pix)

            if albedo_arr is not None:
                ti_u = np.clip((u_wrap * (tw - 1)).astype(np.int32), 0, tw - 1)
                ti_v = np.clip((v_wrap * (th - 1)).astype(np.int32), 0, th - 1)
                alb = albedo_arr[ti_v, ti_u]
            else:
                alb = base_col[None, :]

            ndotl_k = np.clip((np.sum(n_pix * L_key, axis=1) + 0.22) / 1.22, 0.0, 1.0)
            ndotl_f = np.clip(np.sum(n_pix * L_fill, axis=1), 0.0, 1.0)
            ndotl_r = np.clip(np.sum(n_pix * L_rim, axis=1), 0.0, 1.0)
            fresnel = (1.0 - np.clip(n_pix[:, 2], 0.0, 1.0)) ** 2.6
            ndoth = np.clip(np.sum(n_pix * H_key, axis=1), 0.0, 1.0)
            spec = (ndoth ** spec_pow) * spec_str

            lit = (
                alb * (0.28 + 0.64 * ndotl_k[:, None] + 0.24 * ndotl_f[:, None])
                + np.array([255.0, 236.0, 218.0])[None, :] * (spec[:, None] + 0.14 * ndotl_r[:, None] * fresnel[:, None])
            )
            color_buf[y_min + ys_m, x_min + xs_m] = np.clip(lit, 0.0, 255.0)

    return Image.fromarray(np.clip(color_buf, 0, 255).astype(np.uint8))


def main():
    t_start = time.time()
    print("=== Leonida v2 (Pass 2 Closed-Loop Fix): Eyes, Jaw/Cheeks/Lips, Feathered Hairline & Rich Espresso Hair ===")

    head_v, head_uv, head_f, seam_idx, head_nv, head_nu, theta_1d = build_head_base_grid(nv=104, nu=124)
    ear_l_v, ear_l_uv, ear_l_f = build_ear_mesh(side=+1.0)
    ear_r_v, ear_r_uv, ear_r_f = build_ear_mesh(side=-1.0)
    rim_l_v, rim_l_uv, rim_l_f = build_eyelid_rim_collar(side=+1.0)
    rim_r_v, rim_r_uv, rim_r_f = build_eyelid_rim_collar(side=-1.0)

    full_head_v, full_head_uv, full_head_f = merge_meshes([
        (head_v, head_uv, head_f),
        (ear_l_v, ear_l_uv, ear_l_f),
        (ear_r_v, ear_r_uv, ear_r_f),
        (rim_l_v, rim_l_uv, rim_l_f),
        (rim_r_v, rim_r_uv, rim_r_f),
    ])

    full_head_uv_gltf = full_head_uv.copy()
    full_head_uv_gltf[:, 1] = 1.0 - full_head_uv_gltf[:, 1]

    # Enforce EXACT horizontal radial outward vertex normals (x/rx, 0, z/rz) along NECK_SEAM (y=-0.020)
    # matching @body-wardrobe 1:1 so ZERO horizontal lighting/shading step appears across the neck!
    full_head_normals = compute_vertex_normals(full_head_v, full_head_f)
    n_head_only = (head_nv + 1) * (head_nu + 1)
    hn_grid = full_head_normals[:n_head_only].reshape(head_nv + 1, head_nu + 1, 3)
    hv_grid = full_head_v[:n_head_only].reshape(head_nv + 1, head_nu + 1, 3)
    # Pure radial outward normal for ellipse (x/rx, 0, z/rz) normalized
    nx_rad = hv_grid[:, :, 0] / NECK_SEAM_RX
    nz_rad = hv_grid[:, :, 2] / NECK_SEAM_RZ
    nlen_rad = np.maximum(np.sqrt(nx_rad ** 2 + nz_rad ** 2), 1e-6)
    rad_norm = np.stack([nx_rad / nlen_rad, np.zeros_like(nx_rad), nz_rad / nlen_rad], axis=-1)
    # Lock exact horizontal normal on neck rings (y <= -0.018), smoothly blend up to y = -0.008!
    y_grid_h = hv_grid[:, :, 1]
    seam_norm_w = (1.0 - smoothstep(-0.0185, -0.0085, y_grid_h))[:, :, None]
    hn_blended = hn_grid * (1.0 - seam_norm_w) + rad_norm * seam_norm_w
    hn_blended /= np.maximum(np.linalg.norm(hn_blended, axis=-1, keepdims=True), 1e-6)
    # Exact lock on seam_idx ring itself!
    hn_blended[seam_idx] = rad_norm[seam_idx]
    full_head_normals[:n_head_only] = hn_blended.reshape(-1, 3).astype(np.float32)

    v_grid = head_v.reshape(head_nv + 1, head_nu + 1, 3)
    seam_ring = v_grid[seam_idx]
    seam_y_err = float(np.max(np.abs(seam_ring[:, 1] - NECK_SEAM_Y)))
    seam_rx_meas = float(0.5 * (seam_ring[:, 0].max() - seam_ring[:, 0].min()))
    seam_rz_meas = float(0.5 * (seam_ring[:, 2].max() - seam_ring[:, 2].min()))
    seam_ny_err = float(np.max(np.abs(hn_blended[seam_idx, :, 1])))
    print(f"  Head+Ears+EyeRims mesh: {len(full_head_v)} verts, {len(full_head_f)} tris")
    print(f"  NECK SEAM CHECK (y={NECK_SEAM_Y}): max_y_err={seam_y_err:.6f}m, "
          f"rx={seam_rx_meas:.5f}m (target {NECK_SEAM_RX}), rz={seam_rz_meas:.5f}m (target {NECK_SEAM_RZ}), max_|ny|={seam_ny_err:.6f}")

    face_alb_img, face_norm_img, face_rough_img, face_ao_img, face_thick_img = bake_face_pbr_textures(
        full_head_v, full_head_uv, full_head_f, head_nv, head_nu, theta_1d, tex_size=4096
    )
    eye_alb_img = bake_eye_texture(size=1024)
    hair_alb_img, hair_alpha_img, hair_norm_img = bake_hair_textures(size=2048)

    eye_in, eye_cornea = build_eyeball_meshes()
    eye_in_uv_gltf = eye_in[1].copy()
    eye_in_uv_gltf[:, 1] = 1.0 - eye_in_uv_gltf[:, 1]

    lid_l, lash_l = build_upper_eyelid_and_lashes(side=+1.0)
    lid_r, lash_r = build_upper_eyelid_and_lashes(side=-1.0)

    scalp_v, scalp_uv, scalp_f = build_hair_scalp_cap(head_verts=head_v)
    braid_l = build_three_strand_crown_braid(side=+1.0)
    braid_r = build_three_strand_crown_braid(side=-1.0)
    braids_v, braids_uv, braids_f = merge_meshes([braid_l, braid_r])
    strands_l, strands_r, strands_b = build_all_hair_strands()
    hair_max_y = max(float(scalp_v[:, 1].max()), float(braids_v[:, 1].max()))
    print(f"  Hair meshes: scalp={len(scalp_f)}, braids={len(braids_f)}, "
          f"strands(L/R/B)={len(strands_l[2])}/{len(strands_r[2])}/{len(strands_b[2])} tris")
    print(f"  Crown top with hair: y = {hair_max_y:.4f}m (target {CROWN_Y:.4f}m)")

    earring_l = build_gold_hoop_earring(side=+1.0)
    earring_r = build_gold_hoop_earring(side=-1.0)

    print(f"Exporting lean fast-loading binary glTF 2.0 to {OUT_GLB} (4K face + 2K hair PNGs streamed cleanly in faceRig.js)...")
    glb = GLBBuilder()
    # Embed crisp 1024px fallbacks in GLB so GLB stays ~4MB (<1s parse), while faceRig.js streams full 4K PNGs in parallel!
    face_alb_glb = face_alb_img.resize((1024, 1024), Image.LANCZOS)
    face_norm_glb = face_norm_img.resize((1024, 1024), Image.BILINEAR)
    face_rough_glb = face_rough_img.resize((1024, 1024), Image.BILINEAR)
    face_ao_glb = face_ao_img.resize((1024, 1024), Image.BILINEAR)
    r_arr = np.array(face_rough_glb, dtype=np.uint8)
    ao_arr_g = np.array(face_ao_glb, dtype=np.uint8)
    mr_skin_img = Image.fromarray(np.stack([ao_arr_g, r_arr, np.zeros_like(r_arr)], axis=-1))

    hair_alb_glb = hair_alb_img.resize((1024, 1024), Image.LANCZOS)
    hair_alpha_glb = hair_alpha_img.resize((1024, 1024), Image.BILINEAR)
    hair_norm_glb = hair_norm_img.resize((1024, 1024), Image.BILINEAR)
    hair_rgba_img = Image.merge("RGBA", (*hair_alb_glb.split(), hair_alpha_glb))

    t_face_alb = glb.add_image_texture(face_alb_glb, wrap_clamp=True)
    t_face_norm = glb.add_image_texture(face_norm_glb, wrap_clamp=True)
    t_face_mr = glb.add_image_texture(mr_skin_img, wrap_clamp=True)
    t_eye_alb = glb.add_image_texture(eye_alb_img, wrap_clamp=True)
    t_hair_opaque = glb.add_image_texture(hair_alb_glb, wrap_clamp=False)
    t_hair_rgba = glb.add_image_texture(hair_rgba_img, wrap_clamp=False)
    t_hair_norm = glb.add_image_texture(hair_norm_glb, wrap_clamp=False)

    # Exact LINEAR baseColorFactors for glTF 2.0!
    lid_lin = srgb_to_linear_rgb(156, 104, 74)  # ~ [0.332, 0.138, 0.068] -> ZERO chalky white cap!

    m_skin = glb.add_material({
        "name": "LeonidaFaceSkin",
        "pbrMetallicRoughness": {
            "baseColorTexture": {"index": t_face_alb},
            "metallicRoughnessTexture": {"index": t_face_mr},
            "metallicFactor": 0.0, "roughnessFactor": 1.0,
        },
        "occlusionTexture": {"index": t_face_mr, "strength": 0.65},
        "normalTexture": {"index": t_face_norm, "scale": 0.78},
    })
    m_lid = glb.add_material({
        "name": "LeonidaEyelidSkin",
        "pbrMetallicRoughness": {
            "baseColorFactor": [lid_lin[0], lid_lin[1], lid_lin[2], 1.0],
            "metallicFactor": 0.0, "roughnessFactor": 0.64,
        },
    })
    m_lash = glb.add_material({
        "name": "LeonidaEyelashes",
        "pbrMetallicRoughness": {
            "baseColorFactor": [0.008, 0.005, 0.004, 1.0],
            "metallicFactor": 0.0, "roughnessFactor": 0.72,
        },
        "doubleSided": True,
    })
    m_eye = glb.add_material({
        "name": "LeonidaEyeScleraIris",
        "pbrMetallicRoughness": {"baseColorTexture": {"index": t_eye_alb}, "metallicFactor": 0.0, "roughnessFactor": 0.10},
    })
    m_cornea = glb.add_material({
        "name": "LeonidaCornea",
        "pbrMetallicRoughness": {"baseColorFactor": [0.0, 0.0, 0.0, 0.03], "metallicFactor": 0.0, "roughnessFactor": 0.02},
        "alphaMode": "BLEND",
    })
    m_hair_solid = glb.add_material({
        "name": "LeonidaHairSolid",
        "pbrMetallicRoughness": {"baseColorTexture": {"index": t_hair_opaque}, "metallicFactor": 0.0, "roughnessFactor": 0.56},
        "normalTexture": {"index": t_hair_norm, "scale": 0.90},
        "doubleSided": False,  # Front-side only on closed scalp/braids so inside NEVER catches grey light!
    })
    m_hair_cards = glb.add_material({
        "name": "LeonidaHairStrands",
        "pbrMetallicRoughness": {"baseColorTexture": {"index": t_hair_rgba}, "metallicFactor": 0.0, "roughnessFactor": 0.50},
        "normalTexture": {"index": t_hair_norm, "scale": 0.90},
        "alphaMode": "MASK", "alphaCutoff": 0.28, "doubleSided": True,
    })
    m_gold = glb.add_material({
        "name": "LeonidaGold18k",
        "pbrMetallicRoughness": {"baseColorFactor": [0.85, 0.56, 0.20, 1.0], "metallicFactor": 1.0, "roughnessFactor": 0.14},
    })

    mesh_head = glb.add_mesh("HeadMesh", full_head_v, full_head_uv_gltf, full_head_f, m_skin, normals=full_head_normals)
    mesh_eye_in = glb.add_mesh("EyeballInner", eye_in[0], eye_in_uv_gltf, eye_in[2], m_eye)
    mesh_cornea = glb.add_mesh("CorneaDome", eye_cornea[0], eye_in_uv_gltf, eye_cornea[2], m_cornea)
    mesh_lid_l = glb.add_mesh("LeftUpperLidMesh", lid_l[0], lid_l[1], lid_l[2], m_lid)
    mesh_lash_l = glb.add_mesh("LeftLashesMesh", lash_l[0], lash_l[1], lash_l[2], m_lash)
    mesh_lid_r = glb.add_mesh("RightUpperLidMesh", lid_r[0], lid_r[1], lid_r[2], m_lid)
    mesh_lash_r = glb.add_mesh("RightLashesMesh", lash_r[0], lash_r[1], lash_r[2], m_lash)
    mesh_scalp = glb.add_mesh("HairScalp", scalp_v, scalp_uv, scalp_f, m_hair_solid)
    mesh_braids = glb.add_mesh("HairBraids", braids_v, braids_uv, braids_f, m_hair_solid)
    mesh_strands_l = glb.add_mesh("HairStrandsLeft", strands_l[0], strands_l[1], strands_l[2], m_hair_cards)
    mesh_strands_r = glb.add_mesh("HairStrandsRight", strands_r[0], strands_r[1], strands_r[2], m_hair_cards)
    mesh_strands_b = glb.add_mesh("HairStrandsBack", strands_b[0], strands_b[1], strands_b[2], m_hair_cards)
    mesh_earring_l = glb.add_mesh("LeftEarringMesh", earring_l[0], earring_l[1], earring_l[2], m_gold)
    mesh_earring_r = glb.add_mesh("RightEarringMesh", earring_r[0], earring_r[1], earring_r[2], m_gold)

    n_head = glb.add_node("HeadMesh", mesh_idx=mesh_head)
    n_left_eye = glb.add_node("LeftEye", translation=[+EYE_X, EYE_Y, EYE_Z], children=[
        glb.add_node("LeftEyeInner", mesh_idx=mesh_eye_in), glb.add_node("LeftCornea", mesh_idx=mesh_cornea),
    ])
    n_right_eye = glb.add_node("RightEye", translation=[-EYE_X, EYE_Y, EYE_Z], children=[
        glb.add_node("RightEyeInner", mesh_idx=mesh_eye_in), glb.add_node("RightCornea", mesh_idx=mesh_cornea),
    ])
    n_left_lid = glb.add_node("LeftUpperLid", translation=[+EYE_X, EYE_Y, EYE_Z], children=[
        glb.add_node("LeftLidSkin", mesh_idx=mesh_lid_l), glb.add_node("LeftLashes", mesh_idx=mesh_lash_l),
    ])
    n_right_lid = glb.add_node("RightUpperLid", translation=[-EYE_X, EYE_Y, EYE_Z], children=[
        glb.add_node("RightLidSkin", mesh_idx=mesh_lid_r), glb.add_node("RightLashes", mesh_idx=mesh_lash_r),
    ])
    n_hair_root = glb.add_node("HairRoot", children=[
        glb.add_node("HairScalp", mesh_idx=mesh_scalp),
        glb.add_node("HairBraids", mesh_idx=mesh_braids),
        glb.add_node("HairStrandsLeft", mesh_idx=mesh_strands_l),
        glb.add_node("HairStrandsRight", mesh_idx=mesh_strands_r),
        glb.add_node("HairStrandsBack", mesh_idx=mesh_strands_b),
    ])
    ear_pierce_x, ear_pierce_y, ear_pierce_z = 0.0615, 0.0505, -0.0062
    n_left_earring = glb.add_node("LeftEarring", mesh_idx=mesh_earring_l, translation=[+ear_pierce_x, ear_pierce_y, ear_pierce_z])
    n_right_earring = glb.add_node("RightEarring", mesh_idx=mesh_earring_r, translation=[-ear_pierce_x, ear_pierce_y, ear_pierce_z])

    total_bytes = glb.export(
        OUT_GLB,
        root_nodes=[n_head, n_left_eye, n_right_eye, n_left_lid, n_right_lid, n_hair_root, n_left_earring, n_right_earring],
    )
    total_tris = (
        len(full_head_f) + 2 * (len(eye_in[2]) + len(eye_cornea[2]))
        + len(lid_l[2]) + len(lash_l[2]) + len(lid_r[2]) + len(lash_r[2])
        + len(scalp_f) + len(braids_f)
        + len(strands_l[2]) + len(strands_r[2]) + len(strands_b[2])
        + len(earring_l[2]) + len(earring_r[2])
    )
    print(f"  Exported {OUT_GLB.name}: {total_bytes / 1024 / 1024:.2f} MB, {total_tris:,} total tris")

    # Visual Self-Check Render (4 views + Ref_02 side-by-side comparison!)
    print("Rendering 4-view orthographic visual self-check sheets...")
    t_r = time.time()
    face_alb_np = np.array(face_alb_img.resize((1024, 1024), Image.BILINEAR), dtype=np.float32)
    eye_alb_np = np.array(eye_alb_img.resize((512, 512), Image.BILINEAR), dtype=np.float32)
    hair_alb_np = np.array(hair_alb_img.resize((512, 512), Image.BILINEAR), dtype=np.float32)
    hair_alpha_np = np.array(hair_alpha_img.resize((512, 512), Image.BILINEAR), dtype=np.float32) / 255.0

    def make_item(v, uv, f, trans=(0, 0, 0), normals=None, **kw):
        vt = v + np.array(trans, dtype=np.float32)
        return {"verts": vt, "normals": normals if normals is not None else compute_vertex_normals(vt, f), "uvs": uv, "faces": f, **kw}

    render_items = [
        make_item(full_head_v, full_head_uv_gltf, full_head_f, normals=full_head_normals, albedo_arr=face_alb_np, spec_pow=32.0, spec_str=0.14),
        make_item(eye_in[0], eye_in_uv_gltf, eye_in[2], trans=(+EYE_X, EYE_Y, EYE_Z), albedo_arr=eye_alb_np, spec_pow=380.0, spec_str=0.90),
        make_item(eye_in[0], eye_in_uv_gltf, eye_in[2], trans=(-EYE_X, EYE_Y, EYE_Z), albedo_arr=eye_alb_np, spec_pow=380.0, spec_str=0.90),
        make_item(lash_l[0], lash_l[1], lash_l[2], trans=(+EYE_X, EYE_Y, EYE_Z), color=[14, 9, 7], spec_pow=12.0, spec_str=0.02, double_sided=True),
        make_item(lash_r[0], lash_r[1], lash_r[2], trans=(-EYE_X, EYE_Y, EYE_Z), color=[14, 9, 7], spec_pow=12.0, spec_str=0.02, double_sided=True),
        make_item(scalp_v, scalp_uv, scalp_f, albedo_arr=hair_alb_np, spec_pow=42.0, spec_str=0.18, double_sided=False),
        make_item(braids_v, braids_uv, braids_f, albedo_arr=hair_alb_np, spec_pow=46.0, spec_str=0.26, double_sided=False),
        make_item(strands_l[0], strands_l[1], strands_l[2], albedo_arr=hair_alb_np, alpha_arr=hair_alpha_np, spec_pow=42.0, spec_str=0.22, double_sided=True),
        make_item(strands_r[0], strands_r[1], strands_r[2], albedo_arr=hair_alb_np, alpha_arr=hair_alpha_np, spec_pow=42.0, spec_str=0.22, double_sided=True),
        make_item(strands_b[0], strands_b[1], strands_b[2], albedo_arr=hair_alb_np, alpha_arr=hair_alpha_np, spec_pow=42.0, spec_str=0.22, double_sided=True),
        make_item(earring_l[0], earring_l[1], earring_l[2], trans=(+ear_pierce_x, ear_pierce_y, ear_pierce_z), color=[235, 196, 118], spec_pow=96.0, spec_str=0.85),
        make_item(earring_r[0], earring_r[1], earring_r[2], trans=(-ear_pierce_x, ear_pierce_y, ear_pierce_z), color=[235, 196, 118], spec_pow=96.0, spec_str=0.85),
    ]

    views = [
        ("Front Close-Up (0 deg)", 0.0, 0.0),
        ("3/4 Left (+37 deg)", 37.0, 0.0),
        ("Side Profile (+90 deg)", 90.0, 0.0),
        ("Back (+180 deg)", 180.0, 0.0),
    ]
    pw, ph = 380, 420
    sheet_tex = Image.new("RGB", (pw * 4, ph), (172, 165, 155))
    sheet_clay = Image.new("RGB", (pw * 4, ph), (65, 68, 76))
    draw_tex = ImageDraw.Draw(sheet_tex)
    draw_clay = ImageDraw.Draw(sheet_clay)

    rendered_views = []
    for idx_v, (label, yaw_d, pitch_d) in enumerate(views):
        im_t = rasterize_scene_ortho(render_items, width=pw, height=ph, yaw_deg=yaw_d, pitch_deg=pitch_d,
                                     center=(0.0, 0.068, 0.0), scale_m=0.33, bg_rgb=(172, 165, 155), clay_mode=False)
        rendered_views.append(im_t)
        sheet_tex.paste(im_t, (idx_v * pw, 0))
        draw_tex.rectangle([idx_v * pw, 0, idx_v * pw + 185, 22], fill=(28, 24, 22))
        draw_tex.text((idx_v * pw + 8, 5), label, fill=(245, 238, 225))

        im_c = rasterize_scene_ortho(render_items[:5], width=pw, height=ph, yaw_deg=yaw_d, pitch_deg=pitch_d,
                                     center=(0.0, 0.075, 0.0), scale_m=0.28, bg_rgb=(65, 68, 76), clay_mode=True)
        sheet_clay.paste(im_c, (idx_v * pw, 0))
        draw_clay.rectangle([idx_v * pw, 0, idx_v * pw + 210, 22], fill=(22, 24, 28))
        draw_clay.text((idx_v * pw + 8, 5), f"CLAY: {label}", fill=(240, 240, 245))

    sheet_tex.save(DEBUG_DIR / "face_preview.png")
    sheet_clay.save(DEBUG_DIR / "face_sculpt_clay.png")

    ref2_pil = Image.open(REF_PORTRAIT).convert("RGB")
    ref_front_crop = ref2_pil.crop((80, 10, 600, 585)).resize((pw, ph), Image.BICUBIC)
    ref_34_crop = ref2_pil.crop((760, 10, 1280, 585)).resize((pw, ph), Image.BICUBIC)
    cmp_sheet = Image.new("RGB", (pw * 4, ph), (25, 25, 28))
    cmp_sheet.paste(ref_front_crop, (0, 0))
    cmp_sheet.paste(rendered_views[0], (pw, 0))
    cmp_sheet.paste(ref_34_crop, (pw * 2, 0))
    cmp_sheet.paste(rendered_views[1], (pw * 3, 0))
    dc = ImageDraw.Draw(cmp_sheet)
    for idx_l, lbl in enumerate(["REF_02 Front", "3D GLB Front (P2)", "REF_02 3/4", "3D GLB 3/4 (P2)"]):
        dc.rectangle([idx_l * pw, 0, idx_l * pw + 165, 22], fill=(20, 18, 16))
        dc.text((idx_l * pw + 8, 5), lbl, fill=(250, 235, 200))
    cmp_sheet.save(DEBUG_DIR / "face_vs_ref_compare.png")

    print(f"  Rendered self-check sheets in {time.time() - t_r:.2f}s (total {time.time() - t_start:.2f}s)")


if __name__ == "__main__":
    main()
