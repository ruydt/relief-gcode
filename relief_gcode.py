#!/usr/bin/env python3
"""
relief_gcode.py  -  Heightfield CNC relief carving G-code generator (v2)
========================================================================
Generates ball-end G-code straight from a depth-map image (white = high,
black = deep/background), optionally mixed with a photo's luminance for
fine engraved detail.

v2 adds:
  - MODE: "single" (one continuous pass, no roughing) or "rough_finish"
  - MAX_PLUNGE_DROP: safety lift threshold (lift only at steep drops)
  - ORIGIN: "center" or "corner" zeroing
  - continuous motion: no per-segment retracts; ball stays down and flows
  - built-in simulator: gouge / depth / unsafe-rapid / hard-dive checks

Machine output: metric, absolute (G21 G90 G94), plain G0/G1 + M3/M5/M8/M9,
digestible by grbl and Chinese DSP pendants (RichAuto / Shanlong) from a
FAT32 USB stick.  Z0 = top of stock; cutting Z always negative.

Dependencies: pip install numpy scipy pillow
"""

import numpy as np
import re
from PIL import Image
from scipy.ndimage import grey_dilation


# ============================================================================
# CONFIG  - a plain dict so a web UI can build it straight from form fields.
# ============================================================================
def default_config():
    return dict(
        # --- inputs ---
        depth_map      = "image.png",  # grayscale depth map (white = high)
        fine_detail    = "g7.png",     # optional photo for micro detail ("" = none)
        fine_strength  = 0.06,         # fine bump amplitude, relative to depth range

        # --- geometry ---
        size_x         = 190.0,        # carved width (mm), square area
        depth          = 15.0,         # total relief depth (mm); Z spans 0..-depth
        origin         = "center",     # "center" or "corner" (front-left)
        invert_depth   = False,        # flip near/far if white = deep in your map

        # --- tool / motion ---
        tool_dia       = 4.0,          # ball-end diameter (mm)
        safe_z         = 5.0,          # rapid height above stock top (mm)
        spindle        = 11000,        # rpm
        plunge_feed    = 500,          # mm/min vertical entry
        coolant        = True,         # emit M8 / M9

        # --- mode ---
        mode           = "single",     # "single"  or  "rough_finish"
        max_plunge_drop= 3.0,          # mm; lift & re-plunge if surface drops more
                                       # than this between consecutive cut points

        # --- finishing pass (always used) ---
        finish_stepover= 0.4,          # mm between rows
        finish_feed    = 2500,         # mm/min
        finish_chord   = 0.015,        # mm chord tolerance (point reduction)

        # --- roughing pass (used only when mode == "rough_finish") ---
        rough_stepdown = 1.5,          # mm per layer
        rough_stepover = 1.6,          # mm between rows
        rough_skin     = 0.5,          # mm left for finishing
        rough_feed     = 2000,         # mm/min
        rough_chord    = 0.03,         # mm chord tolerance

        # --- sampling ---
        grid           = 1024,         # image resized to grid x grid (higher=sharper,slower)
    )


# ----------------------------------------------------------------------------
# 1. Heightfield  ->  Z(x,y) in machine coords (0 = stock top, -depth = deepest)
# ----------------------------------------------------------------------------
def _load_gray01(path, grid):
    """Load an image as a float array in 0..1, handling 8-bit AND 16-bit
    depth maps. Pillow's .convert('L') clips 16-bit data, so read the raw
    values and scale by the true bit depth instead."""
    img = Image.open(path)
    # 16-bit single channel ('I;16', 'I') -> read raw, scale by actual range
    if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        arr = np.asarray(img, dtype=np.float64)
        arr = arr / 65535.0 if arr.max() > 255 else arr / 255.0
        img = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))
    else:
        img = img.convert("L")
    img = img.resize((grid, grid), Image.LANCZOS)
    return np.asarray(img, dtype=np.float64) / 255.0


def build_heightfield(cfg):
    g = cfg["grid"]
    H = _load_gray01(cfg["depth_map"], g)
    if cfg.get("invert_depth"):
        H = 1.0 - H                                  # flip near/far convention
    if cfg["fine_detail"]:
        lum = _load_gray01(cfg["fine_detail"], g)
        H = H + (lum - 0.5) * cfg["fine_strength"]
    H = (H - H.min()) / (H.max() - H.min())          # normalize 0..1
    return H * cfg["depth"] - cfg["depth"]           # 0 = top, -depth = deepest


# ----------------------------------------------------------------------------
# 2. Ball-end cutter offset surface (drop-cutter via spherical grey dilation)
# ----------------------------------------------------------------------------
def offset_surface(Z, pitch, radius):
    k = int(np.ceil(radius / pitch))
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    d2 = (xx * pitch) ** 2 + (yy * pitch) ** 2
    dome = np.full(d2.shape, -np.inf)
    m = d2 <= radius * radius
    dome[m] = np.sqrt(radius * radius - d2[m]) - radius   # 0 at center, -R at rim
    tip = grey_dilation(Z, structure=dome)
    return np.minimum(tip, 0.0)                           # never above stock top


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _fmt(v):
    return f"{v:.3f}".rstrip("0").rstrip(".")

def _simplify(x, z, tol):
    """Greedy chord fit; keep points deviating > tol from a straight line."""
    n = len(x); keep = [0]; a = 0
    while a < n - 1:
        b = a + 1
        while b < n - 1:
            x0, z0, x1, z1 = x[a], z[a], x[b + 1], z[b + 1]
            t = (x[a + 1:b + 1] - x0) / (x1 - x0)
            if np.abs(z0 + t * (z1 - z0) - z[a + 1:b + 1]).max() > tol:
                break
            b += 1
        keep.append(b); a = b
    return keep

def _axes(cfg, N):
    """Return x and y sample coordinates honoring the chosen origin."""
    s = cfg["size_x"]
    if cfg["origin"] == "center":
        xs = np.linspace(-s / 2, s / 2, N)
        ys = np.linspace(s / 2, -s / 2, N)     # row 0 = +Y (image top)
    else:  # corner: front-left = 0,0 ; area in +X / +Y quadrant
        xs = np.linspace(0, s, N)
        ys = np.linspace(s, 0, N)
    return xs, ys

def _header(cfg, title):
    g = [f"({title})", "G21 G90 G94", "G17", f"M3 S{cfg['spindle']}"]
    if cfg["coolant"]:
        g.append("M8")
    g.append(f"G0 Z{_fmt(cfg['safe_z'])}")
    return g

def _footer(cfg):
    g = [f"G0 Z{_fmt(cfg['safe_z'])}"]
    if cfg["coolant"]:
        g.append("M9")
    g += ["M5", "G0 X0 Y0", "M30"]
    return g


# ----------------------------------------------------------------------------
# 3a. Continuous finishing pass (used by both modes)
#     Flows row to row without retracting, EXCEPT a safety lift when the
#     surface drops more than max_plunge_drop between consecutive points.
# ----------------------------------------------------------------------------
def _finishing(cfg, tip, xs, ys, pitch):
    rows = np.arange(0, len(ys), max(1, int(round(cfg["finish_stepover"] / pitch))))
    drop = cfg["max_plunge_drop"]
    pf, cf = cfg["plunge_feed"], cfg["finish_feed"]
    g = [f"F{cf}"]
    first = True
    rev = False
    for r in rows:
        zrow = tip[r]
        X = xs[::-1] if rev else xs
        Zr = zrow[::-1] if rev else zrow
        keep = _simplify(X, Zr, cfg["finish_chord"])
        if first:
            g.append(f"G0 X{_fmt(X[0])} Y{_fmt(ys[r])}")
            g.append(f"G1 Z{_fmt(Zr[0])} F{pf}")
            g.append(f"F{cf}")
            first = False
        else:
            if Zr[0] < prev_z - drop:                      # steep step to new row
                g.append(f"G0 Z{_fmt(cfg['safe_z'])}")
                g.append(f"G0 X{_fmt(X[0])} Y{_fmt(ys[r])}")
                g.append(f"G1 Z{_fmt(Zr[0])} F{pf}")
                g.append(f"F{cf}")
            else:
                g.append(f"G1 X{_fmt(X[0])} Y{_fmt(ys[r])} Z{_fmt(Zr[0])}")
        last = keep[0]
        for k in keep[1:]:
            if Zr[k] < Zr[last] - drop:                    # steep dive along row
                g.append(f"G0 Z{_fmt(cfg['safe_z'])}")
                g.append(f"G0 X{_fmt(X[k])} Y{_fmt(ys[r])}")
                g.append(f"G1 Z{_fmt(Zr[k])} F{pf}")
                g.append(f"F{cf}")
            else:
                g.append(f"G1 X{_fmt(X[k])} Z{_fmt(Zr[k])}")
            last = k
        prev_z = Zr[keep[-1]]
        rev = not rev
    return g


# ----------------------------------------------------------------------------
# 3b. Roughing pass (only when mode == "rough_finish")
#     Layered zigzag; cuts only where material remains; leaves a skin.
# ----------------------------------------------------------------------------
def _roughing(cfg, tip, xs, ys, pitch):
    floor = np.minimum(tip + cfg["rough_skin"], 0.0)
    layers = list(np.arange(-cfg["rough_stepdown"], -cfg["depth"] - 1e-9,
                            -cfg["rough_stepdown"]))
    if not layers or layers[-1] > -cfg["depth"]:
        layers.append(-cfg["depth"])
    rows = np.arange(0, len(ys), max(1, int(round(cfg["rough_stepover"] / pitch))))
    rf, pf = cfg["rough_feed"], cfg["plunge_feed"]
    g = [f"F{rf}"]
    prev = np.zeros_like(tip)
    for L in layers:
        cur = np.maximum(floor, L)
        rev = False
        for r in rows:
            need = cur[r] < prev[r] - 0.05
            if not need.any():
                continue
            idx = np.where(need)[0]
            segs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
            if rev:
                segs = segs[::-1]
            for seg in segs:
                i0, i1 = seg[0], seg[-1]
                X = xs[i0:i1 + 1]; Zr = cur[r][i0:i1 + 1]
                if rev:
                    X = X[::-1]; Zr = Zr[::-1]
                keep = _simplify(X, Zr, cfg["rough_chord"])
                g.append(f"G0 X{_fmt(X[0])} Y{_fmt(ys[r])}")
                g.append(f"G1 Z{_fmt(Zr[0])} F{pf}")
                g.append(f"F{rf}")
                for k in keep[1:]:
                    g.append(f"G1 X{_fmt(X[k])} Z{_fmt(Zr[k])}")
                g.append(f"G0 Z{_fmt(cfg['safe_z'])}")
            rev = not rev
        prev = cur
    return g


# ----------------------------------------------------------------------------
# 4. Top-level generator -> returns the full G-code string
# ----------------------------------------------------------------------------
def generate(cfg):
    Z = build_heightfield(cfg)
    N = Z.shape[0]
    pitch = cfg["size_x"] / (N - 1)
    xs, ys = _axes(cfg, N)
    tip = offset_surface(Z, pitch, cfg["tool_dia"] / 2.0)

    title = "RELIEF %s - BALL %gMM - DEPTH %gMM" % (
        "SINGLE PASS" if cfg["mode"] == "single" else "ROUGH+FINISH",
        cfg["tool_dia"], cfg["depth"])
    lines = _header(cfg, title)
    if cfg["mode"] == "rough_finish":
        lines += _roughing(cfg, tip, xs, ys, pitch)
        lines.append("(=== FINISHING - SAME TOOL, DO NOT RE-ZERO ===)")
    lines += _finishing(cfg, tip, xs, ys, pitch)
    lines += _footer(cfg)
    return "\n".join(lines) + "\n", tip


# ----------------------------------------------------------------------------
# 5. Simulator / safety checker  - run on the produced G-code before cutting
# ----------------------------------------------------------------------------
def verify(gcode_text, tip, cfg, tol=0.06):
    N = tip.shape[0]; s = cfg["size_x"]; safe = cfg["safe_z"]
    if cfg["origin"] == "center":
        def to_rc(x, y):
            c = (x + s / 2) / s * (N - 1); r = (s / 2 - y) / s * (N - 1)
            return r, c
    else:
        def to_rc(x, y):
            c = x / s * (N - 1); r = (s - y) / s * (N - 1)
            return r, c
    def surf(x, y):
        r, c = to_rc(x, y)
        r = np.clip(r, 0, N - 1); c = np.clip(c, 0, N - 1)
        r0, c0 = int(r), int(c); r1, c1 = min(r0 + 1, N - 1), min(c0 + 1, N - 1)
        fr, fc = r - r0, c - c0
        return (tip[r0, c0] * (1 - fr) * (1 - fc) + tip[r0, c1] * (1 - fr) * fc +
                tip[r1, c0] * fr * (1 - fc) + tip[r1, c1] * fr * fc)

    x = y = 0.0; z = 50.0; mode = None
    minz = 1e9; gouges = 0; worst = 0.0; bad_rapids = 0
    worst_dive = 0.0; cutlen = 0.0
    for line in gcode_text.splitlines():
        line = line.strip()
        if not line or line.startswith("("):
            continue
        m = dict(re.findall(r"([GXYZFMS])([-\d.]+)", line))
        if "G" in m and float(m["G"]) in (0, 1):
            mode = int(float(m["G"]))
        nx = float(m.get("X", x)); ny = float(m.get("Y", y)); nz = float(m.get("Z", z))
        moved_xy = (abs(nx - x) > 1e-6 or abs(ny - y) > 1e-6)
        if mode == 0 and moved_xy and max(z, nz) < safe - 0.01:
            bad_rapids += 1
        if mode == 1 and (moved_xy or nz != z):
            cutlen += np.hypot(nx - x, ny - y)
            if nz < z and moved_xy:                     # diagonal dive (not pure plunge)
                worst_dive = max(worst_dive, z - nz)
            if min(z, nz) < 0:
                for t in np.linspace(0, 1, 6):
                    px, py, pz = x + t * (nx - x), y + t * (ny - y), z + t * (nz - z)
                    if surf(px, py) - pz > tol:
                        gouges += 1; worst = max(worst, surf(px, py) - pz); break
        minz = min(minz, nz); x, y, z = nx, ny, nz
    return dict(minZ=round(minz, 3), gouges=gouges, worst_gouge=round(worst, 3),
                unsafe_rapids=bad_rapids, worst_diagonal_dive=round(worst_dive, 3),
                cut_length_m=round(cutlen / 1000, 1))


# ----------------------------------------------------------------------------
# CLI usage
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    cfg = default_config()
    # ---- single-pass tiger settings (what produced tiger_single.nc) ----
    cfg.update(mode="single", size_x=190.0, depth=15.0, tool_dia=4.0,
               finish_stepover=0.4, finish_feed=2500, plunge_feed=500,
               spindle=11000, max_plunge_drop=3.0, origin="center", grid=1024)

    gcode, tip = generate(cfg)
    open("relief_out.nc", "w").write(gcode)
    print("wrote relief_out.nc  (%d lines)" % gcode.count("\n"))
    print("verify:", verify(gcode, tip, cfg))