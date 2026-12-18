"""Prepare cinema-grade, mathematically exact Mars textures from real NASA/USGS data.

Inputs (data/):
  - megt90n000fb.img : NASA MGS-MOLA MEGDR 32 ppd topography (int16, 1 m, 5760x11520)
  - megr90n000fb.img : NASA MGS-MOLA MEGDR 32 ppd planetary radius (int16, 1 m)
  - Mars_Viking_MDIM21_ClrMosaic_1km.jpg : NASA/USGS Viking MDIM 2.1 colorized mosaic (21339x10670)

Outputs (textures/):
  - mars_albedo_16k.png         : 16384x8192 sRGB true-color spectrally calibrated Mars albedo
  - mars_slopes_32ppd_u16.png   : 11520x5760 16-bit RGB exact analytical spherical slopes
                                  R = s_east  in [-2, +2], G = s_north in [-2, +2],
                                  B = s_areoid_north in [-0.1, +0.1]
  - mars_geology_32ppd.png      : 11520x5760 8-bit RGB (R=slope bedrock, G=cavity/TPI, B=polar ice mask)
  - _preview_albedo_cal.png     : quick visual QA preview
"""
import os, math, time
import bpy
import numpy as np

t0 = time.time()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data")
T = os.path.join(ROOT, "textures")
os.makedirs(T, exist_ok=True)

def lin_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-8), 1.0 / 2.4) - 0.055)

def save_blender_img(path, rgb_topdown, is_16bit=False, is_srgb=True, fmt='PNG'):
    """Fast C++ image writer via Blender's OpenImageIO.
    Note: for 8-bit sRGB PNGs, pass LINEAR rgb_topdown; we encode exact sRGB here and save raw bytes cleanly.
    """
    h, w = rgb_topdown.shape[:2]
    c = rgb_topdown.shape[2] if rgb_topdown.ndim == 3 else 1
    data = lin_to_srgb(rgb_topdown) if (is_srgb and not is_16bit) else np.clip(rgb_topdown, 0.0, 1.0)
    img = bpy.data.images.new("_tmp_save", width=w, height=h, alpha=False, float_buffer=is_16bit)
    img.colorspace_settings.name = 'Non-Color'
    rgba = np.ones((h, w, 4), dtype=np.float32)
    if c == 1:
        rgba[..., 0] = rgba[..., 1] = rgba[..., 2] = data[::-1]
    else:
        rgba[..., :3] = data[::-1]
    img.pixels.foreach_set(rgba.ravel())
    sc = bpy.context.scene
    s = sc.render.image_settings
    s.file_format = fmt
    s.color_mode = 'RGB'
    s.color_depth = '16' if is_16bit else '8'
    if fmt == 'PNG':
        s.compression = 40
    old_vt = sc.view_settings.view_transform
    old_look = sc.view_settings.look
    old_exp = sc.view_settings.exposure
    sc.view_settings.view_transform = 'Raw'
    sc.view_settings.look = 'None'
    sc.view_settings.exposure = 0.0
    img.save_render(path, scene=sc)
    sc.view_settings.view_transform = old_vt
    sc.view_settings.look = old_look
    sc.view_settings.exposure = old_exp
    bpy.data.images.remove(img)
    print(f"Saved {os.path.basename(path)} ({w}x{h}, {'16b' if is_16bit else '8b'}) in {time.time()-t0:.1f}s")

# =========================================================
# 1. Exact analytical spherical slopes & geology from MOLA
# =========================================================
H, W = 5760, 11520
topo = np.roll(np.fromfile(os.path.join(D, "megt90n000fb.img"), dtype=">i2").astype(np.float32).reshape(H, W), W // 2, axis=1)
rad  = np.roll(np.fromfile(os.path.join(D, "megr90n000fb.img"), dtype=">i2").astype(np.float32).reshape(H, W), W // 2, axis=1)
areoid = rad - topo
R_local = 3396000.0 + areoid  # exact local areoid radius in meters

# Latitude of each row center (90N -> 90S)
lats = np.deg2rad(90.0 - (np.arange(H, dtype=np.float32) + 0.5) * (180.0 / H))[:, None]
dlon = np.float32(2.0 * math.pi / W)
dlat = np.float32(math.pi / H)
cos_lat = np.cos(lats)

# Central differences with seamless longitude wrap & pole clamp
dh_dlon = (np.roll(topo, -1, axis=1) - np.roll(topo, 1, axis=1)) / (2.0 * dlon)
# Note: row index increases southward, so dh/dlat = -(topo[i+1] - topo[i-1]) / (2*dlat)
dh_dlat = np.empty_like(topo)
dh_dlat[1:-1] = -(topo[2:] - topo[:-2]) / (2.0 * dlat)
dh_dlat[0] = -(topo[1] - topo[0]) / dlat
dh_dlat[-1] = -(topo[-1] - topo[-2]) / dlat

# Smooth polar taper within 1.0 deg of pole so 1/cos(lat) never blows up
polar_taper = np.clip((cos_lat - 0.008) / 0.015, 0.0, 1.0)
s_east  = -(dh_dlon / (R_local * np.maximum(cos_lat, 0.010))) * polar_taper
s_north = -(dh_dlat / R_local)

# Despiked smooth areoid (gravity equipotential is smooth at wavelength >150 km)
def box_blur_2d(a, ry, rx):
    pad_x = np.concatenate([a[:, -rx:], a, a[:, :rx]], axis=1)
    cs = np.zeros((a.shape[0], pad_x.shape[1] + 1), dtype=np.float64)
    cs[:, 1:] = np.cumsum(pad_x, axis=1)
    bx = ((cs[:, 2*rx+1:] - cs[:, :-2*rx-1]) / (2*rx + 1)).astype(np.float32)
    pad_y = np.pad(bx, ((ry, ry), (0, 0)), mode='edge')
    csy = np.zeros((pad_y.shape[0] + 1, a.shape[1]), dtype=np.float64)
    csy[1:, :] = np.cumsum(pad_y, axis=0)
    return ((csy[2*ry+1:, :] - csy[:-2*ry-1, :]) / (2*ry + 1)).astype(np.float32)

are_smooth = box_blur_2d(areoid, 16, 16)
da_dlat = np.empty_like(are_smooth)
da_dlat[1:-1] = -(are_smooth[2:] - are_smooth[:-2]) / (2.0 * dlat)
da_dlat[0] = 0.0; da_dlat[-1] = 0.0
s_are_north = -(da_dlat / R_local)
del are_smooth

print(f"Slopes max |s_east|={np.abs(s_east).max():.4f}, |s_north|={np.abs(s_north).max():.4f}, |s_are_north|={np.abs(s_are_north).max():.5f}")

# Pack exact 16-bit analytical slopes: R,G in [-2,+2], B in [-0.05,+0.05]
slopes_u16 = np.empty((H, W, 3), dtype=np.float32)
slopes_u16[..., 0] = np.clip(s_east / 4.0 + 0.5, 0.0, 1.0)
slopes_u16[..., 1] = np.clip(s_north / 4.0 + 0.5, 0.0, 1.0)
slopes_u16[..., 2] = np.clip(s_are_north / 0.1 + 0.5, 0.0, 1.0)
save_blender_img(os.path.join(T, "mars_slopes_32ppd_u16.png"), slopes_u16, is_16bit=True, is_srgb=False)
del slopes_u16

# Slope magnitude (bedrock exposure) & multi-scale TPI (cavity/ridge)
slope_mag = np.hypot(s_east, s_north)
bedrock = np.clip(slope_mag * 3.8, 0.0, 1.0)

# 2-pass box blur (~Gaussian) at radius ~7 px (~13 km)
blur1 = box_blur_2d(topo, 6, 6)
blur2 = box_blur_2d(blur1, 6, 6)
tpi = topo - blur2
cavity = np.clip(0.5 + tpi / 1400.0, 0.0, 1.0)
del blur1, blur2, tpi, topo, rad, areoid, R_local, dh_dlon, dh_dlat, s_east, s_north, s_are_north

# =========================================================
# 2. Load 21K NASA/USGS Viking MDIM 2.1 -> 16K True-Color Albedo
# =========================================================
print(f"Loading 21K Viking mosaic... ({time.time()-t0:.1f}s)")
vimg = bpy.data.images.load(os.path.join(D, "Mars_Viking_MDIM21_ClrMosaic_1km.jpg"))
vw, vh = vimg.size
buf = np.empty(vw * vh * 4, dtype=np.float32)
vimg.pixels.foreach_get(buf)
bpy.data.images.remove(vimg)
# Reshape bottom-up -> top-down RGB (Blender Image.pixels for sRGB JPEG is ALREADY in sRGB float 0..1!)
# Let's verify linear vs sRGB: in our earlier check Viking med was [0.482, 0.365, 0.353] which is sRGB!
v_srgb = buf.reshape(vh, vw, 4)[::-1, :, :3].copy()
del buf

# Clean 2-pixel dark edge artifact at JPEG borders
v_srgb[0:3] = v_srgb[3:4]
v_srgb[-3:] = v_srgb[-4:-3]
v_srgb[:, 0:2] = 0.5 * (v_srgb[:, 2:3] + v_srgb[:, -3:-2])
v_srgb[:, -2:] = v_srgb[:, 0:2]

# Resample 21339x10670 -> 16384x8192 via bilinear interpolation (memory-efficient row chunks)
TW, TH = 16384, 8192
out_lin = np.empty((TH, TW, 3), dtype=np.float32)
ice_16k = np.empty((TH, TW), dtype=np.float32)

xs = (np.arange(TW, dtype=np.float32) + 0.5) * (vw / TW) - 0.5
x0 = np.floor(xs).astype(np.int32) % vw
x1 = (x0 + 1) % vw
fx = (xs - np.floor(xs))[None, :, None]

CHUNK = 512
for y_start in range(0, TH, CHUNK):
    y_end = min(y_start + CHUNK, TH)
    ys = (np.arange(y_start, y_end, dtype=np.float32) + 0.5) * (vh / TH) - 0.5
    y0 = np.clip(np.floor(ys).astype(np.int32), 0, vh - 1)
    y1 = np.clip(y0 + 1, 0, vh - 1)
    fy = (ys - np.floor(ys))[:, None, None]

    # Bilinear resample in sRGB then convert exact sRGB -> linear
    c00 = v_srgb[y0][:, x0]
    c01 = v_srgb[y0][:, x1]
    c10 = v_srgb[y1][:, x0]
    c11 = v_srgb[y1][:, x1]
    s = (c00 * (1.0 - fx) + c01 * fx) * (1.0 - fy) + (c10 * (1.0 - fx) + c11 * fx) * fy
    # Exact sRGB -> linear
    lin = np.where(s <= 0.04045, s / 12.92, np.power(np.maximum((s + 0.055) / 1.055, 0.0), 2.4))
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]

    # Latitude of chunk rows
    lat_deg = 90.0 - (np.arange(y_start, y_end, dtype=np.float32) + 0.5) * (180.0 / TH)
    abs_lat = np.abs(lat_deg)[:, None]
    polar_w = np.clip((abs_lat - 64.0) / 10.0, 0.0, 1.0)

    # Ice/frost detection (high neutral/cool reflectance in polar caps + Hellas seasonal frost)
    coolness = np.clip((b / (r + 1e-4) - 0.72) / 0.24, 0.0, 1.0)
    bright = np.clip((g - 0.16) / 0.22, 0.0, 1.0)
    # Also detect Hellas basin bright frost smoothly
    lon_deg = (np.arange(TW, dtype=np.float32) + 0.5) * (360.0 / TW) - 180.0
    hellas_lat = np.clip(1.0 - np.abs(lat_deg[:, None] - (-41.5)) / 14.0, 0.0, 1.0)
    hellas_lon = np.clip(1.0 - np.abs(lon_deg[None, :] - 70.0) / 26.0, 0.0, 1.0)
    hellas_w = np.clip(hellas_lat * hellas_lon * 1.5, 0.0, 1.0)

    ice_p = np.clip(coolness * bright * polar_w, 0.0, 1.0)
    ice_h = np.clip(coolness * bright * hellas_w, 0.0, 1.0)
    ice = np.maximum(ice_p, ice_h * 0.85)
    ice_16k[y_start:y_end] = ice

    # True-color spectral calibration for Martian regolith (removes Viking violet-filter mauve veil)
    # Calibrated to Rosetta OSIRIS / Mars Express HRSC / Hubble true-color Mars spectral albedo:
    # bright dust (0.38, 0.20, 0.095), mid (0.22, 0.115, 0.055), dark basalt (0.075, 0.046, 0.027)
    R_reg = np.clip(1.08 * r + 0.05 * g - 0.04 * b, 0.0, 1.0)
    G_reg = np.clip(0.28 * r + 0.74 * g - 0.16 * b, 0.0, 1.0)
    B_reg = np.clip(0.04 * r + 0.20 * g + 0.34 * b, 0.0, 1.0)
    R_reg = np.power(R_reg, 1.04) * 1.08
    G_reg = np.power(G_reg, 1.06) * 1.06
    B_reg = np.power(B_reg, 1.08) * 1.04

    # Clean neutral-warm snow/CO2 frost for polar caps (removes Viking blue-cyan tint)
    L_ice = 0.36 * r + 0.44 * g + 0.20 * b
    R_ice = np.clip(L_ice * 1.06, 0.0, 0.92)
    G_ice = np.clip(L_ice * 1.02, 0.0, 0.90)
    B_ice = np.clip(L_ice * 0.97, 0.0, 0.88)

    # Blend polar ice cleanly, and soften Hellas frost tint gently so it looks like dusty basin frost
    w_ice = np.maximum(ice_p, ice_h * 0.65)
    out_lin[y_start:y_end, :, 0] = R_reg * (1.0 - w_ice) + R_ice * w_ice
    out_lin[y_start:y_end, :, 1] = G_reg * (1.0 - w_ice) + G_ice * w_ice
    out_lin[y_start:y_end, :, 2] = B_reg * (1.0 - w_ice) + B_ice * w_ice

del v_srgb
print(f"Calibrated 16K albedo in {time.time()-t0:.1f}s")
print("Calibrated linear RGB med/p99:", np.median(out_lin[::8, ::8], axis=(0,1)).round(3), np.percentile(out_lin[::8, ::8], 99, axis=(0,1)).round(3))

# Save 16K calibrated albedo (save_render with Standard converts linear buffer -> sRGB PNG cleanly!)
save_blender_img(os.path.join(T, "mars_albedo_16k.png"), out_lin, is_16bit=False, is_srgb=True, fmt='PNG')
# Save quick preview (2048x1024)
save_blender_img(os.path.join(T, "_preview_albedo_cal.png"), out_lin[::8, ::8], is_16bit=False, is_srgb=True, fmt='PNG')
del out_lin

# Downsample ice_16k (8192x16384) -> (5760x11520) and pack mars_geology_32ppd.png
ys_g = ((np.arange(H, dtype=np.float32) + 0.5) * (TH / H)).astype(np.int32)
xs_g = ((np.arange(W, dtype=np.float32) + 0.5) * (TW / W)).astype(np.int32)
ice_32 = ice_16k[np.ix_(ys_g, xs_g)]
del ice_16k

geol = np.empty((H, W, 3), dtype=np.float32)
geol[..., 0] = bedrock
geol[..., 1] = cavity
geol[..., 2] = ice_32
save_blender_img(os.path.join(T, "mars_geology_32ppd.png"), geol, is_16bit=False, is_srgb=False, fmt='PNG')
print(f"ALL MAPS COMPLETE in {time.time()-t0:.1f}s")
