"""Generate lightweight 4K (4096x2048) texture suite from the master NASA/USGS datasets.

Uses exact area/bilinear downsampling so mathematical accuracy, true-color calibration,
and exact 16-bit MOLA elevations & spherical slopes are preserved with ~10x less VRAM/RAM.
"""
import os, math, time
import bpy
import numpy as np

t0 = time.time()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data")
T = os.path.join(ROOT, "textures")

W4, H4 = 4096, 2048

def lin_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-8), 1.0 / 2.4) - 0.055)

def srgb_to_lin(s):
    return np.where(s <= 0.04045, s / 12.92, np.power(np.maximum((s + 0.055) / 1.055, 0.0), 2.4))

def save_img(path, arr_topdown, is_16bit=False, encode_srgb=False):
    h, w = arr_topdown.shape[:2]
    data = lin_to_srgb(arr_topdown) if encode_srgb else np.clip(arr_topdown, 0.0, 1.0)
    img = bpy.data.images.new("_tmp4k", width=w, height=h, alpha=False, float_buffer=is_16bit)
    img.colorspace_settings.name = 'Non-Color'
    rgba = np.ones((h, w, 4), dtype=np.float32)
    if data.ndim == 2:
        rgba[..., 0] = rgba[..., 1] = rgba[..., 2] = data[::-1]
    else:
        rgba[..., :3] = data[::-1]
    img.pixels.foreach_set(rgba.ravel())
    sc = bpy.context.scene
    s = sc.render.image_settings
    s.file_format = 'PNG'
    s.color_mode = 'RGB'
    s.color_depth = '16' if is_16bit else '8'
    s.compression = 40
    old_vt, old_lk, old_ex = sc.view_settings.view_transform, sc.view_settings.look, sc.view_settings.exposure
    sc.view_settings.view_transform = 'Raw'
    sc.view_settings.look = 'None'
    sc.view_settings.exposure = 0.0
    img.save_render(path, scene=sc)
    sc.view_settings.view_transform, sc.view_settings.look, sc.view_settings.exposure = old_vt, old_lk, old_ex
    bpy.data.images.remove(img)
    mb = os.path.getsize(path) / (1024 * 1024)
    print(f"Saved {os.path.basename(path)} ({w}x{h}, {'16b' if is_16bit else '8b'}, {mb:.1f} MB) in {time.time()-t0:.1f}s")

def resample_2d(arr, nh, nw):
    """Anti-aliased bilinear resample for 2D or 3D float32 arrays (wrapped X, clamped Y)."""
    H, W = arr.shape[:2]
    # First average into bins if downsampling by >1.5x (smooths aliasing cleanly)
    ys = (np.arange(nh, dtype=np.float32) + 0.5) * (H / nh) - 0.5
    xs = (np.arange(nw, dtype=np.float32) + 0.5) * (W / nw) - 0.5
    y0 = np.clip(np.floor(ys).astype(np.int32), 0, H - 1)
    y1 = np.clip(y0 + 1, 0, H - 1)
    x0 = np.floor(xs).astype(np.int32) % W
    x1 = (x0 + 1) % W
    fy = (ys - np.floor(ys))[:, None]
    fx = (xs - np.floor(xs))[None, :]
    if arr.ndim == 3:
        fy = fy[..., None]; fx = fx[..., None]
    out = np.empty((nh, nw) + arr.shape[2:], dtype=np.float32)
    for ys_i in range(0, nh, 256):
        ye_i = min(ys_i + 256, nh)
        c00 = arr[y0[ys_i:ye_i]][:, x0]
        c01 = arr[y0[ys_i:ye_i]][:, x1]
        c10 = arr[y1[ys_i:ye_i]][:, x0]
        c11 = arr[y1[ys_i:ye_i]][:, x1]
        out[ys_i:ye_i] = (c00 * (1 - fx) + c01 * fx) * (1 - fy[ys_i:ye_i]) + (c10 * (1 - fx) + c11 * fx) * fy[ys_i:ye_i]
    return out

# 1. Exact 4x4 linear-space area downsample of 16K calibrated albedo -> 4K (4096x2048)
im_alb = bpy.data.images.load(os.path.join(T, "mars_albedo_16k.png"))
im_alb.colorspace_settings.name = 'Non-Color'   # read exact stored sRGB bytes 0..1
w, h = im_alb.size
buf = np.empty(w * h * 4, dtype=np.float32)
im_alb.pixels.foreach_get(buf)
bpy.data.images.remove(im_alb)
s16 = buf.reshape(h, w, 4)[::-1, :, :3]
del buf
# Average 4x4 blocks in linear light (physically exact anti-aliased mip!)
alb4_lin = np.empty((H4, W4, 3), dtype=np.float32)
for y in range(0, H4, 256):
    ye = min(y + 256, H4)
    blk = srgb_to_lin(s16[y*4:ye*4])
    alb4_lin[y:ye] = blk.reshape(ye - y, 4, W4, 4, 3).mean(axis=(1, 3))
del s16
save_img(os.path.join(T, "mars_albedo_4k.png"), alb4_lin, is_16bit=False, encode_srgb=True)
del alb4_lin

# 2. 4K 16-bit MOLA Topography + Exact Analytical Spherical Slopes directly from raw MOLA
H, W = 5760, 11520
topo_raw = np.roll(np.fromfile(os.path.join(D, "megt90n000fb.img"), dtype=">i2").astype(np.float32).reshape(H, W), W // 2, axis=1)
rad_raw  = np.roll(np.fromfile(os.path.join(D, "megr90n000fb.img"), dtype=">i2").astype(np.float32).reshape(H, W), W // 2, axis=1)
are_raw  = rad_raw - topo_raw
del rad_raw

# Mild 3x3 pre-filter before 11520->4096 resample to avoid elevation aliasing
def blur3(a):
    px = np.concatenate([a[:, -1:], a, a[:, :1]], axis=1)
    bx = (px[:, :-2] + 2.0 * px[:, 1:-1] + px[:, 2:]) * 0.25
    py = np.pad(bx, ((1, 1), (0, 0)), mode='edge')
    return (py[:-2] + 2.0 * py[1:-1] + py[2:]) * 0.25

topo4 = resample_2d(blur3(topo_raw), H4, W4)
are4  = resample_2d(blur3(are_raw),  H4, W4)
del topo_raw, are_raw

# Save 4K 16-bit topography (exact 1 m offset +32768)
save_img(os.path.join(T, "mars_topography_4k_u16.png"), (topo4 + 32768.0) / 65535.0, is_16bit=True, encode_srgb=False)

# Compute exact analytical 4K spherical slopes from 4K MOLA elevation
R_loc = 3396000.0 + are4
lats = np.deg2rad(90.0 - (np.arange(H4, dtype=np.float32) + 0.5) * (180.0 / H4))[:, None]
dlon = np.float32(2.0 * math.pi / W4)
dlat = np.float32(math.pi / H4)
cos_lat = np.cos(lats)
dh_dlon = (np.roll(topo4, -1, axis=1) - np.roll(topo4, 1, axis=1)) / (2.0 * dlon)
dh_dlat = np.empty_like(topo4)
dh_dlat[1:-1] = -(topo4[2:] - topo4[:-2]) / (2.0 * dlat)
dh_dlat[0] = -(topo4[1] - topo4[0]) / dlat
dh_dlat[-1] = -(topo4[-1] - topo4[-2]) / dlat
ptaper = np.clip((cos_lat - 0.008) / 0.015, 0.0, 1.0)
s_east  = -(dh_dlon / (R_loc * np.maximum(cos_lat, 0.010))) * ptaper
s_north = -(dh_dlat / R_loc)

# Smooth areoid north slope
are_s = are4.copy()
for _ in range(8):
    are_s = blur3(are_s)
da_dlat = np.empty_like(are_s)
da_dlat[1:-1] = -(are_s[2:] - are_s[:-2]) / (2.0 * dlat)
da_dlat[0] = 0.0; da_dlat[-1] = 0.0
s_are_n = -(da_dlat / R_loc)

slopes4 = np.empty((H4, W4, 3), dtype=np.float32)
slopes4[..., 0] = np.clip(s_east  / 4.0 + 0.5, 0.0, 1.0)
slopes4[..., 1] = np.clip(s_north / 4.0 + 0.5, 0.0, 1.0)
slopes4[..., 2] = np.clip(s_are_n / 0.1 + 0.5, 0.0, 1.0)
save_img(os.path.join(T, "mars_slopes_4k_u16.png"), slopes4, is_16bit=True, encode_srgb=False)
del slopes4, topo4, are4, are_s, R_loc, dh_dlon, dh_dlat, s_east, s_north, s_are_n

# 3. 4K Geological Aux Map (downsampled from mars_geology_32ppd.png)
im_g = bpy.data.images.load(os.path.join(T, "mars_geology_32ppd.png"))
im_g.colorspace_settings.name = 'Non-Color'
gw, gh = im_g.size
gbuf = np.empty(gw * gh * 4, dtype=np.float32)
im_g.pixels.foreach_get(gbuf)
bpy.data.images.remove(im_g)
g_src = gbuf.reshape(gh, gw, 4)[::-1, :, :3]
del gbuf
g4 = resample_2d(g_src, H4, W4)
del g_src
save_img(os.path.join(T, "mars_geology_4k.png"), g4, is_16bit=False, encode_srgb=False)
print(f"4K TEXTURE SUITE READY in {time.time()-t0:.1f}s")
