"""Convert NASA PDS MGS-MOLA MEGDR (32 px/deg) into lossless 16-bit PNG textures.

Inputs (big-endian int16, 5760 x 11520, rows 90N->90S, cols 0E->360E):
  megt90n000fb.img : topography  = planetary radius - areoid radius   [m]
  megr90n000fb.img : radius      = planetary radius - 3,396,000       [m]

Outputs (equirectangular, left edge = 180W, i.e. centred on 0 deg longitude):
  mars_topography_32ppd_u16.png : value = topo_m   + 32768   (exact, 1 m steps)
  mars_areoid_4ppd_u16.png      : value = areoid_m + 32768   (areoid radius - 3,396,000 m)
"""
import os, sys, zlib, struct
import numpy as np

D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
T = os.path.join(os.path.dirname(D), "textures")
os.makedirs(T, exist_ok=True)

H, W = 5760, 11520

def load(name):
    a = np.fromfile(os.path.join(D, name), dtype=">i2").astype(np.int32)
    assert a.size == H * W, a.size
    a = a.reshape(H, W)
    return np.roll(a, W // 2, axis=1)   # 0E-left  ->  180W-left

def write_png16(path, arr):
    arr = np.ascontiguousarray(arr.astype(">u2"))
    h, w = arr.shape
    raw = np.empty((h, 1 + w * 2), dtype=np.uint8)
    raw[:, 0] = 0
    raw[:, 1:] = arr.view(np.uint8).reshape(h, w * 2)
    def chunk(t, data):
        c = struct.pack(">I", len(data)) + t + data
        return c + struct.pack(">I", zlib.crc32(t + data) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, 0, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw.tobytes(), 6))
    png += chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)

topo = load("megt90n000fb.img")
rad = load("megr90n000fb.img")
areoid = rad - topo                                   # areoid radius - 3396000 m
print("topography min/max [m]:", topo.min(), topo.max())
print("radius     min/max [m]:", rad.min() + 3396000, rad.max() + 3396000)
print("areoid     min/max [m]:", areoid.min() + 3396000, areoid.max() + 3396000)

write_png16(os.path.join(T, "mars_topography_32ppd_u16.png"), topo + 32768)

# Areoid is very smooth (gravity field, degree ~50-80): 4 px/deg is far more than enough.
f = 8
ar = areoid.reshape(H // f, f, W // f, f).mean(axis=(1, 3))
write_png16(os.path.join(T, "mars_areoid_4ppd_u16.png"), np.round(ar) + 32768)

# small 8-bit previews for verification
prev = topo[::8, ::8].astype(np.float32)
prev = (prev - prev.min()) / (prev.max() - prev.min())
write_png16(os.path.join(T, "_preview_topo.png"), prev * 65535)
print("done")
