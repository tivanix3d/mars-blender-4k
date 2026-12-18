"""Usage: blender -b Mars_Cinematic.blend --python render.py -- <out.png> <percent> <samples> [camera] [exaggeration]"""
import bpy, sys
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out = argv[0] if argv else "//renders/mars.png"
pct = int(argv[1]) if len(argv) > 1 else 100
spp = int(argv[2]) if len(argv) > 2 else 512
sc = bpy.context.scene
if len(argv) > 3 and argv[3] != "-":
    sc.camera = bpy.data.objects[argv[3]]
if len(argv) > 4:
    bpy.data.objects["Mars"]["terrain_exaggeration"] = float(argv[4])
prefs = bpy.context.preferences.addons["cycles"].preferences
for t in ("OPTIX", "CUDA"):
    try:
        prefs.compute_device_type = t; prefs.get_devices()
        devs = [d for d in prefs.devices if d.type == t]
        if devs:
            for d in prefs.devices: d.use = d.type == t
            print("DEVICES", t, [d.name for d in devs]); break
    except Exception as e:
        print("dev err", t, e)
sc.cycles.device = 'GPU'
sc.render.resolution_percentage = pct
sc.cycles.samples = spp
sc.render.filepath = out
sc.frame_set(1)
bpy.ops.render.render(write_still=True)
print("RENDERED", out)
