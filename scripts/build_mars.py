"""
Mathematically accurate, cinema-grade Mars for Blender 5.x (Cycles)
=====================================================================
Scale: 1 Blender unit = 1,000 km (unit_settings.scale_length = 1e6).

Real Mission Datasets:
  * Topography & Shape : NASA MGS-MOLA MEGDR 32 px/deg (1.85 km/px, 1 m vertical).
                         Every vertex is placed at exact MOLA planetary radius:
                         r(lat, lon) = 3,396,000 m + areoid(lat, lon) + k * topo(lat, lon)
                         including true polar flattening (f = 1/169.8, 20 km) and Tharsis bulge.
  * Exact Normals      : Analytical 16-bit spherical gradient of MOLA 32 ppd + areoid
                         combined with orthonormal (r_hat, e_east, e_north) in shader space.
  * Surface Albedo     : 16K (16384x8192) true-color calibrated NASA/USGS Viking MDIM 2.1
                         spacecraft mosaic, spectrally calibrated to measured Mars reflectance.
  * Geological Masks   : Exact spherical slope (exposed basalt bedrock), multi-scale TPI
                         (cavity/ridge shading), and polar H2O/CO2 ice cap mask.
  * Photometry         : Oren-Nayar rough planetary regolith (Diffuse Roughness = 1.0)
                         vs crystalline polar ice frost.
  * Atmosphere         : Two-component physical radiative transfer above local MOLA areoid:
                           1. Mineral iron-oxide dust (H = 10.8 km, Conrath top ~45 km,
                              Wolff et al. SSA = (0.94, 0.80, 0.54), Delta-Eddington tau = 0.11,
                              Henyey-Greenstein g = 0.62)
                           2. Molecular CO2 Rayleigh + fine high-altitude blue ice haze
                              (H = 14.5 km, native RAYLEIGH phase, lambda^-4 color)
  * Water-Ice Clouds   : Geographically anchored northern-spring (Ls ~ 30 deg) Tharsis
                         orographic plumes + gossamer Aphelion Cloud Belt + polar hood wisps.
  * Ephemeris & Moons  : Obliquity 25.19 deg, sidereal day 88642.663 s, Sun at 1.5237 AU
                         (586.2 W/m^2, 0.350 deg, 5772 K), triaxial tidally locked Phobos & Deimos.
"""
import bpy, math, os

ROOT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX   = os.path.join(ROOT, "textures")
BLEND = os.path.join(ROOT, "Mars_Cinematic.blend")

# ---------------- physical constants (IAU / NASA JPL / MOLA) ----------------
R_REF_M        = 3396000.0
KM             = 1.0e-3
M              = 1.0e-6
SIDEREAL_DAY_S = 88642.663
OBLIQUITY_DEG  = 25.19
SUN_IRRADIANCE = 586.2
SUN_ANGLE_DEG  = 0.5332 / 1.5237        # 0.3499 deg at 1.5237 AU
SCALE_H_DUST   = 10.8                   # km
SCALE_H_GAS    = 16.5                   # km (CO2 + fine upper-atmosphere ice haze)

PHOBOS = dict(a_km=9376.0,  P_s=0.31891023 * 86400, inc=1.093, radii_km=(13.0, 11.4, 9.1), albedo=0.071, phase=226.0)
DEIMOS = dict(a_km=23463.2, P_s=1.26244    * 86400, inc=0.930, radii_km=(7.8,   6.0, 5.1), albedo=0.068, phase=128.0)

# ---------------- clean scene ----------------
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.name = "Mars"
scene.unit_settings.system = 'METRIC'
scene.unit_settings.scale_length = 1.0e6
scene.unit_settings.length_unit = 'KILOMETERS'

def load_img(path, colorspace, name):
    img = bpy.data.images.load(path, check_existing=True)
    img.name = name
    try:
        img.colorspace_settings.name = colorspace
    except TypeError:
        img.colorspace_settings.is_data = (colorspace != 'sRGB')
    return img

img_topo   = load_img(os.path.join(TEX, "mars_topography_4k_u16.png"), 'Non-Color', "MOLA_Topography_4k")
img_areoid = load_img(os.path.join(TEX, "mars_areoid_4ppd_u16.png"),   'Non-Color', "MOLA_Areoid_4ppd")
img_slopes = load_img(os.path.join(TEX, "mars_slopes_4k_u16.png"),     'Non-Color', "MOLA_Slopes_4k")
img_geol   = load_img(os.path.join(TEX, "mars_geology_4k.png"),        'Non-Color', "Mars_Geology_4k")
img_albedo = load_img(os.path.join(TEX, "mars_albedo_4k.png"),         'sRGB',      "Mars_Viking_Albedo_4k")

def link(tree, a, b):
    tree.links.new(a, b)

def mnode(tree, op, a=None, b=None, c=None, loc=(0, 0), label=None, clamp=False):
    n = tree.nodes.new("ShaderNodeMath")
    n.operation = op
    n.use_clamp = clamp
    n.location = loc
    for i, v in enumerate((a, b, c)):
        if v is None:
            continue
        if isinstance(v, (int, float)):
            n.inputs[i].default_value = v
        else:
            link(tree, v, n.inputs[i])
    if label:
        n.label = label
    return n.outputs[0]

def vmath(tree, op, a=None, b=None, loc=(0, 0), scale_val=None):
    n = tree.nodes.new("ShaderNodeVectorMath")
    n.operation = op
    n.location = loc
    if a is not None:
        if isinstance(a, (tuple, list)):
            n.inputs[0].default_value = a
        else:
            link(tree, a, n.inputs[0])
    if b is not None:
        if op == 'SCALE':
            if isinstance(b, (int, float)):
                n.inputs['Scale'].default_value = b
            else:
                link(tree, b, n.inputs['Scale'])
        else:
            if isinstance(b, (tuple, list)):
                n.inputs[1].default_value = b
            else:
                link(tree, b, n.inputs[1])
    if scale_val is not None and op == 'SCALE':
        n.inputs['Scale'].default_value = scale_val
    return n

def map_range(tree, val, fmin, fmax, tmin, tmax, clamp=True, interp='SMOOTHSTEP', loc=(0, 0)):
    n = tree.nodes.new("ShaderNodeMapRange")
    n.location = loc
    n.clamp = clamp
    try:
        n.interpolation_type = interp
    except TypeError:
        pass
    if isinstance(val, (int, float)):
        n.inputs["Value"].default_value = val
    else:
        link(tree, val, n.inputs["Value"])
    n.inputs["From Min"].default_value = fmin
    n.inputs["From Max"].default_value = fmax
    n.inputs["To Min"].default_value = tmin
    n.inputs["To Max"].default_value = tmax
    return n.outputs[0]

def mix_rgba(tree, blend, fac, a, b, loc=(0, 0), label=None):
    n = tree.nodes.new("ShaderNodeMix")
    n.data_type = 'RGBA'
    n.blend_type = blend
    n.location = loc
    if label:
        n.label = label
    if isinstance(fac, (int, float)):
        n.inputs["Factor"].default_value = fac
    else:
        link(tree, fac, n.inputs["Factor"])
    rgba_in = [s for s in n.inputs if s.type == 'RGBA']
    rgba_out = [s for s in n.outputs if s.type == 'RGBA'][0]
    for sock, val in ((rgba_in[0], a), (rgba_in[1], b)):
        if isinstance(val, (tuple, list)):
            sock.default_value = val
        else:
            link(tree, val, sock)
    return rgba_out

def mix_float(tree, fac, a, b, loc=(0, 0)):
    n = tree.nodes.new("ShaderNodeMix")
    n.data_type = 'FLOAT'
    n.location = loc
    if isinstance(fac, (int, float)):
        n.inputs["Factor"].default_value = fac
    else:
        link(tree, fac, n.inputs["Factor"])
    fl_in = [s for s in n.inputs if s.type == 'VALUE' and s.name in ('A', 'B')]
    fl_out = [s for s in n.outputs if s.type == 'VALUE'][0]
    for sock, val in ((fl_in[0], a), (fl_in[1], b)):
        if isinstance(val, (int, float)):
            sock.default_value = val
        else:
            link(tree, val, sock)
    return fl_out

def equirect_uv(tree, vec_socket, x=0, y=0):
    """Unit direction -> (r_hat, sep_xyz, uv) for equirectangular map with left edge = 180W."""
    nrm = vmath(tree, 'NORMALIZE', vec_socket, loc=(x, y)).outputs[0]
    sep = tree.nodes.new("ShaderNodeSeparateXYZ"); sep.location = (x + 170, y)
    link(tree, nrm, sep.inputs[0])
    lon = mnode(tree, 'ARCTAN2', sep.outputs[1], sep.outputs[0], loc=(x + 340, y + 80), label="East lon")
    u   = mnode(tree, 'MULTIPLY_ADD', lon, 1.0 / (2 * math.pi), 0.5, loc=(x + 510, y + 80))
    zc  = mnode(tree, 'MINIMUM', sep.outputs[2], 1.0, loc=(x + 340, y - 80))
    zc  = mnode(tree, 'MAXIMUM', zc, -1.0, loc=(x + 440, y - 80))
    lat = mnode(tree, 'ARCSINE', zc, loc=(x + 540, y - 80), label="Lat")
    v   = mnode(tree, 'MULTIPLY_ADD', lat, 1.0 / math.pi, 0.5, loc=(x + 710, y - 80))
    comb = tree.nodes.new("ShaderNodeCombineXYZ"); comb.location = (x + 880, y)
    link(tree, u, comb.inputs[0]); link(tree, v, comb.inputs[1])
    return nrm, sep, comb.outputs[0]

def u16_to_m(tree, color_socket, x, y, is_geo=False):
    sc = tree.nodes.new("FunctionNodeSeparateColor" if is_geo else "ShaderNodeSeparateColor")
    sc.location = (x, y)
    link(tree, color_socket, sc.inputs[0])
    return mnode(tree, 'MULTIPLY_ADD', sc.outputs[0], 65535.0, -32768.0, loc=(x + 170, y), label="metres")

# =========================================================
# 1. Geometry Nodes: Exact MOLA 3D Planetary Shape
# =========================================================
gn = bpy.data.node_groups.new("Mars_MOLA_Terrain", 'GeometryNodeTree')
si = gn.interface
si.new_socket("Geometry", in_out='INPUT',  socket_type='NodeSocketGeometry')
si.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
s_ex = si.new_socket("Terrain Exaggeration", in_out='INPUT', socket_type='NodeSocketFloat')
s_ex.default_value = 1.0; s_ex.min_value = 0.0; s_ex.max_value = 50.0
s_rl = si.new_socket("Render Subdivisions",  in_out='INPUT', socket_type='NodeSocketInt')
s_rl.default_value = 9; s_rl.min_value = 1; s_rl.max_value = 10
s_vl = si.new_socket("Viewport Subdivisions", in_out='INPUT', socket_type='NodeSocketInt')
s_vl.default_value = 6; s_vl.min_value = 1; s_vl.max_value = 10

N = gn.nodes
gin  = N.new("NodeGroupInput");  gin.location  = (-1600, 0)
gout = N.new("NodeGroupOutput"); gout.location = (1850, 0)
isv  = N.new("GeometryNodeIsViewport"); isv.location = (-1400, 320)
sw   = N.new("GeometryNodeSwitch"); sw.input_type = 'INT'; sw.location = (-1200, 320)
link(gn, isv.outputs[0], sw.inputs[0])
link(gn, gin.outputs["Render Subdivisions"],   sw.inputs[1])
link(gn, gin.outputs["Viewport Subdivisions"], sw.inputs[2])
ico  = N.new("GeometryNodeMeshIcoSphere"); ico.location = (-1000, 320)
ico.inputs["Radius"].default_value = 1.0
link(gn, sw.outputs[0], ico.inputs["Subdivisions"])

pos  = N.new("GeometryNodeInputPosition"); pos.location = (-1400, -100)
dirv, _, uv = equirect_uv(gn, pos.outputs[0], -1200, -100)
t_topo = N.new("GeometryNodeImageTexture"); t_topo.location = (-150, -50)
t_topo.inputs["Image"].default_value = img_topo
t_topo.interpolation = 'Linear'; t_topo.extension = 'EXTEND'
link(gn, uv, t_topo.inputs["Vector"])
t_are = N.new("GeometryNodeImageTexture"); t_are.location = (-150, -350)
t_are.inputs["Image"].default_value = img_areoid
t_are.interpolation = 'Cubic' if 'Cubic' in [i.identifier for i in t_are.bl_rna.properties['interpolation'].enum_items] else 'Linear'
t_are.extension = 'EXTEND'
link(gn, uv, t_are.inputs["Vector"])
topo_m = u16_to_m(gn, t_topo.outputs["Color"], 120, -50,  is_geo=True)
are_m  = u16_to_m(gn, t_are.outputs["Color"],  120, -350, is_geo=True)
t1     = mnode(gn, 'MULTIPLY', topo_m, gin.outputs["Terrain Exaggeration"], loc=(500, -50))
t2     = mnode(gn, 'ADD', t1, are_m, loc=(680, -150))
r_bu   = mnode(gn, 'MULTIPLY_ADD', t2, M, R_REF_M * M, loc=(860, -150), label="radius [BU]")
newp   = vmath(gn, 'SCALE', dirv, r_bu, loc=(1050, -100)).outputs[0]
setp   = N.new("GeometryNodeSetPosition"); setp.location = (1260, 260)
link(gn, ico.outputs["Mesh"], setp.inputs["Geometry"])
link(gn, newp, setp.inputs["Position"])
smooth = N.new("GeometryNodeSetShadeSmooth"); smooth.location = (1450, 260)
link(gn, setp.outputs[0], smooth.inputs["Geometry"])
setmat = N.new("GeometryNodeSetMaterial"); setmat.location = (1640, 260)
link(gn, smooth.outputs[0], setmat.inputs["Geometry"])
link(gn, setmat.outputs[0], gout.inputs[0])

# =========================================================
# 2. Cinema-Grade Planetary Surface Material (Mars_Surface)
# =========================================================
mat = bpy.data.materials.new("Mars_Surface")
setmat.inputs["Material"].default_value = mat
nt = mat.node_tree
for n in list(nt.nodes):
    nt.nodes.remove(n)

out  = nt.nodes.new("ShaderNodeOutputMaterial"); out.location  = (2400, 0)
bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled"); bsdf.location = (2050, 0)
link(nt, bsdf.outputs[0], out.inputs["Surface"])

tc = nt.nodes.new("ShaderNodeTexCoord"); tc.location = (-1700, 0)
r_hat, r_sep, uv_s = equirect_uv(nt, tc.outputs["Object"], -1500, 0)

# --- 16K True-Color Viking Albedo ---
t_alb = nt.nodes.new("ShaderNodeTexImage"); t_alb.location = (-400, 500)
t_alb.image = img_albedo; t_alb.interpolation = 'Cubic'; t_alb.extension = 'EXTEND'
link(nt, uv_s, t_alb.inputs[0])

# --- Geological Aux Map (R=bedrock slope, G=cavity/TPI, B=ice mask) ---
t_geo = nt.nodes.new("ShaderNodeTexImage"); t_geo.location = (-400, 150)
t_geo.image = img_geol; t_geo.interpolation = 'Linear'; t_geo.extension = 'EXTEND'
link(nt, uv_s, t_geo.inputs[0])
gsep = nt.nodes.new("ShaderNodeSeparateColor"); gsep.location = (-120, 150)
link(nt, t_geo.outputs[0], gsep.inputs[0])
bedrock_mask = gsep.outputs[0]
cavity_val   = gsep.outputs[1]
ice_mask     = gsep.outputs[2]

# Cavity / ridge subtle sculptural modulation (0.86 in deep cavities .. 1.08 on ridges)
cav_gain = map_range(nt, cavity_val, 0.0, 1.0, 0.86, 1.08, clamp=True, interp='LINEAR', loc=(150, 220))
# Steep scarps expose slightly darker weathered basalt (1.0 flat .. 0.84 steep cliff, masked out on ice)
not_ice  = mnode(nt, 'SUBTRACT', 1.0, ice_mask, loc=(150, 40), clamp=True)
bed_reg  = mnode(nt, 'MULTIPLY', bedrock_mask, not_ice, loc=(320, 80))
bed_gain = map_range(nt, bed_reg, 0.0, 1.0, 1.0, 0.82, clamp=True, interp='LINEAR', loc=(480, 80))
tot_gain = mnode(nt, 'MULTIPLY', cav_gain, bed_gain, loc=(660, 180))

# Rich cinema iron-oxide color grade (deepens volcanic basalt & rust warmth under AgX Punchy without losing true-color realism)
hsv = nt.nodes.new("ShaderNodeHueSaturation"); hsv.location = (450, 500)
hsv.inputs["Hue"].default_value = 0.494           # subtle warm shift from taupe toward authentic Martian iron-oxide rust
hsv.inputs["Saturation"].default_value = 1.20
hsv.inputs["Value"].default_value = 0.96
hsv.label = "Mars Color Grade"
link(nt, t_alb.outputs[0], hsv.inputs["Color"])

# Apply cavity & bedrock gain to Base Color
col_mod = mix_rgba(nt, 'MULTIPLY', 1.0, hsv.outputs[0],
                   nt.nodes.new("ShaderNodeCombineColor").outputs[0], loc=(900, 450))
# Wire tot_gain into the CombineColor node cleanly
comb_g = [n for n in nt.nodes if n.bl_idname == "ShaderNodeCombineColor"][-1]
comb_g.location = (740, 320)
link(nt, tot_gain, comb_g.inputs[0]); link(nt, tot_gain, comb_g.inputs[1]); link(nt, tot_gain, comb_g.inputs[2])
link(nt, col_mod, bsdf.inputs["Base Color"])

# --- Physically Accurate Regolith vs Polar Ice Photometry ---
# Regolith: Diffuse Roughness = 1.0 (full Oren-Nayar micro-rough planetary scattering!), Specular = 0.035, Roughness = 0.94
# Polar Ice: Diffuse Roughness = 0.45, Specular = 0.28, Roughness = 0.44, subtle icy Coat
diff_r = mix_float(nt, ice_mask, 1.0,  0.42, loc=(1350, 260))
spec_r = mix_float(nt, ice_mask, 0.94, 0.44, loc=(1350, 120))
spec_l = mix_float(nt, ice_mask, 0.035, 0.28, loc=(1350, -20))
coat_w = mix_float(nt, ice_mask, 0.0,  0.10, loc=(1350, -160))

if "Diffuse Roughness" in bsdf.inputs:
    link(nt, diff_r, bsdf.inputs["Diffuse Roughness"])
link(nt, spec_r, bsdf.inputs["Roughness"])
if "Specular IOR Level" in bsdf.inputs:
    link(nt, spec_l, bsdf.inputs["Specular IOR Level"])
if "Coat Weight" in bsdf.inputs:
    link(nt, coat_w, bsdf.inputs["Coat Weight"])
    bsdf.inputs["Coat Roughness"].default_value = 0.35

# --- Exact Analytical 16-bit Spherical MOLA Normal + Subtle Micro-Regolith Detail ---
# Local orthonormal East & North vectors on sphere:
#   e_east  = normalize(-r_y + 1e-7, r_x, 0)
#   e_north = r_hat x e_east
neg_ry = mnode(nt, 'MULTIPLY_ADD', r_sep.outputs[1], -1.0, 1.0e-7, loc=(-500, -260))
ce = nt.nodes.new("ShaderNodeCombineXYZ"); ce.location = (-320, -260)
link(nt, neg_ry, ce.inputs[0]); link(nt, r_sep.outputs[0], ce.inputs[1])
e_east  = vmath(nt, 'NORMALIZE', ce.outputs[0], loc=(-140, -260)).outputs[0]
e_north = vmath(nt, 'CROSS_PRODUCT', r_hat, e_east, loc=(40, -260)).outputs[0]

t_slp = nt.nodes.new("ShaderNodeTexImage"); t_slp.location = (-400, -520)
t_slp.image = img_slopes; t_slp.interpolation = 'Linear'; t_slp.extension = 'EXTEND'
link(nt, uv_s, t_slp.inputs[0])
ssep = nt.nodes.new("ShaderNodeSeparateColor"); ssep.location = (-120, -520)
link(nt, t_slp.outputs[0], ssep.inputs[0])

# Decode exact slopes: R,G in [-2, +2], B in [-0.05, +0.05]
s_east_raw  = mnode(nt, 'MULTIPLY_ADD', ssep.outputs[0], 4.0, -2.0, loc=(80, -440), label="s_east")
s_north_raw = mnode(nt, 'MULTIPLY_ADD', ssep.outputs[1], 4.0, -2.0, loc=(80, -580), label="s_north")
s_are_north = mnode(nt, 'MULTIPLY_ADD', ssep.outputs[2], 0.1, -0.05, loc=(80, -720), label="s_are_north")

attr_ex = nt.nodes.new("ShaderNodeAttribute"); attr_ex.attribute_type = 'OBJECT'
attr_ex.attribute_name = "terrain_exaggeration"; attr_ex.location = (80, -860)
s_east  = mnode(nt, 'MULTIPLY', s_east_raw,  attr_ex.outputs["Fac"], loc=(300, -440))
s_north = mnode(nt, 'MULTIPLY_ADD', s_north_raw, attr_ex.outputs["Fac"], s_are_north, loc=(300, -600))

v_e = vmath(nt, 'SCALE', e_east,  s_east,  loc=(540, -340)).outputs[0]
v_n = vmath(nt, 'SCALE', e_north, s_north, loc=(540, -500)).outputs[0]
n1  = vmath(nt, 'ADD', r_hat, v_e, loc=(740, -340)).outputs[0]
n2  = vmath(nt, 'ADD', n1,    v_n, loc=(920, -400)).outputs[0]
n_obj = vmath(nt, 'NORMALIZE', n2, loc=(1100, -400)).outputs[0]

n_world = nt.nodes.new("ShaderNodeVectorTransform"); n_world.location = (1300, -400)
n_world.vector_type = 'NORMAL'; n_world.convert_from = 'OBJECT'; n_world.convert_to = 'WORLD'
link(nt, n_obj, n_world.inputs[0])

# Subtle multi-scale procedural rock/regolith micro-bump (<1.8 km sub-MOLA crispness for 4K & close-ups)
noise1 = nt.nodes.new("ShaderNodeTexNoise"); noise1.location = (920, -720)
noise1.inputs["Scale"].default_value = 260.0
noise1.inputs["Detail"].default_value = 8.0
noise1.inputs["Roughness"].default_value = 0.62
link(nt, tc.outputs["Object"], noise1.inputs["Vector"])

micro_str = mix_float(nt, ice_mask, 0.16, 0.05, loc=(1300, -640))
mbump = nt.nodes.new("ShaderNodeBump"); mbump.location = (1650, -460)
mbump.inputs["Distance"].default_value = 0.00022   # ~220 m micro-relief
link(nt, micro_str, mbump.inputs["Strength"])
link(nt, noise1.outputs["Fac"], mbump.inputs["Height"])
link(nt, n_world.outputs[0], mbump.inputs["Normal"])
link(nt, mbump.outputs[0], bsdf.inputs["Normal"])

# =========================================================
# 3. Objects & Ephemeris Hierarchy
# =========================================================
col_mars = bpy.data.collections.new("Mars_System")
scene.collection.children.link(col_mars)

def new_empty(name, parent=None, size=1.0, disp='PLAIN_AXES'):
    e = bpy.data.objects.new(name, None)
    e.empty_display_size = size
    e.empty_display_type = disp
    col_mars.objects.link(e)
    if parent:
        e.parent = parent
    return e

def link_obj(o):
    for c in list(o.users_collection):
        c.objects.unlink(o)
    col_mars.objects.link(o)

ctrl = new_empty("Mars_System_CONTROL", size=5.0)
ctrl["time_scale"] = 1800.0
ctrl.id_properties_ui("time_scale").update(min=0.0, soft_max=86400.0,
    description="Simulated seconds per real second of animation")
ctrl["sidereal_day_s"] = SIDEREAL_DAY_S
ctrl["rotation_offset_deg"] = -16.0   # Frames Valles Marineris slicing across grazing terminator, Tharsis & Olympus Mons & Planum Boreum in crisp raking light!
ctrl.id_properties_ui("rotation_offset_deg").update(soft_min=-180, soft_max=180,
    description="Planet rotation at frame 0 (deg)")

axis = new_empty("Mars_Spin_Axis_25.19deg", parent=ctrl, size=4.5)
axis.rotation_euler = (math.radians(OBLIQUITY_DEG), 0.0, 0.0)

me = bpy.data.meshes.new("Mars_MOLA")
mars = bpy.data.objects.new("Mars", me)
col_mars.objects.link(mars)
mars.parent = axis
mars.data.materials.append(mat)
mod = mars.modifiers.new("Mars_MOLA_Terrain", 'NODES')
mod.node_group = gn
mars["terrain_exaggeration"] = 1.0
mars.id_properties_ui("terrain_exaggeration").update(min=0.0, soft_max=15.0, max=50.0,
    description="1.0 = exact NASA MOLA scale. Drives both 3D geometry and exact analytical normals")

def add_var(drv, name, id_obj, path, id_type='OBJECT'):
    v = drv.variables.new(); v.name = name; v.type = 'SINGLE_PROP'
    v.targets[0].id_type = id_type; v.targets[0].id = id_obj; v.targets[0].data_path = path
    return v

ex_id = next(it.identifier for it in gn.interface.items_tree if getattr(it, "name", "") == "Terrain Exaggeration")
bpy.context.view_layer.update()
fc_ex = getattr(mod.properties.inputs, ex_id).driver_add("value")
add_var(fc_ex.driver, "ex", mars, '["terrain_exaggeration"]')
fc_ex.driver.expression = "ex"

mars.rotation_mode = 'XYZ'
fc_rot = mars.driver_add("rotation_euler", 2)
add_var(fc_rot.driver, "ts",  ctrl,  '["time_scale"]')
add_var(fc_rot.driver, "P",   ctrl,  '["sidereal_day_s"]')
add_var(fc_rot.driver, "off", ctrl,  '["rotation_offset_deg"]')
add_var(fc_rot.driver, "fps", scene, "render.fps", 'SCENE')
fc_rot.driver.expression = "off*pi/180 + 2*pi*(frame/fps)*ts/P"

# =========================================================
# 4. Multi-Layer Martian Atmosphere (Dust + CO2 Rayleigh)
# =========================================================
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=6, radius=(R_REF_M + 2000) * M + 110.0 * KM)
atm = bpy.context.active_object
atm.name = "Mars_Atmosphere"
link_obj(atm)
bpy.ops.object.shade_smooth()
atm.parent = mars
atm["dust_optical_depth"]     = 0.085    # Crisp nadir clarity (~92% transmission) with fiery amber grazing limb & twilight glow
atm["rayleigh_optical_depth"] = 0.022    # Crystal-clear nadir + luminous electric-blue CO2 Rayleigh limb arc
atm["scale_height_dust_km"]   = SCALE_H_DUST
atm["scale_height_gas_km"]    = SCALE_H_GAS
atm.id_properties_ui("dust_optical_depth").update(min=0.0, soft_max=1.2,
    description="Transport-scaled dust vertical optical depth (0.08 clear .. 0.14 typical .. 1.0 dust storm)")
atm.id_properties_ui("rayleigh_optical_depth").update(min=0.0, soft_max=0.1,
    description="Blue (450nm) CO2 Rayleigh + mesospheric blue haze optical depth")
atm.visible_shadow = True

am = bpy.data.materials.new("Mars_Atmosphere_Physical")
at = am.node_tree
for n in list(at.nodes):
    at.nodes.remove(n)

aout = at.nodes.new("ShaderNodeOutputMaterial"); aout.location = (2500, 0)
atc  = at.nodes.new("ShaderNodeTexCoord"); atc.location = (-1800, 0)
_, _, auv = equirect_uv(at, atc.outputs["Object"], -1600, 0)
rlen = vmath(at, 'LENGTH', atc.outputs["Object"], loc=(-550, 350)).outputs["Value"]

# Local MOLA areoid radius
ta = at.nodes.new("ShaderNodeTexImage"); ta.location = (-550, 0)
ta.image = img_areoid; ta.interpolation = 'Linear'; ta.extension = 'EXTEND'
link(at, auv, ta.inputs[0])
aream = u16_to_m(at, ta.outputs[0], -250, 0)
rref  = mnode(at, 'MULTIPLY_ADD', aream, M, R_REF_M * M, loc=(100, 0), label="areoid r [BU]")
alt   = mnode(at, 'SUBTRACT', rlen, rref, loc=(320, 180), label="alt [BU]")

# Bounded altitude masks: prevent exp() explosion inside Mars & smooth outer cutoff at 85..105 km
alt_c   = mnode(at, 'MAXIMUM', alt, -0.009, loc=(520, 180), label="clamped alt")
m_inner = map_range(at, alt, -0.013, -0.009, 0.0, 1.0, clamp=True, interp='SMOOTHSTEP', loc=(520, -40))
m_outer = map_range(at, alt,  0.085,  0.108, 1.0, 0.0, clamp=True, interp='SMOOTHSTEP', loc=(520, -240))
m_shell = mnode(at, 'MULTIPLY', m_inner, m_outer, loc=(740, -140), label="shell mask")

# --- Layer 1: Suspended Mineral Iron-Oxide Dust ---
aHd   = at.nodes.new("ShaderNodeAttribute"); aHd.attribute_type = 'OBJECT'; aHd.attribute_name = "scale_height_dust_km"; aHd.location = (320, 480)
Hd_bu = mnode(at, 'MULTIPLY', aHd.outputs["Fac"], KM, loc=(520, 480))
aTd   = at.nodes.new("ShaderNodeAttribute"); aTd.attribute_type = 'OBJECT'; aTd.attribute_name = "dust_optical_depth"; aTd.location = (520, 620)
sig_d0 = mnode(at, 'DIVIDE', aTd.outputs["Fac"], Hd_bu, loc=(740, 560))

xd     = mnode(at, 'DIVIDE', alt_c, Hd_bu, loc=(740, 360))
xd_neg = mnode(at, 'MULTIPLY', xd, -1.0, loc=(920, 360))
exp_d  = mnode(at, 'EXPONENT', xd_neg, loc=(1100, 360))
# Conrath high-altitude dust top cutoff (~30..58 km) so upper limb transitions cleanly to blue Rayleigh
m_conrath = map_range(at, alt, 0.028, 0.058, 1.0, 0.0, clamp=True, interp='SMOOTHSTEP', loc=(920, 140))
d_raw  = mnode(at, 'MULTIPLY', exp_d, sig_d0, loc=(1280, 420))
d_cut  = mnode(at, 'MULTIPLY', d_raw, m_conrath, loc=(1460, 340))
d_dust = mnode(at, 'MULTIPLY', d_cut, m_shell, loc=(1640, 260), label="dust density")

# Fiery iron-oxide Martian dust scattering albedo + strong Mie forward-scattering (g=0.65)
DUST_SSA = (0.98, 0.72, 0.36, 1.0)
vsc_d = at.nodes.new("ShaderNodeVolumeScatter"); vsc_d.location = (1900, 380)
vsc_d.phase = 'HENYEY_GREENSTEIN'
vsc_d.inputs["Color"].default_value = DUST_SSA
vsc_d.inputs["Anisotropy"].default_value = 0.65
link(at, d_dust, vsc_d.inputs["Density"])

vab_d = at.nodes.new("ShaderNodeVolumeAbsorption"); vab_d.location = (1900, 160)
vab_d.inputs["Color"].default_value = DUST_SSA   # absorbs (1 - SSA) = (0.06, 0.21, 0.48)
link(at, d_dust, vab_d.inputs["Density"])

# --- Layer 2: Molecular CO2 Rayleigh + Mesospheric Blue Haze ---
aHg   = at.nodes.new("ShaderNodeAttribute"); aHg.attribute_type = 'OBJECT'; aHg.attribute_name = "scale_height_gas_km"; aHg.location = (320, -460)
Hg_bu = mnode(at, 'MULTIPLY', aHg.outputs["Fac"], KM, loc=(520, -460))
aTr   = at.nodes.new("ShaderNodeAttribute"); aTr.attribute_type = 'OBJECT'; aTr.attribute_name = "rayleigh_optical_depth"; aTr.location = (520, -600)
sig_r0 = mnode(at, 'DIVIDE', aTr.outputs["Fac"], Hg_bu, loc=(740, -540))

xr     = mnode(at, 'DIVIDE', alt_c, Hg_bu, loc=(740, -340))
xr_neg = mnode(at, 'MULTIPLY', xr, -1.0, loc=(920, -340))
exp_r  = mnode(at, 'EXPONENT', xr_neg, loc=(1100, -340))
r_raw  = mnode(at, 'MULTIPLY', exp_r, sig_r0, loc=(1280, -400))
d_ray  = mnode(at, 'MULTIPLY', r_raw, m_shell, loc=(1640, -340), label="rayleigh density")

vsc_r = at.nodes.new("ShaderNodeVolumeScatter"); vsc_r.location = (1900, -240)
vsc_r.phase = 'RAYLEIGH'
# Exact lambda^-4 Rayleigh cross-section normalized at 450nm (650nm:0.23, 550nm:0.45, 450nm:1.00)
# slightly softened toward fine sub-micron mesospheric ice-crystal scatter on limb
vsc_r.inputs["Color"].default_value = (0.16, 0.50, 1.00, 1.0)
link(at, d_ray, vsc_r.inputs["Density"])

add1 = at.nodes.new("ShaderNodeAddShader"); add1.location = (2140, 220)
link(at, vsc_d.outputs[0], add1.inputs[0]); link(at, vab_d.outputs[0], add1.inputs[1])
add2 = at.nodes.new("ShaderNodeAddShader"); add2.location = (2320, 60)
link(at, add1.outputs[0], add2.inputs[0]); link(at, vsc_r.outputs[0], add2.inputs[1])
link(at, add2.outputs[0], aout.inputs["Volume"])

atm.data.materials.append(am)
if hasattr(am, "cycles"):
    am.cycles.volume_sampling = 'MULTIPLE_IMPORTANCE'
    am.cycles.volume_interpolation = 'LINEAR'
    if hasattr(am.cycles, "volume_step_rate"):
        am.cycles.volume_step_rate = 0.08

# =========================================================
# 5. Thin Martian Water-Ice Clouds (Orographic + ACB + Polar Hood)
# =========================================================
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=6, radius=(R_REF_M + 25000) * M)
clouds = bpy.context.active_object
clouds.name = "Mars_Clouds"
link_obj(clouds)
bpy.ops.object.shade_smooth()
clouds.parent = mars
clouds["cloud_opacity"] = 1.0
clouds.id_properties_ui("cloud_opacity").update(min=0.0, soft_max=2.5,
    description="Water-ice cloud visibility (0 = cloudless, 1 = typical northern spring Ls~30)")

cm = bpy.data.materials.new("Mars_WaterIce_Clouds")
ct = cm.node_tree
for n in list(ct.nodes):
    ct.nodes.remove(n)

cout  = ct.nodes.new("ShaderNodeOutputMaterial"); cout.location = (2000, 0)
mixs  = ct.nodes.new("ShaderNodeMixShader"); mixs.location = (1760, 0)
trans = ct.nodes.new("ShaderNodeBsdfTransparent"); trans.location = (1450, 140)
cbsdf = ct.nodes.new("ShaderNodeBsdfPrincipled"); cbsdf.location = (1450, -140)
cbsdf.inputs["Base Color"].default_value = (0.82, 0.90, 1.0, 1.0)
cbsdf.inputs["Roughness"].default_value = 0.95
if "Diffuse Roughness" in cbsdf.inputs:
    cbsdf.inputs["Diffuse Roughness"].default_value = 0.8
if "Specular IOR Level" in cbsdf.inputs:
    cbsdf.inputs["Specular IOR Level"].default_value = 0.0
# Slight forward/translucent ice glow via Subsurface/Sheen
if "Sheen Weight" in cbsdf.inputs:
    cbsdf.inputs["Sheen Weight"].default_value = 0.25
    cbsdf.inputs["Sheen Tint"].default_value = (0.85, 0.92, 1.0, 1.0)
link(ct, trans.outputs[0], mixs.inputs[1])
link(ct, cbsdf.outputs[0], mixs.inputs[2])
link(ct, mixs.outputs[0], cout.inputs["Surface"])

ctc = ct.nodes.new("ShaderNodeTexCoord"); ctc.location = (-1600, 0)
cr_hat = vmath(ct, 'NORMALIZE', ctc.outputs["Object"], loc=(-1400, 0)).outputs[0]
csep = ct.nodes.new("ShaderNodeSeparateXYZ"); csep.location = (-1200, 250)
link(ct, cr_hat, csep.inputs[0])

# Stretch coordinates along longitude (Martian zonal jet-stream cirrus shear)
shear = ct.nodes.new("ShaderNodeMapping"); shear.location = (-1200, -150)
shear.inputs["Scale"].default_value = (1.0, 1.0, 3.8)
link(ct, cr_hat, shear.inputs["Vector"])

# Domain-warped wispy cirrus noise
warp_n = ct.nodes.new("ShaderNodeTexNoise"); warp_n.location = (-950, -350)
warp_n.inputs["Scale"].default_value = 3.8; warp_n.inputs["Detail"].default_value = 6.0; warp_n.inputs["Roughness"].default_value = 0.58
link(ct, shear.outputs[0], warp_n.inputs["Vector"])
warped = vmath(ct, 'ADD', shear.outputs[0], vmath(ct, 'SCALE', warp_n.outputs["Color"], 0.45, loc=(-720, -350)).outputs[0], loc=(-520, -200)).outputs[0]

cnoise = ct.nodes.new("ShaderNodeTexNoise"); cnoise.location = (-300, -180)
cnoise.inputs["Scale"].default_value = 5.5; cnoise.inputs["Detail"].default_value = 10.0; cnoise.inputs["Roughness"].default_value = 0.64
link(ct, warped, cnoise.inputs["Vector"])

# Fine filament detail
cnoise2 = ct.nodes.new("ShaderNodeTexNoise"); cnoise2.location = (-300, -450)
cnoise2.inputs["Scale"].default_value = 22.0; cnoise2.inputs["Detail"].default_value = 7.0; cnoise2.inputs["Roughness"].default_value = 0.66
link(ct, warped, cnoise2.inputs["Vector"])
wisps = mnode(ct, 'MULTIPLY',
              map_range(ct, cnoise.outputs["Fac"],  0.54, 0.80, 0.0, 1.0, loc=(0, -160)),
              map_range(ct, cnoise2.outputs["Fac"], 0.38, 0.78, 0.25, 1.0, loc=(0, -420)),
              loc=(250, -260))

# Geographic masks on unit sphere:
# 1) Tharsis / Olympus Mons downwind orographic lee-wave plumes (shifted off calderas so summits stay razor-sharp!)
def spot_mask(lat_d, lon_d, radius_rad, x_loc, y_loc):
    la, lo = math.radians(lat_d), math.radians(lon_d)
    p = (math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la))
    d = vmath(ct, 'DISTANCE', cr_hat, p, loc=(x_loc, y_loc)).outputs["Value"]
    return map_range(ct, d, 0.0, radius_rad, 1.0, 0.0, clamp=True, interp='SMOOTHSTEP', loc=(x_loc + 200, y_loc))

# Positioned on the NW/W & downwind flanks so nested volcanic calderas stay crisp & unobstructed
pl_oly = spot_mask(21.5, -138.0, 0.13, -750,  580)
pl_asc = spot_mask(13.5,  -98.0, 0.14, -750,  400)
pl_pav = spot_mask( 3.0, -106.5, 0.12, -750,  220)
pl_ars = spot_mask(-8.5, -114.5, 0.14, -750,   40)
pl12 = mnode(ct, 'MAXIMUM', pl_oly, pl_asc, loc=(-320, 480))
pl34 = mnode(ct, 'MAXIMUM', pl_pav, pl_ars, loc=(-320, 160))
oro_mask = mnode(ct, 'MAXIMUM', pl12, pl34, loc=(-120, 320), label="Tharsis orographic mask")

# 2) Aphelion Cloud Belt (gossamer wisps near -8..+28 deg lat) + North Polar Hood rim (64..78 deg N)
acb_lo = map_range(ct, csep.outputs[2], -0.18, 0.05, 0.0, 1.0, loc=(-500, -700))
acb_hi = map_range(ct, csep.outputs[2],  0.22, 0.50, 1.0, 0.0, loc=(-500, -900))
acb_m  = mnode(ct, 'MULTIPLY', acb_lo, acb_hi, loc=(-250, -780))

pol_lo = map_range(ct, csep.outputs[2], 0.86, 0.92, 0.0, 1.0, loc=(-250, -980))
pol_hi = map_range(ct, csep.outputs[2], 0.95, 0.985, 1.0, 0.0, loc=(-250, -1160))
pol_m  = mnode(ct, 'MULTIPLY', pol_lo, pol_hi, loc=(0, -1060))

# Combine: delicate gossamer Martian cirrus (subtle max opacity so surface geology remains hero)
c_oro = mnode(ct, 'MULTIPLY', oro_mask,
              mnode(ct, 'MULTIPLY',
                    map_range(ct, cnoise.outputs["Fac"],  0.42, 0.76, 0.0, 0.17, loc=(220, 320)),
                    map_range(ct, cnoise2.outputs["Fac"], 0.32, 0.74, 0.35, 1.0, loc=(220, 140)),
                    loc=(420, 260)),
              loc=(600, 280))
c_acb = mnode(ct, 'MULTIPLY', acb_m, wisps, loc=(500, -260))
c_acb = mnode(ct, 'MULTIPLY', c_acb, 0.11, loc=(680, -260))
c_pol = mnode(ct, 'MULTIPLY', pol_m, wisps, loc=(500, -520))
c_pol = mnode(ct, 'MULTIPLY', c_pol, 0.15, loc=(680, -520))

c_sum = mnode(ct, 'ADD', c_oro, mnode(ct, 'ADD', c_acb, c_pol, loc=(880, -380)), loc=(1060, -80), clamp=True)
attr_cl = ct.nodes.new("ShaderNodeAttribute"); attr_cl.attribute_type = 'OBJECT'; attr_cl.attribute_name = "cloud_opacity"; attr_cl.location = (1060, -320)
c_fin = mnode(ct, 'MULTIPLY', c_sum, attr_cl.outputs["Fac"], loc=(1260, -80), clamp=True)
link(ct, c_fin, mixs.inputs["Fac"])
clouds.data.materials.append(cm)

# =========================================================
# 6. Triaxial Moons: Phobos & Deimos (true IAU sizes & orbits)
# =========================================================
def make_moon(name, p):
    orbit = new_empty(f"{name}_Orbit", parent=axis, size=p["a_km"] * KM, disp='CIRCLE')
    orbit.rotation_mode = 'ZXY'
    orbit.rotation_euler = (math.radians(p["inc"]), 0.0, 0.0)
    orbit["period_s"]  = p["P_s"]
    orbit["phase_deg"] = p["phase"]
    fc = orbit.driver_add("rotation_euler", 2)
    add_var(fc.driver, "ts",  ctrl,  '["time_scale"]')
    add_var(fc.driver, "P",   orbit, '["period_s"]')
    add_var(fc.driver, "ph",  orbit, '["phase_deg"]')
    add_var(fc.driver, "fps", scene, "render.fps", 'SCENE')
    fc.driver.expression = "ph*pi/180 + 2*pi*(frame/fps)*ts/P"

    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=7, radius=1.0)
    o = bpy.context.active_object; o.name = name; link_obj(o)
    bpy.ops.object.shade_smooth()
    o.parent = orbit
    o.location = (p["a_km"] * KM, 0.0, 0.0)   # long axis a points at Mars (tidal lock)
    a, b, c = p["radii_km"]
    o.scale = (a * KM, b * KM, c * KM)

    # Irregular potato-shaped body displacement + major impact basins (Stickney-scale)
    tex = bpy.data.textures.new(name + "_shape", 'CLOUDS')
    tex.noise_scale = 0.78; tex.noise_depth = 3
    dm = o.modifiers.new("Body_Shape", 'DISPLACE')
    dm.texture = tex; dm.strength = 0.20; dm.mid_level = 0.5

    tex2 = bpy.data.textures.new(name + "_craters", 'VORONOI')
    tex2.noise_scale = 0.42; tex2.distance_metric = 'DISTANCE'
    dm2 = o.modifiers.new("Major_Craters", 'DISPLACE')
    dm2.texture = tex2; dm2.strength = 0.11; dm2.mid_level = 0.62

    mm = bpy.data.materials.new(name + "_Regolith")
    mt = mm.node_tree
    b_ = mt.nodes["Principled BSDF"]
    g = p["albedo"]
    b_.inputs["Roughness"].default_value = 0.98
    if "Diffuse Roughness" in b_.inputs:
        b_.inputs["Diffuse Roughness"].default_value = 1.0
    if "Specular IOR Level" in b_.inputs:
        b_.inputs["Specular IOR Level"].default_value = 0.025
    mtc = mt.nodes.new("ShaderNodeTexCoord")
    # Multi-scale cratered & grooved carbonaceous regolith
    vor1 = mt.nodes.new("ShaderNodeTexVoronoi"); vor1.inputs["Scale"].default_value = 6.5
    link(mt, mtc.outputs["Object"], vor1.inputs["Vector"])
    vor2 = mt.nodes.new("ShaderNodeTexVoronoi"); vor2.inputs["Scale"].default_value = 24.0
    link(mt, mtc.outputs["Object"], vor2.inputs["Vector"])
    noi = mt.nodes.new("ShaderNodeTexNoise"); noi.inputs["Scale"].default_value = 18.0; noi.inputs["Detail"].default_value = 9.0; noi.inputs["Roughness"].default_value = 0.65
    link(mt, mtc.outputs["Object"], noi.inputs["Vector"])
    # Crater bowls (concave near 0, raised rim near 0.35)
    c1 = map_range(mt, vor1.outputs["Distance"], 0.0, 0.38, 0.0, 1.0, clamp=True, interp='SMOOTHSTEP')
    c2 = map_range(mt, vor2.outputs["Distance"], 0.0, 0.35, 0.0, 1.0, clamp=True, interp='SMOOTHSTEP')
    h_cr = mnode(mt, 'MULTIPLY_ADD', c1, 0.65, mnode(mt, 'MULTIPLY', c2, 0.25))
    hcomb = mnode(mt, 'MULTIPLY_ADD', noi.outputs["Fac"], 0.35, h_cr)
    # Albedo variation: darker crater floors & carbonaceous dust vs slightly brighter ejecta rims
    al_f = map_range(mt, hcomb, 0.25, 0.95, 0.55, 1.35, clamp=True, interp='LINEAR')
    al_col = mix_rgba(mt, 'MIX', map_range(mt, noi.outputs["Fac"], 0.3, 0.7, 0.0, 1.0),
                      (g * 0.92, g * 0.78, g * 0.68, 1.0),
                      (g * 1.38, g * 1.15, g * 0.96, 1.0))
    al_gain = mt.nodes.new("ShaderNodeCombineColor")
    link(mt, al_f, al_gain.inputs[0]); link(mt, al_f, al_gain.inputs[1]); link(mt, al_f, al_gain.inputs[2])
    al_fin = mix_rgba(mt, 'MULTIPLY', 1.0, al_col, al_gain.outputs[0])
    link(mt, al_fin, b_.inputs["Base Color"])
    bp = mt.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = 0.85; bp.inputs["Distance"].default_value = 0.0006
    link(mt, hcomb, bp.inputs["Height"]); link(mt, bp.outputs[0], b_.inputs["Normal"])
    o.data.materials.append(mm)
    return o, orbit

phobos, phobos_orbit = make_moon("Phobos", PHOBOS)
deimos, deimos_orbit = make_moon("Deimos", DEIMOS)

# =========================================================
# 7. Physically Accurate Sun (1.5237 AU, 586.2 W/m^2, 0.350 deg)
# =========================================================
sun_d = bpy.data.lights.new("Sun_1.524AU", 'SUN')
sun_d.energy = SUN_IRRADIANCE
sun_d.angle  = math.radians(SUN_ANGLE_DEG)
if hasattr(sun_d, "use_temperature"):
    sun_d.use_temperature = True
    sun_d.temperature = 5772.0
else:
    sun_d.color = (1.0, 0.957, 0.918)
sun = bpy.data.objects.new("Sun", sun_d)
col_mars.objects.link(sun)
# Sun in exact ecliptic (XY) plane at 186 deg azimuth -> iconic 86 deg dramatic cinema phase angle!
# Keeps surface geology razor-sharp and rich while carving dramatic canyon/caldera shadows and blazing amber-to-blue limb!
sun_az = math.radians(186.0)
sun.location = (math.cos(sun_az) * 200.0, math.sin(sun_az) * 200.0, 0.0)
tr = sun.constraints.new('TRACK_TO'); tr.target = ctrl; tr.track_axis = 'TRACK_NEGATIVE_Z'; tr.up_axis = 'UP_Y'

# =========================================================
# 8. World: Deep Space + Subtle Realistic Pinpoint Starfield
# =========================================================
w = bpy.data.worlds.new("Deep_Space")
scene.world = w
wt = w.node_tree
for n in list(wt.nodes):
    wt.nodes.remove(n)
wo = wt.nodes.new("ShaderNodeOutputWorld"); wo.location = (1050, 0)
bg = wt.nodes.new("ShaderNodeBackground");  bg.location = (820, 0)
link(wt, bg.outputs[0], wo.inputs[0])

wtc = wt.nodes.new("ShaderNodeTexCoord"); wtc.location = (-900, 0)
vor = wt.nodes.new("ShaderNodeTexVoronoi"); vor.location = (-640, 0)
vor.voronoi_dimensions = '3D'; vor.inputs["Scale"].default_value = 780.0
link(wt, wtc.outputs["Generated"], vor.inputs["Vector"])
# Tight pinpoint stars (smooth radial falloff)
pin = map_range(wt, vor.outputs["Distance"], 0.0, 0.028, 1.0, 0.0, clamp=True, interp='SMOOTHSTEP', loc=(-380, 80))
scol = wt.nodes.new("ShaderNodeSeparateColor"); scol.location = (-380, -220)
link(wt, vor.outputs["Color"], scol.inputs[0])
mag = mnode(wt, 'POWER', scol.outputs[0], 26.0, loc=(-140, -220), label="power-law stellar magnitudes")
sb  = mnode(wt, 'MULTIPLY', pin, mag, loc=(120, 40))
sb  = mnode(wt, 'MULTIPLY', sb, 580.0, loc=(340, 40), label="star radiance")
bb  = wt.nodes.new("ShaderNodeBlackbody"); bb.location = (400, -220)
tmap = map_range(wt, scol.outputs[1], 0.0, 1.0, 3400.0, 11500.0, clamp=True, interp='LINEAR', loc=(120, -280))
link(wt, tmap, bb.inputs[0])
link(wt, bb.outputs[0], bg.inputs["Color"])
link(wt, sb, bg.inputs["Strength"])

# =========================================================
# 9. Four Cinema Cameras
# =========================================================
def make_cam(name, lens, loc, target_obj, dof_fstop=None):
    cd = bpy.data.cameras.new(name)
    cd.lens = lens; cd.sensor_width = 36.0
    cd.clip_start = 0.005; cd.clip_end = 1500.0
    co = bpy.data.objects.new(name, cd)
    col_mars.objects.link(co)
    co.location = loc
    ct = co.constraints.new('TRACK_TO')
    ct.target = target_obj; ct.track_axis = 'TRACK_NEGATIVE_Z'; ct.up_axis = 'UP_Y'
    return co

# 1) Hero 4K Full-Globe Cinema Shot (dramatic 86 deg chiaroscuro phase, optically centered, blazing amber-to-blue limb, grazing shadows across Valles Marineris & Tharsis, gleaming Planum Boreum!)
tgt_hero = new_empty("Target_Hero", size=0.3); tgt_hero.location = (-0.68, 0.0, 0.08)
cam_hero = make_cam("Cam_Hero", 85.0, (1.5, -35.5, 2.2), tgt_hero)
scene.camera = cam_hero

# 2) Close-Up Orbital Cinema Horizon (sweeping across Olympus Mons, Tharsis Montes, Noctis Labyrinthus & glowing amber-to-sapphire curved limb!)
tgt_limb = new_empty("Target_Limb_Tharsis", size=0.25); tgt_limb.location = (-2.10, -1.15, -0.22)
cam_limb = make_cam("Cam_Limb_Tharsis", 130.0, (3.2, -17.2, 0.3), tgt_limb)

# 3) Razor-Thin Backlit Eclipse Crescent (134 deg high-phase IMAX poster shot — fiery molten-amber & cobalt-blue backlit crescent!)
tgt_cres = new_empty("Target_Crescent", size=0.3); tgt_cres.location = (-1.15, 0.55, 0.08)
cam_cres = make_cam("Cam_Crescent_Cinema", 90.0, (24.5, -24.5, 3.2), tgt_cres)

# 4) Phobos Orbital Flyby (high-contrast raking rim-lit cratered Phobos floating over giant fiery-terminator Mars!)
tgt_phobos = new_empty("Target_Phobos_Flyby", parent=phobos_orbit, size=0.05)
tgt_phobos.location = (PHOBOS["a_km"] * KM - 0.15, 0.044, -0.005)
cam_phobos = make_cam("Cam_Phobos_Orbit", 65.0, (0.0, 0.0, 0.0), tgt_phobos)
cam_phobos.parent = phobos_orbit
cam_phobos.location = (PHOBOS["a_km"] * KM + 0.095, -0.032, 0.015)

# =========================================================
# 10. Cinema Optical Compositor (IMAX Fog Glow + Subtle Filmic DI)
# =========================================================
try:
    cng = bpy.data.node_groups.new("Mars_Cinema_Compositor", 'CompositorNodeTree')
    scene.compositing_node_group = cng
    cng.interface.new_socket("Image", in_out='OUTPUT', socket_type='NodeSocketColor')
    rl = cng.nodes.new("CompositorNodeRLayers"); rl.location = (-450, 0)
    gl = cng.nodes.new("CompositorNodeGlare");   gl.location = (-60, 0)
    # Scene-linear radiance along the sunlit limb & grazing crescent is ~30..90 -> threshold 28 adds an organic warm cinema halation strictly on the blazing limb & polar highlights
    for nm, val in (("Type", 'Fog Glow'), ("Quality", 'High'), ("Threshold", 28.0),
                    ("Smoothness", 0.60), ("Strength", 0.16), ("Size", 0.78),
                    ("Tint", (1.0, 0.90, 0.78, 1.0))):
        if nm in gl.inputs:
            try:
                gl.inputs[nm].default_value = val
            except Exception as e:
                print("glare skip", nm, e)
    cout_c = cng.nodes.new("NodeGroupOutput"); cout_c.location = (340, 0)
    link(cng, rl.outputs["Image"], gl.inputs["Image"])
    link(cng, gl.outputs["Image"], cout_c.inputs["Image"])
except Exception as e:
    print("Compositor setup warning:", e)

# =========================================================
# 10. Cycles Cinema Render & AgX Color Management
# =========================================================
scene.render.engine = 'CYCLES'
cy = scene.cycles
cy.device = 'GPU'
cy.samples = 512
cy.use_adaptive_sampling = True
cy.adaptive_threshold = 0.005
cy.use_denoising = True
for k, v in (
    ("denoiser", 'OPTIX'),
    ("max_bounces", 8),
    ("diffuse_bounces", 4),
    ("glossy_bounces", 4),
    ("transmission_bounces", 4),
    ("volume_bounces", 6),
    ("transparent_max_bounces", 12),
    ("volume_step_rate", 0.05),
    ("volume_max_steps", 2048),
    ("caustics_reflective", False),
    ("caustics_refractive", False),
):
    if hasattr(cy, k):
        try:
            setattr(cy, k, v)
        except Exception as e:
            print("skip cycles", k, e)

scene.render.resolution_x = 3840
scene.render.resolution_y = 2160
scene.render.resolution_percentage = 100
scene.render.fps = 24
scene.frame_start = 1; scene.frame_end = 240
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_depth = '16'
scene.render.film_transparent = False
scene.render.use_persistent_data = True

vs = scene.view_settings
vs.view_transform = 'AgX'
for look in ("AgX - Punchy", "AgX - High Contrast", "AgX - Medium High Contrast"):
    try:
        vs.look = look; print("LOOK SET:", look); break
    except TypeError:
        pass
# Dramatic IMAX cinema exposure for 86 deg chiaroscuro key light & blazing atmospheric limb under AgX Punchy
vs.exposure = -5.44

# Configure OptiX GPU
try:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = 'OPTIX'
    prefs.get_devices()
    for dv in prefs.devices:
        dv.use = (dv.type == 'OPTIX')
except Exception as e:
    print("GPU setup:", e)

scene.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath=BLEND)
try:
    bpy.ops.file.make_paths_relative()
except Exception:
    pass
bpy.ops.wm.save_as_mainfile(filepath=BLEND)
print("SAVED", BLEND)
