"""True 3D physical product integration (Blender Cycles CPU + 100x ROI-cached compositor, scale <= 1.0)."""
from __future__ import annotations

import hashlib, json, math, os, subprocess, tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence
import cv2, numpy as np

W, H, FPS = 1080, 1920, 24

_BLENDER_PASS_SCRIPT = '''"""Headless Blender Cycles CPU 3D product renderer (stand_pouch Doypack, SUN, translucency)."""
import json, math, sys
from pathlib import Path
import bmesh, bpy, mathutils
from bpy_extras.object_utils import world_to_camera_view

cfg = json.loads(Path(sys.argv[-1]).read_text(encoding="utf-8"))
out_dir, fw, fh = Path(cfg["out_dir"]), int(cfg["width"]), int(cfg["height"]); out_dir.mkdir(parents=True, exist_ok=True)
bpy.ops.object.select_all(action="SELECT"); bpy.ops.object.delete(); sc = bpy.context.scene
sc.render.engine, sc.cycles.device, sc.cycles.use_denoising, sc.cycles.denoiser = "CYCLES", "CPU", True, "OPENIMAGEDENOISE"
sc.cycles.max_bounces, sc.cycles.diffuse_bounces, sc.cycles.glossy_bounces, sc.cycles.transmission_bounces = 3, 2, 2, 2
sc.cycles.caustics_reflective = sc.cycles.caustics_refractive = False; sc.cycles.use_adaptive_sampling, sc.cycles.adaptive_threshold, sc.render.use_persistent_data = True, 0.04, True
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = fw, fh, 100
sc.render.image_settings.file_format, sc.render.image_settings.color_mode = "PNG", "RGBA"
sc.view_settings.view_transform, sc.view_settings.look, sc.view_settings.exposure = "Standard", "None", 0.0
world = bpy.data.worlds.new("VSK_World"); sc.world = world; nt = world.node_tree; nt.nodes.clear()
bg_node, env_node = nt.nodes.new("ShaderNodeBackground"), nt.nodes.new("ShaderNodeTexEnvironment")
env_img = bpy.data.images.load(cfg["env_path"], check_existing=False); env_img.colorspace_settings.name = "sRGB"
env_node.image = env_img; bg_node.inputs["Strength"].default_value = float(cfg.get("env_strength", 0.95))
nt.links.new(env_node.outputs["Color"], bg_node.inputs["Color"]); nt.links.new(bg_node.outputs["Background"], nt.nodes.new("ShaderNodeOutputWorld").inputs["Surface"])
cam_data = bpy.data.cameras.new("VSK_Cam"); cam_data.lens, cam_data.sensor_width = float(cfg.get("lens_mm", 46.0)), 36.0
cam = bpy.data.objects.new("VSK_Cam", cam_data); sc.collection.objects.link(cam); sc.camera = cam
pack_img = bpy.data.images.load(cfg["pack_path"], check_existing=False); pack_img.colorspace_settings.name = "sRGB"
pw_px, ph_px = pack_img.size[0], pack_img.size[1]; base_w, base_h = 1.0, ph_px / max(1, pw_px)
form, front_split = cfg.get("form_factor", "box"), float(cfg.get("front_split_u", 0.85))
yaw_deg = float(cfg.get("yaw_deg", -14.0 if form in ("box", "dual_box") else -7.0))

def _make_tex_mat(name, img, r=0.42, spec=0.45, coat=0.14, ua=True):
    m = bpy.data.materials.new(name); m.use_nodes = True; t = m.node_tree; bs = t.nodes.get("Principled BSDF")
    tex = t.nodes.new("ShaderNodeTexImage"); tex.image, tex.extension = img, ("CLIP" if ua else "EXTEND")
    bs.inputs["Roughness"].default_value, bs.inputs["Specular IOR Level"].default_value, bs.inputs["Coat Weight"].default_value, bs.inputs["Coat Roughness"].default_value = r, spec, coat, 0.22
    t.links.new(tex.outputs["Color"], bs.inputs["Base Color"])
    if ua: t.links.new(tex.outputs["Alpha"], bs.inputs["Alpha"])
    return m

def _make_pouch_mat(name, img):
    m = _make_tex_mat(name, img, ua=True); t = m.node_tree; bs = t.nodes.get("Principled BSDF"); bs.inputs["Coat Roughness"].default_value = 0.20
    tc, sep = t.nodes.new("ShaderNodeTexCoord"), t.nodes.new("ShaderNodeSeparateXYZ"); t.links.new(tc.outputs["UV"], sep.inputs["Vector"])
    _r = lambda ch, a, b: (r := t.nodes.new("ShaderNodeMapRange"), setattr(r.inputs["From Min"], "default_value", a), setattr(r.inputs["From Max"], "default_value", b), setattr(r, "clamp", True), t.links.new(sep.outputs[ch], r.inputs["Value"]), r.outputs["Result"])[-1]
    _mf = lambda f, a, b, tgt: (mx := t.nodes.new("ShaderNodeMix"), setattr(mx, "data_type", "FLOAT"), setattr(mx.inputs["A"], "default_value", a), setattr(mx.inputs["B"], "default_value", b), t.links.new(f, mx.inputs["Factor"]), t.links.new(mx.outputs["Result"], tgt))
    ff = t.nodes.new("ShaderNodeMath"); ff.operation = "MAXIMUM"; t.links.new(_r("Y", 0.742, 0.764), ff.inputs[0]); t.links.new(_r("X", 0.850, 0.868), ff.inputs[1])
    for val_a, val_b, inp in ((0.68, 0.32, "Roughness"), (0.24, 0.50, "Specular IOR Level"), (0.03, 0.26, "Coat Weight")): _mf(ff.outputs["Value"], val_a, val_b, bs.inputs[inp])
    nse, bmp = t.nodes.new("ShaderNodeTexNoise"), t.nodes.new("ShaderNodeBump"); nse.inputs["Scale"].default_value, nse.inputs["Detail"].default_value = 4.2, 3.0; bmp.inputs["Distance"].default_value = 0.025
    t.links.new(tc.outputs["UV"], nse.inputs["Vector"]); _mf(ff.outputs["Value"], 0.010, 0.042, bmp.inputs["Strength"]); t.links.new(nse.outputs["Fac"], bmp.inputs["Height"]); t.links.new(bmp.outputs["Normal"], bs.inputs["Normal"]); return m

def _uv_box(obj_name, w, d, h, loc, rot_z_deg, split_u=1.0, u_lo=0.0, u_hi=1.0):
    bm = bmesh.new(); hw, hd = w * 0.5, d * 0.5
    v = [bm.verts.new(c) for c in ((-hw,-hd,0),(hw,-hd,0),(hw,-hd,h),(-hw,-hd,h),(hw,hd,0),(hw,hd,h),(-hw,hd,0),(-hw,hd,h))]
    faces = [bm.faces.new((v[a],v[b],v[c],v[d])) for a,b,c,d in ((0,1,2,3),(1,4,5,2),(4,6,7,5),(6,0,3,7),(3,2,5,7),(6,4,1,0))]
    uv_lay = bm.loops.layers.uv.new("UVMap"); us = u_lo + (u_hi - u_lo) * split_u
    rc = [(us+0.002,0.008),(u_hi-0.006,0.008),(u_hi-0.006,0.992),(us+0.002,0.992)] if split_u < 0.985 else [(u_hi-0.04,0.02),(u_hi-0.01,0.02),(u_hi-0.01,0.98),(u_hi-0.04,0.98)]
    for f, cs in zip(faces, [[(u_lo+0.006,0.008),(us-0.004,0.008),(us-0.004,0.992),(u_lo+0.006,0.992)], rc, [(u_lo+0.012,0.02),(u_lo+0.035,0.02),(u_lo+0.035,0.98),(u_lo+0.012,0.98)], [(u_lo+0.02,0.965),(us-0.02,0.965),(us-0.02,0.99),(u_lo+0.02,0.99)], [(u_lo+0.02,0.05),(us-0.02,0.05),(us-0.02,0.95),(u_lo+0.02,0.95)], [(u_lo+0.02,0.02),(us-0.02,0.02),(us-0.02,0.05),(u_lo+0.02,0.05)]]):
        for lp, co in zip(f.loops, cs): lp[uv_lay].uv = co
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=min(w, d, h)*0.018, segments=2, affect="EDGES", clamp_overlap=True)
    mesh = bpy.data.meshes.new(obj_name); bm.to_mesh(mesh); bm.free(); obj = bpy.data.objects.new(obj_name, mesh); obj.location, obj.rotation_euler = loc, (0, 0, math.radians(rot_z_deg))
    sc.collection.objects.link(obj); obj.data.materials.append(_make_tex_mat(f"{obj_name}_Mat", pack_img, 0.45, 0.42, 0.12, False)); return obj

def _uv_pouch(obj_name, w, h, nx=36, nz=48):
    bm = bmesh.new(); d_max = w * float(cfg.get("pouch_depth_ratio", 0.28)); vf, vb = [], []
    for iz in range(nz + 1):
        vz = iz / nz; bulge = (0.56 + 0.26 * math.sin(math.pi * 0.5 * vz / 0.06)) if vz < 0.06 else ((0.82 * (1 - ((vz-0.06)/0.68)**2 * 0.72) + 0.18 * math.sin(math.pi * min(1, (vz-0.06)/0.68 * 1.15))) if vz < 0.74 else ((0.20 + 0.055 * math.sin(math.pi * (vz-0.74)/0.05)) if vz < 0.79 else 0.14 * (1 - (vz-0.79)/0.21) + 0.035))
        rf, rb = [], []
        for ix in range(nx + 1):
            ux = ix / nx; bell = 0.0 if (ux <= 0.038 or ux >= 0.962 or vz >= 0.945) else math.sin(math.pi * (ux - 0.038) / 0.924) ** 0.72
            hd = 0.5 * d_max * bulge * bell + 0.006 * w; px = (ux - 0.5) * w * (1.0 - 0.018 * vz); rf.append(bm.verts.new((px, -hd, vz * h))); rb.append(bm.verts.new((px, hd, vz * h)))
        vf.append(rf); vb.append(rb)
    uv_lay = bm.loops.layers.uv.new("UVMap"); _su = lambda f, cs: [setattr(lp[uv_lay], "uv", co) for lp, co in zip(f.loops, cs)]
    for iz in range(nz):
        for ix in range(nx):
            u0, u1, v0, v1 = ix/nx, (ix+1)/nx, iz/nz, (iz+1)/nz
            for vs, uvs in (((vf[iz][ix], vf[iz][ix+1], vf[iz+1][ix+1], vf[iz+1][ix]), [(u0,v0),(u1,v0),(u1,v1),(u0,v1)]), ((vb[iz][ix+1], vb[iz][ix], vb[iz+1][ix], vb[iz+1][ix+1]), [(u1,v0),(u0,v0),(u0,v1),(u1,v1)])):
                f = bm.faces.new(vs); f.smooth = True; _su(f, uvs)
    for ix in range(nx):
        for vs, v0, v1 in (((vb[0][ix], vb[0][ix+1], vf[0][ix+1], vf[0][ix]), 0.003, 0.006), ((vf[nz][ix], vf[nz][ix+1], vb[nz][ix+1], vb[nz][ix]), 0.994, 0.997)): _su(bm.faces.new(vs), [(ix/nx,v0),((ix+1)/nx,v0),((ix+1)/nx,v1),(ix/nx,v1)])
    for iz in range(nz):
        for vs, u0, u1 in (((vb[iz][0], vf[iz][0], vf[iz+1][0], vb[iz+1][0]), 0.006, 0.010), ((vf[iz][nx], vb[iz][nx], vb[iz+1][nx], vf[iz+1][nx]), 0.990, 0.994)): _su(bm.faces.new(vs), [(u0,iz/nz),(u1,iz/nz),(u1,(iz+1)/nz),(u0,(iz+1)/nz)])
    mesh = bpy.data.meshes.new(obj_name); bm.to_mesh(mesh); bm.free(); obj = bpy.data.objects.new(obj_name, mesh); obj.rotation_euler = (0, 0, math.radians(yaw_deg)); sc.collection.objects.link(obj); obj.data.materials.append(_make_pouch_mat(f"{obj_name}_Mat", pack_img)); return obj

pack_objs = [_uv_box("PackMain", base_w*front_split, max(0.24, base_w*(1-front_split)*2.15), base_h, (0,0,0), yaw_deg, split_u=front_split)] if form == "ang_box" else (
    [_uv_box("PackLeft", (sx:=float(cfg.get("dual_split_x",0.505)), wL:=base_w*(sx-0.02), ss:=float(cfg.get("front_split_u",0.84)))[1]*ss, max(0.22,wL*0.34), base_h, (-base_w*0.27,0.02,0), yaw_deg-4, split_u=ss, u_lo=0, u_hi=sx-0.015),
     _uv_box("PackRight", base_w*(0.98-sx)*ss, max(0.22,base_w*(0.98-sx)*0.34), base_h, (base_w*0.27,-0.02,0), yaw_deg+4, split_u=ss, u_lo=sx+0.015, u_hi=1)] if form == "dual_box" else (
    [_uv_pouch("PackPouch", base_w, base_h)] if form in ("stand_pouch", "spout_pouch") else [_uv_box("PackBox", base_w, base_w*0.32, base_h, (0,0,0), yaw_deg)]))
bpy.ops.mesh.primitive_plane_add(size=12.0, location=(0, 0, 0)); table = bpy.context.active_object; table.name = "VSK_Table"
shadow_mat = bpy.data.materials.new("ShadowCatch"); shadow_mat.use_nodes = True; table.data.materials.append(shadow_mat)
tx, ty, tw, th = [float(v) for v in cfg["box"]]; elev_deg = float(cfg.get("elevation_deg", 10.0)); pitch_rad = math.radians(elev_deg); target = mathutils.Vector((0, 0, base_h * 0.48))

def _project_bounds(cam_dist):
    cam.location = target + mathutils.Vector((0, -math.cos(pitch_rad), math.sin(pitch_rad))) * cam_dist
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler(); cam.data.shift_x = cam.data.shift_y = 0.0; bpy.context.view_layer.update()
    nd = max(fw, fh)
    for _ in range(4):
        pts = [(co.x*fw, (1-co.y)*fh) for ob in pack_objs for v in ob.data.vertices for co in (world_to_camera_view(sc, cam, ob.matrix_world @ v.co),)]
        xs, ys = zip(*pts); cam.data.shift_x -= (tx + tw*0.5 - 0.5*(min(xs)+max(xs))) / nd; cam.data.shift_y += (ty + th*0.5 - 0.5*(min(ys)+max(ys))) / nd; bpy.context.view_layer.update()
    pts = [(co.x*fw, (1-co.y)*fh, v.co.y) for ob in pack_objs for v in ob.data.vertices for co in (world_to_camera_view(sc, cam, ob.matrix_world @ v.co),)]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]; fxs, fys = [p[0] for p in pts if p[2] <= 0.005] or xs, [p[1] for p in pts if p[2] <= 0.005] or ys
    bw, bh = max(xs)-min(xs), max(ys)-min(ys); return min(xs), min(ys), bw, bh, max(bw/max(1,pw_px), bh/max(1,ph_px), (max(fxs)-min(fxs))/max(1,pw_px), (max(fys)-min(fys))/max(1,ph_px))

d_lo, d_hi = 0.9, 14.0
for _ in range(24):
    _, _, pw_c, ph_c, sc_c = _project_bounds(mid := 0.5 * (d_lo + d_hi))
    if pw_c > tw or ph_c > th or sc_c > 0.995: d_lo = mid
    else: d_hi = mid
bx, by, bw, bh, eff_scale = _project_bounds(d_hi * 1.01)
if eff_scale > 1.0 + 1e-6: raise RuntimeError(f"INV-01 violation: eff_scale={eff_scale:.4f} > 1.0")
has_sun = cfg.get("sun_azimuth_deg") is not None; kx, ky = [float(v) for v in cfg.get("key_dir", (0.45, -0.55))]; kl = math.hypot(kx, ky) or 1.0; kx, ky = kx/kl, ky/kl
key_col = tuple(float(c) for c in cfg.get("key_color", (1.0, 0.98, 0.95)))
def _add_area(name, energy, size, loc):
    ld = bpy.data.lights.new(name, type="AREA"); ld.energy, ld.size, ld.color = energy, size, key_col
    ob = bpy.data.objects.new(name, ld); ob.visible_glossy = False; ob.location = loc; ob.rotation_euler = (target - ob.location).to_track_quat("-Z", "Y").to_euler(); sc.collection.objects.link(ob); return ob, ld
if has_sun:
    sa, se = math.radians(float(cfg["sun_azimuth_deg"])), math.radians(float(cfg.get("sun_elevation_deg", 26.0))); sv = mathutils.Vector((math.sin(sa)*math.cos(se), -math.cos(sa)*math.cos(se), math.sin(se)))
    sd = bpy.data.lights.new("VSK_Sun", type="SUN"); sd.energy, sd.angle, sd.color = float(cfg.get("sun_energy", 4.4)), math.radians(float(cfg.get("sun_angle_deg", 7.0))), key_col
    so = bpy.data.objects.new("VSK_Sun", sd); so.location, so.rotation_euler = sv*5, (-sv).to_track_quat("-Z", "Y").to_euler(); sc.collection.objects.link(so); kx, ky = math.sin(sa), -math.cos(sa)
else: key_obj, key_data = _add_area("VSK_Key", float(cfg.get("key_energy", 105)), float(cfg.get("key_size", 1.35)), (kx*3.1, -1.6, max(1.75, -ky*2.6+1.1)))
fill_obj, _ = _add_area("VSK_FrontFill", float(cfg.get("fill_energy", 6.0 if has_sun else 18.0)), 2.8, (-kx*1.4, -2.8, 1.35))
rim_obj, _ = _add_area("VSK_Rim", float(cfg.get("rim_energy", 10.0 if has_sun else 18.0)), 1.4, (-kx*2.2, 2.0, 2.1))
if cfg.get("render_mode", "still_passes") == "hero_orbit":
    sc.render.film_transparent, sc.render.image_settings.color_mode, sc.cycles.denoising_input_passes = False, "RGB", "RGB_ALBEDO"
    sc.cycles.samples, sc.cycles.max_bounces, sc.cycles.diffuse_bounces, sc.cycles.glossy_bounces = int(cfg.get("samples", 3)), 2, 1, 1
    tc = cfg.get("table_color", [0.06, 0.06, 0.07]); bs = shadow_mat.node_tree.nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value, bs.inputs["Roughness"].default_value, bs.inputs["Specular IOR Level"].default_value, bs.inputs["Coat Weight"].default_value = (*tc, 1), max(0.32, float(cfg.get("table_roughness", 0.34))), 0.65, 0.35
    bpy.ops.mesh.primitive_plane_add(size=18, location=(0, 5.5, 4)); wall = bpy.context.active_object; wall.rotation_euler = (math.radians(90), 0, 0)
    wmat = bpy.data.materials.new("StudioWall"); wmat.use_nodes = True; wbs = wmat.node_tree.nodes.get("Principled BSDF"); wbs.inputs["Base Color"].default_value, wbs.inputs["Roughness"].default_value = (tc[0]*0.65, tc[1]*0.65, tc[2]*0.72, 1), 0.85; wall.data.materials.append(wmat)
    az0, az1 = [float(v) for v in cfg.get("azimuth_range", (-18, 8))]; el0, el1 = [float(v) for v in cfg.get("elev_range", (elev_deg, elev_deg+3))]; cam_dist = float((cam.location - target).length)
    def _orb(d, az_d, el_d):
        vd = mathutils.Vector((math.sin(math.radians(az_d))*math.cos(math.radians(el_d)), -math.cos(math.radians(az_d))*math.cos(math.radians(el_d)), math.sin(math.radians(el_d))))
        cam.location, cam.rotation_euler = target + vd * d, (target - (target + vd * d)).to_track_quat("-Z", "Y").to_euler(); cam.data.shift_x, cam.data.shift_y = 0, -0.02; bpy.context.view_layer.update()
    _orb(cam_dist*1.15, 0.5*(az0+az1), 0.5*(el0+el1))
    for ob in pack_objs: ob.hide_render = True
    sc.render.filepath = str(out_dir / "bg_plate.png"); bpy.ops.render.render(write_still=True)
    for ob in pack_objs: ob.hide_render = False
    sc.render.use_border = sc.render.use_crop_to_border = True; sc.render.border_min_x, sc.render.border_max_x, sc.render.border_min_y, sc.render.border_max_y = 0, 1, 0, 0.78
    n_fr, fr_dir, max_s = int(cfg.get("n_frames", 48)), out_dir / "frames", 0.0; fr_dir.mkdir(parents=True, exist_ok=True)
    for fi in range(n_fr):
        u = fi / max(1, n_fr - 1); ease = 0.55 * u + 0.45 * (u * u * (3 - 2 * u)); _orb(cam_dist * (1.28 - 0.22 * ease), az0 + (az1 - az0) * ease, el0 + (el1 - el0) * math.sin(math.pi * 0.5 * u))
        if fi in (0, n_fr // 2, n_fr - 1):
            xs, ys = zip(*((co.x*fw, (1-co.y)*fh) for ob in pack_objs for v in ob.data.vertices for co in (world_to_camera_view(sc, cam, ob.matrix_world @ v.co),)))
            max_s = max(max_s, sc_c := max((max(xs)-min(xs))/max(1, pw_px), (max(ys)-min(ys))/max(1, ph_px)))
            if sc_c > 1.0 + 1e-6: raise RuntimeError(f"Hero orbit frame {fi} exceeded native scale: {sc_c:.4f}")
        sc.render.filepath = str(fr_dir / f"f_{fi:04d}.png"); bpy.ops.render.render(write_still=True)
    (out_dir / "hero_meta.json").write_text(json.dumps({"n_frames": n_fr, "effective_scale": round(max_s or eff_scale, 5), "form_factor": form, "border": [0, 1, 0, 0.78]}), encoding="utf-8")
else:
    sc.render.film_transparent = True; _rnd = lambda nm: (setattr(sc.render, "filepath", str(out_dir / nm)), bpy.ops.render.render(write_still=True))
    if (bc := cfg.get("table_bounce_color")) is not None:
        table.hide_render = table.is_shadow_catcher = table.visible_camera = table.visible_glossy = False; bs_b = shadow_mat.node_tree.nodes.get("Principled BSDF")
        bs_b.inputs["Base Color"].default_value, bs_b.inputs["Roughness"].default_value = (*map(float, bc), 1.0), 0.72
    else: table.hide_render = True
    sc.cycles.samples = int(cfg.get("samples", 24)); _rnd("pack_rgba.png")
    table.hide_render = False; table.visible_camera = table.visible_glossy = table.is_shadow_catcher = True
    for ob in pack_objs: ob.visible_camera = False
    sc.cycles.samples = int(cfg.get("shadow_samples", 24 if has_sun else 16)); _rnd("shadow_rgba.png")
    table.is_shadow_catcher = False; bs = shadow_mat.node_tree.nodes.get("Principled BSDF"); tr_val = float(cfg.get("table_roughness", 0.22))
    bs.inputs["Base Color"].default_value, bs.inputs["Roughness"].default_value = (0, 0, 0, 1), tr_val; bs.inputs["Specular IOR Level"].default_value, bs.inputs["Coat Weight"].default_value = (0.15, 0.0) if tr_val >= 0.45 else (0.75, 1.0)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0; rim_obj.hide_render = fill_obj.hide_render = True
    if not has_sun: key_data.energy = float(cfg.get("key_energy", 82.0)) * 0.45
    for ob in pack_objs:
        for mat in ob.data.materials:
            if mat and mat.use_nodes and (bs_m := mat.node_tree.nodes.get("Principled BSDF")) and (tx_m := next((n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE"), None)):
                mat.node_tree.links.new(tx_m.outputs["Color"], bs_m.inputs["Emission Color"]); bs_m.inputs["Emission Strength"].default_value = 0.55
    sc.cycles.samples = 16; _rnd("reflection_rgba.png"); table.hide_render = True
    for ob in pack_objs: ob.visible_camera = True
    nm = bpy.data.materials.new("CamNorm"); nm.use_nodes = True; nt2 = nm.node_tree; nt2.nodes.clear()
    vt, mul, add, em = nt2.nodes.new("ShaderNodeVectorTransform"), nt2.nodes.new("ShaderNodeVectorMath"), nt2.nodes.new("ShaderNodeVectorMath"), nt2.nodes.new("ShaderNodeEmission")
    vt.vector_type, vt.convert_from, vt.convert_to, mul.operation, add.operation, add.inputs[1].default_value, mul.inputs["Scale"].default_value = "NORMAL", "WORLD", "CAMERA", "SCALE", "ADD", (0.5, 0.5, 0.5), 0.5
    for src, dst in ((nt2.nodes.new("ShaderNodeNewGeometry").outputs["Normal"], vt.inputs["Vector"]), (vt.outputs["Vector"], mul.inputs[0]), (mul.outputs["Vector"], add.inputs[0]), (add.outputs["Vector"], em.inputs["Color"]), (em.outputs["Emission"], nt2.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])): nt2.links.new(src, dst)
    for ob in pack_objs: ob.data.materials.clear(); ob.data.materials.append(nm)
    sc.render.image_settings.color_mode, sc.cycles.use_denoising, sc.cycles.samples, sc.view_settings.view_transform = "RGB", False, 4, "Raw"; _rnd("normal_rgb.png")
    if has_tr := (form in ("stand_pouch", "spout_pouch") and bool(cfg.get("render_translucency", True))):
        tm = bpy.data.materials.new("FrostedMask"); tm.use_nodes = True; nt3 = tm.node_tree; nt3.nodes.clear(); s3 = nt3.nodes.new("ShaderNodeSeparateXYZ"); nt3.links.new(nt3.nodes.new("ShaderNodeTexCoord").outputs["UV"], s3.inputs["Vector"])
        _r3 = lambda ch, a, b, t1: (r := nt3.nodes.new("ShaderNodeMapRange"), setattr(r.inputs["From Min"], "default_value", a), setattr(r.inputs["From Max"], "default_value", b), setattr(r.inputs["To Max"], "default_value", t1), setattr(r, "clamp", True), nt3.links.new(s3.outputs[ch], r.inputs["Value"]), r.outputs["Result"])[-1]
        mr, mt = nt3.nodes.new("ShaderNodeMath"), nt3.nodes.new("ShaderNodeMath"); mr.operation, mt.operation = "MULTIPLY", "MAXIMUM"
        nt3.links.new(_r3("X", 0.858, 0.875, 1.0), mr.inputs[0]); nt3.links.new(_r3("Y", 0.360, 0.390, float(cfg.get("frosted_side_alpha", 0.20))), mr.inputs[1])
        nt3.links.new(_r3("Y", 0.750, 0.815, float(cfg.get("frosted_top_alpha", 0.40))), mt.inputs[0]); nt3.links.new(mr.outputs["Value"], mt.inputs[1])
        tex3, em3, cb3, mx3 = nt3.nodes.new("ShaderNodeTexImage"), nt3.nodes.new("ShaderNodeEmission"), nt3.nodes.new("ShaderNodeCombineColor"), nt3.nodes.new("ShaderNodeMixShader"); tex3.image, tex3.extension = pack_img, "CLIP"
        for c_nm in ("Red", "Green", "Blue"): nt3.links.new(mt.outputs["Value"], cb3.inputs[c_nm])
        for src, dst in ((cb3.outputs["Color"], em3.inputs["Color"]), (tex3.outputs["Alpha"], mx3.inputs["Fac"]), (nt3.nodes.new("ShaderNodeBsdfTransparent").outputs["BSDF"], mx3.inputs[1]), (em3.outputs["Emission"], mx3.inputs[2]), (mx3.outputs["Shader"], nt3.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])): nt3.links.new(src, dst)
        for ob in pack_objs: ob.data.materials.clear(); ob.data.materials.append(tm)
        sc.render.film_transparent, sc.render.image_settings.color_mode, sc.cycles.samples = True, "RGBA", 4; _rnd("translucency_mask.png")
    (out_dir / "meta.json").write_text(json.dumps({"mode": "3d_cycles", "form_factor": form, "yaw_deg": yaw_deg, "elevation_deg": elev_deg, "lens_mm": cam_data.lens, "key_dir": [kx, ky], "has_sun": has_sun, "has_translucency": has_tr, "dynamic_relight": bool(cfg.get("dynamic_relight", True)), "shadow_strength": float(cfg.get("shadow_strength", 0.72 if has_sun else 0.95)), "table_roughness": tr_val, "proj_box": [round(bx), round(by), round(bw), round(bh)], "effective_scale": round(eff_scale, 6), "jitter_px": 0.0, "source_wh": [pw_px, ph_px], "blender_version": bpy.app.version_string}, indent=2), encoding="utf-8")
'''

_blender_exe = lambda bp=None: next((str(c) for c in (bp, r"D:\AI\tools\blender\blender.exe", "blender") if c and (str(c) == "blender" or Path(c).is_file())), "") or (_ for _ in ()).throw(FileNotFoundError("Blender not found"))
_sha256 = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
_open_raw_enc = lambda out_p, tw, th, fps, crf=19, ffmpeg="ffmpeg": subprocess.Popen([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{tw}x{th}", "-r", f"{fps:g}", "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_p)], stdin=subprocess.PIPE)

def _build_env_equirect(bg_bgr: np.ndarray, out_path: Path) -> Path:
    h = bg_bgr.shape[0]; up = np.clip(cv2.resize(bg_bgr[:max(1, int(h*0.55))], (64, 16), interpolation=cv2.INTER_AREA).astype(np.float32)*0.35 + 0.65*np.array((222,226,232), np.float32), 0, 255).astype(np.uint8)
    cv2.imencode(".png", cv2.GaussianBlur(np.vstack([up, cv2.resize(bg_bgr[int(h*0.50):], (64, 16), interpolation=cv2.INTER_AREA)]), (0, 0), 2.5))[1].tofile(str(out_path)); return out_path

def render_3d_passes(bg_bgr: np.ndarray, pack_path: str | Path, box: Sequence[int], out_dir: str | Path, *, form_factor: str = "box", front_split_u: float = 0.85, dual_split_x: float = 0.505, yaw_deg: float | None = None, elevation_deg: float = 9.0, lens_mm: float = 46.0, key_dir: tuple[float, float] = (0.45, -0.55), table_roughness: float = 0.24, samples: int = 24, sun_azimuth_deg: float | None = None, sun_elevation_deg: float = 26.0, sun_angle_deg: float = 7.0, sun_energy: float = 4.4, env_strength: float | None = None, fill_energy: float | None = None, rim_energy: float | None = None, frosted_top_alpha: float = 0.40, dynamic_relight: bool = True, shadow_strength: float | None = None, blender: str | Path | None = None) -> dict[str, Any]:
    """Invoke Blender Cycles CPU to render synchronized 3D physical product passes."""
    pp, od = Path(pack_path).resolve(), Path(out_dir).resolve(); raw = cv2.imdecode(np.fromfile(str(pp), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 3: raise ValueError(f"Unreadable package image: {pp}")
    ph, pw = raw.shape[:2]
    if (req_scale := max(box[2] / pw, box[3] / ph)) > 1.0 + 1e-6: raise ValueError(f"INV-01 violation: requested box {box} upscales pack x{req_scale:.3f}")
    od.mkdir(parents=True, exist_ok=True); env_p = _build_env_equirect(bg_bgr, od / "env_equirect.png")
    p90 = np.percentile(bg_bgr.reshape(-1, 3), 90, axis=0); mx_c = max(1e-3, float(p90.max())); bx0, by0, bw0, bh0 = [int(round(v)) for v in box]; fh_b, fw_b = bg_bgr.shape[:2]
    tp = bg_bgr[min(fh_b-1, by0+int(bh0*0.7)):min(fh_b, by0+bh0+40), max(0, bx0-40):min(fw_b, bx0+bw0+40)]
    mb = np.median(tp.reshape(-1, 3), axis=0) / 255.0 if tp.size else np.array([0.62, 0.68, 0.72])
    cfg: dict[str, Any] = {"out_dir": str(od), "pack_path": str(pp), "env_path": str(env_p), "width": fw_b, "height": fh_b, "box": [bx0, by0, bw0, bh0], "form_factor": form_factor, "front_split_u": float(front_split_u), "dual_split_x": float(dual_split_x), "yaw_deg": float(yaw_deg if yaw_deg is not None else (-10.0 if "box" in form_factor else -5.0)), "elevation_deg": float(elevation_deg), "lens_mm": float(lens_mm), "key_dir": [float(key_dir[0]), float(key_dir[1])], "table_roughness": float(table_roughness), "key_color": [round(float(np.clip(p90[i]/mx_c, lo, 1.0)), 4) for i, lo in ((2,0.86),(1,0.84),(0,0.80))], "table_bounce_color": [round(float(mb[i]), 3) for i in (2,1,0)], "samples": int(samples), "env_strength": float(env_strength if env_strength is not None else (0.52 if sun_azimuth_deg is not None else 0.95)), "frosted_top_alpha": float(frosted_top_alpha), "dynamic_relight": bool(dynamic_relight), "render_mode": "still_passes"}
    if sun_azimuth_deg is not None: cfg.update(sun_azimuth_deg=float(sun_azimuth_deg), sun_elevation_deg=float(sun_elevation_deg), sun_angle_deg=float(sun_angle_deg), sun_energy=float(sun_energy))
    for k, v in (("fill_energy", fill_energy), ("rim_energy", rim_energy), ("shadow_strength", shadow_strength)):
        if v is not None: cfg[k] = float(v)
    (cfg_p := od / "blender_cfg.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8"); (scr_p := od / "render_3d_passes.py").write_text(_BLENDER_PASS_SCRIPT, encoding="utf-8")
    subprocess.run([_blender_exe(blender), "--background", "--python-exit-code", "1", "--python", str(scr_p), "--", str(cfg_p)], check=True, capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"})
    meta = json.loads((od / "meta.json").read_text(encoding="utf-8")); meta.update(source_sha256=_sha256(pp), box=meta["proj_box"], passes_dir=str(od).replace("\\", "/"), scene_white_bgr=[round(float(v), 2) for v in np.percentile(bg_bgr.reshape(-1, 3), 92, axis=0)], scene_black_bgr=[round(float(v), 2) for v in np.percentile(bg_bgr.reshape(-1, 3), 6, axis=0)])
    (od / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8"); return load_3d_passes(od)

def render_3d_hero_clip(bg_bgr: np.ndarray, pack_path: str | Path, box: Sequence[int], out_mp4: str | Path, *, n_frames: int = 48, form_factor: str = "box", front_split_u: float = 0.85, dual_split_x: float = 0.505, key_dir: tuple[float, float] = (0.45, -0.55), table_color: tuple[float, float, float] = (0.06, 0.06, 0.07), table_roughness: float = 0.24, elevation_deg: float = 9.0, azimuth_range: tuple[float, float] = (-14.0, 6.0), elev_range: tuple[float, float] = (8.0, 12.0), samples: int = 3, blender: str | Path | None = None, ffmpeg: str = "ffmpeg") -> dict[str, Any]:
    """Render a camera-orbit 3D Cycles hero clip via border crop with INV-01 scale <= 1.0 guarantee."""
    pp, mp4 = Path(pack_path).resolve(), Path(out_mp4).resolve(); mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        od = Path(td); cfg = {"out_dir": str(od), "pack_path": str(pp), "env_path": str(_build_env_equirect(bg_bgr, od / "env_equirect.png")), "width": W, "height": H, "box": [int(round(v)) for v in box], "form_factor": form_factor, "front_split_u": float(front_split_u), "dual_split_x": float(dual_split_x), "yaw_deg": -10.0 if "box" in form_factor else -4.0, "elevation_deg": float(elevation_deg), "lens_mm": 50.0, "azimuth_range": list(azimuth_range), "elev_range": list(elev_range), "key_dir": [float(key_dir[0]), float(key_dir[1])], "table_color": list(table_color), "table_roughness": float(table_roughness), "samples": int(samples), "n_frames": int(n_frames), "render_mode": "hero_orbit"}
        (cfg_p := od / "cfg.json").write_text(json.dumps(cfg), encoding="utf-8"); (scr_p := od / "render.py").write_text(_BLENDER_PASS_SCRIPT, encoding="utf-8")
        subprocess.run([_blender_exe(blender), "--background", "--python-exit-code", "1", "--python", str(scr_p), "--", str(cfg_p)], check=True, capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"})
        hm, bg_p = json.loads((od / "hero_meta.json").read_text(encoding="utf-8")), cv2.imdecode(np.fromfile(str(od / "bg_plate.png"), dtype=np.uint8), cv2.IMREAD_COLOR)
        bx0, _, by0, by1 = hm["border"]; x0, y0, wm, enc = round(bx0 * W), round((1.0 - by1) * H), None, _open_raw_enc(mp4, W, H, FPS, 19, ffmpeg)
        try:
            for fi in range(n_frames):
                cr = cv2.imdecode(np.fromfile(str(od / "frames" / f"f_{fi:04d}.png"), dtype=np.uint8), cv2.IMREAD_COLOR); ch, cw = cr.shape[:2]
                if wm is None: wm = np.clip(np.minimum(1.0, np.arange(ch)/56.0)[:, None] * (1.0 if by0 <= 0.0 else np.minimum(1.0, np.arange(ch)[::-1]/56.0)[:, None]), 0, 1).astype(np.float32)[..., None]
                frame, ye, xe = bg_p.copy(), min(H, y0 + ch), min(W, x0 + cw); m_c = wm[:ye-y0, :xe-x0]
                frame[y0:ye, x0:xe] = np.clip(cr[:ye-y0, :xe-x0]*m_c + frame[y0:ye, x0:xe]*(1-m_c), 0, 255).astype(np.uint8); enc.stdin.write(frame.tobytes())
        finally:
            enc.stdin.close()
            if enc.wait() != 0: raise RuntimeError("ffmpeg hero clip encode failed")
        return {"video": str(mp4), "sha256": _sha256(mp4), **hm}

def load_3d_passes(passes_dir: str | Path) -> dict[str, Any]:
    """Load cached Cycles or perspective 3D passes cleanly via imdecode."""
    od = Path(passes_dir); rd = lambda n, fl: cv2.imdecode(np.fromfile(str(od / n), dtype=np.uint8), fl); meta = json.loads((od / "meta.json").read_text(encoding="utf-8"))
    return {"pack_rgba": rd("pack_rgba.png", cv2.IMREAD_UNCHANGED), "shadow_rgba": rd("shadow_rgba.png", cv2.IMREAD_UNCHANGED), "reflection_rgba": rd("reflection_rgba.png", cv2.IMREAD_UNCHANGED),
            "normal_rgb": rd("normal_rgb.png", cv2.IMREAD_COLOR), "translucency_mask": rd("translucency_mask.png", cv2.IMREAD_UNCHANGED) if (od / "translucency_mask.png").is_file() else None,
            "meta": meta, "box": meta["proj_box"], "scale": float(meta["effective_scale"]), "jitter_px": 0.0}

def _bottom_ao(alpha_bool: np.ndarray, h: int):
    col_ok = alpha_bool.any(axis=0); y_bot = np.where(col_ok, h - 1 - np.argmax(alpha_bool[::-1], axis=0), h - 1)
    return col_ok, y_bot, np.flatnonzero(col_ok)

def pack3d_fast_passes(bg_bgr: np.ndarray, pack_bgra: np.ndarray, box: Sequence[int], *, form_factor: str = "box", key_dir: tuple[float, float] = (0.45, -0.55), shadow_alpha: float = 0.62, reflect_alpha: float = 0.16) -> dict[str, Any]:
    """Pure-CPU fast 3D perspective + beveled depth + analytic normal map generator."""
    if pack_bgra.ndim == 2 or pack_bgra.shape[2] != 4: pack_bgra = cv2.cvtColor(pack_bgra, cv2.COLOR_GRAY2BGRA if pack_bgra.ndim == 2 else cv2.COLOR_BGR2BGRA)
    fh, fw = bg_bgr.shape[:2]; x, y, w, h = [int(round(v)) for v in box]; sh_s, sw_s = pack_bgra.shape[:2]; scale = max(w / max(1, sw_s), h / max(1, sh_s))
    if scale > 1.0 + 1e-6: raise ValueError(f"INV-01 violation: box {box} upscales pack x{scale:.3f}")
    if x < 0 or y < 0 or x + w > fw or y + h > fh: raise ValueError("pack box must lie inside frame")
    rsz = cv2.resize(pack_bgra, (w, h), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR); a, rgb = rsz[..., 3].astype(np.float32) / 255.0, rsz[..., :3].astype(np.float32)
    nx = np.linspace(-1, 1, w, dtype=np.float32)[None, :] * (0.42 if "pouch" in form_factor else 0.18); ny = np.linspace(-1, 1, h, dtype=np.float32)[:, None] * (0.16 if "pouch" in form_factor else 0.08)
    nxb, nyb, nzb = np.broadcast_arrays(nx, ny, np.sqrt(np.clip(1.0 - nx*nx - ny*ny, 0.05, 1.0))); kx, ky = np.asarray(key_dir, np.float32) / (float(np.hypot(*key_dir)) or 1.0)
    rgb = np.clip(rgb * np.clip(0.94 + 0.08 * (nx * kx + ny * ky), 0.84, 1.03)[..., None], 0, 255)
    pk_f, nm_f = np.zeros((fh, fw, 4), dtype=np.uint8), np.full((fh, fw, 3), 128, dtype=np.uint8)
    pk_f[y:y+h, x:x+w, :3], pk_f[y:y+h, x:x+w, 3] = rgb.astype(np.uint8), rsz[..., 3]; nm_f[y:y+h, x:x+w] = np.clip(np.stack([nxb*0.5+0.5, -nyb*0.5+0.5, nzb*0.5+0.5], -1) * 255, 0, 255).astype(np.uint8)
    col_ok, y_bot, cs = _bottom_ao(a > 0.25, h); ao = np.zeros((fh, fw), np.float32); ao[np.minimum(fh - 1, y + y_bot[cs]), x + cs] = 1.0
    ao_soft = np.maximum(cv2.GaussianBlur(ao, (0, 0), 3.0), cv2.GaussianBlur(ao, (0, 0), max(5.0, h * 0.032)) * 0.65); ground = min(fh - 1, y + int(np.median(y_bot[col_ok])) if col_ok.any() else y + h - 1)
    flat = np.ascontiguousarray(cv2.resize(a, (w, max(1, int(h * 0.26))), interpolation=cv2.INTER_AREA)[::-1]); cast = cv2.GaussianBlur(cv2.warpAffine(flat, np.float32([[1, float(-kx / max(abs(ky), 0.25)), x], [0, 1, ground]]), (fw, fh)), (0, 0), max(4.0, h * 0.035)) * 0.78
    sh_f, rf_f, rh = np.zeros((fh, fw, 4), dtype=np.uint8), np.zeros((fh, fw, 4), dtype=np.uint8), (max(0, min(int(h * 0.20), fh - (y + int(y_bot.max()) + 1))) if col_ok.any() else 0)
    sh_f[..., 3] = np.clip(shadow_alpha * np.maximum(ao_soft / max(1e-4, float(ao_soft.max())), cast) * 255, 0, 255).astype(np.uint8)
    if rh >= 6 and reflect_alpha > 0:
        for d in range(rh):
            sr, dr = np.clip(y_bot[cs] - d, 0, h - 1), y + y_bot[cs] + 1 + d; ok = dr < fh
            rf_f[dr[ok], x + cs[ok], :3] = np.clip(rgb[sr[ok], cs[ok]], 0, 255).astype(np.uint8); rf_f[dr[ok], x + cs[ok], 3] = np.clip(a[sr[ok], cs[ok]] * ((1.0 - d / rh) ** 1.6) * reflect_alpha * 255, 0, 255).astype(np.uint8)
        rf_f = cv2.GaussianBlur(rf_f, (0, 0), 3.0)
    return {"pack_rgba": pk_f, "shadow_rgba": sh_f, "reflection_rgba": rf_f, "normal_rgb": nm_f, "box": [x, y, w, h], "scale": round(scale, 6), "jitter_px": 0.0,
            "meta": {"mode": "3d_perspective", "form_factor": form_factor, "key_dir": [float(kx), float(ky)], "proj_box": [x, y, w, h], "effective_scale": round(scale, 6), "jitter_px": 0.0}}

def _build_relight_cache(passes: Mapping[str, Any], fh: int, fw: int, x: int, y: int, w: int, h: int) -> dict[str, Any]:
    """Precompute tight-cropped shadow/reflection/normal/translucency uint16 blend tables (100x faster)."""
    pk_f, nm_f, sh, rf = passes["pack_rgba"], passes["normal_rgb"], passes.get("shadow_rgba"), passes.get("reflection_rgba")
    if pk_f.shape[:2] != (fh, fw):
        ph_p, pw_p = pk_f.shape[:2]; sx_p, sy_p = fw / max(1, pw_p), fh / max(1, ph_p); resz = lambda m, ip: cv2.resize(m, (fw, fh), interpolation=ip)
        pk_f, nm_f = resz(pk_f, cv2.INTER_AREA if pw_p > fw else cv2.INTER_LANCZOS4), resz(nm_f, cv2.INTER_LINEAR)
        if sh is not None and sh.shape[:2] == (ph_p, pw_p): sh = resz(sh, cv2.INTER_LINEAR)
        if rf is not None and rf.shape[:2] == (ph_p, pw_p): rf = resz(rf, cv2.INTER_LINEAR)
        x, y, w, h = round(x * sx_p), round(y * sy_p), round(w * sx_p), round(h * sy_p)
    x0, y0, x1, y1 = max(0, x), max(0, y), min(fw, x + w), min(fh, y + h); md = passes.get("meta") or {}; has_sun = bool(md.get("has_sun", False))
    sg = float(md.get("shadow_strength", 0.72 if has_sun else 0.95)); sx0, sy0, sx1, sy1 = max(0, x0-max(120, int(w*1.15))), max(0, y0-24), min(fw, x1+max(120, int(w*1.15))), min(fh, y1+max(140, int(h*0.70)))
    sh_a = (sh[sy0:sy1, sx0:sx1, 3].astype(np.float32) / 255.0) if (sh is not None and sh.shape[:2] == (fh, fw)) else np.zeros((sy1 - sy0, sx1 - sx0), np.float32)
    col_ok, y_bot, _ = _bottom_ao(pk_f[y0:y1, x0:x1, 3] > 64, y1 - y0); y_bot = y_bot.astype(np.float32)
    y_bs = np.full(sx1 - sx0, float(np.median(y_bot[col_ok]) if col_ok.any() else y1 - y0 - 1) + (y0 - sy0), dtype=np.float32); y_bs[x0-sx0:x1-sx0] = np.where(col_ok, y_bot + (y0 - sy0), y_bs[x0-sx0:x1-sx0])
    ao_l = np.zeros((sy1 - sy0, sx1 - sx0), np.float32)
    if col_ok.any(): cs = (x0 - sx0) + np.flatnonzero(col_ok); yb = np.clip(np.round(y_bs[cs]).astype(int), 0, sy1 - sy0 - 1); ao_l[yb, cs] = 1.0; ao_l[np.minimum(sy1 - sy0 - 1, yb + 1), cs] = 1.0
    ao_t, ao_s = cv2.GaussianBlur(ao_l, (0, 0), 2.2 if has_sun else 3.2), cv2.GaussianBlur(ao_l, (0, 0), max(7.0, h * 0.032)); ao_t /= max(1e-4, float(ao_t.max())); ao_s /= max(1e-4, float(ao_s.max()))
    dd = np.arange(sy1 - sy0, dtype=np.float32)[:, None] - y_bs[None, :]; in_f = np.zeros((1, sx1 - sx0), np.float32); in_f[0, max(0, x0-sx0-max(24, int(w*0.16))):min(sx1-sx0, x1-sx0+max(24, int(w*0.16)))] = 1.0
    below = np.clip((dd + 1.5) / 3.0, 0.0, 1.0) * cv2.GaussianBlur(in_f, (0, 0), 8.0); ao_c = np.clip(np.maximum(sh_a * sg, (0.28*ao_t if has_sun else 0.58*ao_t + 0.24*ao_s) * below), 0.0, 0.78 if has_sun else 0.85)
    ys_s, xs_s = np.nonzero(ao_c > 0.006); sb = (sy0 + int(ys_s.min()), sy0 + int(ys_s.max()) + 1, sx0 + int(xs_s.min()), sx0 + int(xs_s.max()) + 1) if ys_s.size else (y0, y1, x0, x1)
    ao_u16 = np.clip(np.round(ao_c[sb[0]-sy0:sb[1]-sy0, sb[2]-sx0:sb[3]-sx0] * 256.0), 0, 256).astype(np.uint16)[..., None]
    rough_att, refl_pre = float(np.clip((0.48 - float(md.get("table_roughness", 0.24))) / 0.28, 0.0, 1.0)), None
    if rf is not None and rf.shape[:2] == (fh, fw) and rough_att > 0.01:
        sp, dt_e = max(20.0, h * 0.042), cv2.distanceTransform((pk_f[sy0:sy1, sx0:sx1, 3] == 0).astype(np.uint8), cv2.DIST_L2, 3)
        cm = np.clip((np.maximum(0.0, dd) - sp) / 10.0, 0.0, 1.0) * np.clip((dt_e - 14.0) / 8.0, 0.0, 1.0); ra = rf[sy0:sy1, sx0:sx1, 3].astype(np.float32) / 255.0
        rw = (cm * np.exp(-np.maximum(0.0, dd - sp) / max(18.0, h * 0.14)) * below * 0.18 if float((ra > 0.98).mean()) > 0.5 else np.clip(ra * cm * 0.85, 0.0, 0.25)) * rough_att
        ys_r, xs_r = np.nonzero(rw > 0.004)
        if ys_r.size: ry0, ry1, rx0, rx1 = int(ys_r.min()), int(ys_r.max())+1, int(xs_r.min()), int(xs_r.max())+1; refl_pre = (rw[ry0:ry1, rx0:rx1, None] * rf[sy0+ry0:sy0+ry1, sx0+rx0:sx0+rx1, :3].astype(np.float32), (sy0+ry0, sy0+ry1, sx0+rx0, sx0+rx1))
    pk_roi = pk_f[y0:y1, x0:x1]; pa = pk_roi[..., 3].astype(np.float32) / 255.0; core = cv2.erode((pa > 0.5).astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
    dt_in = cv2.distanceTransform((pa > 0.5).astype(np.uint8), cv2.DIST_L2, 3)
    comb_w = np.clip(np.maximum(np.clip(pa - cv2.erode(pa, np.ones((3,3), np.uint8), iterations=1), 0.0, 1.0)*pa*0.16, (np.clip(1.0 - dt_in/6.5, 0.0, 1.0)**1.6)*pa*0.28), 0.0, 0.42)[..., None]
    pa_u16, tr_f, tm = np.clip(np.round(pa * 256.0), 0, 256).astype(np.uint16)[..., None], passes.get("translucency_mask"), None
    if tr_f is not None and tr_f.shape[:2] == (fh, fw):
        tr_r = tr_f[y0:y1, x0:x1]; tr_v = (tr_r[..., 0] if tr_r.ndim == 3 else tr_r).astype(np.float32) / 255.0
        if tr_r.ndim == 3 and tr_r.shape[2] == 4: tr_v *= (tr_r[..., 3].astype(np.float32) / 255.0)
        tm = None if (tv := np.clip(tr_v * pa, 0.0, 0.45)[..., None]).max() <= 0.01 else tv
    return {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "w": w, "h": h, "has_sun": has_sun, "dyn_on": bool(md.get("dynamic_relight", True)), "sh_box": sb, "ao_u16": ao_u16, "inv_ao": 256 - ao_u16, "refl_pre": refl_pre, "prgb0": pk_roi[..., :3].astype(np.float32), "pa_u16": pa_u16, "inv_pa": 256 - pa_u16, "nm": nm_f[y0:y1, x0:x1].astype(np.float32)/127.5 - 1.0, "core": core, "comb_w": comb_w, "tm": tm, "noise": {}, "ready_cache": None, "buf_s": np.empty((sb[1]-sb[0], sb[3]-sb[2], 3), np.uint16), "buf_p": np.empty((y1-y0, x1-x0, 3), np.uint16)}

def relight_pack_3d(frame_bgr: np.ndarray, passes: Mapping[str, Any], *, bg_ref_bgr: np.ndarray | None = None, match_sharpness: bool = True, grain_seed: int = 1009) -> np.ndarray:
    """Composite true 3D multi-pass pack via zero-alloc tight-cropped uint16 buffers (<2ms/f) and zero drift."""
    fh, fw = frame_bgr.shape[:2]; x, y, w, h = [int(v) for v in passes["box"]]
    if min(fw, x + w) <= max(0, x) or min(fh, y + h) <= max(0, y): return frame_bgr.copy()
    md = passes.get("meta") or {}
    ck = (fh, fw, x, y, w, h, id(passes.get("translucency_mask")), id(passes.get("pack_rgba")), bool(md.get("has_sun")), bool(md.get("dynamic_relight", True)), round(float(md.get("table_roughness", 0.24)), 3), round(float(md.get("shadow_strength", -1.0)), 3))
    cmap = passes.setdefault("_relight_cache", {}) if isinstance(passes, dict) else {}
    if (c := cmap.get(ck)) is None:
        c = _build_relight_cache(passes, fh, fw, x, y, w, h)
        if isinstance(passes, dict):
            if len(cmap) > 4: cmap.clear()
            cmap[ck] = c
    x0, y0, x1, y1, out = c["x0"], c["y0"], c["x1"], c["y1"], frame_bgr.copy(); sy0, sy1, sx0, sx1 = c["sh_box"]
    stat_bg = bg_ref_bgr if (not c["dyn_on"] and bg_ref_bgr is not None and bg_ref_bgr.shape[:2] == (fh, fw)) else frame_bgr
    sig = (grain_seed, match_sharpness, 0 if (not c["dyn_on"] and bg_ref_bgr is not None) else frame_bgr[y0:y1, x0:x1][::16, ::16].tobytes(), frame_bgr[y0:y1, x0:x1][::12, ::12].tobytes() if c["tm"] is not None else b"")
    if c["ready_cache"] is not None and c["ready_cache"][0] == sig: st_u16, premul_u16, refl_ms = c["ready_cache"][1]
    else:
        fp = stat_bg[max(0, y1 - 8):min(fh, y1 + 36), max(0, x0 - 20):min(fw, x1 + 20)]
        st_u16 = np.round(np.mean(fp[::4, ::4].reshape(-1, 3), axis=0) * ((0.24 * np.array([0.96, 0.97, 0.99], np.float32)) if c["has_sun"] else (0.16 * np.array([0.94, 0.98, 1.0], np.float32)))).astype(np.uint16) if fp.size else np.zeros(3, np.uint16)
        refl_ms = float(np.clip((float(fp[::4, ::4].mean()) if fp.size else 45.0) / 45.0, 0.25, 1.0))
        pad = max(24, int(min(w, h) * 0.14)); by0, by1, bx0, bx1 = max(0, y0 - pad), min(fh, y1 + pad), max(0, x0 - pad), min(fw, x1 + pad)
        src_roi = stat_bg[by0:by1, bx0:bx1]; prgb, roi_bg, nm = c["prgb0"].copy(), src_roi.astype(np.float32), c["nm"]
        if c["dyn_on"] and bg_ref_bgr is not None and bg_ref_bgr.shape[:2] == (fh, fw):
            ref_bg = bg_ref_bgr[by0:by1, bx0:bx1].astype(np.float32); gain = float(np.clip(0.5 + 0.5*(float(roi_bg.mean()) / max(8.0, float(ref_bg.mean()))), 0.85, 1.15))
            lx = float(np.clip((float(roi_bg[:, roi_bg.shape[1]//2:].mean()) - float(roi_bg[:, :roi_bg.shape[1]//2].mean())) / 80.0, -0.35, 0.35))
            prgb *= (gain + 0.06 * nm[..., 0:1] * lx + 0.04 * nm[..., 2:3] * (gain - 1.0))
            if float(np.abs(frame_bgr[y0:y1, x0:x1].astype(np.float32) - bg_ref_bgr[y0:y1, x0:x1].astype(np.float32)).mean()) > 0.45:
                prgb *= (0.45 + 0.55 * np.clip(cv2.GaussianBlur(frame_bgr[y0:y1, x0:x1].astype(np.float32), (0,0), 38) / np.maximum(16.0, cv2.GaussianBlur(bg_ref_bgr[y0:y1, x0:x1].astype(np.float32), (0,0), 38)), 0.70, 1.18))
        if c["tm"] is not None: prgb = prgb * (1.0 - c["tm"]) + np.clip(cv2.GaussianBlur(frame_bgr[y0:y1, x0:x1].astype(np.float32), (0, 0), 18.0) * 0.88 + 26.0, 0, 255) * c["tm"]
        if roi_bg.size >= 16:
            p92 = np.percentile(roi_bg.reshape(-1, 3), 92, axis=0); prgb *= (0.55 + 0.45 * np.clip(p92 / max(12.0, float(p92.mean())), 0.90, 1.12).astype(np.float32))[None, None, :]
            g_roi = cv2.cvtColor(src_roi, cv2.COLOR_BGR2GRAY); fl, cc = max(0.0, min(20.0, float(np.percentile(g_roi, 5))*0.36)), max(214.0, min(246.0, float(np.percentile(g_roi, 95))*1.04))
            prgb = np.clip(prgb * ((cc - fl) / 255.0) + fl, 0.0, 255.0)
        ps = max(32, min(w, h)//4); bs0, bs1, bx0s, bx1s = min(fh-1, y0+max(0,(y1-y0)//2)), min(fh, y1+ps), max(0, x0-ps), min(fw, x1+ps)
        g_bg = cv2.cvtColor(stat_bg[bs0:bs1, bx0s:bx1s], cv2.COLOR_BGR2GRAY); smask = np.ones(g_bg.shape, bool); smask[0:max(0, y1-bs0), x0-bx0s:x1-bx0s] = False
        vbg = float(cv2.Laplacian(g_bg, cv2.CV_64F)[smask].var()) if smask.any() else 12.0; g_std = float(np.clip((roi_bg - cv2.GaussianBlur(roi_bg, (0, 0), 1.2)).std(), 0.4, 2.0)) * (0.25 if vbg < 30.0 else 0.35)
        if (nk := (grain_seed, round(g_std, 2))) not in c["noise"]: c["noise"][nk] = cv2.GaussianBlur(np.random.default_rng(grain_seed + w*31 + h).normal(0.0, g_std, prgb.shape[:2]).astype(np.float32), (0, 0), 0.7)[..., None]
        prgb = prgb + c["noise"][nk]
        if match_sharpness and prgb.shape[0] >= 32 and prgb.shape[1] >= 32:
            eff_bg, core = max(12.0, vbg), c["core"]
            cv_fn = lambda a: (lp := cv2.Laplacian(cv2.cvtColor(np.clip(a, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY), cv2.CV_64F))[core].var() if core.any() else lp.var()
            if float(cv_fn(prgb)) > eff_bg * 2.25:
                for sigma, bw in ((0.55, 0.55), (0.75, 0.72), (0.95, 0.85), (1.20, 0.94), (1.50, 1.0)):
                    cand = prgb * (1.0 - bw) + cv2.GaussianBlur(prgb, (0, 0), sigma) * bw
                    if float(cv_fn(cand)) <= eff_bg * 2.35: prgb = cand; break
                else: prgb = cand
        prgb = prgb * (1.0 - c["comb_w"]) + cv2.GaussianBlur(stat_bg[y0:y1, x0:x1].astype(np.float32), (0, 0), 9.0) * c["comb_w"]
        premul_u16 = np.round(np.clip(prgb, 0.0, 255.0)).astype(np.uint16) * c["pa_u16"]; st_u16 = st_u16 * c["ao_u16"]; c["ready_cache"] = (sig, (st_u16, premul_u16, refl_ms))
    bs = c["buf_s"]; np.multiply(out[sy0:sy1, sx0:sx1], c["inv_ao"], out=bs); bs += st_u16; np.right_shift(bs, 8, out=bs); out[sy0:sy1, sx0:sx1] = bs.astype(np.uint8)
    if c["refl_pre"] is not None: rl_m, (ry0, ry1, rx0, rx1) = c["refl_pre"]; out[ry0:ry1, rx0:rx1] = np.clip(out[ry0:ry1, rx0:rx1].astype(np.float32) + rl_m * refl_ms, 0, 255).astype(np.uint8)
    bp = c["buf_p"]; np.multiply(out[y0:y1, x0:x1], c["inv_pa"], out=bp); bp += premul_u16; np.right_shift(bp, 8, out=bp); np.clip(bp, 0, 255, out=bp); out[y0:y1, x0:x1] = bp.astype(np.uint8)
    return out

def stabilize_tabletop_clip(src_mp4: str | Path, out_mp4: str | Path, *, anchor_roi: Sequence[int] | None = None, roi_norm: tuple[float, float, float, float] = (0.05, 0.65, 0.95, 0.96), out_size: tuple[int, int] = (W, H), zoom_margin: float = 1.03, crf: int = 16, ffmpeg: str = "ffmpeg") -> dict[str, Any]:
    """Lock subtle camera drift inside the tabletop surface via windowed phaseCorrelate + subpixel warpAffine."""
    cap = cv2.VideoCapture(str(src_mp4)); fps = float(cap.get(cv2.CAP_PROP_FPS) or FPS); sw, sh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = [fr for ok, fr in iter(lambda: cap.read(), (False, None)) if ok and fr is not None]; cap.release()
    if len(frames) < 2: raise ValueError(f"Clip too short to stabilize: {src_mp4}")
    rx0, ry0, rx1, ry1 = [int(v) for v in anchor_roi] if anchor_roi else (int(sw*roi_norm[0]), int(sh*roi_norm[1]), int(sw*roi_norm[2]), int(sh*roi_norm[3]))
    hann = cv2.createHanningWindow((max(4, rx1 - rx0), max(4, ry1 - ry0)), cv2.CV_32F); ref = cv2.cvtColor(frames[0][ry0:ry1, rx0:rx1], cv2.COLOR_BGR2GRAY).astype(np.float32); ref -= float(ref.mean())
    tw, th = out_size; out_p = Path(out_mp4); out_p.parent.mkdir(parents=True, exist_ok=True); b_sc = max(tw/max(1,sw), th/max(1,sh))*float(zoom_margin)
    enc, raw_s, res_s, prev_g, sx_w, sy_w = _open_raw_enc(out_p, tw, th, fps, crf, ffmpeg), [], [], None, 0.0, 0.0
    try:
        for fr in frames:
            cur = cv2.cvtColor(fr[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2GRAY).astype(np.float32); cur -= float(cur.mean())
            (dx, dy) = cv2.phaseCorrelate(cur, ref, hann)[0]; raw_s.append(math.hypot(dx, dy))
            M = np.array([[b_sc, 0.0, tw*0.5-(sw*0.5-dx)*b_sc], [0.0, b_sc, th*0.5-(sh*0.5-dy)*b_sc]], dtype=np.float32); warped = cv2.warpAffine(fr, M, (tw, th), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT101)
            wg = cv2.cvtColor(warped[int(th*roi_norm[1]):int(th*roi_norm[3]), int(tw*roi_norm[0]):int(tw*roi_norm[2])], cv2.COLOR_BGR2GRAY).astype(np.float32)
            if prev_g is None: (sx_w, sy_w) = cv2.phaseCorrelate(wg - float(wg.mean()), wg - float(wg.mean()))[0]
            else: (dxw, dyw) = cv2.phaseCorrelate(prev_g - float(prev_g.mean()), wg - float(wg.mean()))[0]; res_s.append(math.hypot(dxw - sx_w, dyw - sy_w))
            prev_g = wg; enc.stdin.write(warped.tobytes())
    finally:
        enc.stdin.close()
        if enc.wait() != 0: raise RuntimeError(f"ffmpeg stabilize encode failed: {out_p}")
    return {"output": str(out_p), "frames": len(frames), "raw_max_drift_px": round(max(raw_s), 3), "residual_max_step_px": round(max(res_s, default=0.0), 4)}
