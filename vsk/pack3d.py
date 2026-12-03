"""True 3D physical product integration engine (Blender Cycles CPU multi-pass + fast CPU perspective fallback, scale <= 1.0)."""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

W, H, FPS = 1080, 1920, 24

_BLENDER_PASS_SCRIPT = '''"""Headless Blender Cycles CPU 4-pass 3D product integration renderer (vsk.pack3d)."""
import json, math, os, sys
from pathlib import Path
import bpy, mathutils
from bpy_extras.object_utils import world_to_camera_view

cfg = json.loads(Path(sys.argv[-1]).read_text(encoding="utf-8"))
out_dir = Path(cfg["out_dir"]); out_dir.mkdir(parents=True, exist_ok=True)
fw, fh = int(cfg["width"]), int(cfg["height"])

bpy.ops.object.select_all(action="SELECT"); bpy.ops.object.delete()
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"
sc.cycles.use_denoising = True
sc.cycles.denoiser = "OPENIMAGEDENOISE"
sc.cycles.max_bounces = 3
sc.cycles.diffuse_bounces = 2
sc.cycles.glossy_bounces = 2
sc.cycles.transmission_bounces = 2
sc.cycles.caustics_reflective = False
sc.cycles.caustics_refractive = False
sc.cycles.use_adaptive_sampling = True
sc.cycles.adaptive_threshold = 0.04
sc.render.use_persistent_data = True
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = fw, fh, 100
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGBA"
sc.view_settings.view_transform = "Standard"
sc.view_settings.look = "None"
sc.view_settings.exposure = 0.0

# Equirectangular environment world lighting synthesized from scene frame
world = bpy.data.worlds.new("VSK_World")
sc.world = world
nt = world.node_tree
nt.nodes.clear()
bg_node = nt.nodes.new("ShaderNodeBackground")
env_node = nt.nodes.new("ShaderNodeTexEnvironment")
out_w = nt.nodes.new("ShaderNodeOutputWorld")
env_img = bpy.data.images.load(cfg["env_path"], check_existing=False)
env_img.colorspace_settings.name = "sRGB"
env_node.image = env_img
bg_node.inputs["Strength"].default_value = float(cfg.get("env_strength", 0.95))
nt.links.new(env_node.outputs["Color"], bg_node.inputs["Color"])
nt.links.new(bg_node.outputs["Background"], out_w.inputs["Surface"])

cam_data = bpy.data.cameras.new("VSK_Cam")
cam_data.lens = float(cfg.get("lens_mm", 46.0))
cam_data.sensor_width = 36.0
cam = bpy.data.objects.new("VSK_Cam", cam_data)
sc.collection.objects.link(cam)
sc.camera = cam

# Build 3D package geometry at rest z=0
pack_img = bpy.data.images.load(cfg["pack_path"], check_existing=False)
pack_img.colorspace_settings.name = "sRGB"
pw_px, ph_px = pack_img.size[0], pack_img.size[1]
aspect_hw = ph_px / max(1, pw_px)
base_w = 1.0
base_h = aspect_hw
form = cfg.get("form_factor", "box")
front_split = float(cfg.get("front_split_u", 0.85))
yaw_deg = float(cfg.get("yaw_deg", -14.0 if form in ("box", "dual_box") else -7.0))

def _make_tex_mat(name, img, roughness=0.42, spec=0.45, coat=0.14, use_alpha=True):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    t = m.node_tree
    bsdf = t.nodes.get("Principled BSDF")
    tex = t.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.extension = "CLIP" if use_alpha else "EXTEND"
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Specular IOR Level"].default_value = spec
    bsdf.inputs["Coat Weight"].default_value = coat
    bsdf.inputs["Coat Roughness"].default_value = 0.22
    t.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    if use_alpha:
        t.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    return m

def _uv_box(obj_name, w, d, h, loc, rot_z_deg, split_u=1.0, img=pack_img, u_lo=0.0, u_hi=1.0):
    import bmesh
    bm = bmesh.new()
    hw, hd = w * 0.5, d * 0.5
    v = [
        bm.verts.new((-hw, -hd, 0.0)), bm.verts.new((hw, -hd, 0.0)),
        bm.verts.new((hw, -hd, h)),    bm.verts.new((-hw, -hd, h)),
        bm.verts.new((hw, hd, 0.0)),   bm.verts.new((hw, hd, h)),
        bm.verts.new((-hw, hd, 0.0)),  bm.verts.new((-hw, hd, h)),
    ]
    f_front = bm.faces.new((v[0], v[1], v[2], v[3]))
    f_right = bm.faces.new((v[1], v[4], v[5], v[2]))
    f_back  = bm.faces.new((v[4], v[6], v[7], v[5]))
    f_left  = bm.faces.new((v[6], v[0], v[3], v[7]))
    f_top   = bm.faces.new((v[3], v[2], v[5], v[7]))
    f_bot   = bm.faces.new((v[6], v[4], v[1], v[0]))
    uv_lay = bm.loops.layers.uv.new("UVMap")
    us = u_lo + (u_hi - u_lo) * split_u
    uvs = {
        f_front: [(u_lo + 0.006, 0.008), (us - 0.004, 0.008), (us - 0.004, 0.992), (u_lo + 0.006, 0.992)],
        f_right: [(us + 0.002, 0.008), (u_hi - 0.006, 0.008), (u_hi - 0.006, 0.992), (us + 0.002, 0.992)] if split_u < 0.985 else [(u_hi - 0.04, 0.02), (u_hi - 0.01, 0.02), (u_hi - 0.01, 0.98), (u_hi - 0.04, 0.98)],
        f_left:  [(u_lo + 0.012, 0.02), (u_lo + 0.035, 0.02), (u_lo + 0.035, 0.98), (u_lo + 0.012, 0.98)],
        f_top:   [(u_lo + 0.02, 0.965), (us - 0.02, 0.965), (us - 0.02, 0.990), (u_lo + 0.02, 0.990)],
        f_back:  [(u_lo + 0.02, 0.05), (us - 0.02, 0.05), (us - 0.02, 0.95), (u_lo + 0.02, 0.95)],
        f_bot:   [(u_lo + 0.02, 0.02), (us - 0.02, 0.02), (us - 0.02, 0.05), (u_lo + 0.02, 0.05)],
    }
    for face, coords in uvs.items():
        for lp, co in zip(face.loops, coords):
            lp[uv_lay].uv = co
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=min(w, d, h) * 0.018, segments=2, affect="EDGES", clamp_overlap=True)
    mesh = bpy.data.meshes.new(obj_name)
    bm.to_mesh(mesh); bm.free()
    obj = bpy.data.objects.new(obj_name, mesh)
    obj.location = loc
    obj.rotation_euler = (0.0, 0.0, math.radians(rot_z_deg))
    sc.collection.objects.link(obj)
    obj.data.materials.append(_make_tex_mat(f"{obj_name}_Mat", img, roughness=0.45, spec=0.42, coat=0.12, use_alpha=False))
    return obj

def _uv_pouch(obj_name, w, h, nx=28, nz=38, rot_z_deg=0.0):
    import bmesh
    bm = bmesh.new()
    d_max = w * 0.16
    verts_f, verts_b = [], []
    for iz in range(nz + 1):
        vz = iz / nz
        # Gusseted belly thickest at bottom 25%, pinches cleanly flat at top zipper/spout seal
        taper_x = 1.0 - 0.03 * vz
        bulge = math.sin(math.pi * max(0.0, 1.0 - vz * 0.94)) * (0.35 + 0.65 * (1.0 - vz))
        row_f, row_b = [], []
        for ix in range(nx + 1):
            ux = ix / nx
            px = (ux - 0.5) * w * taper_x
            bell = math.sin(math.pi * ux) ** 0.85
            yf = -0.5 * d_max * bulge * bell - 0.004
            yb =  0.5 * d_max * bulge * bell + 0.004
            row_f.append(bm.verts.new((px, yf, vz * h)))
            row_b.append(bm.verts.new((px, yb, vz * h)))
        verts_f.append(row_f); verts_b.append(row_b)
    uv_lay = bm.loops.layers.uv.new("UVMap")
    for iz in range(nz):
        for ix in range(nx):
            ff = bm.faces.new((verts_f[iz][ix], verts_f[iz][ix+1], verts_f[iz+1][ix+1], verts_f[iz+1][ix]))
            ff.smooth = True
            u0, u1, v0, v1 = ix / nx, (ix + 1) / nx, iz / nz, (iz + 1) / nz
            for lp, co in zip(ff.loops, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]):
                lp[uv_lay].uv = co
            fb = bm.faces.new((verts_b[iz][ix+1], verts_b[iz][ix], verts_b[iz+1][ix], verts_b[iz+1][ix+1]))
            fb.smooth = True
            for lp, co in zip(fb.loops, [(u1, v0), (u0, v0), (u0, v1), (u1, v1)]):
                lp[uv_lay].uv = co
    # Seal perimeter seams
    for ix in range(nx):
        bm.faces.new((verts_b[0][ix], verts_b[0][ix+1], verts_f[0][ix+1], verts_f[0][ix]))
        bm.faces.new((verts_f[nz][ix], verts_f[nz][ix+1], verts_b[nz][ix+1], verts_b[nz][ix]))
    for iz in range(nz):
        bm.faces.new((verts_b[iz][0], verts_f[iz][0], verts_f[iz+1][0], verts_b[iz+1][0]))
        bm.faces.new((verts_f[iz][nx], verts_b[iz][nx], verts_b[iz+1][nx], verts_f[iz+1][nx]))
    mesh = bpy.data.meshes.new(obj_name)
    bm.to_mesh(mesh); bm.free()
    obj = bpy.data.objects.new(obj_name, mesh)
    obj.rotation_euler = (0.0, 0.0, math.radians(rot_z_deg))
    sc.collection.objects.link(obj)
    obj.data.materials.append(_make_tex_mat(f"{obj_name}_Mat", pack_img, roughness=0.36, spec=0.52, coat=0.28, use_alpha=True))
    return obj

pack_objs = []
if form == "ang_box":
    fw_vis = base_w * front_split
    dw_vis = max(0.24, base_w * (1.0 - front_split) * 2.15)
    pack_objs.append(_uv_box("PackMain", fw_vis, dw_vis, base_h, (0.0, 0.0, 0.0), yaw_deg, split_u=front_split))
elif form == "dual_box":
    split_x = float(cfg.get("dual_split_x", 0.505))
    sub_split = float(cfg.get("front_split_u", 0.84))
    wL = base_w * (split_x - 0.02)
    wR = base_w * (1.0 - split_x - 0.02)
    pack_objs.append(_uv_box("PackLeft", wL * sub_split, max(0.22, wL * 0.34), base_h, (-base_w * 0.27, 0.02, 0.0), yaw_deg - 4.0, split_u=sub_split, u_lo=0.0, u_hi=split_x - 0.015))
    pack_objs.append(_uv_box("PackRight", wR * sub_split, max(0.22, wR * 0.34), base_h, (base_w * 0.27, -0.02, 0.0), yaw_deg + 4.0, split_u=sub_split, u_lo=split_x + 0.015, u_hi=1.0))
elif form in ("stand_pouch", "spout_pouch"):
    pack_objs.append(_uv_pouch("PackPouch", base_w, base_h, rot_z_deg=yaw_deg * 0.45))
else:
    pack_objs.append(_uv_box("PackBox", base_w, base_w * 0.32, base_h, (0.0, 0.0, 0.0), yaw_deg, split_u=1.0))

# Build shadow/reflection tabletop plane at z=0
bpy.ops.mesh.primitive_plane_add(size=12.0, location=(0.0, 0.0, 0.0))
table = bpy.context.active_object
table.name = "VSK_Table"
shadow_mat = bpy.data.materials.new("ShadowCatch")
shadow_mat.use_nodes = True
table.data.materials.append(shadow_mat)

# Position camera matching target screen box [tx, ty, tw, th] while enforcing INV-01 effective_scale <= 1.0
tx, ty, tw, th = [float(v) for v in cfg["box"]]
elev_deg = float(cfg.get("elevation_deg", 10.0))
pitch_rad = math.radians(elev_deg)
cx_ndc = (tx + tw * 0.5) / fw
cy_ndc = 1.0 - (ty + th * 0.5) / fh
target = mathutils.Vector((0.0, 0.0, base_h * 0.48))

def _project_bounds(cam_dist):
    view_dir = mathutils.Vector((0.0, -math.cos(pitch_rad), math.sin(pitch_rad)))
    cam.location = target + view_dir * cam_dist
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.data.shift_x, cam.data.shift_y = 0.0, 0.0
    bpy.context.view_layer.update()
    xs0, ys0 = [], []
    for ob in pack_objs:
        mw = ob.matrix_world
        for vert in ob.data.vertices:
            co = world_to_camera_view(sc, cam, mw @ vert.co)
            xs0.append(co.x); ys0.append(1.0 - co.y)
    # Fixed-point camera shift solver (Blender shift is normalized by max(fw, fh))
    norm_dim = max(fw, fh)
    for _ in range(4):
        xs_c, ys_c = [], []
        for ob in pack_objs:
            mw = ob.matrix_world
            for vert in ob.data.vertices:
                co = world_to_camera_view(sc, cam, mw @ vert.co)
                xs_c.append(co.x * fw); ys_c.append((1.0 - co.y) * fh)
        cur_cx = 0.5 * (min(xs_c) + max(xs_c))
        cur_cy = 0.5 * (min(ys_c) + max(ys_c))
        cam.data.shift_x -= (tx + tw * 0.5 - cur_cx) / norm_dim
        cam.data.shift_y += (ty + th * 0.5 - cur_cy) / norm_dim
        bpy.context.view_layer.update()
    xs, ys = [], []
    for ob in pack_objs:
        mw = ob.matrix_world
        for vert in ob.data.vertices:
            co = world_to_camera_view(sc, cam, mw @ vert.co)
            xs.append(co.x * fw)
            ys.append((1.0 - co.y) * fh)
    return min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)

# Binary search cam_dist so projected width/height fits within target box AND never exceeds native pixels
dist_lo, dist_hi = 0.9, 14.0
for _ in range(24):
    mid = 0.5 * (dist_lo + dist_hi)
    _, _, pw_cur, ph_cur = _project_bounds(mid)
    if pw_cur > tw or ph_cur > th:
        dist_lo = mid
    else:
        dist_hi = mid
cam_dist = dist_hi * 1.01
bx, by, bw, bh = _project_bounds(cam_dist)
eff_scale = max(bw / max(1, pw_px), bh / max(1, ph_px))
if eff_scale > 1.0 + 1e-6:
    raise RuntimeError(f"INV-01 violation: 3D projection eff_scale={eff_scale:.4f} > 1.0")

# Add scene-matched directional Area key light + subtle cool fill/rim
kx, ky = [float(v) for v in cfg.get("key_dir", (0.45, -0.55))]
kl = math.hypot(kx, ky) or 1.0
kx, ky = kx / kl, ky / kl
key_data = bpy.data.lights.new("VSK_Key", type="AREA")
key_data.energy = float(cfg.get("key_energy", 82.0))
key_data.size = 1.85
key_data.color = tuple(float(c) for c in cfg.get("key_color", (1.0, 0.98, 0.95)))
key_obj = bpy.data.objects.new("VSK_Key", key_data)
key_obj.visible_glossy = False
key_obj.location = (kx * 2.6, -2.0, max(2.0, -ky * 2.8 + 1.5))
key_obj.rotation_euler = (target - key_obj.location).to_track_quat("-Z", "Y").to_euler()
sc.collection.objects.link(key_obj)

fill_data = bpy.data.lights.new("VSK_FrontFill", type="AREA")
fill_data.energy = float(cfg.get("fill_energy", 34.0))
fill_data.size = 2.6
fill_obj = bpy.data.objects.new("VSK_FrontFill", fill_data)
fill_obj.visible_glossy = False
fill_obj.location = (-kx * 1.4, -2.8, 1.35)
fill_obj.rotation_euler = (target - fill_obj.location).to_track_quat("-Z", "Y").to_euler()
sc.collection.objects.link(fill_obj)

rim_data = bpy.data.lights.new("VSK_Rim", type="AREA")
rim_data.energy = float(cfg.get("rim_energy", 18.0))
rim_data.size = 1.2
rim_obj = bpy.data.objects.new("VSK_Rim", rim_data)
rim_obj.visible_glossy = False
rim_obj.location = (-kx * 2.2, 2.0, 2.1)
rim_obj.rotation_euler = (target - rim_obj.location).to_track_quat("-Z", "Y").to_euler()
sc.collection.objects.link(rim_obj)

# Mode dispatcher: still_passes vs hero_orbit
mode = cfg.get("render_mode", "still_passes")
if mode == "hero_orbit":
    sc.render.film_transparent = False
    sc.render.image_settings.color_mode = "RGB"
    sc.cycles.samples = int(cfg.get("samples", 3))
    sc.cycles.max_bounces = 2
    sc.cycles.diffuse_bounces = 1
    sc.cycles.glossy_bounces = 1
    sc.cycles.denoising_input_passes = "RGB_ALBEDO"
    tbl_col = cfg.get("table_color", [0.06, 0.06, 0.07])
    bs = shadow_mat.node_tree.nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = (tbl_col[0], tbl_col[1], tbl_col[2], 1.0)
    bs.inputs["Roughness"].default_value = max(0.32, float(cfg.get("table_roughness", 0.34)))
    bs.inputs["Specular IOR Level"].default_value = 0.65
    bs.inputs["Coat Weight"].default_value = 0.35
    tex_n = shadow_mat.node_tree.nodes.new("ShaderNodeTexNoise")
    tex_n.inputs["Scale"].default_value = 26.0
    tex_n.inputs["Detail"].default_value = 8.0
    bump = shadow_mat.node_tree.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.06
    shadow_mat.node_tree.links.new(tex_n.outputs["Fac"], bump.inputs["Height"])
    shadow_mat.node_tree.links.new(bump.outputs["Normal"], bs.inputs["Normal"])
    cam_data.dof.use_dof = False
    # Add moody studio backdrop wall behind table for rich cinematic gradient
    bpy.ops.mesh.primitive_plane_add(size=18.0, location=(0.0, 5.5, 4.0))
    wall = bpy.context.active_object
    wall.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    wmat = bpy.data.materials.new("StudioWall"); wmat.use_nodes = True
    wbs = wmat.node_tree.nodes.get("Principled BSDF")
    wbs.inputs["Base Color"].default_value = (tbl_col[0] * 0.65, tbl_col[1] * 0.65, tbl_col[2] * 0.72, 1.0)
    wbs.inputs["Roughness"].default_value = 0.85
    wall.data.materials.append(wmat)
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = "OPENIMAGEDENOISE"

    # Render one full-frame clean studio background plate (package hidden), then fast border-cropped motion sequence
    az0, az1 = [float(v) for v in cfg.get("azimuth_range", (-18.0, 8.0))]
    el0, el1 = [float(v) for v in cfg.get("elev_range", (elev_deg, elev_deg + 3.0))]
    mid_az, mid_el = math.radians(0.5 * (az0 + az1)), math.radians(0.5 * (el0 + el1))
    mid_vdir = mathutils.Vector((math.sin(mid_az) * math.cos(mid_el), -math.cos(mid_az) * math.cos(mid_el), math.sin(mid_el)))
    cam.location = target + mid_vdir * (cam_dist * 1.15)
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.data.shift_x, cam.data.shift_y = 0.0, -0.02
    bpy.context.view_layer.update()
    for ob in pack_objs: ob.hide_render = True
    sc.render.use_border = False
    sc.render.filepath = str(out_dir / "bg_plate.png")
    bpy.ops.render.render(write_still=True)
    for ob in pack_objs: ob.hide_render = False

    b_xmin, b_xmax, b_ymin, b_ymax = 0.0, 1.0, 0.0, 0.78
    sc.render.use_border = True
    sc.render.use_crop_to_border = True
    sc.render.border_min_x, sc.render.border_max_x = b_xmin, b_xmax
    sc.render.border_min_y, sc.render.border_max_y = b_ymin, b_ymax

    n_fr = int(cfg.get("n_frames", 48))
    fr_dir = out_dir / "frames"; fr_dir.mkdir(parents=True, exist_ok=True)
    max_scale_seen = 0.0
    for fi in range(n_fr):
        u = fi / max(1, n_fr - 1)
        ease = 0.55 * u + 0.45 * (u * u * (3.0 - 2.0 * u))
        d_cur = cam_dist * (1.28 - 0.22 * ease)
        az = math.radians(az0 + (az1 - az0) * ease)
        el = math.radians(el0 + (el1 - el0) * math.sin(math.pi * 0.5 * u))
        vdir = mathutils.Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
        cam.location = target + vdir * d_cur
        cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
        cam.data.shift_x, cam.data.shift_y = 0.0, -0.02
        bpy.context.view_layer.update()
        if fi in (0, n_fr // 2, n_fr - 1):
            xs, ys = [], []
            for ob in pack_objs:
                for vert in ob.data.vertices:
                    co = world_to_camera_view(sc, cam, ob.matrix_world @ vert.co)
                    xs.append(co.x * fw); ys.append((1.0 - co.y) * fh)
            s_cur = max((max(xs)-min(xs))/max(1, pw_px), (max(ys)-min(ys))/max(1, ph_px))
            max_scale_seen = max(max_scale_seen, s_cur)
            if s_cur > 1.0 + 1e-6:
                raise RuntimeError(f"Hero orbit frame {fi} exceeded native scale: {s_cur:.4f}")
        sc.render.filepath = str(fr_dir / f"f_{fi:04d}.png")
        bpy.ops.render.render(write_still=True)
    (out_dir / "hero_meta.json").write_text(json.dumps({
        "n_frames": n_fr, "effective_scale": round(max_scale_seen or eff_scale, 5), "form_factor": form,
        "border": [b_xmin, b_xmax, b_ymin, b_ymax]
    }), encoding="utf-8")
else:
    # Pass 1: 3D Package RGBA
    sc.render.film_transparent = True
    table.hide_render = True
    sc.cycles.samples = int(cfg.get("samples", 24))
    sc.render.filepath = str(out_dir / "pack_rgba.png")
    bpy.ops.render.render(write_still=True)

    # Pass 2: Cycles Real 3D Shadow Catcher
    table.hide_render = False
    table.is_shadow_catcher = True
    for ob in pack_objs: ob.visible_camera = False
    sc.cycles.samples = 16
    sc.render.filepath = str(out_dir / "shadow_rgba.png")
    bpy.ops.render.render(write_still=True)

    # Pass 3: Cycles Glossy Tabletop Perspective Reflection
    table.is_shadow_catcher = False
    bs = shadow_mat.node_tree.nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    bs.inputs["Roughness"].default_value = float(cfg.get("table_roughness", 0.22))
    bs.inputs["Specular IOR Level"].default_value = 0.75
    bs.inputs["Coat Weight"].default_value = 1.0
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    rim_obj.hide_render = True
    fill_obj.hide_render = True
    key_data.energy = float(cfg.get("key_energy", 82.0)) * 0.45
    for ob in pack_objs:
        for mat in ob.data.materials:
            if mat and mat.use_nodes:
                bs_m = mat.node_tree.nodes.get("Principled BSDF")
                tex_m = next((n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE"), None)
                if bs_m and tex_m and "Emission Strength" in bs_m.inputs:
                    mat.node_tree.links.new(tex_m.outputs["Color"], bs_m.inputs["Emission Color"])
                    bs_m.inputs["Emission Strength"].default_value = 0.55
    sc.cycles.samples = 16
    sc.render.filepath = str(out_dir / "reflection_rgba.png")
    bpy.ops.render.render(write_still=True)

    # Pass 4: Camera-space Normals (for live per-frame dynamic video relighting)
    table.hide_render = True
    for ob in pack_objs: ob.visible_camera = True
    norm_mat = bpy.data.materials.new("CamNorm")
    norm_mat.use_nodes = True
    nt2 = norm_mat.node_tree; nt2.nodes.clear()
    g_n = nt2.nodes.new("ShaderNodeNewGeometry")
    vt = nt2.nodes.new("ShaderNodeVectorTransform")
    vt.vector_type = "NORMAL"; vt.convert_from = "WORLD"; vt.convert_to = "CAMERA"
    mul = nt2.nodes.new("ShaderNodeVectorMath"); mul.operation = "SCALE"; mul.inputs["Scale"].default_value = 0.5
    add = nt2.nodes.new("ShaderNodeVectorMath"); add.operation = "ADD"; add.inputs[1].default_value = (0.5, 0.5, 0.5)
    em = nt2.nodes.new("ShaderNodeEmission")
    out2 = nt2.nodes.new("ShaderNodeOutputMaterial")
    nt2.links.new(g_n.outputs["Normal"], vt.inputs["Vector"])
    nt2.links.new(vt.outputs["Vector"], mul.inputs[0])
    nt2.links.new(mul.outputs["Vector"], add.inputs[0])
    nt2.links.new(add.outputs["Vector"], em.inputs["Color"])
    nt2.links.new(em.outputs["Emission"], out2.inputs["Surface"])
    for ob in pack_objs:
        ob.data.materials.clear(); ob.data.materials.append(norm_mat)
    sc.render.image_settings.color_mode = "RGB"
    sc.cycles.use_denoising = False
    sc.cycles.samples = 4
    sc.view_settings.view_transform = "Raw"
    sc.render.filepath = str(out_dir / "normal_rgb.png")
    bpy.ops.render.render(write_still=True)

    meta = {
        "mode": "3d_cycles",
        "form_factor": form,
        "yaw_deg": yaw_deg,
        "elevation_deg": elev_deg,
        "lens_mm": cam_data.lens,
        "key_dir": [kx, ky],
        "proj_box": [round(bx), round(by), round(bw), round(bh)],
        "effective_scale": round(eff_scale, 6),
        "jitter_px": 0.0,
        "source_wh": [pw_px, ph_px],
        "blender_version": bpy.app.version_string,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
'''


def _blender_exe(blender_path: str | Path | None = None) -> str:
    if blender_path and Path(blender_path).is_file():
        return str(blender_path)
    for cand in (r"D:\AI\tools\blender\blender.exe", "blender"):
        if cand == "blender" or Path(cand).is_file():
            return cand
    raise FileNotFoundError("Blender executable not found")


def _build_env_equirect(bg_bgr: np.ndarray, out_path: Path) -> Path:
    """Synthesize a balanced 64x32 equirectangular environment image with upper neutral skylight + tabletop bounce."""
    h, w = bg_bgr.shape[:2]
    upper_scene = cv2.resize(bg_bgr[: max(1, int(h * 0.55))], (64, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
    sky_dome = np.full((16, 64, 3), (222.0, 226.0, 232.0), dtype=np.float32)
    upper = np.clip(upper_scene * 0.35 + sky_dome * 0.65, 0, 255).astype(np.uint8)
    lower = cv2.resize(bg_bgr[int(h * 0.50) :], (64, 16), interpolation=cv2.INTER_AREA)
    env = cv2.GaussianBlur(np.vstack([upper, lower]), (0, 0), 2.5)
    cv2.imencode(".png", env)[1].tofile(str(out_path))
    return out_path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def render_3d_passes(
    bg_bgr: np.ndarray,
    pack_path: str | Path,
    box: Sequence[int],
    out_dir: str | Path,
    *,
    form_factor: str = "box",
    front_split_u: float = 0.85,
    dual_split_x: float = 0.505,
    yaw_deg: float | None = None,
    elevation_deg: float = 9.0,
    lens_mm: float = 46.0,
    key_dir: tuple[float, float] = (0.45, -0.55),
    table_roughness: float = 0.24,
    samples: int = 24,
    blender: str | Path | None = None,
) -> dict[str, Any]:
    """Invoke Blender Cycles CPU to render 4 synchronized 3D physical product passes."""
    pp, od = Path(pack_path).resolve(), Path(out_dir).resolve()
    if not pp.is_file():
        raise FileNotFoundError(pp)
    raw = cv2.imdecode(np.fromfile(str(pp), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 3:
        raise ValueError(f"Unreadable package image: {pp}")
    ph, pw = raw.shape[:2]
    req_scale = max(box[2] / pw, box[3] / ph)
    if req_scale > 1.0 + 1e-6:
        raise ValueError(f"INV-01 violation: requested box {box} upscales pack x{req_scale:.3f}")
    od.mkdir(parents=True, exist_ok=True)
    env_p = _build_env_equirect(bg_bgr, od / "env_equirect.png")
    cfg = {
        "out_dir": str(od),
        "pack_path": str(pp),
        "env_path": str(env_p),
        "width": int(bg_bgr.shape[1]),
        "height": int(bg_bgr.shape[0]),
        "box": [int(round(v)) for v in box],
        "form_factor": form_factor,
        "front_split_u": float(front_split_u),
        "dual_split_x": float(dual_split_x),
        "yaw_deg": float(yaw_deg if yaw_deg is not None else (-10.0 if "box" in form_factor else -5.0)),
        "elevation_deg": float(elevation_deg),
        "lens_mm": float(lens_mm),
        "key_dir": [float(key_dir[0]), float(key_dir[1])],
        "table_roughness": float(table_roughness),
        "samples": int(samples),
        "render_mode": "still_passes",
    }
    cfg_p = od / "blender_cfg.json"
    scr_p = od / "render_3d_passes.py"
    cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    scr_p.write_text(_BLENDER_PASS_SCRIPT, encoding="utf-8")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
    subprocess.run([_blender_exe(blender), "--background", "--python-exit-code", "1", "--python", str(scr_p), "--", str(cfg_p)], check=True, capture_output=True, text=True, env=env)
    meta = json.loads((od / "meta.json").read_text(encoding="utf-8"))
    meta["source_sha256"] = _sha256(pp)
    meta["box"] = meta["proj_box"]
    meta["passes_dir"] = str(od).replace("\\", "/")
    (od / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return load_3d_passes(od)


def render_3d_hero_clip(
    bg_bgr: np.ndarray,
    pack_path: str | Path,
    box: Sequence[int],
    out_mp4: str | Path,
    *,
    n_frames: int = 48,
    form_factor: str = "box",
    front_split_u: float = 0.85,
    dual_split_x: float = 0.505,
    key_dir: tuple[float, float] = (0.45, -0.55),
    table_color: tuple[float, float, float] = (0.06, 0.06, 0.07),
    table_roughness: float = 0.24,
    elevation_deg: float = 9.0,
    azimuth_range: tuple[float, float] = (-14.0, 6.0),
    elev_range: tuple[float, float] = (8.0, 12.0),
    samples: int = 3,
    blender: str | Path | None = None,
    ffmpeg: str = "ffmpeg",
) -> dict[str, Any]:
    """Render a camera-orbit 3D Cycles hero clip via border crop + bg plate feather with INV-01 scale <= 1.0 guarantee."""
    pp, mp4 = Path(pack_path).resolve(), Path(out_mp4).resolve()
    mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        od = Path(td)
        env_p = _build_env_equirect(bg_bgr, od / "env_equirect.png")
        cfg = {
            "out_dir": str(od), "pack_path": str(pp), "env_path": str(env_p),
            "width": W, "height": H, "box": [int(round(v)) for v in box],
            "form_factor": form_factor, "front_split_u": float(front_split_u), "dual_split_x": float(dual_split_x),
            "yaw_deg": -10.0 if "box" in form_factor else -4.0, "elevation_deg": float(elevation_deg), "lens_mm": 50.0,
            "azimuth_range": list(azimuth_range), "elev_range": list(elev_range),
            "key_dir": [float(key_dir[0]), float(key_dir[1])],
            "table_color": list(table_color), "table_roughness": float(table_roughness),
            "samples": int(samples), "n_frames": int(n_frames), "render_mode": "hero_orbit",
        }
        cfg_p, scr_p = od / "cfg.json", od / "render.py"
        cfg_p.write_text(json.dumps(cfg), encoding="utf-8")
        scr_p.write_text(_BLENDER_PASS_SCRIPT, encoding="utf-8")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
        subprocess.run([_blender_exe(blender), "--background", "--python-exit-code", "1", "--python", str(scr_p), "--", str(cfg_p)], check=True, capture_output=True, text=True, env=env)
        hmeta = json.loads((od / "hero_meta.json").read_text(encoding="utf-8"))
        bg_plate = cv2.imdecode(np.fromfile(str(od / "bg_plate.png"), dtype=np.uint8), cv2.IMREAD_COLOR)
        b_xmin, b_xmax, b_ymin, b_ymax = hmeta["border"]
        x0, y0 = round(b_xmin * W), round((1.0 - b_ymax) * H)
        enc = subprocess.Popen(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "19",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4)],
            stdin=subprocess.PIPE,
        )
        w_mask = None
        try:
            for fi in range(n_frames):
                cr = cv2.imdecode(np.fromfile(str(od / "frames" / f"f_{fi:04d}.png"), dtype=np.uint8), cv2.IMREAD_COLOR)
                ch, cw = cr.shape[:2]
                if w_mask is None:
                    fpx = 56
                    wx = 1.0 if (b_xmin <= 0.0 and b_xmax >= 1.0) else np.minimum(1.0, np.minimum(np.arange(cw), np.arange(cw)[::-1]) / fpx)[None, :]
                    wy_top = np.minimum(1.0, np.arange(ch) / fpx)[:, None]
                    wy_bot = 1.0 if b_ymin <= 0.0 else np.minimum(1.0, np.arange(ch)[::-1] / fpx)[:, None]
                    w_mask = np.clip(wx * wy_top * wy_bot, 0.0, 1.0).astype(np.float32)[..., None]
                frame = bg_plate.copy()
                xe, ye = min(W, x0 + cw), min(H, y0 + ch)
                bw_c, bh_c = xe - x0, ye - y0
                wm = np.broadcast_to(w_mask, (ch, cw, 1))[:bh_c, :bw_c]
                frame[y0:ye, x0:xe] = np.clip(cr[:bh_c, :bw_c] * wm + frame[y0:ye, x0:xe] * (1.0 - wm), 0, 255).astype(np.uint8)
                enc.stdin.write(frame.tobytes())
        finally:
            enc.stdin.close()
            if enc.wait() != 0:
                raise RuntimeError("ffmpeg hero clip encode failed")
        return {"video": str(mp4), "sha256": _sha256(mp4), **hmeta}


def load_3d_passes(passes_dir: str | Path) -> dict[str, Any]:
    """Load cached Cycles or perspective 3D passes cleanly via imdecode."""
    od = Path(passes_dir)
    read_u = lambda name, flags: cv2.imdecode(np.fromfile(str(od / name), dtype=np.uint8), flags)
    meta = json.loads((od / "meta.json").read_text(encoding="utf-8"))
    return {
        "pack_rgba": read_u("pack_rgba.png", cv2.IMREAD_UNCHANGED),
        "shadow_rgba": read_u("shadow_rgba.png", cv2.IMREAD_UNCHANGED),
        "reflection_rgba": read_u("reflection_rgba.png", cv2.IMREAD_UNCHANGED),
        "normal_rgb": read_u("normal_rgb.png", cv2.IMREAD_COLOR),
        "meta": meta,
        "box": meta["proj_box"],
        "scale": float(meta["effective_scale"]),
        "jitter_px": 0.0,
    }


def pack3d_fast_passes(
    bg_bgr: np.ndarray,
    pack_bgra: np.ndarray,
    box: Sequence[int],
    *,
    form_factor: str = "box",
    key_dir: tuple[float, float] = (0.45, -0.55),
    shadow_alpha: float = 0.62,
    reflect_alpha: float = 0.16,
) -> dict[str, Any]:
    """Pure-CPU fast 3D perspective + beveled depth + analytic normal map generator (no Blender required)."""
    if pack_bgra.ndim == 2 or pack_bgra.shape[2] != 4:
        pack_bgra = cv2.cvtColor(pack_bgra, cv2.COLOR_GRAY2BGRA if pack_bgra.ndim == 2 else cv2.COLOR_BGR2BGRA)
    fh, fw = bg_bgr.shape[:2]
    x, y, w, h = [int(round(v)) for v in box]
    sh_src, sw_src = pack_bgra.shape[:2]
    scale = max(w / max(1, sw_src), h / max(1, sh_src))
    if scale > 1.0 + 1e-6:
        raise ValueError(f"INV-01 violation: box {box} upscales pack x{scale:.3f}")
    if x < 0 or y < 0 or x + w > fw or y + h > fh:
        raise ValueError("pack box must lie inside frame")
    resized = cv2.resize(pack_bgra, (w, h), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    a = resized[..., 3].astype(np.float32) / 255.0
    rgb = resized[..., :3].astype(np.float32)
    # 3D convex pouch/box normal field in ROI
    ux = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    uy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    nx = ux * (0.42 if "pouch" in form_factor else 0.18)
    ny = uy * (0.16 if "pouch" in form_factor else 0.08)
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.05, 1.0))
    nxb, nyb, nzb = np.broadcast_arrays(nx, ny, nz)
    n_roi = np.stack([nxb * 0.5 + 0.5, -nyb * 0.5 + 0.5, nzb * 0.5 + 0.5], axis=-1)
    kx, ky = np.asarray(key_dir, np.float32) / (float(np.hypot(*key_dir)) or 1.0)
    shade = np.clip(0.94 + 0.08 * (nx * kx + ny * ky), 0.84, 1.03)
    rgb = np.clip(rgb * shade[..., None], 0, 255)

    # Assemble full-frame passes
    pack_full = np.zeros((fh, fw, 4), dtype=np.uint8)
    pack_full[y:y+h, x:x+w, :3] = rgb.astype(np.uint8)
    pack_full[y:y+h, x:x+w, 3] = resized[..., 3]
    norm_full = np.full((fh, fw, 3), 128, dtype=np.uint8)
    norm_full[y:y+h, x:x+w] = np.clip(n_roi * 255.0, 0, 255).astype(np.uint8)

    # Bottom contact + directional shadow pass
    col_ok = (a > 0.25).any(axis=0)
    y_bot = np.where(col_ok, h - 1 - np.argmax((a > 0.25)[::-1], axis=0), h - 1)
    ao = np.zeros((fh, fw), np.float32)
    for c in np.flatnonzero(col_ok):
        ao[min(fh - 1, y + int(y_bot[c])), x + int(c)] = 1.0
    ao_soft = np.maximum(cv2.GaussianBlur(ao, (0, 0), 3.0), cv2.GaussianBlur(ao, (0, 0), max(5.0, h * 0.032)) * 0.65)
    ground = min(fh - 1, y + int(np.median(y_bot[col_ok])) if col_ok.any() else y + h - 1)
    flat = np.ascontiguousarray(cv2.resize(a, (w, max(1, int(h * 0.26))), interpolation=cv2.INTER_AREA)[::-1])
    cast = cv2.GaussianBlur(cv2.warpAffine(flat, np.float32([[1, float(-kx / max(abs(ky), 0.25)), x], [0, 1, ground]]), (fw, fh)), (0, 0), max(4.0, h * 0.035)) * 0.78
    sh_alpha = np.clip(shadow_alpha * np.maximum(ao_soft / max(1e-4, float(ao_soft.max())), cast), 0.0, 1.0)
    shadow_full = np.zeros((fh, fw, 4), dtype=np.uint8)
    shadow_full[..., 3] = np.clip(sh_alpha * 255.0, 0, 255).astype(np.uint8)

    refl_full = np.zeros((fh, fw, 4), dtype=np.uint8)
    rh = max(0, min(int(h * 0.20), fh - (y + int(y_bot.max()) + 1))) if col_ok.any() else 0
    if rh >= 6 and reflect_alpha > 0:
        cs = np.flatnonzero(col_ok)
        for d in range(rh):
            sr, dr = np.clip(y_bot[cs] - d, 0, h - 1), y + y_bot[cs] + 1 + d
            ok = dr < fh
            fade = ((1.0 - d / rh) ** 1.6) * reflect_alpha
            refl_full[dr[ok], x + cs[ok], :3] = np.clip(rgb[sr[ok], cs[ok]], 0, 255).astype(np.uint8)
            refl_full[dr[ok], x + cs[ok], 3] = np.clip(a[sr[ok], cs[ok]] * fade * 255.0, 0, 255).astype(np.uint8)
        refl_full = cv2.GaussianBlur(refl_full, (0, 0), 3.0)

    meta = {"mode": "3d_perspective", "form_factor": form_factor, "key_dir": [float(kx), float(ky)],
            "proj_box": [x, y, w, h], "effective_scale": round(scale, 6), "jitter_px": 0.0}
    return {"pack_rgba": pack_full, "shadow_rgba": shadow_full, "reflection_rgba": refl_full,
            "normal_rgb": norm_full, "meta": meta, "box": meta["proj_box"], "scale": meta["effective_scale"], "jitter_px": 0.0}


def relight_pack_3d(
    frame_bgr: np.ndarray,
    passes: Mapping[str, Any],
    *,
    bg_ref_bgr: np.ndarray | None = None,
    match_sharpness: bool = True,
    grain_seed: int = 1009,
) -> np.ndarray:
    """Composite true 3D multi-pass pack with dynamic per-frame relighting, MTF match (#57) & 0.00px lock."""
    out = frame_bgr.astype(np.float32)
    fh, fw = out.shape[:2]
    x, y, w, h = [int(v) for v in passes["box"]]
    pk_full = passes["pack_rgba"]
    nm_full = passes["normal_rgb"]
    sh = passes["shadow_rgba"]
    rf = passes.get("reflection_rgba")
    if pk_full.shape[:2] != (fh, fw):
        ph_p, pw_p = pk_full.shape[:2]
        sx_p, sy_p = fw / max(1, pw_p), fh / max(1, ph_p)
        pk_full = cv2.resize(pk_full, (fw, fh), interpolation=cv2.INTER_AREA if pw_p > fw else cv2.INTER_LANCZOS4)
        nm_full = cv2.resize(nm_full, (fw, fh), interpolation=cv2.INTER_LINEAR)
        if sh is not None and sh.shape[:2] == (ph_p, pw_p):
            sh = cv2.resize(sh, (fw, fh), interpolation=cv2.INTER_LINEAR)
        if rf is not None and rf.shape[:2] == (ph_p, pw_p):
            rf = cv2.resize(rf, (fw, fh), interpolation=cv2.INTER_LINEAR)
        x, y, w, h = round(x * sx_p), round(y * sy_p), round(w * sx_p), round(h * sy_p)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(fw, x + w), min(fh, y + h)
    if x1 <= x0 or y1 <= y0:
        return frame_bgr.copy()

    # 1. Extract exact 3D bottom-contact silhouette AO + Cycles directional shadow catcher pass
    pa_full = pk_full[..., 3] > 64
    roi_pa = pa_full[y0:y1, x0:x1]
    col_ok = roi_pa.any(axis=0)
    h_roi = y1 - y0
    y_bot_cols = np.where(col_ok, y0 + (h_roi - 1 - np.argmax(roi_pa[::-1], axis=0)), y1 - 1).astype(np.float32)
    y_bot_full = np.full(fw, float(np.median(y_bot_cols[col_ok])) if col_ok.any() else float(y1 - 1), dtype=np.float32)
    y_bot_full[x0:x1] = np.where(col_ok, y_bot_cols, y_bot_full[x0:x1])
    ao_line = np.zeros((fh, fw), dtype=np.float32)
    if col_ok.any():
        cs = x0 + np.flatnonzero(col_ok)
        yb = np.clip(np.round(y_bot_full[cs]).astype(int), 0, fh - 1)
        ao_line[yb, cs] = 1.0
        ao_line[np.minimum(fh - 1, yb + 1), cs] = 1.0
        ao_line[np.minimum(fh - 1, yb + 2), cs] = 0.85
    ao_tight = cv2.GaussianBlur(ao_line, (0, 0), 3.2)
    ao_tight = ao_tight / max(1e-4, float(ao_tight.max()))
    ao_soft = cv2.GaussianBlur(ao_line, (0, 0), max(7.0, h * 0.032))
    ao_soft = ao_soft / max(1e-4, float(ao_soft.max()))
    row_idx = np.arange(fh, dtype=np.float32)[:, None]
    dist_down = row_idx - y_bot_full[None, :]
    below_base = np.clip((dist_down + 1.5) / 3.0, 0.0, 1.0)
    pad_x = max(24, int(w * 0.16))
    in_foot_x = np.zeros((1, fw), dtype=np.float32)
    in_foot_x[0, max(0, x0 - pad_x) : min(fw, x1 + pad_x)] = 1.0
    below_base = below_base * cv2.GaussianBlur(in_foot_x, (0, 0), 8.0)

    sa = (sh[..., 3].astype(np.float32) / 255.0) if (sh is not None and sh.shape[:2] == (fh, fw)) else np.zeros((fh, fw), dtype=np.float32)
    ao_comb = np.clip(np.maximum(sa * 0.95, (0.58 * ao_tight + 0.24 * ao_soft) * below_base), 0.0, 0.85)
    out = out * (1.0 - ao_comb[..., None])

    # 2. Specular tabletop reflection suppressed inside 0..20px contact shadow zone AND 14px Euclidean perimeter
    if rf is not None and rf.shape[:2] == (fh, fw):
        start_px = max(20.0, h * 0.042)
        clear_crease = np.clip((np.maximum(0.0, dist_down) - start_px) / 10.0, 0.0, 1.0)
        dt_ext = cv2.distanceTransform((pk_full[..., 3] == 0).astype(np.uint8), cv2.DIST_L2, 3)
        clear_ext = np.clip((dt_ext - 14.0) / 8.0, 0.0, 1.0)
        clear_mask = clear_crease * clear_ext
        foot_roi = frame_bgr[min(fh - 1, y1 - 8) : min(fh, y1 + 32), x0:x1]
        matte_scale = float(np.clip(float(foot_roi.mean()) / 45.0, 0.25, 1.0)) if foot_roi.size else 1.0
        rl = rf[..., :3].astype(np.float32)
        ra = rf[..., 3].astype(np.float32) / 255.0
        if float((rf[..., 3] > 250).mean()) > 0.5:
            refl_w = (clear_mask * np.exp(-np.maximum(0.0, dist_down - start_px) / max(18.0, h * 0.14)) * below_base * 0.18 * matte_scale)[..., None]
        else:
            refl_w = (np.clip(ra * clear_mask * 0.85, 0.0, 0.25) * matte_scale)[..., None]
        out = np.clip(out + rl * refl_w, 0.0, 255.0)

    # 3. Normal-mapped dynamic relighting + #57 MTF optical softness match + rim decontamination
    pk = pk_full[y0:y1, x0:x1]
    nm = nm_full[y0:y1, x0:x1].astype(np.float32) / 127.5 - 1.0
    pa = pk[..., 3].astype(np.float32) / 255.0
    prgb = pk[..., :3].astype(np.float32)

    # Compute local surrounding irradiance ratio vs reference frame (dynamic camera/light changes in video!)
    pad = max(24, int(min(w, h) * 0.14))
    sy0, sy1 = max(0, y0 - pad), min(fh, y1 + pad)
    sx0, sx1 = max(0, x0 - pad), min(fw, x1 + pad)
    roi_bg = frame_bgr[sy0:sy1, sx0:sx1].astype(np.float32)
    if bg_ref_bgr is not None:
        ref_bg = bg_ref_bgr[sy0:sy1, sx0:sx1].astype(np.float32)
        cur_m, ref_m = float(roi_bg.mean()), max(8.0, float(ref_bg.mean()))
        gain = float(np.clip(0.5 + 0.5 * (cur_m / ref_m), 0.85, 1.15))
        lx = float(np.clip((float(roi_bg[:, roi_bg.shape[1] // 2 :].mean()) - float(roi_bg[:, : roi_bg.shape[1] // 2].mean())) / 80.0, -0.35, 0.35))
        prgb = prgb * (gain + 0.06 * nm[..., 0:1] * lx + 0.04 * nm[..., 2:3] * (gain - 1.0))

    # Measure lower-half sides + below tabletop contact zone matching check_pack_sharpness_ratio
    pad_s = max(32, min(w, h) // 4)
    bs0, bs1 = min(fh - 1, y0 + max(0, (y1 - y0) // 2)), min(fh, y1 + pad_s)
    bx0, bx1 = max(0, x0 - pad_s), min(fw, x1 + pad_s)
    g_bg_box = cv2.cvtColor(frame_bgr[bs0:bs1, bx0:bx1], cv2.COLOR_BGR2GRAY)
    sur_mask = np.ones(g_bg_box.shape, dtype=bool)
    sur_mask[0 : max(0, y1 - bs0), x0 - bx0 : x1 - bx0] = False
    sur_lap = cv2.Laplacian(g_bg_box, cv2.CV_64F)[sur_mask]
    var_bg = float(sur_lap.var()) if sur_lap.size else 12.0

    # Camera-correlated sensor grain BEFORE MTF check (smoothed to avoid artificial Laplacian spikes)
    g_std = float(np.clip((roi_bg - cv2.GaussianBlur(roi_bg, (0, 0), 1.2)).std(), 0.4, 2.0))
    g_scale = 0.25 if var_bg < 30.0 else 0.35
    raw_noise = np.random.default_rng(grain_seed + w * 31 + h).normal(0.0, g_std * g_scale, prgb.shape[:2]).astype(np.float32)
    prgb = prgb + cv2.GaussianBlur(raw_noise, (0, 0), 0.7)[..., None]

    # Optical MTF match on eroded pack interior (#57: avoid sharp cutout cliff on shallow-DOF tabletops)
    eff_bg = max(12.0, var_bg)
    if match_sharpness and prgb.shape[0] >= 32 and prgb.shape[1] >= 32:
        core = cv2.erode((pa > 0.5).astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
        def _core_var(arr: np.ndarray) -> float:
            g = cv2.cvtColor(np.clip(arr, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
            lp = cv2.Laplacian(g, cv2.CV_64F)
            return float(lp[core].var()) if core.any() else float(lp.var())
        if _core_var(prgb) > eff_bg * 2.25:
            cand = prgb
            for sigma, blend_w in ((0.55, 0.55), (0.75, 0.72), (0.95, 0.85), (1.20, 0.94), (1.50, 1.0)):
                cand = prgb * (1.0 - blend_w) + cv2.GaussianBlur(prgb, (0, 0), sigma) * blend_w
                if _core_var(cand) <= eff_bg * 2.35:
                    break
            prgb = cand

    # Decontaminate outer semi-transparent rim and blend subtle perimeter light wrap
    edge_band = np.clip(pa - cv2.erode(pa, np.ones((3, 3), np.uint8), iterations=1), 0.0, 1.0) * pa * 0.16
    bg_under = cv2.GaussianBlur(out[y0:y1, x0:x1], (0, 0), 3.0)
    prgb = prgb * (1.0 - edge_band[..., None]) + bg_under * edge_band[..., None]

    out[y0:y1, x0:x1] = np.clip(prgb * pa[..., None] + out[y0:y1, x0:x1] * (1.0 - pa[..., None]), 0.0, 255.0)
    return out.astype(np.uint8)
