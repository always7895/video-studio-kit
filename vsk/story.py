"""Automated storyboarder, compliance gate, Blender CPU blockout generator, and Edge-TTS dialogue mixer."""
from __future__ import annotations
import json, subprocess, wave
from pathlib import Path
from typing import Any, Mapping, Sequence

DEFAULT_VOICES = ("zh-TW-HsiaoChenNeural", "zh-TW-YunJheNeural", "zh-TW-HsiaoYuNeural")
_BLENDER_TMPL = '''import bpy, json, mathutils, os
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sb, od = json.loads(Path({sb_json!r}).read_text(encoding="utf-8")), Path({out_dir!r}); od.mkdir(parents=True, exist_ok=True)
sc = bpy.context.scene; sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = 4; sc.cycles.use_denoising = False; sc.cycles.max_bounces = 1
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 540, 960, 100; sc.render.image_settings.file_format = "PNG"
bpy.ops.object.select_all(action="SELECT"); bpy.ops.object.delete()
if sc.world is None: sc.world = bpy.data.worlds.new("World")
sc.world.use_nodes = True
if bg := sc.world.node_tree.nodes.get("Background"): bg.inputs[0].default_value = (0.35, 0.35, 0.36, 1.0); bg.inputs[1].default_value = 0.7
bpy.ops.object.light_add(type="SUN", location=(1.5, -1.5, 2.5)); sun = bpy.context.active_object; sun.data.energy = 2.5; sun.rotation_euler = (0.7, 0.0, 0.8)
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, -0.05)); bpy.context.active_object.scale = (2.2, 1.4, 0.1)
bpy.ops.mesh.primitive_cube_add(size=0.14, location=(0.28, -0.15, 0.09)); bpy.context.active_object.scale = (0.8, 0.5, 1.4)
bpy.ops.mesh.primitive_cylinder_add(radius=0.045, depth=0.14, location=(-0.18, -0.08, 0.07))
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.12, location=(-0.55, 0.55, 0.55)); bpy.ops.mesh.primitive_uv_sphere_add(radius=0.12, location=(0.45, 0.45, 0.52))
cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam")); sc.collection.objects.link(cam); sc.camera = cam
for shot in sb["shots"]:
    p, t = shot.get("camera_pos", [0.0, -1.65, 0.42]), shot.get("camera_target", [0.0, 0.0, 0.18])
    cam.location = mathutils.Vector(p); cam.rotation_euler = (mathutils.Vector(t) - cam.location).to_track_quat("-Z", "Y").to_euler(); cam.data.lens = float(shot.get("lens_mm", 35.0))
    sc.render.filepath = str(od / f"{{shot['id']}}_blockout.png"); bpy.ops.render.render(write_still=True)
print("BLOCKOUT_DONE:", len(sb["shots"]))
'''

def compliance_scan(texts: Mapping[str, Any], forbidden_terms: Sequence[str] = (), unknown_attrs: Sequence[str] = ()) -> list[dict]:
    """Scan all copy, dialogue, specs, and prompts against forbidden claims and unknown attributes (NFKC-normalized)."""
    from .invariants import nfkc_normalize
    bad = [(str(t), "forbidden") for t in forbidden_terms if str(t).strip()] + [(str(u), "unknown_attr") for u in unknown_attrs if str(u).strip()]
    hits = []
    for field, raw in texts.items():
        hay = json.dumps(raw, ensure_ascii=False) if not isinstance(raw, str) else raw; low = nfkc_normalize(hay)
        for term, kind in bad:
            if (nt := nfkc_normalize(term)) and nt in low: hits.append({"field": field, "term": term, "kind": kind, "excerpt": hay[:120]})
    return hits

def _drama_shots(brief: dict, blueprint: dict) -> list[dict]:
    prod = brief.get("product_name", brief.get("title", "Product"))
    theme = ", ".join(brief.get("theme_colors", ["warm wood", "crisp daylight"]))
    scene = brief.get("props_bible", {}).get("setting", "modern sunlit desk table")
    chars = brief.get("characters") or []; c0 = chars[0]["id"] if chars else "C01"; c1 = chars[1]["id"] if len(chars) > 1 else c0
    specs = brief.get("specs_cards") or [f"{prod}"]; macro = brief.get("sensory_macro", "sunlit ultra-macro swirling botanical drink with crystal ice")
    lines = brief.get("dialogue") or [{"speaker": c1, "line": "Wait, is that actually your drink?", "pause_before_s": 0.2}, {"speaker": c0, "line": f"Take a closer look, this is {prod}.", "pause_before_s": 0.45}, {"speaker": c1, "line": "Send me that link right now.", "pause_before_s": 0.4}]
    tr = blueprint.get("recommended_transitions") or ["whip_right", "zoom_punch", "flash_white"]; dur = float(brief.get("duration", 45.0)); end_s = min(2.4, float(brief.get("endcard_s", 2.2)))
    acts = [("S01", 2.5, "hook_conflict", c1, lines[0], "cut", f"Locked-off medium-close at {scene}, {theme}, {c1} reaches for glass in mid-action", "hand reaches cup", "hand holds cup"),
            ("S02", 4.5, "ots_back_vo", c1, lines[min(1, len(lines)-1)], tr[0], f"Locked-off OTS behind {c0} toward {c1} closed-mouth reaction, {scene}, {theme}", "hand holds cup", "eye contact"),
            ("S03", 5.5, "ots_back_vo", c0, lines[min(2, len(lines)-1)] if len(lines)>2 else "", tr[1%len(tr)], f"Locked-off reverse two-shot {c0} smiling over shoulder in {scene}, {theme}", "eye contact", "pour begins"),
            ("S04", 5.5, "macro_proof", None, "", tr[2%len(tr)], f"No-face extreme macro sensory reveal: {macro}, crisp studio lighting", "pour begins", "full swirl"),
            ("S05", 6.0, "macro_spec", None, "", "crossfade", f"No-face crystal texture macro hero pour, rich condensation on glass, {theme}", "full swirl", "cup settled"),
            ("S06", 7.0, "reaction_closed_mouth", c1, lines[min(3, len(lines)-1)] if len(lines)>3 else "", tr[0], f"Locked-off two-shot in {scene}, {c1} nodding with closed mouth holding glass, calm smile", "cup settled", "agreement nod"),
            ("S07", round(max(4.0, dur-2.5-4.5-5.5-5.5-6.0-7.0-5.5-end_s), 3), "ots_conversion", c0, lines[min(4, len(lines)-1)] if len(lines)>4 else "", "crossfade", f"Locked-off wide desk shot in {scene}, clear open tabletop space on right side for hero product", "agreement nod", "clean desk right"),
            ("S08", 5.5, "table_lock", None, "", "cut", f"Locked-off tripod 45-degree clean tabletop at {scene}, left cup resting calmly, clear surface on right, static background", "clean desk right", "tabletop ready")]
    shots = []
    for idx, (sid, sdur, cam, spk, dl, trans, prompt, pe, ns) in enumerate(acts):
        row: dict[str, Any] = {"id": sid, "src": brief.get("shot_sources", {}).get(sid, f"clips/{sid}.mp4"), "dur": sdur, "in": 0.2, "zoom": 1.0 if idx in (0, 6, 7) else 1.02, "camera_framing": cam, "transition": "cut" if idx >= 6 else trans, "prev_end_state": pe, "next_start_state": ns, "prompt": prompt}
        if isinstance(dl, dict) and dl.get("line"): row["dialogue"] = dl
        elif isinstance(dl, str) and dl: row["dialogue"] = {"speaker": spk, "line": dl, "pause_before_s": 0.4}
        if idx in (3, 4) and specs and (sp_txt := specs[idx - 3] if idx - 3 < len(specs) else ""): row["text"] = [{"text": sp_txt, "at": 0.4, "kind": "spec", "size": 52, "anchor": 0.18}]
        if idx == 0 and brief.get("hook"): row["text"] = [{"text": brief["hook"], "at": 0.0, "kind": "hook_banner", "size": 56, "anchor": 0.16}]
        shots.append(row)
    ep = {"id": "S09", "src": shots[-1]["src"], "dur": end_s, "in": 1.0, "zoom": 1.0, "transition": "cut", "prev_end_state": "tabletop ready", "next_start_state": "hero pack landed",
          "text": [{"text": brief.get("endcard_text", prod), "at": 0.1, "kind": "spec", "size": 50, "anchor": 0.15}]}
    if pack := brief.get("pack"): ep["pack"] = pack
    return shots + [ep]

def generate_storyboard(brief: dict, *, blueprint: dict | None = None, mode: str = "drama", out_dir: str | Path | None = None) -> dict:
    """Build a compliant storyboard, prompts deck, render manifest, and Blender CPU blockout script."""
    shots = brief.get("shots") or (_drama_shots(brief, blueprint or {}) if mode == "drama" else [])
    if not shots: raise ValueError("brief requires shots for sensory mode or drama parameters")
    for i, s in enumerate(shots):
        if s.get("pack") or (i + 1 < len(shots) and shots[i + 1].get("pack")): s["transition"] = "cut"
    if hits := compliance_scan({"hook": brief.get("hook", ""), "why_buy": brief.get("why_buy", ""), "specs": brief.get("specs_cards", []), "dialogue": brief.get("dialogue", []), "shots": [s.get("prompt", "") for s in shots] + [s.get("dialogue", "") for s in shots]}, brief.get("forbidden_terms", ()), brief.get("unknown_attrs", ())):
        raise ValueError(f"Compliance scan failed: {hits[0]}")
    tot = round(sum(float(s["dur"]) for s in shots), 3)
    sb = {"schema_version": 2, "id": brief.get("id", "film_01"), "mode": mode, "title": brief.get("title", "Untitled"), "product_name": brief.get("product_name", ""), "duration": tot, "why_buy": brief.get("why_buy", ""), "characters": brief.get("characters", []), "props_bible": brief.get("props_bible", {}), "shots": shots, "compliance_violations": [], "disposition": "HOLD"}
    manifest = {"duration": tot, "beat_snap": bool(brief.get("beat_snap", True)), **({"font": brief["font"]} if brief.get("font") else {}),
                "shots": [{k: v for k, v in s.items() if k in {"id","src","dur","in","speed","zoom","zoom_end","crop_x","crop_y","pack","product_in_shot","text","reveal","reveal_s","transition","transition_frames"}} for s in shots], "audio": brief.get("audio", {})}
    if out_dir is not None:
        od = Path(out_dir); od.mkdir(parents=True, exist_ok=True); (sb_p := od / "storyboard.json").write_text(json.dumps(sb, indent=2, ensure_ascii=False), encoding="utf-8")
        (od / "render_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        (od / "prompts.json").write_text(json.dumps([{"id": s["id"], "dur": s["dur"], "camera": s.get("camera_framing"), "prompt": s.get("prompt", "")} for s in shots if "prompt" in s], indent=2, ensure_ascii=False), encoding="utf-8")
        lines = [f"# {sb['title']} ({sb['id']}, {tot}s, HOLD)", "", f"- Why Buy: {sb['why_buy']}", "", "| Shot | Dur | Framing | Transition | Continuity | Dialogue / Spec |", "|---|---:|---|---|---|---|"]
        for s in shots: lines.append(f"| {s['id']} | {s['dur']}s | {s.get('camera_framing', '')} | {s.get('transition', 'cut')} | {s.get('prev_end_state', '')} -> {s.get('next_start_state', '')} | {s.get('dialogue', {}).get('line', '') if isinstance(s.get('dialogue'), dict) else ''} |")
        (od / "STORYBOARD.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (od / "blockout_blender.py").write_text(_BLENDER_TMPL.format(sb_json=str(sb_p), out_dir=str(od / "blockout")), encoding="utf-8")
    return {"storyboard": sb, "manifest": manifest}

def _default_tts(text: str, voice: str, rate: str, mp3_path: Path) -> None:
    import asyncio, edge_tts, time
    for idx, cand in enumerate((voice, voice, DEFAULT_VOICES[0])):
        try: asyncio.run(edge_tts.Communicate(text, cand, **({"rate": rate} if rate and rate != "+0%" else {})).save(str(mp3_path))); return
        except Exception as exc: err = exc; time.sleep(0.6 * (idx + 1))
    raise err

def synthesize_dialogue(storyboard_path: str | Path, out_dir: str | Path, *, voice_map: Mapping[str, str] | None = None, ffmpeg: str = "ffmpeg", tts_runner=None) -> dict:
    """Synthesize locked per-speaker dialogue WAVs and wire timed voice + subtitles into render_manifest.json."""
    sb_p, od = Path(storyboard_path), Path(out_dir); sb = json.loads(sb_p.read_text(encoding="utf-8")); od.mkdir(parents=True, exist_ok=True); voices = dict(voice_map or {})
    for idx, ch in enumerate(sb.get("characters", [])): voices.setdefault(ch["id"], ch.get("voice") or DEFAULT_VOICES[idx % len(DEFAULT_VOICES)])
    man_p = sb_p.parent / "render_manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8")) if man_p.is_file() else {"duration": sb["duration"], "shots": []}
    runner, t_cur, vtracks, warns = tts_runner or _default_tts, 0.0, [], []
    for shot, mshot in zip(sb["shots"], man["shots"]):
        sdur = float(shot["dur"])
        if isinstance(dl := shot.get("dialogue"), dict) and dl.get("line"):
            spk, pause = dl.get("speaker", "C01"), max(0.0, float(dl.get("pause_before_s", 0.4)))
            raw_p, wav_p = od / f"{shot['id']}_{spk}.mp3", od / f"{shot['id']}_{spk}.wav"
            runner(dl["line"], voices.get(spk, DEFAULT_VOICES[0]), dl.get("rate", "+0%"), raw_p)
            if wav_p != raw_p and raw_p.is_file() and not wav_p.is_file(): subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(raw_p), "-ar", "48000", "-ac", "1", "-af", "highpass=f=80", str(wav_p)], check=True)
            with wave.open(str(wav_p), "rb") as w: vdur = round(w.getnframes() / float(w.getframerate() or 48000), 3)
            if pause + vdur > sdur - 0.15: warns.append(f"{shot['id']}: voice {vdur}s + pause {pause}s nears shot dur {sdur}s")
            rel = str(wav_p.resolve().relative_to(man_p.parent.resolve())).replace("\\", "/") if wav_p.resolve().is_relative_to(man_p.parent.resolve()) else str(wav_p).replace("\\", "/")
            vtracks.append({"path": rel, "at": round(t_cur + pause, 3), "dur": vdur, "gain_db": float(dl.get("gain_db", 0.0)), "speaker": spk})
            mshot["text"] = [t for t in mshot.get("text", []) if t.get("kind") != "subtitle"] + [{"text": dl["line"], "at": pause, "until": round(pause + vdur + 0.15, 3), "kind": "subtitle", "size": 46, "anchor": 0.80}]
        t_cur += sdur
    man.setdefault("audio", {})["voice"] = vtracks; man_p.write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"voices_used": voices, "tracks": vtracks, "warnings": warns, "render_manifest": str(man_p), "disposition": "HOLD"}
