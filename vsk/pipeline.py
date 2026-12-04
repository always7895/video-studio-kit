"""Zero-to-one viral film orchestration pipeline (crawl -> screenplay -> auto_produce -> assemble -> judge -> HOLD publish)."""
from __future__ import annotations

import json, math, shutil, subprocess, wave
from pathlib import Path
from typing import Sequence
import yaml

from .cloud import GPUS, build_race_bundle
from .crawl import analyze_viral_video, crawl_viral_trends, recommend_blueprint
from .gemini_web import build_gemini_carbon_audit_prompt, build_gemini_screenplay_task, build_gemini_video_judge_prompt, run_gemini_web
from .jianying import export_jianying_draft
from .post.engine import assemble_viral_film
from .publish import prepare_publish_bundle
from .qa.engine import viral_audit
from .recipes import CHANNEL_PRESETS
from .story import generate_storyboard, synthesize_dialogue
from .studio import hollywood_screenplay, master_music_brief, viral_judge

def _load_brief(path: str | Path) -> dict:
    raw = (p := Path(path)).read_text(encoding="utf-8-sig")
    data = json.loads(raw) if p.suffix.lower() == ".json" else yaml.safe_load(raw)
    if not isinstance(data, dict): raise ValueError(f"Brief must decode to a mapping: {path}")
    return data

def _auto_synth_plate(out_mp4: Path, shot: dict, idx: int, size: tuple[int, int], ffmpeg: str) -> None:
    import numpy as np; from .motion import _encode_frames, _table_backdrop, render_science_viz_clip
    w, h = size; dur = max(1.0, float(shot.get("dur", 2.5)) + 0.25); out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if shot.get("pack"):
        n_fr, base = max(2, int(round(dur * 24))), _table_backdrop(w, h, (205, 198, 188), (150, 142, 132), grid_step=0)
        bx, by, bw, bh = [int(v) for v in shot["pack"]["box"]]; top_y = max(120, by - 40)
        def _gen():
            for fi in range(n_fr):
                fr = base.copy(); sh = int(round(12 * math.sin(fi * 0.22)))
                fr[:top_y] = np.clip(fr[:top_y].astype(np.int16) + sh, 0, 255).astype(np.uint8)
                fr[by:by+bh, max(0, bx-20):min(w, bx+bw+20)] = base[by:by+bh, max(0, bx-20):min(w, bx+bw+20)]
                yield fr
        _encode_frames(_gen(), out_mp4, w, h, 24, ffmpeg)
    else:
        render_science_viz_clip(str(shot.get("id", f"S{idx+1:02d}")), str(shot.get("recipe", "story beat")), out_mp4, mode="wave" if idx % 2 else "chladni", size=(w, h), dur_s=dur, ffmpeg=ffmpeg)

def _auto_soft_bgm(out_wav: Path, dur_s: float) -> Path:
    import numpy as np
    sr, n = 48000, int(round((dur_s + 2.0) * 48000)); t = np.arange(n, dtype=np.float32) / sr; out_wav.parent.mkdir(parents=True, exist_ok=True)
    raw = np.random.default_rng(42).normal(0.0, 1.0, n).astype(np.float32); k = np.hanning(35).astype(np.float32); k /= k.sum()
    pad = np.convolve(np.convolve(raw, k, mode="same"), k, mode="same")
    sig = (0.28 * pad / max(1e-4, float(np.std(pad))) * 0.08 + 0.015 * np.sin(2 * math.pi * 220.0 * t)) * (0.78 + 0.22 * np.maximum(0.0, np.sin(2 * math.pi * 1.5 * t)) ** 6)
    pcm = np.repeat(np.clip(sig * 32767.0, -32767.0, 32767.0).astype("<i2")[:, None], 2, axis=1)
    with wave.open(str(out_wav), "wb") as wf: wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes(pcm.tobytes())
    return out_wav

def run_viral_pipeline(
    brief_path: str | Path, out_dir: str | Path, *, crawl_query: str | None = None, sample_videos: Sequence[str | Path] = (),
    platforms: Sequence[str] = ("youtube", "instagram", "tiktok"), clips_dir: str | Path | None = None, run_tts: bool = False,
    run_blender: bool = False, emit_gemini_review: bool = True, auto_produce: bool = False, blender_exe: str = "blender",
    ffmpeg: str | None = None, root: str | Path | None = None,
) -> dict:
    """Orchestrate crawl, Hollywood screenplay, optional zero-to-one auto_produce, assembly, viral judge, JianYing & HOLD publish."""
    from .post.master import ffmpeg_exe
    brief, od = _load_brief(brief_path), Path(out_dir); od.mkdir(parents=True, exist_ok=True)
    ch = str(brief.get("channel") or ("workplace_drama" if brief.get("mode") == "drama" else "product_ad"))
    if not brief.get("shots") and ch in CHANNEL_PRESETS:
        brief = {**hollywood_screenplay(ch, str(brief.get("topic") or brief.get("title") or brief.get("id") or "Viral Story"), duration_s=brief.get("duration"), hook=brief.get("hook"), thesis=brief.get("core_thesis") or brief.get("why_buy"), characters=brief.get("characters"), sources=brief.get("sources"), product_name=brief.get("product_name"), aspect=brief.get("aspect"), forbidden_terms=brief.get("forbidden_terms", ())), **brief}
    crawl_rep = crawl_viral_trends(crawl_query, out_path=od / "crawl_report.json") if crawl_query else None
    bp = recommend_blueprint(crawl_rep, [analyze_viral_video(v, ffmpeg=ffmpeg or "ffmpeg") for v in sample_videos])
    (od / "blueprint.json").write_text(json.dumps(bp, indent=2, ensure_ascii=False), encoding="utf-8")
    music_brief = master_music_brief(ch if ch in CHANNEL_PRESETS else "product_ad", duration_s=brief.get("duration"))
    (od / "music_brief.json").write_text(json.dumps(music_brief, indent=2, ensure_ascii=False), encoding="utf-8")
    built = generate_storyboard(brief, blueprint=bp, mode=str(brief.get("mode") or ("drama" if ch == "workplace_drama" or CHANNEL_PRESETS.get(ch, {}).get("dialogue_mode") == "synced_on_camera" else "sensory")), out_dir=od)
    tts_rep = synthesize_dialogue(od / "storyboard.json", od / "voice", ffmpeg=ffmpeg or "ffmpeg") if run_tts else None
    if run_blender: subprocess.run([blender_exe, "--background", "--python", str(od / "blockout_blender.py")], check=True)
    man_p = od / "render_manifest.json"; man = json.loads(man_p.read_text(encoding="utf-8"))
    if clips_dir is not None:
        base_clips = Path(clips_dir)
        for s in man["shots"]:
            if not (od / s["src"]).is_file() and (cand := base_clips / Path(s["src"]).name).is_file():
                (dst := od / s["src"]).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(cand, dst)
    if auto_produce:
        exe = ffmpeg or ffmpeg_exe(); sz = tuple(brief.get("size", [1080, 1920])[:2])
        man.setdefault("width", sz[0]); man.setdefault("height", sz[1])
        for idx, s in enumerate(man["shots"]):
            if s.get("src") and not (od / s["src"]).is_file(): _auto_synth_plate(od / s["src"], s, idx, (int(sz[0]), int(sz[1])), exe)
        aud = man.setdefault("audio", {})
        if not aud.get("bgm") or not (od / aud["bgm"]).is_file():
            _auto_soft_bgm(od / "audio/auto_bgm.wav", float(man.get("duration", 30.0)))
            aud.update({"bgm": "audio/auto_bgm.wav", "bgm_in": 0.0, "bgm_dur": float(man.get("duration", 30.0)), "soft_profile": True})
        man_p.write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
    missing = sorted({s.get("src", f"clips/{s.get('id', 'S01')}.mp4") for s in man["shots"] if not s.get("src") or not (od / s["src"]).is_file()})
    state: dict = {"brief_id": built["storyboard"]["id"], "channel": ch, "stage": "storyboard_ready", "missing_clips": missing, "tts": bool(tts_rep), "blueprint": bp, "music_brief": music_brief, "disposition": "HOLD"}
    if not missing:
        vid_p = od / f"{built['storyboard']['id']}_HOLD.mp4"; vid_p.unlink(missing_ok=True)
        asm = assemble_viral_film(man_p, vid_p, ffmpeg=ffmpeg); qa = viral_audit(vid_p, man_p, od / "qa", ffmpeg=ffmpeg, spec={"width": int(man.get("width", 1080)), "height": int(man.get("height", 1920))})
        judge = viral_judge(vid_p, man_p, storyboard=built["storyboard"], brief=brief, channel=ch, forbidden_terms=brief.get("forbidden_terms", ()), ffmpeg=ffmpeg or "ffmpeg")
        (od / "judge_report.json").write_text(json.dumps(judge, indent=2, ensure_ascii=False), encoding="utf-8")
        jy = export_jianying_draft(man_p, od / "jianying_draft")
        meta = {**(brief.get("publish") or {}), "title": brief.get("title", built["storyboard"]["id"]), "attribution": brief.get("attribution", "")}
        prepare_publish_bundle(vid_p, meta, platforms, od / "publish", qa_report_path=od / "qa/qa_report.json", forbidden_terms=brief.get("forbidden_terms", ()))
        state.update({"stage": "assembled_qa_publish_ready", "video": str(vid_p), "assembly": asm, "qa_flags": qa["flags"], "judge": judge, "jianying": jy, "publish_bundle": str(od / "publish/publish_bundle.json")})
        if emit_gemini_review:
            state["gemini_chat_judge"] = run_gemini_web(mode="chat", prompt=build_gemini_video_judge_prompt([vid_p.name], json.dumps({"qa": qa["flags"], "judge": judge["overall_100"]}, ensure_ascii=False), ch), attachments=[vid_p], out_dir=od / "gemini_web", dry_run=True)
            state["gemini_task_audit"] = run_gemini_web(mode="task", prompt=build_gemini_carbon_audit_prompt(built["storyboard"]["id"], json.dumps(judge, ensure_ascii=False)), out_dir=od / "gemini_web", dry_run=True)
    else:
        judge = viral_judge(manifest_path=man_p, storyboard=built["storyboard"], brief=brief, channel=ch, forbidden_terms=brief.get("forbidden_terms", ()))
        (od / "judge_report.json").write_text(json.dumps(judge, indent=2, ensure_ascii=False), encoding="utf-8"); state["judge"] = judge
        if emit_gemini_review: state["gemini_task_screenplay"] = run_gemini_web(mode="task", prompt=build_gemini_screenplay_task(brief), out_dir=od / "gemini_web", dry_run=True)
        if brief.get("drive_root"):
            race_spec = {"job": built["storyboard"]["id"], "shots": [{"id": s["id"], "prompt": s.get("prompt", ""), "image": s.get("ref_image", f"{s['id']}.png")} for s in built["storyboard"]["shots"] if s.get("prompt")]}
            state["race_bundle"] = build_race_bundle(od / "cloud_race", race_spec, brief["drive_root"], GPUS, root=root)
    (od / "pipeline_state.json").write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    return state
