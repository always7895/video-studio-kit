"""End-to-end viral film orchestration pipeline (`crawl -> story -> tts -> blockout -> assemble -> qa -> publish HOLD`)."""
from __future__ import annotations
import json, shutil, subprocess
from pathlib import Path
from typing import Sequence
import yaml
from .cloud import GPUS, build_race_bundle
from .crawl import analyze_viral_video, crawl_viral_trends, recommend_blueprint
from .post.engine import assemble_viral_film
from .publish import prepare_publish_bundle
from .qa.engine import viral_audit
from .story import generate_storyboard, synthesize_dialogue

def _load_brief(path: str | Path) -> dict:
    p = Path(path)
    raw = p.read_text(encoding="utf-8-sig")
    data = json.loads(raw) if p.suffix.lower() == ".json" else yaml.safe_load(raw)
    if not isinstance(data, dict):
        raise ValueError(f"Brief must decode to a mapping: {path}")
    return data

def run_viral_pipeline(
    brief_path: str | Path,
    out_dir: str | Path,
    *,
    crawl_query: str | None = None,
    sample_videos: Sequence[str | Path] = (),
    platforms: Sequence[str] = ("youtube", "instagram", "tiktok"),
    clips_dir: str | Path | None = None,
    run_tts: bool = False,
    run_blender: bool = False,
    blender_exe: str = "blender",
    ffmpeg: str | None = None,
    root: str | Path | None = None,
) -> dict:
    """Orchestrate crawl, storyboard, TTS, blockout, assembly, QA, and HOLD publish prep in one run."""
    brief, od = _load_brief(brief_path), Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    crawl_rep = crawl_viral_trends(crawl_query, out_path=od / "crawl_report.json") if crawl_query else None
    samples = [analyze_viral_video(v, ffmpeg=ffmpeg or "ffmpeg") for v in sample_videos]
    bp = recommend_blueprint(crawl_rep, samples)
    (od / "blueprint.json").write_text(json.dumps(bp, indent=2, ensure_ascii=False), encoding="utf-8")
    built = generate_storyboard(brief, blueprint=bp, mode=brief.get("mode", "drama"), out_dir=od)
    tts_rep = synthesize_dialogue(od / "storyboard.json", od / "voice", ffmpeg=ffmpeg or "ffmpeg") if run_tts else None
    if run_blender:
        subprocess.run([blender_exe, "--background", "--python", str(od / "blockout_blender.py")], check=True)
    man_p = od / "render_manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    if clips_dir is not None:
        base_clips = Path(clips_dir)
        for s in man["shots"]:
            if not (od / s["src"]).is_file() and (cand := base_clips / Path(s["src"]).name).is_file():
                dst = od / s["src"]; dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(cand, dst)
    missing = sorted({s["src"] for s in man["shots"] if not (od / s["src"]).is_file()})
    state: dict = {"brief_id": built["storyboard"]["id"], "stage": "storyboard_ready", "missing_clips": missing,
                   "tts": bool(tts_rep), "blueprint": bp, "disposition": "HOLD"}
    if not missing:
        vid_p = od / f"{built['storyboard']['id']}_HOLD.mp4"
        if vid_p.exists(): vid_p.unlink()
        asm = assemble_viral_film(man_p, vid_p, ffmpeg=ffmpeg)
        qa = viral_audit(vid_p, man_p, od / "qa", ffmpeg=ffmpeg)
        meta = {**(brief.get("publish") or {}), "title": brief.get("title", built["storyboard"]["id"]), "attribution": brief.get("attribution", "")}
        pub = prepare_publish_bundle(vid_p, meta, platforms, od / "publish", qa_report_path=od / "qa/qa_report.json", forbidden_terms=brief.get("forbidden_terms", ()))
        state.update({"stage": "assembled_qa_publish_ready", "video": str(vid_p), "assembly": asm, "qa_flags": qa["flags"], "publish_bundle": str(od / "publish/publish_bundle.json")})
    elif brief.get("drive_root"):
        race_spec = {"job": built["storyboard"]["id"], "shots": [{"id": s["id"], "prompt": s.get("prompt", ""), "image": s.get("ref_image", f"{s['id']}.png")} for s in built["storyboard"]["shots"] if s.get("prompt")]}
        state["race_bundle"] = build_race_bundle(od / "cloud_race", race_spec, brief["drive_root"], GPUS, root=root)
    (od / "pipeline_state.json").write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    return state
