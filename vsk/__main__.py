"""Command line: ``doctor``, ``projects``, ``build``, ``qa``, ``post``, ``cloud``, ``crawl``, ``story``, ``publish``, ``recipes``, ``motion``, ``gate``, ``jianying``, ``studio``, ``gemini``, ``mcp``, ``run``."""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
from .core import ConfigError, build_project, doctor, list_projects, load_project, load_qa
from .core.config import _root

def _guard_out(out: str, root: str | None) -> Path:
    target, repo = Path(out).expanduser().resolve(), _root(root)
    if target == repo or repo in target.parents: raise ConfigError("--out must be outside the repository (it would be version-controlled)")
    return target

def _calibrate(args) -> int:
    from .qa.engine import InsufficientSamples, backend_from_project, embeddings_from_faces_dir, make_backend, recommend_threshold, scores_from_embeddings
    if bool(args.scores) == bool(args.faces): raise ConfigError("give exactly one of --scores (JSON) or --faces (folder)")
    try:
        if args.scores: d = json.loads(Path(args.scores).read_text(encoding="utf-8")); pos, neg = d["positive"], d["negative"]
        else:
            name = args.backend or (backend_from_project(load_project(args.project, root=args.root)) if args.project else "insightface")
            by_p, sk = embeddings_from_faces_dir(make_backend(name), args.faces)
            if sk: print(f"skipped {sk} image(s)", file=sys.stderr)
            pos, neg = scores_from_embeddings(by_p)
        print(json.dumps(recommend_threshold(pos, neg, max_fpr=args.max_fpr), indent=2)); return 0
    except InsufficientSamples as exc: print(f"refused: {exc}", file=sys.stderr); return 3
    except (KeyError, TypeError, json.JSONDecodeError) as exc: raise ConfigError(f"invalid scores input: {exc!r}") from exc
    except (ValueError, OSError) as exc: raise ConfigError(str(exc)) from exc

def _run(a) -> int:
    jp = lambda x: print(json.dumps(x, indent=2, ensure_ascii=False))
    if a.cmd == "doctor": jp(doctor(root=a.root))
    elif a.cmd == "projects": print("\n".join(list_projects(root=a.root)))
    elif a.cmd == "qa" and a.qa_cmd == "calibrate-face": return _calibrate(a)
    elif a.cmd == "qa": from .qa.engine import viral_audit; r = viral_audit(a.video, a.manifest, a.out, spec=load_qa(root=a.root)["profiles"]["standard"].get("viral")); jp({k: r[k] for k in ("flags", "artifacts", "disposition")})
    elif a.cmd == "post": from .post.engine import assemble_viral_film; r = assemble_viral_film(a.manifest, a.output); jp({k: r[k] for k in ("output", "frames", "beats_used", "audio", "disposition")})
    elif a.cmd == "cloud": from .cloud import GPUS, build_race_bundle; jp(build_race_bundle(_guard_out(a.out, a.root), a.job, a.drive_root, tuple(g.strip().upper() for g in a.gpus.split(",")) if a.gpus else GPUS, root=a.root))
    elif a.cmd == "crawl" and a.crawl_cmd == "search": from .crawl import crawl_viral_trends; jp(crawl_viral_trends(a.query, platforms=a.platforms.split(","), limit=a.limit, out_path=_guard_out(a.out, a.root) if a.out else None))
    elif a.cmd == "crawl": from .crawl import analyze_viral_video; jp(analyze_viral_video(a.video))
    elif a.cmd == "story" and a.story_cmd == "plan": from .pipeline import _load_brief; from .story import generate_storyboard; res = generate_storyboard(_load_brief(a.brief), mode=a.mode, out_dir=_guard_out(a.out, a.root)); jp({"id": res["storyboard"]["id"], "duration": res["storyboard"]["duration"], "shots": len(res["storyboard"]["shots"]), "disposition": "HOLD"})
    elif a.cmd == "story": from .story import synthesize_dialogue; jp(synthesize_dialogue(a.storyboard, _guard_out(a.out, a.root)))
    elif a.cmd == "publish" and a.pub_cmd == "prepare": from .publish import prepare_publish_bundle; jp(prepare_publish_bundle(a.video, json.loads(Path(a.meta).read_text(encoding="utf-8")), a.platforms.split(","), _guard_out(a.out, a.root), qa_report_path=a.qa))
    elif a.cmd == "publish": from .publish import execute_publish_bundle; jp(execute_publish_bundle(a.bundle, execute=a.execute, approved_by=a.approved_by, approval_sha=a.approval_sha))
    elif a.cmd == "recipes": from .recipes import list_channels, list_recipes; jp({"channels": list_channels(), "recipes": list_recipes(a.channel)})
    elif a.cmd == "motion":
        from .motion import render_collage_broll_clip, render_science_viz_clip
        op, sz = _guard_out(a.out, a.root), (1080, 1920) if a.aspect == "9:16" else (1920, 1080)
        res = render_collage_broll_clip(a.title, a.bullets or [a.title], op, size=sz, dur_s=a.dur) if a.kind == "collage" else render_science_viz_clip(a.title, a.metric or "Harmonic Mode", op, size=sz, dur_s=a.dur)
        jp({"output": str(res), "disposition": "HOLD"})
    elif a.cmd == "gate":
        from .gates import gate_image, gate_plan, gate_video, gate_whitemodel
        if a.gate_cmd == "plan": jp(gate_plan(json.loads(Path(a.input).read_text(encoding="utf-8"))))
        elif a.gate_cmd == "whitemodel": jp(gate_whitemodel(json.loads(Path(a.input).read_text(encoding="utf-8"))))
        elif a.gate_cmd == "image": jp(gate_image(a.input))
        else: jp(gate_video(a.input, manifest_path=a.manifest))
    elif a.cmd == "jianying": from .jianying import export_jianying_draft; jp(export_jianying_draft(a.manifest, _guard_out(a.out, a.root)))
    elif a.cmd == "mcp": from .mcp_server import serve_stdio; return serve_stdio()
    elif a.cmd == "studio":
        from .studio import hollywood_screenplay, master_music_brief, viral_judge
        if a.studio_cmd == "screenplay":
            res = hollywood_screenplay(a.channel, a.topic, duration_s=a.dur, hook=a.hook, product_name=a.product)
            if a.out: (op := _guard_out(a.out, a.root)).parent.mkdir(parents=True, exist_ok=True); op.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            jp(res)
        elif a.studio_cmd == "music": jp(master_music_brief(a.channel, mood=a.mood, duration_s=a.dur))
        else: jp(viral_judge(a.video, a.manifest, storyboard=json.loads(Path(a.storyboard).read_text(encoding="utf-8")) if a.storyboard else None, channel=a.channel))
    elif a.cmd == "gemini":
        from .gemini_web import build_gemini_carbon_audit_prompt, build_gemini_screenplay_task, build_gemini_video_judge_prompt, run_gemini_web
        pt = a.prompt or ""
        if not pt and a.brief:
            b = json.loads(Path(a.brief).read_text(encoding="utf-8"))
            pt = build_gemini_screenplay_task(b) if a.gem_cmd == "task" else build_gemini_video_judge_prompt([b.get("title", "cut")], "", b.get("channel", "workplace_drama"))
        jp(run_gemini_web(mode=a.gem_cmd, reasoning_level=a.reasoning_level, prompt=pt or build_gemini_carbon_audit_prompt("Studio Audit", "Manual run"), attachments=a.attachments or (), out_dir=_guard_out(a.out, a.root), task_space=a.task_space, dry_run=not a.execute))
    elif a.cmd == "run": from .pipeline import run_viral_pipeline; jp(run_viral_pipeline(a.brief, _guard_out(a.out, a.root), crawl_query=a.crawl_query, platforms=a.platforms.split(","), clips_dir=a.clips_dir, run_tts=a.tts, run_blender=a.blender, auto_produce=a.auto))
    else:
        od = _guard_out(a.out, a.root) if a.out else None
        for name, g in build_project(a.project, root=a.root).items():
            print(f"{name}: {len(g)} nodes")
            if od: od.mkdir(parents=True, exist_ok=True); json.dump(g, (od / f"{a.project}_{name}.api.json").open("x", encoding="utf-8"), indent=2)
    return 0

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vsk", description=__doc__); ap.add_argument("--root"); ap.add_argument("--local-config"); ap.add_argument("--projects-dir")
    sub = ap.add_subparsers(dest="cmd", required=True); sub.add_parser("doctor"); sub.add_parser("projects")
    b = sub.add_parser("build"); b.add_argument("project"); b.add_argument("--out")
    q = sub.add_parser("qa").add_subparsers(dest="qa_cmd", required=True); c = q.add_parser("calibrate-face")
    c.add_argument("--backend", choices=["insightface", "yunet_sface"]); c.add_argument("--project"); c.add_argument("--faces"); c.add_argument("--scores"); c.add_argument("--max-fpr", type=float, default=0.01)
    v = q.add_parser("viral"); v.add_argument("video"); v.add_argument("--manifest"); v.add_argument("--out")
    p = sub.add_parser("post").add_subparsers(dest="post_cmd", required=True).add_parser("assemble"); p.add_argument("manifest"); p.add_argument("output")
    r = sub.add_parser("cloud").add_subparsers(dest="cloud_cmd", required=True).add_parser("race"); r.add_argument("--job", required=True); r.add_argument("--out", required=True); r.add_argument("--drive-root", default="/content/drive/MyDrive/vsk"); r.add_argument("--gpus")
    cr = sub.add_parser("crawl").add_subparsers(dest="crawl_cmd", required=True)
    cs = cr.add_parser("search"); cs.add_argument("query"); cs.add_argument("--platforms", default="youtube"); cs.add_argument("--limit", type=int, default=10); cs.add_argument("--out")
    cr.add_parser("analyze").add_argument("video")
    st = sub.add_parser("story").add_subparsers(dest="story_cmd", required=True)
    sp = st.add_parser("plan"); sp.add_argument("brief"); sp.add_argument("--mode", default="drama", choices=["drama", "sensory"]); sp.add_argument("--out", required=True)
    st_t = st.add_parser("tts"); st_t.add_argument("storyboard"); st_t.add_argument("--out", required=True)
    pb = sub.add_parser("publish").add_subparsers(dest="pub_cmd", required=True)
    pp = pb.add_parser("prepare"); pp.add_argument("video"); pp.add_argument("--meta", required=True); pp.add_argument("--platforms", default="youtube,instagram,tiktok"); pp.add_argument("--out", required=True); pp.add_argument("--qa")
    ps = pb.add_parser("send"); ps.add_argument("bundle"); ps.add_argument("--execute", action="store_true"); ps.add_argument("--approved-by"); ps.add_argument("--approval-sha")
    sub.add_parser("recipes").add_argument("--channel")
    mt = sub.add_parser("motion"); mt.add_argument("kind", choices=["collage", "science"]); mt.add_argument("--title", required=True); mt.add_argument("--out", required=True); mt.add_argument("--aspect", default="9:16"); mt.add_argument("--dur", type=float, default=3.5); mt.add_argument("--bullets", nargs="*"); mt.add_argument("--metric")
    gt = sub.add_parser("gate").add_subparsers(dest="gate_cmd", required=True)
    for gname in ("plan", "whitemodel", "image", "video"):
        gp = gt.add_parser(gname); gp.add_argument("input")
        if gname == "video": gp.add_argument("--manifest")
    jy = sub.add_parser("jianying"); jy.add_argument("manifest"); jy.add_argument("--out", required=True)
    sc = sub.add_parser("studio").add_subparsers(dest="studio_cmd", required=True)
    s1 = sc.add_parser("screenplay"); s1.add_argument("--channel", required=True); s1.add_argument("--topic", required=True); s1.add_argument("--dur", type=float); s1.add_argument("--hook"); s1.add_argument("--product"); s1.add_argument("--out")
    s2 = sc.add_parser("music"); s2.add_argument("--channel", required=True); s2.add_argument("--mood"); s2.add_argument("--dur", type=float)
    s3 = sc.add_parser("judge"); s3.add_argument("--video"); s3.add_argument("--manifest"); s3.add_argument("--storyboard"); s3.add_argument("--channel")
    gm = sub.add_parser("gemini").add_subparsers(dest="gem_cmd", required=True)
    for m in ("chat", "task"):
        gp = gm.add_parser(m); gp.add_argument("--prompt"); gp.add_argument("--brief"); gp.add_argument("--attachments", nargs="*"); gp.add_argument("--out", required=True); gp.add_argument("--task-space", default="vsk-studio"); gp.add_argument("--reasoning-level", default="high", choices=["high", "medium", "low"]); gp.add_argument("--execute", action="store_true")
    sub.add_parser("mcp")
    rn = sub.add_parser("run"); rn.add_argument("brief"); rn.add_argument("--out", required=True); rn.add_argument("--crawl-query"); rn.add_argument("--platforms", default="youtube,instagram,tiktok"); rn.add_argument("--clips-dir"); rn.add_argument("--tts", action="store_true"); rn.add_argument("--blender", action="store_true"); rn.add_argument("--auto", action="store_true")
    args = ap.parse_args(argv)
    for flag, var in ((args.local_config, "VSK_LOCAL_CONFIG"), (args.projects_dir, "VSK_PROJECTS_DIR")):
        if flag: os.environ[var] = str(Path(flag).expanduser().absolute())
    try: return _run(args)
    except (ConfigError, FileExistsError, FileNotFoundError, PermissionError, ValueError) as exc: print(f"{'config error' if isinstance(exc, ConfigError) else 'error'}: {exc}", file=sys.stderr); return 2

if __name__ == "__main__": raise SystemExit(main())
