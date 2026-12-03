"""Command line: ``doctor``, ``projects``, ``build``, ``qa``, ``post``, ``cloud``, ``crawl``, ``story``, ``publish``, ``recipes``, ``motion``, ``gate``, ``jianying``, ``mcp``, ``run``."""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
from .core import ConfigError, build_project, doctor, list_projects, load_project, load_qa
from .core.config import _root

def _guard_out(out: str, root: str | None) -> Path:
    target, repo = Path(out).expanduser().resolve(), _root(root)
    if target == repo or repo in target.parents:
        raise ConfigError("--out must be outside the repository (it would be version-controlled)")
    return target

def _calibrate(args) -> int:
    from .qa.engine import InsufficientSamples, backend_from_project, embeddings_from_faces_dir, make_backend, recommend_threshold, scores_from_embeddings
    if bool(args.scores) == bool(args.faces):
        raise ConfigError("give exactly one of --scores (JSON) or --faces (folder)")
    try:
        if args.scores:
            data = json.loads(Path(args.scores).read_text(encoding="utf-8"))
            pos, neg = data["positive"], data["negative"]
        else:
            name = args.backend or (backend_from_project(load_project(args.project, root=args.root)) if args.project else "insightface")
            by_person, skipped = embeddings_from_faces_dir(make_backend(name), args.faces)
            if skipped:
                print(f"skipped {skipped} image(s)", file=sys.stderr)
            pos, neg = scores_from_embeddings(by_person)
        result = recommend_threshold(pos, neg, max_fpr=args.max_fpr)
    except InsufficientSamples as exc:
        print(f"refused: {exc}", file=sys.stderr); return 3
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"invalid scores input: {exc!r}") from exc
    except (ValueError, OSError) as exc:
        raise ConfigError(str(exc)) from exc
    print(json.dumps(result, indent=2)); return 0

def _run(args) -> int:
    if args.cmd == "doctor":
        print(json.dumps(doctor(root=args.root), indent=2))
    elif args.cmd == "projects":
        print("\n".join(list_projects(root=args.root)))
    elif args.cmd == "qa" and args.qa_cmd == "calibrate-face":
        return _calibrate(args)
    elif args.cmd == "qa":
        from .qa.engine import viral_audit
        rep = viral_audit(args.video, args.manifest, args.out, spec=load_qa(root=args.root)["profiles"]["standard"].get("viral"))
        print(json.dumps({k: rep[k] for k in ("flags", "artifacts", "disposition")}, indent=2))
    elif args.cmd == "post":
        from .post.engine import assemble_viral_film
        rep = assemble_viral_film(args.manifest, args.output)
        print(json.dumps({k: rep[k] for k in ("output", "frames", "beats_used", "audio", "disposition")}, indent=2))
    elif args.cmd == "cloud":
        from .cloud import GPUS, build_race_bundle
        gpus = tuple(g.strip().upper() for g in args.gpus.split(",")) if args.gpus else GPUS
        print(json.dumps(build_race_bundle(_guard_out(args.out, args.root), args.job, args.drive_root, gpus, root=args.root), indent=2))
    elif args.cmd == "crawl" and args.crawl_cmd == "search":
        from .crawl import crawl_viral_trends
        out = _guard_out(args.out, args.root) if args.out else None
        print(json.dumps(crawl_viral_trends(args.query, platforms=args.platforms.split(","), limit=args.limit, out_path=out), indent=2, ensure_ascii=False))
    elif args.cmd == "crawl":
        from .crawl import analyze_viral_video
        print(json.dumps(analyze_viral_video(args.video), indent=2, ensure_ascii=False))
    elif args.cmd == "story" and args.story_cmd == "plan":
        from .pipeline import _load_brief; from .story import generate_storyboard
        res = generate_storyboard(_load_brief(args.brief), mode=args.mode, out_dir=_guard_out(args.out, args.root))
        print(json.dumps({"id": res["storyboard"]["id"], "duration": res["storyboard"]["duration"], "shots": len(res["storyboard"]["shots"]), "disposition": "HOLD"}, indent=2))
    elif args.cmd == "story":
        from .story import synthesize_dialogue
        print(json.dumps(synthesize_dialogue(args.storyboard, _guard_out(args.out, args.root)), indent=2, ensure_ascii=False))
    elif args.cmd == "publish" and args.pub_cmd == "prepare":
        from .publish import prepare_publish_bundle
        meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
        print(json.dumps(prepare_publish_bundle(args.video, meta, args.platforms.split(","), _guard_out(args.out, args.root), qa_report_path=args.qa), indent=2, ensure_ascii=False))
    elif args.cmd == "publish":
        from .publish import execute_publish_bundle
        print(json.dumps(execute_publish_bundle(args.bundle, execute=args.execute, approved_by=args.approved_by, approval_sha=args.approval_sha), indent=2, ensure_ascii=False))
    elif args.cmd == "recipes":
        from .recipes import list_channels, list_recipes
        print(json.dumps({"channels": list_channels(), "recipes": list_recipes(args.channel)}, indent=2, ensure_ascii=False))
    elif args.cmd == "motion":
        from .motion import render_collage_broll_clip, render_science_viz_clip
        out_p = _guard_out(args.out, args.root)
        size = (1080, 1920) if args.aspect == "9:16" else (1920, 1080)
        if args.kind == "collage":
            res = render_collage_broll_clip(args.title, args.bullets or [args.title], out_p, size=size, dur_s=args.dur)
        else:
            res = render_science_viz_clip(args.title, args.metric or "Harmonic Mode", out_p, size=size, dur_s=args.dur)
        print(json.dumps({"output": str(res), "disposition": "HOLD"}, indent=2))
    elif args.cmd == "gate":
        if args.gate_cmd == "plan":
            from .gates import gate_plan
            print(json.dumps(gate_plan(json.loads(Path(args.input).read_text(encoding="utf-8"))), indent=2, ensure_ascii=False))
        elif args.gate_cmd == "whitemodel":
            from .gates import gate_whitemodel
            print(json.dumps(gate_whitemodel(json.loads(Path(args.input).read_text(encoding="utf-8"))), indent=2, ensure_ascii=False))
        elif args.gate_cmd == "image":
            from .gates import gate_image
            print(json.dumps(gate_image(args.input), indent=2, ensure_ascii=False))
        else:
            from .gates import gate_video
            print(json.dumps(gate_video(args.input, manifest_path=args.manifest), indent=2, ensure_ascii=False))
    elif args.cmd == "jianying":
        from .jianying import export_jianying_draft
        print(json.dumps(export_jianying_draft(args.manifest, _guard_out(args.out, args.root)), indent=2, ensure_ascii=False))
    elif args.cmd == "mcp":
        from .mcp_server import serve_stdio
        return serve_stdio()
    elif args.cmd == "run":
        from .pipeline import run_viral_pipeline
        res = run_viral_pipeline(args.brief, _guard_out(args.out, args.root), crawl_query=args.crawl_query, platforms=args.platforms.split(","), clips_dir=args.clips_dir, run_tts=args.tts, run_blender=args.blender)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        out_dir = _guard_out(args.out, args.root) if args.out else None
        for name, graph in build_project(args.project, root=args.root).items():
            print(f"{name}: {len(graph)} nodes")
            if out_dir:
                out_dir.mkdir(parents=True, exist_ok=True)
                with (out_dir / f"{args.project}_{name}.api.json").open("x", encoding="utf-8") as fh:
                    json.dump(graph, fh, indent=2)
    return 0

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vsk", description=__doc__)
    ap.add_argument("--root", default=None); ap.add_argument("--local-config", default=None); ap.add_argument("--projects-dir", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor"); sub.add_parser("projects")
    b = sub.add_parser("build"); b.add_argument("project"); b.add_argument("--out", default=None)
    q = sub.add_parser("qa").add_subparsers(dest="qa_cmd", required=True)
    c = q.add_parser("calibrate-face")
    c.add_argument("--backend", default=None, choices=["insightface", "yunet_sface"]); c.add_argument("--project", default=None)
    c.add_argument("--faces", default=None); c.add_argument("--scores", default=None); c.add_argument("--max-fpr", type=float, default=0.01)
    v = q.add_parser("viral"); v.add_argument("video"); v.add_argument("--manifest", default=None); v.add_argument("--out", default=None)
    p = sub.add_parser("post").add_subparsers(dest="post_cmd", required=True).add_parser("assemble")
    p.add_argument("manifest"); p.add_argument("output")
    r = sub.add_parser("cloud").add_subparsers(dest="cloud_cmd", required=True).add_parser("race")
    r.add_argument("--job", required=True); r.add_argument("--out", required=True)
    r.add_argument("--drive-root", default="/content/drive/MyDrive/vsk"); r.add_argument("--gpus", default=None)
    cr = sub.add_parser("crawl").add_subparsers(dest="crawl_cmd", required=True)
    cs = cr.add_parser("search"); cs.add_argument("query"); cs.add_argument("--platforms", default="youtube"); cs.add_argument("--limit", type=int, default=10); cs.add_argument("--out", default=None)
    cr.add_parser("analyze").add_argument("video")
    st = sub.add_parser("story").add_subparsers(dest="story_cmd", required=True)
    sp = st.add_parser("plan"); sp.add_argument("brief"); sp.add_argument("--mode", default="drama", choices=["drama", "sensory"]); sp.add_argument("--out", required=True)
    st_t = st.add_parser("tts"); st_t.add_argument("storyboard"); st_t.add_argument("--out", required=True)
    pb = sub.add_parser("publish").add_subparsers(dest="pub_cmd", required=True)
    pp = pb.add_parser("prepare"); pp.add_argument("video"); pp.add_argument("--meta", required=True); pp.add_argument("--platforms", default="youtube,instagram,tiktok"); pp.add_argument("--out", required=True); pp.add_argument("--qa", default=None)
    ps = pb.add_parser("send"); ps.add_argument("bundle"); ps.add_argument("--execute", action="store_true"); ps.add_argument("--approved-by", default=None); ps.add_argument("--approval-sha", default=None)
    rc = sub.add_parser("recipes"); rc.add_argument("--channel", default=None)
    mt = sub.add_parser("motion"); mt.add_argument("kind", choices=["collage", "science"]); mt.add_argument("--title", required=True); mt.add_argument("--out", required=True); mt.add_argument("--aspect", default="9:16"); mt.add_argument("--dur", type=float, default=3.5); mt.add_argument("--bullets", nargs="*"); mt.add_argument("--metric", default=None)
    gt = sub.add_parser("gate").add_subparsers(dest="gate_cmd", required=True)
    for gname in ("plan", "whitemodel", "image", "video"):
        gp = gt.add_parser(gname); gp.add_argument("input")
        if gname == "video":
            gp.add_argument("--manifest", default=None)
    jy = sub.add_parser("jianying"); jy.add_argument("manifest"); jy.add_argument("--out", required=True)
    sub.add_parser("mcp")
    rn = sub.add_parser("run"); rn.add_argument("brief"); rn.add_argument("--out", required=True); rn.add_argument("--crawl-query", default=None); rn.add_argument("--platforms", default="youtube,instagram,tiktok"); rn.add_argument("--clips-dir", default=None); rn.add_argument("--tts", action="store_true"); rn.add_argument("--blender", action="store_true")
    args = ap.parse_args(argv)
    for flag, var in ((args.local_config, "VSK_LOCAL_CONFIG"), (args.projects_dir, "VSK_PROJECTS_DIR")):
        if flag:
            os.environ[var] = str(Path(flag).expanduser().absolute())
    try:
        return _run(args)
    except (ConfigError, FileExistsError, FileNotFoundError, PermissionError, ValueError) as exc:
        print(f"{'config error' if isinstance(exc, ConfigError) else 'error'}: {exc}", file=sys.stderr); return 2

if __name__ == "__main__":
    raise SystemExit(main())
