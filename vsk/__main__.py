"""Command line: ``doctor``, ``projects``, ``build <project>``, ``qa calibrate-face|viral``, ``post assemble``, ``cloud race``."""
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
    args = ap.parse_args(argv)
    for flag, var in ((args.local_config, "VSK_LOCAL_CONFIG"), (args.projects_dir, "VSK_PROJECTS_DIR")):
        if flag:
            os.environ[var] = str(Path(flag).expanduser().absolute())
    try:
        return _run(args)
    except (ConfigError, FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"{'config error' if isinstance(exc, ConfigError) else 'error'}: {exc}", file=sys.stderr); return 2

if __name__ == "__main__":
    raise SystemExit(main())
