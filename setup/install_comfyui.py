#!/usr/bin/env python3
"""Install ComfyUI and pinned custom nodes from setup/pins.yaml (refuses existing targets)."""
import argparse, subprocess, sys
from pathlib import Path
import yaml

HERE = Path(__file__).resolve().parent
git = lambda *args, cwd=None: subprocess.run(["git", *map(str, args)], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()

def clone_at(url: str, commit: str, dest: Path) -> None:
    if dest.exists():
        raise FileExistsError(f"{dest} already exists; refusing to overwrite")
    dest.mkdir(parents=True)
    for args in (("init", "-q"), ("remote", "add", "origin", url), ("fetch", "-q", "--depth", "1", "origin", commit), ("-c", "advice.detachedHead=false", "checkout", "-q", "FETCH_HEAD")):
        git(*args, cwd=dest)
    if (head := git("rev-parse", "HEAD", cwd=dest)) != commit:
        raise RuntimeError(f"{dest.name}: expected {commit}, got {head}")

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dest", required=True); ap.add_argument("--pins", default=str(HERE / "pins.yaml")); ap.add_argument("--no-nodes", action="store_true")
    args = ap.parse_args(argv)
    pins, dest = yaml.safe_load(Path(args.pins).read_text(encoding="utf-8")), Path(args.dest).resolve()
    print(f"ComfyUI {pins['comfyui']['tag']} at {pins['comfyui']['commit']} -> {dest}")
    clone_at(pins["comfyui"]["url"], pins["comfyui"]["commit"], dest)
    for node in [] if args.no_nodes else pins["custom_nodes"]:
        print(f"node {node['name']} at {node['commit']}")
        clone_at(node["url"], node["commit"], dest / "custom_nodes" / node["name"])
    return 0

if __name__ == "__main__":
    sys.exit(main())
