#!/usr/bin/env python3
"""Download or verify the model weights in setup/models.yaml (atomic .part write + SHA-256 check)."""
import argparse, hashlib, os, sys, urllib.request
from pathlib import Path
import yaml

HERE, CHUNK = Path(__file__).resolve().parent, 8 * 1024 * 1024
load_models = lambda path=None: yaml.safe_load((path or HERE / "models.yaml").read_text(encoding="utf-8"))["models"]
recipes_of = lambda m: set(r) if isinstance(r := m.get("recipe"), list) else {r}

def target_path(models_dir: Path, model: dict) -> Path:
    name, dest = model["name"], Path(model["dest"])
    if "/" in name or "\\" in name or name in {"", ".", ".."} or ".." in name:
        raise ValueError(f"Unsafe model name: {name}")
    if dest.is_absolute() or ".." in dest.parts:
        raise ValueError(f"Unsafe destination: {dest}")
    return models_dir / dest / name

def _open(url: str, method: str = "GET", timeout: int = 120):
    req = urllib.request.Request(url, method=method, headers={"User-Agent": "video-studio-kit-setup"})
    if os.environ.get("HF_TOKEN") and url.startswith("https://huggingface.co/"):
        req.add_header("Authorization", f"Bearer {os.environ['HF_TOKEN']}")
    return urllib.request.urlopen(req, timeout=timeout)

def head_size(url: str) -> int:
    with _open(url, "HEAD", 60) as r:
        if (length := r.headers.get("X-Linked-Size") or r.headers.get("Content-Length")) is None:
            raise RuntimeError("no size header")
    return int(length)

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for b in iter(lambda: fh.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()

def matches(path: Path, model: dict) -> bool:
    if not path.is_file() or path.stat().st_size != model["size"]:
        return False
    if (pin := model.get("sha256")) is None:
        print(f"UNPINNED {path.name} sha256={sha256_file(path)}")
    return pin is None or sha256_file(path) == pin

def download(model: dict, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    part, h, written = out.with_name(out.name + ".part"), hashlib.sha256(), 0
    with _open(model["url"]) as resp, part.open("wb") as fh:
        for b in iter(lambda: resp.read(CHUNK), b""):
            fh.write(b); h.update(b); written += len(b)
    if written != model["size"] or model.get("sha256") not in (None, h.hexdigest()):
        part.unlink(missing_ok=True)
        raise RuntimeError(f"{model['name']}: size/SHA-256 mismatch (got {written}, {h.hexdigest()})")
    part.replace(out)

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--verify", action="store_true")
    ap.add_argument("--models-dir", default=os.environ.get("VSK_PATHS_MODELS_ROOT"))
    ap.add_argument("--recipe", action="append"); ap.add_argument("--manifest", default=None)
    args, failures = ap.parse_args(argv), 0
    if not args.dry_run and not args.models_dir:
        ap.error("--models-dir (or VSK_PATHS_MODELS_ROOT) is required unless --dry-run")
    for m in load_models(Path(args.manifest) if args.manifest else None):
        if args.recipe and not recipes_of(m) & set(args.recipe):
            continue
        try:
            if args.dry_run:
                size = None if m.get("manual") else head_size(m["url"])
                print("MANUAL  " if size is None else "OK      " if size == m["size"] else "SIZE?   ", m["name"], "" if size is None else f"remote={size} manifest={m['size']}")
                failures += size not in (None, m["size"])
            elif (ok := matches(out := target_path(Path(args.models_dir), m), m)) or args.verify or m.get("manual"):
                print(("OK      " if args.verify else "HAVE    ") if ok else "BAD     " if out.is_file() else "MISSING ", out)
                failures += not ok
            else:
                print(f"GET      {m['name']} ({m['size']} bytes)"); download(m, out)
        except Exception as exc:
            print(f"FAIL     {m['name']}: {exc}"); failures += 1
    return 1 if failures else 0

if __name__ == "__main__":
    sys.exit(main())
