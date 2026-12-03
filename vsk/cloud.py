"""Colab Pro+ 5-GPU race orchestrator (H100, G4, A100, L4, T4): never rejects L4/T4; outputs are HOLD."""
import base64, copy, json, re
from pathlib import Path
import yaml
from .core import ConfigError, build_graph, load_recipe
from .core.config import Root, _root
from .race_worker import pick_tier

GPUS, NOMINAL_VRAM_GB = ("H100", "G4", "A100", "L4", "T4"), {"H100": 80, "G4": 96, "A100": 40, "L4": 24, "T4": 15}
TIER_RULES = [{"tier": "S", "names": ["H100", "A100", "G4", "RTX PRO 6000"], "min_vram_gb": 40},
              {"tier": "B", "names": ["L4"], "min_vram_gb": 20}, {"tier": "C", "names": ["T4"], "min_vram_gb": 0}]
TIERS = {"S": {"recipes": ["pika_h3_fl2va", "pika_h3", "wan22_ti2v_5b", "ltx25_distilled"], "wan_size": [704, 1280], "comfy_args": []},
         "B": {"recipes": ["wan22_ti2v_5b"], "wan_size": [544, 960], "comfy_args": []},
         "C": {"recipes": ["wan22_ti2v_5b"], "wan_size": [480, 864], "comfy_args": ["--lowvram", "--dont-upcast-attention"]}}
CHUNK_FRAMES, _SAFE = 24, re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")

def detect_gpu_tier(gpu_name: str, vram_gb: float) -> dict:
    tier = pick_tier(str(gpu_name), float(vram_gb), TIER_RULES)
    return {"tier": tier, "gpu": gpu_name, "vram_gb": float(vram_gb), **copy.deepcopy(TIERS[tier])}

def _safe(value, what: str) -> str:
    if not isinstance(value, str) or not _SAFE.fullmatch(value):
        raise ConfigError(f"Unsafe {what}: use a plain file or id name")
    return value

def shot_plan(shot: dict, tier: str, *, root: Root = None) -> dict:
    sid, img = _safe(shot.get("id"), "shot id"), _safe(shot.get("image"), "image")
    want = shot.get("recipe") or ("pika_h3_fl2va" if shot.get("last_image") else "wan22_ti2v_5b")
    recipe = want if want in TIERS[tier]["recipes"] else "wan22_ti2v_5b"
    ov = {"prompt": str(shot.get("prompt", "")), "source_image": img, "seed": int(shot.get("seed", 0)), "filename_prefix": f"vsk_race/{sid}"}
    if recipe == "pika_h3_fl2va":
        ov["last_image"] = _safe(shot.get("last_image") or img, "last_image")
    if recipe == "wan22_ti2v_5b":
        ov["width"], ov["height"] = TIERS[tier]["wan_size"]
    return {"id": sid, "recipe": recipe, **({"downgraded_from": want} if recipe != want else {}), "inputs": sorted({img, ov.get("last_image", img)}), "graph": build_graph(recipe, ov, root=root)}

def build_race_bundle(out_dir, job_spec, drive_root: str, gpus=GPUS, *, root: Root = None) -> dict:
    """Emit race_manifest.json, race_worker.py (+ setup helpers) and race_worker.ipynb (create-only)."""
    base, out = _root(root), Path(out_dir)
    spec = job_spec if isinstance(job_spec, dict) else json.loads(Path(job_spec).read_text(encoding="utf-8"))
    job, shots = _safe(spec.get("job"), "job name"), spec.get("shots")
    if not isinstance(shots, list) or not shots or not isinstance(drive_root, str) or not drive_root.startswith("/content/drive/") or ".." in drive_root or not gpus or set(gpus) - set(GPUS):
        raise ConfigError("Invalid job shots, /content/drive/ root, or GPU selection")
    plans = {}
    for tier in sorted({detect_gpu_tier(g, NOMINAL_VRAM_GB[g])["tier"] for g in gpus}):
        pl = [shot_plan(x, tier, root=base) for x in shots]
        plans[tier] = {"recipes": sorted({s["recipe"] for s in pl}), "comfy_args": TIERS[tier]["comfy_args"], "shots": pl}
    used, setup = {r for p in plans.values() for r in p["recipes"]} | {"relayvsr_x2"}, base / "setup"
    models = [{k: m.get(k) for k in ("name", "dest", "url", "size", "sha256", "manual")} | {"recipes": rs}
              for m in yaml.safe_load((setup / "models.yaml").read_text(encoding="utf-8"))["models"]
              if set(rs := m["recipe"] if isinstance(m["recipe"], list) else [m["recipe"]]) & used]
    prms = load_recipe("relayvsr_x2", root=base)["parameters"]
    manifest = {"version": 1, "job": job, "drive_root": drive_root.rstrip("/"), "gpus": list(gpus), "disposition": "HOLD",
                "tier_rules": TIER_RULES, "tiers": plans, "models": models,
                "comfyui": yaml.safe_load((setup / "pins.yaml").read_text(encoding="utf-8"))["comfyui"],
                "upscale": {"graph": build_graph("relayvsr_x2", root=base), "chunk_frames": CHUNK_FRAMES, "min_height": 1920,
                            "target": [1080, 1920], "file": [prms["source_video"]["node"], prms["source_video"]["input"]],
                            "prefix": [prms["filename_prefix"]["node"], prms["filename_prefix"]["input"]]}}
    files = {"race_manifest.json": json.dumps(manifest, indent=1) + "\n",
             "race_worker.py": Path(__file__).with_name("race_worker.py").read_text(encoding="utf-8"),
             **{n: (setup / n).read_text(encoding="utf-8") for n in ("download_models.py", "install_comfyui.py")}}
    cell = lambda *src: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": [ln + "\n" for ln in src]}
    b64 = base64.b64encode(json.dumps(files).encode("utf-8")).decode("ascii")
    files["race_worker.ipynb"] = json.dumps({"nbformat": 4, "nbformat_minor": 4, "metadata": {"accelerator": "GPU", "colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"}},
        "cells": [{"cell_type": "markdown", "metadata": {}, "source": [f"# vsk GPU race: {job} (HOLD)\n"]},
                  cell("from google.colab import drive", "drive.mount('/content/drive')"),
                  cell("import base64, json, os, pathlib", "try:\n    from google.colab import userdata\n    os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN') or ''\nexcept Exception:\n    pass",
                       "d = pathlib.Path('/content/vsk_race'); d.mkdir(exist_ok=True)", f"for n, t in json.loads(base64.b64decode({b64!r})).items(): (d / n).write_text(t, encoding='utf-8')"),
                  cell("!python /content/vsk_race/race_worker.py")]}, indent=1) + "\n"
    out.mkdir(parents=True, exist_ok=True)
    if clash := [n for n in files if (out / n).exists()]:
        raise FileExistsError(f"refusing to overwrite: {clash}")
    for name, body in files.items():
        (out / name).write_text(body, encoding="utf-8", newline="\n")
    return {"out_dir": str(out), "files": sorted(files), "job": job, "shots": len(shots), "disposition": "HOLD", "tiers": {t: p["recipes"] for t, p in plans.items()}}
