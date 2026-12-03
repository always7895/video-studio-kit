"""Colab race worker: picks adaptive GPU tier, wins atomic Drive lock, renders + chunked RelayVSR x2 (HOLD)."""
import json, os, shutil, subprocess, sys, time, urllib.request, uuid
from pathlib import Path

COMFY_URL, VIDEO = "http://127.0.0.1:8188", (".mp4", ".webm", ".mov", ".mkv")
sh = lambda *cmd, **kw: subprocess.run([str(c) for c in cmd], check=True, **kw)

def pick_tier(gpu_name: str, vram_gb: float, rules: list[dict]) -> str:
    name = gpu_name.upper()
    if vram_gb <= 0 or "CPU" in name: raise RuntimeError(f"No CUDA GPU detected: {gpu_name}")
    return next((r["tier"] for r in rules if any(k in name for k in r["names"]) or vram_gb >= r["min_vram_gb"]), rules[-1]["tier"])

def gpu_info() -> tuple[str, float]:
    try:
        line = sh("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits", capture_output=True, text=True).stdout.splitlines()[0]
        return line.rsplit(",", 1)[0].strip(), float(line.rsplit(",", 1)[1]) / 1024
    except (OSError, subprocess.CalledProcessError, IndexError, ValueError): return "CPU", 0.0

def claim_lock(job_dir: Path, info: dict, settle_s: float = 0.0, lease_s: float = 3600.0) -> bool:
    job_dir.mkdir(parents=True, exist_ok=True); token = uuid.uuid4().hex; lock_path = job_dir / f"race.{token}.lock"
    with lock_path.open("x", encoding="utf-8") as fh: json.dump({**info, "token": token, "claimed_at": time.time()}, fh)
    time.sleep(settle_s); now = time.time(); claims = []
    for p in job_dir.glob("race*.lock"):
        if not p.is_file(): continue
        try: c = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError): continue
        if now - float(c.get("claimed_at", 0)) < lease_s: claims.append(c)
    return bool(claims) and min(claims, key=lambda c: (c.get("claimed_at", 0), c.get("token", "")))["token"] == token

def api(route: str, body: dict | None = None, timeout: int = 60) -> dict:
    req = urllib.request.Request(COMFY_URL + route, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp: return json.loads(raw) if (raw := resp.read()).strip() else {}

def prepare(m: dict, comfy: Path, cache: Path, recipes: set[str]) -> None:
    import download_models as dm, install_comfyui as ic
    if not (comfy / "main.py").is_file(): ic.clone_at(m["comfyui"]["url"], m["comfyui"]["commit"], comfy)
    elif ic.git("rev-parse", "HEAD", cwd=comfy) != m["comfyui"]["commit"]: raise SystemExit("ComfyUI commit mismatch")
    sh(sys.executable, "-m", "pip", "install", "-q", "-r", comfy / "requirements.txt")
    for model in (x for x in m["models"] if set(x["recipes"]) & recipes):
        dst, src = dm.target_path(comfy / "models", model), dm.target_path(cache, model); dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists(): continue
        if src.is_file() and src.stat().st_size == model["size"]:
            try: os.symlink(src, dst)
            except OSError: shutil.copy2(src, dst)
            continue
        if model.get("manual") and not os.environ.get("HF_TOKEN"): raise SystemExit(f"{model['name']} is gated: set HF_TOKEN")
        dm.download(model, dst)
        try: src.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(dst, src)
        except OSError: pass

def start_comfy(comfy: Path, args: list[str]) -> subprocess.Popen:
    proc = subprocess.Popen([sys.executable, "main.py", "--listen", "127.0.0.1", "--port", "8188", *args], cwd=comfy)
    for _ in range(900):
        if proc.poll() is not None: raise SystemExit("ComfyUI exited during start-up")
        try: api("/system_stats", timeout=5); return proc
        except OSError: time.sleep(2)
    raise SystemExit("ComfyUI did not start")

def run_graph(graph: dict, comfy: Path) -> list[Path]:
    pid = api("/prompt", {"prompt": graph, "client_id": "vsk-race"})["prompt_id"]
    try:
        while not (status := (entry := api(f"/history/{pid}").get(pid) or {}).get("status", {})).get("completed"):
            if status.get("status_str") == "error": raise RuntimeError(json.dumps(status.get("messages", []))[-2000:])
            time.sleep(3)
        return [comfy / "output" / i.get("subfolder", "") / i["filename"] for o in entry["outputs"].values()
                for v in o.values() if isinstance(v, list) for i in v if isinstance(i, dict) and i.get("type", "output") == "output" and i.get("filename", "").endswith(VIDEO)]
    finally:
        try: api("/free", {"unload_models": True, "free_memory": True})
        except OSError: pass

def fallback_x2(src: Path, out: Path, fps: float = 24.0) -> None:
    pre, vf = [], "scale=iw*2:ih*2:flags=lanczos+accurate_rnd+full_chroma_int"
    if shutil.which("realesrgan-ncnn-vulkan"):
        a, b = out.with_name(out.stem + "_in"), out.with_name(out.stem + "_up"); a.mkdir(parents=True, exist_ok=True); b.mkdir(parents=True, exist_ok=True)
        sh("ffmpeg", "-v", "error", "-y", "-i", src, a / "%05d.png"); sh("realesrgan-ncnn-vulkan", "-i", a, "-o", b, "-n", "realesrgan-x4plus", "-s", "4")
        pre, src, vf = ["-framerate", f"{fps:g}"], b / "%05d.png", "scale=iw/2:ih/2:flags=lanczos"
    sh("ffmpeg", "-v", "error", "-y", *pre, "-i", src, "-vf", vf, "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", out)

def upscale(src: Path, dst: Path, up: dict, comfy: Path, work: Path) -> bool:
    (tw, th), parts, used_fb = up["target"], [src], False; shutil.rmtree(work, ignore_errors=True); (frames := work / "frames").mkdir(parents=True)
    probe = sh("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=height,r_frame_rate", "-of", "csv=p=0", src, capture_output=True, text=True).stdout.strip()
    h_s, fps_s = (probe.split(",", 1) + ["24/1"])[:2] if "," in probe else (probe or "0", "24/1")
    num, den = (float(x) for x in (fps_s.split("/") + ["1"])[:2]); fps = num / den if "/" in fps_s and den else 24.0
    if int(h_s or 0) < up["min_height"]:
        sh("ffmpeg", "-v", "error", "-i", src, frames / "f_%05d.png"); total, parts = len(list(frames.glob("f_*.png"))), []
        for i, start in enumerate(range(1, total + 1, up["chunk_frames"])):
            name, graph = f"{src.stem}_c{i:03d}.mp4", json.loads(json.dumps(up["graph"]))
            sh("ffmpeg", "-v", "error", "-y", "-framerate", f"{fps:g}", "-start_number", start, "-i", frames / "f_%05d.png", "-frames:v", min(up["chunk_frames"], total - start + 1), "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", cin := comfy / "input" / name)
            graph[up["file"][0]]["inputs"][up["file"][1]], graph[up["prefix"][0]]["inputs"][up["prefix"][1]] = name, f"vsk_race/{name[:-4]}_x2"
            try: parts.append(run_graph(graph, comfy)[0])
            except Exception as exc: used_fb = True; print("RelayVSR fallback:", str(exc)[:240]); fallback_x2(cin, fb := work / f"fb_{i:03d}.mp4", fps); parts.append(fb)
            cin.unlink(missing_ok=True)
    (work / "list.txt").write_text("".join(f"file '{str(p).replace(chr(39), chr(39)+chr(92)+chr(39)+chr(39))}'\n" for p in parts), encoding="utf-8")
    tmp_out = dst.with_name(dst.stem + ".tmp.mp4")
    sh("ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", work / "list.txt", "-i", src, "-map", "0:v", "-map", "1:a?", "-vf", f"scale={tw}:{th}:flags=lanczos:force_original_aspect_ratio=increase,crop={tw}:{th}", "-c:v", "libx264", "-crf", "14", "-preset", "slow", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k", tmp_out)
    if not tmp_out.is_file() or tmp_out.stat().st_size == 0: raise RuntimeError(f"empty upscale output: {tmp_out}")
    os.replace(tmp_out, dst); shutil.rmtree(work, ignore_errors=True); return used_fb

def main() -> int:
    m = json.loads(Path(__file__).with_name("race_manifest.json").read_text(encoding="utf-8"))
    drive, (name, vram) = Path(os.environ.get("VSK_DRIVE_ROOT", m["drive_root"])), gpu_info()
    job, comfy = drive / "jobs" / m["job"], Path(os.environ.get("VSK_COMFY_DIR", "/content/ComfyUI"))
    print(f"GPU {name} ({vram:.0f} GB) -> tier {(tier := pick_tier(name, vram, m['tier_rules']))}", flush=True)
    if tier not in m["tiers"] or not claim_lock(job, {"gpu": name, "tier": tier}, float(os.environ.get("VSK_LOCK_SETTLE_S", 20))):
        print("Another runtime owns this batch. Exiting."); return 0
    plan, done = m["tiers"][tier], []
    prepare(m, comfy, drive / "models_cache", set(plan["recipes"]) | {"relayvsr_x2"})
    proc = start_comfy(comfy, plan["comfy_args"])
    try:
        for shot in plan["shots"]:
            out_mp4, used_fb = job / "out" / f"{shot['id']}.mp4", False
            if not out_mp4.is_file():
                for img in shot["inputs"]: shutil.copy2(job / "inputs" / img, comfy / "input" / img)
                (job / "out").mkdir(parents=True, exist_ok=True)
                used_fb = upscale(run_graph(shot["graph"], comfy)[0], out_mp4, m["upscale"], comfy, Path(os.environ.get("VSK_WORK_DIR", "/content/vsk_work")) / shot["id"])
            done.append({"id": shot["id"], "recipe": shot["recipe"], "file": f"out/{shot['id']}.mp4", "fallback_used": used_fb})
            (job / "status.json").write_text(json.dumps({"gpu": name, "tier": tier, "done": done}, indent=1))
    finally: proc.terminate()
    (job / "done.json").write_text(json.dumps({"gpu": name, "tier": tier, "shots": done, "disposition": "HOLD"}, indent=1)); return 0

if __name__ == "__main__": sys.exit(main())
