"""Runtime backend discovery and faster-whisper word/phrase kinetic caption aligner."""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any


def probe_local_backends(*, comfy_url: str | None = None, tools_dir: str | Path | None = None) -> dict[str, Any]:
    """Detect available local binaries, Python packages, and external ecosystem adapters."""
    binaries = {k: shutil.which(k) for k in ("ffmpeg", "ffprobe", "blender", "yt-dlp", "ego-browser", "gflow", "hyperframes", "node", "uv")}
    pkgs = {}
    for mod in ("cv2", "PIL", "yaml", "edge_tts", "faster_whisper", "insightface"):
        try:
            __import__(mod)
            pkgs[mod] = True
        except ImportError:
            pkgs[mod] = False
    plugins: dict[str, bool] = {}
    tdir = tools_dir or os.environ.get("VSK_TOOLS_DIR")
    if tdir and Path(tdir).is_dir():
        for name in ("seedance-skill", "tramstop-skill", "huashu-motion", "huashu-art-motion", "mcp-video-analyzer", "MOSS-TTS", "HunyuanVideo-Foley"):
            plugins[name] = (Path(tdir) / name).exists()
    comfy_up = False
    url = comfy_url or os.environ.get("COMFY_URL")
    if url:
        try:
            import urllib.request
            with urllib.request.urlopen(url.rstrip("/") + "/system_stats", timeout=2.0) as r:
                comfy_up = r.status == 200
        except OSError:
            comfy_up = False
    return {"binaries": binaries, "packages": pkgs, "plugins": plugins, "comfy_reachable": comfy_up, "disposition": "HOLD"}


def whisper_align_captions(
    audio_path: str | Path,
    *,
    model_size: str = "base",
    language: str | None = None,
    anchor: float = 0.80,
    size: int = 46,
) -> list[dict[str, Any]]:
    """Generate phrase-timed kinetic caption overlays from audio using CPU faster-whisper."""
    from faster_whisper import WhisperModel
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, _ = model.transcribe(str(audio_path), language=language, vad_filter=True)
    captions = []
    for seg in segments:
        txt = (seg.text or "").strip()
        if not txt:
            continue
        captions.append({
            "text": txt,
            "at": round(float(seg.start), 3),
            "until": round(float(seg.end) + 0.12, 3),
            "kind": "subtitle",
            "size": size,
            "anchor": anchor,
        })
    return captions
