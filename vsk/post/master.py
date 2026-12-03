"""Two-pass EBU R128 loudness mastering via ffmpeg ``loudnorm``."""
from __future__ import annotations
import json, re, shutil, subprocess
from pathlib import Path

TARGET_I, TARGET_TP, TARGET_LRA = -16.0, -1.5, 11.0

def ffmpeg_exe() -> str:
    from ..core import resolve_path
    if not (exe := str(c) if (c := resolve_path("tools.ffmpeg")) else shutil.which("ffmpeg")):
        raise FileNotFoundError("ffmpeg not found: set tools.ffmpeg or put it on PATH")
    return exe

def _filter(i: float, tp: float, lra: float, m: dict | None = None) -> str:
    b = f"loudnorm=I={i}:TP={tp}:LRA={lra}"
    return b + ":print_format=json" if m is None else f"{b}:measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true:print_format=summary"

def build_measure_cmd(src: str, ffmpeg: str = "ffmpeg", i: float = TARGET_I, tp: float = TARGET_TP, lra: float = TARGET_LRA) -> list[str]:
    return [ffmpeg, "-hide_banner", "-nostdin", "-i", str(src), "-vn", "-af", _filter(i, tp, lra), "-f", "null", "-"]

def parse_measurement(stderr: str) -> dict:
    for text in reversed(re.findall(r"\{[^{}]*\}", stderr, flags=re.S)):
        try:
            data = json.loads(text)
            if "input_i" in data:
                return data
        except ValueError:
            continue
    raise ValueError("No loudnorm measurement found in ffmpeg output")

def build_apply_cmd(src: str, dst: str, measured: dict, ffmpeg: str = "ffmpeg", i: float = TARGET_I, tp: float = TARGET_TP, lra: float = TARGET_LRA, audio_bitrate: str = "192k") -> list[str]:
    return [ffmpeg, "-hide_banner", "-nostdin", "-n", "-i", str(src), "-map", "0", "-c:v", "copy", "-af", _filter(i, tp, lra, measured), "-c:a", "aac", "-b:a", audio_bitrate, str(dst)]

def run(src: str, dst: str, cmd_runner=subprocess.run) -> dict:
    """Measure then apply; refuses to overwrite ``dst``."""
    if Path(dst).exists():
        raise FileExistsError(dst)
    exe = ffmpeg_exe()
    m = parse_measurement(cmd_runner(build_measure_cmd(src, exe), capture_output=True, text=True).stderr)
    cmd_runner(build_apply_cmd(src, dst, m, exe), check=True)
    return m
