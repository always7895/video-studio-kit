"""30s vertical film assembly (1080x1920, 24fps, 720f): grounded native-pixel packs, safe captions, beat snap & -14 LUFS mix (HOLD)."""
from __future__ import annotations
import json, subprocess
from pathlib import Path

W, H, FPS, DURATION = 1080, 1920, 24, 30.0
TOTAL, ENDCARD_MAX, MIN_SHOT, SAFE = int(FPS * DURATION), 60, 12, {"top": 0.12, "bottom": 0.20, "side": 0.06}
MIN_SPEED, MAX_ZOOM, LUFS, TRUE_PEAK = 0.8, 1.2, -14.0, -1.5

safe_box = lambda w=W, h=H: (int(w * SAFE["side"]), int(h * SAFE["top"]), int(w * (1 - SAFE["side"])), int(h * (1 - SAFE["bottom"])))

def pack_layers(shape, pack_bgra, box, shadow_alpha: float = 0.45, key_dir=(0.4, -0.6)) -> dict:
    """Grounded native-pixel placement (scale <= 1.0, 0.00 px jitter) + rim light + dual-layer AO and cast shadow."""
    import cv2, numpy as np
    x, y, w, h = (int(round(v)) for v in box)
    if pack_bgra is None: raise FileNotFoundError("pack image not readable")
    if pack_bgra.ndim == 2 or pack_bgra.shape[2] != 4:
        pack_bgra = cv2.cvtColor(pack_bgra, cv2.COLOR_GRAY2BGRA if pack_bgra.ndim == 2 else cv2.COLOR_BGR2BGRA)
    scale = max(w / pack_bgra.shape[1], h / pack_bgra.shape[0])
    if scale > 1.0 + 1e-9: raise ValueError(f"native pixel rule: pack would be upscaled x{scale:.3f} (max 1.0)")
    if scale < 1.0: pack_bgra = cv2.resize(pack_bgra, (max(1, round(pack_bgra.shape[1]*scale)), max(1, round(pack_bgra.shape[0]*scale))), interpolation=cv2.INTER_AREA)
    (ph, pw), (fh, fw) = pack_bgra.shape[:2], shape[:2]
    if x < 0 or y < 0 or x + pw > fw or y + ph > fh: raise ValueError("pack box must lie fully inside the frame")
    a = pack_bgra[..., 3].astype(np.float32) / 255.0
    kx, ky = np.asarray(key_dir, np.float32) / (float(np.hypot(*key_dir)) or 1.0)
    rim = cv2.GaussianBlur(np.clip(-(cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3)*kx + cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)*ky), -1, 1), (0, 0), 1.5) * a
    rgb = np.clip(pack_bgra[..., :3].astype(np.float32) * (1 + 0.22 * rim[..., None]), 0, 255)
    ao, ground = np.zeros((fh, fw), np.float32), min(y + ph, fh - 1)
    cv2.ellipse(ao, (x + pw // 2, ground), (max(1, int(pw * 0.52)), max(2, int(ph * 0.052))), 0, 0, 360, 1.0, -1)
    ao = cv2.GaussianBlur(ao, (0, 0), max(2.0, ph * 0.025), borderType=cv2.BORDER_CONSTANT)
    flat = np.ascontiguousarray(cv2.resize(a, (pw, max(1, int(ph * 0.28))), interpolation=cv2.INTER_AREA)[::-1])
    cast = cv2.GaussianBlur(cv2.warpAffine(flat, np.float32([[1, float(-kx / max(abs(ky), 0.2)), x], [0, 1, ground]]), (fw, fh)), (0, 0), max(2.0, ph * 0.035), borderType=cv2.BORDER_CONSTANT) * 0.85
    dx, dy_s = int(round(-kx * pw * 0.07)), int(round(max(4, -ky * ph * 0.035)))
    drop = cv2.GaussianBlur(cv2.warpAffine(a, np.float32([[1, 0, x + dx], [0, 1, y + dy_s]]), (fw, fh)), (0, 0), max(2.0, ph * 0.032), borderType=cv2.BORDER_CONSTANT) * 0.60
    darken = 1.0 - shadow_alpha * np.clip(np.maximum.reduce([ao, cast, drop]), 0.0, 1.0)
    ys, xs = np.nonzero(darken < 0.999)
    region = (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1) if ys.size else (0, 0, 0, 0)
    return {"darken": darken, "region": region, "rgb": rgb, "alpha": a[..., None], "x": x, "y": y, "box": [x, y, pw, ph], "scale": round(scale, 6), "jitter_px": 0.0}

def apply_layers(frame_bgr, layers: dict, opacity: float = 1.0, dy: int = 0):
    import numpy as np
    out, (y0, y1, x0, x1), op = frame_bgr.copy(), layers["region"], max(0.0, min(1.0, float(opacity)))
    if y1 > y0 and x1 > x0: out[y0:y1, x0:x1] = (out[y0:y1, x0:x1] * (1.0 - op * (1.0 - layers["darken"][y0:y1, x0:x1, None]))).astype(np.uint8)
    (ph, pw), x, ty = layers["alpha"].shape[:2], layers["x"], layers["y"] + int(dy)
    yt, yb = max(0, ty), min(out.shape[0], ty + ph)
    if yt < yb and op > 0:
        sy, ey = yt - ty, yt - ty + (yb - yt); a = layers["alpha"][sy:ey] * op
        out[yt:yb, x:x+pw] = np.clip(layers["rgb"][sy:ey] * a + out[yt:yb, x:x+pw] * (1 - a), 0, 255).astype(np.uint8)
    return out

grounded_pack_composite = lambda frame_bgr, pack_bgra, box, shadow_alpha=0.45, key_dir=(0.4, -0.6): apply_layers(frame_bgr, pack_layers(frame_bgr.shape, pack_bgra, box, shadow_alpha, key_dir))

def _font(path: str | None, size: int):
    from PIL import ImageFont
    for c in ([path] if path else []) + ["DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf", "msjhbd.ttc"]:
        try: return ImageFont.truetype(c, size)
        except OSError: continue
    return ImageFont.load_default(size)

_pop = lambda t: 0.0 if t < 0 else 0.55 + 0.6*t/0.12 if t < 0.12 else 1.15 - 0.15*min(1.0, (t-0.12)/0.13)

def render_kinetic_text(frame_bgr, text: str, t: float, *, kind: str = "pop", font_path: str | None = None, size: int = 88, anchor: float = 0.28):
    """Punch-pop beat caption or crisp spec plate clamped inside safe margins."""
    import numpy as np
    from PIL import Image, ImageDraw
    if (s := _pop(t) if kind == "pop" else float(t >= 0)) <= 0 or not text: return frame_bgr.copy()
    h, w = frame_bgr.shape[:2]; x0, y0, x1, y1 = safe_box(w, h)
    img, layer = Image.fromarray(np.ascontiguousarray(frame_bgr[..., ::-1])).convert("RGBA"), Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw, px, pad = ImageDraw.Draw(layer), max(8, int(size * s)), 16
    while True:
        font, stroke, lines = _font(font_path, px), max(2, px // 12) if kind == "pop" else 0, []
        for para in text.split("\n"):
            sep, cur = (" " if " " in para else ""), ""
            for tok in para.split(" ") if sep else list(para):
                trial = cur + sep + tok if cur else tok
                if cur and draw.textlength(trial, font=font) > x1 - x0 - 2 * (pad + stroke): lines.append(cur); trial = tok
                cur = trial
            lines.append(cur)
        lh = int(px * 1.25)
        if px <= 8 or (max(draw.textlength(ln, font=font) for ln in lines) <= x1 - x0 - 2*(pad+stroke) and lh*len(lines) <= y1 - y0 - 2*pad): break
        px = int(px * 0.9)
    top = min(max(int(h * anchor) - lh * len(lines) // 2, y0 + pad), y1 - pad - lh * len(lines))
    if kind == "spec": draw.rounded_rectangle((x0, top - pad, x1, top + lh * len(lines) + pad), radius=pad, fill=(0, 0, 0, 150))
    for i, line in enumerate(lines):
        draw.text(((w - draw.textlength(line, font=font)) / 2, top + i * lh), line, font=font, fill=(255, 255, 255, 255), stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
    return np.asarray(Image.alpha_composite(img, layer).convert("RGB"))[..., ::-1].copy()

def apply_reveal(frame_bgr, progress: float, mode: str = "wireframe"):
    """Scanline wipe from Canny blueprint wireframe or matte clay look into photoreal frame."""
    import cv2, numpy as np
    h, w = frame_bgr.shape[:2]; x = max(0, min(w, int(w * float(progress))))
    if x >= w: return frame_bgr
    if mode == "clay":
        g = cv2.cvtColor(cv2.bilateralFilter(frame_bgr, 5, 35, 35), cv2.COLOR_BGR2GRAY)
        edge = cv2.Canny(g, 60, 150)
        styled = cv2.cvtColor(np.clip(g.astype(np.int16) - (edge // 3), 24, 240).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    else:
        edge = cv2.dilate(cv2.Canny(cv2.GaussianBlur(frame_bgr, (3, 3), 0), 70, 160), np.ones((2, 2), np.uint8))
        styled = np.full_like(frame_bgr, (20, 14, 11))
        styled[::64, :] = (38, 28, 22); styled[:, ::64] = (38, 28, 22)
        styled[edge > 0] = (255, 220, 110)
    out = frame_bgr.copy(); out[:, x:] = styled[:, x:]
    if 0 < x < w - 3: out[:, max(0, x-3):min(w, x+3)] = (255, 245, 210)
    return out

def detect_beats(audio_path, *, start_s: float = 0.0, dur: float = DURATION, ffmpeg: str = "ffmpeg") -> list[float]:
    import numpy as np
    try: raw = subprocess.check_output([ffmpeg, "-v", "error", "-ss", f"{start_s:.3f}", "-t", f"{dur:.3f}", "-i", str(audio_path), "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], timeout=20)
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired): return []
    if len(raw) < 3200: return []
    hop = 640  # 40ms frames = 25 Hz onset envelope
    env = np.sqrt(np.mean((np.frombuffer(raw, np.int16).astype(np.float32)[:len(raw)//2//hop*hop].reshape(-1, hop) / 32768.0) ** 2, axis=1) + 1e-12)
    flux = np.maximum(0.0, np.diff(env, prepend=env[0]))
    thresh = float(np.mean(flux) + 1.15 * np.std(flux))
    peaks, last = [], -999
    for i in range(1, len(flux) - 1):
        if flux[i] > thresh and flux[i] >= flux[i-1] and flux[i] > flux[i+1] and i - last >= 8:
            peaks.append(round(i * hop / 16000.0, 3)); last = i
    return peaks

def plan_timeline(manifest: dict, beats: list[float] | None = None) -> list[dict]:
    shots, end = manifest["shots"], manifest.get("endcard")
    end_n = round(float(end["dur"]) * FPS) if end else 0
    if end_n > ENDCARD_MAX: raise ValueError("endcard must be <= 2.5 s (60 frames)")
    bounds = [0]
    for shot in shots:
        if float(shot.get("speed", 1.0)) < MIN_SPEED or not 1.0 <= float(shot.get("zoom", 1.0)) <= MAX_ZOOM:
            raise ValueError(f"shot {shot.get('src')}: speed must be >= {MIN_SPEED}x and zoom within 1.0-{MAX_ZOOM}x")
        bounds.append(bounds[-1] + round(float(shot["dur"]) * FPS))
    if abs(bounds[-1] + end_n - TOTAL) > 1: raise ValueError(f"shots + endcard must total {DURATION}s ({TOTAL}f), got {bounds[-1]+end_n}")
    bounds[-1] = TOTAL - end_n
    for i in range(1, len(bounds) - 1):
        near = min((round(b * FPS) for b in beats or []), key=lambda f: abs(f - bounds[i]), default=None)
        if near is not None and abs(near - bounds[i]) <= 6 and bounds[i-1] + MIN_SHOT <= near <= bounds[i+1] - MIN_SHOT: bounds[i] = near
    return [{**s, "start": a, "end": b} for s, a, b in zip(shots, bounds, bounds[1:])] + ([{**end, "endcard": True, "start": TOTAL-end_n, "end": TOTAL}] if end else [])

def _fit(frame, zoom: float = 1.0):
    import cv2
    h, w = frame.shape[:2]; s = max(W / w, H / h) * zoom; cw, ch = W / s, H / s
    return cv2.resize(frame[int((h-ch)/2):int((h+ch)/2), int((w-cw)/2):int((w+cw)/2)], (W, H), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LANCZOS4)

def _under(base: Path, rel: str) -> Path:
    root = base.resolve()
    if not (p := (root / rel).resolve()).is_relative_to(root): raise ValueError(f"path escapes manifest dir: {rel}")
    return p

def _segment_frames(seg: dict, base: Path):
    import cv2
    from ..qa.engine import _imread
    n = seg["end"] - seg["start"]
    if seg.get("endcard"):
        if (raw := _imread(_under(base, seg["image"]))) is None: raise FileNotFoundError(seg["image"])
        card = _fit(raw); yield from (card for _ in range(n)); return
    cap, pos, frame = cv2.VideoCapture(str(_under(base, seg["src"]))), -1, None
    src_fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    if not 1 <= src_fps <= 240: src_fps = FPS
    try:
        if (t_in := float(seg.get("in", 0.0))) > 1.0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_f := max(0, round(t_in * src_fps) - 2)); pos = start_f - 1
        for k in range(n):
            target = round((t_in + k * float(seg.get("speed", 1.0)) / FPS) * src_fps)
            while pos < target:
                ok, frame = cap.read()
                if not ok: raise ValueError(f"{seg['src']}: source shorter than its shot")
                pos += 1
            z_base = float(seg.get("zoom", 1.0))
            z = z_base + 0.035 * max(0.0, 1.0 - k / 6.0) ** 2 if z_base > 1.0 else z_base
            yield _fit(frame, z)
    finally: cap.release()

def _mix(audio: dict, base: Path, offset: int) -> tuple[list[str], str] | None:
    tracks = ([{"path": audio["bgm"], "at": 0.0, "gain_db": audio.get("bgm_gain_db", 0.0), **({"in": audio["bgm_in"], "dur": audio.get("bgm_dur", DURATION)} if "bgm_in" in audio else {})}] if audio.get("bgm") else [])
    tracks += [f if isinstance(f, dict) else {"path": f, "at": 0.0} for f in audio.get("foley", [])]
    if not tracks: return None
    parts = [f"[{offset+i}:a]" + (f"atrim={t.get('in',0.0)}:{t.get('in',0.0)+t.get('dur',DURATION)},asetpts=PTS-STARTPTS," if "dur" in t or "in" in t else "")
             + f"adelay={int(t.get('at',0)*1000)}:all=1,volume={t.get('gain_db',0.0)}dB[a{i}]" for i, t in enumerate(tracks)]
    amix = "".join(f"[a{i}]" for i in range(len(tracks))) + f"amix=inputs={len(tracks)}:normalize=0:duration=longest"
    return [arg for t in tracks for arg in ("-i", str(_under(base, t["path"])))], ";".join(parts) + f";{amix},apad,atrim=0:{DURATION},alimiter=limit=0.50:attack=2:release=40:level=false"

def assemble_viral_film(manifest_path, out_mp4, *, ffmpeg: str | None = None, preset: str = "medium") -> dict:
    from ..qa.engine import _imread
    from .master import _filter, ffmpeg_exe, parse_measurement
    manifest_path, out = Path(manifest_path), Path(out_mp4)
    if out.exists(): raise FileExistsError(out)
    manifest, base = json.loads(manifest_path.read_text(encoding="utf-8")), manifest_path.parent
    exe, audio = ffmpeg or ffmpeg_exe(), manifest.get("audio", {})
    beats = detect_beats(_under(base, audio["bgm"]), start_s=float(audio.get("bgm_in", 0.0)), dur=float(audio.get("bgm_dur", DURATION)), ffmpeg=exe) if manifest.get("beat_snap") and audio.get("bgm") else []
    plan, placements, tmp = plan_timeline(manifest, beats), [], out.with_name(out.stem + ".video.tmp.mp4")
    enc = subprocess.Popen([exe, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", preset, "-crf", "19", "-pix_fmt", "yuv420p", str(tmp)], stdin=subprocess.PIPE)
    try:
        for seg in plan:
            pack, layers = seg.get("pack"), None
            if pack:
                layers = pack_layers((H, W), _imread(_under(base, pack["path"]), -1), pack["box"], pack.get("shadow_alpha", 0.45), tuple(pack.get("key_dir", (0.4, -0.6))))
                placements.append({k: layers[k] for k in ("box", "scale", "jitter_px")} | {"path": pack["path"], "frame": (seg["start"]+seg["end"])//2, "frames": [seg["start"], seg["end"]]})
            texts = seg.get("text") or []
            rev, rev_s = seg.get("reveal"), min(float(seg.get("reveal_s", 0.45)), max(0.1, (seg["end"] - seg["start"]) / FPS))
            for k, frame in enumerate(_segment_frames(seg, base)):
                if rev and (k / FPS) < rev_s: frame = apply_reveal(frame, (k + 0.5) / (rev_s * FPS), rev)
                p = min(1.0, (k + 1) / 7.0)
                frame = apply_layers(frame, layers, p, -int(round(22 * (1.0 - p) ** 2))) if layers else frame
                for t in texts if isinstance(texts, list) else [texts]:
                    frame = render_kinetic_text(frame, t["text"], k / FPS - float(t.get("at", 0.0)), kind=t.get("kind", "pop"), font_path=manifest.get("font"), size=t.get("size", 88), anchor=t.get("anchor", 0.28))
                enc.stdin.write(frame.tobytes())
    finally:
        enc.stdin.close()
        if enc.wait() != 0: raise RuntimeError("ffmpeg video encode failed")
    measured, mix = None, _mix(audio, base, 1)
    if mix:
        i0, f0 = _mix(audio, base, 0)
        measured = parse_measurement(subprocess.run([exe, "-hide_banner", "-nostdin", *i0, "-filter_complex", f0 + "," + _filter(LUFS, TRUE_PEAK, 11.0), "-f", "null", "-"], capture_output=True, text=True).stderr)
        tail = ["-filter_complex", f"{mix[1]},{_filter(LUFS, TRUE_PEAK, 11.0, measured)},aresample=48000,alimiter=limit=0.80:attack=2:release=40:level=false[aout]", "-map", "0:v", "-map", "[aout]", "-c:a", "aac", "-b:a", "256k", "-ar", "48000"]
    subprocess.run([exe, "-hide_banner", "-nostdin", "-loglevel", "error", "-n", "-i", str(tmp), *(mix[0] if mix else []), *(tail if mix else []), "-c:v", "copy", "-t", str(DURATION), "-movflags", "+faststart", str(out)], check=True)
    tmp.unlink(missing_ok=True)
    report = {"output": out.name, "width": W, "height": H, "fps": FPS, "frames": TOTAL, "beats_used": bool(beats),
              "shots": [{k: v for k, v in s.items() if k != "text"} for s in plan if not s.get("endcard")],
              "endcard": next((s for s in plan if s.get("endcard")), None), "placements": placements, "loudness_measured": measured, "audio": "mixed" if mix else "none", "disposition": "HOLD"}
    out.with_suffix(".assembly.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
