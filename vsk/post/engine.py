"""30s vertical film assembly (1080x1920, 24fps, 720f): grounded native-pixel packs, safe captions, beat snap & -14 LUFS mix (HOLD)."""
from __future__ import annotations
import json, math, subprocess
from pathlib import Path

W, H, FPS, DURATION = 1080, 1920, 24, 30.0
TOTAL, ENDCARD_MAX, MIN_SHOT, SAFE = int(FPS * DURATION), 60, 12, {"top": 0.12, "bottom": 0.20, "side": 0.06}
MIN_SPEED, MAX_ZOOM, LUFS, TRUE_PEAK = 0.8, 1.2, -14.0, -1.5

safe_box = lambda w=W, h=H: (int(w * SAFE["side"]), int(h * SAFE["top"]), int(w * (1 - SAFE["side"])), int(h * (1 - SAFE["bottom"])))

def pack_layers(bg_or_shape, pack_bgra, box, shadow_alpha: float = 0.58, key_dir=(0.4, -0.6), reflect_alpha: float = 0.14) -> dict:
    """Grounded native-pixel placement (scale <= 1.0, 0.00 px jitter) with rim decontamination, scene match, 3-tier shadow & reflection."""
    import cv2, numpy as np
    x, y, w, h = (int(round(v)) for v in box)
    if pack_bgra is None: raise FileNotFoundError("pack image not readable")
    if pack_bgra.ndim == 2 or pack_bgra.shape[2] != 4:
        pack_bgra = cv2.cvtColor(pack_bgra, cv2.COLOR_GRAY2BGRA if pack_bgra.ndim == 2 else cv2.COLOR_BGR2BGRA)
    scale = max(w / pack_bgra.shape[1], h / pack_bgra.shape[0])
    if scale > 1.0 + 1e-9: raise ValueError(f"native pixel rule: pack would be upscaled x{scale:.3f} (max 1.0)")
    if scale < 1.0: pack_bgra = cv2.resize(pack_bgra, (max(1, round(pack_bgra.shape[1]*scale)), max(1, round(pack_bgra.shape[0]*scale))), interpolation=cv2.INTER_AREA)
    has_bg = isinstance(bg_or_shape, np.ndarray) and bg_or_shape.ndim == 3
    (ph, pw), (fh, fw) = pack_bgra.shape[:2], (bg_or_shape.shape[:2] if has_bg else bg_or_shape[:2])
    if x < 0 or y < 0 or x + pw > fw or y + ph > fh: raise ValueError("pack box must lie fully inside the frame")

    a = pack_bgra[..., 3].astype(np.float32) / 255.0
    rgb = pack_bgra[..., :3].astype(np.float32)
    # Decontaminate outer semi-transparent rim RGB from opaque core so bright scanner backdrops never halo on dark stone
    core = cv2.erode((a >= 0.98).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool)
    if not core.any(): core = a >= 0.95
    if core.any():
        decon, valid = rgb.copy(), core.copy()
        for _ in range(4):
            need = (~valid) & (a > 0.0)
            if not need.any(): break
            vf = valid.astype(np.float32)
            den = cv2.boxFilter(vf, -1, (3, 3), normalize=False)
            upd = need & (den > 0.01)
            if not upd.any(): break
            num = cv2.boxFilter(decon * vf[..., None], -1, (3, 3), normalize=False)
            decon[upd], valid[upd] = num[upd] / den[upd, None], True
        rim_px = (a > 0.0) & (~core)
        rgb[rim_px] = decon[rim_px]

    kx, ky = np.asarray(key_dir, np.float32) / (float(np.hypot(*key_dir)) or 1.0)
    ux = np.linspace(-1.0, 1.0, pw, dtype=np.float32)[None, :]
    uy = np.linspace(-1.0, 1.0, ph, dtype=np.float32)[:, None]
    uv = np.linspace(0.0, 1.0, ph, dtype=np.float32)[:, None]
    dir_shade = np.clip(0.955 + 0.065 * (ux * kx + uy * ky), 0.87, 1.02) * np.where(uv > 0.90, 1.0 - 0.14 * (uv - 0.90) / 0.10, 1.0)
    rgb = np.clip(rgb * dir_shade[..., None], 0, 255)

    bg_luma, refl = 0.25, None
    if has_bg:
        pad = max(24, int(min(pw, ph) * 0.12))
        patch = bg_or_shape[max(0, y - pad):min(fh, y + ph + pad), max(0, x - pad):min(fw, x + pw + pad)].astype(np.float32)
        bg_luma = float(patch.mean()) / 255.0
        bg_tint = patch.mean(axis=(0, 1))
        exp_s = float(np.clip(0.90 + 0.09 * bg_luma, 0.90, 0.99))
        rgb = rgb * exp_s + (bg_tint[None, None, :] - rgb) * (0.07 * (a[..., None] > 0.05))
        bg_blur = cv2.GaussianBlur(bg_or_shape[y:y+ph, x:x+pw].astype(np.float32), (0, 0), 4.0)
        wrap_ring = np.clip(a - cv2.erode(a, np.ones((3, 3), np.uint8), iterations=2), 0.0, 1.0) * a * 0.15
        rgb = rgb * (1.0 - wrap_ring[..., None]) + bg_blur * wrap_ring[..., None]
        bg_crop = bg_or_shape[y:y+ph, x:x+pw].astype(np.float32)
        g_std = float(np.clip((bg_crop - cv2.GaussianBlur(bg_crop, (0, 0), 1.2)).std(), 1.2, 3.2))
        rgb = rgb + np.random.default_rng(pw * 1009 + ph).normal(0.0, g_std * 0.8, (ph, pw, 1)).astype(np.float32) * (a[..., None] > 0.05)

    # Tier 1-2: exact bottom-contour contact AO + directional cast shadow & behind-pack soft drop
    col_ok = (a > 0.25).any(axis=0)
    y_bot = np.where(col_ok, ph - 1 - np.argmax((a > 0.25)[::-1], axis=0), ph - 1)
    ao = np.zeros((fh, fw), np.float32)
    for c in np.flatnonzero(col_ok): ao[min(fh - 1, y + int(y_bot[c])), x + int(c)] = 1.0
    ao_core = cv2.GaussianBlur(ao, (0, 0), 3.0, borderType=cv2.BORDER_CONSTANT)
    ao_soft = cv2.GaussianBlur(ao, (0, 0), max(6.0, ph * 0.032), borderType=cv2.BORDER_CONSTANT)
    ao_mix = np.clip(np.maximum(ao_core / max(1e-4, float(ao_core.max())) * 0.92, ao_soft / max(1e-4, float(ao_soft.max())) * 0.56), 0.0, 1.0)
    ground = min(fh - 1, y + int(np.median(y_bot[col_ok])) if col_ok.any() else y + ph - 1)
    flat = np.ascontiguousarray(cv2.resize(a, (pw, max(1, int(ph * 0.30))), interpolation=cv2.INTER_AREA)[::-1])
    cast = cv2.GaussianBlur(cv2.warpAffine(flat, np.float32([[1, float(-kx / max(abs(ky), 0.25)), x], [0, 1, ground]]), (fw, fh)), (0, 0), max(4.0, ph * 0.038), borderType=cv2.BORDER_CONSTANT) * 0.78
    dx, dy_s = int(round(-kx * pw * 0.07)), int(round(max(4, -ky * ph * 0.035)))
    drop = cv2.GaussianBlur(cv2.warpAffine(a, np.float32([[1, 0, x + dx], [0, 1, y + dy_s]]), (fw, fh)), (0, 0), max(3.5, ph * 0.032), borderType=cv2.BORDER_CONSTANT) * 0.50
    darken = 1.0 - shadow_alpha * np.clip(np.maximum.reduce([ao_mix, cast, drop]), 0.0, 1.0)
    ys, xs = np.nonzero(darken < 0.999)
    region = (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1) if ys.size else (0, 0, 0, 0)

    # Tier 3: subtle tabletop reflection hugging real curved bottom seam
    rh = max(0, min(int(ph * 0.24), fh - (y + int(y_bot.min()) + 1))) if has_bg and col_ok.any() else 0
    if rh >= 6 and reflect_alpha > 0:
        eff_r = float(reflect_alpha) * float(np.clip(1.15 - bg_luma, 0.28, 1.0))
        ry0 = y + int(y_bot.min()) + 1; ry1 = min(fh, y + int(y_bot.max()) + 1 + rh)
        r_rgb, r_a = np.zeros((ry1 - ry0, pw, 3), np.float32), np.zeros((ry1 - ry0, pw), np.float32)
        cs = np.flatnonzero(col_ok)
        for d in range(rh):
            sr = np.clip(y_bot[cs] - d, 0, ph - 1); dr = y + y_bot[cs] + 1 + d - ry0
            ok = dr < (ry1 - ry0)
            fade = ((1.0 - d / rh) ** 1.6) * eff_r
            r_rgb[dr[ok], cs[ok]], r_a[dr[ok], cs[ok]] = rgb[sr[ok], cs[ok]], a[sr[ok], cs[ok]] * fade
        refl = {"y0": ry0, "y1": ry1, "x0": x, "x1": x + pw, "rgb": cv2.GaussianBlur(r_rgb, (0, 0), 3.6), "alpha": cv2.GaussianBlur(r_a, (0, 0), 3.2)[..., None]}
    else: refl = None
    return {"darken": darken, "region": region, "rgb": np.clip(rgb, 0, 255), "alpha": a[..., None], "refl": refl, "x": x, "y": y, "box": [x, y, pw, ph], "scale": round(scale, 6), "jitter_px": 0.0}

def apply_layers(frame_bgr, layers: dict, opacity: float = 1.0, dy: int = 0, shadow_op: float | None = None):
    import numpy as np
    out, (y0, y1, x0, x1), op = frame_bgr.copy(), layers["region"], max(0.0, min(1.0, float(opacity)))
    sop = op if shadow_op is None else max(0.0, min(1.0, float(shadow_op)))
    if y1 > y0 and x1 > x0 and sop > 0:
        out[y0:y1, x0:x1] = (out[y0:y1, x0:x1] * (1.0 - sop * (1.0 - layers["darken"][y0:y1, x0:x1, None]))).astype(np.uint8)
    if (rf := layers.get("refl")) and sop > 0:
        ry0, ry1, rx0, rx1 = rf["y0"], rf["y1"], rf["x0"], rf["x1"]
        ra = rf["alpha"] * sop
        out[ry0:ry1, rx0:rx1] = np.clip(rf["rgb"] * ra + out[ry0:ry1, rx0:rx1] * (1.0 - ra), 0, 255).astype(np.uint8)
    (ph, pw), x, ty = layers["alpha"].shape[:2], layers["x"], layers["y"] + int(dy)
    yt, yb = max(0, ty), min(out.shape[0], ty + ph)
    if yt < yb and op > 0:
        sy, ey = yt - ty, yt - ty + (yb - yt); a = layers["alpha"][sy:ey] * op
        out[yt:yb, x:x+pw] = np.clip(layers["rgb"][sy:ey] * a + out[yt:yb, x:x+pw] * (1 - a), 0, 255).astype(np.uint8)
    return out

grounded_pack_composite = lambda frame_bgr, pack_bgra, box, shadow_alpha=0.58, key_dir=(0.4, -0.6), reflect_alpha=0.14: apply_layers(frame_bgr, pack_layers(frame_bgr, pack_bgra, box, shadow_alpha, key_dir, reflect_alpha))

def _font(path: str | None, size: int):
    from PIL import ImageFont
    for c in ([path] if path else []) + ["DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf", "msjhbd.ttc"]:
        try: return ImageFont.truetype(c, size)
        except OSError: continue
    return ImageFont.load_default(size)

_pop = lambda t: 0.0 if t < 0 else 0.55 + 0.6*t/0.12 if t < 0.12 else 1.15 - 0.15*min(1.0, (t-0.12)/0.13)

def render_kinetic_text(frame_bgr, text: str, t: float, *, kind: str = "pop", font_path: str | None = None, size: int = 88, anchor: float = 0.28):
    """Punch-pop beat caption, spec plate, bottom subtitle pill, or top hook banner inside safe margins."""
    import numpy as np
    from PIL import Image, ImageDraw
    is_pop = kind == "pop"
    if (s := _pop(t) if is_pop else float(t >= 0)) <= 0 or not text: return frame_bgr.copy()
    h, w = frame_bgr.shape[:2]; x0, y0, x1, y1 = safe_box(w, h)
    img, layer = Image.fromarray(np.ascontiguousarray(frame_bgr[..., ::-1])).convert("RGBA"), Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw, px, pad = ImageDraw.Draw(layer), max(8, int(size * s)), 16
    while True:
        font, stroke, lines = _font(font_path, px), (max(2, px // 12) if kind in ("pop", "subtitle", "hook_banner") else 0), []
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
    if kind in ("spec", "subtitle", "hook_banner"):
        fill = (16, 18, 24, 195) if kind == "subtitle" else ((200, 48, 28, 220) if kind == "hook_banner" else (0, 0, 0, 150))
        draw.rounded_rectangle((x0, top - pad, x1, top + lh * len(lines) + pad), radius=pad, fill=fill)
        if kind == "subtitle":
            draw.rectangle((x0 + 6, top - pad + 8, x0 + 12, top + lh * len(lines) + pad - 8), fill=(255, 196, 64, 255))
    for i, line in enumerate(lines):
        draw.text(((w - draw.textlength(line, font=font)) / 2, top + i * lh), line, font=font, fill=(255, 255, 255, 255), stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
    return np.asarray(Image.alpha_composite(img, layer).convert("RGB"))[..., ::-1].copy()

TRANSITIONS = ("cut", "crossfade", "whip_left", "whip_right", "zoom_punch", "flash_white", "luma_wipe", "dip_black")

def apply_transition(prev_bgr, next_bgr, progress: float, kind: str = "cut"):
    """Blend two 1080x1920 BGR frames across 8 viral editorial transitions."""
    import cv2, numpy as np
    p = max(0.0, min(1.0, float(progress)))
    if kind == "cut": return next_bgr
    if kind == "crossfade": return cv2.addWeighted(prev_bgr, 1.0 - p, next_bgr, p, 0.0)
    if kind == "flash_white":
        return np.clip(cv2.addWeighted(prev_bgr, 1.0 - p, next_bgr, p, 0.0).astype(np.float32) + 210.0 * math.sin(math.pi * p) ** 2, 0, 255).astype(np.uint8)
    if kind == "dip_black":
        src, w = (prev_bgr, 1.0 - p * 2.0) if p < 0.5 else (next_bgr, (p - 0.5) * 2.0)
        return (src.astype(np.float32) * max(0.0, min(1.0, w))).astype(np.uint8)
    if kind == "zoom_punch":
        z, (fh, fw) = 1.0 + 0.14 * (p if p < 0.5 else (1.0 - p)), prev_bgr.shape[:2]
        cw, ch = max(1, int(round(fw / z))), max(1, int(round(fh / z)))
        x0, y0 = (fw - cw) // 2, (fh - ch) // 2
        pa = cv2.resize(prev_bgr[y0:y0+ch, x0:x0+cw], (fw, fh), interpolation=cv2.INTER_LINEAR)
        pb = cv2.resize(next_bgr[y0:y0+ch, x0:x0+cw], (fw, fh), interpolation=cv2.INTER_LINEAR)
        return cv2.addWeighted(pa, 1.0 - p, pb, p, 0.0)
    h, w = prev_bgr.shape[:2]
    if kind == "luma_wipe":
        x = int(w * (0.5 - 0.5 * math.cos(math.pi * p)))
        out = prev_bgr.copy(); out[:, :x] = next_bgr[:, :x]; return out
    sgn = -1 if kind == "whip_left" else 1
    shift = int(round(sgn * w * p))
    a = np.roll(prev_bgr, shift, axis=1)
    b = np.roll(next_bgr, shift - sgn * w, axis=1)
    k = max(3, int(round(35 * math.sin(math.pi * p))) | 1)
    ker = np.zeros((k, k), dtype=np.float32); ker[k // 2, :] = 1.0 / k
    out = a.copy()
    if sgn > 0: out[:, :min(w, max(0, shift))] = b[:, :min(w, max(0, shift))]
    else: out[:, max(0, w + shift):] = b[:, max(0, w + shift):]
    return cv2.filter2D(out, -1, ker)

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
    dur = float(manifest.get("duration", DURATION))
    total = round(dur * FPS)
    shots, end = manifest["shots"], manifest.get("endcard")
    end_n = round(float(end["dur"]) * FPS) if end else 0
    if end_n > ENDCARD_MAX: raise ValueError("endcard must be <= 2.5 s (60 frames)")
    bounds = [0]
    for shot in shots:
        if float(shot.get("speed", 1.0)) < MIN_SPEED or not 1.0 <= float(shot.get("zoom", 1.0)) <= MAX_ZOOM or not 1.0 <= float(shot.get("zoom_end", shot.get("zoom", 1.0))) <= MAX_ZOOM:
            raise ValueError(f"shot {shot.get('src')}: speed must be >= {MIN_SPEED}x and zoom within 1.0-{MAX_ZOOM}x")
        bounds.append(bounds[-1] + round(float(shot["dur"]) * FPS))
    if abs(bounds[-1] + end_n - total) > 2: raise ValueError(f"shots + endcard must total {dur}s ({total}f), got {bounds[-1]+end_n}")
    bounds[-1] = total - end_n
    for i in range(1, len(bounds) - 1):
        near = min((round(b * FPS) for b in beats or []), key=lambda f: abs(f - bounds[i]), default=None)
        if near is not None and abs(near - bounds[i]) <= 6 and bounds[i-1] + MIN_SHOT <= near <= bounds[i+1] - MIN_SHOT: bounds[i] = near
    return [{**s, "start": a, "end": b} for s, a, b in zip(shots, bounds, bounds[1:])] + ([{**end, "endcard": True, "start": total-end_n, "end": total}] if end else [])

def _fit(frame, zoom: float = 1.0, crop_x: float = 0.0, crop_y: float = 0.0, out_w: int = W, out_h: int = H):
    import cv2, numpy as np
    h, w = frame.shape[:2]
    s = max(out_w / w, out_h / h) * float(zoom)
    cw, ch = out_w / s, out_h / s
    cx_norm = max(-1.0, min(1.0, float(crop_x)))
    cy_norm = max(-1.0, min(1.0, float(crop_y)))
    x0 = max(0.0, min(max(0.0, w - cw), (w - cw) * 0.5 * (1.0 + cx_norm)))
    y0 = max(0.0, min(max(0.0, h - ch), (h - ch) * 0.5 * (1.0 + cy_norm)))
    M = np.array([[s, 0.0, -x0 * s], [0.0, s, -y0 * s]], dtype=np.float32)
    return cv2.warpAffine(
        frame,
        M,
        (int(out_w), int(out_h)),
        flags=cv2.INTER_AREA if s < 1.0 else cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_REFLECT_101,
    )

def _under(base: Path, rel: str) -> Path:
    root = base.resolve()
    if not (p := (root / rel).resolve()).is_relative_to(root): raise ValueError(f"path escapes manifest dir: {rel}")
    return p

def _segment_frames(seg: dict, base: Path, out_w: int = W, out_h: int = H):
    import cv2
    from ..qa.engine import _imread
    n = seg["end"] - seg["start"]
    if seg.get("endcard"):
        if (raw := _imread(_under(base, seg["image"]))) is None: raise FileNotFoundError(seg["image"])
        card = _fit(raw, out_w=out_w, out_h=out_h); yield from (card for _ in range(n)); return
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
            z_base, z_end = float(seg.get("zoom", 1.0)), float(seg.get("zoom_end", seg.get("zoom", 1.0)))
            z = z_base + (z_end - z_base) * (k / max(1, n - 1)) if abs(z_end - z_base) > 1e-4 else (z_base + 0.03 * max(0.0, 1.0 - k / 6.0) ** 2 if z_base > 1.0 else z_base)
            yield _fit(frame, z, float(seg.get("crop_x", 0.0)), float(seg.get("crop_y", 0.0)), out_w=out_w, out_h=out_h)
    finally: cap.release()

def _mix(audio: dict, base: Path, offset: int, total_dur: float = DURATION) -> tuple[list[str], str] | None:
    bgm_in = [{"path": audio["bgm"], "at": 0.0, "gain_db": audio.get("bgm_gain_db", 0.0), "_bgm": True, **({"in": audio["bgm_in"], "dur": audio.get("bgm_dur", total_dur)} if "bgm_in" in audio else {})}] if audio.get("bgm") else []
    foleys = [{**f, "_foley": True} if isinstance(f, dict) else {"path": f, "at": 0.0, "_foley": True} for f in audio.get("foley", [])]
    voices = [{**(v if isinstance(v, dict) else {"path": v}), "_voice": True} for v in audio.get("voice", [])]
    tracks = bgm_in + foleys + voices
    if not tracks: return None
    parts, bgm_lbl, other_lbls, voice_lbls = [], None, [], []
    fade_st = max(0.5, round(total_dur - 0.85, 2))
    v_prep = str(audio.get("voice_preprocess", "natural")).lower()
    duck_mode = str(audio.get("duck_mode", "cinema")).lower()
    for i, t in enumerate(tracks):
        dur = float(t.get("dur", total_dur))
        trim = f"atrim={t.get('in',0.0)}:{t.get('in',0.0)+dur},asetpts=PTS-STARTPTS," if "dur" in t or "in" in t else ""
        if t.get("_bgm"):
            fade = f"afade=t=in:st=0:d=0.10,afade=t=out:st={fade_st:.2f}:d=0.85,"
            bgm_lbl = f"[a{i}]"
        elif t.get("_voice"):
            prep = str(t.get("preprocess", v_prep)).lower()
            if prep == "broadcast" and not t.get("natural"):
                v_chain = "highpass=f=80,dynaudnorm=f=150:g=11,"
            else:
                v_chain = "highpass=f=85,lowpass=f=11000,acompressor=threshold=-20dB:ratio=2.2:attack=10:release=120:makeup=2,"
            fade = f"{v_chain}afade=t=in:st=0:d=0.02,afade=t=out:st={max(0.0,dur-0.04):.3f}:d=0.04,"
            voice_lbls.append(f"[a{i}]")
        else:
            fade = f"highpass=f=45,afade=t=in:st=0:d={min(0.05,dur*0.2):.3f},afade=t=out:st={max(0.0,dur-min(0.07,dur*0.25)):.3f}:d={min(0.07,dur*0.25):.3f},"
            other_lbls.append(f"[a{i}]")
        parts.append(f"[{offset+i}:a]{trim}{fade}adelay={int(t.get('at',0)*1000)}:all=1,volume={t.get('gain_db',0.0)}dB[a{i}]")
    mix_inputs = list(other_lbls)
    if voice_lbls:
        vbus = voice_lbls[0] if len(voice_lbls) == 1 else f"{''.join(voice_lbls)}amix=inputs={len(voice_lbls)}:normalize=0:duration=longest[vbus]"
        if len(voice_lbls) > 1:
            parts.append(vbus); vsrc = "[vbus]"
        else:
            vsrc = vbus
        if bgm_lbl:
            bgm_pipe = bgm_lbl
            if audio.get("bgm_smooth"):
                parts.append(f"{bgm_lbl}acompressor=threshold=-22dB:ratio=2.6:attack=15:release=180:makeup=2.2[bgsm]")
                bgm_pipe = "[bgsm]"
            if duck_mode == "hard":
                sc_th, sc_rt, sc_at, sc_rl, sc_kn = 0.02, 6.0, 15, 250, 2.8
            else:
                sc_th = float(audio.get("sidechain_threshold", 0.055))
                sc_rt = float(audio.get("sidechain_ratio", 2.4))
                sc_at = float(audio.get("sidechain_attack", 110))
                sc_rl = float(audio.get("sidechain_release", 600))
                sc_kn = float(audio.get("sidechain_knee", 6))
            parts.append(f"{vsrc}asplit[vplay][vkey]")
            parts.append(f"{bgm_pipe}[vkey]sidechaincompress=threshold={sc_th}:ratio={sc_rt}:attack={sc_at}:release={sc_rl}:knee={sc_kn}:makeup=1[bgduck]")
            mix_inputs = ["[bgduck]"] + mix_inputs + ["[vplay]"]
        else:
            mix_inputs.append(vsrc)
    elif bgm_lbl:
        if audio.get("bgm_smooth"):
            parts.append(f"{bgm_lbl}acompressor=threshold=-22dB:ratio=2.6:attack=15:release=180:makeup=2.2[bgsm]")
            mix_inputs = ["[bgsm]"] + mix_inputs
        else:
            mix_inputs = [bgm_lbl] + mix_inputs
    amix = "".join(mix_inputs) + f"amix=inputs={len(mix_inputs)}:normalize=0:duration=longest"
    pre_lim = float(audio.get("pre_limiter", 0.82))
    return [arg for t in tracks for arg in ("-i", str(_under(base, t["path"])))], ";".join(parts) + f";{amix},apad,atrim=0:{total_dur},alimiter=limit={pre_lim:.2f}:attack=2:release=40:level=false"

def select_clean_bgm_window(audio_path, dur: float = DURATION, *, step_s: float = 0.5, ffmpeg: str = "ffmpeg") -> float:
    """Scan BGM track to pick the continuous window with fewest O-1 >6 dB drops."""
    import numpy as np
    from ..invariants import check_bgm_o1_continuity
    raw = subprocess.run([ffmpeg, "-hide_banner", "-nostdin", "-v", "error", "-i", str(audio_path), "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], capture_output=True).stdout
    total_s = (len(raw) // 2) / 16000.0
    if total_s <= dur + 1.0:
        return 0.0
    best_st, best_score = 0.0, (10**9, 10**9)
    max_st = max(0.0, total_s - dur - 1.5)
    t = 0.0
    while t <= max_st:
        chk = check_bgm_o1_continuity(audio_path, start_s=t, dur=dur, exempt_tail_s=1.2, ffmpeg=ffmpeg)
        score = (int(chk.get("drops_03s", 0)), int(chk.get("drops_01s", 0)))
        if score < best_score:
            best_score, best_st = score, round(t, 2)
            if best_score == (0, 0):
                break
        t += max(0.5, step_s * 4.0)
    return best_st


def assemble_viral_film(manifest_path, out_mp4, *, ffmpeg: str | None = None, preset: str = "medium") -> dict:
    from ..pack3d import load_3d_passes, pack3d_fast_passes, relight_pack_3d
    from ..qa.engine import _imread
    from .master import _filter, ffmpeg_exe, parse_measurement
    manifest_path, out = Path(manifest_path), Path(out_mp4)
    if out.exists(): raise FileExistsError(out)
    manifest, base = json.loads(manifest_path.read_text(encoding="utf-8")), manifest_path.parent
    mw, mh = int(manifest.get("width", W)), int(manifest.get("height", H))
    total_dur = float(manifest.get("duration", DURATION)); total_frames = round(total_dur * FPS)
    exe, audio = ffmpeg or ffmpeg_exe(), dict(manifest.get("audio", {}))
    use_snap = bool(manifest.get("beat_snap")) and (
        bool(manifest.get("force_beat_snap"))
        or (str(manifest.get("dialogue_mode", "")) != "synced_on_camera" and str(manifest.get("mode", "")) != "drama")
    )
    beats = detect_beats(_under(base, audio["bgm"]), start_s=float(audio.get("bgm_in", 0.0)), dur=float(audio.get("bgm_dur", total_dur)), ffmpeg=exe) if use_snap and audio.get("bgm") else []
    plan, placements, tmp = plan_timeline(manifest, beats), [], out.with_name(out.stem + ".video.tmp.mp4")
    # Support native synchronized clip audio when shots declare clip_audio=True without duplicate manual voice entries
    existing_v = [dict(v) if isinstance(v, dict) else {"path": v} for v in audio.get("voice", [])]
    for seg in plan:
        if seg.get("clip_audio") and seg.get("src") and not seg.get("endcard"):
            st_s, en_s = seg["start"] / FPS, seg["end"] / FPS
            overlaps = any(min(en_s, float(v.get("at", 0.0)) + float(v.get("dur", 0.0))) - max(st_s, float(v.get("at", 0.0))) > 0.15 for v in existing_v)
            if not overlaps:
                existing_v.append({"path": seg["src"], "in": float(seg.get("in", 0.0)), "dur": round(en_s - st_s, 3), "at": round(st_s, 3), "gain_db": float(seg.get("clip_audio_gain_db", 0.0)), "natural": True})
    if existing_v:
        audio["voice"] = existing_v
    seg_imgs: list[list] = []
    for seg in plan:
        pack, layers, passes_3d = seg.get("pack"), None, None
        bg_ref = _fit(_imread(_under(base, seg["image"])), out_w=mw, out_h=mh) if seg.get("endcard") and seg.get("image") else None
        if pack:
            pk_mode = pack.get("mode", "2d_legacy")
            if pk_mode == "3d_cycles" and pack.get("passes_dir") and (_under(base, pack["passes_dir"]) / "meta.json").is_file():
                passes_3d = load_3d_passes(_under(base, pack["passes_dir"]))
                placements.append({"box": passes_3d["box"], "scale": passes_3d["scale"], "jitter_px": 0.0, "mode": "3d_cycles",
                                   "passes_dir": pack["passes_dir"], "frame": (seg["start"]+seg["end"])//2, "frames": [seg["start"], seg["end"]]})
            elif pk_mode == "3d_perspective" and pack.get("path"):
                ref0 = bg_ref if bg_ref is not None else next(_segment_frames(seg, base, out_w=mw, out_h=mh), None)
                bg_use = ref0 if ref0 is not None else np.zeros((mh, mw, 3), dtype=np.uint8)
                passes_3d = pack3d_fast_passes(bg_use, _imread(_under(base, pack["path"]), -1), pack["box"],
                                               form_factor=pack.get("form_factor", "box"), key_dir=tuple(pack.get("key_dir", (0.4, -0.6))),
                                               shadow_alpha=pack.get("shadow_alpha", 0.62), reflect_alpha=float(pack.get("reflect_alpha", 0.16)))
                placements.append({"box": passes_3d["box"], "scale": passes_3d["scale"], "jitter_px": 0.0, "mode": "3d_perspective",
                                   "path": pack["path"], "frame": (seg["start"]+seg["end"])//2, "frames": [seg["start"], seg["end"]]})
            else:
                layers = pack_layers(bg_ref if bg_ref is not None else (mh, mw), _imread(_under(base, pack["path"]), -1), pack["box"],
                                     pack.get("shadow_alpha", 0.58), tuple(pack.get("key_dir", (0.4, -0.6))), float(pack.get("reflect_alpha", 0.14)))
                placements.append({k: layers[k] for k in ("box", "scale", "jitter_px")} | {"mode": "2d_grounded", "path": pack["path"], "frame": (seg["start"]+seg["end"])//2, "frames": [seg["start"], seg["end"]]})
        texts = seg.get("text") or []
        rev, rev_s = seg.get("reveal"), min(float(seg.get("reveal_s", 0.45)), max(0.1, (seg["end"] - seg["start"]) / FPS))
        frames = []
        raw_frames = list(_segment_frames(seg, base, out_w=mw, out_h=mh))
        bg0 = bg_ref if bg_ref is not None else (raw_frames[0] if raw_frames else None)
        for k, frame in enumerate(raw_frames):
            if rev and (k / FPS) < rev_s: frame = apply_reveal(frame, (k + 0.5) / (rev_s * FPS), rev)
            # Zero dy slide and zero opacity ramp so measured pack displacement is strictly 0.00 px from k=0
            if passes_3d is not None:
                frame = relight_pack_3d(frame, passes_3d, bg_ref_bgr=bg0)
            elif layers is not None:
                frame = apply_layers(frame, layers, 1.0, 0, 1.0)
            for t in texts if isinstance(texts, list) else [texts]:
                if t.get("until") is None or (k / FPS) <= float(t["until"]):
                    frame = render_kinetic_text(frame, t["text"], k / FPS - float(t.get("at", 0.0)), kind=t.get("kind", "pop"), font_path=manifest.get("font"), size=t.get("size", 88), anchor=t.get("anchor", 0.28))
            frames.append(frame)
        seg_imgs.append(frames)
    for idx in range(1, len(plan)):
        seg, prev_s = plan[idx], plan[idx - 1]
        kind = "cut" if (seg.get("pack") or prev_s.get("pack")) else seg.get("transition", "cut")
        tf = min(int(seg.get("transition_frames", 5)), len(seg_imgs[idx - 1]), len(seg_imgs[idx]))
        if kind != "cut" and tf >= 2:
            for ti in range(tf):
                seg_imgs[idx][ti] = apply_transition(seg_imgs[idx - 1][-tf + ti], seg_imgs[idx][ti], (ti + 1) / (tf + 1), kind)
    enc = subprocess.Popen([exe, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{mw}x{mh}",
                            "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", preset, "-crf", "19", "-pix_fmt", "yuv420p", str(tmp)], stdin=subprocess.PIPE)
    try:
        for frames in seg_imgs:
            for frame in frames: enc.stdin.write(frame.tobytes())
    finally:
        enc.stdin.close()
        if enc.wait() != 0: raise RuntimeError("ffmpeg video encode failed")
    measured, mix = None, _mix(audio, base, 1, total_dur)
    if mix:
        i0, f0 = _mix(audio, base, 0, total_dur)
        measured = parse_measurement(subprocess.run([exe, "-hide_banner", "-nostdin", *i0, "-filter_complex", f0 + "," + _filter(LUFS, TRUE_PEAK, 11.0), "-f", "null", "-"], capture_output=True, text=True).stderr)
        tail = ["-filter_complex", f"{mix[1]},{_filter(LUFS, TRUE_PEAK, 11.0, measured)},aresample=48000,alimiter=limit=0.78:attack=2:release=40:level=false[aout]", "-map", "0:v", "-map", "[aout]", "-c:a", "aac", "-b:a", "256k", "-ar", "48000"]
    subprocess.run([exe, "-hide_banner", "-nostdin", "-loglevel", "error", "-n", "-i", str(tmp), *(mix[0] if mix else []), *(tail if mix else []), "-c:v", "copy", "-t", str(total_dur), "-movflags", "+faststart", str(out)], check=True)
    tmp.unlink(missing_ok=True)
    report = {"output": out.name, "width": mw, "height": mh, "fps": FPS, "frames": total_frames, "duration_s": total_dur, "beats_used": bool(beats),
              "shots": [{k: v for k, v in s.items() if k != "text"} for s in plan if not s.get("endcard")],
              "endcard": next((s for s in plan if s.get("endcard")), None), "placements": placements, "loudness_measured": measured, "audio": "mixed" if mix else "none", "disposition": "HOLD"}
    out.with_suffix(".assembly.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
