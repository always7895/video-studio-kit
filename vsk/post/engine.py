"""30s vertical film assembly (1080x1920, 24fps, 720f): grounded native-pixel packs, cached editorial type, soft stems & streaming mix (HOLD)."""
from __future__ import annotations
import json, math, subprocess, wave
from functools import lru_cache
from pathlib import Path

W, H, FPS, DURATION = 1080, 1920, 24, 30.0
TOTAL, ENDCARD_MAX, MIN_SHOT, SAFE = int(FPS * DURATION), 60, 12, {"top": 0.12, "bottom": 0.20, "side": 0.06}
MIN_SPEED, MAX_ZOOM, LUFS, TRUE_PEAK = 0.8, 1.2, -14.0, -1.5
safe_box = lambda w=W, h=H: (int(w * SAFE["side"]), int(h * SAFE["top"]), int(w * (1 - SAFE["side"])), int(h * (1 - SAFE["bottom"])))
_pop = lambda t: 0.0 if t < 0 else (0.55 + 0.6 * t / 0.12 if t < 0.12 else 1.15 - 0.15 * min(1.0, (t - 0.12) / 0.13))
_ease_out = lambda u: 1.0 - (1.0 - max(0.0, min(1.0, float(u)))) ** 3
_VAR_FONTS = {"serif": r"C:\Windows\Fonts\NotoSerifTC-VF.ttf", "sans": r"C:\Windows\Fonts\NotoSansTC-VF.ttf", "italic": r"C:\Windows\Fonts\georgiai.ttf", "latin": r"C:\Windows\Fonts\georgia.ttf"}
_ED_CACHE: dict[tuple, tuple[int, int, int, int, object, object] | None] = {}

def pack_layers(bg_or_shape, pack_bgra, box, shadow_alpha: float = 0.58, key_dir=(0.4, -0.6), reflect_alpha: float = 0.14) -> dict:
    """Grounded native-pixel placement (scale <= 1.0, 0.00 px jitter) with rim decontam, 3-tier shadow & reflection."""
    import cv2, numpy as np
    x, y, w, h = (int(round(v)) for v in box)
    if pack_bgra is None: raise FileNotFoundError("pack image not readable")
    if pack_bgra.ndim == 2 or pack_bgra.shape[2] != 4: pack_bgra = cv2.cvtColor(pack_bgra, cv2.COLOR_GRAY2BGRA if pack_bgra.ndim == 2 else cv2.COLOR_BGR2BGRA)
    if (scale := max(w / pack_bgra.shape[1], h / pack_bgra.shape[0])) > 1.0 + 1e-9: raise ValueError(f"native pixel rule: pack would be upscaled x{scale:.3f} (max 1.0)")
    if scale < 1.0: pack_bgra = cv2.resize(pack_bgra, (max(1, round(pack_bgra.shape[1]*scale)), max(1, round(pack_bgra.shape[0]*scale))), interpolation=cv2.INTER_AREA)
    has_bg = isinstance(bg_or_shape, np.ndarray) and bg_or_shape.ndim == 3
    (ph, pw), (fh, fw) = pack_bgra.shape[:2], (bg_or_shape.shape[:2] if has_bg else bg_or_shape[:2])
    if x < 0 or y < 0 or x + pw > fw or y + ph > fh: raise ValueError("pack box must lie fully inside the frame")
    a, rgb = pack_bgra[..., 3].astype(np.float32) / 255.0, pack_bgra[..., :3].astype(np.float32)
    core = cv2.erode((a >= 0.98).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool)
    if not core.any(): core = a >= 0.95
    if core.any():
        decon, valid = rgb.copy(), core.copy()
        for _ in range(4):
            if not (need := (~valid) & (a > 0.0)).any(): break
            vf = valid.astype(np.float32); den = cv2.boxFilter(vf, -1, (3, 3), normalize=False)
            if not (upd := need & (den > 0.01)).any(): break
            decon[upd], valid[upd] = cv2.boxFilter(decon * vf[..., None], -1, (3, 3), normalize=False)[upd] / den[upd, None], True
        rgb[(a > 0.0) & (~core)] = decon[(a > 0.0) & (~core)]
    kx, ky = np.asarray(key_dir, np.float32) / (float(np.hypot(*key_dir)) or 1.0)
    ux, uy, uv = np.linspace(-1.0, 1.0, pw, dtype=np.float32)[None, :], np.linspace(-1.0, 1.0, ph, dtype=np.float32)[:, None], np.linspace(0.0, 1.0, ph, dtype=np.float32)[:, None]
    rgb = np.clip(rgb * (np.clip(0.955 + 0.065 * (ux * kx + uy * ky), 0.87, 1.02) * np.where(uv > 0.90, 1.0 - 0.14 * (uv - 0.90) / 0.10, 1.0))[..., None], 0, 255)
    bg_luma, refl = 0.25, None
    if has_bg:
        pad = max(24, int(min(pw, ph) * 0.12)); patch = bg_or_shape[max(0, y-pad):min(fh, y+ph+pad), max(0, x-pad):min(fw, x+pw+pad)].astype(np.float32)
        bg_luma = float(patch.mean()) / 255.0; rgb = rgb * float(np.clip(0.90 + 0.09*bg_luma, 0.90, 0.99)) + (patch.mean(axis=(0, 1))[None, None, :] - rgb) * (0.07 * (a[..., None] > 0.05))
        bg_c = bg_or_shape[y:y+ph, x:x+pw].astype(np.float32); wr = np.clip(a - cv2.erode(a, np.ones((3, 3), np.uint8), iterations=2), 0.0, 1.0) * a * 0.15
        rgb = rgb * (1.0 - wr[..., None]) + cv2.GaussianBlur(bg_c, (0, 0), 4.0) * wr[..., None] + np.random.default_rng(pw * 1009 + ph).normal(0.0, float(np.clip((bg_c - cv2.GaussianBlur(bg_c, (0, 0), 1.2)).std(), 1.2, 3.2)) * 0.8, (ph, pw, 1)).astype(np.float32) * (a[..., None] > 0.05)
    col_ok = (a > 0.25).any(axis=0); y_bot = np.where(col_ok, ph - 1 - np.argmax((a > 0.25)[::-1], axis=0), ph - 1); ao = np.zeros((fh, fw), np.float32)
    ao[np.minimum(fh - 1, y + y_bot[col_ok]), x + np.flatnonzero(col_ok)] = 1.0
    ao_c, ao_s = cv2.GaussianBlur(ao, (0, 0), 3.0, borderType=cv2.BORDER_CONSTANT), cv2.GaussianBlur(ao, (0, 0), max(6.0, ph * 0.032), borderType=cv2.BORDER_CONSTANT)
    ao_m, gr = np.clip(np.maximum(ao_c / max(1e-4, float(ao_c.max())) * 0.92, ao_s / max(1e-4, float(ao_s.max())) * 0.56), 0.0, 1.0), min(fh - 1, y + int(np.median(y_bot[col_ok])) if col_ok.any() else y + ph - 1)
    cast = cv2.GaussianBlur(cv2.warpAffine(np.ascontiguousarray(cv2.resize(a, (pw, max(1, int(ph*0.30))), interpolation=cv2.INTER_AREA)[::-1]), np.float32([[1, float(-kx/max(abs(ky), 0.25)), x], [0, 1, gr]]), (fw, fh)), (0, 0), max(4.0, ph*0.038), borderType=cv2.BORDER_CONSTANT) * 0.78
    drop = cv2.GaussianBlur(cv2.warpAffine(a, np.float32([[1, 0, x + int(round(-kx*pw*0.07))], [0, 1, y + int(round(max(4, -ky*ph*0.035)))]]), (fw, fh)), (0, 0), max(3.5, ph*0.032), borderType=cv2.BORDER_CONSTANT) * 0.50
    darken = 1.0 - shadow_alpha * np.clip(np.maximum.reduce([ao_m, cast, drop]), 0.0, 1.0); ys, xs = np.nonzero(darken < 0.999)
    region = (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1) if ys.size else (0, 0, 0, 0)
    if (rh := max(0, min(int(ph * 0.24), fh - (y + int(y_bot.min()) + 1))) if has_bg and col_ok.any() else 0) >= 6 and reflect_alpha > 0:
        eff_r, ry0, ry1 = float(reflect_alpha) * float(np.clip(1.15 - bg_luma, 0.28, 1.0)), y + int(y_bot.min()) + 1, min(fh, y + int(y_bot.max()) + 1 + rh)
        r_rgb, r_a, cs = np.zeros((ry1 - ry0, pw, 3), np.float32), np.zeros((ry1 - ry0, pw), np.float32), np.flatnonzero(col_ok)
        for d in range(rh):
            sr, dr = np.clip(y_bot[cs] - d, 0, ph - 1), y + y_bot[cs] + 1 + d - ry0; ok = dr < (ry1 - ry0)
            r_rgb[dr[ok], cs[ok]], r_a[dr[ok], cs[ok]] = rgb[sr[ok], cs[ok]], a[sr[ok], cs[ok]] * (((1.0 - d / rh) ** 1.6) * eff_r)
        refl = {"y0": ry0, "y1": ry1, "x0": x, "x1": x + pw, "rgb": cv2.GaussianBlur(r_rgb, (0, 0), 3.6), "alpha": cv2.GaussianBlur(r_a, (0, 0), 3.2)[..., None]}
    return {"darken": darken, "region": region, "rgb": np.clip(rgb, 0, 255), "alpha": a[..., None], "refl": refl, "x": x, "y": y, "box": [x, y, pw, ph], "scale": round(scale, 6), "jitter_px": 0.0}

def apply_layers(frame_bgr, layers: dict, opacity: float = 1.0, dy: int = 0, shadow_op: float | None = None):
    import numpy as np
    out, (y0, y1, x0, x1), op = frame_bgr.copy(), layers["region"], max(0.0, min(1.0, float(opacity))); sop = op if shadow_op is None else max(0.0, min(1.0, float(shadow_op)))
    if y1 > y0 and x1 > x0 and sop > 0: out[y0:y1, x0:x1] = (out[y0:y1, x0:x1] * (1.0 - sop * (1.0 - layers["darken"][y0:y1, x0:x1, None]))).astype(np.uint8)
    if (rf := layers.get("refl")) and sop > 0: ra = rf["alpha"] * sop; out[rf["y0"]:rf["y1"], rf["x0"]:rf["x1"]] = np.clip(rf["rgb"] * ra + out[rf["y0"]:rf["y1"], rf["x0"]:rf["x1"]] * (1.0 - ra), 0, 255).astype(np.uint8)
    (ph, pw), x, ty = layers["alpha"].shape[:2], layers["x"], layers["y"] + int(dy); yt, yb = max(0, ty), min(out.shape[0], ty + ph)
    if yt < yb and op > 0: a = layers["alpha"][yt-ty:yt-ty+(yb-yt)] * op; out[yt:yb, x:x+pw] = np.clip(layers["rgb"][yt-ty:yt-ty+(yb-yt)] * a + out[yt:yb, x:x+pw] * (1 - a), 0, 255).astype(np.uint8)
    return out
grounded_pack_composite = lambda frame_bgr, pack_bgra, box, shadow_alpha=0.58, key_dir=(0.4, -0.6), reflect_alpha=0.14: apply_layers(frame_bgr, pack_layers(frame_bgr, pack_bgra, box, shadow_alpha, key_dir, reflect_alpha))

@lru_cache(maxsize=64)
def _font(path: str | None, size: int):
    from PIL import ImageFont
    for c in ([path] if path else []) + ["DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf", "msjhbd.ttc"]:
        try: return ImageFont.truetype(c, size)
        except OSError: continue
    return ImageFont.load_default(size)

@lru_cache(maxsize=64)
def _var_font(family: str, size: int, weight: int = 380, fallback: str | None = None):
    from PIL import ImageFont
    if (cand := _VAR_FONTS.get(family)) and Path(cand).is_file():
        try:
            f = ImageFont.truetype(cand, max(8, int(size)))
            if hasattr(f, "set_variation_by_axes"):
                try: f.set_variation_by_axes([weight])
                except Exception: pass
            return f
        except OSError: pass
    return _font(fallback, size)

_tw = lambda draw, ln, font, tr=0: sum(draw.textlength(c, font=font) for c in ln) + max(0, len(ln) - 1) * tr if ln else 0.0
def _draw_tl(draw, x: float, y: float, ln: str, font, fill: tuple, tr: int = 0) -> None:
    cx = float(x)
    for ch in ln: draw.text((cx, y), ch, font=font, fill=fill); cx += draw.textlength(ch, font=font) + tr

def _build_editorial_overlay(w: int, h: int, text: str, kind: str, st: dict, font_path: str | None, size: int, anchor: float, t: float):
    import numpy as np; from PIL import Image, ImageDraw, ImageFilter
    prog, rprog = _ease_out(t / max(0.08, float(st.get("fade_s", 0.58)))), _ease_out(t / max(0.08, float(st.get("rule_s", 0.48))))
    if (asc := prog * float(st.get("opacity", 1.0))) <= 0.01: return None
    x0, y0, x1, y1 = safe_box(w, h); gl, il = Image.new("RGBA", (w, h), (0,0,0,0)), Image.new("RGBA", (w, h), (0,0,0,0)); dg, di = ImageDraw.Draw(gl), ImageDraw.Draw(il)
    ink_rgb, glow_rgb, rule_rgb = (tuple(int(c) for c in st.get(k, d)) for k, d in (("ink",(42,36,32)), ("glow",(250,247,240)), ("rule_color",(152,126,98))))
    ink, glow, rule_c, sub_c = (*ink_rgb, int(st.get("ink_alpha",252)*asc)), (*glow_rgb, int(st.get("glow_alpha",155)*asc)), (*rule_rgb, int(st.get("rule_alpha",235)*asc)), (*tuple(int(c) for c in st.get("kicker_ink", ink_rgb)), int(st.get("kicker_alpha",242)*asc))
    kicker, weight, tr = str(st.get("kicker", "")).strip(), int(st.get("weight", 380)), int(st.get("tracking", 6))
    font, kfont = _var_font(str(st.get("family", "serif")), int(size), weight, font_path), _var_font(str(st.get("kicker_family", "italic" if "corner" in kind else "latin")), max(14, int(st.get("kicker_size", 18))), int(st.get("kicker_weight", 400)), font_path)
    lines, px = [ln for ln in text.split("\n") if ln], int(size)
    while px > 18 and any(_tw(di, ln, font, tr) > (x1 - x0 - 48) for ln in lines): px = int(px * 0.9); font = _var_font(str(st.get("family", "serif")), px, weight, font_path)
    lh, drift = int(px * float(st.get("line_height", 1.38))), int(round((1.0 - prog) * float(st.get("drift_px", 12.0))))
    _pl = lambda c0, c1, gw=2: (dg.line((*c0, *c1), fill=glow, width=gw), di.line((*c0, *c1), fill=rule_c, width=1))
    _ptl = lambda x, y, s, f, tsp, c=ink: (_draw_tl(dg, x, y, s, f, glow, tsp), _draw_tl(di, x, y, s, f, c, tsp))
    if kind == "editorial_vertical":
        side, gap, vt = str(st.get("side", "right")), int(px * 1.48), int(st.get("tracking", 8))
        bx, top_y = (x1 - 54 - len(lines) * px) if side == "right" else (x0 + 36), y0 + int(st.get("top_offset", 44)); rx, mch = (bx - 18) if side == "right" else (bx + len(lines)*gap + 14), max(len(ln)*(px + vt) for ln in lines)
        _pl((rx, top_y), (rx, min(y1 - 24, top_y + int(max(40, mch) * rprog))), 1)
        if kicker: ox = (rx - 12 - di.textlength(kicker, font=kfont)) if side == "right" else (rx + 8); dg.text((ox, top_y-26), kicker, font=kfont, fill=glow); di.text((ox, top_y-26), kicker, font=kfont, fill=sub_c)
        cl, cgl = Image.new("RGBA", (w, h), (0,0,0,0)), Image.new("RGBA", (w, h), (0,0,0,0)); dc, dcg = ImageDraw.Draw(cl), ImageDraw.Draw(cgl)
        for ip, (ci, ct) in enumerate(list(reversed(list(enumerate(lines)))) if side == "right" else list(enumerate(lines))):
            cx, cy = bx + ip * gap, top_y + ci * int(px * 0.9)
            for ch in ct:
                if cy + px > y1 - 12: break
                gx = cx + max(0.0, (px - di.textlength(ch, font=font)) * 0.5); dcg.text((gx, cy), ch, font=font, fill=glow); dc.text((gx, cy), ch, font=font, fill=ink); cy += px + vt
        cm = Image.new("L", (w, h), 0); ImageDraw.Draw(cm).rectangle((0, 0, w, min(h, top_y + int((mch+px*2)*_ease_out(t/max(0.1, float(st.get("reveal_s",0.65))))))), fill=255)
        emp = Image.new("RGBA", (w, h), (0,0,0,0)); gl, il = Image.alpha_composite(gl, Image.composite(cgl, emp, cm)), Image.alpha_composite(il, Image.composite(cl, emp, cm))
    elif kind in ("editorial_horizon", "editorial_signature"):
        cx = w * 0.5 + (float(st.get("x_offset", 0.0)) if kind == "editorial_signature" else 0.0)
        pad_y, dy_ln = (36, 0) if kind == "editorial_signature" else (28, 8); cy = max(y0 + pad_y, min(y1 - lh * len(lines) - pad_y, int(h * anchor) - (lh * len(lines)) // 2)) + drift
        if kicker: _ptl(cx - _tw(di, kicker, kfont, 4) * 0.5, cy - 35, kicker, kfont, 4, sub_c)
        mlw = max((_ptl(cx - (lw := _tw(di, ln, font, tr)) * 0.5, cy + dy_ln + i * lh, ln, font, tr) and 0) or lw for i, ln in enumerate(lines))
        if (rw := int((max(120, mlw * 0.56) if kind == "editorial_signature" else st.get("rule_w", 240)) * rprog)) > 4:
            ry = (cy + len(lines) * lh + 6) if kind == "editorial_signature" else (cy - 8); _pl((round(cx) - rw//2, ry), (round(cx) + rw//2, ry))
    else:
        align, xpad = str(st.get("align", "right" if "right" in kind else "left")), int(st.get("x_pad", 24))
        ty, ax, mlw = max(y0 + 16, min(y1 - lh * len(lines) - 24, int(h * anchor) if "anchor" in st or anchor != 0.22 else y0 + 20)) + drift, ((x1 - xpad) if align == "right" else (x0 + xpad)), max(_tw(di, ln, font, tr) for ln in lines)
        if kicker: _ptl((ax - _tw(di, kicker, kfont, 3)) if align == "right" else ax, ty, kicker, kfont, 3, sub_c); ty += 28
        if (rw := int(min(220, max(110, mlw * 0.52)) * rprog)) > 4: _pl(*(((ax-rw, ty), (ax, ty)) if align == "right" else ((ax, ty), (ax+rw, ty))))
        ty += 12
        for i, ln in enumerate(lines): _ptl((ax - _tw(di, ln, font, tr)) if align == "right" else (ax + (int(st.get("stagger_px", 16)) if i > 0 else 0)), ty + i * lh, ln, font, tr)
    over = Image.alpha_composite(gl.filter(ImageFilter.GaussianBlur(radius=float(st.get("glow_blur", 14.0)))), il)
    if (bb := over.getbbox()) is None: return None
    bx0, by0, bx1, by1 = bb; ov = np.asarray(over.crop((bx0, by0, bx1, by1)), dtype=np.float32); a = ov[..., 3:4] / 255.0; return bx0, by0, bx1, by1, ov[..., 2::-1] * a, 1.0 - a

def render_editorial_text(frame_bgr, text: str, t: float, *, kind: str = "editorial_corner_whisper", style: dict | None = None, font_path: str | None = None, size: int = 40, anchor: float = 0.22):
    """Scene-adaptive editorial typography with variable serif weights, tracking, hairlines, zero boxes and cached settled overlays."""
    import numpy as np
    if t < 0 or not text: return frame_bgr.copy()
    st, (h, w) = (style or {}), frame_bgr.shape[:2]; settled_t = max(float(st.get("fade_s", 0.58)), float(st.get("rule_s", 0.48)), float(st.get("reveal_s", 0.65)) if kind == "editorial_vertical" else 0.0)
    if t >= settled_t:
        ck = (w, h, text, kind, tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in st.items())), font_path, int(size), round(float(anchor), 4))
        if ck not in _ED_CACHE:
            if len(_ED_CACHE) >= 64: _ED_CACHE.clear()
            _ED_CACHE[ck] = _build_editorial_overlay(w, h, text, kind, st, font_path, size, anchor, settled_t + 0.01)
        ov = _ED_CACHE[ck]
    else: ov = _build_editorial_overlay(w, h, text, kind, st, font_path, size, anchor, t)
    if ov is None: return frame_bgr.copy()
    bx0, by0, bx1, by1, premul, inv_a = ov; out = frame_bgr.copy()
    out[by0:by1, bx0:bx1] = np.clip(out[by0:by1, bx0:bx1].astype(np.float32) * inv_a + premul, 0, 255).astype(np.uint8); return out

def render_kinetic_text(frame_bgr, text: str, t: float, *, kind: str = "pop", font_path: str | None = None, size: int = 88, anchor: float = 0.28, style: dict | None = None):
    """Punch-pop beat caption, spec plate, subtitle pill, hook banner, or zero-box scene-adaptive editorial typography."""
    if str(kind).startswith("editorial"): return render_editorial_text(frame_bgr, text, t, kind=kind, style=style, font_path=font_path, size=size, anchor=anchor)
    import numpy as np; from PIL import Image, ImageDraw
    if (s := _pop(t) if kind == "pop" else float(t >= 0)) <= 0 or not text: return frame_bgr.copy()
    h, w = frame_bgr.shape[:2]; x0, y0, x1, y1 = safe_box(w, h); img, layer = Image.fromarray(np.ascontiguousarray(frame_bgr[..., ::-1])).convert("RGBA"), Image.new("RGBA", (w, h), (0,0,0,0))
    draw, px, pad = ImageDraw.Draw(layer), max(8, int(size * s)), 16
    while True:
        font, stroke, lines = _font(font_path, px), (max(2, px // 12) if kind in ("pop", "subtitle", "hook_banner") else 0), []
        for para in text.split("\n"):
            sep, cur = (" " if " " in para else ""), ""
            for tok in para.split(" ") if sep else list(para):
                trial = cur + sep + tok if cur else tok
                if cur and draw.textlength(trial, font=font) > x1 - x0 - 2*(pad+stroke): lines.append(cur); trial = tok
                cur = trial
            lines.append(cur)
        lh = int(px * 1.25)
        if px <= 8 or (max(draw.textlength(ln, font=font) for ln in lines) <= x1 - x0 - 2*(pad+stroke) and lh*len(lines) <= y1 - y0 - 2*pad): break
        px = int(px * 0.9)
    top = min(max(int(h * anchor) - lh * len(lines) // 2, y0 + pad), y1 - pad - lh * len(lines))
    if kind in ("spec", "subtitle", "hook_banner"):
        draw.rounded_rectangle((x0, top - pad, x1, top + lh * len(lines) + pad), radius=pad, fill=(16,18,24,195) if kind=="subtitle" else ((200,48,28,220) if kind=="hook_banner" else (0,0,0,150)))
        if kind == "subtitle": draw.rectangle((x0 + 6, top - pad + 8, x0 + 12, top + lh * len(lines) + pad - 8), fill=(255, 196, 64, 255))
    for i, line in enumerate(lines): draw.text(((w - draw.textlength(line, font=font)) / 2, top + i * lh), line, font=font, fill=(255, 255, 255, 255), stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
    return np.asarray(Image.alpha_composite(img, layer).convert("RGB"))[..., ::-1].copy()

TRANSITIONS = ("cut", "crossfade", "whip_left", "whip_right", "zoom_punch", "flash_white", "luma_wipe", "dip_black")

def apply_transition(prev_bgr, next_bgr, progress: float, kind: str = "cut"):
    """Blend two 1080x1920 BGR frames across 8 viral editorial transitions."""
    import cv2, numpy as np; p = max(0.0, min(1.0, float(progress)))
    if kind == "cut": return next_bgr
    if kind == "crossfade": return cv2.addWeighted(prev_bgr, 1.0 - p, next_bgr, p, 0.0)
    if kind == "flash_white": return np.clip(cv2.addWeighted(prev_bgr, 1.0 - p, next_bgr, p, 0.0).astype(np.float32) + 210.0 * math.sin(math.pi * p) ** 2, 0, 255).astype(np.uint8)
    if kind == "dip_black": return ((prev_bgr if p < 0.5 else next_bgr).astype(np.float32) * max(0.0, min(1.0, 1.0 - p*2.0 if p < 0.5 else (p - 0.5)*2.0))).astype(np.uint8)
    fh, fw = prev_bgr.shape[:2]
    if kind == "zoom_punch": z = 1.0 + 0.14*(p if p < 0.5 else (1.0 - p)); cw, ch = max(1, int(round(fw/z))), max(1, int(round(fh/z))); x0, y0 = (fw-cw)//2, (fh-ch)//2; return cv2.addWeighted(cv2.resize(prev_bgr[y0:y0+ch, x0:x0+cw], (fw, fh)), 1.0 - p, cv2.resize(next_bgr[y0:y0+ch, x0:x0+cw], (fw, fh)), p, 0.0)
    if kind == "luma_wipe": x = int(fw * (0.5 - 0.5 * math.cos(math.pi * p))); out = prev_bgr.copy(); out[:, :x] = next_bgr[:, :x]; return out
    sgn, k = (-1 if kind == "whip_left" else 1), max(3, int(round(35 * math.sin(math.pi * p))) | 1)
    shift, out = int(round(sgn * fw * p)), np.roll(prev_bgr, int(round(sgn * fw * p)), axis=1).copy(); b = np.roll(next_bgr, shift - sgn * fw, axis=1); ker = np.zeros((k, k), dtype=np.float32); ker[k // 2, :] = 1.0 / k
    if sgn > 0: out[:, :min(fw, max(0, shift))] = b[:, :min(fw, max(0, shift))]
    else: out[:, max(0, fw + shift):] = b[:, max(0, fw + shift):]
    return cv2.filter2D(out, -1, ker)

def apply_reveal(frame_bgr, progress: float, mode: str = "wireframe"):
    """Scanline wipe from Canny blueprint wireframe or matte clay look into photoreal frame."""
    import cv2, numpy as np; h, w = frame_bgr.shape[:2]; x = max(0, min(w, int(w * float(progress))))
    if x >= w: return frame_bgr
    if mode == "clay": g = cv2.cvtColor(cv2.bilateralFilter(frame_bgr, 5, 35, 35), cv2.COLOR_BGR2GRAY); styled = cv2.cvtColor(np.clip(g.astype(np.int16) - (cv2.Canny(g, 60, 150) // 3), 24, 240).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    else: edge = cv2.dilate(cv2.Canny(cv2.GaussianBlur(frame_bgr, (3, 3), 0), 70, 160), np.ones((2, 2), np.uint8)); styled = np.full_like(frame_bgr, (20,14,11)); styled[::64,:] = (38,28,22); styled[:,::64] = (38,28,22); styled[edge > 0] = (255, 220, 110)
    out = frame_bgr.copy(); out[:, x:] = styled[:, x:]
    if 0 < x < w - 3: out[:, max(0, x-3):min(w, x+3)] = (255, 245, 210)
    return out

def detect_beats(audio_path, *, start_s: float = 0.0, dur: float = DURATION, ffmpeg: str = "ffmpeg", _pcm16=None) -> list[float]:
    import numpy as np
    if _pcm16 is not None:
        if (pcm := np.asarray(_pcm16, dtype=np.float32)).size < 1600: return []
    else:
        try: raw = subprocess.check_output([ffmpeg, "-v", "error", "-ss", f"{start_s:.3f}", "-t", f"{dur:.3f}", "-i", str(audio_path), "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], timeout=20)
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired): return []
        if len(raw) < 3200: return []
        pcm = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    hop, peaks, last = 640, [], -999; flux = np.maximum(0.0, np.diff(env := np.sqrt(np.mean(pcm[:len(pcm)//hop*hop].reshape(-1, hop)**2, axis=1) + 1e-12), prepend=env[0])); thresh = float(np.mean(flux) + 1.15*np.std(flux))
    for i in range(1, len(flux) - 1):
        if flux[i] > thresh and flux[i] >= flux[i-1] and flux[i] > flux[i+1] and i - last >= 8: peaks.append(round(i * hop / 16000.0, 3)); last = i
    return peaks

def plan_timeline(manifest: dict, beats: list[float] | None = None) -> list[dict]:
    dur, shots, end = float(manifest.get("duration", DURATION)), manifest["shots"], manifest.get("endcard"); total = round(dur * FPS)
    if (end_n := round(float(end["dur"]) * FPS) if end else 0) > ENDCARD_MAX: raise ValueError("endcard must be <= 2.5 s (60 frames)")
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
    import cv2, numpy as np; h, w = frame.shape[:2]; s = max(out_w / w, out_h / h) * float(zoom); cw, ch = out_w / s, out_h / s
    x0, y0 = max(0.0, min(max(0.0, w-cw), (w-cw)*0.5*(1.0+max(-1.0, min(1.0, float(crop_x)))))), max(0.0, min(max(0.0, h-ch), (h-ch)*0.5*(1.0+max(-1.0, min(1.0, float(crop_y))))))
    return cv2.warpAffine(frame, np.array([[s, 0.0, -x0 * s], [0.0, s, -y0 * s]], dtype=np.float32), (int(out_w), int(out_h)), flags=cv2.INTER_AREA if s < 1.0 else cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101)

def _under(base: Path, rel: str) -> Path:
    root = base.resolve()
    if not (p := (root / rel).resolve()).is_relative_to(root): raise ValueError(f"path escapes manifest dir: {rel}")
    return p

def _segment_frames(seg: dict, base: Path, out_w: int = W, out_h: int = H):
    import cv2; from ..qa.engine import _imread; n = seg["end"] - seg["start"]
    if seg.get("endcard") and not seg.get("src"):
        if (raw := _imread(_under(base, seg["image"]))) is None: raise FileNotFoundError(seg["image"])
        card = _fit(raw, out_w=out_w, out_h=out_h); yield from (card for _ in range(n)); return
    cap, pos, frame = cv2.VideoCapture(str(_under(base, seg["src"]))), -1, None; src_fps = cap.get(cv2.CAP_PROP_FPS) or FPS; src_fps = FPS if not 1 <= src_fps <= 240 else src_fps
    try:
        if (t_in := float(seg.get("in", 0.0))) > 1.0: cap.set(cv2.CAP_PROP_POS_FRAMES, start_f := max(0, round(t_in * src_fps) - 2)); pos = start_f - 1
        for k in range(n):
            target = round((t_in + k * float(seg.get("speed", 1.0)) / FPS) * src_fps)
            while pos < target:
                ok, frame = cap.read()
                if not ok: raise ValueError(f"{seg['src']}: source shorter than its shot")
                pos += 1
            zb, ze = float(seg.get("zoom", 1.0)), float(seg.get("zoom_end", seg.get("zoom", 1.0)))
            z = zb + (ze - zb) * (k / max(1, n - 1)) if abs(ze - zb) > 1e-4 else (zb + 0.03 * max(0.0, 1.0 - k / 6.0) ** 2 if zb > 1.0 else zb)
            yield _fit(frame, z, float(seg.get("crop_x", 0.0)), float(seg.get("crop_y", 0.0)), out_w=out_w, out_h=out_h)
    finally: cap.release()

def _mix(audio: dict, base: Path, offset: int, total_dur: float = DURATION) -> tuple[list[str], str] | None:
    bgm_in = [{"path": audio["bgm"], "at": 0.0, "gain_db": audio.get("bgm_gain_db", 0.0), "_bgm": True, **({"in": audio["bgm_in"], "dur": audio.get("bgm_dur", total_dur)} if "bgm_in" in audio else {})}] if audio.get("bgm") else []
    tracks = bgm_in + [{**f, "_foley": True} if isinstance(f, dict) else {"path": f, "at": 0.0, "_foley": True} for f in audio.get("foley", [])] + [{**(v if isinstance(v, dict) else {"path": v}), "_voice": True} for v in audio.get("voice", [])]
    if not tracks: return None
    parts, bgm_lbl, other_lbls, voice_lbls, fade_st = [], None, [], [], max(0.5, round(total_dur - 0.85, 2)); vp, dm = str(audio.get("voice_preprocess", "natural")).lower(), str(audio.get("duck_mode", "cinema")).lower()
    for i, t in enumerate(tracks):
        dur, trim = float(t.get("dur", total_dur)), (f"atrim={t.get('in',0.0)}:{t.get('in',0.0)+float(t.get('dur', total_dur))},asetpts=PTS-STARTPTS," if "dur" in t or "in" in t else "")
        if t.get("_bgm"): fade, bgm_lbl = f"afade=t=in:st=0:d=0.10,afade=t=out:st={fade_st:.2f}:d=0.85,", f"[a{i}]"
        elif t.get("_voice"):
            vc = "highpass=f=80,dynaudnorm=f=150:g=11," if str(t.get("preprocess", vp)).lower() == "broadcast" and not t.get("natural") else "highpass=f=85,lowpass=f=11000,acompressor=threshold=-20dB:ratio=2.2:attack=10:release=120:makeup=2,"
            fade = f"{vc}afade=t=in:st=0:d=0.02,afade=t=out:st={max(0.0,dur-0.04):.3f}:d=0.04,"; voice_lbls.append(f"[a{i}]")
        else: fade = f"highpass=f=45,afade=t=in:st=0:d={min(0.05,dur*0.2):.3f},afade=t=out:st={max(0.0,dur-min(0.07,dur*0.25)):.3f}:d={min(0.07,dur*0.25):.3f},"; other_lbls.append(f"[a{i}]")
        parts.append(f"[{offset+i}:a]{trim}{fade}adelay={int(t.get('at',0)*1000)}:all=1,volume={t.get('gain_db',0.0)}dB[a{i}]")
    mix_inputs = list(other_lbls)
    if voice_lbls:
        if len(voice_lbls) > 1: parts.append(f"{''.join(voice_lbls)}amix=inputs={len(voice_lbls)}:normalize=0:duration=longest[vbus]"); vsrc = "[vbus]"
        else: vsrc = voice_lbls[0]
        if bgm_lbl:
            bg_p = bgm_lbl
            if audio.get("bgm_smooth"): parts.append(f"{bgm_lbl}acompressor=threshold=-22dB:ratio=2.6:attack=15:release=180:makeup=2.2[bgsm]"); bg_p = "[bgsm]"
            th, rt, at, rl, kn = (0.02, 6.0, 15, 250, 2.8) if dm == "hard" else (float(audio.get("sidechain_threshold", 0.055)), float(audio.get("sidechain_ratio", 2.4)), float(audio.get("sidechain_attack", 110)), float(audio.get("sidechain_release", 600)), float(audio.get("sidechain_knee", 6)))
            parts.extend([f"{vsrc}asplit[vplay][vkey]", f"{bg_p}[vkey]sidechaincompress=threshold={th}:ratio={rt}:attack={at}:release={rl}:knee={kn}:makeup=1[bgduck]"]); mix_inputs = ["[bgduck]"] + mix_inputs + ["[vplay]"]
        else: mix_inputs.append(vsrc)
    elif bgm_lbl:
        if audio.get("bgm_smooth"): parts.append(f"{bgm_lbl}acompressor=threshold=-22dB:ratio=2.6:attack=15:release=180:makeup=2.2[bgsm]"); mix_inputs = ["[bgsm]"] + mix_inputs
        else: mix_inputs = [bgm_lbl] + mix_inputs
    return [arg for t in tracks for arg in ("-i", str(_under(base, t["path"])))], ";".join(parts) + f";{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:normalize=0:duration=longest,apad,atrim=0:{total_dur},alimiter=limit={float(audio.get('pre_limiter', 0.82)):.2f}:attack=2:release=40:level=false"

def select_clean_bgm_window(audio_path, dur: float = DURATION, *, step_s: float = 0.5, ffmpeg: str = "ffmpeg") -> float:
    """Scan BGM track in single PCM decode to pick continuous window with fewest O-1 >6 dB drops."""
    from ..invariants import check_bgm_o1_continuity; from ..qa.engine import read_pcm_cached
    pcm = read_pcm_cached(audio_path, sr=16000, ffmpeg=ffmpeg)
    if (total_s := pcm.size / 16000.0) <= dur + 1.0: return 0.0
    best_st, best_sc, max_st, t = 0.0, (10**9, 10**9), max(0.0, total_s - dur - 1.5), 0.0
    while t <= max_st:
        if (sc := (int((chk := check_bgm_o1_continuity(audio_path, start_s=t, dur=dur, exempt_tail_s=1.2, ffmpeg=ffmpeg, _pcm16=pcm)).get("drops_03s", 0)), int(chk.get("drops_01s", 0)))) < best_sc:
            best_sc, best_st = sc, round(t, 2)
            if best_sc == (0, 0): break
        t += max(0.5, step_s * 4.0)
    return best_st

def master_soft_audio_stem(src: str | Path, out_wav: str | Path, *, target_peak_db: float = -12.0, hp_hz: int = 120, lp_hz: int = 3600, fade_in_s: float = 0.08, fade_out_s: float = 0.14, dur_s: float | None = None, start_s: float = 0.0, ffmpeg: str | None = None) -> Path:
    """Sculpt whisper-soft acoustic Foley/ambience WAV (bandpass warmth, smooth fades, exact peak normalization)."""
    import numpy as np; from .master import ffmpeg_exe
    exe, sr, dst = ffmpeg or ffmpeg_exe(), 48000, Path(out_wav); dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [exe, "-hide_banner", "-nostdin", "-v", "error"] + (["-ss", f"{start_s:.3f}"] if start_s > 0 else []) + (["-t", f"{dur_s:.3f}"] if dur_s is not None else []) + ["-i", str(src), "-vn", "-af", f"highpass=f={int(hp_hz)},lowpass=f={int(lp_hz)},lowpass=f={int(lp_hz)}", "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"]
    x = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, dtype=np.float32).reshape(-1, 2).copy()
    if x.shape[0] > 0:
        fi, fo = min(x.shape[0]//2, max(0, round(fade_in_s*sr))), min(x.shape[0]//2, max(0, round(fade_out_s*sr)))
        if fi > 0: x[:fi] *= np.sin(np.linspace(0.0, math.pi / 2.0, fi, dtype=np.float32))[:, None]
        if fo > 0: x[-fo:] *= np.sin(np.linspace(math.pi / 2.0, 0.0, fo, dtype=np.float32))[:, None]
        if (pk := float(np.max(np.abs(x)))) > 1e-8: x *= (10.0 ** (float(target_peak_db) / 20.0)) / pk
    with wave.open(str(dst), "wb") as wf: wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes(np.clip(x * 32767.0, -32767.0, 32767.0).astype("<i2").tobytes())
    return dst

def assemble_viral_film(manifest_path, out_mp4, *, ffmpeg: str | None = None, preset: str = "medium", crf: int = 19) -> dict:
    from ..pack3d import load_3d_passes, pack3d_fast_passes, relight_pack_3d; from ..qa.engine import _imread; from .master import _filter, ffmpeg_exe, parse_measurement
    manifest_path, out = Path(manifest_path), Path(out_mp4)
    if out.exists(): raise FileExistsError(out)
    manifest, base = json.loads(manifest_path.read_text(encoding="utf-8")), manifest_path.parent
    mw, mh, total_dur, exe = int(manifest.get("width", W)), int(manifest.get("height", H)), float(manifest.get("duration", DURATION)), ffmpeg or ffmpeg_exe()
    total_frames, audio = round(total_dur * FPS), dict(manifest.get("audio", {}))
    use_snap = bool(manifest.get("beat_snap")) and (bool(manifest.get("force_beat_snap")) or (str(manifest.get("dialogue_mode", "")) != "synced_on_camera" and str(manifest.get("mode", "")) != "drama"))
    beats = detect_beats(_under(base, audio["bgm"]), start_s=float(audio.get("bgm_in", 0.0)), dur=float(audio.get("bgm_dur", total_dur)), ffmpeg=exe) if use_snap and audio.get("bgm") else []
    plan, placements, tmp = plan_timeline(manifest, beats), [], out.with_name(out.stem + ".video.tmp.mp4")
    existing_v = [dict(v) if isinstance(v, dict) else {"path": v} for v in audio.get("voice", [])]
    for seg in plan:
        if seg.get("clip_audio") and seg.get("src") and not seg.get("endcard"):
            st_s, en_s = seg["start"] / FPS, seg["end"] / FPS
            if not any(min(en_s, float(v.get("at",0))+float(v.get("dur",0)))-max(st_s, float(v.get("at",0))) > 0.15 for v in existing_v):
                existing_v.append({"path": seg["src"], "in": float(seg.get("in",0)), "dur": round(en_s-st_s,3), "at": round(st_s,3), "gain_db": float(seg.get("clip_audio_gain_db",0)), "natural": True})
    if existing_v: audio["voice"] = existing_v
    enc, prev_tail = subprocess.Popen([exe, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{mw}x{mh}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", preset, "-crf", str(int(manifest.get("crf", crf))), "-pix_fmt", "yuv420p", str(tmp)], stdin=subprocess.PIPE), []
    try:
        for idx, seg in enumerate(plan):
            pack, layers, passes_3d, n_seg = seg.get("pack"), None, None, seg["end"] - seg["start"]
            bg_ref, pk_mode = (_fit(_imread(_under(base, seg["image"])), out_w=mw, out_h=mh) if seg.get("endcard") and seg.get("image") else None), (pack.get("mode", "2d_legacy") if pack else "")
            if pack and pk_mode == "3d_cycles" and pack.get("passes_dir") and (_under(base, pack["passes_dir"]) / "meta.json").is_file():
                passes_3d = load_3d_passes(_under(base, pack["passes_dir"])); placements.append({"box": passes_3d["box"], "scale": passes_3d["scale"], "jitter_px": 0.0, "mode": "3d_cycles", "passes_dir": pack["passes_dir"], "frame": (seg["start"]+seg["end"])//2, "frames": [seg["start"], seg["end"]]})
            elif pack and pk_mode != "3d_perspective":
                layers = pack_layers(bg_ref if bg_ref is not None else (mh, mw), _imread(_under(base, pack["path"]), -1), pack["box"], pack.get("shadow_alpha", 0.58), tuple(pack.get("key_dir", (0.4, -0.6))), float(pack.get("reflect_alpha", 0.14)))
                placements.append({k: layers[k] for k in ("box", "scale", "jitter_px")} | {"mode": "2d_grounded", "path": pack["path"], "frame": (seg["start"]+seg["end"])//2, "frames": [seg["start"], seg["end"]]})
            texts, rev, prev_s = (seg.get("text") or []), seg.get("reveal"), (plan[idx - 1] if idx > 0 else None)
            rev_s = min(float(seg.get("reveal_s", 0.45)), max(0.1, n_seg / FPS)); tkind = "cut" if (not prev_s or seg.get("pack") or prev_s.get("pack")) else seg.get("transition", "cut")
            tf, next_tf = (min(int(seg.get("transition_frames", 5)), len(prev_tail), n_seg) if tkind != "cut" else 0), (min(int(plan[idx + 1].get("transition_frames", 5)), n_seg) if idx + 1 < len(plan) else 0)
            bg0, cur_tail = bg_ref, []
            for k, frame in enumerate(_segment_frames(seg, base, out_w=mw, out_h=mh)):
                if k == 0:
                    bg0 = bg0 if bg0 is not None else frame
                    if pack and pk_mode == "3d_perspective" and pack.get("path"):
                        passes_3d = pack3d_fast_passes(bg0, _imread(_under(base, pack["path"]), -1), pack["box"], form_factor=pack.get("form_factor", "box"), key_dir=tuple(pack.get("key_dir", (0.4, -0.6))), shadow_alpha=pack.get("shadow_alpha", 0.62), reflect_alpha=float(pack.get("reflect_alpha", 0.16)))
                        placements.append({"box": passes_3d["box"], "scale": passes_3d["scale"], "jitter_px": 0.0, "mode": "3d_perspective", "path": pack["path"], "frame": (seg["start"]+seg["end"])//2, "frames": [seg["start"], seg["end"]]})
                if rev and (k / FPS) < rev_s: frame = apply_reveal(frame, (k + 0.5) / (rev_s * FPS), rev)
                if passes_3d is not None: frame = relight_pack_3d(frame, passes_3d, bg_ref_bgr=bg0)
                elif layers is not None: frame = apply_layers(frame, layers, 1.0, 0, 1.0)
                for t in texts if isinstance(texts, list) else [texts]:
                    if t.get("until") is None or (k / FPS) <= float(t["until"]): frame = render_kinetic_text(frame, t["text"], k / FPS - float(t.get("at", 0.0)), kind=t.get("kind", "pop"), font_path=manifest.get("font"), size=t.get("size", 88), anchor=t.get("anchor", 0.28), style=t)
                if k < tf >= 2: frame = apply_transition(prev_tail[-tf + k], frame, (k + 1) / (tf + 1), tkind)
                if next_tf > 0 and k >= n_seg - next_tf: cur_tail.append(frame)
                enc.stdin.write(frame.tobytes())
            prev_tail = cur_tail
    finally:
        enc.stdin.close()
        if enc.wait() != 0: raise RuntimeError("ffmpeg video encode failed")
    measured, mix = None, _mix(audio, base, 1, total_dur)
    if mix:
        i0, f0 = _mix(audio, base, 0, total_dur); measured = parse_measurement(subprocess.run([exe, "-hide_banner", "-nostdin", *i0, "-filter_complex", f0 + "," + _filter(LUFS, TRUE_PEAK, 11.0), "-f", "null", "-"], capture_output=True, text=True).stderr)
        tail = ["-filter_complex", f"{mix[1]},{_filter(LUFS, TRUE_PEAK, 11.0, measured)},aresample=48000,alimiter=limit=0.78:attack=2:release=40:level=false[aout]", "-map", "0:v", "-map", "[aout]", "-c:a", "aac", "-b:a", "256k", "-ar", "48000"]
    subprocess.run([exe, "-hide_banner", "-nostdin", "-loglevel", "error", "-n", "-i", str(tmp), *(mix[0] if mix else []), *(tail if mix else []), "-c:v", "copy", "-t", str(total_dur), "-movflags", "+faststart", str(out)], check=True)
    tmp.unlink(missing_ok=True)
    report = {"output": out.name, "width": mw, "height": mh, "fps": FPS, "frames": total_frames, "duration_s": total_dur, "beats_used": bool(beats),
              "shots": [{k: v for k, v in s.items() if k != "text"} for s in plan if not s.get("endcard")], "endcard": next((s for s in plan if s.get("endcard")), None),
              "placements": placements, "loudness_measured": measured, "audio": "mixed" if mix else "none", "disposition": "HOLD"}
    out.with_suffix(".assembly.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"); return report
