"""Deterministic motion graphics, data charts, vectorized halftone collage, procedural physics & HTML exporter."""
from __future__ import annotations
import html as _html, math, subprocess
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS_DEFAULT = 24

@lru_cache(maxsize=64)
def _load_font(size: int, font_path: str | None = None):
    for p in (font_path, "C:/Windows/Fonts/msjhbd.ttc", "C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if p and Path(p).is_file():
            try: return ImageFont.truetype(p, size)
            except OSError: continue
    return ImageFont.load_default()

def _draw_text(bgr: np.ndarray, text: str, xy: tuple[int, int], size: int = 44, color_rgb: tuple[int, int, int] = (245, 247, 250), *, font_path: str | None = None, center: bool = False, shadow: bool = True) -> np.ndarray:
    h, w = bgr.shape[:2]; font = _load_font(size, font_path); l, t, r, b = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((0, 0), text, font=font)
    x, y = int(xy[0]) - ((r - l) // 2 if center else 0), int(xy[1]) - ((b - t) // 2 if center else 0)
    rx0, ry0, rx1, ry1 = max(0, x + l - 6), max(0, y + t - 6), min(w, x + r + 8), min(h, y + b + 8)
    if rx1 <= rx0 or ry1 <= ry0: return bgr
    roi = Image.fromarray(cv2.cvtColor(bgr[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2RGB)); drw = ImageDraw.Draw(roi)
    if shadow: drw.text((x - rx0 + 2, y - ry0 + 2), text, font=font, fill=(10, 12, 16))
    drw.text((x - rx0, y - ry0), text, font=font, fill=color_rgb); bgr[ry0:ry1, rx0:rx1] = cv2.cvtColor(np.asarray(roi), cv2.COLOR_RGB2BGR); return bgr
def _table_backdrop(w: int, h: int, top_bgr=(16, 20, 30), bot_bgr=(8, 10, 16), grid_step: int = 80) -> np.ndarray:
    wy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]; bg = np.broadcast_to(np.clip((1.0 - wy) * np.array(top_bgr, np.float32) + wy * np.array(bot_bgr, np.float32), 0, 255).astype(np.uint8), (h, w, 3)).copy()
    if grid_step > 0: bg[::grid_step, :] = np.clip(bg[::grid_step, :].astype(np.int16) + 12, 0, 255).astype(np.uint8); bg[:, ::grid_step] = np.clip(bg[:, ::grid_step].astype(np.int16) + 12, 0, 255).astype(np.uint8)
    return bg
def _animated_backdrop(w: int, h: int, top_bgr, bot_bgr, fi: int, *, grid_step: int = 80, amp: float = 11.5, speed: float = 0.28, base_cache: np.ndarray | None = None) -> np.ndarray:
    bg, gx, gy = base_cache if base_cache is not None else _table_backdrop(w, h, top_bgr, bot_bgr, grid_step=grid_step), np.linspace(0.0, 3.0*math.pi, 160, np.float32)[None, :], np.linspace(0.0, 2.0*math.pi, 90, np.float32)[:, None]
    return np.clip(bg.astype(np.float32) + cv2.resize(amp * np.sin(gx + gy - float(fi) * speed), (w, h), interpolation=cv2.INTER_LINEAR)[..., None], 0, 255).astype(np.uint8)
def _halftone_backdrop(w: int, h: int, bg_bgr=(235, 230, 222), dot_bgr=(212, 206, 196), step: int = 20, radius: int = 3) -> np.ndarray:
    yy, xx = np.ogrid[:step, :step]; tile = np.full((step, step, 3), bg_bgr, dtype=np.uint8); tile[((yy - 8)**2 + (xx - 8)**2) <= radius*radius] = dot_bgr
    return np.tile(tile, (h // step + 1, w // step + 1, 1))[:h, :w].copy()

def render_candlestick_clip(ohlc_series: Sequence[Sequence[float]], out_mp4: str | Path, *, title: str = "Market Inflection", subtitle: str = "OHLC Verified Series", highlight_idx: int = -1, size: tuple[int, int] = (1920, 1080), fps: int = FPS_DEFAULT, dur_s: float = 4.0, font_path: str | None = None, ffmpeg: str = "ffmpeg") -> Path:
    """Render an animated dark trading terminal candlestick chart MP4 (zero node/browser dependency)."""
    w, h = size; n_fr, n_bars = max(2, int(round(dur_s * fps))), len(ohlc_series)
    if n_bars < 2: raise ValueError("ohlc_series needs at least 2 candles")
    hi_idx, lows, highs = (highlight_idx if highlight_idx >= 0 else n_bars - 1), min(float(b[2]) for b in ohlc_series), max(float(b[1]) for b in ohlc_series)
    span, pad_l, pad_r, pad_t, pad_b = max(1e-4, highs - lows), int(w * 0.08), int(w * 0.08), int(h * 0.22), int(h * 0.14)
    cw, ch, base_bg = w - pad_l - pad_r, h - pad_t - pad_b, _table_backdrop(w, h, (18, 22, 34), (9, 11, 18), grid_step=max(64, w // 18))
    _y = lambda val: int(round(pad_t + ch * (1.0 - (val - lows) / span)))
    def _gen():
        step_x, bar_w = cw / n_bars, max(6, int(cw / n_bars * 0.56))
        for fi in range(n_fr):
            u = fi / max(1, n_fr - 1); prog = 0.35 + u * (n_bars - 0.35) * 1.05; vis = max(1, min(n_bars, int(math.floor(prog)) + 1))
            fr = _animated_backdrop(w, h, (18, 22, 34), (9, 11, 18), fi, amp=11.5, base_cache=base_bg); cxy = []
            for idx in range(vis):
                op, hi, lo, cl = [float(v) for v in ohlc_series[idx][:4]]
                if idx == vis - 1 and prog < n_bars: g = max(0.08, min(1.0, prog - idx)); hi, lo, cl = op+(hi-op)*g, op+(lo-op)*g, op+(cl-op)*g
                cx, col, y0, y1 = int(round(pad_l + (idx + 0.5) * step_x)), ((95, 220, 90) if cl >= op else (70, 80, 245)), min(_y(op), _y(cl)), max(_y(op), _y(cl))
                cv2.line(fr, (cx, _y(hi)), (cx, _y(lo)), col, 2, cv2.LINE_AA); cv2.rectangle(fr, (cx - bar_w // 2, y0), (cx + bar_w // 2, max(y0 + 3, y1)), col, -1); cxy.append([cx, _y(cl)])
                if idx == hi_idx and vis > hi_idx: cv2.circle(fr, (cx, _y(cl)), 22 + int(4 * math.sin(fi * 0.45)), (60, 210, 255), 3, cv2.LINE_AA)
            if len(cxy) >= 2: cv2.polylines(fr, [np.array(cxy, dtype=np.int32)], False, (255, 210, 80), 2, cv2.LINE_AA)
            fr = _draw_text(fr, title, (pad_l, int(h * 0.06)), size=max(32, int(h * 0.048)), color_rgb=(250, 250, 252), font_path=font_path)
            fr = _draw_text(fr, f"{subtitle}  |  {float(ohlc_series[vis-1][3]):,.2f}", (pad_l, int(h * 0.13)), size=max(22, int(h * 0.028)), color_rgb=(135, 215, 255), font_path=font_path)
            cv2.rectangle(fr, (pad_l, h - int(h * 0.06)), (int(round(pad_l + cw * u)), h - int(h * 0.048)), (60, 210, 255), -1); yield fr
    return _encode_frames(_gen(), out_mp4, w, h, fps, ffmpeg)

def render_timeline_map_clip(waypoints: Sequence[tuple[float, float, str]], years: Sequence[int | str], out_mp4: str | Path, *, title: str = "Historical Trajectory", quote: str = "", quote_source: str = "", size: tuple[int, int] = (1920, 1080), fps: int = FPS_DEFAULT, dur_s: float = 4.5, font_path: str | None = None, ffmpeg: str = "ffmpeg") -> Path:
    """Render an archival map-route + sweeping chronology ruler + source-cited quote MP4."""
    w, h = size; n_fr = max(2, int(round(dur_s * fps))); bg = _table_backdrop(w, h, (62, 82, 102), (36, 52, 68), grid_step=max(72, w // 14))
    for rad in (int(w * 0.18), int(w * 0.30), int(w * 0.42)): cv2.circle(bg, (w // 2, int(h * 0.48)), rad, (96, 114, 134), 1, cv2.LINE_AA)
    pts, pad_l, bar_y = [(int(px * w), int(py * h), lbl) for px, py, lbl in waypoints], int(w * 0.08), int(h * 0.87); bar_w = w - 2 * pad_l
    def _gen():
        for fi in range(n_fr):
            u = fi / max(1, n_fr - 1); fr = _animated_backdrop(w, h, (62, 82, 102), (36, 52, 68), fi, amp=11.5, base_cache=bg)
            if len(pts) >= 2:
                sf = u * (len(pts) - 1); fn = int(math.floor(sf)); frac = sf - fn
                for k in range(fn): cv2.line(fr, pts[k][:2], pts[k + 1][:2], (85, 195, 245), 5, cv2.LINE_AA)
                if fn < len(pts) - 1: xe, ye = int(pts[fn][0]+(pts[fn+1][0]-pts[fn][0])*frac), int(pts[fn][1]+(pts[fn+1][1]-pts[fn][1])*frac); cv2.line(fr, pts[fn][:2], (xe, ye), (95, 225, 255), 5, cv2.LINE_AA); cv2.circle(fr, (xe, ye), 10, (255, 240, 160), -1, cv2.LINE_AA)
            for k, (px, py, lbl) in enumerate(pts):
                if u + 0.02 >= k / max(1, len(pts) - 1): cv2.circle(fr, (px, py), 11, (70, 200, 255), -1, cv2.LINE_AA); cv2.circle(fr, (px, py), 15, (235, 240, 245), 2, cv2.LINE_AA); fr = _draw_text(fr, lbl, (px + 18, py - 18), size=max(22, int(h * 0.028)), color_rgb=(245, 232, 195), font_path=font_path)
            fr = _draw_text(fr, title, (pad_l, int(h * 0.06)), size=max(32, int(h * 0.048)), color_rgb=(248, 242, 228), font_path=font_path)
            if quote:
                qy = int(h * 0.67); cv2.rectangle(fr, (pad_l, qy), (w - pad_l, qy + int(h * 0.13)), (18, 22, 28), -1); cv2.rectangle(fr, (pad_l, qy), (pad_l + 8, qy + int(h * 0.13)), (95, 205, 250), -1)
                fr = _draw_text(fr, f'"{quote}"', (pad_l + 24, qy + 16), size=max(20, int(h * 0.025)), color_rgb=(245, 245, 248), font_path=font_path)
                if quote_source: fr = _draw_text(fr, f"Source: {quote_source}", (pad_l + 24, qy + int(h * 0.078)), size=max(16, int(h * 0.020)), color_rgb=(170, 205, 225), font_path=font_path)
            cv2.line(fr, (pad_l, bar_y), (pad_l + bar_w, bar_y), (110, 120, 138), 3)
            for yi, yr in enumerate(years): yx = int(pad_l + bar_w * (yi / max(1, len(years) - 1))); cv2.line(fr, (yx, bar_y - 12), (yx, bar_y + 12), (200, 210, 220), 2); fr = _draw_text(fr, str(yr), (yx, bar_y + 32), size=max(18, int(h * 0.024)), color_rgb=(220, 225, 232), font_path=font_path, center=True)
            cv2.circle(fr, (int(pad_l + bar_w * u), bar_y), 9, (75, 210, 255), -1, cv2.LINE_AA); yield fr
    return _encode_frames(_gen(), out_mp4, w, h, fps, ffmpeg)

def render_collage_broll_clip(headline: str, bullet_cards: Sequence[str], out_mp4: str | Path, *, source_tag: str = "VERIFIED RECORD", accent_bgr: tuple[int, int, int] = (50, 210, 255), size: tuple[int, int] = (1080, 1920), fps: int = FPS_DEFAULT, dur_s: float = 4.0, font_path: str | None = None, ffmpeg: str = "ffmpeg") -> Path:
    """Render editorial halftone paper-collage B-roll with vectorized halftone dots and staggered card reveal."""
    w, h = size; n_fr, dots, pad, cards = max(2, int(round(dur_s * fps))), _halftone_backdrop(w, h), int(w * 0.08), list(bullet_cards[:4])
    def _gen():
        ctop, ch, gap = int(h * 0.28), int(h * 0.125), int(h * 0.028)
        for fi in range(n_fr):
            u = fi / max(1, n_fr - 1); fr = _animated_backdrop(w, h, (235, 230, 222), (235, 230, 222), fi, grid_step=0, amp=11.5, base_cache=dots)
            cv2.rectangle(fr, (pad, int(h * 0.08)), (w - pad, int(h * 0.125)), (24, 24, 28), -1); fr = _draw_text(fr, source_tag, (pad + 20, int(h * 0.092)), size=max(20, int(h * 0.022)), color_rgb=accent_bgr[::-1], font_path=font_path, shadow=False)
            cv2.rectangle(fr, (pad, int(h * 0.16)), (pad + int((w - 2 * pad) * min(1.0, u * 1.8)), int(h * 0.215)), accent_bgr, -1); fr = _draw_text(fr, headline, (pad + 12, int(h * 0.165)), size=max(34, int(h * 0.036)), color_rgb=(20, 22, 26), font_path=font_path, shadow=False)
            for ci, txt in enumerate(cards):
                if (ap := max(0.0, min(1.0, (u - ci * 0.18) / 0.22))) <= 0.0: continue
                dx, y0 = int((1.0 - (1.0 - (1.0 - ap) ** 3)) * w * 0.45 * (-1 if ci % 2 else 1)), ctop + ci * (ch + gap)
                cv2.rectangle(fr, (pad+dx+10, y0+10), (w-pad+dx+10, y0+ch+10), (40,38,35), -1); cv2.rectangle(fr, (pad+dx, y0), (w-pad+dx, y0+ch), (250,248,242), -1); cv2.rectangle(fr, (pad+dx, y0), (pad+dx+14, y0+ch), accent_bgr, -1)
                fr = _draw_text(fr, txt, (pad + dx + 34, y0 + ch // 2), size=max(22, int(h * 0.024)), color_rgb=(24, 24, 28), font_path=font_path, shadow=False)
            yield fr
    return _encode_frames(_gen(), out_mp4, w, h, fps, ffmpeg)

def render_science_viz_clip(title: str, metric_label: str, out_mp4: str | Path, *, mode: str = "chladni", n: int = 3, m: int = 5, compare_labels: tuple[str, str] = ("Baseline", "Tuned Mode"), size: tuple[int, int] = (1920, 1080), fps: int = FPS_DEFAULT, dur_s: float = 4.0, font_path: str | None = None, ffmpeg: str = "ffmpeg") -> Path:
    """Render procedural physics (Chladni nodal sand pattern / wave / split comparison) MP4."""
    w, h = size; n_fr = max(2, int(round(dur_s * fps))); cx_g, cy_g = np.linspace(-1.0, 1.0, min(w, 640), dtype=np.float32)[None, :], np.linspace(-1.0, 1.0, min(h, 360), dtype=np.float32)[:, None]
    bg_w = _table_backdrop(w, h, (44, 72, 102), (24, 42, 64), grid_step=max(64, w // 16))
    def _gen():
        for fi in range(n_fr):
            u = fi / max(1, n_fr - 1)
            if mode == "chladni":
                nf, mf = n + 1.6 * math.sin(math.pi * (u + 0.12)), m + 1.6 * math.cos(math.pi * (u + 0.12))
                nodal = np.exp(-26.0 * ((np.cos(nf*math.pi*cx_g)*np.cos(mf*math.pi*cy_g) - np.cos(mf*math.pi*cx_g)*np.cos(nf*math.pi*cy_g)) ** 2))
                fr = _animated_backdrop(w, h, (0,0,0), (0,0,0), fi, grid_step=0, amp=11.0, base_cache=cv2.resize(np.clip(np.stack([28+190*nodal, 22+215*nodal, 18+90*nodal], -1), 0, 255).astype(np.uint8), (w, h)))
            elif mode == "split":
                sp = _table_backdrop(w, h, (26, 58, 72), (16, 36, 48), grid_step=0); wx = int(w * (0.22 + 0.56 * (0.55 * u + 0.45 * (0.5 - 0.5 * math.cos(2 * math.pi * u)))))
                cv2.rectangle(sp, (0, 0), (wx, h), (48, 34, 62), -1); fr = _animated_backdrop(w, h, (26, 58, 72), (16, 36, 48), fi, grid_step=0, amp=11.5, base_cache=sp); cv2.line(fr, (wx, 0), (wx, h), (90, 225, 255), 5)
                fr = _draw_text(fr, compare_labels[0], (int(w * 0.08), int(h * 0.5)), size=40, color_rgb=(240, 150, 140), font_path=font_path); fr = _draw_text(fr, compare_labels[1], (int(w * 0.62), int(h * 0.5)), size=40, color_rgb=(120, 240, 180), font_path=font_path)
            else:
                fr = _animated_backdrop(w, h, (44, 72, 102), (24, 42, 64), fi, grid_step=max(64, w // 16), amp=11.5, base_cache=bg_w); xs = np.linspace(int(w * 0.08), int(w * 0.92), 260)
                cv2.polylines(fr, [np.column_stack([xs.astype(int), (h*0.55 + h*0.18*np.sin(0.015*xs+u*8.0)*np.cos(0.004*xs-u*3.0)).astype(int)])], False, (80, 235, 255), 4, cv2.LINE_AA)
            fr = _draw_text(fr, title, (int(w * 0.06), int(h * 0.07)), size=max(32, int(h * 0.048)), color_rgb=(245, 248, 252), font_path=font_path)
            fr = _draw_text(fr, f"{metric_label}  ({u*100:.0f}%)", (int(w * 0.06), int(h * 0.14)), size=max(22, int(h * 0.028)), color_rgb=(135, 225, 255), font_path=font_path)
            cv2.rectangle(fr, (int(w * 0.06), h - int(h * 0.05)), (int(w * (0.06 + 0.88 * u)), h - int(h * 0.04)), (80, 235, 255), -1); yield fr
    return _encode_frames(_gen(), out_mp4, w, h, fps, ffmpeg)

def render_fisheye_callout_clip(image_bgr: np.ndarray, focus_xy: tuple[float, float], callout_text: str, out_mp4: str | Path, *, size: tuple[int, int] = (1080, 1920), fps: int = FPS_DEFAULT, dur_s: float = 3.5, font_path: str | None = None, ffmpeg: str = "ffmpeg") -> Path:
    """Render barrel-distortion zoom push-in onto normalized focus_xy with yellow annotation callout."""
    w, h = size; base = cv2.resize(image_bgr, (w, h), interpolation=cv2.INTER_AREA); n_fr = max(2, int(round(dur_s * fps)))
    fx, fy = float(focus_xy[0]), float(focus_xy[1]); gx, gy = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :], np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    spot = 0.56 + 0.44 * np.exp(-10.0 * ((gx - fx)**2 + (gy - fy)**2))[..., None]
    def _gen():
        pxc, pyc = int(fx * w), int(fy * h)
        for fi in range(n_fr):
            u = fi / max(1, n_fr - 1); zoom = 1.0 + 0.35 * (0.60*u + 0.40*(1.0 - (1.0 - u)**2)); dx, dy, k = (gx - fx) / zoom, (gy - fy) / zoom, -0.22 * math.sin(math.pi * min(1.0, u * 1.15)); fac = 1.0 + k * (dx*dx + dy*dy)
            wr = (cv2.remap(base, np.clip((fx+dx*fac)*(w-1), 0, w-1).astype(np.float32), np.clip((fy+dy*fac)*(h-1), 0, h-1).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).astype(np.float32)*spot).astype(np.uint8)
            cv2.circle(wr, (pxc, pyc), 24, (40, 225, 255), 4, cv2.LINE_AA)
            if (sl := min(1.0, max(0.0, (u - 0.18) / 0.25))) > 0:
                bx, by = int(w * 0.1 + (1.0 - sl) * w * 0.65), max(60, min(h - 140, pyc - 90))
                cv2.line(wr, (pxc, pyc), (bx, by + 32), (40, 225, 255), 3, cv2.LINE_AA); cv2.rectangle(wr, (bx, by), (min(w - 30, bx + 480), by + 68), (40, 225, 255), -1)
                wr = _draw_text(wr, callout_text, (bx + 18, by + 16), size=28, color_rgb=(18, 18, 22), font_path=font_path, shadow=False)
            yield wr
    return _encode_frames(_gen(), out_mp4, w, h, fps, ffmpeg)

def auto_pace_cut(video_path: str | Path, out_mp4: str | Path, *, silence_db: float = -34.0, min_silence_s: float = 0.32, punch_zoom: float = 1.08, fps: int = FPS_DEFAULT, ffmpeg: str = "ffmpeg") -> dict:
    """SeeCut-inspired rhythmic talking-head silence cutter with alternating 1.08x punch-in zoom."""
    from .qa.engine import read_pcm_cached
    src, dst = Path(video_path), Path(out_mp4); xs = read_pcm_cached(src, sr=16000, ffmpeg=ffmpeg)
    cap = cv2.VideoCapture(str(src)); sfps, n_fr = float(cap.get(cv2.CAP_PROP_FPS) or fps), int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1080), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1920); dt = n_fr / max(1.0, sfps)
    if (nb := len(xs) // 1600) < 3: keeps = [(0.0, dt)]
    else:
        act = (20.0 * np.log10(np.sqrt(np.mean(xs[:nb*1600].reshape(nb, 1600)**2, axis=1)+1e-12)+1e-12)) > silence_db; keeps, gap, i = [], max(1, int(round(min_silence_s / 0.1))), 0
        while i < nb:
            if not act[i]: i += 1; continue
            j = i + 1
            while j < nb and (act[j] or (nxt := next((k for k in range(j, min(nb, j + gap)) if act[k]), None)) is not None): j = j + 1 if act[j] else nxt + 1
            keeps.append((round(max(0.0, i*0.1-0.05), 3), round(min(dt, j*0.1+0.05), 3))); i = j
        if not keeps: keeps = [(0.0, dt)]
    dst.parent.mkdir(parents=True, exist_ok=True); tmp_v = dst.with_suffix(".seecut_v.mp4"); kept = 0
    proc = subprocess.Popen([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p", str(tmp_v)], stdin=subprocess.PIPE)
    try:
        for si, (t0, t1) in enumerate(keeps):
            f0, f1, z = int(round(t0 * sfps)), min(n_fr, int(round(t1 * sfps))), (punch_zoom if si % 2 else 1.0); cw, ch = int(round(w / z)), int(round(h / z)); x0, y0 = (w - cw) // 2, (h - ch) // 2; cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
            for _ in range(max(0, f1 - f0)):
                ok, fr = cap.read()
                if not ok or fr is None: break
                if z > 1.0: fr = cv2.resize(fr[y0:y0+ch, x0:x0+cw], (w, h), interpolation=cv2.INTER_LANCZOS4)
                proc.stdin.write(np.ascontiguousarray(fr).tobytes()); kept += 1
    finally: cap.release(); proc.stdin.close(); proc.wait()
    pts = [f"[0:a]atrim={t0:.3f}:{t1:.3f},asetpts=PTS-STARTPTS[a{k}]" for k, (t0, t1) in enumerate(keeps)]; cat = "".join(f"[a{k}]" for k in range(len(keeps))) + f"concat=n={len(keeps)}:v=0:a=1[aout]"
    subprocess.run([ffmpeg, "-hide_banner", "-nostdin", "-v", "error", "-y", "-i", str(src), "-i", str(tmp_v), "-filter_complex", ";".join(pts)+";"+cat, "-map", "1:v", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(dst)], check=True)
    tmp_v.unlink(missing_ok=True); ks = round(kept / fps, 3); return {"output": str(dst), "kept_segments": keeps, "kept_s": ks, "removed_silence_s": round(max(0.0, dt - ks), 3), "disposition": "HOLD"}

def _encode_frames(frames: Iterable[np.ndarray], out_mp4: str | Path, w: int, h: int, fps: int = FPS_DEFAULT, ffmpeg: str = "ffmpeg") -> Path:
    (out := Path(out_mp4)).parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    try:
        for fr in frames: proc.stdin.write(np.ascontiguousarray(fr).tobytes())
    finally:
        proc.stdin.close()
        if proc.wait() != 0: raise RuntimeError(f"ffmpeg encode failed for {out}")
    return out

def export_hyperframes_html(spec: dict, out_dir: str | Path) -> Path:
    """Export declarative GSAP/HTML storyboard composition compatible with HeyGen HyperFrames."""
    od = Path(out_dir); od.mkdir(parents=True, exist_ok=True); size = spec.get("size", [1080, 1920]); w, h = int(size[0]), int(size[1]); rows, tc = [], 0.0
    for s in spec.get("shots", []): sd = float(s.get("dur", 3.0)); rows.append(f'  <section class="shot" data-id="{_html.escape(str(s.get("id","S")))}" data-start="{tc:.3f}" data-duration="{sd:.3f}"><div class="label">{_html.escape(str(s.get("id","S")))}</div><p>{_html.escape(str(s.get("prompt", s.get("recipe", ""))))}</p></section>'); tc += sd
    (out := od / "index.html").write_text(f"<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\"/><title>{_html.escape(str(spec.get('title', 'VSK Composition')))}</title><style>body{{margin:0;width:{w}px;height:{h}px;background:#0b0e14;color:#f4f7fb;font-family:sans-serif;overflow:hidden}}.shot{{position:absolute;inset:0;padding:48px;display:flex;flex-direction:column;justify-content:center}}.label{{font-size:28px;color:#50d2ff;letter-spacing:2px}}</style></head><body data-fps=\"{int(spec.get('fps', 24))}\" data-duration=\"{float(spec.get('duration', 30.0)):.3f}\">\n" + "\n".join(rows) + "\n</body></html>\n", encoding="utf-8")
    return out
