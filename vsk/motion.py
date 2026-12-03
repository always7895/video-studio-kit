"""Deterministic motion graphics, data charts, halftone collage, procedural physics & HTML exporter (vsk v3.0.0)."""
from __future__ import annotations

import html as _html
import math
import subprocess
import wave
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS_DEFAULT = 24


def _load_font(size: int, font_path: str | None = None) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    cands = [p for p in (font_path, "C:/Windows/Fonts/msjhbd.ttc", "C:/Windows/Fonts/arialbd.ttf",
                        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf") if p]
    for p in cands:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _draw_text(
    bgr: np.ndarray,
    text: str,
    xy: tuple[int, int],
    size: int = 44,
    color_rgb: tuple[int, int, int] = (245, 247, 250),
    *,
    font_path: str | None = None,
    center: bool = False,
    shadow: bool = True,
) -> np.ndarray:
    pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    font = _load_font(size, font_path)
    x, y = int(xy[0]), int(xy[1])
    if center:
        bb = draw.textbbox((0, 0), text, font=font)
        x -= (bb[2] - bb[0]) // 2
        y -= (bb[3] - bb[1]) // 2
    if shadow:
        draw.text((x + 2, y + 2), text, font=font, fill=(10, 12, 16))
    draw.text((x, y), text, font=font, fill=color_rgb)
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def _table_backdrop(w: int, h: int, top_bgr=(16, 20, 30), bot_bgr=(8, 10, 16), grid_step: int = 80) -> np.ndarray:
    wy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    bg = np.clip((1.0 - wy) * np.array(top_bgr, np.float32) + wy * np.array(bot_bgr, np.float32), 0, 255).astype(np.uint8)
    bg = np.broadcast_to(bg, (h, w, 3)).copy()
    if grid_step > 0:
        bg[::grid_step, :] = np.clip(bg[::grid_step, :].astype(np.int16) + 12, 0, 255).astype(np.uint8)
        bg[:, ::grid_step] = np.clip(bg[:, ::grid_step].astype(np.int16) + 12, 0, 255).astype(np.uint8)
    return bg


def _encode_frames(frames: Iterable[np.ndarray], out_mp4: str | Path, w: int, h: int, fps: int = FPS_DEFAULT, ffmpeg: str = "ffmpeg") -> Path:
    out = Path(out_mp4)
    out.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "19",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
        stdin=subprocess.PIPE,
    )
    try:
        for fr in frames:
            proc.stdin.write(np.ascontiguousarray(fr).tobytes())
    finally:
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg encode failed for {out}")
    return out


def _animated_backdrop(
    w: int,
    h: int,
    top_bgr: tuple[int, int, int],
    bot_bgr: tuple[int, int, int],
    fi: int,
    *,
    grid_step: int = 80,
    amp: float = 11.5,
    speed: float = 0.28,
    base_cache: np.ndarray | None = None,
) -> np.ndarray:
    bg = base_cache if base_cache is not None else _table_backdrop(w, h, top_bgr, bot_bgr, grid_step=grid_step)
    gx = np.linspace(0.0, 3.0 * math.pi, 160, dtype=np.float32)[None, :]
    gy = np.linspace(0.0, 2.0 * math.pi, 90, dtype=np.float32)[:, None]
    small_wave = amp * np.sin(gx + gy - float(fi) * speed)
    wave = cv2.resize(small_wave, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
    return np.clip(bg.astype(np.float32) + wave, 0, 255).astype(np.uint8)


def render_candlestick_clip(
    ohlc_series: Sequence[Sequence[float]],
    out_mp4: str | Path,
    *,
    title: str = "Market Inflection",
    subtitle: str = "OHLC Verified Series",
    highlight_idx: int = -1,
    size: tuple[int, int] = (1920, 1080),
    fps: int = FPS_DEFAULT,
    dur_s: float = 4.0,
    font_path: str | None = None,
    ffmpeg: str = "ffmpeg",
) -> Path:
    """Render an animated dark trading terminal candlestick chart MP4 (zero node/browser dependency)."""
    w, h = size
    n_fr = max(2, int(round(dur_s * fps)))
    n_bars = len(ohlc_series)
    if n_bars < 2:
        raise ValueError("ohlc_series needs at least 2 candles")
    hi_idx = highlight_idx if highlight_idx >= 0 else n_bars - 1
    lows = min(float(b[2]) for b in ohlc_series)
    highs = max(float(b[1]) for b in ohlc_series)
    span = max(1e-4, highs - lows)
    pad_l, pad_r, pad_t, pad_b = int(w * 0.08), int(w * 0.08), int(h * 0.22), int(h * 0.14)
    cw, ch = w - pad_l - pad_r, h - pad_t - pad_b
    base_bg = _table_backdrop(w, h, (18, 22, 34), (9, 11, 18), grid_step=max(64, w // 18))

    def _y(val: float) -> int:
        return int(round(pad_t + ch * (1.0 - (val - lows) / span)))

    frames = []
    for fi in range(n_fr):
        u = fi / max(1, n_fr - 1)
        prog = 0.35 + u * (n_bars - 0.35) * 1.05
        vis_bars = max(1, min(n_bars, int(math.floor(prog)) + 1))
        fr = _animated_backdrop(w, h, (18, 22, 34), (9, 11, 18), fi, amp=11.5, base_cache=base_bg)
        step_x = cw / n_bars
        bar_w = max(6, int(step_x * 0.56))
        closes_x, closes_y = [], []
        for idx in range(vis_bars):
            op, hi, lo, cl = [float(v) for v in ohlc_series[idx][:4]]
            if idx == vis_bars - 1 and prog < n_bars:
                grow = max(0.08, min(1.0, prog - idx))
                hi = op + (hi - op) * grow
                lo = op + (lo - op) * grow
                cl = op + (cl - op) * grow
            cx = int(round(pad_l + (idx + 0.5) * step_x))
            col = (95, 220, 90) if cl >= op else (70, 80, 245)
            cv2.line(fr, (cx, _y(hi)), (cx, _y(lo)), col, 2, cv2.LINE_AA)
            y0, y1 = min(_y(op), _y(cl)), max(_y(op), _y(cl))
            if y1 - y0 < 3:
                y1 = y0 + 3
            cv2.rectangle(fr, (cx - bar_w // 2, y0), (cx + bar_w // 2, y1), col, -1)
            closes_x.append(cx); closes_y.append(_y(cl))
            if idx == hi_idx and vis_bars > hi_idx:
                pulse = int(6 + 4 * math.sin(fi * 0.45))
                cv2.circle(fr, (cx, _y(cl)), 16 + pulse, (60, 210, 255), 3, cv2.LINE_AA)
        if len(closes_x) >= 2:
            pts = np.array(list(zip(closes_x, closes_y)), dtype=np.int32)
            cv2.polylines(fr, [pts], False, (255, 210, 80), 2, cv2.LINE_AA)
        last_cl = float(ohlc_series[vis_bars - 1][3])
        fr = _draw_text(fr, title, (pad_l, int(h * 0.06)), size=max(32, int(h * 0.048)), color_rgb=(250, 250, 252), font_path=font_path)
        fr = _draw_text(fr, f"{subtitle}  |  {last_cl:,.2f}", (pad_l, int(h * 0.13)), size=max(22, int(h * 0.028)), color_rgb=(135, 215, 255), font_path=font_path)
        # Moving progress ruler bar at bottom
        prog_x = int(round(pad_l + cw * u))
        cv2.rectangle(fr, (pad_l, h - int(h * 0.06)), (prog_x, h - int(h * 0.048)), (60, 210, 255), -1)
        frames.append(fr)
    return _encode_frames(frames, out_mp4, w, h, fps, ffmpeg)


def render_timeline_map_clip(
    waypoints: Sequence[tuple[float, float, str]],
    years: Sequence[int | str],
    out_mp4: str | Path,
    *,
    title: str = "Historical Trajectory",
    quote: str = "",
    quote_source: str = "",
    size: tuple[int, int] = (1920, 1080),
    fps: int = FPS_DEFAULT,
    dur_s: float = 4.5,
    font_path: str | None = None,
    ffmpeg: str = "ffmpeg",
) -> Path:
    """Render an archival map-route + sweeping chronology ruler + source-cited quote MP4."""
    w, h = size
    n_fr = max(2, int(round(dur_s * fps)))
    bg = _table_backdrop(w, h, (62, 82, 102), (36, 52, 68), grid_step=max(72, w // 14))
    # Decorative parchment contour arcs
    for rad in (int(w * 0.18), int(w * 0.30), int(w * 0.42)):
        cv2.circle(bg, (w // 2, int(h * 0.48)), rad, (96, 114, 134), 1, cv2.LINE_AA)
    pts = [(int(px * w), int(py * h), lbl) for px, py, lbl in waypoints]
    pad_l, bar_y = int(w * 0.08), int(h * 0.87)
    bar_w = w - 2 * pad_l

    frames = []
    for fi in range(n_fr):
        u = fi / max(1, n_fr - 1)
        fr = _animated_backdrop(w, h, (62, 82, 102), (36, 52, 68), fi, amp=11.5, base_cache=bg)
        # Smooth path reveal across normalized waypoints
        if len(pts) >= 2:
            seg_f = u * (len(pts) - 1)
            full_n = int(math.floor(seg_f))
            frac = seg_f - full_n
            for k in range(full_n):
                cv2.line(fr, pts[k][:2], pts[k + 1][:2], (85, 195, 245), 5, cv2.LINE_AA)
            if full_n < len(pts) - 1:
                x_e = int(pts[full_n][0] + (pts[full_n + 1][0] - pts[full_n][0]) * frac)
                y_e = int(pts[full_n][1] + (pts[full_n + 1][1] - pts[full_n][1]) * frac)
                cv2.line(fr, pts[full_n][:2], (x_e, y_e), (95, 225, 255), 5, cv2.LINE_AA)
                cv2.circle(fr, (x_e, y_e), 10, (255, 240, 160), -1, cv2.LINE_AA)
        for k, (px, py, lbl) in enumerate(pts):
            thresh = k / max(1, len(pts) - 1)
            if u + 0.02 >= thresh:
                cv2.circle(fr, (px, py), 11, (70, 200, 255), -1, cv2.LINE_AA)
                cv2.circle(fr, (px, py), 15, (235, 240, 245), 2, cv2.LINE_AA)
                fr = _draw_text(fr, lbl, (px + 18, py - 18), size=max(22, int(h * 0.028)), color_rgb=(245, 232, 195), font_path=font_path)
        fr = _draw_text(fr, title, (pad_l, int(h * 0.06)), size=max(32, int(h * 0.048)), color_rgb=(248, 242, 228), font_path=font_path)
        if quote:
            qbox_y = int(h * 0.67)
            cv2.rectangle(fr, (pad_l, qbox_y), (w - pad_l, qbox_y + int(h * 0.13)), (18, 22, 28), -1)
            cv2.rectangle(fr, (pad_l, qbox_y), (pad_l + 8, qbox_y + int(h * 0.13)), (95, 205, 250), -1)
            fr = _draw_text(fr, f'"{quote}"', (pad_l + 24, qbox_y + 16), size=max(20, int(h * 0.025)), color_rgb=(245, 245, 248), font_path=font_path)
            if quote_source:
                fr = _draw_text(fr, f"Source: {quote_source}", (pad_l + 24, qbox_y + int(h * 0.078)), size=max(16, int(h * 0.020)), color_rgb=(170, 205, 225), font_path=font_path)
        # Timeline ruler sweep
        cv2.line(fr, (pad_l, bar_y), (pad_l + bar_w, bar_y), (110, 120, 138), 3)
        for yi, yr in enumerate(years):
            yx = int(pad_l + bar_w * (yi / max(1, len(years) - 1)))
            cv2.line(fr, (yx, bar_y - 12), (yx, bar_y + 12), (200, 210, 220), 2)
            fr = _draw_text(fr, str(yr), (yx, bar_y + 32), size=max(18, int(h * 0.024)), color_rgb=(220, 225, 232), font_path=font_path, center=True)
        cx_r = int(pad_l + bar_w * u)
        cv2.circle(fr, (cx_r, bar_y), 9, (75, 210, 255), -1, cv2.LINE_AA)
        frames.append(fr)
    return _encode_frames(frames, out_mp4, w, h, fps, ffmpeg)


def render_collage_broll_clip(
    headline: str,
    bullet_cards: Sequence[str],
    out_mp4: str | Path,
    *,
    source_tag: str = "VERIFIED RECORD",
    accent_bgr: tuple[int, int, int] = (50, 210, 255),
    size: tuple[int, int] = (1080, 1920),
    fps: int = FPS_DEFAULT,
    dur_s: float = 4.0,
    font_path: str | None = None,
    ffmpeg: str = "ffmpeg",
) -> Path:
    """Render editorial halftone paper-collage B-roll with torn-card staggered reveal (gbro-collage style)."""
    w, h = size
    n_fr = max(2, int(round(dur_s * fps)))
    # Build crisp halftone dot backdrop once
    yy, xx = np.mgrid[0:h:16, 0:w:16]
    dots = np.full((h, w, 3), (235, 230, 222), dtype=np.uint8)
    for r in range(8, h, 20):
        for c in range(8, w, 20):
            cv2.circle(dots, (c, r), 3, (212, 206, 196), -1)
    pad = int(w * 0.08)
    cards = list(bullet_cards[:4])

    frames = []
    for fi in range(n_fr):
        u = fi / max(1, n_fr - 1)
        fr = _animated_backdrop(w, h, (235, 230, 222), (235, 230, 222), fi, grid_step=0, amp=11.5, base_cache=dots)
        # Top newspaper masthead bar
        cv2.rectangle(fr, (pad, int(h * 0.08)), (w - pad, int(h * 0.125)), (24, 24, 28), -1)
        fr = _draw_text(fr, source_tag, (pad + 20, int(h * 0.092)), size=max(20, int(h * 0.022)), color_rgb=(accent_bgr[2], accent_bgr[1], accent_bgr[0]), font_path=font_path, shadow=False)
        # Highlighter sweep across headline
        hl_w = int((w - 2 * pad) * min(1.0, u * 1.8))
        cv2.rectangle(fr, (pad, int(h * 0.16)), (pad + hl_w, int(h * 0.215)), accent_bgr, -1)
        fr = _draw_text(fr, headline, (pad + 12, int(h * 0.165)), size=max(34, int(h * 0.036)), color_rgb=(20, 22, 26), font_path=font_path, shadow=False)
        # Staggered paper collage cards sliding in vertically
        card_top = int(h * 0.28)
        card_h = int(h * 0.125)
        gap = int(h * 0.028)
        for ci, txt in enumerate(cards):
            appear = max(0.0, min(1.0, (u - ci * 0.18) / 0.22))
            if appear <= 0.0:
                continue
            ease = 1.0 - (1.0 - appear) ** 3
            dx = int((1.0 - ease) * w * 0.45 * (-1 if ci % 2 else 1))
            y0 = card_top + ci * (card_h + gap)
            cv2.rectangle(fr, (pad + dx + 10, y0 + 10), (w - pad + dx + 10, y0 + card_h + 10), (40, 38, 35), -1)
            cv2.rectangle(fr, (pad + dx, y0), (w - pad + dx, y0 + card_h), (250, 248, 242), -1)
            cv2.rectangle(fr, (pad + dx, y0), (pad + dx + 14, y0 + card_h), accent_bgr, -1)
            fr = _draw_text(fr, txt, (pad + dx + 34, y0 + card_h // 2), size=max(22, int(h * 0.024)), color_rgb=(24, 24, 28), font_path=font_path, center=False, shadow=False)
        frames.append(fr)
    return _encode_frames(frames, out_mp4, w, h, fps, ffmpeg)


def render_science_viz_clip(
    title: str,
    metric_label: str,
    out_mp4: str | Path,
    *,
    mode: str = "chladni",
    n: int = 3,
    m: int = 5,
    compare_labels: tuple[str, str] = ("Baseline", "Tuned Mode"),
    size: tuple[int, int] = (1920, 1080),
    fps: int = FPS_DEFAULT,
    dur_s: float = 4.0,
    font_path: str | None = None,
    ffmpeg: str = "ffmpeg",
) -> Path:
    """Render procedural physics (Chladni nodal sand pattern / wave / split comparison) MP4."""
    w, h = size
    n_fr = max(2, int(round(dur_s * fps)))
    cx_grid = np.linspace(-1.0, 1.0, min(w, 640), dtype=np.float32)[None, :]
    cy_grid = np.linspace(-1.0, 1.0, min(h, 360), dtype=np.float32)[:, None]

    bg_wave = _table_backdrop(w, h, (44, 72, 102), (24, 42, 64), grid_step=max(64, w // 16))
    frames = []
    for fi in range(n_fr):
        u = fi / max(1, n_fr - 1)
        if mode == "chladni":
            n_f = n + 1.6 * math.sin(math.pi * (u + 0.12))
            m_f = m + 1.6 * math.cos(math.pi * (u + 0.12))
            z = np.cos(n_f * math.pi * cx_grid) * np.cos(m_f * math.pi * cy_grid) - np.cos(m_f * math.pi * cx_grid) * np.cos(n_f * math.pi * cy_grid)
            nodal = np.exp(-26.0 * (z ** 2))
            img_small = np.zeros((*nodal.shape, 3), dtype=np.float32)
            img_small[..., 0] = 28 + 190 * nodal
            img_small[..., 1] = 22 + 215 * nodal
            img_small[..., 2] = 18 + 90 * nodal
            base_c = cv2.resize(np.clip(img_small, 0, 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
            fr = _animated_backdrop(w, h, (0, 0, 0), (0, 0, 0), fi, grid_step=0, amp=11.0, base_cache=base_c)
        elif mode == "split":
            base_sp = _table_backdrop(w, h, (26, 58, 72), (16, 36, 48), grid_step=0)
            wx = int(w * (0.22 + 0.56 * (0.55 * u + 0.45 * (0.5 - 0.5 * math.cos(2 * math.pi * u)))))
            cv2.rectangle(base_sp, (0, 0), (wx, h), (48, 34, 62), -1)
            fr = _animated_backdrop(w, h, (26, 58, 72), (16, 36, 48), fi, grid_step=0, amp=11.5, base_cache=base_sp)
            cv2.line(fr, (wx, 0), (wx, h), (90, 225, 255), 5)
            fr = _draw_text(fr, compare_labels[0], (int(w * 0.08), int(h * 0.5)), size=40, color_rgb=(240, 150, 140), font_path=font_path)
            fr = _draw_text(fr, compare_labels[1], (int(w * 0.62), int(h * 0.5)), size=40, color_rgb=(120, 240, 180), font_path=font_path)
        else:
            fr = _animated_backdrop(w, h, (44, 72, 102), (24, 42, 64), fi, grid_step=max(64, w // 16), amp=11.5, base_cache=bg_wave)
            xs = np.linspace(int(w * 0.08), int(w * 0.92), 260)
            ys = h * 0.55 + h * 0.18 * np.sin(0.015 * xs + u * 8.0) * np.cos(0.004 * xs - u * 3.0)
            pts = np.array(list(zip(xs.astype(int), ys.astype(int))), dtype=np.int32)
            cv2.polylines(fr, [pts], False, (80, 235, 255), 4, cv2.LINE_AA)
        fr = _draw_text(fr, title, (int(w * 0.06), int(h * 0.07)), size=max(32, int(h * 0.048)), color_rgb=(245, 248, 252), font_path=font_path)
        fr = _draw_text(fr, f"{metric_label}  ({u*100:.0f}%)", (int(w * 0.06), int(h * 0.14)), size=max(22, int(h * 0.028)), color_rgb=(135, 225, 255), font_path=font_path)
        # Bottom precision ruler bar
        cv2.rectangle(fr, (int(w * 0.06), h - int(h * 0.05)), (int(w * (0.06 + 0.88 * u)), h - int(h * 0.04)), (80, 235, 255), -1)
        frames.append(fr)
    return _encode_frames(frames, out_mp4, w, h, fps, ffmpeg)


def render_fisheye_callout_clip(
    image_bgr: np.ndarray,
    focus_xy: tuple[float, float],
    callout_text: str,
    out_mp4: str | Path,
    *,
    size: tuple[int, int] = (1080, 1920),
    fps: int = FPS_DEFAULT,
    dur_s: float = 3.5,
    font_path: str | None = None,
    ffmpeg: str = "ffmpeg",
) -> Path:
    """Render barrel-distortion zoom push-in onto normalized focus_xy with yellow annotation callout."""
    w, h = size
    base = cv2.resize(image_bgr, (w, h), interpolation=cv2.INTER_AREA)
    n_fr = max(2, int(round(dur_s * fps)))
    fx, fy = float(focus_xy[0]), float(focus_xy[1])
    gx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    gy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    spot = 0.56 + 0.44 * np.exp(-10.0 * ((gx - fx) ** 2 + (gy - fy) ** 2))[..., None]

    frames = []
    for fi in range(n_fr):
        u = fi / max(1, n_fr - 1)
        zoom = 1.0 + 0.35 * (0.60 * u + 0.40 * (1.0 - (1.0 - u) ** 2))
        dx = (gx - fx) / zoom
        dy = (gy - fy) / zoom
        r2 = dx * dx + dy * dy
        k = -0.22 * math.sin(math.pi * min(1.0, u * 1.15))
        map_x = np.clip((fx + dx * (1.0 + k * r2)) * (w - 1), 0, w - 1).astype(np.float32)
        map_y = np.clip((fy + dy * (1.0 + k * r2)) * (h - 1), 0, h - 1).astype(np.float32)
        warped = (cv2.remap(base, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).astype(np.float32) * spot).astype(np.uint8)
        px_c, py_c = int(fx * w), int(fy * h)
        cv2.circle(warped, (px_c, py_c), 24, (40, 225, 255), 4, cv2.LINE_AA)
        slide = min(1.0, max(0.0, (u - 0.18) / 0.25))
        if slide > 0:
            bx = int(w * 0.1 + (1.0 - slide) * w * 0.65)
            by = max(60, min(h - 140, py_c - 90))
            cv2.line(warped, (px_c, py_c), (bx, by + 32), (40, 225, 255), 3, cv2.LINE_AA)
            cv2.rectangle(warped, (bx, by), (min(w - 30, bx + 480), by + 68), (40, 225, 255), -1)
            warped = _draw_text(warped, callout_text, (bx + 18, by + 16), size=28, color_rgb=(18, 18, 22), font_path=font_path, shadow=False)
        frames.append(warped)
    return _encode_frames(frames, out_mp4, w, h, fps, ffmpeg)


def auto_pace_cut(
    video_path: str | Path,
    out_mp4: str | Path,
    *,
    silence_db: float = -34.0,
    min_silence_s: float = 0.32,
    punch_zoom: float = 1.08,
    fps: int = FPS_DEFAULT,
    ffmpeg: str = "ffmpeg",
) -> dict:
    """SeeCut-inspired rhythmic talking-head silence cutter with alternating 1.08x punch-in zoom."""
    src, dst = Path(video_path), Path(out_mp4)
    pcm = subprocess.run([ffmpeg, "-hide_banner", "-nostdin", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], capture_output=True).stdout
    xs = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    cap = cv2.VideoCapture(str(src))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or fps)
    n_fr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1080)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1920)
    dur_total = n_fr / max(1.0, src_fps)

    win = 1600  # 0.1s bins
    n_bins = len(xs) // win
    if n_bins < 3:
        keep_segs = [(0.0, dur_total)]
    else:
        db = 20.0 * np.log10(np.sqrt(np.mean(xs[: n_bins * win].reshape(n_bins, win) ** 2, axis=1) + 1e-12) + 1e-12)
        active = db > silence_db
        keep_segs: list[tuple[float, float]] = []
        min_gap_bins = max(1, int(round(min_silence_s / 0.1)))
        i = 0
        while i < n_bins:
            if not active[i]:
                i += 1
                continue
            j = i + 1
            while j < n_bins:
                if active[j]:
                    j += 1
                else:
                    nxt = next((k for k in range(j, min(n_bins, j + min_gap_bins)) if active[k]), None)
                    if nxt is not None:
                        j = nxt + 1
                    else:
                        break
            keep_segs.append((round(max(0.0, i * 0.1 - 0.05), 3), round(min(dur_total, j * 0.1 + 0.05), 3)))
            i = j
        if not keep_segs:
            keep_segs = [(0.0, dur_total)]

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_v = dst.with_suffix(".seecut_v.mp4")
    proc = subprocess.Popen(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p", str(tmp_v)],
        stdin=subprocess.PIPE,
    )
    kept_frames = 0
    try:
        for si, (t0, t1) in enumerate(keep_segs):
            f0, f1 = int(round(t0 * src_fps)), min(n_fr, int(round(t1 * src_fps)))
            z = punch_zoom if (si % 2 == 1) else 1.0
            cw, ch = int(round(w / z)), int(round(h / z))
            x0, y0 = (w - cw) // 2, (h - ch) // 2
            cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
            for _ in range(max(0, f1 - f0)):
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                if z > 1.0:
                    fr = cv2.resize(fr[y0 : y0 + ch, x0 : x0 + cw], (w, h), interpolation=cv2.INTER_LANCZOS4)
                proc.stdin.write(np.ascontiguousarray(fr).tobytes())
                kept_frames += 1
    finally:
        cap.release()
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("SeeCut video encode failed")

    # Concatenate matching audio intervals and mux onto paced video
    parts = [f"[0:a]atrim={t0:.3f}:{t1:.3f},asetpts=PTS-STARTPTS[a{k}]" for k, (t0, t1) in enumerate(keep_segs)]
    cat = "".join(f"[a{k}]" for k in range(len(keep_segs))) + f"concat=n={len(keep_segs)}:v=0:a=1[aout]"
    subprocess.run(
        [ffmpeg, "-hide_banner", "-nostdin", "-v", "error", "-y", "-i", str(src), "-i", str(tmp_v),
         "-filter_complex", ";".join(parts) + ";" + cat, "-map", "1:v", "-map", "[aout]",
         "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(dst)],
        check=True,
    )
    tmp_v.unlink(missing_ok=True)
    kept_s = round(kept_frames / fps, 3)
    return {"output": str(dst), "kept_segments": keep_segs, "kept_s": kept_s, "removed_silence_s": round(max(0.0, dur_total - kept_s), 3), "disposition": "HOLD"}


def export_hyperframes_html(spec: dict, out_dir: str | Path) -> Path:
    """Export declarative GSAP/HTML storyboard composition compatible with HeyGen HyperFrames."""
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    title = _html.escape(str(spec.get("title", "VSK Composition")))
    size = spec.get("size", [1080, 1920])
    w, h = int(size[0]), int(size[1])
    fps = int(spec.get("fps", 24))
    dur = float(spec.get("duration", 30.0))
    rows = []
    t_cur = 0.0
    for s in spec.get("shots", []):
        sd = float(s.get("dur", 3.0))
        sid = _html.escape(str(s.get("id", "S")))
        txt = _html.escape(str(s.get("prompt", s.get("recipe", ""))))
        rows.append(
            f'  <section class="shot" data-id="{sid}" data-start="{t_cur:.3f}" data-duration="{sd:.3f}">\n'
            f'    <div class="label">{sid}</div><p>{txt}</p>\n'
            f'  </section>'
        )
        t_cur += sd
    html_src = (
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\"/>\n"
        f"<title>{title}</title>\n"
        f"<style>body{{margin:0;width:{w}px;height:{h}px;background:#0b0e14;color:#f4f7fb;font-family:sans-serif;overflow:hidden}}"
        ".shot{position:absolute;inset:0;padding:48px;display:flex;flex-direction:column;justify-content:center}"
        ".label{font-size:28px;color:#50d2ff;letter-spacing:2px}</style>\n</head>\n"
        f"<body data-fps=\"{fps}\" data-duration=\"{dur:.3f}\">\n" + "\n".join(rows) + "\n</body>\n</html>\n"
    )
    out = od / "index.html"
    out.write_text(html_src, encoding="utf-8")
    return out
