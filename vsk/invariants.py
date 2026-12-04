"""Formal invariant verifiers for 3D product integration, halo/jitter/sharpness QA, O-1 audio, and compliance (HOLD)."""
from __future__ import annotations

import json
import math
import re
import subprocess
import unicodedata
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np

from .qa.engine import (
    _gray_frames,
    _imread,
    alt_ratio,
    audio_metrics,
    detect_cuts,
    frame_diffs,
    freeze_runs,
    in_shot_jumps,
)


def nfkc_normalize(text: str) -> str:
    """NFKC-normalize and strip invisible/whitespace padding to prevent homoglyph or spacing bypasses."""
    norm = unicodedata.normalize("NFKC", str(text or ""))
    return re.sub(r"[\s\u200b-\u200f\ufeff]+", "", norm).lower()


def check_native_scale(src_wh: tuple[int, int], box: Sequence[int], *, min_cutout_px: int = 350) -> dict[str, Any]:
    """INV-01: Verify native pixel scale <= 1.0 and cutout resolution adequacy."""
    sw, sh = int(src_wh[0]), int(src_wh[1])
    bw, bh = int(box[2]), int(box[3])
    scale = max(bw / max(1, sw), bh / max(1, sh))
    ok = scale <= 1.0 + 1e-6 and sw >= min_cutout_px
    return {"invariant": "INV-01", "ok": ok, "scale": round(scale, 6), "source_wh": [sw, sh], "box_wh": [bw, bh]}


def check_pack_measured_shift(frames_bgr: Sequence[np.ndarray], box: Sequence[int], *, max_shift_px: float = 0.30) -> dict[str, Any]:
    """INV-02: Measure real pixel displacement inside pack ROI via windowed phaseCorrelate (never trust metadata)."""
    if len(frames_bgr) < 2:
        return {"invariant": "INV-02", "ok": True, "max_shift_px": 0.0, "shifts": []}
    x, y, w, h = [int(v) for v in box]
    fh, fw = frames_bgr[0].shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(fw, x + w), min(fh, y + h)
    hann = cv2.createHanningWindow((max(2, x1 - x0), max(2, y1 - y0)), cv2.CV_32F)
    shifts: list[float] = []
    g_prev = cv2.cvtColor(frames_bgr[0][y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    g0m = g_prev - float(g_prev.mean())
    (sx0, sy0), _ = (cv2.phaseCorrelate(g0m, g0m, hann) if g0m.max() > g0m.min() else ((0.0, 0.0), 1.0))
    for i in range(1, len(frames_bgr)):
        g0 = g_prev
        g1 = cv2.cvtColor(frames_bgr[i][y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
        g_prev = g1
        if np.allclose(g0, g1, atol=1e-4):
            shifts.append(0.0)
            continue
        g0_c = g0 - float(g0.mean())
        g1_c = g1 - float(g1.mean())
        (sx_i, sy_i), _ = (cv2.phaseCorrelate(g0_c, g0_c, hann) if i > 1 else ((sx0, sy0), 1.0))
        (dx, dy), _ = cv2.phaseCorrelate(g0_c, g1_c, hann)
        shifts.append(round(float(math.hypot(dx - sx_i, dy - sy_i)), 4))
    mx = max(shifts, default=0.0)
    return {"invariant": "INV-02", "ok": mx <= max_shift_px, "max_shift_px": mx, "threshold_px": max_shift_px, "shifts": shifts[:16]}


def check_pack_ring_halo(
    frames_bgr: Sequence[np.ndarray],
    pack_alpha_full: np.ndarray,
    *,
    edge_tol: int = 3,
    bg_ref_bgr: np.ndarray | None = None,
) -> dict[str, Any]:
    """INV-03: Detect bright/chromatic outer ring halos using robust L median/MAD reference band + 3-frame IoU tracking."""
    if not frames_bgr:
        return {"invariant": "INV-03", "ok": True, "places": 0, "tracks": []}
    fh_r, fw_r = frames_bgr[0].shape[:2]
    min_area = max(12, round(fh_r * fw_r / 40_000))
    lab_bg = (
        cv2.cvtColor(bg_ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        if (bg_ref_bgr is not None and bg_ref_bgr.shape[:2] == (fh_r, fw_r))
        else None
    )
    alpha = pack_alpha_full > 0
    if not alpha.any():
        return {"invariant": "INV-03", "ok": False, "places": 1, "error": "empty alpha"}
    a8 = alpha.astype(np.uint8)
    ker = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    ring = (cv2.dilate(a8, ker(12)) > 0) & ~alpha
    band = (cv2.dilate(a8, ker(34)) > 0) & ~(cv2.dilate(a8, ker(14)) > 0)
    dist = cv2.distanceTransform((~alpha).astype(np.uint8), cv2.DIST_L2, 3)
    gx, gy = cv2.Sobel(dist, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(dist, cv2.CV_32F, 0, 1, ksize=3)
    vert_tan = np.abs(gx) >= np.abs(gy)
    band_cols = band.sum(axis=0)

    active_tracks: list[dict[str, Any]] = []
    finished: list[dict[str, Any]] = []
    for fi, fr in enumerate(frames_bgr):
        lab = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB).astype(np.float32)
        ref_L = lab[:, :, 0][band]
        med_L = float(np.median(ref_L))
        mad_L = float(np.median(np.abs(ref_L - med_L)))
        scale_L = 1.4826 * mad_L
        valid = band & ((np.abs(lab[:, :, 0] - med_L) == 0.0) if scale_L == 0.0 else (np.abs(lab[:, :, 0] - med_L) <= 4.0 * scale_L))
        if not valid.any():
            continue
        judgeable = (band_cols > 0) & (valid.sum(axis=0) >= 0.5 * band_cols)
        ref_med = np.median(lab[valid], axis=0)
        dL = lab[:, :, 0] - float(ref_med[0])
        rz = dL / scale_L if scale_L > 0 else np.where(dL > 0, np.inf, 0.0)
        dab = np.hypot(lab[:, :, 1] - float(ref_med[1]), lab[:, :, 2] - float(ref_med[2]))
        cand = (((dL > 15.0) & (rz > 3.0)) | (dab > 12.0)) & ring & judgeable[None, :]
        if lab_bg is not None:
            dL_raw = lab[:, :, 0] - lab_bg[:, :, 0]
            dab_raw = np.hypot(lab[:, :, 1] - lab_bg[:, :, 1], lab[:, :, 2] - lab_bg[:, :, 2])
            cand = cand & ((dL_raw > 10.0) | ((dL_raw >= -2.0) & (dab_raw > 16.0) & (dist > 2.5)))
        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
        cur_blocks: list[np.ndarray] = []
        for cid in range(1, n_cc):
            bw_c, bh_c, area = int(stats[cid, cv2.CC_STAT_WIDTH]), int(stats[cid, cv2.CC_STAT_HEIGHT]), int(stats[cid, cv2.CC_STAT_AREA])
            if area < min_area or max(bw_c, bh_c) / max(1, min(bw_c, bh_c)) < 3.0:
                continue
            blk = labels == cid
            v_ratio = float(vert_tan[blk].mean())
            is_vert = bh_c >= bw_c
            if (is_vert and v_ratio >= 0.5) or ((not is_vert) and v_ratio <= 0.5):
                cur_blocks.append(blk)
        matched = set()
        next_tracks = []
        for tr in active_tracks:
            best_i, best_iou = -1, 0.0
            for idx, blk in enumerate(cur_blocks):
                if idx in matched:
                    continue
                inter = int(np.count_nonzero(tr["mask"] & blk))
                if inter:
                    iou = inter / max(1, int(np.count_nonzero(tr["mask"] | blk)))
                    if iou > 0.3 and iou > best_iou:
                        best_i, best_iou = idx, iou
            if best_i >= 0:
                matched.add(best_i)
                tr["mask"] = cur_blocks[best_i]
                tr["len"] += 1
                tr["last"] = fi
                next_tracks.append(tr)
            elif tr["len"] >= edge_tol:
                finished.append({"start": tr["start"], "end": tr["last"], "len": tr["len"]})
        for idx, blk in enumerate(cur_blocks):
            if idx not in matched:
                next_tracks.append({"mask": blk, "start": fi, "last": fi, "len": 1})
        active_tracks = next_tracks
    for tr in active_tracks:
        if tr["len"] >= edge_tol:
            finished.append({"start": tr["start"], "end": tr["last"], "len": tr["len"]})
    return {"invariant": "INV-03", "ok": len(finished) == 0, "places": len(finished), "tracks": finished[:8]}


def check_pack_sharpness_ratio(
    frame_bgr: np.ndarray,
    box: Sequence[int],
    alpha_roi: np.ndarray | None = None,
    *,
    min_ratio: float = 0.35,
    max_ratio: float = 3.0,
) -> dict[str, Any]:
    """INV-04 (#57): Measure Laplacian sharpness ratio between package surface and adjacent tabletop contact zone."""
    fh, fw = frame_bgr.shape[:2]
    x, y, w, h = [int(v) for v in box]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(fw, x + w), min(fh, y + h)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    pk_lap = lap[y0:y1, x0:x1]
    if alpha_roi is not None and alpha_roi.shape[:2] == pk_lap.shape:
        core = cv2.erode((alpha_roi > 128).astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
        var_pk = float(pk_lap[core].var()) if core.any() else float(pk_lap.var())
    else:
        var_pk = float(pk_lap.var())
    pad = max(32, min(w, h) // 4)
    sy0, sy1 = min(fh - 1, y0 + max(0, (y1 - y0) // 2)), min(fh, y1 + pad)
    sx0, sx1 = max(0, x0 - pad), min(fw, x1 + pad)
    mask = np.ones((sy1 - sy0, sx1 - sx0), dtype=bool)
    mask[0 : max(0, y1 - sy0), x0 - sx0 : x1 - sx0] = False
    sur_lap = lap[sy0:sy1, sx0:sx1][mask]
    var_bg = float(sur_lap.var()) if sur_lap.size else 1.0
    ratio = var_pk / max(var_bg, 1.0)
    ok = (min_ratio <= ratio <= max_ratio) or var_bg < 10.0
    return {"invariant": "INV-04", "ok": ok, "lap_pack": round(var_pk, 2), "lap_bg": round(var_bg, 2), "ratio": round(ratio, 3)}


def check_pack_3d_grounding(
    frame_bgr: np.ndarray,
    box: Sequence[int],
    *,
    key_dir: Sequence[float] = (0.45, -0.55),
    pack_meta: Mapping[str, Any] | None = None,
    bg_ref_bgr: np.ndarray | None = None,
) -> dict[str, Any]:
    """INV-05 (#58/#81): Verify 3D pass provenance and measurable contact shadow under pack bottom edge."""
    mode = (pack_meta or {}).get("mode", "flat_2d")
    fh, fw = frame_bgr.shape[:2]
    x, y, w, h = [int(v) for v in box]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    cy0, cy1 = min(fh - 1, y + h - 2), min(fh, y + h + max(10, int(h * 0.035)))
    cx0, cx1 = max(0, x + int(w * 0.12)), min(fw, x + int(w * 0.88))
    ry0, ry1 = min(fh - 1, y + h + max(28, int(h * 0.22))), min(fh, y + h + max(48, int(h * 0.30)))
    # Sample illuminated tabletop away from shadow cone (key_dir[0] > 0 -> light on right, shadow falls left)
    rx0 = min(fw - 60, x + w + 14) if key_dir[0] > 0 else max(0, x - 64)
    rx1 = min(fw, rx0 + 50)
    contact_luma = float(gray[cy0:cy1, cx0:cx1].mean()) if cy1 > cy0 and cx1 > cx0 else 0.0
    side_luma = float(gray[y + max(0, h - 40) : cy1, rx0:rx1].mean()) if rx1 > rx0 else contact_luma
    below_luma = float(gray[ry0:ry1, cx0:cx1].mean()) if ry1 > ry0 and cx1 > cx0 else contact_luma
    ref_luma = max(side_luma, below_luma)
    direct_drop = 0.0
    if bg_ref_bgr is not None and bg_ref_bgr.shape[:2] == (fh, fw) and cy1 > cy0 and cx1 > cx0:
        bg_gray = cv2.cvtColor(bg_ref_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        direct_drop = float(bg_gray[cy0:cy1, cx0:cx1].mean()) - contact_luma
    shadow_drop = max(ref_luma - contact_luma, direct_drop)
    is_3d = mode in ("3d_cycles", "3d_perspective")
    has_shadow = (shadow_drop >= 2.5) or (ref_luma < 14.0)
    return {
        "invariant": "INV-05",
        "ok": is_3d and has_shadow,
        "mode": mode,
        "contact_luma": round(contact_luma, 2),
        "ref_table_luma": round(ref_luma, 2),
        "shadow_drop_luma": round(shadow_drop, 2),
    }


def check_bgm_o1_continuity(
    audio_path: str | Path,
    *,
    start_s: float = 0.0,
    dur: float | None = None,
    exempt_tail_s: float = 1.2,
    max_drop_db: float = 6.0,
    ffmpeg: str = "ffmpeg",
) -> dict[str, Any]:
    """INV-06 (O-1 / #49): Dual RMS continuity detector (0.1s & 0.3s windows vs prior 1.0s max, > 6dB fails)."""
    cmd = [ffmpeg, "-hide_banner", "-nostdin", "-v", "error"]
    if start_s > 0:
        cmd += ["-ss", f"{start_s:.3f}"]
    if dur is not None:
        cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-i", str(audio_path), "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"]
    pcm = subprocess.run(cmd, capture_output=True).stdout
    xs = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if xs.size < 16000:
        return {"invariant": "INV-06", "ok": False, "error": "audio shorter than 1.0s"}
    # 0.1s RMS trace
    w1, w3 = 1600, 4800
    n1 = xs.size // w1
    db1 = 20.0 * np.log10(np.sqrt(np.mean(xs[: n1 * w1].reshape(n1, w1) ** 2, axis=1) + 1e-12) + 1e-12)
    tail1 = int(round(exempt_tail_s / 0.1))
    drops_01 = []
    for k in range(10, max(10, n1 - tail1)):
        pmax = float(np.max(db1[k - 10 : k]))
        if pmax > -35.0 and (pmax - float(db1[k])) > max_drop_db:
            drops_01.append({"at_s": round(k * 0.1, 1), "drop_db": round(pmax - float(db1[k]), 2)})
    n3 = xs.size // w3
    db3 = 20.0 * np.log10(np.sqrt(np.mean(xs[: n3 * w3].reshape(n3, w3) ** 2, axis=1) + 1e-12) + 1e-12)
    tail3 = int(round(exempt_tail_s / 0.3))
    drops_03 = []
    for k in range(3, max(3, n3 - tail3)):
        pmax = float(np.max(db3[k - 3 : k]))
        if pmax > -35.0 and (pmax - float(db3[k])) > max_drop_db:
            drops_03.append({"at_s": round(k * 0.3, 1), "drop_db": round(pmax - float(db3[k]), 2)})
    ok = len(drops_01) == 0 and len(drops_03) == 0
    return {"invariant": "INV-06", "ok": ok, "drops_01s": len(drops_01), "drops_03s": len(drops_03), "samples": drops_01[:5] + drops_03[:5]}


def check_early_and_mid_product(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """INV-07 (#75/#77/#86/#07): Ensure 3D product appears in <= 3.0s hook/early beat, mid-film, and finale."""
    from .recipes import CHANNEL_PRESETS
    ch = str(manifest.get("channel", "")).strip()
    if ch in CHANNEL_PRESETS and not CHANNEL_PRESETS[ch].get("require_3d_grounding", True):
        return {"invariant": "INV-07", "ok": True, "skipped": f"non_product_channel:{ch}"}
    if ch in ("finance_doc", "history_doc", "news_collage", "science_explainer"):
        return {"invariant": "INV-07", "ok": True, "skipped": f"non_product_channel:{ch}"}
    dur_total = float(manifest.get("duration", 30.0))
    t = 0.0
    early_s, mid_s, end_s = [], [], []
    all_shots = list(manifest.get("shots", []))
    if isinstance(manifest.get("endcard"), dict):
        all_shots.append({**manifest["endcard"], "endcard": True})
    for idx, s in enumerate(all_shots):
        sd = float(s.get("dur", 0.0))
        has_prod = bool(s.get("pack") or s.get("product_in_shot") or s.get("endcard"))
        if has_prod:
            if t <= 3.0:
                early_s.append(s.get("id", idx))
            elif t < max(3.5, dur_total - 2.8):
                mid_s.append(s.get("id", idx))
            else:
                end_s.append(s.get("id", idx))
        t += sd
    return {"invariant": "INV-07", "ok": bool(early_s) and bool(mid_s) and bool(end_s),
            "early_shots": early_s, "mid_shots": mid_s, "end_shots": end_s}


def check_compliance_nfkc(
    payload: Any,
    forbidden_terms: Sequence[str],
    *,
    unknown_attrs: Sequence[str] = (),
) -> dict[str, Any]:
    """INV-11: NFKC-normalized forbidden term scan (defeats fullwidth/spacing evasion) + HOLD lock check."""
    blob = nfkc_normalize(json.dumps(payload, ensure_ascii=False))
    hits = [t for t in list(forbidden_terms) + list(unknown_attrs) if nfkc_normalize(t) and nfkc_normalize(t) in blob]
    return {"invariant": "INV-11", "ok": len(hits) == 0, "hits": hits}


def check_drama_continuity(storyboard: Mapping[str, Any]) -> dict[str, Any]:
    """INV-12 (#44/D7/#55/#79/#86): Verify OTS/two-shot presence, no cheesy slogans, no silent dead air."""
    shots = list(storyboard.get("shots", []))
    actor_shots = [s for s in shots if not str(s.get("camera_framing", "")).startswith("macro") and not str(s.get("camera_framing", "")).startswith("table") and s.get("camera_framing") != "hero_3d"]
    ots_two = [s for s in actor_shots if any(k in str(s.get("camera_framing", "")).lower() for k in ("ots", "two_shot"))]
    ots_ratio = len(ots_two) / max(1, len(actor_shots))
    solo_vo_bad = [s.get("id") for s in actor_shots if isinstance(s.get("dialogue"), dict) and s["dialogue"].get("line") and not any(k in str(s.get("camera_framing", "")).lower() for k in ("ots", "two_shot", "hands"))]
    cheesy_re = re.compile(r"買一送一|特價|免運|折扣|官網搜|直接囤|買兩袋|最低價")
    cheesy_hits = [s.get("id") for s in shots if cheesy_re.search(nfkc_normalize(json.dumps(s, ensure_ascii=False)))]
    dead_air = [s.get("id") for s in actor_shots if float(s.get("dur", 0.0)) > 3.8 and not (isinstance(s.get("dialogue"), dict) and s["dialogue"].get("line"))]
    why_buy = str(storyboard.get("why_buy", "")).strip()
    ok = ots_ratio >= 0.40 and not solo_vo_bad and not cheesy_hits and not dead_air and bool(why_buy)
    return {
        "invariant": "INV-12", "ok": ok, "ots_ratio": round(ots_ratio, 3),
        "solo_vo_bad": solo_vo_bad, "cheesy_hits": cheesy_hits, "dead_air": dead_air, "has_why_buy": bool(why_buy),
    }


_POUR_TOKENS = ("pour", "water", "espresso", "liquid", "trickl", "splash", "steep", "droplet")
_ICE_TOKENS = ("ice", "clink_ice")
_DRY_TAGS = ("dry", "bean", "powder")
_WET_TAGS = ("water", "pour", "splash", "dissolve", "steep", "liquid", "ice")
_HOT_TAGS = ("hot", "steep", "steam")


def check_audio_craft(manifest: Mapping[str, Any], storyboard: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """INV-15: Enforce silent product showcase, foley-to-action fit, synced on-camera speaker match, and zero harsh pumping."""
    audio = manifest.get("audio", {}) if isinstance(manifest.get("audio"), Mapping) else {}
    sb_shots = {str(s.get("id")): s for s in (storyboard.get("shots", []) if isinstance(storyboard, Mapping) else []) if isinstance(s, Mapping) and s.get("id") is not None}
    enforce_silent = bool(audio.get("silent_product_showcase", False) or (isinstance(storyboard, Mapping) and str(storyboard.get("mode", "")) == "drama"))

    segs: list[dict[str, Any]] = []
    t_cur = 0.0
    all_segs = list(manifest.get("shots", [])) + ([{**manifest["endcard"], "endcard": True}] if isinstance(manifest.get("endcard"), dict) else [])
    for idx, seg in enumerate(all_segs):
        sid = str(seg.get("id", f"END" if seg.get("endcard") else f"S{idx + 1:02d}"))
        sd = float(seg.get("dur", 0.0))
        sb_s = sb_shots.get(sid, {})
        framing = str(sb_s.get("camera_framing", seg.get("camera_framing", seg.get("role", "")))).lower()
        is_showcase = bool(seg.get("endcard")) or framing.startswith("macro") or framing.startswith("table") or framing == "hero_3d"
        tags = " ".join([framing, sid, str(seg.get("foley_context", "")), str(sb_s.get("foley_context", "")), str(sb_s.get("next_start_state", ""))]).lower()
        segs.append({"id": sid, "t0": t_cur, "t1": t_cur + sd, "seg": seg, "sb": sb_s, "framing": framing, "is_showcase": is_showcase, "tags": tags})
        t_cur += sd

    voices = [v for v in audio.get("voice", []) if isinstance(v, Mapping)]
    showcase_vo_violations: list[dict[str, Any]] = []
    showcase_subtitle_violations: list[str] = []
    if enforce_silent:
        for item in segs:
            if not item["is_showcase"]:
                continue
            for v in voices:
                v0, v1 = float(v.get("at", 0.0)), float(v.get("at", 0.0)) + float(v.get("dur", 0.0))
                if min(item["t1"], v1) - max(item["t0"], v0) > 0.15:
                    showcase_vo_violations.append({"shot": item["id"], "voice": v.get("path", ""), "overlap_s": round(min(item["t1"], v1) - max(item["t0"], v0), 3)})
            dl = item["sb"].get("dialogue")
            if isinstance(dl, Mapping) and str(dl.get("line", "")).strip():
                showcase_vo_violations.append({"shot": item["id"], "voice": "storyboard_dialogue"})
            texts = item["seg"].get("text") or []
            for t in (texts if isinstance(texts, list) else [texts]):
                if isinstance(t, Mapping) and t.get("kind") == "subtitle":
                    showcase_subtitle_violations.append(item["id"])

    foley_mismatches: list[dict[str, Any]] = []
    for f in audio.get("foley", []):
        if not isinstance(f, Mapping):
            continue
        f_txt = f"{f.get('action', '')} {f.get('path', '')}".lower()
        f_act = str(f.get("action", "")).lower()
        f0 = float(f.get("at", 0.0))
        f1 = f0 + max(0.05, float(f.get("dur", 0.5)))
        is_pour = any(tok in f_txt for tok in _POUR_TOKENS)
        is_ice = any(tok in f_txt for tok in _ICE_TOKENS)
        is_whoosh = "whoosh" in f_txt
        for item in segs:
            if min(item["t1"], f1) - max(item["t0"], f0) <= 0.15:
                continue
            fr, tags = item["framing"], item["tags"]
            if is_whoosh:
                foley_mismatches.append({"shot": item["id"], "foley": f_txt.strip(), "reason": "whoosh_transition_sfx"})
            if item["seg"].get("endcard") and is_pour:
                foley_mismatches.append({"shot": item["id"], "foley": f_txt.strip(), "reason": "liquid_foley_on_endcard"})
            if any(k in fr for k in ("ots", "two_shot", "dialogue")) and (is_pour or is_ice) and f_act not in ("glass_clink", "sip", "cup_clink"):
                foley_mismatches.append({"shot": item["id"], "foley": f_txt.strip(), "reason": "pour_or_ice_on_dialogue"})
            if any(k in tags for k in _DRY_TAGS) and not any(w in tags for w in _WET_TAGS) and (is_pour or is_ice):
                foley_mismatches.append({"shot": item["id"], "foley": f_txt.strip(), "reason": "liquid_or_ice_on_dry_material"})
            if any(k in tags for k in _HOT_TAGS) and "ice" not in tags and is_ice:
                foley_mismatches.append({"shot": item["id"], "foley": f_txt.strip(), "reason": "ice_foley_on_hot_steep"})

    speaker_mismatches: list[dict[str, Any]] = []
    if isinstance(storyboard, Mapping) and str(storyboard.get("dialogue_mode", "")) == "synced_on_camera":
        for sh in storyboard.get("shots", []):
            if not isinstance(sh, Mapping):
                continue
            dl = sh.get("dialogue")
            if not (isinstance(dl, Mapping) and str(dl.get("line", "")).strip()):
                continue
            sid = str(sh.get("id", ""))
            if str(sh.get("camera_framing", "")).lower() == "ots_back_vo":
                speaker_mismatches.append({"shot": sid, "reason": "closed_lip_ots_back_vo_forbidden"})
            facing = sh.get("facing_actors")
            if isinstance(facing, (list, tuple)):
                facing_set = {str(a) for a in facing}
                req_spks = [str(s) for s in (dl.get("speakers") or ([dl["speaker"]] if dl.get("speaker") else []))]
                bad_spks = [s for s in req_spks if s not in facing_set]
                if bad_spks:
                    speaker_mismatches.append({"shot": sid, "speakers": bad_spks, "facing_actors": sorted(facing_set), "reason": "speaker_not_facing_camera"})

    pumping_violations: list[str] = []
    if str(audio.get("duck_mode", "cinema")).lower() == "hard":
        pumping_violations.append("duck_mode=hard")
    if audio.get("sidechain_ratio") is not None and float(audio["sidechain_ratio"]) > 3.5:
        pumping_violations.append(f"sidechain_ratio={audio['sidechain_ratio']}>3.5")

    ok = not (showcase_vo_violations or showcase_subtitle_violations or foley_mismatches or speaker_mismatches or pumping_violations)
    return {
        "invariant": "INV-15",
        "ok": ok,
        "showcase_vo_violations": showcase_vo_violations,
        "showcase_subtitle_violations": showcase_subtitle_violations,
        "foley_mismatches": foley_mismatches,
        "speaker_mismatches": speaker_mismatches,
        "pumping_violations": pumping_violations,
    }


def check_public_repo_privacy(repo_root: str | Path, banned_patterns: Sequence[str]) -> dict[str, Any]:
    """INV-10: Assert public repository files contain zero confidential strings or private local paths."""
    root = Path(repo_root)
    hits = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or any(part in {".git", "__pycache__", ".pytest_cache"} for part in p.parts):
            continue
        if p.suffix.lower() not in {".py", ".md", ".yaml", ".yml", ".json", ".toml", ".txt"}:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for pat in banned_patterns:
            if pat and pat in txt:
                hits.append({"file": str(p.relative_to(root)), "pattern": pat})
    return {"invariant": "INV-10", "ok": len(hits) == 0, "hits": hits}


_ORIGIN_RE = re.compile(
    r"origin|產地|莊園|海域|茶園|農場|高原|法國|日本|奧地利|西班牙|台灣|智利|美國|韓國|義大利|德國|terroir|farm|estate|harvest",
    re.I,
)
_RAW_MATERIAL_RE = re.compile(
    r"ingredient|raw_material|原料|茶葉|玄米|咖啡豆|紅藻|蕎麥|石榴|天麻|猴頭菇|紫錐菊|金銀花|玉米|芝麻|核桃|莓果|奇異果|百里香|botanical|citrus|extract|grain|herb|leaf|fruit",
    re.I,
)
_CAPSULE_ONLY_RE = re.compile(r"capsule|pill|膠囊|藥丸", re.I)
_INFOMERCIAL_CLICHE_RE = re.compile(
    r"(?:別誤會|猜錯啦|直接搜尋|就買得到|快傳給我|剛剛好喔|真的假的[^。！？\n]{0,8}太香|聞到了對吧)"
)
_NON_TW_PRESET_RE = re.compile(
    r"\b(?:Cleo|Enzo|Kira|Hali|edge-tts|HsiaoChenNeural|YunJheNeural)\b",
    re.I,
)


def check_camera_stability(
    video_path: str | Path,
    *,
    max_shake_flips_per_30s: float = 15.0,
    max_p95_shift: float = 1.8,
    cut_diff_thresh: float = 18.0,
) -> dict[str, Any]:
    """INV-16: Detect abnormal high-frequency camera shake / crop jitter via non-cut phaseCorrelate sign reversals."""
    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    if not 1.0 <= fps <= 240.0:
        fps = 24.0
    prev = None
    last_vec: tuple[float, float] | None = None
    shifts: list[float] = []
    flips = 0
    nf = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        nf += 1
        g = cv2.cvtColor(cv2.resize(frame, (270, 480)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None:
            d = float(np.mean(np.abs(g - prev)))
            if d < cut_diff_thresh and float(prev.std()) >= 2.0 and float(g.std()) >= 2.0:
                (dx, dy), resp = cv2.phaseCorrelate(prev, g)
                if float(resp) >= 0.1:
                    shifts.append(math.hypot(float(dx), float(dy)))
                    if last_vec is not None and ((dx * last_vec[0] < -0.09) or (dy * last_vec[1] < -0.09)):
                        flips += 1
                    last_vec = (float(dx), float(dy))
            else:
                last_vec = None
        prev = g
    cap.release()
    if nf < 2:
        return {"invariant": "INV-16", "ok": True, "frames": nf, "shake_per_30s": 0.0, "p95_shift": 0.0}
    dur_s = max(1.0, nf / fps)
    shake_per_30s = round(flips * (30.0 / dur_s), 2)
    p95_shift = round(float(np.percentile(shifts, 95)), 3) if shifts else 0.0
    med_shift = round(float(np.median(shifts)), 3) if shifts else 0.0
    ok = shake_per_30s <= max_shake_flips_per_30s and p95_shift <= max_p95_shift
    return {
        "invariant": "INV-16",
        "ok": ok,
        "frames": nf,
        "shake_flips": flips,
        "shake_per_30s": shake_per_30s,
        "med_shift": med_shift,
        "p95_shift": p95_shift,
    }


def check_av_lip_sync(
    video_path: str | Path,
    manifest_path: str | Path,
    *,
    max_drift_ms: float = 45.0,
    min_corr: float = 0.22,
    max_lag_ms: float = 85.0,
    ffmpeg: str = "ffmpeg",
) -> dict[str, Any]:
    """INV-17: Verify boundary sync and audio-to-mouth motion correlation inside every spoken camera shot."""
    man = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    voices = [v for v in (man.get("audio", {}) or {}).get("voice", []) if isinstance(v, Mapping)]
    if not voices:
        return {"invariant": "INV-17", "ok": True, "skipped": "no_voice_entries", "shots": [], "failures": []}

    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    if not 1.0 <= fps <= 240.0:
        fps = 24.0
    rois: list[np.ndarray] = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        sm = cv2.cvtColor(cv2.resize(fr, (270, 480)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        rois.append(sm[86:250, 65:205])
    cap.release()
    if len(rois) < 12:
        return {"invariant": "INV-17", "ok": False, "reason": "insufficient_video_frames", "shots": [], "failures": [{"reason": "insufficient_video_frames"}]}

    try:
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-nostdin", "-v", "error", "-i", str(video_path), "-vn", "-ac", "1", "-ar", "24000", "-f", "s16le", "-"],
            capture_output=True,
            timeout=30,
        )
        raw = proc.stdout
    except (OSError, subprocess.SubprocessError):
        raw = b""
    aud = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0 if raw else np.zeros(0, dtype=np.float32)
    spf = max(1, round(24000.0 / fps))
    if aud.size < spf * 12:
        return {"invariant": "INV-17", "ok": False, "reason": "no_audio_track", "shots": [], "failures": [{"reason": "no_audio_track"}]}

    bounds: list[tuple[str, float, float]] = []
    t_cur = 0.0
    for idx, s in enumerate(man.get("shots", [])):
        sd = float(s.get("dur", 0.0))
        bounds.append((str(s.get("id", f"S{idx+1:02d}")), t_cur, t_cur + sd))
        t_cur += sd

    shot_reports: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    drift_tol_s = max_drift_ms / 1000.0
    for v in voices:
        v_at = float(v.get("at", 0.0))
        v_dur = float(v.get("dur", 0.0))
        v_end = v_at + v_dur
        if not bounds:
            continue
        best_sh = max(bounds, key=lambda b: min(b[2], v_end) - max(b[1], v_at))
        sid, st_s, en_s = best_sh
        ov = min(en_s, v_end) - max(st_s, v_at)
        if ov <= 0.15:
            continue
        spill = v_at < (st_s - drift_tol_s) or v_end > (en_s + drift_tol_s)
        off_bad = v.get("expected_offset_s") is not None and abs((v_at - st_s) - float(v["expected_offset_s"])) > drift_tol_s
        st_f, en_f = max(0, round(st_s * fps)), min(len(rois), round(en_s * fps), len(aud) // spf)
        if en_f - st_f < 12:
            continue
        mdiffs = [float(np.mean(np.abs(rois[i] - rois[i - 1]))) for i in range(max(st_f + 1, 1), en_f)]
        arms = [float(np.sqrt(np.mean(aud[i * spf : (i + 1) * spf] ** 2))) for i in range(st_f, en_f)]
        n = min(len(mdiffs), len(arms) - 1)
        if n < 10 or np.std(mdiffs[:n]) < 1e-5 or np.std(arms[1 : n + 1]) < 1e-5:
            corr0, best_lag, best_corr = 0.0, 0, 0.0
        else:
            corr0 = float(np.corrcoef(mdiffs[:n], arms[1 : n + 1])[0, 1])
            best_lag, best_corr = 0, corr0
            for lag in range(-8, 9):
                lo, hi = max(0, -lag), min(n, n - lag)
                if hi - lo < 8:
                    continue
                ms, a_s = mdiffs[lo:hi], arms[1 + lo + lag : 1 + hi + lag]
                if np.std(ms) < 1e-5 or np.std(a_s) < 1e-5:
                    continue
                c = float(np.corrcoef(ms, a_s)[0, 1])
                if c > best_corr:
                    best_corr, best_lag = c, lag
        lag_ms = round(best_lag * (1000.0 / fps), 1)
        rec = {
            "shot": sid,
            "corr0": round(corr0, 3),
            "best_corr": round(best_corr, 3),
            "best_lag_ms": lag_ms,
            "boundary_spill": spill or off_bad,
        }
        shot_reports.append(rec)
        if spill or off_bad or corr0 < min_corr or abs(lag_ms) > max_lag_ms:
            failures.append(rec)

    ok = len(failures) == 0
    return {"invariant": "INV-17", "ok": ok, "shots": shot_reports, "failures": failures}


def check_story_and_origin_substance(
    manifest: Mapping[str, Any],
    storyboard: Mapping[str, Any] | None = None,
    *,
    channel: str | None = None,
) -> dict[str, Any]:
    """INV-18: Reject infomercial cliches, capsule-only ads lacking origin/raw materials, non-native voices, and world-break voids."""
    sb = dict(storyboard) if isinstance(storyboard, Mapping) else {}
    man = dict(manifest) if isinstance(manifest, Mapping) else {}
    ch = str(channel or man.get("channel") or sb.get("channel") or ("workplace_drama" if (man.get("mode") == "drama" or sb.get("mode") == "drama") else "")).strip()

    blob = json.dumps({"man": man, "sb": sb}, ensure_ascii=False)
    infomercial_cliches = sorted(set(_INFOMERCIAL_CLICHE_RE.findall(blob)))

    shots = list(sb.get("shots") or man.get("shots") or [])
    missing_origin = False
    if ch in ("product_ad", "ingredient_film") or bool(man.get("require_origin_and_ingredients") or sb.get("require_origin_and_ingredients")):
        scope_parts = [
            str(man.get("origin", "")),
            str(sb.get("origin", "")),
            json.dumps(man.get("ingredients", man.get("raw_materials", "")), ensure_ascii=False),
            json.dumps(sb.get("ingredients", sb.get("raw_materials", "")), ensure_ascii=False),
        ]
        for s in shots:
            if isinstance(s, Mapping):
                scope_parts.extend(
                    str(s.get(k, ""))
                    for k in ("id", "src", "role", "camera_framing", "desc", "visual", "prompt", "tags", "origin", "raw_material", "ingredients", "motion", "prev_end_state", "next_start_state")
                )
        scope_txt = " ".join(scope_parts)
        has_origin = bool(_ORIGIN_RE.search(scope_txt))
        has_raw = bool(_RAW_MATERIAL_RE.search(scope_txt))
        capsule_only = bool(_CAPSULE_ONLY_RE.search(scope_txt)) and not (has_origin and has_raw)
        if not (has_origin and has_raw) or capsule_only:
            missing_origin = True

    loc = str(man.get("locale") or man.get("language") or sb.get("locale") or sb.get("language") or "").lower()
    has_spoken_cjk = bool(re.search(r"[\u4e00-\u9fff]", blob)) and bool(
        (man.get("audio", {}) or {}).get("voice") or any(isinstance(s, Mapping) and s.get("dialogue") for s in shots)
    )
    is_tw = ("tw" in loc or "台灣" in loc or ("zh-tw" in blob.lower()) or (has_spoken_cjk and "en" not in loc and "ja" not in loc))
    non_native_voice: list[str] = []
    if is_tw and bool((man.get("audio", {}) or {}).get("voice") or any(isinstance(s, Mapping) and s.get("dialogue") for s in shots)):
        voice_blob = json.dumps(
            {
                "v": (man.get("audio", {}) or {}).get("voice", []),
                "ve": man.get("voice_engine") or sb.get("voice_engine"),
                "ch": sb.get("characters", man.get("characters", [])),
                "dlg": [s.get("dialogue") for s in shots if isinstance(s, Mapping) and s.get("dialogue")],
            },
            ensure_ascii=False,
        )
        non_native_voice = sorted(set(_NON_TW_PRESET_RE.findall(voice_blob)))

    world_breaks: list[str] = []
    if sb.get("mode") == "drama" or man.get("mode") == "drama" or ch == "workplace_drama":
        void_run: list[str] = []
        for idx, s in enumerate(shots):
            if not isinstance(s, Mapping):
                continue
            fr = str(s.get("camera_framing") or s.get("role") or "").lower()
            tr = str(s.get("transition") or "").lower()
            src = str(s.get("src") or "").lower()
            is_void = ("macro" in fr or "hero_3d" in fr or "dark_studio" in fr or "black_void" in fr or "macro_void" in fr or "3d_hero" in src) and "match" not in tr
            if is_void and 0 < idx < len(shots) - 1:
                void_run.append(str(s.get("id", idx)))
            else:
                if len(void_run) >= 3:
                    world_breaks.append("->".join(void_run))
                void_run = []
        if len(void_run) >= 3:
            world_breaks.append("->".join(void_run))

    ok = not infomercial_cliches and not missing_origin and not non_native_voice and not world_breaks
    return {
        "invariant": "INV-18",
        "ok": ok,
        "infomercial_cliches": infomercial_cliches,
        "missing_origin_or_raw_material": missing_origin,
        "non_native_voice_presets": non_native_voice,
        "world_break_violations": world_breaks,
    }


def verify_all_invariants(
    video_path: str | Path,
    manifest_path: str | Path,
    *,
    storyboard_path: str | Path | None = None,
    bgm_path: str | Path | None = None,
    forbidden_terms: Sequence[str] = (),
    ffmpeg: str = "ffmpeg",
) -> dict[str, Any]:
    """Execute real pixel/audio/manifest invariant proofs across INV-01..INV-12 on an assembled MP4."""
    vid_p, man_p = Path(video_path), Path(manifest_path)
    man = json.loads(man_p.read_text(encoding="utf-8"))
    base = man_p.parent
    cap = cv2.VideoCapture(str(vid_p))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    n_fr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()

    # Read endcard + any locked pack shots directly from rendered pixels
    results: dict[str, Any] = {}
    pack_segs = []
    t_cur = 0.0
    all_segs = list(man.get("shots", [])) + ([{**man["endcard"], "endcard": True}] if isinstance(man.get("endcard"), dict) else [])
    for idx, s in enumerate(all_segs):
        sd = float(s.get("dur", 0.0))
        if s.get("pack"):
            pack_segs.append((s.get("id", f"seg{idx}"), s["pack"], round(t_cur * fps), round((t_cur + sd) * fps), s.get("image"), s.get("src"), float(s.get("in", 0.0))))
        t_cur += sd

    # Measure INV-01..INV-05 on every pack segment in the encoded MP4
    pack_checks = []
    for sid, pk, f_st, f_en, seg_img, seg_src, seg_in in pack_segs:
        f_en = min(n_fr, f_en)
        cap = cv2.VideoCapture(str(vid_p))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_st)
        seg_frames = []
        for _ in range(max(0, min(30, f_en - f_st))):
            ok, fr = cap.read()
            if ok:
                seg_frames.append(fr)
        cap.release()
        box = pk["box"]
        # Locate pass dir or alpha cutout
        pdir = base / pk["passes_dir"] if pk.get("passes_dir") else None
        meta = json.loads((pdir / "meta.json").read_text(encoding="utf-8")) if pdir and (pdir / "meta.json").is_file() else pk
        full_alpha = None
        if pdir and (pdir / "pack_rgba.png").is_file():
            p_rgba = _imread(pdir / "pack_rgba.png", cv2.IMREAD_UNCHANGED)
            if p_rgba is not None and p_rgba.shape[:2] == seg_frames[0].shape[:2]:
                full_alpha = p_rgba[..., 3]
        src_wh = tuple(meta.get("source_wh", (box[2], box[3])))
        if pdir and (pdir / "meta.json").is_file():
            inv01 = {"invariant": "INV-01", "ok": float(meta.get("effective_scale", 1.0)) <= 1.0 + 1e-6, "scale": meta.get("effective_scale")}
        elif pk.get("path"):
            raw_im = _imread(base / pk["path"], cv2.IMREAD_UNCHANGED)
            inv01 = check_native_scale((raw_im.shape[1], raw_im.shape[0]) if raw_im is not None else src_wh, box)
        else:
            inv01 = check_native_scale(src_wh, box)
        inv02 = check_pack_measured_shift(seg_frames, box)
        bg_ref = None
        if seg_img and seg_frames and (base / seg_img).is_file():
            raw_bg = _imread(base / seg_img, cv2.IMREAD_COLOR)
            if raw_bg is not None:
                from .post.engine import _fit
                bg_ref = _fit(raw_bg, out_w=seg_frames[0].shape[1], out_h=seg_frames[0].shape[0])
        elif seg_src and seg_frames and (base / seg_src).is_file():
            bg_cap = cv2.VideoCapture(str(base / seg_src))
            bg_fps = float(bg_cap.get(cv2.CAP_PROP_FPS) or fps)
            if seg_in > 0:
                bg_cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, round(seg_in * bg_fps)))
            ok_bg, raw_bg = bg_cap.read()
            bg_cap.release()
            if ok_bg and raw_bg is not None:
                from .post.engine import _fit
                bg_ref = _fit(raw_bg, out_w=seg_frames[0].shape[1], out_h=seg_frames[0].shape[0])
        inv03 = check_pack_ring_halo(seg_frames[:10], full_alpha, bg_ref_bgr=bg_ref) if full_alpha is not None else {"invariant": "INV-03", "ok": True, "skipped": "no full_alpha"}
        mid_f = seg_frames[len(seg_frames) // 2]
        x, y, w, h = [int(v) for v in box]
        aroi = full_alpha[y : y + h, x : x + w] if full_alpha is not None else None
        inv04 = check_pack_sharpness_ratio(mid_f, box, aroi)
        inv05 = check_pack_3d_grounding(mid_f, box, key_dir=pk.get("key_dir", meta.get("key_dir", (0.45, -0.55))), pack_meta=meta, bg_ref_bgr=bg_ref)
        pack_checks.append({"shot": sid, "INV-01": inv01, "INV-02": inv02, "INV-03": inv03, "INV-04": inv04, "INV-05": inv05})

    results["pack_segments"] = pack_checks
    results["INV-01"] = all(c["INV-01"]["ok"] for c in pack_checks)
    results["INV-02"] = all(c["INV-02"]["ok"] for c in pack_checks)
    results["INV-03"] = all(c["INV-03"]["ok"] for c in pack_checks)
    results["INV-04"] = all(c["INV-04"]["ok"] for c in pack_checks)
    results["INV-05"] = all(c["INV-05"]["ok"] for c in pack_checks)

    aud = audio_metrics(vid_p, ffmpeg)
    bgm_ref = bgm_path or (base / man["audio"]["bgm"] if man.get("audio", {}).get("bgm") else None)
    if bgm_ref and Path(bgm_ref).is_file():
        b_in = float(man.get("audio", {}).get("bgm_in", 0.0))
        b_dur = float(man.get("duration", 30.0))
        inv06_bgm = check_bgm_o1_continuity(bgm_ref, start_s=b_in, dur=b_dur, exempt_tail_s=1.2, ffmpeg=ffmpeg)
    else:
        inv06_bgm = check_bgm_o1_continuity(vid_p, ffmpeg=ffmpeg)
    lufs = aud.get("integrated_lufs")
    tp = aud.get("true_peak_dbtp")
    results["INV-06"] = bool(
        inv06_bgm["ok"] and lufs is not None and -14.6 <= lufs <= -13.4 and tp is not None and tp <= -1.0 and not aud.get("synthetic_suspect")
    )
    results["INV-06_detail"] = {"audio_metrics": aud, "bgm_o1": inv06_bgm}
    results["INV-07_detail"] = check_early_and_mid_product(man)
    results["INV-07"] = results["INV-07_detail"]["ok"]

    # Pacing & temporal integrity (INV-08)
    grays = [g.astype(np.float32) for _, g in _gray_frames(str(vid_p), (96, 170))]
    diffs = frame_diffs(grays)
    cuts = detect_cuts(diffs)
    f0 = round(float(np.mean(diffs[: min(6, len(diffs))])), 3) if diffs else 0.0
    end_n = round(float(man["endcard"]["dur"]) * fps) if isinstance(man.get("endcard"), dict) else 0
    freezes_body = freeze_runs(diffs[: max(0, len(diffs) - end_n - 2)])
    planned_bounds: list[int] = []
    tb = 0.0
    for sb_s in list(man.get("shots", [])):
        tb += float(sb_s.get("dur", 0.0))
        if tb * fps >= 2.0:
            planned_bounds.append(max(0, round(tb * fps) - 1))
    if not isinstance(man.get("endcard"), dict) and planned_bounds:
        planned_bounds = planned_bounds[:-1]
    jumps = in_shot_jumps(diffs, cuts=sorted(set(cuts) | set(planned_bounds)))
    min_cuts = 7 if float(man.get("duration", 30.0)) >= 24.0 else max(2, len(man.get("shots", [])) - 1)
    results["INV-08"] = bool(f0 >= 1.2 and len(cuts) >= min_cuts and not freezes_body and not jumps)
    results["INV-08_detail"] = {"frame0_motion": f0, "cuts_detected": len(cuts), "freezes_body": freezes_body, "jumps": jumps}

    results["INV-11_detail"] = check_compliance_nfkc(man, forbidden_terms)
    results["INV-11"] = results["INV-11_detail"]["ok"]
    sb = json.loads(Path(storyboard_path).read_text(encoding="utf-8")) if (storyboard_path and Path(storyboard_path).is_file()) else None
    if sb is not None:
        results["INV-12_detail"] = check_drama_continuity(sb)
        results["INV-12"] = results["INV-12_detail"]["ok"]
        results["INV-15_detail"] = check_audio_craft(man, sb)
        results["INV-15"] = results["INV-15_detail"]["ok"]
    elif man.get("audio", {}).get("silent_product_showcase"):
        results["INV-15_detail"] = check_audio_craft(man, None)
        results["INV-15"] = results["INV-15_detail"]["ok"]
    results["INV-16_detail"] = check_camera_stability(vid_p)
    results["INV-16"] = results["INV-16_detail"]["ok"]
    is_synced_drama = bool(
        (man.get("audio", {}) or {}).get("voice")
        and (
            man.get("dialogue_mode") == "synced_on_camera"
            or man.get("mode") == "drama"
            or (sb is not None and (sb.get("dialogue_mode") == "synced_on_camera" or sb.get("mode") == "drama"))
        )
    )
    if is_synced_drama:
        results["INV-17_detail"] = check_av_lip_sync(vid_p, man_p, ffmpeg=ffmpeg)
        results["INV-17"] = results["INV-17_detail"]["ok"]
    if sb is not None or man.get("require_origin_and_ingredients"):
        results["INV-18_detail"] = check_story_and_origin_substance(man, sb)
        results["INV-18"] = results["INV-18_detail"]["ok"]
    results["all_ok"] = (
        all(bool(results[k]) for k in ("INV-01", "INV-02", "INV-03", "INV-04", "INV-05", "INV-06", "INV-07", "INV-08", "INV-11", "INV-16") if k in results)
        and results.get("INV-12", True)
        and results.get("INV-15", True)
        and results.get("INV-17", True)
        and results.get("INV-18", True)
    )
    results["disposition"] = "HOLD"
    return results
