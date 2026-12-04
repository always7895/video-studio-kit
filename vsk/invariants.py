"""Formal invariant verifiers: INV-01..INV-21, ROI-accelerated halo/surface checks, O-1 audio & compliance (HOLD)."""
from __future__ import annotations

import json, math, re, unicodedata
from pathlib import Path
from typing import Any, Mapping, Sequence
import cv2, numpy as np
from .qa.engine import _imread, audio_metrics, freeze_runs, in_shot_jumps, probe_media_once, read_pcm_cached

AI_CLICHE_PATTERNS = ("總而言之", "綜上所述", "不僅如此", "值得注意", "雙刃劍", "不容忽視", "讓我們一起", "不可或缺",
                      "in conclusion", "moreover", "furthermore", "game-changer", "delve into", "double-edged sword", "testament to")
nfkc_normalize = lambda text: "".join(ch for ch in unicodedata.normalize("NFKC", str(text or "")) if unicodedata.category(ch) not in ("Cf", "Mn") and not ch.isspace()).lower()

def check_native_scale(src_wh: tuple[int, int], box: Sequence[int], *, min_cutout_px: int = 350) -> dict[str, Any]:
    """INV-01: Verify native pixel scale <= 1.0 and cutout resolution adequacy."""
    sw, sh, bw, bh = int(src_wh[0]), int(src_wh[1]), int(box[2]), int(box[3])
    scale = max(bw / max(1, sw), bh / max(1, sh))
    return {"invariant": "INV-01", "ok": scale <= 1.0 + 1e-6 and sw >= min_cutout_px, "scale": round(scale, 6), "source_wh": [sw, sh], "box_wh": [bw, bh]}

def _pc_steps(frames_bgr: Sequence[np.ndarray], roi: tuple[int, int, int, int], *, min_std: float = 0.0, min_resp: float = 0.0) -> tuple[list[tuple[float, float]], bool]:
    """Windowed phaseCorrelate step deltas over ROI with per-frame self-bias subtraction (handles even dims cleanly)."""
    x0, y0, x1, y1 = roi; gp = cv2.cvtColor(frames_bgr[0][y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    if float(gp.std()) < min_std: return [], True
    hann = cv2.createHanningWindow((max(2, x1 - x0), max(2, y1 - y0)), cv2.CV_32F); g0m = gp - float(gp.mean())
    (sx0, sy0), _ = cv2.phaseCorrelate(g0m, g0m, hann) if g0m.max() > g0m.min() else ((0.0, 0.0), 1.0); deltas = []
    for i, fr in enumerate(frames_bgr[1:], 1):
        g0, g1 = gp, cv2.cvtColor(fr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32); gp = g1
        if np.allclose(g0, g1, atol=1e-4): deltas.append((0.0, 0.0)); continue
        g0c, g1c = g0 - float(g0.mean()), g1 - float(g1.mean())
        (sxi, syi), _ = cv2.phaseCorrelate(g0c, g0c, hann) if (i > 1 and g0c.max() > g0c.min()) else ((sx0, sy0), 1.0)
        (dx, dy), resp = cv2.phaseCorrelate(g0c, g1c, hann)
        if float(resp) >= min_resp: deltas.append((float(dx - sxi), float(dy - syi)))
    return deltas, False

def check_pack_measured_shift(frames_bgr: Sequence[np.ndarray], box: Sequence[int], *, max_shift_px: float = 0.30) -> dict[str, Any]:
    """INV-02: Measure real pixel displacement inside pack ROI via windowed phaseCorrelate."""
    if len(frames_bgr) < 2: return {"invariant": "INV-02", "ok": True, "max_shift_px": 0.0, "shifts": []}
    x, y, w, h = [int(v) for v in box]; fh, fw = frames_bgr[0].shape[:2]
    deltas, _ = _pc_steps(frames_bgr, (max(0, x), max(0, y), min(fw, x+w), min(fh, y+h)))
    shifts = [round(math.hypot(dx, dy), 4) for dx, dy in deltas]
    return {"invariant": "INV-02", "ok": max(shifts, default=0.0) <= max_shift_px, "max_shift_px": max(shifts, default=0.0), "threshold_px": max_shift_px, "shifts": shifts[:16]}

def check_pack_surface_lock(frames_bgr: Sequence[np.ndarray], box: Sequence[int], *, max_cum_drift_px: float = 2.0, max_step_px: float = 0.65) -> dict[str, Any]:
    """INV-19: Verify supporting tabletop around pack does NOT pan/slide underneath a static 3D overlay."""
    if len(frames_bgr) < 2: return {"invariant": "INV-19", "ok": True, "cum_drift_px": 0.0, "max_step_px": 0.0}
    x, y, w, h = [int(v) for v in box]; fh, fw = frames_bgr[0].shape[:2]
    valid = [(a, b, c, d) for a, b, c, d in ((max(0,x-120),min(fh-1,y+h+8),min(fw,x+w+120),min(fh,y+h+148)), (max(0,x-148),max(0,y+h//3),max(0,x-12),min(fh,y+h+32)), (min(fw,x+w+12),max(0,y+h//3),min(fw,x+w+148),min(fh,y+h+32))) if (c-a)>=48 and (d-b)>=40]
    if not valid: return {"invariant": "INV-19", "ok": True, "skipped": "no_adjacent_table_roi", "cum_drift_px": 0.0, "max_step_px": 0.0}
    roi = max(valid, key=lambda r: (r[2]-r[0])*(r[3]-r[1])); deltas, flat = _pc_steps(frames_bgr, roi, min_std=1.5, min_resp=0.08)
    if flat: return {"invariant": "INV-19", "ok": True, "skipped": "uniform_surface", "cum_drift_px": 0.0, "max_step_px": 0.0}
    cum = round(math.hypot(sum(d[0] for d in deltas), sum(d[1] for d in deltas)), 3); mst = round(max((math.hypot(d[0], d[1]) for d in deltas), default=0.0), 3)
    return {"invariant": "INV-19", "ok": cum <= max_cum_drift_px and mst <= max_step_px, "cum_drift_px": cum, "max_step_px": mst, "surface_roi": list(roi)}

def check_pack_ring_halo(frames_bgr: Sequence[np.ndarray], pack_alpha_full: np.ndarray, *, edge_tol: int = 3, bg_ref_bgr: np.ndarray | None = None) -> dict[str, Any]:
    """INV-03 (ROI-accelerated): Detect bright/chromatic outer ring halos via MAD reference band + 3-frame IoU."""
    if not frames_bgr: return {"invariant": "INV-03", "ok": True, "places": 0, "tracks": []}
    fh_r, fw_r = frames_bgr[0].shape[:2]; af = pack_alpha_full > 0
    if not af.any(): return {"invariant": "INV-03", "ok": False, "places": 1, "error": "empty alpha"}
    ys, xs = np.where(af); rx0, ry0, rx1, ry1 = max(0, int(xs.min())-42), max(0, int(ys.min())-42), min(fw_r, int(xs.max())+43), min(fh_r, int(ys.max())+43)
    alpha = af[ry0:ry1, rx0:rx1]; a8 = alpha.astype(np.uint8); min_area = max(12, round(fh_r * fw_r / 40_000))
    lab_bg = cv2.cvtColor(bg_ref_bgr[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2LAB).astype(np.float32) if (bg_ref_bgr is not None and bg_ref_bgr.shape[:2] == (fh_r, fw_r)) else None
    ker = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    ring, band = (cv2.dilate(a8, ker(12)) > 0) & ~alpha, (cv2.dilate(a8, ker(34)) > 0) & ~(cv2.dilate(a8, ker(14)) > 0)
    dist = cv2.distanceTransform((~alpha).astype(np.uint8), cv2.DIST_L2, 3)
    vert, bcols, active, finished = np.abs(cv2.Sobel(dist, cv2.CV_32F, 1, 0, ksize=3)) >= np.abs(cv2.Sobel(dist, cv2.CV_32F, 0, 1, ksize=3)), band.sum(axis=0), [], []
    for fi, fr in enumerate(frames_bgr):
        lab = cv2.cvtColor(fr[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2LAB).astype(np.float32); ref_L = lab[:, :, 0][band]; med_L = float(np.median(ref_L)); sc_L = 1.4826 * float(np.median(np.abs(ref_L - med_L)))
        if not (valid := band & ((lab[:, :, 0] == med_L) if sc_L == 0.0 else (np.abs(lab[:, :, 0] - med_L) <= 4.0 * sc_L))).any(): continue
        judge, ref_m = (bcols > 0) & (valid.sum(axis=0) >= 0.5 * bcols), np.median(lab[valid], axis=0); dL = lab[:, :, 0] - float(ref_m[0])
        cand = (((dL > 15.0) & ((dL/sc_L if sc_L>0 else np.where(dL>0, np.inf, 0.0)) > 3.0)) | (np.hypot(lab[:,:,1]-float(ref_m[1]), lab[:,:,2]-float(ref_m[2])) > 12.0)) & ring & judge[None, :]
        if lab_bg is not None: dLr = lab[:,:,0] - lab_bg[:,:,0]; cand &= (dLr > 10.0) | ((dLr >= -2.0) & (np.hypot(lab[:,:,1]-lab_bg[:,:,1], lab[:,:,2]-lab_bg[:,:,2]) > 16.0) & (dist > 2.5))
        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
        blks = [labels == c for c in range(1, n_cc) if int(stats[c, 4]) >= min_area and max(stats[c, 2], stats[c, 3]) / max(1, min(stats[c, 2], stats[c, 3])) >= 3.0 and ((stats[c, 3] >= stats[c, 2] and vert[labels == c].mean() >= 0.5) or (stats[c, 3] < stats[c, 2] and vert[labels == c].mean() <= 0.5))]
        matched, nxt = set(), []
        for tr in active:
            best = max(((idx, int(np.count_nonzero(tr["m"] & b)) / max(1, int(np.count_nonzero(tr["m"] | b)))) for idx, b in enumerate(blks) if idx not in matched), key=lambda t: t[1], default=(-1, 0.0))
            if best[0] >= 0 and best[1] > 0.3: matched.add(best[0]); tr.update(m=blks[best[0]], len=tr["len"]+1, last=fi); nxt.append(tr)
            elif tr["len"] >= edge_tol: finished.append({"start": tr["start"], "end": tr["last"], "len": tr["len"]})
        nxt.extend({"m": b, "start": fi, "last": fi, "len": 1} for idx, b in enumerate(blks) if idx not in matched); active = nxt
    finished.extend({"start": tr["start"], "end": tr["last"], "len": tr["len"]} for tr in active if tr["len"] >= edge_tol)
    return {"invariant": "INV-03", "ok": not finished, "places": len(finished), "tracks": finished[:8]}

def check_pack_sharpness_ratio(frame_bgr: np.ndarray, box: Sequence[int], alpha_roi: np.ndarray | None = None, *, min_ratio: float = 0.35, max_ratio: float = 3.0) -> dict[str, Any]:
    """INV-04 (#57): Measure Laplacian sharpness ratio between package surface and adjacent tabletop contact zone."""
    fh, fw = frame_bgr.shape[:2]; x, y, w, h = [int(v) for v in box]; x0, y0, x1, y1 = max(0, x), max(0, y), min(fw, x + w), min(fh, y + h)
    pad = max(32, min(w, h) // 4); sy0, sy1, sx0, sx1 = min(fh-1, y0+max(0,(y1-y0)//2)), min(fh, y1+pad), max(0, x0-pad), min(fw, x1+pad)
    lap = cv2.Laplacian(cv2.cvtColor(frame_bgr[y0:sy1, sx0:sx1], cv2.COLOR_BGR2GRAY), cv2.CV_64F); pk_lap = lap[:y1-y0, x0-sx0:x1-sx0]
    core = cv2.erode((alpha_roi > 128).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0 if (alpha_roi is not None and alpha_roi.shape[:2] == pk_lap.shape) else None
    v_pk = float(pk_lap[core].var()) if (core is not None and core.any()) else float(pk_lap.var())
    mask = np.ones((sy1 - sy0, sx1 - sx0), bool); mask[:max(0, y1 - sy0), x0 - sx0 : x1 - sx0] = False
    sur = lap[sy0-y0:sy1-y0, :][mask]; v_bg = float(sur.var()) if sur.size else 1.0; ratio = v_pk / max(v_bg, 1.0)
    return {"invariant": "INV-04", "ok": (min_ratio <= ratio <= max_ratio) or v_bg < 10.0, "lap_pack": round(v_pk, 2), "lap_bg": round(v_bg, 2), "ratio": round(ratio, 3)}

def check_pack_3d_grounding(frame_bgr: np.ndarray, box: Sequence[int], *, key_dir: Sequence[float] = (0.45, -0.55), pack_meta: Mapping[str, Any] | None = None, bg_ref_bgr: np.ndarray | None = None) -> dict[str, Any]:
    """INV-05 (#58/#81): Verify 3D pass provenance and measurable contact shadow under pack bottom edge."""
    mode, (fh, fw), (x, y, w, h) = (pack_meta or {}).get("mode", "flat_2d"), frame_bgr.shape[:2], [int(v) for v in box]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32); cy0, cy1 = min(fh-1, y+h-2), min(fh, y+h+max(10, int(h*0.035)))
    cx0, cx1 = max(0, x+int(w*0.12)), min(fw, x+int(w*0.88)); ry0, ry1 = min(fh-1, y+h+max(28, int(h*0.22))), min(fh, y+h+max(48, int(h*0.30)))
    rx0 = min(fw-60, x+w+14) if key_dir[0] > 0 else max(0, x-64); rx1 = min(fw, rx0 + 50); cl = float(gray[cy0:cy1, cx0:cx1].mean()) if cy1 > cy0 and cx1 > cx0 else 0.0
    ref_l = max(float(gray[y+max(0,h-40):cy1, rx0:rx1].mean()) if rx1>rx0 else cl, float(gray[ry0:ry1, cx0:cx1].mean()) if ry1>ry0 and cx1>cx0 else cl)
    dd = (float(cv2.cvtColor(bg_ref_bgr[cy0:cy1, cx0:cx1], cv2.COLOR_BGR2GRAY).mean()) - cl) if (bg_ref_bgr is not None and bg_ref_bgr.shape[:2]==(fh,fw) and cy1>cy0 and cx1>cx0) else 0.0
    return {"invariant": "INV-05", "ok": mode in ("3d_cycles", "3d_perspective") and (max(ref_l - cl, dd) >= 2.5 or ref_l < 14.0), "mode": mode, "contact_luma": round(cl, 2), "ref_table_luma": round(ref_l, 2), "shadow_drop_luma": round(max(ref_l - cl, dd), 2)}

def check_bgm_o1_continuity(audio_path: str | Path, *, start_s: float = 0.0, dur: float | None = None, exempt_tail_s: float = 1.2, max_drop_db: float = 6.0, ffmpeg: str = "ffmpeg", _pcm16: np.ndarray | None = None) -> dict[str, Any]:
    """INV-06 (vectorized O-1): Dual RMS continuity detector (0.1s & 0.3s windows vs prior 1.0s max, > 6dB fails)."""
    xs = _pcm16[max(0, round(start_s*16000)):(None if dur is None else max(0, round(start_s*16000))+round(dur*16000))] if _pcm16 is not None else read_pcm_cached(audio_path, sr=16000, start_s=start_s, dur=dur, ffmpeg=ffmpeg)
    if xs.size < 16000: return {"invariant": "INV-06", "ok": False, "error": "audio shorter than 1.0s"}
    def _scan(w_sz, lb, tail_ex, step_s):
        if (n := xs.size // w_sz) <= lb + tail_ex: return []
        db = 20.0 * np.log10(np.sqrt(np.mean(xs[:n*w_sz].reshape(n, w_sz)**2, axis=1) + 1e-12) + 1e-12); hi = max(lb, n - tail_ex)
        pmax = np.lib.stride_tricks.sliding_window_view(db[:hi], lb)[:-1].max(axis=1)
        return [{"at_s": round((int(k)+lb)*step_s, 1), "drop_db": round(float(pmax[k]-db[lb:hi][k]), 2)} for k in np.flatnonzero((pmax > -35.0) & ((pmax - db[lb:hi]) > max_drop_db))]
    d01, d03 = _scan(1600, 10, int(round(exempt_tail_s / 0.1)), 0.1), _scan(4800, 3, int(round(exempt_tail_s / 0.3)), 0.3)
    return {"invariant": "INV-06", "ok": not d01 and not d03, "drops_01s": len(d01), "drops_03s": len(d03), "samples": d01[:5] + d03[:5]}

def check_audio_spectral_cohesion(video_path: str | Path, manifest: Mapping[str, Any] | None = None, *, base_dir: Path | None = None, soft_profile: bool = False, max_hf_ratio: float | None = None, max_jump_db: float | None = None, ffmpeg: str = "ffmpeg", _pcm48: np.ndarray | None = None) -> dict[str, Any]:
    """INV-20: Verify cohesive warm spectral balance (zero harsh >4.5kHz sizzle, sudden spikes, or clipped foley boosts)."""
    if (x := _pcm48 if _pcm48 is not None else read_pcm_cached(video_path, sr=48000, ffmpeg=ffmpeg)).size < 4800: return {"invariant": "INV-20", "ok": True, "skipped": "no_audio"}
    soft = bool(soft_profile or ((manifest or {}).get("audio", {}) or {}).get("soft_profile", False))
    lim_hf, lim_jp = float(max_hf_ratio if max_hf_ratio is not None else (0.06 if soft else 0.16)), float(max_jump_db if max_jump_db is not None else (9.0 if soft else 16.0))
    spec = np.abs(np.fft.rfft(x)) ** 2; hf_ratio = float(spec[np.fft.rfftfreq(x.size, 1.0/48000.0) >= 4500.0].sum() / (spec.sum() + 1e-12))
    n = x.size // 4800; w_db = 20.0 * np.log10(np.sqrt(np.mean(x[:n*4800].reshape(n, 4800)**2, axis=1) + 1e-12) + 1e-12) if n >= 3 else np.zeros(1)
    max_j, bad_f = (float(np.max(np.where(w_db[4:] > -32.0, np.diff(w_db)[3:], 0.0))) if w_db.size > 4 else 0.0), []
    if manifest and (foleys := (manifest.get("audio") or {}).get("foley")):
        root = base_dir or Path(".")
        for f in foleys:
            if not isinstance(f, Mapping) or not f.get("path"): continue
            fp = Path(f["path"]) if Path(f["path"]).is_absolute() else root / str(f["path"])
            if not fp.is_file() or (fx := read_pcm_cached(fp, sr=48000, ffmpeg=ffmpeg)).size < 480: continue
            gain, fpk, fs = float(f.get("gain_db", 0.0)), 20.0*math.log10(float(np.max(np.abs(fx)))+1e-12), np.abs(np.fft.rfft(fx))**2
            fhf = float(fs[np.fft.rfftfreq(fx.size, 1.0/48000.0) >= 4500.0].sum() / (fs.sum() + 1e-12))
            if fpk + gain > -1.0 or (soft and fhf > 0.12): bad_f.append({"path": fp.name, "eff_peak_db": round(fpk + gain, 1), "hf_ratio": round(fhf, 3)})
    return {"invariant": "INV-20", "ok": hf_ratio <= lim_hf and max_j <= lim_jp and not bad_f, "soft_profile": soft, "hf_ratio": round(hf_ratio, 4), "max_100ms_jump_db": round(max_j, 2), "bad_foleys": bad_f}

def check_timeline_exactness(manifest: Mapping[str, Any], *, fps: int = 24) -> dict[str, Any]:
    """INV-21: Prove manifest durations partition [0, total_frames) without gaps, drift, or beat_snap desync."""
    from .post.engine import plan_timeline
    try:
        segs, total = plan_timeline(dict(manifest), None), round(float(manifest.get("duration", 30.0)) * fps)
        return {"invariant": "INV-21", "ok": bool(segs) and segs[0]["start"] == 0 and segs[-1]["end"] == total and all(s["end"] > s["start"] for s in segs) and all(segs[i]["start"] == segs[i-1]["end"] for i in range(1, len(segs))), "segments": len(segs), "total_frames": total}
    except Exception as exc: return {"invariant": "INV-21", "ok": False, "error": str(exc)}

def check_early_and_mid_product(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """INV-07 (#75/#77/#86): Ensure 3D product appears in <= 3.0s hook/early beat, mid-film, and finale."""
    from .recipes import CHANNEL_PRESETS
    if ((ch := str(manifest.get("channel", "")).strip()) in CHANNEL_PRESETS and not CHANNEL_PRESETS[ch].get("require_3d_grounding", True)) or ch in ("finance_doc", "history_doc", "news_collage", "science_explainer"):
        return {"invariant": "INV-07", "ok": True, "skipped": f"non_product_channel:{ch}"}
    dur_t, t, early, mid, end = float(manifest.get("duration", 30.0)), 0.0, [], [], []
    for idx, s in enumerate(list(manifest.get("shots", [])) + ([{**manifest["endcard"], "endcard": True}] if isinstance(manifest.get("endcard"), dict) else [])):
        if s.get("pack") or s.get("product_in_shot") or s.get("endcard"): (early if t <= 3.0 else (mid if t < max(3.5, dur_t - 2.8) else end)).append(s.get("id", idx))
        t += float(s.get("dur", 0.0))
    return {"invariant": "INV-07", "ok": bool(early and mid and end), "early_shots": early, "mid_shots": mid, "end_shots": end}

def check_compliance_nfkc(payload: Any, forbidden_terms: Sequence[str], *, unknown_attrs: Sequence[str] = ()) -> dict[str, Any]:
    """INV-11: NFKC+Cf/Mn-stripped forbidden term scan (defeats invisible/homoglyph evasion)."""
    blob = nfkc_normalize(json.dumps(payload, ensure_ascii=False))
    hits = [t for t in list(forbidden_terms) + list(unknown_attrs) if (nt := nfkc_normalize(t)) and nt in blob]
    return {"invariant": "INV-11", "ok": not hits, "hits": hits}

def check_drama_continuity(storyboard: Mapping[str, Any]) -> dict[str, Any]:
    """INV-12 (#44/D7/#55/#79/#86): Verify OTS/two-shot presence, no cheesy slogans, no silent dead air."""
    shots = list(storyboard.get("shots", [])); actors = [s for s in shots if not str(s.get("camera_framing", "")).startswith(("macro", "table")) and s.get("camera_framing") != "hero_3d"]
    ots_r = len([s for s in actors if any(k in str(s.get("camera_framing", "")).lower() for k in ("ots", "two_shot"))]) / max(1, len(actors))
    solo = [s.get("id") for s in actors if isinstance(s.get("dialogue"), dict) and s["dialogue"].get("line") and not any(k in str(s.get("camera_framing", "")).lower() for k in ("ots", "two_shot", "hands"))]
    cheesy = [s.get("id") for s in shots if re.search(r"買一送一|特價|免運|折扣|官網搜|直接囤|買兩袋|最低價", nfkc_normalize(json.dumps(s, ensure_ascii=False)))]
    dead = [s.get("id") for s in actors if float(s.get("dur", 0.0)) > 3.8 and not (isinstance(s.get("dialogue"), dict) and s["dialogue"].get("line"))]
    wb = bool(str(storyboard.get("why_buy", "")).strip())
    return {"invariant": "INV-12", "ok": ots_r >= 0.40 and not solo and not cheesy and not dead and wb, "ots_ratio": round(ots_r, 3), "solo_vo_bad": solo, "cheesy_hits": cheesy, "dead_air": dead, "has_why_buy": wb}

def check_audio_craft(manifest: Mapping[str, Any], storyboard: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """INV-15: Enforce silent product showcase, foley-to-action fit, synced speaker match & zero harsh pumping."""
    audio = manifest.get("audio", {}) if isinstance(manifest.get("audio"), Mapping) else {}
    sb_s = {str(s.get("id")): s for s in (storyboard.get("shots", []) if isinstance(storyboard, Mapping) else []) if isinstance(s, Mapping) and s.get("id") is not None}
    silent_on = bool(audio.get("silent_product_showcase", False) or (isinstance(storyboard, Mapping) and storyboard.get("mode") == "drama"))
    segs, tc = [], 0.0
    for idx, seg in enumerate(list(manifest.get("shots", [])) + ([{**manifest["endcard"], "endcard": True}] if isinstance(manifest.get("endcard"), dict) else [])):
        sid, sd = str(seg.get("id", "END" if seg.get("endcard") else f"S{idx+1:02d}")), float(seg.get("dur", 0.0))
        sbs = sb_s.get(sid, {}); fr = str(sbs.get("camera_framing", seg.get("camera_framing", seg.get("role", "")))).lower()
        tags = " ".join([fr, sid, str(seg.get("foley_context", "")), str(sbs.get("foley_context", "")), str(sbs.get("next_start_state", ""))]).lower()
        segs.append({"id": sid, "t0": tc, "t1": tc+sd, "seg": seg, "sb": sbs, "fr": fr, "sh": bool(seg.get("endcard")) or fr.startswith(("macro","table")) or fr=="hero_3d", "tags": tags}); tc += sd
    voices, vo_viol, sub_viol, f_bad, spk_bad = [v for v in audio.get("voice", []) if isinstance(v, Mapping)], [], [], [], []
    if silent_on:
        for it in [x for x in segs if x["sh"]]:
            vo_viol.extend({"shot": it["id"], "voice": v.get("path", "")} for v in voices if min(it["t1"], float(v.get("at",0))+float(v.get("dur",0))) - max(it["t0"], float(v.get("at",0))) > 0.15)
            if isinstance(it["sb"].get("dialogue"), Mapping) and str(it["sb"]["dialogue"].get("line", "")).strip(): vo_viol.append({"shot": it["id"], "voice": "storyboard_dialogue"})
            if any(isinstance(t, Mapping) and t.get("kind") == "subtitle" for t in (it["seg"].get("text") if isinstance(it["seg"].get("text"), list) else [it["seg"].get("text")])): sub_viol.append(it["id"])
    for f in audio.get("foley", []):
        if not isinstance(f, Mapping): continue
        ft, fa, f0, f1 = f"{f.get('action', '')} {f.get('path', '')}".lower(), str(f.get("action", "")).lower(), float(f.get("at", 0.0)), float(f.get("at", 0.0)) + max(0.05, float(f.get("dur", 0.5)))
        is_p, is_i = any(t in ft for t in ("pour", "water", "espresso", "liquid", "trickl", "splash", "steep", "droplet")), any(t in ft for t in ("ice", "clink_ice"))
        for it in segs:
            if min(it["t1"], f1) - max(it["t0"], f0) <= 0.15: continue
            if "whoosh" in ft: f_bad.append({"shot": it["id"], "foley": ft.strip(), "reason": "whoosh_transition_sfx"})
            if it["seg"].get("endcard") and is_p: f_bad.append({"shot": it["id"], "foley": ft.strip(), "reason": "liquid_foley_on_endcard"})
            if any(k in it["fr"] for k in ("ots","two_shot","dialogue")) and (is_p or is_i) and fa not in ("glass_clink","sip","cup_clink"): f_bad.append({"shot": it["id"], "foley": ft.strip(), "reason": "pour_or_ice_on_dialogue"})
            if any(k in it["tags"] for k in ("dry","bean","powder")) and not any(w in it["tags"] for w in ("water","pour","splash","dissolve","steep","liquid","ice")) and (is_p or is_i): f_bad.append({"shot": it["id"], "foley": ft.strip(), "reason": "liquid_or_ice_on_dry_material"})
            if any(k in it["tags"] for k in ("hot","steep","steam")) and "ice" not in it["tags"] and is_i: f_bad.append({"shot": it["id"], "foley": ft.strip(), "reason": "ice_foley_on_hot_steep"})
    if isinstance(storyboard, Mapping) and storyboard.get("dialogue_mode") == "synced_on_camera":
        for sh in storyboard.get("shots", []):
            if not isinstance(sh, Mapping) or not (isinstance(dl := sh.get("dialogue"), Mapping) and str(dl.get("line", "")).strip()): continue
            sid = str(sh.get("id", ""))
            if str(sh.get("camera_framing", "")).lower() == "ots_back_vo": spk_bad.append({"shot": sid, "reason": "closed_lip_ots_back_vo_forbidden"})
            if isinstance(fc := sh.get("facing_actors"), (list, tuple)):
                fset = {str(a) for a in fc}; bad = [s for s in (dl.get("speakers") or ([dl["speaker"]] if dl.get("speaker") else [])) if str(s) not in fset]
                if bad: spk_bad.append({"shot": sid, "speakers": bad, "facing_actors": sorted(fset), "reason": "speaker_not_facing_camera"})
    pump = (["duck_mode=hard"] if str(audio.get("duck_mode", "cinema")).lower() == "hard" else []) + ([f"sidechain_ratio={audio['sidechain_ratio']}>3.5"] if audio.get("sidechain_ratio") is not None and float(audio["sidechain_ratio"]) > 3.5 else [])
    return {"invariant": "INV-15", "ok": not (vo_viol or sub_viol or f_bad or spk_bad or pump), "showcase_vo_violations": vo_viol, "showcase_subtitle_violations": sub_viol, "foley_mismatches": f_bad, "speaker_mismatches": spk_bad, "pumping_violations": pump}

def check_public_repo_privacy(repo_root: str | Path, banned_patterns: Sequence[str]) -> dict[str, Any]:
    """INV-10: Assert public repository files contain zero confidential strings or private local paths."""
    root, hits = Path(repo_root), []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or any(part in {".git","__pycache__",".pytest_cache"} for part in p.parts) or p.suffix.lower() not in {".py",".md",".yaml",".yml",".json",".toml",".txt"}: continue
        txt = p.read_text(encoding="utf-8", errors="ignore"); hits.extend({"file": str(p.relative_to(root)), "pattern": pat} for pat in banned_patterns if pat and pat in txt)
    return {"invariant": "INV-10", "ok": not hits, "hits": hits}

def check_camera_stability(video_path: str | Path, *, max_shake_flips_per_30s: float = 15.0, max_p95_shift: float = 1.8, cut_diff_thresh: float = 18.0, _probe: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """INV-16: Detect abnormal high-frequency camera shake / crop jitter via non-cut phaseCorrelate sign reversals."""
    pr = _probe or probe_media_once(video_path, need_ebur128=False)
    is_def = (max_shake_flips_per_30s == 15.0 and max_p95_shift == 1.8 and cut_diff_thresh == 18.0)
    if is_def and "cam_stab" in pr: return pr["cam_stab"]
    grays, fps = pr["g270"], float(pr["fps"] or 24.0); fps = 24.0 if not 1.0 <= fps <= 240.0 else fps
    if len(grays) < 2: return {"invariant": "INV-16", "ok": True, "frames": len(grays), "shake_per_30s": 0.0, "p95_shift": 0.0}
    last_v, shifts, flips = None, [], 0
    for i in range(1, len(grays)):
        p, g = grays[i - 1], grays[i]
        if float(np.mean(np.abs(g - p))) < cut_diff_thresh and float(p.std()) >= 2.0 and float(g.std()) >= 2.0:
            (dx, dy), resp = cv2.phaseCorrelate(p, g)
            if float(resp) >= 0.1:
                shifts.append(math.hypot(float(dx), float(dy)))
                if last_v is not None and ((dx * last_v[0] < -0.09) or (dy * last_v[1] < -0.09)): flips += 1
                last_v = (float(dx), float(dy))
        else: last_v = None
    sp30, p95 = round(flips * (30.0 / max(1.0, len(grays) / fps)), 2), round(float(np.percentile(shifts, 95)), 3) if shifts else 0.0
    res = {"invariant": "INV-16", "ok": sp30 <= max_shake_flips_per_30s and p95 <= max_p95_shift, "frames": len(grays), "shake_flips": flips, "shake_per_30s": sp30, "med_shift": round(float(np.median(shifts)), 3) if shifts else 0.0, "p95_shift": p95}
    if is_def and isinstance(pr, dict): pr["cam_stab"] = res
    return res

def check_av_lip_sync(video_path: str | Path, manifest_path: str | Path, *, max_drift_ms: float = 45.0, min_corr: float = 0.22, max_lag_ms: float = 85.0, ffmpeg: str = "ffmpeg", _probe: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """INV-17: Verify boundary sync and audio-to-mouth motion correlation inside every spoken camera shot."""
    man = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not (voices := [v for v in (man.get("audio", {}) or {}).get("voice", []) if isinstance(v, Mapping)]): return {"invariant": "INV-17", "ok": True, "skipped": "no_voice_entries", "shots": [], "failures": []}
    pr = _probe or probe_media_once(video_path, need_ebur128=False, ffmpeg=ffmpeg); fps = float(pr["fps"] or 24.0); fps = 24.0 if not 1.0 <= fps <= 240.0 else fps
    rois, aud, spf = [g[86:250, 65:205] for g in pr["g270"]], pr["pcm48"][::2], max(1, round(24000.0 / fps))
    if len(rois) < 12 or aud.size < spf * 12: return {"invariant": "INV-17", "ok": False, "reason": "insufficient_av", "shots": [], "failures": [{"reason": "insufficient_av"}]}
    bounds, tc = [], 0.0
    for idx, s in enumerate(man.get("shots", [])): sd = float(s.get("dur", 0.0)); bounds.append((str(s.get("id", f"S{idx+1:02d}")), tc, tc + sd)); tc += sd
    reports, fails, tol = [], [], max_drift_ms / 1000.0
    for v in voices:
        va, vd = float(v.get("at", 0.0)), float(v.get("dur", 0.0)); ve = va + vd
        if not bounds: continue
        sid, st_s, en_s = max(bounds, key=lambda b: min(b[2], ve) - max(b[1], va))
        if min(en_s, ve) - max(st_s, va) <= 0.15: continue
        spill = va < (st_s - tol) or ve > (en_s + tol) or (v.get("expected_offset_s") is not None and abs((va - st_s) - float(v["expected_offset_s"])) > tol)
        if (ef := min(len(rois), round(en_s * fps), len(aud) // spf)) - (sf := max(0, round(st_s * fps))) < 12: continue
        md = [float(np.mean(np.abs(rois[i] - rois[i-1]))) for i in range(max(sf+1, 1), ef)]; ar = [float(np.sqrt(np.mean(aud[i*spf:(i+1)*spf] ** 2))) for i in range(sf, ef)]; n = min(len(md), len(ar) - 1)
        if n < 10 or np.std(md[:n]) < 1e-5 or np.std(ar[1:n+1]) < 1e-5: c0 = bc = 0.0; bl = 0
        else:
            c0 = bc = float(np.corrcoef(md[:n], ar[1:n+1])[0, 1]); bl = 0
            for lag in range(-8, 9):
                lo, hi = max(0, -lag), min(n, n - lag)
                if hi - lo >= 8 and np.std(ms := md[lo:hi]) >= 1e-5 and np.std(as_ := ar[1+lo+lag:1+hi+lag]) >= 1e-5 and (c := float(np.corrcoef(ms, as_)[0, 1])) > bc: bc, bl = c, lag
        lms = round(bl * (1000.0 / fps), 1); rec = {"shot": sid, "corr0": round(c0, 3), "best_corr": round(bc, 3), "best_lag_ms": lms, "boundary_spill": spill}; reports.append(rec)
        if spill or c0 < min_corr or abs(lms) > max_lag_ms: fails.append(rec)
    return {"invariant": "INV-17", "ok": not fails, "shots": reports, "failures": fails}

def check_story_and_origin_substance(manifest: Mapping[str, Any], storyboard: Mapping[str, Any] | None = None, *, channel: str | None = None) -> dict[str, Any]:
    """INV-18: Reject infomercial cliches, capsule-only ads lacking origin/raw materials, non-native voices, and world-break voids."""
    sb, man = dict(storyboard or {}), dict(manifest or {})
    ch = str(channel or man.get("channel") or sb.get("channel") or ("workplace_drama" if (man.get("mode") == "drama" or sb.get("mode") == "drama") else "")).strip()
    blob = json.dumps({"man": man, "sb": sb}, ensure_ascii=False); cliches = sorted(set(re.findall(r"(?:別誤會|猜錯啦|直接搜尋|就買得到|快傳給我|剛剛好喔|真的假的[^。！？\n]{0,8}太香|聞到了對吧)", blob)))
    shots, miss_or = list(sb.get("shots") or man.get("shots") or []), False
    if ch in ("product_ad", "ingredient_film") or man.get("require_origin_and_ingredients") or sb.get("require_origin_and_ingredients"):
        pts = [str(man.get("origin","")), str(sb.get("origin","")), json.dumps(man.get("ingredients", man.get("raw_materials","")), ensure_ascii=False), json.dumps(sb.get("ingredients", sb.get("raw_materials","")), ensure_ascii=False)] + [str(s.get(k, "")) for s in shots if isinstance(s, Mapping) for k in ("id","src","role","camera_framing","desc","visual","prompt","tags","origin","raw_material","ingredients","motion","prev_end_state","next_start_state")]
        stxt = " ".join(pts); has_o = bool(re.search(r"origin|產地|莊園|海域|茶園|農場|高原|法國|日本|奧地利|西班牙|台灣|智利|美國|韓國|義大利|德國|terroir|farm|estate|harvest", stxt, re.I))
        has_r = bool(re.search(r"ingredient|raw_material|原料|茶葉|玄米|咖啡豆|紅藻|蕎麥|石榴|天麻|猴頭菇|紫錐菊|金銀花|玉米|芝麻|核桃|莓果|奇異果|百里香|botanical|citrus|extract|grain|herb|leaf|fruit", stxt, re.I))
        miss_or = not (has_o and has_r) or (bool(re.search(r"capsule|pill|膠囊|藥丸", stxt, re.I)) and not (has_o and has_r))
    has_sp, loc = bool((man.get("audio") or {}).get("voice") or any(isinstance(s, Mapping) and s.get("dialogue") for s in shots)), str(man.get("locale") or man.get("language") or sb.get("locale") or sb.get("language") or "").lower()
    is_tw = "tw" in loc or "台灣" in loc or "zh-tw" in blob.lower() or (bool(re.search(r"[\u4e00-\u9fff]", blob)) and has_sp and "en" not in loc and "ja" not in loc)
    nnv = sorted(set(re.findall(r"\b(?:Cleo|Enzo|Kira|Hali|edge-tts|HsiaoChenNeural|YunJheNeural)\b", json.dumps({"v":(man.get("audio") or {}).get("voice",[]),"ve":man.get("voice_engine") or sb.get("voice_engine"),"ch":sb.get("characters",man.get("characters",[])),"dlg":[s.get("dialogue") for s in shots if isinstance(s,Mapping) and s.get("dialogue")]}, ensure_ascii=False), re.I))) if (is_tw and has_sp) else []
    wbr, vrun = [], []
    if sb.get("mode") == "drama" or man.get("mode") == "drama" or ch == "workplace_drama":
        for idx, s in enumerate(shots):
            if not isinstance(s, Mapping): continue
            if any(k in str(s.get("camera_framing") or s.get("role") or s.get("src") or "").lower() for k in ("macro","hero_3d","dark_studio","black_void","macro_void","3d_hero")) and "match" not in str(s.get("transition") or "").lower() and 0 < idx < len(shots) - 1: vrun.append(str(s.get("id", idx)))
            else:
                if len(vrun) >= 3: wbr.append("->".join(vrun))
                vrun = []
        if len(vrun) >= 3: wbr.append("->".join(vrun))
    return {"invariant": "INV-18", "ok": not cliches and not miss_or and not nnv and not wbr, "infomercial_cliches": cliches, "missing_origin_or_raw_material": miss_or, "non_native_voice_presets": nnv, "world_break_violations": wbr}

def verify_all_invariants(video_path: str | Path, manifest_path: str | Path, *, storyboard_path: str | Path | None = None, bgm_path: str | Path | None = None, forbidden_terms: Sequence[str] = (), ffmpeg: str = "ffmpeg") -> dict[str, Any]:
    """Execute single-pass real pixel/audio/manifest proofs across INV-01..INV-21 on an assembled MP4."""
    from .post.engine import _fit, plan_timeline
    vid_p, man_p = Path(video_path), Path(manifest_path); man = json.loads(man_p.read_text(encoding="utf-8")); base = man_p.parent; inv21 = check_timeline_exactness(man)
    try: planned = plan_timeline(man, None)
    except Exception: planned = []
    pack_segs = [(s.get("id", f"seg{idx}"), s["pack"], int(s["start"]), int(s["end"]), s.get("image"), s.get("src"), float(s.get("in", 0.0))) for idx, s in enumerate(planned) if s.get("pack")]
    if not pack_segs:
        tc = 0.0
        for idx, s in enumerate(list(man.get("shots", [])) + ([{**man["endcard"], "endcard": True}] if isinstance(man.get("endcard"), dict) else [])):
            if s.get("pack"): pack_segs.append((s.get("id", f"seg{idx}"), s["pack"], round(tc*24), round((tc+float(s.get("dur",0)))*24), s.get("image"), s.get("src"), float(s.get("in", 0.0))))
            tc += float(s.get("dur", 0.0))
    seg_reqs = [(a, min(a + 66, b)) for _, _, a, b, *_ in pack_segs]; pr = probe_media_once(vid_p, seg_ranges=seg_reqs, need_ebur128=True, ffmpeg=ffmpeg); fps = float(pr["fps"] or 24.0)
    ik = (str(man_p.resolve()), man_p.stat().st_mtime_ns, str(storyboard_path or ""), str(bgm_path or ""), tuple(forbidden_terms), ffmpeg)
    if (cached := pr.get("inv_cache", {}).get(ik)) is not None: return cached
    pack_checks = []
    for (sid, pk, f_st, f_en, seg_img, seg_src, seg_in), rkey in zip(pack_segs, seg_reqs):
        raw_seg = pr["segs"].get(rkey, []); body = raw_seg[min(6, max(0, len(raw_seg) - 10)):] if f_st > 0 else raw_seg; seg_frames = body[:30]; box = pk["box"]
        pdir = base / pk["passes_dir"] if pk.get("passes_dir") else None; meta = json.loads((pdir / "meta.json").read_text(encoding="utf-8")) if pdir and (pdir / "meta.json").is_file() else pk
        full_alpha = _imread(pdir / "pack_rgba.png", cv2.IMREAD_UNCHANGED)[..., 3] if (pdir and (pdir / "pack_rgba.png").is_file() and seg_frames) else None
        if full_alpha is not None and full_alpha.shape[:2] != seg_frames[0].shape[:2]: full_alpha = None
        inv01 = {"invariant": "INV-01", "ok": float(meta.get("effective_scale", 1.0)) <= 1.0 + 1e-6, "scale": meta.get("effective_scale")} if pdir and (pdir / "meta.json").is_file() else check_native_scale(((_imread(base/pk["path"], -1)).shape[1::-1]) if pk.get("path") else tuple(meta.get("source_wh", (box[2], box[3]))), box)
        bg_ref = _fit(_imread(base / seg_img, cv2.IMREAD_COLOR), out_w=seg_frames[0].shape[1], out_h=seg_frames[0].shape[0]) if (seg_img and seg_frames and (base / seg_img).is_file()) else None
        if bg_ref is None and seg_src and seg_frames and (base / seg_src).is_file():
            bc = cv2.VideoCapture(str(base / seg_src)); bc.set(cv2.CAP_PROP_POS_FRAMES, max(0, round(seg_in * (bc.get(cv2.CAP_PROP_FPS) or fps)))) if seg_in > 0 else None; ok_bg, rb = bc.read(); bc.release()
            if ok_bg and rb is not None: bg_ref = _fit(rb, out_w=seg_frames[0].shape[1], out_h=seg_frames[0].shape[0])
        mid_f = seg_frames[len(seg_frames)//2]; x, y, w, h = [int(v) for v in box]
        pack_checks.append({"shot": sid, "INV-01": inv01, "INV-02": check_pack_measured_shift(seg_frames, box),
                            "INV-03": check_pack_ring_halo(seg_frames[:10], full_alpha, bg_ref_bgr=bg_ref) if full_alpha is not None else {"invariant": "INV-03", "ok": True, "skipped": "no full_alpha"},
                            "INV-04": check_pack_sharpness_ratio(mid_f, box, full_alpha[y:y+h, x:x+w] if full_alpha is not None else None),
                            "INV-05": check_pack_3d_grounding(mid_f, box, key_dir=pk.get("key_dir", meta.get("key_dir", (0.45, -0.55))), pack_meta=meta, bg_ref_bgr=bg_ref),
                            "INV-19": check_pack_surface_lock(body, box)})
    results: dict[str, Any] = {"pack_segments": pack_checks, **{k: all(c[k]["ok"] for c in pack_checks) for k in ("INV-01","INV-02","INV-03","INV-04","INV-05","INV-19")}}
    aud = audio_metrics(vid_p, ffmpeg); bgm_ref = bgm_path or (base / man["audio"]["bgm"] if man.get("audio", {}).get("bgm") else None)
    inv06_b = check_bgm_o1_continuity(bgm_ref, start_s=float(man.get("audio",{}).get("bgm_in",0.0)), dur=float(man.get("duration",30.0)), exempt_tail_s=1.2, ffmpeg=ffmpeg) if (bgm_ref and Path(bgm_ref).is_file()) else check_bgm_o1_continuity(vid_p, ffmpeg=ffmpeg, _pcm16=pr["pcm48"][::3])
    lufs, tp = aud.get("integrated_lufs"), aud.get("true_peak_dbtp"); diffs, cuts = pr["diffs96"], pr["cuts96"]; f0 = round(float(np.mean(diffs[:min(6, len(diffs))])), 3) if diffs else 0.0
    end_n = round(float(man["endcard"]["dur"]) * fps) if isinstance(man.get("endcard"), dict) else 0; freezes, tb, pbounds = freeze_runs(diffs[:max(0, len(diffs) - end_n - 2)]), 0.0, []
    for sb_s in list(man.get("shots", [])):
        tb += float(sb_s.get("dur", 0.0))
        if tb * fps >= 2.0: pbounds.append(max(0, round(tb * fps) - 1))
    if not isinstance(man.get("endcard"), dict) and pbounds: pbounds = pbounds[:-1]
    jumps = in_shot_jumps(diffs, cuts=sorted(set(cuts) | set(pbounds)))
    results.update({"INV-06": bool(inv06_b["ok"] and lufs is not None and -14.6 <= lufs <= -13.4 and tp is not None and tp <= -1.0 and not aud.get("synthetic_suspect")), "INV-06_detail": {"audio_metrics": aud, "bgm_o1": inv06_b},
                    "INV-07_detail": (d7 := check_early_and_mid_product(man)), "INV-07": d7["ok"], "INV-08": bool(f0 >= 1.2 and len(cuts) >= (7 if float(man.get("duration", 30.0)) >= 24.0 else max(2, len(man.get("shots", [])) - 1)) and not freezes and not jumps),
                    "INV-08_detail": {"frame0_motion": f0, "cuts_detected": len(cuts), "freezes_body": freezes, "jumps": jumps}, "INV-11_detail": (d11 := check_compliance_nfkc(man, forbidden_terms)), "INV-11": d11["ok"], "INV-16_detail": (d16 := check_camera_stability(vid_p, _probe=pr)), "INV-16": d16["ok"]})
    sb = json.loads(Path(storyboard_path).read_text(encoding="utf-8")) if (storyboard_path and Path(storyboard_path).is_file()) else None
    is_drama = sb is not None and (sb.get("mode") == "drama" or man.get("mode") == "drama" or str(sb.get("channel") or man.get("channel") or "") == "workplace_drama" or any(isinstance(s, Mapping) and s.get("dialogue") for s in sb.get("shots", [])))
    if is_drama: results["INV-12_detail"] = check_drama_continuity(sb); results["INV-12"] = results["INV-12_detail"]["ok"]
    if sb is not None or man.get("audio", {}).get("silent_product_showcase"): results["INV-15_detail"] = check_audio_craft(man, sb); results["INV-15"] = results["INV-15_detail"]["ok"]
    if (man.get("audio") or {}).get("voice") and (man.get("dialogue_mode") == "synced_on_camera" or is_drama): results["INV-17_detail"] = check_av_lip_sync(vid_p, man_p, ffmpeg=ffmpeg, _probe=pr); results["INV-17"] = results["INV-17_detail"]["ok"]
    if sb is not None or man.get("require_origin_and_ingredients"): results["INV-18_detail"] = check_story_and_origin_substance(man, sb); results["INV-18"] = results["INV-18_detail"]["ok"]
    inv20 = check_audio_spectral_cohesion(vid_p, man, base_dir=base, ffmpeg=ffmpeg, _pcm48=pr["pcm48"]); results.update({"INV-20_detail": inv20, "INV-20": inv20["ok"], "INV-21_detail": inv21, "INV-21": inv21["ok"], "disposition": "HOLD"})
    results["all_ok"] = all(bool(results.get(k, True)) for k in ("INV-01","INV-02","INV-03","INV-04","INV-05","INV-06","INV-07","INV-08","INV-11","INV-12","INV-15","INV-16","INV-17","INV-18","INV-19","INV-20","INV-21"))
    if isinstance(pr, dict): pr.setdefault("inv_cache", {})[ik] = results
    return results
