"""Four-gate engineering & QA suite (Plan/Anti-Slop, WhiteModel 3D Probe, Image Pre-Check, Video Critique)."""
from __future__ import annotations

import json, math, re
from pathlib import Path
from typing import Any, Mapping, Sequence
import cv2, numpy as np

from .invariants import AI_CLICHE_PATTERNS, check_compliance_nfkc, check_drama_continuity, verify_all_invariants
from .qa.engine import _imread, video_alt_ratio

def check_anti_ai_slop(payload: Any) -> dict[str, Any]:
    """INV-14: Detect AI-slop fingerprints (cliche clusters and uniform cadence)."""
    txt = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False); low = txt.lower()
    cliches = [p for p in AI_CLICHE_PATTERNS if p in low]
    sents = [s.strip() for s in re.split(r"[。！？!?.\n]+", txt) if len(s.strip()) >= 10]
    cv_len = float(np.std(lens) / max(1.0, np.mean(lens))) if len(sents) >= 6 and (lens := np.array([len(s) for s in sents], dtype=np.float32)).size else 1.0
    unif = len(sents) >= 6 and cv_len < 0.14
    return {"invariant": "INV-14", "ok": len(cliches) < 2 and not unif, "cliche_hits": cliches, "sentence_count": len(sents), "length_cv": round(cv_len, 4), "uniform_cadence": unif}

_v3 = lambda v, d: np.array([float(v[0]), float(v[1]), float(v[2])] if v is not None and len(v) >= 3 else d, dtype=np.float64)

def _proj(pt: np.ndarray, pos: np.ndarray, tgt: np.ndarray, lens: float, aspect: float) -> tuple[float, float, float, bool]:
    fwd = tgt - pos; dist = float(np.linalg.norm(fwd))
    if dist < 1e-6: return (0.0, 0.0, 0.0, True)
    fwd /= dist; rt = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    rt = rt / nr if (nr := float(np.linalg.norm(rt))) >= 1e-5 else np.array([1.0, 0.0, 0.0])
    up, rel = np.cross(rt, fwd), pt - pos; zc = float(np.dot(rel, fwd))
    if zc <= 0.05: return (0.0, 0.0, zc, True)
    hx = 18.0 / max(8.0, lens); hy = hx / max(0.25, aspect)
    return (float(np.dot(rel, rt) / (zc * hx)), float(np.dot(rel, up) / (zc * hy)), zc, False)

def probe_whitemodel(scene: Mapping[str, Any]) -> dict[str, Any]:
    """INV-13: Pre-render 3D camera + subject geometric probe (eliminates out-of-frame, overlap & dead-time)."""
    dur, fps = float(scene.get("duration", 30.0)), int(scene.get("fps", 24))
    w_s, h_s = [int(v) for v in scene.get("size", [1080, 1920])[:2]]; aspect = w_s / max(1, h_s); shots = list(scene.get("shots", []))
    errors, warnings = ([] if abs(dur * fps - round(dur * fps)) <= 1e-3 else [f"Non-integer frame count: duration={dur}s * fps={fps}"]), []
    if not shots: return {"invariant": "INV-13", "ok": False, "errors": errors + ["No shots in whitemodel scene"], "warnings": warnings, "measured_prompts": []}
    t_acc = sum(float(s.get("dur", 0.0)) for s in shots)
    errors.extend(f"Shot {sh.get('id', i)} has non-positive dur={sh.get('dur')}" for i, sh in enumerate(shots) if float(sh.get("dur", 0.0)) <= 0)
    if abs(t_acc - dur) > 0.15: warnings.append(f"Shot sum {t_acc:.3f}s differs from declared duration {dur:.3f}s")
    subs = list(scene.get("subjects", [])); hero = next((s for s in subs if s.get("role", "hero") == "hero"), subs[0] if subs else None)
    co_acts = [s for s in subs if hero is not None and s.get("id") != hero.get("id")]
    out_f = ov_f = low_f = tc_f = tot = 0; mp, tc = [], 0.0
    for idx, sh in enumerate(shots):
        sd, rig, lens = float(sh.get("dur", 1.0)), str(sh.get("rig", sh.get("camera_framing", "static"))), float(sh.get("lens_mm", 35.0))
        p0, p1 = _v3(sh.get("camera_pos_start", sh.get("camera_pos")), (0.0, -1.8, 1.35)), _v3(sh.get("camera_pos_end", sh.get("camera_pos")), tuple(_v3(sh.get("camera_pos_start", sh.get("camera_pos")), (0.0, -1.8, 1.35))))
        t0, t1 = _v3(sh.get("camera_target_start", sh.get("camera_target")), (0.0, 0.0, 1.2)), _v3(sh.get("camera_target_end", sh.get("camera_target")), tuple(_v3(sh.get("camera_target_start", sh.get("camera_target")), (0.0, 0.0, 1.2))))
        ns, min_d, max_d, cm, hm = max(2, int(round(sd * 4))), float("inf"), 0.0, float(np.linalg.norm(p1 - p0)), 0.0
        for st in range(ns):
            u = st / max(1, ns - 1); gu = min(1.0, max(0.0, (tc + u * sd) / max(0.1, dur))); cp, ct = p0 + (p1 - p0) * u, t0 + (t1 - t0) * u
            if cp[2] < 0.15 and "macro" not in rig and "table" not in rig: low_f += 1
            tot += 1
            if hero is not None and "macro" not in rig:
                hs, he = _v3(hero.get("pos_start", hero.get("pos")), (0,0,0)), _v3(hero.get("pos_end", hero.get("pos")), tuple(_v3(hero.get("pos_start", hero.get("pos")), (0,0,0))))
                hm = float(np.linalg.norm(he - hs)); hc = hs + (he - hs) * gu + np.array([0.0, 0.0, float(hero.get("height", 1.65)) * 0.55])
                hx, hy, dh, hb = _proj(hc, cp, ct, lens, aspect); min_d, max_d = min(min_d, dh), max(max_d, dh)
                if dh < 0.45 and "pov" not in rig and "macro" not in rig: tc_f += 1
                if (hb or abs(hx) > 1.0 or abs(hy) > 1.0) and rig not in ("pov", "pan", "table_lock", "hero_3d", "motion_chart"): out_f += 1
                if not hb:
                    for co in co_acts:
                        cs, ce = _v3(co.get("pos_start", co.get("pos")), (0.6,0,0)), _v3(co.get("pos_end", co.get("pos")), tuple(_v3(co.get("pos_start", co.get("pos")), (0.6,0,0))))
                        cc = cs + (ce - cs) * gu + np.array([0.0, 0.0, float(co.get("height", 1.65)) * 0.55])
                        cxp, _, dc, cb = _proj(cc, cp, ct, lens, aspect)
                        if not cb and abs(cxp) <= 1.0 and abs(cxp - hx) * (aspect if aspect > 1.0 else 1.0) < ((float(co.get("height", 1.65)) * 0.26) / max(0.05, dc * (18.0 / max(8.0, lens)) / max(0.25, aspect))) * 0.90:
                            ov_f += 1
        if sd >= 4.2 and cm / sd < 0.12 and hm / sd < 0.12 and rig not in ("table_lock", "motion_chart", "archival_quote"): warnings.append(f"Shot {sh.get('id', idx)} ({sd}s) near-static dead-time")
        mp.append({"id": sh.get("id", f"S{idx+1:02d}"), "lens_mm": lens, "dist_range_m": [round(min_d, 2) if math.isfinite(min_d) else 0.0, round(max_d, 2)], "cam_move_m": round(cm, 2)}); tc += sd
    if tot > 0:
        if out_f / tot > 0.05: errors.append(f"Hero out-of-frame ratio {out_f}/{tot} exceeds 5%")
        if ov_f / tot > 0.08: errors.append(f"2-actor projected screen overlap detected in {ov_f}/{tot} samples")
        if low_f > 0: warnings.append(f"Camera Z < 0.15m in {low_f} samples")
        if tc_f > 0: errors.append(f"Camera closer than 0.45m to subject in {tc_f} samples")
    return {"invariant": "INV-13", "ok": not errors, "errors": errors, "warnings": warnings, "overlap_samples": ov_f, "out_of_frame_samples": out_f, "measured_prompts": mp, "disposition": "HOLD"}
def gate_plan(brief: Mapping[str, Any], *, forbidden_terms: Sequence[str] = ()) -> dict[str, Any]:
    """Gate 0: Validate script, hook speed, compliance (INV-11), anti-AI-slop (INV-14), and channel rules."""
    ch, errors, comp, slop = str(brief.get("channel", "product_ad")), [], check_compliance_nfkc(brief, forbidden_terms), check_anti_ai_slop(brief)
    if not comp["ok"]: errors.append(f"INV-11 compliance failed: {comp['hits']}")
    if not slop["ok"]: errors.append(f"INV-14 anti-AI-slop failed: cliches={slop['cliche_hits']} uniform={slop['uniform_cadence']}")
    if not str(brief.get("hook", "")).strip(): errors.append("Missing opening hook")
    if not str(brief.get("why_buy", brief.get("core_thesis", ""))).strip(): errors.append("Missing why_buy / core_thesis statement")
    if ch == "workplace_drama" and not (dc := check_drama_continuity({"why_buy": brief.get("why_buy", ""), "shots": brief.get("shots", [])}))["ok"]: errors.append(f"INV-12 drama continuity failed: {dc}")
    elif ch == "finance_doc":
        blob = json.dumps(brief, ensure_ascii=False).lower(); errors.extend(f"Finance channel forbids investment advice: {b}" for b in ("buy this stock", "guaranteed return", "all in", "建議買進", "保證獲利", "必漲") if b in blob)
        if not brief.get("sources"): errors.append("Finance channel requires cited sources")
    elif ch == "history_doc" and not brief.get("sources"): errors.append("History channel requires primary/secondary sources")
    return {"gate": "Gate0_Plan", "ok": not errors, "errors": errors, "warnings": [], "INV-11": comp, "INV-14": slop, "disposition": "HOLD"}
gate_whitemodel = lambda scene: {"gate": "Gate1_WhiteModel", **probe_whitemodel(scene)}
def gate_image(image_path: str | Path, *, min_wh: tuple[int, int] = (720, 720), expected_aspect: float | None = None, min_lap: float = 18.0, face_backend: Any = None, ref_embeddings: Sequence[np.ndarray] = (), min_cos: float = 0.58, reserved_box: Sequence[int] | None = None, max_box_std: float = 42.0) -> dict[str, Any]:
    """Gate 2: Validate still image quality, framing, optional ArcFace ID & clear tabletop landing zone."""
    if (img := _imread(p := Path(image_path), cv2.IMREAD_COLOR)) is None: return {"gate": "Gate2_Image", "ok": False, "errors": [f"Cannot decode image: {p}"], "disposition": "HOLD"}
    h, w = img.shape[:2]; gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); lap, ml, errors = float(cv2.Laplacian(gray, cv2.CV_64F).var()), float(gray.mean()), []
    if w < min_wh[0] or h < min_wh[1]: errors.append(f"Resolution {w}x{h} below min {min_wh}")
    if expected_aspect is not None and abs((w / max(1, h)) - expected_aspect) > 0.08: errors.append(f"Aspect {w/max(1,h):.3f} mismatches expected {expected_aspect:.3f}")
    if lap < min_lap: errors.append(f"Blurry image lap={lap:.2f} < {min_lap}")
    if ml < 12.0 or ml > 246.0: errors.append(f"Extreme exposure mean_luma={ml:.1f}")
    bstd = None
    if reserved_box is not None:
        rx, ry, rw, rh = [int(v) for v in reserved_box]; roi = img[max(0, ry):min(h, ry+rh), max(0, rx):min(w, rx+rw)]
        if roi.size == 0: errors.append("Empty reserved tabletop ROI")
        elif (bstd := round(float(roi.std()), 2)) > max_box_std: errors.append(f"Reserved tabletop ROI obstructed/noisy std={bstd} > {max_box_std}")
    arcs = []
    if face_backend is not None and ref_embeddings:
        embs = face_backend.embeddings(img)
        for remb in ref_embeddings:
            best = max((float(np.dot(e, remb) / (np.linalg.norm(e) * np.linalg.norm(remb) + 1e-12)) for e in embs), default=0.0); arcs.append(round(best, 4))
            if best < min_cos: errors.append(f"ArcFace similarity {best:.4f} < {min_cos}")
    return {"gate": "Gate2_Image", "ok": not errors, "wh": [w, h], "lap_var": round(lap, 2), "mean_luma": round(ml, 2), "reserved_box_std": bstd, "arcface_scores": arcs, "errors": errors, "disposition": "HOLD"}
def gate_video(video_path: str | Path, manifest_path: str | Path | None = None, *, storyboard_path: str | Path | None = None, forbidden_terms: Sequence[str] = (), ffmpeg: str = "ffmpeg") -> dict[str, Any]:
    """Gate 3: Verify encoded clip or full assembly across INV-01..21."""
    vid = Path(video_path); frames, alt = video_alt_ratio(vid); critique, inv_rep = [], None
    if frames < 12 or alt < 0.30: critique.append(f"Low motion / insufficient frames (frames={frames}, alt_ratio={alt:.3f})")
    if manifest_path and Path(manifest_path).is_file():
        inv_rep = verify_all_invariants(vid, manifest_path, storyboard_path=storyboard_path, forbidden_terms=forbidden_terms, ffmpeg=ffmpeg)
        for k in ("INV-01","INV-02","INV-03","INV-04","INV-05","INV-06","INV-07","INV-08","INV-11","INV-12","INV-15","INV-16","INV-17","INV-18","INV-19","INV-20","INV-21"):
            if k in inv_rep and not inv_rep[k]: critique.append(f"Fix invariant {k}: detail={inv_rep.get(k + '_detail') or inv_rep.get('pack_segments')}")
    return {"gate": "Gate3_Video", "ok": not critique and (inv_rep is None or bool(inv_rep.get("all_ok"))), "frames": frames, "alt_ratio": round(alt, 4), "invariants": inv_rep, "critique": critique, "disposition": "HOLD"}
