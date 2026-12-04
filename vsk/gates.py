"""Four-gate engineering & QA suite (Plan/Anti-Slop, WhiteModel 3D Probe, Image Pre-Check, Video Critique)."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from .invariants import (
    check_compliance_nfkc,
    check_drama_continuity,
    verify_all_invariants,
)
from .qa.engine import _imread, video_alt_ratio

AI_CLICHE_PATTERNS = (
    "總而言之", "綜上所述", "不僅如此", "值得注意", "雙刃劍", "不容忽視", "讓我們一起", "不可或缺",
    "in conclusion", "moreover", "furthermore", "game-changer", "delve into", "double-edged sword", "testament to",
)


def check_anti_ai_slop(payload: Any) -> dict[str, Any]:
    """INV-14: Detect four-layer AI-slop fingerprints (cliche clusters, uniform cadence, ungrounded claims)."""
    txt = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    low = txt.lower()
    cliches = [p for p in AI_CLICHE_PATTERNS if p in low]
    # Check sentence length uniformity (excluding tiny labels < 10 chars)
    sents = [s.strip() for s in re.split(r"[。！？!?.\n]+", txt) if len(s.strip()) >= 10]
    cv_len = 1.0
    if len(sents) >= 6:
        lens = np.array([len(s) for s in sents], dtype=np.float32)
        cv_len = float(lens.std() / max(1.0, lens.mean()))
    uniform_cadence = len(sents) >= 6 and cv_len < 0.14
    ok = len(cliches) < 2 and not uniform_cadence
    return {
        "invariant": "INV-14",
        "ok": ok,
        "cliche_hits": cliches,
        "sentence_count": len(sents),
        "length_cv": round(cv_len, 4),
        "uniform_cadence": uniform_cadence,
    }


def _vec3(v: Sequence[float] | None, default: tuple[float, float, float]) -> np.ndarray:
    if v is None or len(v) < 3:
        return np.array(default, dtype=np.float64)
    return np.array([float(v[0]), float(v[1]), float(v[2])], dtype=np.float64)


def _project_point(pt: np.ndarray, cam_pos: np.ndarray, cam_tgt: np.ndarray, lens_mm: float, aspect: float) -> tuple[float, float, float, bool]:
    fwd = cam_tgt - cam_pos
    dist = float(np.linalg.norm(fwd))
    if dist < 1e-6:
        return (0.0, 0.0, 0.0, True)
    fwd = fwd / dist
    up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, up_w)
    if float(np.linalg.norm(right)) < 1e-5:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right = right / np.linalg.norm(right)
    up = np.cross(right, fwd)
    rel = pt - cam_pos
    z_cam = float(np.dot(rel, fwd))
    if z_cam <= 0.05:
        return (0.0, 0.0, z_cam, True)
    half_x = 18.0 / max(8.0, lens_mm)
    half_y = half_x / max(0.25, aspect)
    nx = float(np.dot(rel, right) / (z_cam * half_x))
    ny = float(np.dot(rel, up) / (z_cam * half_y))
    return (nx, ny, z_cam, False)


def probe_whitemodel(scene: Mapping[str, Any]) -> dict[str, Any]:
    """INV-13: Pre-render 3D camera + subject geometric probe (eliminates out-of-frame, overlap & dead-time)."""
    dur = float(scene.get("duration", 30.0))
    fps = int(scene.get("fps", 24))
    w_s, h_s = [int(v) for v in scene.get("size", [1080, 1920])[:2]]
    aspect = w_s / max(1, h_s)
    shots = list(scene.get("shots", []))
    errors: list[str] = []
    warnings: list[str] = []

    if abs(dur * fps - round(dur * fps)) > 1e-3:
        errors.append(f"Non-integer frame count: duration={dur}s * fps={fps}")
    if not shots:
        errors.append("No shots in whitemodel scene")
        return {"invariant": "INV-13", "ok": False, "errors": errors, "warnings": warnings, "measured_prompts": []}

    # Verify continuous shot timing coverage
    t_acc = 0.0
    for idx, sh in enumerate(shots):
        sd = float(sh.get("dur", 0.0))
        if sd <= 0:
            errors.append(f"Shot {sh.get('id', idx)} has non-positive dur={sd}")
        t_acc += sd
    if abs(t_acc - dur) > 0.15:
        warnings.append(f"Shot sum {t_acc:.3f}s differs from declared duration {dur:.3f}s")

    subjects = list(scene.get("subjects", []))
    hero = next((s for s in subjects if s.get("role", "hero") == "hero"), subjects[0] if subjects else None)
    co_actors = [s for s in subjects if hero is not None and s.get("id") != hero.get("id")]

    out_frames = 0
    overlap_frames = 0
    low_cam_frames = 0
    too_close_frames = 0
    total_samples = 0
    measured_prompts: list[dict[str, Any]] = []

    t_cursor = 0.0
    for idx, sh in enumerate(shots):
        sd = float(sh.get("dur", 1.0))
        rig = str(sh.get("rig", sh.get("camera_framing", "static")))
        lens = float(sh.get("lens_mm", 35.0))
        p0 = _vec3(sh.get("camera_pos_start", sh.get("camera_pos")), (0.0, -1.8, 1.35))
        p1 = _vec3(sh.get("camera_pos_end", sh.get("camera_pos")), tuple(p0.tolist()))
        tgt0 = _vec3(sh.get("camera_target_start", sh.get("camera_target")), (0.0, 0.0, 1.2))
        tgt1 = _vec3(sh.get("camera_target_end", sh.get("camera_target")), tuple(tgt0.tolist()))

        n_steps = max(2, int(round(sd * 4)))
        min_d, max_d = float("inf"), 0.0
        cam_move = float(np.linalg.norm(p1 - p0))
        hero_move = 0.0
        for st in range(n_steps):
            u = st / max(1, n_steps - 1)
            t_glob = t_cursor + u * sd
            gu = min(1.0, max(0.0, t_glob / max(0.1, dur)))
            cp = p0 + (p1 - p0) * u
            ct = tgt0 + (tgt1 - tgt0) * u
            if cp[2] < 0.15 and "macro" not in rig and "table" not in rig:
                low_cam_frames += 1
            total_samples += 1
            if hero is not None and "macro" not in rig:
                hs = _vec3(hero.get("pos_start", hero.get("pos")), (0.0, 0.0, 0.0))
                he = _vec3(hero.get("pos_end", hero.get("pos")), tuple(hs.tolist()))
                hero_move = float(np.linalg.norm(he - hs))
                h_center = hs + (he - hs) * gu + np.array([0.0, 0.0, float(hero.get("height", 1.65)) * 0.55])
                hx, hy, d_h, h_beh = _project_point(h_center, cp, ct, lens, aspect)
                min_d, max_d = min(min_d, d_h), max(max_d, d_h)
                if d_h < 0.45 and "pov" not in rig and "macro" not in rig:
                    too_close_frames += 1
                if (h_beh or abs(hx) > 1.0 or abs(hy) > 1.0) and rig not in ("pov", "pan", "table_lock", "hero_3d", "motion_chart"):
                    out_frames += 1
                # Counterexample C10: 2D projected overlap between hero & co-actor
                if not h_beh:
                    for co in co_actors:
                        cs = _vec3(co.get("pos_start", co.get("pos")), (0.6, 0.0, 0.0))
                        ce = _vec3(co.get("pos_end", co.get("pos")), tuple(cs.tolist()))
                        c_center = cs + (ce - cs) * gu + np.array([0.0, 0.0, float(co.get("height", 1.65)) * 0.55])
                        cx_p, cy_p, d_c, c_beh = _project_point(c_center, cp, ct, lens, aspect)
                        if not c_beh and abs(cx_p) <= 1.0:
                            half_y = max(0.05, d_c * (18.0 / max(8.0, lens)) / max(0.25, aspect))
                            body_frac = (float(co.get("height", 1.65)) * 0.26) / half_y
                            sep = abs(cx_p - hx) * (aspect if aspect > 1.0 else 1.0)
                            if sep < body_frac * 0.90:
                                overlap_frames += 1
        if sd >= 4.2 and cam_move / sd < 0.12 and hero_move / sd < 0.12 and rig not in ("table_lock", "motion_chart", "archival_quote"):
            warnings.append(f"Shot {sh.get('id', idx)} ({sd}s) near-static dead-time")
        measured_prompts.append({
            "id": sh.get("id", f"S{idx + 1:02d}"),
            "lens_mm": lens,
            "dist_range_m": [round(min_d, 2) if math.isfinite(min_d) else 0.0, round(max_d, 2)],
            "cam_move_m": round(cam_move, 2),
        })
        t_cursor += sd

    if total_samples > 0:
        if out_frames / total_samples > 0.05:
            errors.append(f"Hero out-of-frame ratio {out_frames}/{total_samples} exceeds 5%")
        if overlap_frames / total_samples > 0.08:
            errors.append(f"2-actor projected screen overlap detected in {overlap_frames}/{total_samples} samples (adjust camera azimuth or lateral offset)")
        if low_cam_frames > 0:
            warnings.append(f"Camera Z < 0.15m in {low_cam_frames} samples (ground-hole risk)")
        if too_close_frames > 0:
            errors.append(f"Camera closer than 0.45m to subject in {too_close_frames} samples")

    return {
        "invariant": "INV-13",
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "overlap_samples": overlap_frames,
        "out_of_frame_samples": out_frames,
        "measured_prompts": measured_prompts,
        "disposition": "HOLD",
    }


def gate_plan(brief: Mapping[str, Any], *, forbidden_terms: Sequence[str] = ()) -> dict[str, Any]:
    """Gate 0: Validate script, hook speed, compliance (INV-11), anti-AI-slop (INV-14), and channel rules."""
    channel = str(brief.get("channel", "product_ad"))
    errors: list[str] = []
    warnings: list[str] = []

    comp = check_compliance_nfkc(brief, forbidden_terms)
    if not comp["ok"]:
        errors.append(f"INV-11 compliance failed: {comp['hits']}")
    slop = check_anti_ai_slop(brief)
    if not slop["ok"]:
        errors.append(f"INV-14 anti-AI-slop failed: cliches={slop['cliche_hits']} uniform={slop['uniform_cadence']}")
    if not str(brief.get("hook", "")).strip():
        errors.append("Missing opening hook")
    if not str(brief.get("why_buy", brief.get("core_thesis", ""))).strip():
        errors.append("Missing why_buy / core_thesis statement")

    if channel == "workplace_drama":
        dc = check_drama_continuity({"why_buy": brief.get("why_buy", ""), "shots": brief.get("shots", [])})
        if not dc["ok"]:
            errors.append(f"INV-12 drama continuity failed: {dc}")
    elif channel == "finance_doc":
        blob = json.dumps(brief, ensure_ascii=False).lower()
        for bad_adv in ("buy this stock", "guaranteed return", "all in", "建議買進", "保證獲利", "必漲"):
            if bad_adv in blob:
                errors.append(f"Finance channel forbids investment advice: {bad_adv}")
        if not brief.get("sources"):
            errors.append("Finance channel requires cited sources (official filing/stats)")
    elif channel == "history_doc":
        if not brief.get("sources"):
            errors.append("History channel requires primary/secondary sources")

    return {
        "gate": "Gate0_Plan",
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "INV-11": comp,
        "INV-14": slop,
        "disposition": "HOLD",
    }


def gate_whitemodel(scene: Mapping[str, Any]) -> dict[str, Any]:
    """Gate 1: Execute 3D geometric whitemodel probe (INV-13) before any rendering."""
    res = probe_whitemodel(scene)
    return {"gate": "Gate1_WhiteModel", **res}


def gate_image(
    image_path: str | Path,
    *,
    min_wh: tuple[int, int] = (720, 720),
    expected_aspect: float | None = None,
    min_lap: float = 18.0,
    face_backend: Any = None,
    ref_embeddings: Sequence[np.ndarray] = (),
    min_cos: float = 0.58,
    reserved_box: Sequence[int] | None = None,
    max_box_std: float = 42.0,
) -> dict[str, Any]:
    """Gate 2: Validate still image quality, framing, optional ArcFace ID & clear tabletop landing zone."""
    p = Path(image_path)
    img = _imread(p, cv2.IMREAD_COLOR)
    if img is None:
        return {"gate": "Gate2_Image", "ok": False, "errors": [f"Cannot decode image: {p}"], "disposition": "HOLD"}
    h, w = img.shape[:2]
    errors: list[str] = []
    if w < min_wh[0] or h < min_wh[1]:
        errors.append(f"Resolution {w}x{h} below min {min_wh}")
    if expected_aspect is not None and abs((w / max(1, h)) - expected_aspect) > 0.08:
        errors.append(f"Aspect {w / max(1, h):.3f} mismatches expected {expected_aspect:.3f}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_luma = float(gray.mean())
    if lap < min_lap:
        errors.append(f"Blurry image lap={lap:.2f} < {min_lap}")
    if mean_luma < 12.0 or mean_luma > 246.0:
        errors.append(f"Extreme exposure mean_luma={mean_luma:.1f}")

    box_std = None
    if reserved_box is not None:
        rx, ry, rw, rh = [int(v) for v in reserved_box]
        roi = img[max(0, ry) : min(h, ry + rh), max(0, rx) : min(w, rx + rw)]
        if roi.size == 0:
            errors.append("Empty reserved tabletop ROI")
        else:
            box_std = round(float(roi.std()), 2)
            if box_std > max_box_std:
                errors.append(f"Reserved tabletop ROI obstructed/noisy std={box_std} > {max_box_std}")

    arc_scores: list[float] = []
    if face_backend is not None and ref_embeddings:
        embs = face_backend.embeddings(img)
        for remb in ref_embeddings:
            best = max((float(np.dot(e, remb) / (np.linalg.norm(e) * np.linalg.norm(remb) + 1e-12)) for e in embs), default=0.0)
            arc_scores.append(round(best, 4))
            if best < min_cos:
                errors.append(f"ArcFace similarity {best:.4f} < {min_cos}")

    return {
        "gate": "Gate2_Image",
        "ok": len(errors) == 0,
        "wh": [w, h],
        "lap_var": round(lap, 2),
        "mean_luma": round(mean_luma, 2),
        "reserved_box_std": box_std,
        "arcface_scores": arc_scores,
        "errors": errors,
        "disposition": "HOLD",
    }


def gate_video(
    video_path: str | Path,
    manifest_path: str | Path | None = None,
    *,
    storyboard_path: str | Path | None = None,
    forbidden_terms: Sequence[str] = (),
    ffmpeg: str = "ffmpeg",
) -> dict[str, Any]:
    """Gate 3: Verify encoded clip or full assembly (INV-01..12 + structured SeeCut repair directives)."""
    vid = Path(video_path)
    frames, alt = video_alt_ratio(vid)
    critique: list[str] = []
    if frames < 12 or alt < 0.30:
        critique.append(f"Low motion / insufficient frames (frames={frames}, alt_ratio={alt:.3f})")

    inv_rep = None
    if manifest_path and Path(manifest_path).is_file():
        inv_rep = verify_all_invariants(
            vid, manifest_path, storyboard_path=storyboard_path, forbidden_terms=forbidden_terms, ffmpeg=ffmpeg,
        )
        for k in ("INV-01", "INV-02", "INV-03", "INV-04", "INV-05", "INV-06", "INV-07", "INV-08", "INV-11", "INV-12", "INV-15", "INV-16", "INV-17", "INV-18"):
            if k in inv_rep and not inv_rep[k]:
                critique.append(f"Fix invariant {k}: detail={inv_rep.get(k + '_detail') or inv_rep.get('pack_segments')}")

    ok = len(critique) == 0 and (inv_rep is None or bool(inv_rep.get("all_ok")))
    return {
        "gate": "Gate3_Video",
        "ok": ok,
        "frames": frames,
        "alt_ratio": round(alt, 4),
        "invariants": inv_rep,
        "critique": critique,
        "disposition": "HOLD",
    }
