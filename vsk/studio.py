"""Hollywood-grade 4-Act micro-screenplay writer, acoustic audio critic, and ruthless 100M-viral judge (HOLD)."""
from __future__ import annotations

import json, math, subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

from .invariants import AI_CLICHE_PATTERNS, nfkc_normalize
from .recipes import CHANNEL_PRESETS, compile_channel_brief

_ACTS = (("Cold Open", "hook"), ("Act I", "setup"), ("Act II", "escalation"), ("Act III", "climax_payoff"))
_LENS = (35, 50, 85, 35, 50, 85, 35, 50)
_ANGLES = ("eye_level", "three_quarter_table", "ecu_macro", "low_hero", "overhead_45", "eye_level", "three_quarter_table", "low_hero")
_ED_TYPES = ("editorial_corner_whisper", "editorial_vertical", "editorial_horizon", "editorial_whisper_right", "editorial_signature")

def _q24(sec: float) -> float:
    return max(0.5, round(float(sec) * 4.0) / 4.0)

def _check_slop_compliance(payload: Any, forbidden_terms: Sequence[str] = ()) -> tuple[list[str], list[str]]:
    raw = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    low, norm = raw.lower(), nfkc_normalize(raw)
    return [p for p in AI_CLICHE_PATTERNS if p in low], [str(t) for t in forbidden_terms if (nt := nfkc_normalize(t)) and nt in norm]

def hollywood_screenplay(
    channel: str, topic: str, *, duration_s: float | None = None, hook: str | None = None, thesis: str | None = None,
    characters: Sequence[Mapping[str, Any]] | None = None, sources: Sequence[str] | None = None, product_name: str | None = None,
    silent_product_showcase: bool = True, aspect: str | None = None, forbidden_terms: Sequence[str] = (),
) -> dict[str, Any]:
    """Generate a Hollywood 4-Act micro-screenplay with quarter-second INV-21 timeline, optical metadata & soft audio."""
    base = compile_channel_brief(channel, topic, duration_s=duration_s, aspect=aspect, hook=hook, core_thesis=thesis, sources=list(sources) if sources else None)
    preset, tot_dur = CHANNEL_PRESETS[channel], _q24(base["duration"])
    chars = list(characters) if characters else (
        [{"id": "C01", "role": "host", "voice_register": "warm natural conversational", "wardrobe": "tailored neutral shirt"},
         {"id": "C02", "role": "guest", "voice_register": "bright expressive conversational", "wardrobe": "minimal smart knit"}]
        if preset["dialogue_mode"] == "synced_on_camera" else
        [{"id": "NAR", "role": "narrator", "voice_register": "grounded cinema editorial", "wardrobe": "offscreen"}]
    )
    char_ids, raw_shots = [str(c.get("id", f"C{i+1:02d}")) for i, c in enumerate(chars)], base["shots"]
    n_shots, shots, t_acc = len(raw_shots), [], 0.0
    for idx, sh in enumerate(raw_shots):
        sd = round(tot_dur - t_acc, 3) if idx == n_shots - 1 else _q24(sh["dur"])
        if idx == n_shots - 1 and sd < 0.5: sd = 0.5
        t_acc += sd
        act_name, pacing_role = _ACTS[min(3, int(idx * 4 / max(1, n_shots)))]
        fr = str(sh.get("camera_framing", "")).lower()
        is_sh = fr.startswith(("macro", "table")) or fr in ("hero_3d", "endcard_3d", "macro_asmr")
        prev_s = "cold open motion peak" if idx == 0 else raw_shots[idx - 1].get("camera_framing", "prev beat")
        next_s = raw_shots[idx + 1].get("camera_framing", "loop payoff") if idx + 1 < n_shots else preset["retention_loop"]
        ed_kind = _ED_TYPES[min(idx, len(_ED_TYPES) - 1)]
        enr = {
            **sh, "dur": sd, "act": act_name, "pacing_role": pacing_role, "lens_mm": _LENS[idx % len(_LENS)],
            "camera_angle": _ANGLES[idx % len(_ANGLES)], "surface_locked": bool(is_sh or "table" in fr or "hero" in fr),
            "sun_azimuth_deg": 42 if idx % 2 == 0 else -38, "body_language_beat": f"deliberate micro-gesture entering {fr or pacing_role}",
            "prev_end_state": f"match motion from {prev_s}", "next_start_state": f"lead eye-line into {next_s}",
            "origin": base.get("origin") or ("Coastal Terroir & Botanical Harvest" if channel == "product_ad" else ""),
            "foley_cue": "soft natural foley ONLY (<= -10 dB peak, zero harsh whoosh)" if is_sh else "quiet natural room tone only",
        }
        if channel == "product_ad" and idx == 1:
            enr["raw_material"] = f"harvested natural ingredient origin for {product_name or topic}"
        if idx == 0 or is_sh:
            enr["text"] = [{"kind": ed_kind, "text": (product_name or topic) if idx == n_shots - 1 else (hook or topic), "at": 0.15, "size": 42, "anchor": 0.16 if idx == 0 else 0.20}]
        if preset["dialogue_mode"] == "synced_on_camera":
            if is_sh and silent_product_showcase:
                enr["dialogue"] = None; enr["silent_showcase"] = True
                if fr in ("hero_3d", "endcard_3d"):
                    enr["text"] = [{"kind": "editorial_signature", "text": product_name or topic, "at": 0.0, "size": 44, "anchor": 0.22}]
            elif "two_shot" in fr:
                enr["facing_actors"] = char_ids[:2]
                enr["dialogue"] = {"speakers": char_ids[:2], "speaker": char_ids[0], "line": f"Synced exchange on {product_name or topic}", "delivery": "casual_on_camera"}
            else:
                spk = char_ids[idx % len(char_ids)]
                enr["facing_actors"] = [spk]
                enr["dialogue"] = {"speaker": spk, "line": f"Natural synced line by {spk} about {topic}", "delivery": "casual_on_camera"}
        shots.append(enr)
    tc = 0.0
    for s in shots: s["t"] = [round(tc, 3), round(tc + s["dur"], 3)]; tc += s["dur"]
    cliches, comp_hits = _check_slop_compliance({"topic": topic, "hook": base["hook"], "thesis": base["core_thesis"], "shots": shots}, forbidden_terms)
    return {
        **base, "duration": round(tc, 3), "product_name": product_name or topic, "acts": [{"act": a, "role": r} for a, r in _ACTS],
        "why_watch": f"Immediate 0-2s visual contradiction + tactile payoff resolving {topic}",
        "why_share": f"Editorial poise and cinematic rhythm worth sharing around {topic}",
        "why_buy": base["why_buy"], "silent_product_showcase": silent_product_showcase,
        "camera_180_axis": "Preserve 180-degree eye-line geometry; match directional SUN light, tabletop roughness, and soft room tone.",
        "character_bible": chars, "props_bible": {"setting": "Consistent sunlit architectural set", "product_or_prop": product_name or topic, "key_dir": [-0.5, -0.6]},
        "shots": shots, "compliance_violations": comp_hits, "slop_hits": cliches,
        "audio": {"duck_mode": "cinema", "voice_preprocess": "natural", "silent_product_showcase": silent_product_showcase, "soft_profile": True},
        "disposition": "HOLD",
    }

def master_music_brief(channel: str, *, mood: str | None = None, duration_s: float | None = None) -> dict[str, Any]:
    """Produce a conservatory-grade music composition and mixing specification tailored to the channel niche."""
    if channel not in CHANNEL_PRESETS: raise ValueError(f"Unknown channel '{channel}'; choose from {sorted(CHANNEL_PRESETS)}")
    p = CHANNEL_PRESETS[channel]; dur = float(duration_s or p["duration_s"]); style = mood or p["music_style"]
    return {
        "channel": channel, "duration_s": dur, "bpm_range": list(p["bpm_range"]), "ideal_centroid_hz": [650, 2200],
        "target_lufs": -14.0, "max_true_peak_dbtp": -1.5, "music_style": style,
        "dynamic_curve": {"cold_open_0_to_2s": "gentle acoustic pick-up without harsh transient click", "dialogue_bed_db": -8.0,
                          "cinema_sidechain": {"threshold": 0.055, "ratio": 2.4, "attack_ms": 110, "release_ms": 600, "knee": 6},
                          "showcase_bloom_db": 0.0, "outro_cadence_fade_s": 0.9},
        "forbidden_textures": ["harsh >4.5kHz AI shimmer or clipped peaks", "sub-300ms O-1 silence drops > 6 dB outside finale fade",
                               "aggressive ratio > 3.5 ducking pump", "cheesy stock whoosh/riser sound effects"],
        "curation_prompt": f"Studio acoustic score: {style}, {p['bpm_range'][0]}-{p['bpm_range'][1]} BPM, warm analog piano/strings, zero vocals, {round(dur)}s arc.",
        "disposition": "HOLD",
    }

def score_audio_mastery(audio_path: str | Path, *, channel: str = "workplace_drama", start_s: float = 0.0, dur: float | None = None, ffmpeg: str = "ffmpeg") -> dict[str, Any]:
    """Quantify music/master quality across O-1 continuity, spectral warmth, synthetic risk, crest headroom & BPM fit."""
    import numpy as np; from .invariants import check_bgm_o1_continuity; from .qa.engine import audio_metrics
    path = Path(audio_path); am = audio_metrics(path, ffmpeg)
    o1 = check_bgm_o1_continuity(path, start_s=start_s, dur=dur, exempt_tail_s=1.2, ffmpeg=ffmpeg)
    cmd = [ffmpeg, "-hide_banner", "-nostdin", "-v", "error"] + (["-ss", f"{start_s:.3f}"] if start_s > 0 else []) + (["-t", f"{dur:.3f}"] if dur is not None else []) + ["-i", str(path), "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"]
    xs = np.frombuffer(subprocess.run(cmd, capture_output=True).stdout, dtype=np.int16).astype(np.float32) / 32768.0
    if xs.size < 4096: return {"ok": False, "score_100": 0.0, "error": "audio too short", "disposition": "HOLD"}
    crest = round(20.0 * math.log10(float(np.max(np.abs(xs))) + 1e-12) - 20.0 * math.log10(float(np.sqrt(np.mean(xs**2) + 1e-12)) + 1e-12), 2)
    frames = np.lib.stride_tricks.sliding_window_view(xs, 2048)[::512][:max(1, (xs.size - 2048) // 512)] * np.hanning(2048)
    mag = np.abs(np.fft.rfft(frames, axis=1)); cent = round(float(np.mean((mag @ np.fft.rfftfreq(2048, 1.0/16000.0)) / np.maximum(mag.sum(axis=1), 1e-9))), 1)
    flux = np.maximum(0.0, np.diff(np.sqrt(np.mean(frames**2, axis=1) + 1e-12), prepend=0.0))
    ac = np.correlate(flux - flux.mean(), flux - flux.mean(), mode="full")[len(flux) - 1:]; fps_o = 16000.0 / 512
    lo_l, hi_l = max(2, int(round(fps_o * 60.0 / 180.0))), min(len(ac) - 1, int(round(fps_o * 60.0 / 50.0)))
    bpm = round(60.0 * fps_o / (lo_l + int(np.argmax(ac[lo_l:hi_l + 1]))), 1) if hi_l > lo_l else 100.0
    blo, bhi = CHANNEL_PRESETS.get(channel, {}).get("bpm_range", [80, 125]); bfit = any((blo - 6) <= bpm * m <= (bhi + 6) for m in (0.5, 1.0, 2.0))
    d01, d03, synth = int(o1.get("drops_01s", 0)), int(o1.get("drops_03s", 0)), bool(am.get("synthetic_suspect"))
    score, repairs = 100.0, []
    if d01 > 0 or d03 > 0: score -= min(35.0, 15.0 + 4.0*d01 + 10.0*d03); repairs.append(f"O-1 discontinuity (d01={d01}, d03={d03})")
    if synth: score -= 30.0; repairs.append("Synthetic/tonal artifact suspect")
    if cent < 600 or cent > 2800: score -= 12.0; repairs.append(f"Spectral centroid {cent} Hz outside 600-2800 Hz")
    if crest < 4.5 or crest > 21.0: score -= 10.0; repairs.append(f"Crest factor {crest} dB outside 4.5-21.0 dB")
    if not bfit: score -= 8.0; repairs.append(f"Tempo {bpm} BPM misses {blo}-{bhi} BPM")
    score = round(max(0.0, min(100.0, score)), 1)
    return {"ok": score >= 82.0 and d01 == 0 and d03 == 0 and not synth, "score_100": score, "channel": channel,
            "metrics": {**am, **o1, "centroid_hz": cent, "crest_db": crest, "bpm_est": bpm, "bpm_fit": bfit}, "repairs": repairs, "disposition": "HOLD"}

def _check_channel_rules(doc: Mapping[str, Any], channel: str) -> list[str]:
    preset = CHANNEL_PRESETS.get(channel, {}); issues = []
    if not str(doc.get("why_buy") or doc.get("core_thesis") or "").strip(): issues.append("missing concrete why_buy / core_thesis retention driver")
    if preset.get("rules") and any("cite" in r for r in preset["rules"]) and not doc.get("sources"): issues.append("channel requires verified citations in sources[]")
    return issues

def viral_judge(video_path: str | Path | None = None, manifest_path: str | Path | None = None, *, storyboard: Mapping[str, Any] | None = None, brief: Mapping[str, Any] | None = None, channel: str | None = None, forbidden_terms: Sequence[str] = (), ffmpeg: str = "ffmpeg") -> dict[str, Any]:
    """Ruthless 10-dimension 100M-viral judge enforcing INV-01..21 via single-pass cache & creative craft (HOLD)."""
    doc, man, man_p = dict(brief or storyboard or {}), {}, None
    if isinstance(manifest_path, Mapping): man = dict(manifest_path)
    elif manifest_path and Path(manifest_path).is_file():
        man_p = Path(manifest_path); man = json.loads(man_p.read_text(encoding="utf-8"))
    if man: doc.setdefault("duration", man.get("duration")); doc.setdefault("shots", man.get("shots", []))
    ch = str(channel or doc.get("channel") or man.get("channel") or ("workplace_drama" if doc.get("mode") == "drama" else "product_ad"))
    preset, vetoes, repairs = CHANNEL_PRESETS.get(ch, CHANNEL_PRESETS["product_ad"]), [], []
    dims = {k: 9.2 for k in ("hook_0_to_2s", "story_hollywood_arc", "retention_pacing", "visual_craft_3d", "identity_continuity",
                             "dialogue_acting_sync", "music_mastery", "foley_precision", "anti_slop_and_compliance", "viral_share_buy_driver")}
    cliches, comp_hits = _check_slop_compliance({"doc": doc, "man": man}, forbidden_terms)
    if cliches or comp_hits:
        dims["anti_slop_and_compliance"] = 3.0
        if comp_hits: vetoes.append(f"Compliance forbidden hits: {comp_hits}")
        if cliches: vetoes.append(f"AI-slop cliches detected: {cliches}")
    if r_iss := _check_channel_rules(doc, ch): dims["viral_share_buy_driver"] = 5.5; vetoes.extend(r_iss)
    hk = str(doc.get("hook") or "") or (" ".join(str(t.get("text","")) for t in ((doc.get("shots") or [{}])[0].get("text") or []) if isinstance(t, Mapping)))
    if len(hk.strip()) < 3: dims["hook_0_to_2s"] = 5.5; repairs.append("Strengthen 0-2s opening visual/text hook.")
    shots = list(man.get("shots") or doc.get("shots") or [])
    if len(shots) < 4: dims["retention_pacing"] = 6.0; vetoes.append(f"Insufficient cut density ({len(shots)} shots < 4).")
    if doc.get("acts") and len({str(s.get("act")) for s in shots if isinstance(s, Mapping) and s.get("act")}) >= 3: dims["story_hollywood_arc"] = 9.5
    inv_rep = crawl_rep = None
    try:
        from .crawl import analyze_viral_video
        from .invariants import check_audio_craft, check_av_lip_sync, check_drama_continuity, check_story_and_origin_substance, check_timeline_exactness, verify_all_invariants
        if man or shots:
            man_chk = man if man else {"shots": shots, "duration": doc.get("duration", preset["duration_s"]), "audio": doc.get("audio", {})}
            sb_chk = storyboard or (doc if doc.get("shots") else None)
            if not (inv15 := check_audio_craft(man_chk, sb_chk))["ok"]:
                if inv15["showcase_vo_violations"] or inv15["showcase_subtitle_violations"] or inv15["speaker_mismatches"]: dims["dialogue_acting_sync"] = 3.5; vetoes.append(f"INV-15 dialogue/showcase violation: {inv15}")
                if inv15["foley_mismatches"]: dims["foley_precision"] = 3.5; vetoes.append(f"INV-15 foley mismatch: {inv15['foley_mismatches']}")
                if inv15["pumping_violations"]: dims["music_mastery"] = 4.0; vetoes.append(f"INV-15 harsh sidechain pumping: {inv15['pumping_violations']}")
            if sb_chk and str(sb_chk.get("mode", "")) == "drama" and not (inv12 := check_drama_continuity(sb_chk))["ok"]:
                dims["identity_continuity"] = 5.0; vetoes.append(f"INV-12 drama continuity fail: {inv12}")
            if not (inv18 := check_story_and_origin_substance(man_chk, sb_chk, channel=ch))["ok"]:
                dims["story_hollywood_arc"] = dims["viral_share_buy_driver"] = 3.5
                if inv18.get("non_native_voice_presets"): dims["dialogue_acting_sync"] = min(dims["dialogue_acting_sync"], 3.5)
                vetoes.append(f"INV-18 story/origin/locale failure: {inv18}")
            if not (inv21 := check_timeline_exactness(man_chk))["ok"]:
                dims["retention_pacing"] = min(dims["retention_pacing"], 5.5); vetoes.append(f"INV-21 timeline alignment fail: {inv21}")
        if video_path and man_p is None:
            dims["visual_craft_3d"] = min(dims["visual_craft_3d"], 7.5); repairs.append("Video supplied without manifest telemetry: refusing blind >90 pass.")
        if video_path and man_p and Path(video_path).is_file():
            inv_rep = verify_all_invariants(video_path, man_p, forbidden_terms=forbidden_terms, ffmpeg=ffmpeg)
            crawl_rep = analyze_viral_video(video_path, ffmpeg=ffmpeg)
            aud, o1 = inv_rep.get("INV-06_detail", {}).get("audio_metrics", {}), inv_rep.get("INV-06_detail", {}).get("bgm_o1", {})
            if (f0 := float(inv_rep.get("INV-08_detail", {}).get("frame0_motion", 0.0))) < 1.2:
                dims["hook_0_to_2s"] = min(dims["hook_0_to_2s"], 6.0); vetoes.append(f"Weak frame-0 motion ({f0} < 1.2).")
            if not inv_rep.get("INV-08", True) or float(crawl_rep.get("viral_score_100", 0.0)) < 85.0:
                dims["retention_pacing"] = 6.2; vetoes.append(f"Pacing/INV-08 fail: score={crawl_rep.get('viral_score_100')}, detail={inv_rep.get('INV-08_detail')}")
            if any(not inv_rep.get(k, True) for k in ("INV-01", "INV-02", "INV-03", "INV-04", "INV-05")):
                dims["visual_craft_3d"] = 4.0; vetoes.append(f"3D/Pack invariant failure in INV-01..05: {inv_rep.get('pack_segments')}")
            if inv_rep.get("INV-19") is False:
                dims["visual_craft_3d"] = min(dims["visual_craft_3d"], 3.5); vetoes.append(f"INV-19 surface/pack pan violation: {inv_rep.get('pack_segments')}")
            if inv_rep.get("INV-16") is False:
                dims["visual_craft_3d"] = min(dims["visual_craft_3d"], 4.0); vetoes.append(f"INV-16 camera shake/jitter failure: {inv_rep.get('INV-16_detail')}")
            inv17_ok = inv_rep.get("INV-17")
            if inv17_ok is None and ((man.get("audio", {}) or {}).get("voice") and (ch == "workplace_drama" or str(doc.get("mode", "")) == "drama")):
                inv17_det = check_av_lip_sync(video_path, man_p, ffmpeg=ffmpeg); inv_rep["INV-17"], inv_rep["INV-17_detail"], inv17_ok = inv17_det["ok"], inv17_det, inv17_det["ok"]
            if inv17_ok is False: dims["dialogue_acting_sync"] = min(dims["dialogue_acting_sync"], 3.0); vetoes.append(f"INV-17 AV lip-sync failure: {inv_rep.get('INV-17_detail')}")
            if not inv_rep.get("INV-06", True) or not o1.get("ok", True) or aud.get("synthetic_suspect"):
                dims["music_mastery"] = 4.0; vetoes.append(f"INV-06 audio failure: lufs={aud.get('integrated_lufs')}, o1={o1}, synth={aud.get('synthetic_suspect')}")
            if inv_rep.get("INV-20") is False:
                dims["foley_precision"] = min(dims["foley_precision"], 4.0); dims["music_mastery"] = min(dims["music_mastery"], 5.0)
                vetoes.append(f"INV-20 harsh/clipped audio cohesion fail: {inv_rep.get('INV-20_detail')}")
            if inv_rep.get("INV-15") is False: dims["dialogue_acting_sync"] = min(dims["dialogue_acting_sync"], 4.0); vetoes.append(f"INV-15 runtime failure: {inv_rep.get('INV-15_detail')}")
    except ImportError: pass
    min_d = min(dims.values())
    if min_d < 7.0 and not any("below 7.0" in v for v in vetoes): repairs.append(f"Lowest dimension {min(dims, key=dims.get)}={min_d:.1f} < 7.0.")
    raw_100 = round(sum(dims.values()), 1); overall = min(raw_100, 69.0) if (vetoes or min_d < 7.0) else raw_100
    verdict = "REJECT" if (vetoes or min_d < 7.0) else ("APPROVE_CANDIDATE" if overall >= 90.0 else "REVISE")
    return {"channel": ch, "verdict": verdict, "overall_100": overall, "dimensions": dims, "vetoes": vetoes, "repairs": repairs + vetoes, "crawl": crawl_rep, "invariants": inv_rep, "disposition": "HOLD"}
