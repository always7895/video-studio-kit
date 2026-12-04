"""Hollywood-grade micro-screenplay writer, master music/foley critic, and ruthless 100M-viral judge (HOLD)."""
from __future__ import annotations

import json
import math
import re
import subprocess
import unicodedata
from pathlib import Path
from typing import Any, Mapping, Sequence

from .recipes import CHANNEL_PRESETS, compile_channel_brief

_CLICHE_PAT = (
    "總而言之", "綜上所述", "不僅如此", "值得注意", "雙刃劍", "不容忽視", "讓我們一起", "不可或缺",
    "in conclusion", "moreover", "furthermore", "game-changer", "delve into", "double-edged sword", "testament to",
)

_ACT_LABELS = (
    ("Cold Open", "hook"),
    ("Act I", "setup"),
    ("Act II", "escalation"),
    ("Act III", "climax_payoff"),
)


def _nfkc(txt: str) -> str:
    return re.sub(r"[\s\u200b-\u200f\ufeff]+", "", unicodedata.normalize("NFKC", str(txt or ""))).lower()


def _inline_anti_slop_and_compliance(payload: Any, forbidden_terms: Sequence[str] = ()) -> tuple[list[str], list[str]]:
    raw = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    low = raw.lower()
    cliches = [p for p in _CLICHE_PAT if p in low]
    norm = _nfkc(raw)
    comp = [str(t) for t in forbidden_terms if _nfkc(t) and _nfkc(t) in norm]
    return cliches, comp


def hollywood_screenplay(
    channel: str,
    topic: str,
    *,
    duration_s: float | None = None,
    hook: str | None = None,
    thesis: str | None = None,
    characters: Sequence[Mapping[str, Any]] | None = None,
    sources: Sequence[str] | None = None,
    product_name: str | None = None,
    silent_product_showcase: bool = True,
    aspect: str | None = None,
    forbidden_terms: Sequence[str] = (),
) -> dict[str, Any]:
    """Generate a Hollywood 4-beat micro-screenplay with continuity, 180-axis camera discipline, and audio sync rules."""
    base = compile_channel_brief(
        channel, topic, duration_s=duration_s, aspect=aspect, hook=hook, core_thesis=thesis,
        sources=list(sources) if sources else None,
    )
    preset = CHANNEL_PRESETS[channel]
    chars = list(characters) if characters else (
        [{"id": "C01", "role": "host", "voice_register": "warm natural conversational", "wardrobe": "tailored neutral shirt"},
         {"id": "C02", "role": "guest", "voice_register": "bright expressive conversational", "wardrobe": "minimal smart knit"}]
        if preset["dialogue_mode"] == "synced_on_camera" else
        [{"id": "NAR", "role": "narrator", "voice_register": "grounded cinema editorial", "wardrobe": "offscreen"}]
    )
    char_ids = [str(c.get("id", f"C{i+1:02d}")) for i, c in enumerate(chars)]
    shots = []
    n_shots = len(base["shots"])
    for idx, sh in enumerate(base["shots"]):
        act_idx = min(3, int(idx * 4 / max(1, n_shots)))
        act_name, pacing_role = _ACT_LABELS[act_idx]
        framing = str(sh.get("camera_framing", "")).lower()
        is_showcase = framing.startswith("macro") or framing.startswith("table") or framing in ("hero_3d", "endcard_3d", "macro_asmr")
        prev_s = "cold open motion peak" if idx == 0 else base["shots"][idx - 1].get("camera_framing", "prev beat")
        next_s = base["shots"][idx + 1].get("camera_framing", "loop payoff") if idx + 1 < n_shots else preset["retention_loop"]
        enriched = {
            **sh,
            "act": act_name,
            "pacing_role": pacing_role,
            "prev_end_state": f"match motion from {prev_s}",
            "next_start_state": f"lead eye-line into {next_s}",
            "foley_cue": "crisp action-matched natural foley ONLY (zero generic whoosh)" if is_showcase else "quiet natural room tone only",
        }
        if preset["dialogue_mode"] == "synced_on_camera":
            if is_showcase and silent_product_showcase:
                enriched["dialogue"] = None
                enriched["silent_showcase"] = True
                enriched["text"] = [{"kind": "spec", "text": product_name or topic, "at": 0.0, "size": 48, "anchor": 0.16}] if framing in ("hero_3d", "endcard_3d") else []
            elif "two_shot" in framing:
                enriched["facing_actors"] = char_ids[:2]
                enriched["dialogue"] = {"speakers": char_ids[:2], "speaker": char_ids[0], "line": f"Synced exchange on {product_name or topic}", "delivery": "casual_on_camera"}
            else:
                spk = char_ids[idx % len(char_ids)]
                enriched["facing_actors"] = [spk]
                enriched["dialogue"] = {"speaker": spk, "line": f"Natural synced line by {spk} about {topic}", "delivery": "casual_on_camera"}
        shots.append(enriched)

    cliches, comp_hits = _inline_anti_slop_and_compliance({"topic": topic, "hook": base["hook"], "thesis": base["core_thesis"], "shots": shots}, forbidden_terms)
    return {
        **base,
        "product_name": product_name or topic,
        "acts": [{"act": a, "role": r} for a, r in _ACT_LABELS],
        "why_watch": f"Immediate 0-2s contradiction + sensory payoff resolving {topic}",
        "why_share": f"Clean insight and aesthetic polish worth sending to peers about {topic}",
        "why_buy": base["why_buy"],
        "camera_180_axis": "Preserve 180-degree eye-line geometry; match key light direction, lens focal, and quiet room tone across cuts.",
        "silent_product_showcase": silent_product_showcase,
        "character_bible": chars,
        "props_bible": {"setting": "Consistent architectural set and lighting palette", "product_or_prop": product_name or topic, "key_dir": [-0.5, -0.6]},
        "shots": shots,
        "compliance_violations": comp_hits,
        "slop_hits": cliches,
        "audio": {"duck_mode": "cinema", "voice_preprocess": "natural", "silent_product_showcase": silent_product_showcase},
        "disposition": "HOLD",
    }


def master_music_brief(channel: str, *, mood: str | None = None, duration_s: float | None = None) -> dict[str, Any]:
    """Produce a conservatory-grade music composition and mixing specification tailored to the channel niche."""
    if channel not in CHANNEL_PRESETS:
        raise ValueError(f"Unknown channel '{channel}'; choose from {sorted(CHANNEL_PRESETS)}")
    p = CHANNEL_PRESETS[channel]
    dur = float(duration_s or p["duration_s"])
    style = mood or p["music_style"]
    return {
        "channel": channel,
        "duration_s": dur,
        "bpm_range": list(p["bpm_range"]),
        "ideal_centroid_hz": [850, 2350],
        "target_lufs": -14.0,
        "max_true_peak_dbtp": -1.5,
        "music_style": style,
        "dynamic_curve": {
            "cold_open_0_to_2s": "crisp rhythmic pick-up (avoid dead air or abrupt glitch)",
            "dialogue_bed_db": -8.0,
            "cinema_sidechain": {"threshold": 0.055, "ratio": 2.4, "attack_ms": 110, "release_ms": 600, "knee": 6},
            "showcase_bloom_db": 0.0,
            "outro_cadence_fade_s": 0.9,
        },
        "forbidden_textures": [
            "harsh high-frequency AI saw-wave arpeggios or metallic shimmer",
            "sub-300ms O-1 silence dips > 6 dB outside finale fade",
            "aggressive ratio > 3.5 ducking pump during speech",
            "cheesy stock whoosh/riser sound effects on unmotivated cuts",
        ],
        "curation_prompt": f"Studio-recorded acoustic-hybrid commercial score: {style}, {p['bpm_range'][0]}-{p['bpm_range'][1]} BPM, warm analog mix, zero vocals, clean sustained groove, {round(dur)}s arc.",
        "disposition": "HOLD",
    }


def score_audio_mastery(
    audio_path: str | Path,
    *,
    channel: str = "workplace_drama",
    start_s: float = 0.0,
    dur: float | None = None,
    ffmpeg: str = "ffmpeg",
) -> dict[str, Any]:
    """Quantify music/master quality across O-1 continuity, spectral warmth, synthetic risk, crest headroom, and BPM fit."""
    import numpy as np
    from .invariants import check_bgm_o1_continuity
    from .qa.engine import audio_metrics

    path = Path(audio_path)
    am = audio_metrics(path, ffmpeg)
    o1 = check_bgm_o1_continuity(path, start_s=start_s, dur=dur, exempt_tail_s=1.2, ffmpeg=ffmpeg)
    cmd = [ffmpeg, "-hide_banner", "-nostdin", "-v", "error"]
    if start_s > 0:
        cmd += ["-ss", f"{start_s:.3f}"]
    if dur is not None:
        cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-i", str(path), "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"]
    xs = np.frombuffer(subprocess.run(cmd, capture_output=True).stdout, dtype=np.int16).astype(np.float32) / 32768.0
    if xs.size < 4096:
        return {"ok": False, "score_100": 0.0, "error": "audio too short", "disposition": "HOLD"}

    rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(xs ** 2) + 1e-12)) + 1e-12)
    peak_db = 20.0 * math.log10(float(np.max(np.abs(xs))) + 1e-12)
    crest_db = round(peak_db - rms_db, 2)

    hop, nfft = 512, 2048
    n_win = max(1, (xs.size - nfft) // hop)
    frames = np.lib.stride_tricks.sliding_window_view(xs, nfft)[::hop][:n_win] * np.hanning(nfft)
    mag = np.abs(np.fft.rfft(frames, axis=1))
    freqs = np.fft.rfftfreq(nfft, 1.0 / 16000.0)
    cent_hz = round(float(np.mean((mag @ freqs) / np.maximum(mag.sum(axis=1), 1e-9))), 1)

    flux = np.maximum(0.0, np.diff(np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12), prepend=0.0))
    ac = np.correlate(flux - flux.mean(), flux - flux.mean(), mode="full")[len(flux) - 1:]
    fps_o = 16000.0 / hop
    lo_lag, hi_lag = max(2, int(round(fps_o * 60.0 / 180.0))), min(len(ac) - 1, int(round(fps_o * 60.0 / 50.0)))
    bpm = round(60.0 * fps_o / (lo_lag + int(np.argmax(ac[lo_lag : hi_lag + 1]))), 1) if hi_lag > lo_lag else 100.0

    bpm_lo, bpm_hi = CHANNEL_PRESETS.get(channel, {}).get("bpm_range", [80, 125])
    bpm_fit = any((bpm_lo - 6) <= bpm * mult <= (bpm_hi + 6) for mult in (0.5, 1.0, 2.0))
    d01, d03 = int(o1.get("drops_01s", 0)), int(o1.get("drops_03s", 0))
    synth = bool(am.get("synthetic_suspect"))

    score = 100.0
    repairs: list[str] = []
    if d01 > 0 or d03 > 0:
        score -= min(35.0, 15.0 + 4.0 * d01 + 10.0 * d03)
        repairs.append(f"O-1 discontinuity detected (d01={d01}, d03={d03}): pick smoother window or transparent mastering.")
    if synth:
        score -= 30.0
        repairs.append("Synthetic/tonal artifact suspect: replace track with organic acoustic/studio recording.")
    if cent_hz < 600 or cent_hz > 2800:
        score -= 12.0
        repairs.append(f"Spectral centroid {cent_hz} Hz outside warm 600-2800 Hz range.")
    if crest_db < 4.5 or crest_db > 21.0:
        score -= 10.0
        repairs.append(f"Crest factor {crest_db} dB outside balanced 4.5-21.0 dB window.")
    if not bpm_fit:
        score -= 8.0
        repairs.append(f"Estimated tempo {bpm} BPM misses {channel} target range {bpm_lo}-{bpm_hi} BPM.")

    score = round(max(0.0, min(100.0, score)), 1)
    ok = score >= 82.0 and d01 == 0 and d03 == 0 and not synth
    return {
        "ok": ok, "score_100": score, "channel": channel,
        "metrics": {**am, **o1, "centroid_hz": cent_hz, "crest_db": crest_db, "bpm_est": bpm, "bpm_fit": bpm_fit},
        "repairs": repairs, "disposition": "HOLD",
    }


def _check_channel_rules(doc: Mapping[str, Any], channel: str) -> list[str]:
    preset = CHANNEL_PRESETS.get(channel, {})
    issues: list[str] = []
    if not str(doc.get("why_buy") or doc.get("core_thesis") or "").strip():
        issues.append("missing concrete why_buy / core_thesis retention driver")
    if preset.get("rules") and any("cite" in r for r in preset["rules"]) and not doc.get("sources"):
        issues.append("channel requires verified citations in sources[]")
    return issues


def viral_judge(
    video_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
    *,
    storyboard: Mapping[str, Any] | None = None,
    brief: Mapping[str, Any] | None = None,
    channel: str | None = None,
    forbidden_terms: Sequence[str] = (),
    ffmpeg: str = "ffmpeg",
) -> dict[str, Any]:
    """Ruthless 10-dimension 100M-viral adversarial judge enforcing technical invariants and creative craft (HOLD)."""
    doc = dict(brief or storyboard or {})
    man: dict[str, Any] = {}
    if manifest_path and Path(manifest_path).is_file():
        man = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        doc.setdefault("duration", man.get("duration"))
        doc.setdefault("shots", man.get("shots", []))
    ch = str(channel or doc.get("channel") or man.get("channel") or ("workplace_drama" if doc.get("mode") == "drama" else "product_ad"))
    preset = CHANNEL_PRESETS.get(ch, CHANNEL_PRESETS["product_ad"])

    vetoes: list[str] = []
    repairs: list[str] = []
    dims = {k: 9.2 for k in (
        "hook_0_to_2s", "story_hollywood_arc", "retention_pacing", "visual_craft_3d", "identity_continuity",
        "dialogue_acting_sync", "music_mastery", "foley_precision", "anti_slop_and_compliance", "viral_share_buy_driver",
    )}

    # Pre-production structural + anti-slop + compliance checks (pure Python)
    cliches, comp_hits = _inline_anti_slop_and_compliance({"doc": doc, "man": man}, forbidden_terms)
    if cliches or comp_hits:
        dims["anti_slop_and_compliance"] = 3.0
        if comp_hits:
            vetoes.append(f"Compliance forbidden hits: {comp_hits}")
        if cliches:
            vetoes.append(f"AI-slop cliches detected: {cliches}")

    rule_issues = _check_channel_rules(doc, ch)
    if rule_issues:
        dims["viral_share_buy_driver"] = 5.5
        vetoes.extend(rule_issues)

    hook_txt = str(doc.get("hook") or "")
    if not hook_txt.strip() and doc.get("shots"):
        texts = doc["shots"][0].get("text") or []
        hook_txt = " ".join(str(t.get("text", "")) for t in texts if isinstance(t, Mapping))
    if len(hook_txt.strip()) < 3:
        dims["hook_0_to_2s"] = 5.5
        repairs.append("Strengthen 0-2s opening visual/text hook.")

    shots = list(man.get("shots") or doc.get("shots") or [])
    if len(shots) < 4:
        dims["retention_pacing"] = 6.0
        vetoes.append(f"Insufficient cut density ({len(shots)} shots < 4).")
    acts = {str(s.get("act")) for s in shots if isinstance(s, Mapping) and s.get("act")}
    if doc.get("acts") and len(acts) >= 3:
        dims["story_hollywood_arc"] = 9.5

    # Audio craft INV-15, story/origin INV-18, camera stability INV-16 & lip-sync INV-17
    inv_rep: dict[str, Any] | None = None
    crawl_rep: dict[str, Any] | None = None
    try:
        from .crawl import analyze_viral_video
        from .invariants import (
            check_audio_craft,
            check_av_lip_sync,
            check_drama_continuity,
            check_story_and_origin_substance,
            verify_all_invariants,
        )
        if man or shots:
            man_chk = man if man else {"shots": shots, "duration": doc.get("duration", preset["duration_s"]), "audio": doc.get("audio", {})}
            sb_chk = storyboard or (doc if doc.get("shots") else None)
            inv15 = check_audio_craft(man_chk, sb_chk)
            if not inv15["ok"]:
                if inv15["showcase_vo_violations"] or inv15["showcase_subtitle_violations"] or inv15["speaker_mismatches"]:
                    dims["dialogue_acting_sync"] = 3.5
                    vetoes.append(f"INV-15 dialogue/showcase violation: {inv15}")
                if inv15["foley_mismatches"]:
                    dims["foley_precision"] = 3.5
                    vetoes.append(f"INV-15 foley mismatch: {inv15['foley_mismatches']}")
                if inv15["pumping_violations"]:
                    dims["music_mastery"] = 4.0
                    vetoes.append(f"INV-15 harsh sidechain pumping: {inv15['pumping_violations']}")
            if sb_chk and str(sb_chk.get("mode", "")) == "drama":
                inv12 = check_drama_continuity(sb_chk)
                if not inv12["ok"]:
                    dims["identity_continuity"] = 5.0
                    vetoes.append(f"INV-12 drama continuity fail: {inv12}")
            inv18 = check_story_and_origin_substance(man_chk, sb_chk, channel=ch)
            if not inv18["ok"]:
                dims["story_hollywood_arc"] = 3.5
                dims["viral_share_buy_driver"] = 3.5
                if inv18.get("non_native_voice_presets"):
                    dims["dialogue_acting_sync"] = min(dims["dialogue_acting_sync"], 3.5)
                vetoes.append(f"INV-18 story/origin/locale failure: {inv18}")

        if video_path and not (manifest_path and Path(manifest_path).is_file()):
            dims["visual_craft_3d"] = min(dims["visual_craft_3d"], 7.5)
            repairs.append("Video supplied without manifest telemetry: refusing blind >90 pass.")
        if video_path and manifest_path and Path(video_path).is_file() and Path(manifest_path).is_file():
            inv_rep = verify_all_invariants(video_path, manifest_path, forbidden_terms=forbidden_terms, ffmpeg=ffmpeg)
            crawl_rep = analyze_viral_video(video_path, ffmpeg=ffmpeg)
            aud = inv_rep.get("INV-06_detail", {}).get("audio_metrics", {})
            o1 = inv_rep.get("INV-06_detail", {}).get("bgm_o1", {})
            f0 = float(inv_rep.get("INV-08_detail", {}).get("frame0_motion", 0.0))
            if f0 < 1.2:
                dims["hook_0_to_2s"] = min(dims["hook_0_to_2s"], 6.0)
                vetoes.append(f"Weak frame-0 motion ({f0} < 1.2).")
            if not inv_rep.get("INV-08", True) or float(crawl_rep.get("viral_score_100", 0.0)) < 85.0:
                dims["retention_pacing"] = 6.2
                vetoes.append(f"Pacing/INV-08 fail: score={crawl_rep.get('viral_score_100')}, detail={inv_rep.get('INV-08_detail')}")
            if any(not inv_rep.get(k, True) for k in ("INV-01", "INV-02", "INV-03", "INV-04", "INV-05")):
                dims["visual_craft_3d"] = 4.0
                vetoes.append(f"3D/Pack invariant failure in INV-01..05: {inv_rep.get('pack_segments')}")
            if inv_rep.get("INV-16") is False:
                dims["visual_craft_3d"] = min(dims["visual_craft_3d"], 4.0)
                vetoes.append(f"INV-16 camera shake/jitter failure: {inv_rep.get('INV-16_detail')}")
            inv17_ok = inv_rep.get("INV-17")
            if inv17_ok is None and ((man.get("audio", {}) or {}).get("voice") and (ch == "workplace_drama" or str(doc.get("mode", "")) == "drama")):
                inv17_det = check_av_lip_sync(video_path, manifest_path, ffmpeg=ffmpeg)
                inv_rep["INV-17"] = inv17_det["ok"]
                inv_rep["INV-17_detail"] = inv17_det
                inv17_ok = inv17_det["ok"]
            if inv17_ok is False:
                dims["dialogue_acting_sync"] = min(dims["dialogue_acting_sync"], 3.0)
                vetoes.append(f"INV-17 AV lip-sync failure: {inv_rep.get('INV-17_detail')}")
            lufs = aud.get("integrated_lufs")
            if not inv_rep.get("INV-06", True) or not o1.get("ok", True) or aud.get("synthetic_suspect"):
                dims["music_mastery"] = 4.0
                vetoes.append(f"INV-06 audio failure: lufs={lufs}, o1={o1}, synth={aud.get('synthetic_suspect')}")
            if inv_rep.get("INV-15") is False:
                dims["dialogue_acting_sync"] = min(dims["dialogue_acting_sync"], 4.0)
                vetoes.append(f"INV-15 runtime failure: {inv_rep.get('INV-15_detail')}")
    except ImportError:
        pass

    min_dim = min(dims.values())
    if min_dim < 7.0 and not any("below 7.0" in v for v in vetoes):
        repairs.append(f"Lowest dimension {min(dims, key=dims.get)}={min_dim:.1f} < 7.0.")
    raw_100 = round(sum(dims.values()), 1)
    overall_100 = min(raw_100, 69.0) if (vetoes or min_dim < 7.0) else raw_100
    verdict = "REJECT" if (vetoes or min_dim < 7.0) else ("APPROVE_CANDIDATE" if overall_100 >= 90.0 else "REVISE")
    return {
        "channel": ch,
        "verdict": verdict,
        "overall_100": overall_100,
        "dimensions": dims,
        "vetoes": vetoes,
        "repairs": repairs + vetoes,
        "crawl": crawl_rep,
        "invariants": inv_rep,
        "disposition": "HOLD",
    }
