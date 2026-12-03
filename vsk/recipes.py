"""Cross-domain viral channel presets and 24 parametric shot recipe cards (video-studio-kit v3.0.0)."""
from __future__ import annotations

from typing import Any

CHANNEL_PRESETS: dict[str, dict[str, Any]] = {
    "product_ad": {
        "name": "High-Conversion Product Commercial",
        "aspect": "9:16",
        "size": [1080, 1920],
        "fps": 24,
        "duration_s": 30.0,
        "hook_max_s": 2.0,
        "target_shot_s": [1.8, 3.0],
        "endcard_max_s": 2.5,
        "require_native_scale": True,
        "require_3d_grounding": True,
        "rules": ["no_medical_efficacy", "no_unverified_claims", "no_unapproved_pricing", "early_and_mid_product"],
        "default_sequence": ["hook_impact", "3d_pack_orbit", "macro_sensory_pour", "split_screen_compare", "3d_cycles_finale"],
    },
    "workplace_drama": {
        "name": "OTS / Two-Shot Narrative Conversion Drama",
        "aspect": "9:16",
        "size": [1080, 1920],
        "fps": 24,
        "duration_s": 45.0,
        "hook_max_s": 2.5,
        "target_shot_s": [2.4, 3.6],
        "endcard_max_s": 2.5,
        "require_native_scale": True,
        "require_3d_grounding": True,
        "rules": ["ots_min_ratio_0.40", "no_front_lip_sync_vo", "organic_why_buy", "no_cheesy_cta", "arcface_verified"],
        "default_sequence": ["ots_question_hook", "ots_answer_reveal", "macro_sensory_pour", "3d_pack_orbit", "two_shot_payoff", "clean_desk_handoff", "3d_cycles_finale"],
    },
    "finance_doc": {
        "name": "Financial History & Market Data Explainer",
        "aspect": "16:9",
        "size": [1920, 1080],
        "fps": 24,
        "duration_s": 60.0,
        "hook_max_s": 2.5,
        "target_shot_s": [2.5, 4.5],
        "require_native_scale": False,
        "require_3d_grounding": False,
        "rules": ["no_investment_advice", "no_buy_sell_calls", "allege_unproven_fraud", "cite_official_filing_or_stat"],
        "default_sequence": ["macro_number_slam", "candlestick_crash", "document_quote_card", "candlestick_surge", "ruler_progress_bar"],
    },
    "history_doc": {
        "name": "Archival Documentary & Historical Reconstruction",
        "aspect": "16:9",
        "size": [1920, 1080],
        "fps": 24,
        "duration_s": 60.0,
        "hook_max_s": 3.0,
        "target_shot_s": [3.0, 5.0],
        "require_native_scale": False,
        "require_3d_grounding": False,
        "rules": ["source_cited_quotes_max_40w", "no_fabricated_dialogue", "anonymous_or_archival_faces"],
        "default_sequence": ["macro_number_slam", "archival_map_route", "document_quote_card", "timeline_ruler_sweep", "ruler_progress_bar"],
    },
    "news_collage": {
        "name": "Fast Current-Events Editorial Collage",
        "aspect": "9:16",
        "size": [1080, 1920],
        "fps": 24,
        "duration_s": 30.0,
        "hook_max_s": 1.8,
        "target_shot_s": [1.8, 3.2],
        "require_native_scale": False,
        "require_3d_grounding": False,
        "rules": ["cite_news_date_and_outlet", "no_synthetic_defamation", "require_visual_source_tag"],
        "default_sequence": ["headline_stack_flash", "halftone_collage_broll", "fisheye_focus_callout", "seecut_punch_in", "ruler_progress_bar"],
    },
    "science_explainer": {
        "name": "Procedural Visual Physics & Science Explainer",
        "aspect": "16:9",
        "size": [1920, 1080],
        "fps": 24,
        "duration_s": 45.0,
        "hook_max_s": 2.2,
        "target_shot_s": [2.2, 4.0],
        "require_native_scale": False,
        "require_3d_grounding": False,
        "rules": ["verifiable_constants_only", "labeled_axes_and_units", "no_medical_cures"],
        "default_sequence": ["chladni_wave_field", "fisheye_focus_callout", "split_screen_compare", "oscilloscope_pulse", "ruler_progress_bar"],
    },
}

SHOT_RECIPES: dict[str, dict[str, Any]] = {
    "hook_impact":            {"channel": "product_ad",        "dur": 1.5, "transition": "cut",         "framing": "ecu_action",     "motion": "high_frame0_liquid_or_impact"},
    "3d_pack_orbit":          {"channel": "product_ad",        "dur": 1.5, "transition": "whip_right",  "framing": "hero_3d",        "motion": "blender_cycles_camera_orbit"},
    "macro_sensory_pour":     {"channel": "product_ad",        "dur": 2.8, "transition": "flash_white", "framing": "macro_pour",     "motion": "fluid_swirl_and_steam"},
    "product_spec_card":      {"channel": "product_ad",        "dur": 2.5, "transition": "zoom_punch",  "framing": "macro_spec",     "motion": "gentle_push_with_verified_spec"},
    "clean_desk_handoff":     {"channel": "workplace_drama",   "dur": 2.5, "transition": "cut",         "framing": "table_lock",     "motion": "static_tripod_open_right"},
    "3d_cycles_finale":       {"channel": "product_ad",        "dur": 2.2, "transition": "cut",         "framing": "endcard_3d",     "motion": "locked_0px_cycles_shadow_reflection"},
    "ots_question_hook":      {"channel": "workplace_drama",   "dur": 3.3, "transition": "cut",         "framing": "ots_back_vo",    "motion": "listener_closed_lips_vo_speaker_back"},
    "ots_answer_reveal":      {"channel": "workplace_drama",   "dur": 3.4, "transition": "whip_right",  "framing": "ots_back_vo",    "motion": "reverse_180_ots_closed_lips"},
    "two_shot_payoff":        {"channel": "workplace_drama",   "dur": 3.5, "transition": "cut",         "framing": "two_shot_side",  "motion": "dual_actor_upright_organic_desire"},
    "candlestick_crash":      {"channel": "finance_doc",       "dur": 4.5, "transition": "cut",         "framing": "motion_chart",   "motion": "animated_ohlc_drawdown_callout"},
    "candlestick_surge":      {"channel": "finance_doc",       "dur": 4.0, "transition": "luma_wipe",   "framing": "motion_chart",   "motion": "animated_ohlc_breakout_callout"},
    "macro_number_slam":      {"channel": "finance_doc",       "dur": 3.0, "transition": "zoom_punch",  "framing": "typography",     "motion": "overshoot_scale_counter_slam"},
    "document_quote_card":    {"channel": "history_doc",       "dur": 4.5, "transition": "crossfade",   "framing": "archival_quote", "motion": "highlighter_sweep_with_citation"},
    "archival_map_route":     {"channel": "history_doc",       "dur": 4.5, "transition": "luma_wipe",   "framing": "topdown_map",    "motion": "animated_ink_route_waypoints"},
    "timeline_ruler_sweep":   {"channel": "history_doc",       "dur": 4.0, "transition": "cut",         "framing": "ruler_sweep",    "motion": "chronological_era_marker_slide"},
    "halftone_collage_broll": {"channel": "news_collage",      "dur": 4.0, "transition": "whip_left",   "framing": "paper_collage",  "motion": "halftone_torn_card_stagger_flyin"},
    "headline_stack_flash":   {"channel": "news_collage",      "dur": 2.2, "transition": "flash_white", "framing": "headline_stack", "motion": "rapid_card_stack_punch"},
    "browser_ui_flyin":       {"channel": "news_collage",      "dur": 3.5, "transition": "whip_right",  "framing": "ui_card_3d",     "motion": "perspective_card_deck_reveal"},
    "fisheye_focus_callout":  {"channel": "science_explainer", "dur": 3.5, "transition": "zoom_punch",  "framing": "fisheye_focus",  "motion": "barrel_push_yellow_box_callout"},
    "chladni_wave_field":     {"channel": "science_explainer", "dur": 4.0, "transition": "cut",         "framing": "proc_chladni",   "motion": "nodal_harmonic_mode_sweep"},
    "oscilloscope_pulse":     {"channel": "science_explainer", "dur": 3.5, "transition": "crossfade",   "framing": "proc_wave",      "motion": "multi_harmonic_phase_evolution"},
    "split_screen_compare":   {"channel": "science_explainer", "dur": 3.5, "transition": "luma_wipe",   "framing": "split_compare",  "motion": "before_after_sliding_bar"},
    "seecut_punch_in":        {"channel": "news_collage",      "dur": 3.0, "transition": "cut",         "framing": "tight_jump_108", "motion": "silence_trimmed_1.08x_punch"},
    "ruler_progress_bar":     {"channel": "science_explainer", "dur": 2.5, "transition": "cut",         "framing": "end_summary",    "motion": "precision_ruler_completion_lock"},
    "logo_vector_reveal":     {"channel": "product_ad",        "dur": 2.0, "transition": "crossfade",   "framing": "brand_seal",     "motion": "clean_silhouette_rim_wipe"},
}


def list_channels() -> list[dict[str, Any]]:
    """Return all supported channel archetypes with defaults and rule names."""
    return [{"id": k, **v} for k, v in CHANNEL_PRESETS.items()]


def list_recipes(channel: str | None = None) -> list[dict[str, Any]]:
    """List parametric shot recipes, optionally filtered by channel type."""
    items = [{"id": k, **v} for k, v in SHOT_RECIPES.items()]
    if channel:
        return [r for r in items if r["channel"] == channel]
    return items


def compile_channel_brief(
    channel: str,
    topic: str,
    *,
    hook: str | None = None,
    core_thesis: str | None = None,
    duration_s: float | None = None,
    aspect: str | None = None,
    sources: list[str] | None = None,
    shot_overrides: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compile a structured multi-channel brief with reference-binding and invariant contracts."""
    if channel not in CHANNEL_PRESETS:
        raise ValueError(f"Unknown channel '{channel}'; choose from {sorted(CHANNEL_PRESETS)}")
    preset = CHANNEL_PRESETS[channel]
    dur = float(duration_s or preset["duration_s"])
    asp = aspect or preset["aspect"]
    size = [1080, 1920] if asp == "9:16" else ([1920, 1080] if asp == "16:9" else list(preset["size"]))
    seq = preset["default_sequence"]
    if shot_overrides:
        shots = list(shot_overrides)
    else:
        raw_durs = [SHOT_RECIPES[rid]["dur"] for rid in seq]
        scale = dur / max(0.1, sum(raw_durs))
        shots = []
        t_cur = 0.0
        for idx, rid in enumerate(seq):
            rec = SHOT_RECIPES[rid]
            sd = round(dur - t_cur, 3) if idx == len(seq) - 1 else round(rec["dur"] * scale, 3)
            shots.append({
                "id": f"S{idx + 1:02d}",
                "recipe": rid,
                "dur": sd,
                "t": [round(t_cur, 3), round(t_cur + sd, 3)],
                "transition": rec["transition"],
                "camera_framing": rec["framing"],
                "inherit": "color_palette, camera_horizon, lighting_direction",
                "do_not_inherit": "random_background_objects, watermarks, floating_text",
                "prompt": f"{topic} | {rec['motion']}",
            })
            t_cur += sd
    return {
        "schema_version": 3,
        "channel": channel,
        "topic": topic,
        "title": topic,
        "aspect": asp,
        "size": size,
        "fps": preset["fps"],
        "duration": dur,
        "hook": hook or topic,
        "why_buy": core_thesis or f"Evidence-backed narrative turning point on {topic}",
        "core_thesis": core_thesis or f"Evidence-backed narrative turning point on {topic}",
        "sources": list(sources or []),
        "rules": list(preset["rules"]),
        "shots": shots,
        "disposition": "HOLD",
    }
