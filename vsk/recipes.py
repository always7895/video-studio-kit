"""Cross-domain 18-niche viral channel presets and 40 parametric shot recipe cards (video-studio-kit v4.0.0)."""
from __future__ import annotations

from typing import Any

CHANNEL_PRESETS: dict[str, dict[str, Any]] = {
    "product_ad": {
        "name": "High-Conversion Product Commercial", "aspect": "9:16", "size": [1080, 1920], "fps": 24,
        "duration_s": 30.0, "hook_max_s": 2.0, "target_shot_s": [1.5, 3.0], "endcard_max_s": 2.5,
        "require_native_scale": True, "require_3d_grounding": True, "dialogue_mode": "silent_sensory",
        "hook_archetype": "sensory_macro_explosion", "retention_loop": "match_cut_to_3d_finale",
        "bpm_range": [96, 118], "music_style": "warm luxury acoustic-electronic commercial groove",
        "rules": ["no_medical_efficacy", "no_unverified_claims", "no_unapproved_pricing", "early_and_mid_product", "silent_product_showcase"],
        "default_sequence": ["hook_impact", "3d_pack_orbit", "macro_sensory_pour", "split_screen_compare", "3d_cycles_finale"],
    },
    "workplace_drama": {
        "name": "Synced OTS / Two-Shot Narrative Conversion Drama", "aspect": "9:16", "size": [1080, 1920], "fps": 24,
        "duration_s": 45.0, "hook_max_s": 2.5, "target_shot_s": [2.4, 3.8], "endcard_max_s": 2.5,
        "require_native_scale": True, "require_3d_grounding": True, "dialogue_mode": "synced_on_camera",
        "hook_archetype": "curiosity_question_conflict", "retention_loop": "shared_anticipation_to_3d_endcard",
        "bpm_range": [92, 116], "music_style": "luxury cafe Rhodes groove, sparse under speech, bloom in macro",
        "rules": ["ots_min_ratio_0.40", "synced_on_camera_dialogue", "silent_product_showcase", "organic_why_buy", "no_cheesy_cta", "arcface_verified"],
        "default_sequence": ["ots_synced_hook", "ots_synced_answer", "macro_sensory_pour", "3d_pack_orbit", "sip_reaction_payoff", "two_shot_synced_exchange", "clean_desk_handoff", "3d_cycles_finale"],
    },
    "finance_doc": {
        "name": "Financial History & Market Data Explainer", "aspect": "16:9", "size": [1920, 1080], "fps": 24,
        "duration_s": 60.0, "hook_max_s": 2.5, "target_shot_s": [2.5, 4.5], "endcard_max_s": 2.5,
        "require_native_scale": False, "require_3d_grounding": False, "dialogue_mode": "documentary_vo",
        "hook_archetype": "macro_number_shock", "retention_loop": "systemic_cause_to_modern_mirror",
        "bpm_range": [86, 108], "music_style": "tense minimal cello pizzicato and crisp marimba pulse",
        "rules": ["no_investment_advice", "no_buy_sell_calls", "allege_unproven_fraud", "cite_official_filing_or_stat"],
        "default_sequence": ["macro_number_slam", "candlestick_crash", "document_quote_card", "candlestick_surge", "ruler_progress_bar"],
    },
    "history_doc": {
        "name": "Archival Documentary & Historical Reconstruction", "aspect": "16:9", "size": [1920, 1080], "fps": 24,
        "duration_s": 60.0, "hook_max_s": 3.0, "target_shot_s": [3.0, 5.0], "endcard_max_s": 2.5,
        "require_native_scale": False, "require_3d_grounding": False, "dialogue_mode": "documentary_vo",
        "hook_archetype": "archival_contradiction", "retention_loop": "route_reveal_and_historical_echo",
        "bpm_range": [80, 102], "music_style": "cinematic amber strings, warm woodwinds and brushed timpani",
        "rules": ["source_cited_quotes_max_40w", "no_fabricated_dialogue", "anonymous_or_archival_faces"],
        "default_sequence": ["macro_number_slam", "archival_map_route", "document_quote_card", "timeline_ruler_sweep", "ruler_progress_bar"],
    },
    "news_collage": {
        "name": "Fast Current-Events Editorial Collage", "aspect": "9:16", "size": [1080, 1920], "fps": 24,
        "duration_s": 30.0, "hook_max_s": 1.8, "target_shot_s": [1.8, 3.2], "endcard_max_s": 2.2,
        "require_native_scale": False, "require_3d_grounding": False, "dialogue_mode": "editorial_vo",
        "hook_archetype": "breaking_headline_collision", "retention_loop": "evidence_card_cascade",
        "bpm_range": [104, 124], "music_style": "crisp newsroom synth pulse with dry analog snare tick",
        "rules": ["cite_news_date_and_outlet", "no_synthetic_defamation", "require_visual_source_tag"],
        "default_sequence": ["headline_stack_flash", "halftone_collage_broll", "fisheye_focus_callout", "seecut_punch_in", "ruler_progress_bar"],
    },
    "science_explainer": {
        "name": "Procedural Visual Physics & Science Explainer", "aspect": "16:9", "size": [1920, 1080], "fps": 24,
        "duration_s": 45.0, "hook_max_s": 2.2, "target_shot_s": [2.2, 4.0], "endcard_max_s": 2.5,
        "require_native_scale": False, "require_3d_grounding": False, "dialogue_mode": "editorial_vo",
        "hook_archetype": "counterintuitive_physical_law", "retention_loop": "harmonic_proof_convergence",
        "bpm_range": [96, 114], "music_style": "crystalline Rhodes, harmonic bell arpeggio and clean sub bass",
        "rules": ["verifiable_constants_only", "labeled_axes_and_units", "no_medical_cures"],
        "default_sequence": ["chladni_wave_field", "fisheye_focus_callout", "split_screen_compare", "oscilloscope_pulse", "ruler_progress_bar"],
    },
    "dark_mystery": {
        "name": "Dark Cinematic Mystery & Unsolved Dossier", "aspect": "9:16", "size": [1080, 1920], "fps": 24,
        "duration_s": 45.0, "hook_max_s": 1.6, "target_shot_s": [2.0, 3.5], "endcard_max_s": 2.2,
        "require_native_scale": False, "require_3d_grounding": False, "dialogue_mode": "noir_narrator",
        "hook_archetype": "locked_room_cliffhanger", "retention_loop": "seamless_final_clue_mirror",
        "bpm_range": [84, 104], "music_style": "noir analog piano, subtle tape hiss, low bowed cello tension",
        "rules": ["verified_public_record_only", "zero_gratuitous_gore", "seamless_loop_cliffhanger"],
        "default_sequence": ["mystery_cold_open", "dossier_evidence_zoom", "archival_map_route", "clue_crossfade_twist", "cliffhanger_freeze_cut"],
    },
    "psychology_human": {
        "name": "Deep Psychology & Social Dynamics Breakdown", "aspect": "9:16", "size": [1080, 1920], "fps": 24,
        "duration_s": 35.0, "hook_max_s": 1.5, "target_shot_s": [1.8, 3.0], "endcard_max_s": 2.0,
        "require_native_scale": False, "require_3d_grounding": False, "dialogue_mode": "editorial_vo",
        "hook_archetype": "second_person_cognitive_bias", "retention_loop": "behavioral_payoff_callback",
        "bpm_range": [92, 110], "music_style": "sleek minimal lo-fi piano with brushed hi-hat pocket",
        "rules": ["cite_behavioral_study_or_concept", "zero_medical_diagnosis", "high_relatability_mirror"],
        "default_sequence": ["psych_mirror_hook", "headline_stack_flash", "split_screen_compare", "fisheye_focus_callout", "seecut_punch_in"],
    },
    "stoic_motivation": {
        "name": "Stoic Philosophy & High-Performance Aesthetics", "aspect": "9:16", "size": [1080, 1920], "fps": 24,
        "duration_s": 30.0, "hook_max_s": 1.8, "target_shot_s": [2.2, 3.5], "endcard_max_s": 2.2,
        "require_native_scale": False, "require_3d_grounding": False, "dialogue_mode": "cinema_monologue",
        "hook_archetype": "quiet_strength_inversion", "retention_loop": "monolith_echo_cut",
        "bpm_range": [78, 96], "music_style": "dark academia grand felt piano and sweeping warm string swell",
        "rules": ["accurate_historical_attribution", "zero_toxic_get_rich_promises", "minimal_kinetic_type"],
        "default_sequence": ["stoic_monolith_quote", "scale_comparison_sweep", "document_quote_card", "logo_vector_reveal"],
    },
    "pov_immersion": {
        "name": "POV First-Person Historical & Cosmic Escape", "aspect": "9:16", "size": [1080, 1920], "fps": 24,
        "duration_s": 35.0, "hook_max_s": 1.4, "target_shot_s": [2.0, 3.2], "endcard_max_s": 2.0,
        "require_native_scale": False, "require_3d_grounding": False, "dialogue_mode": "sensory_spatial",
        "hook_archetype": "you_are_there_sensory_drop", "retention_loop": "horizon_wake_loop",
        "bpm_range": [86, 108], "music_style": "spatial cinematic ambient swell layered with real environmental foley",
        "rules": ["grounded_historical_or_scientific_setting", "zero_hud_clutter", "spatial_foley_priority"],
        "default_sequence": ["pov_first_person_drop", "scale_comparison_sweep", "fisheye_focus_callout", "cliffhanger_freeze_cut"],
    },
    "serialized_micro_drama": {
        "name": "Serialized Multi-Episode Character Micro-Drama", "aspect": "9:16", "size": [1080, 1920], "fps": 24,
        "duration_s": 50.0, "hook_max_s": 1.8, "target_shot_s": [2.2, 3.6], "endcard_max_s": 2.2,
        "require_native_scale": False, "require_3d_grounding": False, "dialogue_mode": "synced_on_camera",
        "hook_archetype": "in_media_res_betrayal_or_secret", "retention_loop": "cliffhanger_episode_hook",
        "bpm_range": [94, 116], "music_style": "intimate chamber strings and modern percussive underscore",
        "rules": ["ots_min_ratio_0.40", "synced_on_camera_dialogue", "arcface_verified", "episode_cliffhanger_end"],
        "default_sequence": ["ots_synced_hook", "ots_synced_answer", "two_shot_synced_exchange", "clue_crossfade_twist", "cliffhanger_freeze_cut"],
    },
    "reddit_story": {
        "name": "Kinetic Social Confessional & Internet Drama", "aspect": "9:16", "size": [1080, 1920], "fps": 24,
        "duration_s": 45.0, "hook_max_s": 1.5, "target_shot_s": [1.8, 3.0], "endcard_max_s": 2.0,
        "require_native_scale": False, "require_3d_grounding": False, "dialogue_mode": "conversational_storyteller",
        "hook_archetype": "verdict_dilemma_thread_opener", "retention_loop": "twist_verdict_reveal",
        "bpm_range": [98, 118], "music_style": "clean modern boom-bap lo-fi guitar with muted Rhodes chords",
        "rules": ["anonymize_personal_handles", "zero_defamation", "kinetic_beat_captions"],
        "default_sequence": ["reddit_chat_card", "headline_stack_flash", "split_screen_compare", "seecut_punch_in", "cliffhanger_freeze_cut"],
    },
    "ai_tech_review": {
        "name": "Fast AI, Code & Gadget Teardown", "aspect": "16:9", "size": [1920, 1080], "fps": 24,
        "duration_s": 40.0, "hook_max_s": 1.6, "target_shot_s": [1.8, 3.0], "endcard_max_s": 2.2,
        "require_native_scale": False, "require_3d_grounding": False, "dialogue_mode": "editorial_vo",
        "hook_archetype": "live_benchmark_inversion", "retention_loop": "reproducible_repo_takeaway",
        "bpm_range": [108, 124], "music_style": "crisp modern IDM marimba, tight bass pluck and analog hi-hats",
        "rules": ["real_measured_benchmarks_only", "zero_fabricated_fps_or_scores", "clear_ui_crops"],
        "default_sequence": ["code_benchmark_race", "browser_ui_flyin", "split_screen_compare", "fisheye_focus_callout", "ruler_progress_bar"],
    },
    "culinary_asmr": {
        "name": "Luxury Culinary Macro & Crisp ASMR", "aspect": "9:16", "size": [1080, 1920], "fps": 24,
        "duration_s": 30.0, "hook_max_s": 1.2, "target_shot_s": [1.6, 2.8], "endcard_max_s": 2.0,
        "require_native_scale": False, "require_3d_grounding": False, "dialogue_mode": "silent_sensory",
        "hook_archetype": "blade_crust_sizzle_drop", "retention_loop": "cross_section_pour_finish",
        "bpm_range": [90, 110], "music_style": "sparse warm upright bass and soft acoustic brush leaving ASMR clear",
        "rules": ["zero_narrator_voiceover", "frame_accurate_foley", "authentic_texture_physics"],
        "default_sequence": ["asmr_macro_sizzle", "macro_sensory_pour", "split_screen_compare", "clean_desk_handoff"],
    },
    "health_longevity": {
        "name": "Evidence-Backed Longevity & Cellular Science", "aspect": "9:16", "size": [1080, 1920], "fps": 24,
        "duration_s": 40.0, "hook_max_s": 1.8, "target_shot_s": [2.0, 3.4], "endcard_max_s": 2.2,
        "require_native_scale": False, "require_3d_grounding": False, "dialogue_mode": "editorial_vo",
        "hook_archetype": "physiological_paradox_stat", "retention_loop": "actionable_mechanism_summary",
        "bpm_range": [94, 112], "music_style": "refined editorial strings, warm synth pad and muted pulse",
        "rules": ["no_medical_cures", "no_before_after_efficacy", "cite_peer_reviewed_mechanism"],
        "default_sequence": ["macro_number_slam", "chladni_wave_field", "fisheye_focus_callout", "ruler_progress_bar"],
    },
    "luxury_fashion_aesthetic": {
        "name": "Quiet Luxury Editorial Runway & Craft", "aspect": "9:16", "size": [1080, 1920], "fps": 24,
        "duration_s": 28.0, "hook_max_s": 1.2, "target_shot_s": [1.5, 2.6], "endcard_max_s": 2.0,
        "require_native_scale": False, "require_3d_grounding": False, "dialogue_mode": "silent_sensory",
        "hook_archetype": "architectural_silhouette_entrance", "retention_loop": "macro_weave_to_runway_pose",
        "bpm_range": [102, 116], "music_style": "chic French-touch Fender Rhodes, warm analog bass and crisp snap",
        "rules": ["zero_price_or_discount_text", "zero_narrator_voiceover", "color_palette_locked"],
        "default_sequence": ["luxury_runway_drift", "asmr_macro_sizzle", "fisheye_focus_callout", "logo_vector_reveal"],
    },
    "gaming_anime_lore": {
        "name": "Deep Worldbuilding & Frame-By-Frame Lore", "aspect": "16:9", "size": [1920, 1080], "fps": 24,
        "duration_s": 45.0, "hook_max_s": 1.6, "target_shot_s": [1.8, 3.2], "endcard_max_s": 2.2,
        "require_native_scale": False, "require_3d_grounding": False, "dialogue_mode": "editorial_vo",
        "hook_archetype": "hidden_frame_detail_circle", "retention_loop": "timeline_paradox_click",
        "bpm_range": [106, 126], "music_style": "orchestral taiko pulse with clean electric guitar harmonics",
        "rules": ["credit_source_episode_or_chapter", "mark_fan_theory_vs_canon", "zero_spoilers_unmarked"],
        "default_sequence": ["fisheye_focus_callout", "lore_timeline_branch", "halftone_collage_broll", "clue_crossfade_twist", "cliffhanger_freeze_cut"],
    },
    "travel_architecture_scale": {
        "name": "Architectural Scale & Hidden Earth Wonders", "aspect": "9:16", "size": [1080, 1920], "fps": 24,
        "duration_s": 35.0, "hook_max_s": 1.5, "target_shot_s": [2.0, 3.4], "endcard_max_s": 2.2,
        "require_native_scale": False, "require_3d_grounding": False, "dialogue_mode": "sensory_spatial",
        "hook_archetype": "impossible_elevation_reveal", "retention_loop": "aerial_to_human_scale_match",
        "bpm_range": [88, 108], "music_style": "expansive acoustic guitar harmonic, cello and gentle marimba",
        "rules": ["accurate_location_and_elevation", "zero_oversaturated_hdr_clipping"],
        "default_sequence": ["scale_comparison_sweep", "archival_map_route", "macro_number_slam", "logo_vector_reveal"],
    },
}

SHOT_RECIPES: dict[str, dict[str, Any]] = {
    "hook_impact":              {"channel": "product_ad",               "dur": 1.5, "transition": "cut",         "framing": "ecu_action",     "motion": "high_frame0_liquid_or_impact"},
    "3d_pack_orbit":            {"channel": "product_ad",               "dur": 2.0, "transition": "flash_white", "framing": "hero_3d",        "motion": "blender_cycles_camera_orbit"},
    "macro_sensory_pour":       {"channel": "product_ad",               "dur": 3.4, "transition": "cut",         "framing": "macro_pour",     "motion": "fluid_swirl_and_steam"},
    "product_spec_card":        {"channel": "product_ad",               "dur": 2.5, "transition": "zoom_punch",  "framing": "macro_spec",     "motion": "gentle_push_with_verified_spec"},
    "clean_desk_handoff":       {"channel": "workplace_drama",          "dur": 2.5, "transition": "cut",         "framing": "table_lock",     "motion": "static_tripod_open_right"},
    "3d_cycles_finale":         {"channel": "product_ad",               "dur": 2.2, "transition": "cut",         "framing": "endcard_3d",     "motion": "locked_0px_cycles_shadow_reflection"},
    "ots_question_hook":        {"channel": "workplace_drama",          "dur": 3.3, "transition": "cut",         "framing": "ots_synced",     "motion": "facing_actor_synced_curiosity_opener"},
    "ots_answer_reveal":        {"channel": "workplace_drama",          "dur": 3.4, "transition": "whip_right",  "framing": "ots_synced",     "motion": "reverse_180_ots_synced_reply"},
    "two_shot_payoff":          {"channel": "workplace_drama",          "dur": 3.5, "transition": "cut",         "framing": "two_shot_synced","motion": "dual_actor_upright_organic_desire"},
    "ots_synced_hook":          {"channel": "workplace_drama",          "dur": 3.3, "transition": "cut",         "framing": "ots_synced",     "motion": "on_camera_actor_synced_hook_plus_3d_pack"},
    "ots_synced_answer":        {"channel": "workplace_drama",          "dur": 3.4, "transition": "whip_right",  "framing": "ots_synced",     "motion": "reverse_ots_synced_conversational_answer"},
    "sip_reaction_payoff":      {"channel": "workplace_drama",          "dur": 3.5, "transition": "whip_left",   "framing": "ots_synced",     "motion": "real_sip_and_genuine_delight_reaction"},
    "two_shot_synced_exchange": {"channel": "workplace_drama",          "dur": 6.8, "transition": "cut",         "framing": "two_shot_synced","motion": "continuous_two_actor_link_exchange"},
    "candlestick_crash":        {"channel": "finance_doc",              "dur": 4.5, "transition": "cut",         "framing": "motion_chart",   "motion": "animated_ohlc_drawdown_callout"},
    "candlestick_surge":        {"channel": "finance_doc",              "dur": 4.0, "transition": "luma_wipe",   "framing": "motion_chart",   "motion": "animated_ohlc_breakout_callout"},
    "macro_number_slam":        {"channel": "finance_doc",              "dur": 3.0, "transition": "zoom_punch",  "framing": "typography",     "motion": "overshoot_scale_counter_slam"},
    "document_quote_card":      {"channel": "history_doc",              "dur": 4.5, "transition": "crossfade",   "framing": "archival_quote", "motion": "highlighter_sweep_with_citation"},
    "archival_map_route":       {"channel": "history_doc",              "dur": 4.5, "transition": "luma_wipe",   "framing": "topdown_map",    "motion": "animated_ink_route_waypoints"},
    "timeline_ruler_sweep":     {"channel": "history_doc",              "dur": 4.0, "transition": "cut",         "framing": "ruler_sweep",    "motion": "chronological_era_marker_slide"},
    "halftone_collage_broll":   {"channel": "news_collage",             "dur": 4.0, "transition": "whip_left",   "framing": "paper_collage",  "motion": "halftone_torn_card_stagger_flyin"},
    "headline_stack_flash":     {"channel": "news_collage",             "dur": 2.2, "transition": "flash_white", "framing": "headline_stack", "motion": "rapid_card_stack_punch"},
    "browser_ui_flyin":         {"channel": "news_collage",             "dur": 3.5, "transition": "whip_right",  "framing": "ui_card_3d",     "motion": "perspective_card_deck_reveal"},
    "fisheye_focus_callout":    {"channel": "science_explainer",        "dur": 3.5, "transition": "zoom_punch",  "framing": "fisheye_focus",  "motion": "barrel_push_yellow_box_callout"},
    "chladni_wave_field":       {"channel": "science_explainer",        "dur": 4.0, "transition": "cut",         "framing": "proc_chladni",   "motion": "nodal_harmonic_mode_sweep"},
    "oscilloscope_pulse":       {"channel": "science_explainer",        "dur": 3.5, "transition": "crossfade",   "framing": "proc_wave",      "motion": "multi_harmonic_phase_evolution"},
    "split_screen_compare":     {"channel": "science_explainer",        "dur": 3.5, "transition": "luma_wipe",   "framing": "split_compare",  "motion": "before_after_sliding_bar"},
    "seecut_punch_in":          {"channel": "news_collage",             "dur": 3.0, "transition": "cut",         "framing": "tight_jump_108", "motion": "silence_trimmed_1.08x_punch"},
    "ruler_progress_bar":       {"channel": "science_explainer",        "dur": 2.5, "transition": "cut",         "framing": "end_summary",    "motion": "precision_ruler_completion_lock"},
    "logo_vector_reveal":       {"channel": "product_ad",               "dur": 2.0, "transition": "crossfade",   "framing": "brand_seal",     "motion": "clean_silhouette_rim_wipe"},
    "mystery_cold_open":        {"channel": "dark_mystery",             "dur": 2.8, "transition": "cut",         "framing": "noir_wide",      "motion": "slow_dolly_into_locked_evidence"},
    "dossier_evidence_zoom":    {"channel": "dark_mystery",             "dur": 3.2, "transition": "zoom_punch",  "framing": "dossier_macro",  "motion": "redacted_stamp_and_photo_reveal"},
    "clue_crossfade_twist":     {"channel": "dark_mystery",             "dur": 3.4, "transition": "crossfade",   "framing": "reveal_match",   "motion": "shadow_contrast_reversal_cut"},
    "cliffhanger_freeze_cut":   {"channel": "serialized_micro_drama",   "dur": 2.4, "transition": "cut",         "framing": "cliffhanger_end","motion": "eye_line_tension_hard_cut_to_loop"},
    "psych_mirror_hook":        {"channel": "psychology_human",         "dur": 2.4, "transition": "cut",         "framing": "eye_contact_cu", "motion": "provocative_pattern_interrupt_question"},
    "stoic_monolith_quote":     {"channel": "stoic_motivation",         "dur": 3.2, "transition": "cut",         "framing": "monolith_wide",  "motion": "architectural_mist_and_type_anchor"},
    "pov_first_person_drop":    {"channel": "pov_immersion",            "dur": 3.0, "transition": "flash_white", "framing": "pov_eyeline",    "motion": "first_person_breath_and_horizon_tilt"},
    "reddit_chat_card":         {"channel": "reddit_story",             "dur": 2.8, "transition": "whip_right",  "framing": "chat_card_pop",  "motion": "kinetic_thread_bubble_stack"},
    "code_benchmark_race":      {"channel": "ai_tech_review",           "dur": 3.2, "transition": "cut",         "framing": "split_terminal", "motion": "realtime_latency_bar_sprint"},
    "asmr_macro_sizzle":        {"channel": "culinary_asmr",            "dur": 2.8, "transition": "cut",         "framing": "macro_asmr",     "motion": "close_mic_texture_and_steam"},
    "luxury_runway_drift":      {"channel": "luxury_fashion_aesthetic", "dur": 2.6, "transition": "cut",         "framing": "runway_track",   "motion": "editorial_silk_motion_blur"},
    "lore_timeline_branch":     {"channel": "gaming_anime_lore",        "dur": 3.5, "transition": "luma_wipe",   "framing": "branch_graph",   "motion": "canon_branch_split_highlight"},
    "scale_comparison_sweep":   {"channel": "travel_architecture_scale","dur": 3.4, "transition": "zoom_punch",  "framing": "aerial_scale",   "motion": "continuous_metric_elevation_zoom"},
}


def list_channels() -> list[dict[str, Any]]:
    """Return all 18 supported 100M-viral channel archetypes with defaults and rule names."""
    return [{"id": k, **v} for k, v in CHANNEL_PRESETS.items()]


def list_recipes(channel: str | None = None) -> list[dict[str, Any]]:
    """List parametric shot recipes, optionally filtered by channel type."""
    items = [{"id": k, **v} for k, v in SHOT_RECIPES.items()]
    return [r for r in items if r["channel"] == channel] if channel else items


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
        shots, t_cur = [], 0.0
        for idx, rid in enumerate(seq):
            rec = SHOT_RECIPES[rid]
            sd = round(dur - t_cur, 3) if idx == len(seq) - 1 else round(rec["dur"] * scale, 3)
            shots.append({
                "id": f"S{idx + 1:02d}", "src": f"clips/S{idx + 1:02d}.mp4", "recipe": rid, "dur": sd, "t": [round(t_cur, 3), round(t_cur + sd, 3)],
                "transition": rec["transition"], "camera_framing": rec["framing"],
                "inherit": "color_palette, camera_horizon, lighting_direction",
                "do_not_inherit": "random_background_objects, watermarks, floating_text",
                "prompt": f"{topic} | {rec['motion']}",
            })
            t_cur += sd
    return {
        "schema_version": 4, "channel": channel, "topic": topic, "title": topic,
        "aspect": asp, "size": size, "fps": preset["fps"], "duration": dur,
        "hook": hook or topic, "hook_archetype": preset["hook_archetype"], "retention_loop": preset["retention_loop"],
        "bpm_range": list(preset["bpm_range"]), "music_style": preset["music_style"], "dialogue_mode": preset["dialogue_mode"],
        "why_buy": core_thesis or f"Evidence-backed narrative turning point on {topic}",
        "core_thesis": core_thesis or f"Evidence-backed narrative turning point on {topic}",
        "sources": list(sources or []), "rules": list(preset["rules"]), "shots": shots, "disposition": "HOLD",
    }
