"""Cross-domain 18-niche viral channel presets and 43 parametric shot recipe cards (video-studio-kit)."""
from __future__ import annotations

from typing import Any

# Tuple columns: (id, name, aspect, dur_s, hook_s, shot_rng, end_s, nat, g3d, dlg_mode, hook_arch, ret_loop, bpm, music, rules, seq)
_CH_ROWS = [
    ("product_ad", "High-Conversion Product Commercial", "9:16", 30.0, 2.0, [1.5,3.0], 2.5, True, True, "silent_sensory", "sensory_macro_explosion", "match_cut_to_3d_finale", [96,118], "warm luxury acoustic-electronic commercial groove", ["no_medical_efficacy","no_unverified_claims","no_unapproved_pricing","early_and_mid_product","silent_product_showcase"], ["hook_impact","3d_pack_orbit","macro_sensory_pour","split_screen_compare","3d_cycles_finale"]),
    ("workplace_drama", "Synced OTS / Two-Shot Narrative Conversion Drama", "9:16", 45.0, 2.5, [2.4,3.8], 2.5, True, True, "synced_on_camera", "curiosity_question_conflict", "shared_anticipation_to_3d_endcard", [92,116], "luxury cafe Rhodes groove, sparse under speech, bloom in macro", ["ots_min_ratio_0.40","synced_on_camera_dialogue","silent_product_showcase","organic_why_buy","no_cheesy_cta","arcface_verified"], ["ots_synced_hook","ots_synced_answer","macro_sensory_pour","3d_pack_orbit","sip_reaction_payoff","two_shot_synced_exchange","clean_desk_handoff","3d_cycles_finale"]),
    ("finance_doc", "Financial History & Market Data Explainer", "16:9", 60.0, 2.5, [2.5,4.5], 2.5, False, False, "documentary_vo", "macro_number_shock", "systemic_cause_to_modern_mirror", [86,108], "tense minimal cello pizzicato and crisp marimba pulse", ["no_investment_advice","no_buy_sell_calls","allege_unproven_fraud","cite_official_filing_or_stat"], ["macro_number_slam","candlestick_crash","document_quote_card","candlestick_surge","ruler_progress_bar"]),
    ("history_doc", "Archival Documentary & Historical Reconstruction", "16:9", 60.0, 3.0, [3.0,5.0], 2.5, False, False, "documentary_vo", "archival_contradiction", "route_reveal_and_historical_echo", [80,102], "cinematic amber strings, warm woodwinds and brushed timpani", ["source_cited_quotes_max_40w","no_fabricated_dialogue","anonymous_or_archival_faces"], ["macro_number_slam","archival_map_route","document_quote_card","timeline_ruler_sweep","ruler_progress_bar"]),
    ("news_collage", "Fast Current-Events Editorial Collage", "9:16", 30.0, 1.8, [1.8,3.2], 2.2, False, False, "editorial_vo", "breaking_headline_collision", "evidence_card_cascade", [104,124], "crisp newsroom synth pulse with dry analog snare tick", ["cite_news_date_and_outlet","no_synthetic_defamation","require_visual_source_tag"], ["headline_stack_flash","halftone_collage_broll","fisheye_focus_callout","seecut_punch_in","ruler_progress_bar"]),
    ("science_explainer", "Procedural Visual Physics & Science Explainer", "16:9", 45.0, 2.2, [2.2,4.0], 2.5, False, False, "editorial_vo", "counterintuitive_physical_law", "harmonic_proof_convergence", [96,114], "crystalline Rhodes, harmonic bell arpeggio and clean sub bass", ["verifiable_constants_only","labeled_axes_and_units","no_medical_cures"], ["chladni_wave_field","fisheye_focus_callout","split_screen_compare","oscilloscope_pulse","ruler_progress_bar"]),
    ("dark_mystery", "Dark Cinematic Mystery & Unsolved Dossier", "9:16", 45.0, 1.6, [2.0,3.5], 2.2, False, False, "noir_narrator", "locked_room_cliffhanger", "seamless_final_clue_mirror", [84,104], "noir analog piano, subtle tape hiss, low bowed cello tension", ["verified_public_record_only","zero_gratuitous_gore","seamless_loop_cliffhanger"], ["mystery_cold_open","dossier_evidence_zoom","archival_map_route","clue_crossfade_twist","cliffhanger_freeze_cut"]),
    ("psychology_human", "Deep Psychology & Social Dynamics Breakdown", "9:16", 35.0, 1.5, [1.8,3.0], 2.0, False, False, "editorial_vo", "second_person_cognitive_bias", "behavioral_payoff_callback", [92,110], "sleek minimal lo-fi piano with brushed hi-hat pocket", ["cite_behavioral_study_or_concept","zero_medical_diagnosis","high_relatability_mirror"], ["psych_mirror_hook","headline_stack_flash","split_screen_compare","fisheye_focus_callout","seecut_punch_in"]),
    ("stoic_motivation", "Stoic Philosophy & High-Performance Aesthetics", "9:16", 30.0, 1.8, [2.2,3.5], 2.2, False, False, "cinema_monologue", "quiet_strength_inversion", "monolith_echo_cut", [78,96], "dark academia grand felt piano and sweeping warm string swell", ["accurate_historical_attribution","zero_toxic_get_rich_promises","minimal_kinetic_type"], ["stoic_monolith_quote","scale_comparison_sweep","document_quote_card","logo_vector_reveal"]),
    ("pov_immersion", "POV First-Person Historical & Cosmic Escape", "9:16", 35.0, 1.4, [2.0,3.2], 2.0, False, False, "sensory_spatial", "you_are_there_sensory_drop", "horizon_wake_loop", [86,108], "spatial cinematic ambient swell layered with real environmental foley", ["grounded_historical_or_scientific_setting","zero_hud_clutter","spatial_foley_priority"], ["pov_first_person_drop","scale_comparison_sweep","fisheye_focus_callout","cliffhanger_freeze_cut"]),
    ("serialized_micro_drama", "Serialized Multi-Episode Character Micro-Drama", "9:16", 50.0, 1.8, [2.2,3.6], 2.2, False, False, "synced_on_camera", "in_media_res_betrayal_or_secret", "cliffhanger_episode_hook", [94,116], "intimate chamber strings and modern percussive underscore", ["ots_min_ratio_0.40","synced_on_camera_dialogue","arcface_verified","episode_cliffhanger_end"], ["ots_synced_hook","ots_synced_answer","two_shot_synced_exchange","clue_crossfade_twist","cliffhanger_freeze_cut"]),
    ("reddit_story", "Kinetic Social Confessional & Internet Drama", "9:16", 45.0, 1.5, [1.8,3.0], 2.0, False, False, "conversational_storyteller", "verdict_dilemma_thread_opener", "twist_verdict_reveal", [98,118], "clean modern boom-bap lo-fi guitar with muted Rhodes chords", ["anonymize_personal_handles","zero_defamation","kinetic_beat_captions"], ["reddit_chat_card","headline_stack_flash","split_screen_compare","seecut_punch_in","cliffhanger_freeze_cut"]),
    ("ai_tech_review", "Fast AI, Code & Gadget Teardown", "16:9", 40.0, 1.6, [1.8,3.0], 2.2, False, False, "editorial_vo", "live_benchmark_inversion", "reproducible_repo_takeaway", [108,124], "crisp modern IDM marimba, tight bass pluck and analog hi-hats", ["real_measured_benchmarks_only","zero_fabricated_fps_or_scores","clear_ui_crops"], ["code_benchmark_race","browser_ui_flyin","split_screen_compare","fisheye_focus_callout","ruler_progress_bar"]),
    ("culinary_asmr", "Luxury Culinary Macro & Crisp ASMR", "9:16", 30.0, 1.2, [1.6,2.8], 2.0, False, False, "silent_sensory", "blade_crust_sizzle_drop", "cross_section_pour_finish", [90,110], "sparse warm upright bass and soft acoustic brush leaving ASMR clear", ["zero_narrator_voiceover","frame_accurate_foley","authentic_texture_physics"], ["asmr_macro_sizzle","macro_sensory_pour","split_screen_compare","clean_desk_handoff"]),
    ("health_longevity", "Evidence-Backed Longevity & Cellular Science", "9:16", 40.0, 1.8, [2.0,3.4], 2.2, False, False, "editorial_vo", "physiological_paradox_stat", "actionable_mechanism_summary", [94,112], "refined editorial strings, warm synth pad and muted pulse", ["no_medical_cures","no_before_after_efficacy","cite_peer_reviewed_mechanism"], ["macro_number_slam","chladni_wave_field","fisheye_focus_callout","ruler_progress_bar"]),
    ("luxury_fashion_aesthetic", "Quiet Luxury Editorial Runway & Craft", "9:16", 28.0, 1.2, [1.5,2.6], 2.0, False, False, "silent_sensory", "architectural_silhouette_entrance", "macro_weave_to_runway_pose", [102,116], "chic French-touch Fender Rhodes, warm analog bass and crisp snap", ["zero_price_or_discount_text","zero_narrator_voiceover","color_palette_locked"], ["luxury_runway_drift","asmr_macro_sizzle","fisheye_focus_callout","logo_vector_reveal"]),
    ("gaming_anime_lore", "Deep Worldbuilding & Frame-By-Frame Lore", "16:9", 45.0, 1.6, [1.8,3.2], 2.2, False, False, "editorial_vo", "hidden_frame_detail_circle", "timeline_paradox_click", [106,126], "orchestral taiko pulse with clean electric guitar harmonics", ["credit_source_episode_or_chapter","mark_fan_theory_vs_canon","zero_spoilers_unmarked"], ["fisheye_focus_callout","lore_timeline_branch","halftone_collage_broll","clue_crossfade_twist","cliffhanger_freeze_cut"]),
    ("travel_architecture_scale", "Architectural Scale & Hidden Earth Wonders", "9:16", 35.0, 1.5, [2.0,3.4], 2.2, False, False, "sensory_spatial", "impossible_elevation_reveal", "aerial_to_human_scale_match", [88,108], "expansive acoustic guitar harmonic, cello and gentle marimba", ["accurate_location_and_elevation","zero_oversaturated_hdr_clipping"], ["scale_comparison_sweep","archival_map_route","macro_number_slam","logo_vector_reveal"]),
]

CHANNEL_PRESETS: dict[str, dict[str, Any]] = {
    r[0]: {"name": r[1], "aspect": r[2], "size": [1080, 1920] if r[2] == "9:16" else [1920, 1080], "fps": 24, "duration_s": r[3],
           "hook_max_s": r[4], "target_shot_s": r[5], "endcard_max_s": r[6], "require_native_scale": r[7], "require_3d_grounding": r[8],
           "dialogue_mode": r[9], "hook_archetype": r[10], "retention_loop": r[11], "bpm_range": r[12], "music_style": r[13], "rules": r[14], "default_sequence": r[15]}
    for r in _CH_ROWS
}

_REC_ROWS = [
    ("hook_impact", "product_ad", 1.5, "cut", "ecu_action", "high_frame0_liquid_or_impact"),
    ("3d_pack_orbit", "product_ad", 2.0, "flash_white", "hero_3d", "blender_cycles_camera_orbit"),
    ("macro_sensory_pour", "product_ad", 3.4, "cut", "macro_pour", "fluid_swirl_and_steam"),
    ("product_spec_card", "product_ad", 2.5, "zoom_punch", "macro_spec", "gentle_push_with_verified_spec"),
    ("clean_desk_handoff", "workplace_drama", 2.5, "cut", "table_lock", "static_tripod_open_right"),
    ("3d_cycles_finale", "product_ad", 2.2, "cut", "endcard_3d", "locked_0px_cycles_shadow_reflection"),
    ("ots_question_hook", "workplace_drama", 3.3, "cut", "ots_synced", "facing_actor_synced_curiosity_opener"),
    ("ots_answer_reveal", "workplace_drama", 3.4, "whip_right", "ots_synced", "reverse_180_ots_synced_reply"),
    ("two_shot_payoff", "workplace_drama", 3.5, "cut", "two_shot_synced", "dual_actor_upright_organic_desire"),
    ("ots_synced_hook", "workplace_drama", 3.3, "cut", "ots_synced", "on_camera_actor_synced_hook_plus_3d_pack"),
    ("ots_synced_answer", "workplace_drama", 3.4, "whip_right", "ots_synced", "reverse_ots_synced_conversational_answer"),
    ("sip_reaction_payoff", "workplace_drama", 3.5, "whip_left", "ots_synced", "real_sip_and_genuine_delight_reaction"),
    ("two_shot_synced_exchange", "workplace_drama", 6.8, "cut", "two_shot_synced", "continuous_two_actor_link_exchange"),
    ("candlestick_crash", "finance_doc", 4.5, "cut", "motion_chart", "animated_ohlc_drawdown_callout"),
    ("candlestick_surge", "finance_doc", 4.0, "luma_wipe", "motion_chart", "animated_ohlc_breakout_callout"),
    ("macro_number_slam", "finance_doc", 3.0, "zoom_punch", "typography", "overshoot_scale_counter_slam"),
    ("document_quote_card", "history_doc", 4.5, "crossfade", "archival_quote", "highlighter_sweep_with_citation"),
    ("archival_map_route", "history_doc", 4.5, "luma_wipe", "topdown_map", "animated_ink_route_waypoints"),
    ("timeline_ruler_sweep", "history_doc", 4.0, "cut", "ruler_sweep", "chronological_era_marker_slide"),
    ("halftone_collage_broll", "news_collage", 4.0, "whip_left", "paper_collage", "halftone_torn_card_stagger_flyin"),
    ("headline_stack_flash", "news_collage", 2.2, "flash_white", "headline_stack", "rapid_card_stack_punch"),
    ("browser_ui_flyin", "news_collage", 3.5, "whip_right", "ui_card_3d", "perspective_card_deck_reveal"),
    ("fisheye_focus_callout", "science_explainer", 3.5, "zoom_punch", "fisheye_focus", "barrel_push_yellow_box_callout"),
    ("chladni_wave_field", "science_explainer", 4.0, "cut", "proc_chladni", "nodal_harmonic_mode_sweep"),
    ("oscilloscope_pulse", "science_explainer", 3.5, "crossfade", "proc_wave", "multi_harmonic_phase_evolution"),
    ("split_screen_compare", "science_explainer", 3.5, "luma_wipe", "split_compare", "before_after_sliding_bar"),
    ("seecut_punch_in", "news_collage", 3.0, "cut", "tight_jump_108", "silence_trimmed_1.08x_punch"),
    ("ruler_progress_bar", "science_explainer", 2.5, "cut", "end_summary", "precision_ruler_completion_lock"),
    ("logo_vector_reveal", "product_ad", 2.0, "crossfade", "brand_seal", "clean_silhouette_rim_wipe"),
    ("mystery_cold_open", "dark_mystery", 2.8, "cut", "noir_wide", "slow_dolly_into_locked_evidence"),
    ("dossier_evidence_zoom", "dark_mystery", 3.2, "zoom_punch", "dossier_macro", "redacted_stamp_and_photo_reveal"),
    ("clue_crossfade_twist", "dark_mystery", 3.4, "crossfade", "reveal_match", "shadow_contrast_reversal_cut"),
    ("cliffhanger_freeze_cut", "serialized_micro_drama", 2.4, "cut", "cliffhanger_end", "eye_line_tension_hard_cut_to_loop"),
    ("psych_mirror_hook", "psychology_human", 2.4, "cut", "eye_contact_cu", "provocative_pattern_interrupt_question"),
    ("stoic_monolith_quote", "stoic_motivation", 3.2, "cut", "monolith_wide", "architectural_mist_and_type_anchor"),
    ("pov_first_person_drop", "pov_immersion", 3.0, "flash_white", "pov_eyeline", "first_person_breath_and_horizon_tilt"),
    ("reddit_chat_card", "reddit_story", 2.8, "whip_right", "chat_card_pop", "kinetic_thread_bubble_stack"),
    ("code_benchmark_race", "ai_tech_review", 3.2, "cut", "split_terminal", "realtime_latency_bar_sprint"),
    ("asmr_macro_sizzle", "culinary_asmr", 2.8, "cut", "macro_asmr", "close_mic_texture_and_steam"),
    ("luxury_runway_drift", "luxury_fashion_aesthetic", 2.6, "cut", "runway_track", "editorial_silk_motion_blur"),
    ("lore_timeline_branch", "gaming_anime_lore", 3.5, "luma_wipe", "branch_graph", "canon_branch_split_highlight"),
    ("scale_comparison_sweep", "travel_architecture_scale", 3.4, "zoom_punch", "aerial_scale", "continuous_metric_elevation_zoom"),
]

SHOT_RECIPES: dict[str, dict[str, Any]] = {r[0]: {"channel": r[1], "dur": r[2], "transition": r[3], "framing": r[4], "motion": r[5]} for r in _REC_ROWS}
list_channels = lambda: [{"id": k, **v} for k, v in CHANNEL_PRESETS.items()]
list_recipes = lambda channel=None: [r for r in ({"id": k, **v} for k, v in SHOT_RECIPES.items()) if channel is None or r["channel"] == channel]

def compile_channel_brief(channel: str, topic: str, *, hook: str | None = None, core_thesis: str | None = None, duration_s: float | None = None, aspect: str | None = None, sources: list[str] | None = None, shot_overrides: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Compile a structured multi-channel brief with reference-binding and invariant contracts."""
    if channel not in CHANNEL_PRESETS: raise ValueError(f"Unknown channel '{channel}'; choose from {sorted(CHANNEL_PRESETS)}")
    preset = CHANNEL_PRESETS[channel]; dur = float(duration_s or preset["duration_s"]); asp = aspect or preset["aspect"]
    size = [1080, 1920] if asp == "9:16" else ([1920, 1080] if asp == "16:9" else list(preset["size"])); seq = preset["default_sequence"]
    if shot_overrides: shots = list(shot_overrides)
    else:
        scale = dur / max(0.1, sum(SHOT_RECIPES[rid]["dur"] for rid in seq)); shots, t_cur = [], 0.0
        for idx, rid in enumerate(seq):
            rec = SHOT_RECIPES[rid]; sd = round(dur - t_cur, 3) if idx == len(seq) - 1 else round(rec["dur"] * scale, 3)
            shots.append({"id": f"S{idx + 1:02d}", "src": f"clips/S{idx + 1:02d}.mp4", "recipe": rid, "dur": sd, "t": [round(t_cur, 3), round(t_cur + sd, 3)],
                          "transition": rec["transition"], "camera_framing": rec["framing"], "inherit": "color_palette, camera_horizon, lighting_direction",
                          "do_not_inherit": "random_background_objects, watermarks, floating_text", "prompt": f"{topic} | {rec['motion']}"}); t_cur += sd
    return {"schema_version": 4, "channel": channel, "topic": topic, "title": topic, "aspect": asp, "size": size, "fps": preset["fps"], "duration": dur,
            "hook": hook or topic, "hook_archetype": preset["hook_archetype"], "retention_loop": preset["retention_loop"], "bpm_range": list(preset["bpm_range"]),
            "music_style": preset["music_style"], "dialogue_mode": preset["dialogue_mode"], "why_buy": core_thesis or f"Evidence-backed narrative turning point on {topic}",
            "core_thesis": core_thesis or f"Evidence-backed narrative turning point on {topic}", "sources": list(sources or []), "rules": list(preset["rules"]), "shots": shots, "disposition": "HOLD"}
