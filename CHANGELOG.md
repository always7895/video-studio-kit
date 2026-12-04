# Changelog

## 4.1.0

### Fixed
- `vsk.post.engine`: replaced integer-truncated slice crop in `_fit()` with continuous sub-pixel `cv2.warpAffine` (`BORDER_REFLECT_101`), eliminating slow-zoom cropping jitter; automatically disables `beat_snap` on `synced_on_camera` dialogue/drama timelines to prevent cumulative speech drift.
- `vsk.studio`: eliminated unverified high-score fallback in `viral_judge`, added manifest-free score cap, and wired hard vetoes (`REJECT`, `<= 69.0`) on `INV-16`, `INV-17`, and `INV-18` failures.
- `vsk.gemini_web`: enabled `blind_mode=True` by default on `build_gemini_video_judge_prompt` (removing self-reported telemetry bias and enforcing blind native accent/locale, lip-sync, camera-jitter, and origin/story scrutiny).

### Added
- `vsk.invariants`: added `INV-16` (`check_camera_stability`), `INV-17` (`check_av_lip_sync`), and `INV-18` (`check_story_and_origin_substance`), wired into `verify_all_invariants` and `gate_video`.

## 4.0.0

### Added
- `vsk.recipes`: expanded from 6 to **18 global 100M-viral channel presets** and **42 parametric shot recipes** (adding dark mystery, deep psychology, stoic motivation, POV immersion, serialized micro-drama, social confessional, AI tech teardown, culinary ASMR, longevity science, quiet luxury aesthetic, gaming/anime lore, and architectural scale), plus synced on-camera dialogue recipes.
- `vsk.studio`: Hollywood 4-act micro-screenwriter (`hollywood_screenplay`), conservatory music & mixing spec (`master_music_brief`), acoustic mastery analyzer (`score_audio_mastery`), and ruthless 10-dimension hard-veto viral judge (`viral_judge`).
- `vsk.gemini_web`: first-class `Gemini Web Chat (4 Hydrogen)` & `Gemini Web Task (4 Carbon)` prompt builders and `ego-browser` ESM runners with highest-reasoning default (`reasoning_level="high"`, selecting `思考程度 -> 高 詳盡` when shown) and CAPTCHA fail-closed enforcement (`emit_gemini_runner_mjs`, `run_gemini_web`).
- `vsk.invariants`: added `INV-15` (`check_audio_craft`) enforcing silent product showcases, foley-to-action fit, synced facing-actor speakers, and anti-pumping limits; updated `INV-07` dynamically from `CHANNEL_PRESETS`.
- `vsk.post.engine`: added smooth cinema ducking (`ratio=2.4`, `threshold=0.055`, `attack=110ms`, `release=600ms`), natural dialogue compression, raised limiter ceilings (`0.82` / `0.78`), and `clip_audio` native clip speech integration.
- `vsk.pipeline`, `vsk.__main__`, `vsk.mcp_server`: integrated v4 studio/Gemini workflows, CLI `studio`/`gemini` subcommands, and 4 new MCP tools (`15` total).

## 3.0.0

### Added
- `vsk.recipes`: 6 multi-domain channel presets (`product_ad`, `workplace_drama`, `finance_doc`, `history_doc`, `news_collage`, `science_explainer`) and 25 parametric shot recipe cards with explicit reference-inheritance specs.
- `vsk.motion`: zero-node deterministic motion-graphics renderers (`render_candlestick_clip`, `render_timeline_map_clip`, `render_collage_broll_clip`, `render_science_viz_clip`, `render_fisheye_callout_clip`), `auto_pace_cut` talking-head silence trimmer, and `export_hyperframes_html`.
- `vsk.gates`: 4-stage quality gates (`gate_plan` / `INV-14` anti-AI-slop, `gate_whitemodel` / `INV-13` 3D frustum & 2-actor screen-overlap solver, `gate_image`, `gate_video` with structured self-critique feedback).
- `vsk.jianying`: standalone JianYing/CapCut draft generator (`export_jianying_draft`, microsecond timeline JSON, `HOLD`).
- `vsk.backends`: local ecosystem probing and CPU `faster-whisper` timed caption alignment (`whisper_align_captions`).
- `vsk.mcp_server`: stdio JSON-RPC 2.0 MCP server (`vsk mcp`) exposing all studio gates, motion renderers, assembly, and `HOLD` publish prep.
- `config/channels/*.yaml` and root `SKILL.md`.

### Fixed
- `vsk.pack3d.relight_pack_3d`: extracted exact 3D bottom-contact ambient occlusion silhouette and suppressed specular reflection inside the `0..12px` contact crease, eliminating opaque Pass 3 reflection bleed over shadows (`INV-03`/`INV-05`).
- `vsk.pack3d`: blended constant-motion ease curve for hero camera orbits to avoid endpoint Hermite velocity stalls.
- `vsk.qa.engine`: excluded 5-frame editorial transition neighborhoods from `detect_cuts` baseline windows and `in_shot_jumps` comparisons.
- `vsk.post.engine`: added dynamic `width`/`height` support across `_fit`, `_segment_frames`, and `assemble_viral_film` so both `9:16` vertical and `16:9` widescreen manifests render cleanly.

## 2.1.0 & 2.0.0
- Added `vsk.pack3d` (Blender 5.2.3 Cycles CPU 4-pass & hero orbit renderer), `vsk.invariants` (`INV-01..INV-12`), `vsk.crawl`, `vsk.story`, `vsk.publish` (`HOLD` gate), and `tests/test_invariants_properties.py`.
