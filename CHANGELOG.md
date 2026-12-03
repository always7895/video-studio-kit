# Changelog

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
