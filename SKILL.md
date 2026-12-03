---
name: video-studio-kit
description: End-to-end multi-channel viral video automation studio (commercial ads, OTS dramas, finance/history documentaries, editorial news collages, procedural science explainers) with 4-gate verification, Blender Cycles 3D integration, JianYing drafts, and HOLD governance.
metadata:
  version: "3.0.0"
---

# video-studio-kit v3.0.0 Workflow

Always operate strictly in four sequential gates before emitting final deliverables (all outputs remain `HOLD`):

1. **Gate 0 (`gate plan`)**: Compile brief via `vsk.recipes.compile_channel_brief(channel, topic, ...)` with explicit `inherit` / `do_not_inherit` reference bindings. Verify hook speed (`<= 2.0s`), verified sources/quotes, NFKC compliance (`INV-11`), and anti-AI-slop four-layer screening (`INV-14`).
2. **Gate 1 (`gate whitemodel`)**: Solve camera frustum, subject framing, ground clearance, and 2-actor projection overlap (`INV-13`) BEFORE rendering images or video. Measure exact camera distances/lenses directly from the solved geometry.
3. **Gate 2 (`gate image`)**: Generate or render deterministic stills/motion graphics (`vsk.motion`), verify resolution, sharpness, exposure, ArcFace identity match (`>= 0.65` frontal, `>= 0.58` oblique), and unobstructed 3D product placement zones BEFORE spending video generation credits.
4. **Gate 3 (`gate video` + Self-Critique)**: Composite real Blender Cycles 3D passes (`vsk.pack3d`), assemble multi-aspect (`9:16` / `16:9`) edits with `-14 LUFS` sidechain ducking and clean O-1 BGM (`vsk.post.engine`), prove `INV-01..INV-12` (`0.00px` pack shift, `0` halo, matching MTF sharpness, contact AO shadow), export editable JianYing drafts (`vsk.jianying`), and emit `HOLD` dry-run publish bundles (`vsk.publish`).
