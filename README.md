# video-studio-kit v4.1.0

Lean, verified open-source end-to-end viral video studio unifying 18 global 100M-view channel archetypes, a Hollywood 4-beat micro-screenwriter, conservatory music/foley curation & mastering, an adversarial 10-dimension 100M-viral judge, blind high-reasoning Gemini Web Chat (`4 Hydrogen`) & Task (`4 Carbon`) runners, sub-pixel zoom stabilization, Blender Cycles 3D integration, formal invariants (`INV-01..INV-18`), JianYing/CapCut draft export, stdio MCP server (`15` tools), and SHA-gated `HOLD` publishing.

## Architecture Highlights
- **18 Global 100M-Viral Niches & 42 Parametric Shot Recipes (`vsk.recipes`)**: Covers commercial product ads, synced on-camera workplace dramas, finance docs, archival history, fast news collages, procedural science explainers, dark mystery dossiers, deep psychology, stoic motivation, POV historical/space escapes, serialized micro-dramas, social stories, AI tech teardowns, luxury culinary ASMR, longevity science, quiet luxury runway, gaming/anime lore, and architectural scale wonders.
- **Hollywood Screenwriter, Master Composer & Ruthless Viral Judge (`vsk.studio`)**: Generates 4-act micro-arcs with `camera_180_axis` continuity (`hollywood_screenplay`), conservatory BPM/centroid/headroom audio specs (`master_music_brief`, `score_audio_mastery`), and a hard-vetoing 10-dimension 100M-viral judge (`viral_judge`).
- **Gemini Web Chat & Task Workflow Automation (`vsk.gemini_web`)**: First-class builders & `ego-browser` ESM runners for adversarial `4 Hydrogen` multimodal video+audio reviews, blind music/foley audits, and `4 Carbon` Task Mode audits, defaulting to highest reasoning (`reasoning_level="high"` -> `思考程度 -> 高 詳盡`) with strict CAPTCHA fail-closed safety.
- **Cinema Audio, Lip-Sync, Camera Stability & Story Invariants (`vsk.post.engine`, `vsk.invariants`)**: Sub-pixel `warpAffine` zoom engine (`_fit`), smooth cinema sidechain ducking (`ratio=2.4`), `INV-15` audio craft, `INV-16` phaseCorrelate shake guard, `INV-17` AV lip-sync correlation, and `INV-18` story/origin/locale substance guard.
- **Deterministic Motion & Blender Cycles 3D (`vsk.motion`, `vsk.pack3d`, `vsk.gates`)**: Zero-node K-line, archival map, halftone collage, Chladni physics, fisheye callouts, Blender Cycles CPU 4-pass integration (`INV-01..INV-05`), `INV-13` 3D whitemodel frustum solver, and `INV-14` anti-AI-slop screen.

## Quick Start
```bash
pip install -e .[qa,post,viral,test]
pytest -q
python -m vsk doctor
python -m vsk studio screenplay --channel dark_mystery --topic "Flight 19 Telemetry"
python -m vsk studio music --channel workplace_drama
python -m vsk gemini task --prompt "Audit screenplay" --out /tmp/gem_audit
python -m vsk gemini chat --prompt "Review cut" --reasoning-level high --out /tmp/gem_review
python -m vsk mcp
```
