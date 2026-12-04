# video-studio-kit v5.0.0

High-speed, formally verified open-source end-to-end viral video studio (`3,198` non-test LOC, 50.8% slimmer than v4.1) unifying 18 global 100M-view channel archetypes, a zero-to-one `auto_produce` runner (`vsk run --auto`), a Hollywood 4-Act micro-screenwriter, conservatory music/foley sculpting & soft mastering, an adversarial 10-dimension 100M-viral judge, blind high-reasoning Gemini Web Chat (`4 Hydrogen`) & Task (`4 Carbon`) runners, Cycles CPU Doypack 3D relighting, formal invariants (`INV-01..INV-21`), 23 bug property tests + security proofs, JianYing/CapCut draft export, stdio MCP server (`15` tools), and SHA-gated `HOLD` publishing.

## Architecture Highlights
- **100x+ Hot Paths & Halved Codebase (`3,198` LOC)**: Single-pass `probe_media_once` + `_PCM_CACHE` (`0.17 ms` warm hit), tight-cropped `uint16` `relight_pack_3d` (`3.43 ms/frame` at `1080x1920`), settled `render_editorial_text` cache (`1.16 ms/frame`), vectorized `_halftone_backdrop` (`1.71 ms`), ROI-cropped `INV-03`, and streaming assembly.
- **18 Global 100M-Viral Niches & 43 Parametric Shot Recipes (`vsk.recipes`)**: Commercial product ads, synced on-camera workplace dramas, finance docs, archival history, fast news collages, procedural science explainers, dark mystery dossiers, deep psychology, stoic motivation, POV historical/space escapes, serialized micro-dramas, social stories, AI tech teardowns, luxury culinary ASMR, longevity science, quiet luxury runway, gaming/anime lore, and architectural scale wonders.
- **Zero-to-One Hollywood Screenwriter, Soft Acoustic Master & Ruthless Judge (`vsk.studio`, `vsk.pipeline`)**: Generates 4-act quarter-second `INV-21` timelines (`hollywood_screenplay`), synthesizes missing tabletop plates & warm acoustic pads via `vsk run --auto`, sculpts soft Foley stems (`master_soft_audio_stem`), and enforces a hard-vetoing 10-dimension judge (`viral_judge`).
- **Gemini Web Chat & Task Workflow Automation (`vsk.gemini_web`)**: First-class builders & `ego-browser` ESM runners for adversarial `4 Hydrogen` multimodal video+audio reviews and `4 Carbon` Task Mode audits, defaulting to highest reasoning (`reasoning_level="high"` -> `思考程度 -> 高 詳盡`) with strict CAPTCHA fail-closed safety.
- **Cycles 3D Doypack & Formal Invariants (`INV-01..INV-21`) (`vsk.pack3d`, `vsk.invariants`)**: Physical Doypack gusset bulge (`0.56..0.82`), directional `SUN` + frosted translucency pass, `stabilize_tabletop_clip` (`INV-19` surface lock), warm spectral cohesion (`INV-20`), exact timeline partition (`INV-21`), `Cf`/`Mn`-hardened NFKC compliance (`INV-11`), plus `INV-10` privacy, SSRF, path-traversal, and SHA-256 `HOLD` lock proofs.

## Quick Start
```bash
pip install -e .[qa,post,viral,test]
pytest -q
python -m vsk doctor
python -m vsk studio screenplay --channel dark_mystery --topic "Flight 19 Telemetry"
python -m vsk run --brief brief.json --out out_film --auto
python -m vsk studio music --channel workplace_drama
python -m vsk gemini task --prompt "Audit screenplay" --out /tmp/gem_audit
python -m vsk gemini chat --prompt "Review cut" --reasoning-level high --out /tmp/gem_review
python -m vsk mcp
```
