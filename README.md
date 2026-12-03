# video-studio-kit v3.0.0

Lean, verified open-source studio automation suite unifying multi-channel viral recipes (`product_ad`, `workplace_drama`, `finance_doc`, `history_doc`, `news_collage`, `science_explainer`), deterministic motion-graphics & physics renderers, Blender Cycles 3D physical product integration, four-gate geometric/semantic verification (`INV-01..INV-14`), JianYing/CapCut draft export, stdio MCP server, and SHA-gated `HOLD` publishing.

## Architecture Highlights
- **Shot Recipes & Channel Presets (`vsk.recipes`)**: 6 channel archetypes and 25 parametric shot recipe cards with `inherit` / `do_not_inherit` reference contracts.
- **Deterministic Motion & Procedural Engine (`vsk.motion`)**: Dark-terminal candlestick K-line charts, archival map-route & ruler timelines, halftone paper-collage B-roll, Chladni/wave physics visualizations, fisheye zoom callouts, `SeeCut`-style silence-trimmed punch cuts (`auto_pace_cut`), and HyperFrames HTML export.
- **Blender Cycles 3D Grounding (`vsk.pack3d`)**: CPU Cycles 4-pass integration (curved pouches, dual boxes, angled boxes), physical contact AO crease + specular reflection separation, dynamic normal-mapped relighting, camera-orbit heroes, and `scale <= 1.0` enforcement.
- **Four-Gate Engineering & Formal Invariants (`vsk.gates`, `vsk.invariants`)**: Pre-render 3D whitemodel frustum & 2-actor overlap solver (`INV-13`), 4-layer anti-AI-slop & channel rule gate (`INV-14`), image sharpness/ArcFace/landing-zone check, NFKC compliance scan (`INV-11`), `phaseCorrelate` shift proof (`INV-02`), 12px halo ring check (`INV-03`), MTF sharpness match (`INV-04`), O-1 audio continuity (`INV-06`), and multi-frame cut/jump detection (`INV-08`).
- **Ecosystem Interop (`vsk.jianying`, `vsk.backends`, `vsk.mcp_server`)**: Zero-dependency JianYing/CapCut multi-track JSON draft export, local runtime discovery (`ffmpeg`, `blender`, `yt-dlp`, `gflow`, `ego-browser`, `hyperframes`, `faster-whisper`), word-timed caption alignment, and JSON-RPC 2.0 MCP server (`vsk mcp`).

## Quick Start
```bash
pip install -e .[qa,post,viral,test]
pytest -q
python -m vsk doctor
python -m vsk recipes --channel finance_doc
python -m vsk motion collage --title "Market Inflection" --out /tmp/collage.mp4
python -m vsk mcp
```
