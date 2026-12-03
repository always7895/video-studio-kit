# video-studio-kit v2.0.0

End-to-end short-video automation kit for compliant multi-platform trend crawling, automated storyboard + Edge-TTS + CPU Blender blockout, 5-GPU Colab racing with RelayVSR x2 upscaling, 9:16 transitions & ducked voice mixing, and SHA-gated multi-platform publishing (`HOLD`).

## Key Capabilities
- **Multi-Platform Trend Crawler & Analyzer (`vsk.crawl`)**: `vsk crawl search` and `vsk crawl analyze` gather public metadata (`yt-dlp` / oEmbed without bypassing logins or CAPTCHAs), measure real frame-0 energy, cut cadence, BPM, and distill a 100-point viral blueprint.
- **Automated Storyboard, Blender Blockout & TTS (`vsk.story`)**: `vsk story plan|tts` compiles compliant 30s sensory or 45-60s conversion-drama storyboards, enforces forbidden/unknown scans, emits CPU Blender Workbench scripts, and synthesizes locked per-speaker voice tracks with dynamic bottom subtitles.
- **Pinned Offline Graphs & 5-GPU Colab Race (`vsk.core`, `vsk.cloud`)**: `vsk doctor`, `vsk build <project>`, and `vsk cloud race` emit pinned ComfyUI `v0.47.0` graphs and 5-GPU (`H100`/`G4`/`A100`/`L4`/`T4`) race notebooks.
- **Editorial 9:16 Assembly (`vsk.post.engine`)**: flexible duration (`30s` / `45s` / `60s`), 8 editorial transitions (`whip_left`, `whip_right`, `zoom_punch`, `flash_white`, `luma_wipe`, `crossfade`, `dip_black`, `cut`), grounded native-pixel pack overlays (`scale <= 1.0`, `0.00 px` jitter), and sidechain-ducked BGM + voice mastered to `-14 LUFS`.
- **QA & SHA-Gated Publishing (`vsk.qa`, `vsk.publish`, `vsk.pipeline`)**: `vsk qa viral`, `vsk publish prepare|send`, and one-shot `vsk run` produce `HOLD` bundles for YouTube Shorts, Instagram Reels, TikTok, LINE VOOM, X, and Threads. Live upload refuses unless explicit approval matches exact file SHA-256.

## Quick Start
```bash
pip install -e .[qa,post,viral,test]
pytest -q
python -m vsk doctor
python -m vsk run brief.yaml --out /tmp/vsk_out --tts
```
