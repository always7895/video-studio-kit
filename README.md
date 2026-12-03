# video-studio-kit v1.0.0

Config-driven studio toolkit for pinned ComfyUI graphs, 5-GPU Colab racing with adaptive fallback and cloud RelayVSR x2 upscaling, 9:16 post-production assembly, and advisory QA (`HOLD`).

## Key Capabilities
- **Pinned Offline Configuration (`vsk.core`)**: `vsk doctor`, `vsk projects`, and `vsk build <project>` materialize and SHA-256 verify ComfyUI API graphs (`wan22_ti2v_5b`, `pika_h3`, `pika_h3_fl2va`, `ltx25_distilled`, `relayvsr_x2`) pinned to ComfyUI `v0.47.0` without contacting any service.
- **Colab Pro+ 5-GPU Race (`vsk cloud race`)**: emits a self-contained bundle + Colab notebook targeting `H100`, `G4`, `A100`, `L4`, and `T4` simultaneously. First runtime to win the atomic Drive lock renders the batch (`T4`/`L4` adapt cleanly to Wan 2.2 TI2V 5B with chunked RelayVSR x2 + Real-ESRGAN fallback); losers exit cleanly.
- **Viral 9:16 Assembly (`vsk post assemble`)**: composes 1080x1920 24 fps 30 s films from a JSON manifest with grounded native-pixel pack overlays (`scale <= 1.0`, `0.00 px` jitter, rim light + dual-layer AO/cast shadow), safe-margin kinetic text, optional `librosa` beat snapping, real BGM + foley mastered to `-14 LUFS`, and a `<= 2.5 s` endcard.
- **Advisory QA (`vsk qa viral`, `vsk qa calibrate-face`)**: screens format, cuts, reused segments, frame-0 energy, static tails, pack scale/jitter, loudness, and spectral anti-synthesis signals; exports contact sheets and always marks outputs `HOLD` for human review.

## Quick Start
```bash
pip install -e .[qa,post,test]
pytest -q
python -m vsk doctor
python setup/download_models.py --dry-run
```
