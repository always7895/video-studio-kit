# Third-party notices

video-studio-kit is MIT licensed (see LICENSE). It bundles no model weights, no
ComfyUI source and no custom-node source. The scripts under `setup/` fetch third-party
software and weights from their upstream owners; each remains under its own licence.
You are responsible for reading and accepting the terms before you download or use them.

## Ecosystem inspirations & optional interop integrations (v3.0.0)

`video-studio-kit` implements clean, self-contained Python engines and thin adapters compatible
with concepts and formats from open-source studio projects:

| Concept / Format Adapter | Licence | Upstream Reference |
|---|---|---|
| Camera frustum probe (`INV-13`) & 4-layer anti-slop (`INV-14`) | MIT | alchaincyf/seedance-skill, alchaincyf/tramstop-skill |
| Multi-shot recipe cards & JianYing microsecond draft JSON | MIT / GPL-3.0 | Vincentwei1021/video-shotcraft, GuanYixuan/pyJianYingDraft |
| HTML declarative composition export (`export_hyperframes_html`) | Apache-2.0 / MIT | heygen-com/hyperframes, remotion-dev/skills |
| Halftone editorial collage B-roll, Chladni & fisheye motion | MIT | pyang5166/gbro-collage-broll, vibe-motion/skills |
| Auto-cut silence trimming, self-critique QA & MCP tooling | MIT | YeJe-cpu/SeeCut, ffroliva/gflow-cli, robbietilton/Editroom |
| Word/phrase timestamp alignment (`vsk.backends.whisper_align_captions`) | MIT | SYSTRAN/faster-whisper |

## Software installed by `setup/install_comfyui.py`

| Component | Licence | Source |
|---|---|---|
| ComfyUI v0.46.0 | GPL-3.0 | https://github.com/Comfy-Org/ComfyUI |
| ComfyUI-Inpaint-CropAndStitch | GPL-3.0 | https://github.com/lquesada/ComfyUI-Inpaint-CropAndStitch |
| ComfyUI Nvidia VFX nodes (Nvidia_RTX_Nodes_ComfyUI) | Apache-2.0 | https://github.com/Comfy-Org/ComfyUI_Nvidia_VFX_Nodes |

## Python dependencies

| Package | Licence |
|---|---|
| PyYAML, pytest, edge-tts (viral extra) | MIT / LGPL-3.0 |
| numpy (qa extra), faster-whisper (optional) | BSD-3-Clause / MIT |
| opencv-python-headless (qa extra), Pillow (qa extra) | Apache-2.0 / HPND |
| insightface (qa extra) | MIT for code; `buffalo_l` weights are non-commercial research use per InsightFace |

All downstream generated deliverables and publish bundles default strictly to `HOLD`.
