"""Unit & integration tests for video-studio-kit v3.0.0 cross-channel recipes, motion, gates, JianYing, backends & MCP."""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
import wave
from pathlib import Path

import cv2
import numpy as np

from vsk.backends import probe_local_backends
from vsk.gates import gate_image, gate_plan, gate_video, gate_whitemodel
from vsk.jianying import export_jianying_draft
from vsk.mcp_server import handle_rpc_request
from vsk.motion import (
    export_hyperframes_html,
    render_candlestick_clip,
    render_collage_broll_clip,
    render_fisheye_callout_clip,
    render_science_viz_clip,
    render_timeline_map_clip,
)
from vsk.post.engine import assemble_viral_film
from vsk.recipes import compile_channel_brief, list_channels, list_recipes

ROOT = Path(__file__).resolve().parents[1]


def _wav(path: Path, dur_s: float = 4.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        t = np.arange(int(16000 * dur_s), dtype=np.float32) / 16000.0
        pcm = (0.25 * np.sin(2 * np.pi * 220 * t) * 28000).astype(np.int16)
        w.writeframes(pcm.tobytes())


class V3StudioTests(unittest.TestCase):
    def test_recipes_channels_and_brief_compiler(self):
        chans = list_channels()
        self.assertEqual(len(chans), 18)
        self.assertGreaterEqual(len(list_recipes()), 40)
        brief = compile_channel_brief("finance_doc", "1929 Liquidity Shock", sources=["Federal Reserve Bulletin 1929"])
        self.assertEqual(brief["disposition"], "HOLD")
        self.assertTrue(gate_plan(brief)["ok"])
        self.assertTrue(gate_whitemodel(brief)["ok"])

    def test_motion_renderers_hyperframes_jianying_and_mcp(self):
        exe = shutil.which("ffmpeg")
        if not exe:
            self.skipTest("ffmpeg required for v3 motion render tests")
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            ohlc = [[100 + k, 108 + k, 96 + k, 104 + k] if k < 4 else [110 - k * 4, 112 - k * 4, 85 - k * 5, 88 - k * 5] for k in range(8)]
            p1 = render_candlestick_clip(ohlc, tmp / "candle.mp4", size=(640, 360), dur_s=1.0, ffmpeg=exe)
            p2 = render_timeline_map_clip([(0.15, 0.6, "Vienna"), (0.5, 0.4, "Zurich"), (0.85, 0.5, "London")], [1929, 1933, 1938], tmp / "map.mp4", quote="Liquidity vanished within forty-eight hours.", quote_source="Bank Ledger, 1931", size=(640, 360), dur_s=1.0, ffmpeg=exe)
            p3 = render_collage_broll_clip("Rate Decision Day", ["Point A", "Point B"], tmp / "collage.mp4", size=(360, 640), dur_s=1.0, ffmpeg=exe)
            p4 = render_science_viz_clip("Chladni Plate Mode", "n=3, m=5", tmp / "sci.mp4", mode="chladni", size=(640, 360), dur_s=1.0, ffmpeg=exe)
            img = np.full((360, 640, 3), 90, dtype=np.uint8)
            cv2.circle(img, (320, 180), 40, (200, 180, 60), -1)
            p5 = render_fisheye_callout_clip(img, (0.5, 0.5), "Peak Inflection", tmp / "fish.mp4", size=(360, 640), dur_s=1.0, ffmpeg=exe)
            for p in (p1, p2, p3, p4, p5):
                self.assertTrue(p.is_file() and p.stat().st_size > 2000)

            # Gate 2 image test
            img_p = tmp / "still.png"
            rng = np.random.default_rng(7)
            tex = np.clip(rng.normal(128, 12, (720, 720, 3)), 20, 235).astype(np.uint8)
            cv2.rectangle(tex, (100, 100), (300, 300), (220, 60, 40), 4)
            cv2.imwrite(str(img_p), tex)
            g2 = gate_image(img_p, min_wh=(720, 720), reserved_box=(400, 400, 160, 160))
            self.assertTrue(g2["ok"], g2)

            # 16:9 multi-shot assembly + JianYing draft + Gate 3 + HyperFrames HTML
            _wav(tmp / "bgm.wav", dur_s=3.5)
            man_p = tmp / "man.json"
            man_p.write_text(json.dumps({
                "width": 640, "height": 360, "duration": 2.0, "beat_snap": False,
                "shots": [
                    {"id": "S01", "src": "candle.mp4", "dur": 1.0, "in": 0.0, "transition": "cut"},
                    {"id": "S02", "src": "map.mp4", "dur": 1.0, "in": 0.0, "transition": "crossfade", "transition_frames": 3},
                ],
                "audio": {"bgm": "bgm.wav", "bgm_in": 0.0, "bgm_dur": 2.0},
            }), encoding="utf-8")
            out_v = tmp / "out_169.mp4"
            rep = assemble_viral_film(man_p, out_v, ffmpeg=exe, preset="ultrafast")
            self.assertEqual((rep["width"], rep["height"], rep["frames"]), (640, 360, 48))
            jy = export_jianying_draft(man_p, tmp / "jy_draft", draft_name="demo_169")
            self.assertEqual(jy["disposition"], "HOLD")
            self.assertTrue((tmp / "jy_draft/draft_content.json").is_file())
            hf = export_hyperframes_html(compile_channel_brief("history_doc", "Salt Route", sources=["Archive"]), tmp / "hf")
            self.assertTrue(hf.is_file())
            gv = gate_video(out_v, ffmpeg=exe)
            self.assertTrue(gv["ok"], gv)

    def test_backends_and_mcp_server_dispatch(self):
        b = probe_local_backends()
        self.assertIn("binaries", b)
        self.assertEqual(b["disposition"], "HOLD")
        init = handle_rpc_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        from vsk import __version__
        self.assertEqual(init["result"]["serverInfo"]["version"], __version__)
        lst = handle_rpc_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        self.assertGreaterEqual(len(lst["result"]["tools"]), 15)
        rcp = handle_rpc_request({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "vsk_list_recipes", "arguments": {"channel": "science_explainer"}}})
        data = json.loads(rcp["result"]["content"][0]["text"])
        self.assertGreaterEqual(len(data["recipes"]), 3)
