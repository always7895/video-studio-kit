"""Tests for video-studio-kit v4.0.0: 18 viral niches, Hollywood screenwriter, audio mastery, strict judge, Gemini Web runners & MCP."""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from vsk.gemini_web import (
    build_gemini_carbon_audit_prompt,
    build_gemini_music_audit_prompt,
    build_gemini_screenplay_task,
    build_gemini_video_judge_prompt,
    emit_gemini_runner_mjs,
    run_gemini_web,
)
from vsk.mcp_server import handle_rpc_request
from vsk.pipeline import run_viral_pipeline
from vsk.recipes import list_channels, list_recipes
from vsk.studio import hollywood_screenplay, master_music_brief, viral_judge

try:
    import numpy as np
except ImportError:
    np = None


class V4StudioMasterTests(unittest.TestCase):
    def test_18_niches_and_hollywood_screenplay_across_domains(self):
        chans = list_channels()
        self.assertEqual(len(chans), 18)
        self.assertGreaterEqual(len(list_recipes()), 40)

        for ch in ("workplace_drama", "dark_mystery", "psychology_human", "ai_tech_review", "culinary_asmr", "luxury_fashion_aesthetic"):
            sp = hollywood_screenplay(ch, f"Sample {ch} Episode", product_name="Botanical Brew" if ch == "workplace_drama" else None)
            self.assertEqual(sp["disposition"], "HOLD")
            self.assertEqual(len(sp["acts"]), 4)
            self.assertTrue(sp["why_watch"] and sp["why_share"])
            if ch == "workplace_drama":
                self.assertEqual(sp["dialogue_mode"], "synced_on_camera")
                macro_shots = [s for s in sp["shots"] if str(s.get("camera_framing", "")).startswith("macro") or str(s.get("camera_framing", "")) in ("hero_3d", "table_lock", "endcard_3d")]
                for ms in macro_shots:
                    self.assertIsNone(ms.get("dialogue"))

    def test_master_music_brief_and_viral_judge_vetoes(self):
        mb = master_music_brief("culinary_asmr", duration_s=30.0)
        self.assertEqual(mb["target_lufs"], -14.0)
        self.assertEqual(mb["dynamic_curve"]["cinema_sidechain"]["ratio"], 2.4)

        # Judge rejects missing citations on finance_doc or AI slop cliches
        bad_fin = hollywood_screenplay("finance_doc", "1929 Liquidity Crash", sources=[])
        j_bad = viral_judge(brief=bad_fin, channel="finance_doc")
        self.assertEqual(j_bad["verdict"], "REJECT")
        self.assertLessEqual(j_bad["overall_100"], 74.0)

        # Judge approves well-formed screenplay with citations & 0 slop
        good_hist = hollywood_screenplay(
            "history_doc", "Silk Road Ledger", hook="A 9th-century receipt rewrote trade routes",
            thesis="Primary customs tallies prove direct East-West credit clearing.", sources=["Dunhuang MS 1908"],
        )
        j_ok = viral_judge(brief=good_hist, channel="history_doc")
        self.assertEqual(j_ok["verdict"], "APPROVE_CANDIDATE", j_ok)
        self.assertGreaterEqual(j_ok["overall_100"], 90.0)

    def test_score_audio_mastery_with_pcm_if_available(self):
        exe = shutil.which("ffmpeg")
        if np is None or not exe:
            self.skipTest("numpy and ffmpeg required for score_audio_mastery")
        from vsk.studio import score_audio_mastery

        sr = 16000
        t = np.arange(sr * 5, dtype=np.float32) / sr
        rng = np.random.default_rng(11)
        # Broadband acoustic chord groove at 100 BPM (0.6s beat period) so spectral_entropy >> 0.30
        beat_env = 0.45 + 0.55 * np.exp(-((t % 0.6) / 0.14))
        chords = sum((0.18 / k) * np.sin(2 * math.pi * f * k * t) for f in (196.0, 246.94, 293.66, 369.99) for k in range(1, 7))
        organic = beat_env * (chords + rng.normal(0.0, 0.08, t.shape).astype(np.float32))
        with tempfile.TemporaryDirectory() as d:
            ok_wav, gapped_wav = Path(d) / "ok.wav", Path(d) / "gap.wav"
            for p, arr in ((ok_wav, organic),):
                with wave.open(str(p), "wb") as w:
                    w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
                    w.writeframes((np.clip(arr, -1, 1) * 28000).astype(np.int16).tobytes())
            res_ok = score_audio_mastery(ok_wav, channel="workplace_drama", ffmpeg=exe)
            self.assertTrue(res_ok["ok"], res_ok)
            self.assertGreaterEqual(res_ok["score_100"], 82.0)

            bad = organic.copy()
            bad[int(sr * 2.0) : int(sr * 2.4)] *= 0.05
            with wave.open(str(gapped_wav), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
                w.writeframes((np.clip(bad, -1, 1) * 28000).astype(np.int16).tobytes())
            res_bad = score_audio_mastery(gapped_wav, channel="workplace_drama", ffmpeg=exe)
            self.assertFalse(res_bad["ok"])

    def test_gemini_web_runners_captcha_fail_closed_pipeline_and_mcp(self):
        p_sp = build_gemini_screenplay_task({"channel": "dark_mystery", "topic": "Signal Zero", "duration": 45})
        p_mu = build_gemini_music_audit_prompt(["track_a.wav", "track_b.wav"], "workplace_drama")
        p_vd = build_gemini_video_judge_prompt(["cut_v4.mp4"], "lufs=-14.0", "workplace_drama", strict_audio=True)
        p_cb = build_gemini_carbon_audit_prompt("Release Audit", "Summary payload")
        for s in (p_sp, p_mu, p_vd, p_cb):
            self.assertTrue(len(s) > 40)

        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            mjs = emit_gemini_runner_mjs(tmp / "run.mjs", mode="task", prompt=p_sp, out_md=tmp / "rep.md")
            src = mjs.read_text(encoding="utf-8")
            self.assertIn("4 Carbon", src)
            self.assertIn("CAPTCHA_BLOCKED", src)
            self.assertIn('const REASONING_LEVEL = "high";', src)
            self.assertIn("思考程度", src)
            self.assertIn("詳盡", src)

            dry = run_gemini_web(mode="chat", prompt=p_vd, out_dir=tmp / "gem_dry", dry_run=True)
            self.assertEqual(dry["verdict"], "DRY_RUN_READY")
            self.assertEqual(dry["reasoning_level"], "high")
            self.assertTrue(Path(dry["runner_mjs"]).is_file())
            chat_src = Path(dry["runner_mjs"]).read_text(encoding="utf-8")
            self.assertIn('const REASONING_LEVEL = "high";', chat_src)
            self.assertIn("思考程度", chat_src)
            with self.assertRaises(ValueError):
                emit_gemini_runner_mjs(tmp / "bad.mjs", mode="chat", reasoning_level="invalid", prompt=p_vd, out_md=tmp / "bad.md")

            with patch("vsk.gemini_web.shutil.which", return_value="ego-browser"):
                with self.assertRaises(PermissionError):
                    run_gemini_web(
                        mode="chat", prompt=p_vd, out_dir=tmp / "gem_cap", dry_run=False,
                        cmd_runner=lambda *a, **kw: subprocess.CompletedProcess([], 1, stdout="", stderr="Error: CAPTCHA_BLOCKED /sorry/"),
                    )

            # End-to-end zero-shot brief through run_viral_pipeline
            brief_p = tmp / "zero_brief.json"
            brief_p.write_text(json.dumps({
                "id": "myst01", "channel": "dark_mystery", "topic": "Submarine Cable 1971",
                "hook": "At 03:14 UTC the transatlantic line went completely quiet.",
                "core_thesis": "Declassified logbooks show how repair crews mapped the abyssal fault.",
                "sources": ["Naval Archive Log 1971"], "drive_root": "/content/drive/MyDrive/vsk",
            }), encoding="utf-8")
            st = run_viral_pipeline(brief_p, tmp / "pipe_out", root=Path(__file__).resolve().parents[1])
            self.assertEqual(st["disposition"], "HOLD")
            self.assertEqual(st["channel"], "dark_mystery")
            self.assertTrue((tmp / "pipe_out/music_brief.json").is_file())
            self.assertTrue((tmp / "pipe_out/judge_report.json").is_file())
            self.assertTrue((tmp / "pipe_out/gemini_web/gemini_task_runner.mjs").is_file())

            # MCP dispatch for new v4 tools
            r1 = handle_rpc_request({"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "vsk_hollywood_screenplay", "arguments": {"channel": "stoic_motivation", "topic": "Dawn Discipline"}}})
            self.assertEqual(json.loads(r1["result"]["content"][0]["text"])["channel"], "stoic_motivation")
            r2 = handle_rpc_request({"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "vsk_music_master", "arguments": {"channel": "culinary_asmr"}}})
            self.assertIn("bpm_range", json.loads(r2["result"]["content"][0]["text"]))
            r3 = handle_rpc_request({"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "vsk_gemini_workflow", "arguments": {"mode": "task", "out_dir": str(tmp / "mcp_gem"), "dry_run": True}}})
            self.assertEqual(json.loads(r3["result"]["content"][0]["text"])["verdict"], "DRY_RUN_READY")
