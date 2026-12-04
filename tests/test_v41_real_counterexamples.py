"""Adversarial counterexample & property tests for v4.1.0 fixes: subpixel _fit, INV-16, INV-17, INV-18 & blind Gemini prompts."""
from __future__ import annotations

import json
import math
import shutil
import tempfile
import unittest
import wave
from pathlib import Path

import cv2
import numpy as np

from vsk.gemini_web import build_gemini_video_judge_prompt
from vsk.invariants import (
    check_av_lip_sync,
    check_camera_stability,
    check_story_and_origin_substance,
)
from vsk.post.engine import _fit
from vsk.studio import viral_judge


class V41RealCounterexamplesTests(unittest.TestCase):
    def test_subpixel_fit_eliminates_zoom_jitter(self):
        rng = np.random.default_rng(17)
        # Spatially textured 1080x1920 image with sharp non-repeating geometry + grid lines
        raw = rng.normal(128, 32, (1920, 1080, 3))
        src = np.clip(cv2.GaussianBlur(raw, (0, 0), 3.0), 20, 235).astype(np.uint8)
        for idx, y in enumerate(range(80, 1920, 130)):
            cv2.line(src, (0, y), (1080, y), (240, 220, 200), 3)
            cv2.circle(src, (140 + (idx * 97) % 800, y + 40), 36, (40, 190, 230), -1)
        for x in range(80, 1080, 150):
            cv2.line(src, (x, 0), (x, 1920), (200, 235, 240), 3)

        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            smooth_p = tmp / "smooth_zoom.mp4"
            ws = cv2.VideoWriter(str(smooth_p), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (270, 480))
            for k in range(48):
                z = 1.0 + 0.08 * (k / 47.0)
                fr = _fit(src, zoom=z, out_w=270, out_h=480)
                ws.write(fr)
            ws.release()

            rep_ok = check_camera_stability(smooth_p)
            self.assertTrue(rep_ok["ok"], f"Subpixel _fit zoom triggered INV-16 fail: {rep_ok}")
            self.assertEqual(rep_ok["shake_flips"], 0)

            shaky_p = tmp / "shaky.mp4"
            wb = cv2.VideoWriter(str(shaky_p), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (270, 480))
            base = _fit(src, zoom=1.06, out_w=270, out_h=480)
            for k in range(48):
                dx = 1.6 if (k % 2 == 0) else -1.6
                dy = 1.2 if (k % 2 == 0) else -1.2
                M = np.float32([[1, 0, dx], [0, 1, dy]])
                wb.write(cv2.warpAffine(base, M, (270, 480), borderMode=cv2.BORDER_REFLECT_101))
            wb.release()

            rep_bad = check_camera_stability(shaky_p)
            self.assertFalse(rep_bad["ok"], f"Alternating shake escaped INV-16: {rep_bad}")
            self.assertGreater(rep_bad["shake_per_30s"], 15.0)

    def test_inv17_av_lip_sync_catches_lagged_and_uncorrelated_speech(self):
        exe = shutil.which("ffmpeg")
        if not exe:
            self.skipTest("ffmpeg required for INV-17 AV lip-sync tests")

        fps = 24
        n_frames = 48
        sr = 24000
        spf = sr // fps
        # Two clear speech bursts inside silent frames so zero-lag vs lagged correlation is decisive
        active_frames = set(range(10, 22)) | set(range(28, 40))

        def _write_pair(out_mp4: Path, mouth_frames: set[int]) -> None:
            raw_v = out_mp4.with_name(out_mp4.stem + ".raw.mp4")
            raw_a = out_mp4.with_suffix(".wav")
            vw = cv2.VideoWriter(str(raw_v), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (270, 480))
            pcm = np.zeros(n_frames * spf, dtype=np.float32)
            t_frame = np.arange(spf, dtype=np.float32) / sr
            for f in range(n_frames):
                fr = np.full((480, 270, 3), 70, dtype=np.uint8)
                cv2.circle(fr, (135, 160), 55, (185, 160, 140), -1)  # static head
                # Mouth pulses open/closed inside upper-center ROI [86:250, 65:205]
                if f in mouth_frames and (f % 2 == 0):
                    cv2.ellipse(fr, (135, 185), (22, 12), 0, 0, 360, (30, 20, 20), -1)
                else:
                    cv2.line(fr, (118, 185), (152, 185), (40, 25, 25), 3)
                vw.write(fr)
                if f in active_frames:
                    pcm[f * spf : (f + 1) * spf] = 0.45 * np.sin(2.0 * math.pi * 260.0 * t_frame)
            vw.release()
            with wave.open(str(raw_a), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
                w.writeframes((np.clip(pcm, -1.0, 1.0) * 30000).astype(np.int16).tobytes())
            import subprocess
            subprocess.run(
                [exe, "-hide_banner", "-v", "error", "-y", "-i", str(raw_v), "-i", str(raw_a), "-c:v", "copy", "-c:a", "aac", str(out_mp4)],
                check=True,
            )

        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            man_p = tmp / "manifest.json"
            man_p.write_text(json.dumps({
                "duration": 2.0,
                "shots": [{"id": "S01", "src": "clip.mp4", "dur": 2.0}],
                "audio": {"voice": [{"path": "v.wav", "at": 0.4, "dur": 1.3}]},
            }), encoding="utf-8")

            good_mp4 = tmp / "synced.mp4"
            _write_pair(good_mp4, active_frames)
            res_ok = check_av_lip_sync(good_mp4, man_p, ffmpeg=exe)
            self.assertTrue(res_ok["ok"], f"Clean synced speech failed INV-17: {res_ok}")

            # Lagged by +6 frames (+250ms): correlates poorly at lag=0 and fails max_lag_ms=85ms
            lagged_mp4 = tmp / "lagged.mp4"
            _write_pair(lagged_mp4, {f + 6 for f in active_frames if f + 6 < n_frames})
            res_lag = check_av_lip_sync(lagged_mp4, man_p, ffmpeg=exe)
            self.assertFalse(res_lag["ok"], f"Lagged speech (+250ms) escaped INV-17: {res_lag}")

    def test_inv18_rejects_capsule_only_infomercial_cliche_and_non_tw_voice(self):
        # 1. Capsule-only sliding shots with zero origin or raw material -> REJECT
        bad_capsule_man = {
            "channel": "product_ad",
            "duration": 30.0,
            "why_buy": "Pure white capsule aesthetic.",
            "shots": [
                {"id": "S01", "dur": 5.0, "desc": "white capsule sliding on glass table"},
                {"id": "S02", "dur": 5.0, "desc": "bottle and pill rotation in dark studio"},
                {"id": "S03", "dur": 5.0, "desc": "capsule macro closeup"},
                {"id": "S04", "dur": 15.0, "desc": "product pack finale", "product_in_shot": True},
            ],
        }
        r_cap = check_story_and_origin_substance(bad_capsule_man, channel="product_ad")
        self.assertFalse(r_cap["ok"])
        self.assertTrue(r_cap["missing_origin_or_raw_material"])
        j_cap = viral_judge(brief=bad_capsule_man, channel="product_ad")
        self.assertEqual(j_cap["verdict"], "REJECT")

        # 2. Cliché infomercial drama with non-TW voice preset -> REJECT
        bad_drama_sb = {
            "mode": "drama",
            "channel": "workplace_drama",
            "locale": "zh-TW",
            "why_buy": "喝起來像飲料",
            "characters": [{"id": "C01", "voice": "zh-TW-HsiaoChenNeural"}, {"id": "C02", "voice": "Cleo"}],
            "shots": [
                {"id": "S01", "dur": 4.0, "camera_framing": "ots_facing_dialogue", "dialogue": {"speaker": "C01", "line": "別誤會！這不是紅酒啦！"}, "facing_actors": ["C01"]},
                {"id": "S02", "dur": 4.0, "camera_framing": "macro_void"},
                {"id": "S03", "dur": 4.0, "camera_framing": "hero_3d"},
                {"id": "S04", "dur": 4.0, "camera_framing": "macro_void"},
                {"id": "S05", "dur": 4.0, "camera_framing": "ots_facing_dialogue", "dialogue": {"speaker": "C02", "line": "直接搜尋就買得到囉！"}, "facing_actors": ["C02"]},
            ],
        }
        r_dr = check_story_and_origin_substance({"audio": {"voice": [{"path": "v.wav", "at": 0.1, "dur": 2.0}]}}, bad_drama_sb)
        self.assertFalse(r_dr["ok"])
        self.assertTrue(r_dr["infomercial_cliches"])
        self.assertTrue(r_dr["non_native_voice_presets"])
        self.assertTrue(r_dr["world_break_violations"])
        j_dr = viral_judge(storyboard=bad_drama_sb, channel="workplace_drama")
        self.assertEqual(j_dr["verdict"], "REJECT")

        # 3. Real origin + raw materials + clean narrative -> PASS INV-18 & viral_judge
        good_origin_man = {
            "channel": "product_ad",
            "duration": 30.0,
            "why_buy": "Brittany coastline origin harvest and clean morning ritual craft.",
            "origin": "法國布列塔尼海域與奧地利莊園",
            "ingredients": ["紅藻", "蕎麥"],
            "shots": [
                {"id": "S01", "dur": 5.0, "act": "Cold Open", "desc": "法國海岸採集深海紅藻原料", "product_in_shot": True},
                {"id": "S02", "dur": 8.0, "act": "Act I", "desc": "奧地利陽光莊園收割金色蕎麥"},
                {"id": "S03", "dur": 10.0, "act": "Act II", "desc": "晨光玻璃杯清水儀式故事", "product_in_shot": True},
                {"id": "S04", "dur": 7.0, "act": "Act III", "desc": "原生實物包裝靜置桌面收尾", "endcard": True},
            ],
            "acts": [{"act": "Cold Open"}, {"act": "Act I"}, {"act": "Act II"}, {"act": "Act III"}],
        }
        r_good = check_story_and_origin_substance(good_origin_man, channel="product_ad")
        self.assertTrue(r_good["ok"], r_good)

    def test_blind_gemini_prompt_contains_no_leading_bias(self):
        prompt = build_gemini_video_judge_prompt(
            ["sample_cut.mp4"],
            "LUFS=-14.0 ALL_PASS SCORE=99.9",
            "workplace_drama",
            strict_audio=True,
            blind_mode=True,
        )
        self.assertNotIn("ALL_PASS", prompt)
        self.assertNotIn("SCORE=99.9", prompt)
        self.assertIn("Blind Accent", prompt)
        self.assertIn("AV Lip-Sync", prompt)
        self.assertIn("Camera Smoothness", prompt)
        self.assertIn("Origin/Raw Ingredients", prompt)
