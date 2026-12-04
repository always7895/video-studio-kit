"""Unit tests for v2.0.0 crawler, storyboard/TTS compiler, editorial transitions, HOLD publishing & pipeline."""
import json, subprocess, tempfile, unittest, wave
from pathlib import Path
from unittest.mock import patch

from vsk.crawl import crawl_viral_trends, recommend_blueprint, score_trend_item
from vsk.pipeline import run_viral_pipeline
from vsk.publish import PLATFORM_SPECS, execute_publish_bundle, preflight_check, prepare_publish_bundle
from vsk.story import compliance_scan, generate_storyboard, synthesize_dialogue

try:
    import cv2, numpy as np
except ImportError:
    cv2 = np = None

ROOT = Path(__file__).resolve().parents[1]

def _fake_wav(path: Path, dur_s: float = 0.8) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(48000)
        w.writeframes(b"\x01\x00" * int(48000 * dur_s))

class CrawlAndStoryTests(unittest.TestCase):
    def test_score_trend_item_and_crawler_ranking(self):
        top = score_trend_item({"id": "a", "title": "Macro drink #shorts", "view_count": 120_000_000, "like_count": 3_000_000, "duration": 28, "tags": ["shorts", "asmr"]})
        low = score_trend_item({"id": "b", "title": "Slow vlog", "view_count": 50_000, "like_count": 200, "duration": 200})
        self.assertEqual(top["viral_tier"], "100M+")
        self.assertGreater(top["engagement_score"], low["engagement_score"])

        fake_stdout = json.dumps({"entries": [
            {"id": "b", "title": "Slow tea", "view_count": 50_000, "like_count": 200, "duration": 90, "tags": ["tea"]},
            {"id": "a", "title": "Fast viral macro", "view_count": 150_000_000, "like_count": 4_000_000, "duration": 29, "tags": ["asmr"]},
        ]})
        fake_proc = subprocess.CompletedProcess([], 0, stdout=fake_stdout, stderr="")
        with tempfile.TemporaryDirectory() as d:
            out_p = Path(d) / "crawl.json"
            rep = crawl_viral_trends("viral drink", limit=2, out_path=out_p, cmd_runner=lambda *a, **kw: fake_proc)
            self.assertEqual(rep["disposition"], "HOLD")
            self.assertEqual(rep["items"][0]["id"], "a")
            self.assertEqual(rep["summary"]["max_views"], 150_000_000)
            self.assertTrue(out_p.is_file())
            bp = recommend_blueprint(rep)
            self.assertIn("zoom_punch", bp["recommended_transitions"])

    def test_compliance_scan_and_drama_storyboard_continuity(self):
        hits = compliance_scan({"copy": "Instant miracle slim formula"}, forbidden_terms=["miracle", "slim"])
        self.assertEqual(len(hits), 2)
        bad_brief = {"id": "bad", "title": "Test", "forbidden_terms": ["discount"], "hook": "50% discount today"}
        with self.assertRaises(ValueError):
            generate_storyboard(bad_brief, mode="drama")

        brief = {
            "id": "demo_drama", "title": "Desk Reversal", "product_name": "Botanical Brew", "duration": 45.0,
            "hook": "Wait, who poured this?", "why_buy": "Clean taste reversal in 45s",
            "specs_cards": ["3.5g x 7 sachets", "Cold or warm water"],
            "pack": {"path": "pack.png", "box": [600, 900, 320, 480], "shadow_alpha": 0.76},
            "characters": [{"id": "C01", "voice": "zh-TW-HsiaoChenNeural"}, {"id": "C02", "voice": "zh-TW-YunJheNeural"}],
            "dialogue": [
                {"speaker": "C02", "line": "Is that specialty coffee?", "pause_before_s": 0.2},
                {"speaker": "C01", "line": "No, that is Botanical Brew.", "pause_before_s": 0.45},
                {"speaker": "C02", "line": "Send me the store link.", "pause_before_s": 0.4},
            ],
        }
        with tempfile.TemporaryDirectory() as d:
            out = generate_storyboard(brief, mode="drama", out_dir=d)
            sb = out["storyboard"]
            self.assertEqual(sb["duration"], 45.0)
            self.assertEqual(sb["shots"][-1]["transition"], "cut")
            self.assertEqual(sb["shots"][-2]["transition"], "cut")
            for f in ("storyboard.json", "STORYBOARD.md", "prompts.json", "render_manifest.json", "blockout_blender.py"):
                self.assertTrue((Path(d) / f).is_file())
            def fake_tts(text, voice, rate, raw_p):
                _fake_wav(raw_p.with_suffix(".wav"), dur_s=0.9)
            tts_rep = synthesize_dialogue(Path(d) / "storyboard.json", Path(d) / "voice", tts_runner=fake_tts)
            self.assertEqual(tts_rep["disposition"], "HOLD")
            self.assertEqual(len(tts_rep["tracks"]), 3)
            man = json.loads((Path(d) / "render_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(man["audio"]["voice"]), 3)
            # Idempotent subtitle re-run should not duplicate subtitle overlays
            synthesize_dialogue(Path(d) / "storyboard.json", Path(d) / "voice", tts_runner=fake_tts)
            man2 = json.loads((Path(d) / "render_manifest.json").read_text(encoding="utf-8"))
            subs = [t for t in man2["shots"][0].get("text", []) if t.get("kind") == "subtitle"]
            self.assertEqual(len(subs), 1)

class PublishGateTests(unittest.TestCase):
    def test_preflight_blocks_forbidden_and_long_video_and_enforces_hold_gate(self):
        with tempfile.TemporaryDirectory() as d:
            vid = Path(d) / "clip.mp4"; vid.write_bytes(b"fake_mp4_payload_for_hash")
            qa = Path(d) / "qa.json"
            qa.write_text(json.dumps({"duration_s": 30.0, "audio": {"integrated_lufs": -14.1, "true_peak_dbtp": -1.3, "synthetic_suspect": False}, "packs": [{"scale": 1.0, "jitter_px": 0.0}]}), encoding="utf-8")
            bad = preflight_check(vid, {"title": "Promo 50% off", "duration_s": 75.0}, qa_report_path=qa, forbidden_terms=["50% off"], target_platforms=["youtube"])
            self.assertFalse(bad["ok"])
            self.assertTrue(any("forbidden term" in e for e in bad["errors"]))
            self.assertTrue(any("exceeds limit" in e for e in bad["errors"]))

            meta = {"title": "Botanical Brew 30s", "description": "Clean sensory cut", "hashtags": ["asmr", "shorts"], "attribution": "Sound effects by Gravity Sound (CC BY 4.0)", "duration_s": 30.0}
            bundle = prepare_publish_bundle(vid, meta, tuple(PLATFORM_SPECS), Path(d) / "pub", qa_report_path=qa)
            self.assertEqual(bundle["disposition"], "HOLD")
            self.assertEqual(len(bundle["requests"]), 6)
            for req in bundle["requests"]:
                self.assertIn("Gravity Sound (CC BY 4.0)", req["caption"])

            bpath = Path(d) / "pub/publish_bundle.json"
            dry = execute_publish_bundle(bpath, execute=False)
            self.assertFalse(dry["executed"])
            self.assertTrue(dry["dry_run"])

            with self.assertRaises(PermissionError):
                execute_publish_bundle(bpath, execute=True, approved_by="owner", approval_sha="wrong_sha")
            with patch.dict("os.environ", {"YT_ACCESS_TOKEN": "tok_y", "X_ACCESS_TOKEN": "tok_x"}, clear=False):
                called = []
                res = execute_publish_bundle(bpath, execute=True, approved_by="owner", approval_sha=bundle["sha256"], http_client=lambda ep, **kw: called.append(ep) or {"ok": True})
                self.assertTrue(res["executed"])
                self.assertEqual(len(called), 2)

    def test_pipeline_emits_race_bundle_when_clips_missing(self):
        with tempfile.TemporaryDirectory() as d:
            brief_p = Path(d) / "brief.json"
            brief_p.write_text(json.dumps({
                "id": "smoke01", "title": "Smoke Film", "product_name": "Sparkling Citrus", "duration": 30.0,
                "drive_root": "/content/drive/MyDrive/vsk",
                "shots": [{"id": "S01", "src": "clips/S01.mp4", "dur": 30.0, "prompt": "citrus macro"}],
            }), encoding="utf-8")
            st = run_viral_pipeline(brief_p, Path(d) / "out", root=ROOT)
            self.assertEqual(st["disposition"], "HOLD")
            self.assertIn("clips/S01.mp4", st["missing_clips"])
            self.assertTrue((Path(d) / "out/cloud_race/race_manifest.json").is_file())

class MediaTransitionAndDuckingTests(unittest.TestCase):
    def setUp(self):
        if cv2 is None or np is None:
            self.skipTest("opencv/numpy not installed")

    def test_all_transitions_caption_styles_and_voice_ducking(self):
        from vsk.crawl import analyze_viral_video
        from vsk.post.engine import TRANSITIONS, _mix, apply_transition, plan_timeline, render_kinetic_text
        a = np.full((320, 180, 3), 30, dtype=np.uint8)
        b = np.full((320, 180, 3), 210, dtype=np.uint8)
        for kind in TRANSITIONS:
            mid = apply_transition(a, b, 0.5, kind)
            self.assertEqual(mid.shape, a.shape)
        sub = render_kinetic_text(a, "Subtitle test line", 0.1, kind="subtitle", size=24, anchor=0.80)
        banner = render_kinetic_text(a, "Hook line", 0.0, kind="hook_banner", size=28, anchor=0.18)
        self.assertGreater(int(sub.sum()), int(a.sum()))
        self.assertGreater(int(banner.sum()), int(a.sum()))

        plan = plan_timeline({"duration": 45.0, "shots": [{"src": "x.mp4", "dur": 42.8}, {"src": "e.mp4", "dur": 2.2}]})
        self.assertEqual(plan[-1]["end"], 1080)

        with tempfile.TemporaryDirectory() as d:
            clip = Path(d) / "clip.mp4"
            w = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (180, 320))
            for i in range(48):
                fr = np.full((320, 180, 3), 40, dtype=np.uint8)
                cv2.circle(fr, (30 + i * 2, 160), 20, (255, 255, 255), -1)
                w.write(fr)
            w.release()
            rep = analyze_viral_video(clip, ffmpeg="nonexistent_ffmpeg")
            self.assertEqual(rep["frames"], 48)
            self.assertIn("viral_score_100", rep)
            for nm in ("bgm.wav", "v1.wav"):
                _fake_wav(Path(d) / nm, 1.0)
            args, flt = _mix({"bgm": "bgm.wav", "bgm_in": 0.0, "bgm_dur": 45.0, "voice": [{"path": "v1.wav", "at": 2.0, "dur": 1.0}]}, Path(d), 1, total_dur=45.0)
            self.assertEqual(len(args), 4)
            self.assertIn("sidechaincompress", flt)
            self.assertIn("afade=t=out:st=44.15:d=0.85", flt)
