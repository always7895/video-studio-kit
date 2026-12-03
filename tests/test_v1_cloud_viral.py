"""Unit tests for v1.0.0 cloud racing, grounded pack assembly, kinetic text and viral audit (HOLD)."""
import json, os, shutil, subprocess, tempfile, unittest, wave
from pathlib import Path
from unittest.mock import patch
import cv2, numpy as np
from vsk.cloud import GPUS, build_race_bundle, detect_gpu_tier
from vsk.core import ConfigError
from vsk.post.engine import _fit, _mix, apply_reveal, detect_beats, grounded_pack_composite, pack_layers, plan_timeline, render_kinetic_text
from vsk.qa.engine import viral_audit
from vsk.race_worker import claim_lock, run_graph

ROOT = Path(__file__).resolve().parents[1]

class CloudRaceTests(unittest.TestCase):
    def test_all_five_gpus_accepted_including_t4_and_l4(self):
        self.assertEqual(detect_gpu_tier("NVIDIA H100 80GB HBM3", 80)["tier"], "S")
        self.assertEqual(detect_gpu_tier("NVIDIA RTX PRO 6000 G4", 96)["tier"], "S")
        self.assertEqual(detect_gpu_tier("NVIDIA A100-SXM4-40GB", 40)["tier"], "S")
        b = detect_gpu_tier("NVIDIA L4", 22.5)
        c = detect_gpu_tier("Tesla T4", 15.0)
        self.assertEqual((b["tier"], b["wan_size"]), ("B", [544, 960]))
        self.assertEqual((c["tier"], c["wan_size"], c["comfy_args"]), ("C", [480, 864], ["--lowvram", "--dont-upcast-attention"]))

    def test_build_race_bundle_emits_notebook_and_manifest(self):
        spec = {"job": "pilot_a", "shots": [{"id": "s01", "prompt": "pour", "image": "s01.png"},
                                             {"id": "s02", "prompt": "turn", "image": "a.png", "last_image": "b.png"}]}
        with tempfile.TemporaryDirectory() as d:
            res = build_race_bundle(d, spec, "/content/drive/MyDrive/vsk", GPUS, root=ROOT)
            self.assertEqual(res["disposition"], "HOLD")
            for f in ("race_manifest.json", "race_worker.py", "race_worker.ipynb", "download_models.py", "install_comfyui.py"):
                self.assertTrue((Path(d) / f).is_file())
            nb = json.loads((Path(d) / "race_worker.ipynb").read_text(encoding="utf-8"))
            self.assertEqual(nb["metadata"]["accelerator"], "GPU")
            with self.assertRaises(FileExistsError):
                build_race_bundle(d, spec, "/content/drive/MyDrive/vsk", GPUS, root=ROOT)
        with self.assertRaises(ConfigError), tempfile.TemporaryDirectory() as d:
            build_race_bundle(d, spec, "/tmp/not_drive", GPUS, root=ROOT)

    def test_atomic_lock_winner_takes_once(self):
        with tempfile.TemporaryDirectory() as d:
            j = Path(d)
            self.assertTrue(claim_lock(j, {"gpu": "T4"}))
            self.assertFalse(claim_lock(j, {"gpu": "H100"}))

    def test_run_graph_ignores_input_and_temp_outputs(self):
        hist = {"p1": {"status": {"completed": True}, "outputs": {
            "1": {"videos": [{"filename": "in_c000.mp4", "subfolder": "", "type": "input"}]},
            "2": {"videos": [{"filename": "tmp.mp4", "subfolder": "", "type": "temp"}]},
            "81": {"videos": [{"filename": "out_x2.mp4", "subfolder": "vsk_race", "type": "output"}]},
        }}}
        with patch("vsk.race_worker.api", side_effect=[{"prompt_id": "p1"}, hist, {}]):
            self.assertEqual(run_graph({}, Path("/comfy")), [Path("/comfy/output/vsk_race/out_x2.mp4")])

class ViralPostAndQATests(unittest.TestCase):
    def test_grounded_pack_scale_and_shadow_enforced(self):
        bg = np.full((400, 400, 3), 200, dtype=np.uint8)
        pack = np.zeros((100, 80, 4), dtype=np.uint8)
        pack[10:90, 10:70] = (40, 180, 90, 255)
        out = grounded_pack_composite(bg, pack, (150, 200, 80, 100))
        self.assertLess(int(out[305, 190].mean()), 200)  # cast shadow darkens floor below pack
        # Dark background + white contaminated semi-transparent rim must not produce white halo
        dark = np.full((400, 400, 3), 18, dtype=np.uint8)
        halo_pack = np.zeros((100, 80, 4), dtype=np.uint8)
        halo_pack[10:90, 10:70] = (20, 40, 120, 255)
        halo_pack[9, 10:70] = (255, 255, 255, 140)
        layers = pack_layers(dark, halo_pack, (150, 200, 80, 100))
        self.assertLess(int(layers["rgb"][9, 40].max()), 150)  # rim decontaminated from white
        self.assertIsNotNone(layers["refl"])  # subtle tabletop reflection generated
        with self.assertRaises(ValueError):
            grounded_pack_composite(bg, pack, (10, 10, 81, 101))  # scale > 1.0 refused

    def test_zoom_end_crop_x_and_mix_fades(self):
        fr = np.zeros((1920, 1080, 3), dtype=np.uint8)
        fr[:, :30] = (0, 0, 255)  # left edge marker
        panned = _fit(fr, zoom=1.1, crop_x=1.0)
        self.assertEqual(int(panned[:, :10, 2].max()), 0)  # right-biased crop excludes left edge marker
        with tempfile.TemporaryDirectory() as d:
            w = Path(d) / "a.wav"; w.write_bytes(b"0")
            args, flt = _mix({"bgm": "a.wav", "bgm_in": 10.0, "bgm_dur": 30.0, "foley": [{"path": "a.wav", "at": 1.0, "dur": 1.0}]}, Path(d), 1)
            self.assertEqual(len(args), 4)
            self.assertIn("afade=t=out:st=29.15:d=0.85", flt)
            self.assertIn("highpass=f=45", flt)

    def test_render_kinetic_text_and_timeline_guards(self):
        img = np.zeros((640, 360, 3), dtype=np.uint8)
        rendered = render_kinetic_text(img, "Spec Card Line", t=0.12, kind="pop")
        self.assertGreater(int(rendered.sum()), 0)
        shots = [{"src": "x.mp4", "dur": 2.5} for _ in range(11)]
        plan = plan_timeline({"shots": shots, "endcard": {"image": "e.png", "dur": 2.5}})
        self.assertEqual(plan[-1]["end"] - plan[0]["start"], 720)
        with self.assertRaises(ValueError):
            plan_timeline({"shots": [{"src": "x.mp4", "dur": 27.0}], "endcard": {"image": "e.png", "dur": 3.0}})
        with self.assertRaises(ValueError):
            plan_timeline({"shots": [{"src": "x.mp4", "dur": 30.0, "speed": 0.5}]})

    def test_viral_audit_detects_synthetic_sine_and_static_tail(self):
        with tempfile.TemporaryDirectory() as d:
            vid = Path(d) / "synth.avi"
            vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 24.0, (270, 480))
            rng = np.random.default_rng(0)
            for k in range(72):
                fr = rng.integers(0, 255, (480, 270, 3), dtype=np.uint8) if k < 10 else np.zeros((480, 270, 3), dtype=np.uint8)
                vw.write(fr)
            vw.release()
            rep = viral_audit(vid, out_dir=Path(d) / "qa")
            self.assertEqual(rep["disposition"], "HOLD")
            self.assertIn("resolution", rep["flags"])
            self.assertIn("duration", rep["flags"])
            self.assertTrue((Path(d) / "qa/qa_report.json").is_file())
            self.assertIn("frame0.png", rep["artifacts"])
            if exe := shutil.which("ffmpeg"):
                wav, mp4 = Path(d) / "sine.wav", Path(d) / "av.mp4"
                t = np.linspace(0, 2.0, 32000, endpoint=False)
                pcm = (np.sin(2 * np.pi * 440.0 * t) * 16000).astype(np.int16)
                with wave.open(str(wav), "wb") as w:
                    w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(pcm.tobytes())
                subprocess.run([exe, "-v", "error", "-y", "-i", str(vid), "-i", str(wav), "-c:v", "libx264", "-c:a", "aac", "-shortest", str(mp4)], check=True)
                from vsk.qa.engine import audio_metrics
                self.assertTrue(audio_metrics(mp4, exe)["synthetic_suspect"])

    def test_apply_reveal_and_detect_beats(self):
        fr = np.full((240, 135, 3), 140, dtype=np.uint8)
        cv2.rectangle(fr, (30, 40), (105, 190), (20, 120, 230), -1)
        for m in ("wireframe", "clay"):
            rev = apply_reveal(fr, 0.5, m)
            self.assertEqual((rev.shape, rev.dtype), (fr.shape, np.uint8))
            self.assertGreater(int(np.abs(rev.astype(int) - fr.astype(int)).sum()), 0)
        if exe := shutil.which("ffmpeg"):
            with tempfile.TemporaryDirectory() as d:
                wav, sr = Path(d) / "beats.wav", 16000
                t = np.arange(sr * 3, dtype=np.float32) / sr
                sig = sum(np.exp(-40 * np.maximum(0, t - b)) * (t >= b) * np.sin(2 * np.pi * 110 * t) for b in (0.3, 0.9, 1.5, 2.1, 2.7))
                with wave.open(str(wav), "wb") as w:
                    w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes((np.clip(sig, -1, 1) * 28000).astype(np.int16).tobytes())
                self.assertGreaterEqual(len(detect_beats(wav, start_s=0.0, dur=3.0, ffmpeg=exe)), 4)
