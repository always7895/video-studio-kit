"""Deterministic property-based and adversarial counterexample proofs for INV-01 through INV-12."""
from __future__ import annotations

import math
import random
import shutil
import tempfile
import unittest
import wave
from pathlib import Path

import cv2
import numpy as np

from vsk.invariants import (
    check_audio_craft,
    check_bgm_o1_continuity,
    check_compliance_nfkc,
    check_drama_continuity,
    check_early_and_mid_product,
    check_native_scale,
    check_pack_3d_grounding,
    check_pack_measured_shift,
    check_pack_ring_halo,
    check_pack_sharpness_ratio,
    check_public_repo_privacy,
    nfkc_normalize,
)
from vsk.pack3d import pack3d_fast_passes, relight_pack_3d
from vsk.post.engine import TRANSITIONS, apply_transition
from vsk.qa.cuts import detect_cuts, frame_diffs, freeze_runs, in_shot_jumps
from vsk.qa.dup import is_half_rate

ROOT = Path(__file__).resolve().parents[1]


def _make_textured_table(rng: random.Random, h: int = 360, w: int = 240, base: int = 125) -> np.ndarray:
    nr = np.random.default_rng(rng.randint(1, 99999))
    tex = nr.normal(base, 14.0, (h, w, 3))
    bg = cv2.GaussianBlur(np.clip(tex, 15, 235).astype(np.uint8), (0, 0), 1.4)
    return bg


def _make_pack_rgba(rng: random.Random, w: int = 96, h: int = 136) -> np.ndarray:
    im = np.zeros((h, w, 4), dtype=np.uint8)
    col = (rng.randint(40, 210), rng.randint(40, 210), rng.randint(40, 210), 255)
    im[4 : h - 4, 4 : w - 4] = col
    cv2.putText(im, "BRAND", (10, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20, 255), 2, cv2.LINE_AA)
    return im


def _write_pcm_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(samples, -1.0, 1.0) * 28000.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


class InvariantPropertyProofTests(unittest.TestCase):
    def test_inv01_native_scale_property_50_trials(self):
        rng = random.Random(202601)
        for _ in range(50):
            sw, sh = rng.randint(360, 800), rng.randint(460, 960)
            s = rng.uniform(0.55, 1.0)
            bw, bh = int(sw * s), int(sh * s)
            self.assertTrue(check_native_scale((sw, sh), (10, 10, bw, bh))["ok"])
            # Counterexample: upscaled box > 1.0 must ALWAYS fail
            bad_w = sw + rng.randint(2, 60)
            self.assertFalse(check_native_scale((sw, sh), (10, 10, bad_w, bh))["ok"])
            # Counterexample C6: sub-350px cutout must fail even at scale <= 1.0
            self.assertFalse(check_native_scale((330, 480), (10, 10, 300, 440))["ok"])

    def test_inv02_pack_measured_shift_rejects_dy_slide_counterexample(self):
        rng = random.Random(202602)
        for trial in range(15):
            bg = _make_textured_table(rng)
            pk = _make_pack_rgba(rng)
            box = (70, 140, 88, 124)
            passes = pack3d_fast_passes(bg, pk, box)
            locked = [relight_pack_3d(bg, passes, bg_ref_bgr=bg, grain_seed=100 + trial) for _ in range(8)]
            res_ok = check_pack_measured_shift(locked, box, max_shift_px=0.30)
            self.assertTrue(res_ok["ok"], f"Locked 3D shifted unexpectedly: {res_ok}")
            # Reproduce Counterexample C2: dy = -20px animated slide must fail even if metadata lies
            slid = []
            for k in range(8):
                sh_box = (box[0], box[1] - (8 - k) * 2, box[2], box[3])
                p2 = pack3d_fast_passes(bg, pk, sh_box)
                slid.append(relight_pack_3d(bg, p2, bg_ref_bgr=bg))
            res_bad = check_pack_measured_shift(slid, (box[0], box[1] - 18, box[2], box[3] + 20), max_shift_px=0.30)
            self.assertFalse(res_bad["ok"], f"Slide counterexample escaped: {res_bad}")
        # OpenCV even-parity ROI (400x614) with 0.03-luma H264 jitter must measure <= 0.05px after self-bias removal
        rng_np = np.random.default_rng(4242)
        ev_f0 = rng_np.integers(40, 210, (660, 440, 3), dtype=np.uint8)
        ev_f1 = np.clip(ev_f0.astype(np.int16) + rng_np.integers(-1, 2, (660, 440, 3)), 0, 255).astype(np.uint8)
        res_ev = check_pack_measured_shift([ev_f0, ev_f1], (10, 10, 400, 614), max_shift_px=0.30)
        self.assertTrue(res_ev["ok"] and res_ev["max_shift_px"] <= 0.05, f"Even-parity phaseCorrelate self-bias: {res_ev}")

    def test_inv03_ring_halo_detector_rejects_bright_12px_fringe(self):
        bg = np.full((320, 240, 3), 38, dtype=np.uint8)
        pk = np.zeros((120, 80, 4), dtype=np.uint8)
        pk[8:112, 8:72] = (50, 110, 75, 255)
        box = (80, 100, 80, 120)
        passes = pack3d_fast_passes(bg, pk, box, shadow_alpha=0.55)
        alpha_full = passes["pack_rgba"][..., 3]
        clean = [relight_pack_3d(bg, passes, bg_ref_bgr=bg, match_sharpness=False) for _ in range(5)]
        self.assertTrue(check_pack_ring_halo(clean, alpha_full)["ok"])
        # Inject bright 4px x 48px exterior fringe strip inside the 12px ring across 4 frames
        halos = []
        for fr in clean:
            bad = fr.copy()
            bad[110:158, 82:86] = (240, 240, 240)
            halos.append(bad)
        res_halo = check_pack_ring_halo(halos, alpha_full)
        self.assertFalse(res_halo["ok"], f"Injected white fringe escaped INV-03: {res_halo}")
        # Natural bright streak present in untouched bg_ref_bgr passes, while newly injected fringe fails
        nat_bg = bg.copy()
        nat_bg[110:158, 72:77] = (230, 230, 230)
        p_nat = pack3d_fast_passes(nat_bg, pk, box, shadow_alpha=0.55)
        nat_fr = [relight_pack_3d(nat_bg, p_nat, bg_ref_bgr=nat_bg, match_sharpness=False) for _ in range(4)]
        self.assertTrue(check_pack_ring_halo(nat_fr, p_nat["pack_rgba"][..., 3], bg_ref_bgr=nat_bg)["ok"])
        nat_bad = [f.copy() for f in nat_fr]
        for f in nat_bad:
            f[110:158, 82:86] = (240, 240, 240)
        self.assertFalse(check_pack_ring_halo(nat_bad, p_nat["pack_rgba"][..., 3], bg_ref_bgr=nat_bg)["ok"])
        # Saturated blue box with yuv420p chroma spillover at 1-2px perimeter passes INV-03, while 4px wide fringe fails
        pk_blue = np.zeros((120, 80, 4), dtype=np.uint8)
        pk_blue[8:112, 8:72] = (210, 45, 25, 255)
        p_blue = pack3d_fast_passes(bg, pk_blue, box, shadow_alpha=0.55)
        comp_blue = relight_pack_3d(bg, p_blue, bg_ref_bgr=bg, match_sharpness=False)
        comp_420 = cv2.cvtColor(cv2.cvtColor(comp_blue, cv2.COLOR_BGR2YUV_I420), cv2.COLOR_YUV2BGR_I420)
        self.assertTrue(check_pack_ring_halo([comp_420] * 4, p_blue["pack_rgba"][..., 3], bg_ref_bgr=bg)["ok"])
        wide_chr = [comp_420.copy() for _ in range(4)]
        for f in wide_chr:
            f[110:158, 81:86] = (200, 90, 220)
        self.assertFalse(check_pack_ring_halo(wide_chr, p_blue["pack_rgba"][..., 3], bg_ref_bgr=bg)["ok"])
        # Sunlit high-contrast striped tabletop background passes when bg_ref_bgr is supplied, while injected white halo still fails
        sunlit_bg = bg.copy()
        for sy in range(95, 225, 16):
            sunlit_bg[sy : sy + 6, 40:200] = (145, 165, 185)
        p_sun = pack3d_fast_passes(sunlit_bg, pk, box, shadow_alpha=0.55)
        sun_fr = [relight_pack_3d(sunlit_bg, p_sun, bg_ref_bgr=sunlit_bg, match_sharpness=False) for _ in range(4)]
        self.assertTrue(check_pack_ring_halo(sun_fr, p_sun["pack_rgba"][..., 3], bg_ref_bgr=sunlit_bg)["ok"])
        sun_halo = [np.clip(f.astype(np.int16), 0, 255).astype(np.uint8) for f in sun_fr]
        for f in sun_halo:
            f[110:158, 82:86] = np.clip(f[110:158, 82:86].astype(np.int16) + 60, 0, 255).astype(np.uint8)
        self.assertFalse(check_pack_ring_halo(sun_halo, p_sun["pack_rgba"][..., 3], bg_ref_bgr=sunlit_bg)["ok"])

    def test_inv04_sharpness_and_inv05_3d_grounding_property_trials(self):
        rng = random.Random(202604)
        for _ in range(20):
            bg = _make_textured_table(rng, base=140)
            pk = _make_pack_rgba(rng)
            box = (72, 130, 88, 124)
            passes = pack3d_fast_passes(bg, pk, box, form_factor="stand_pouch", key_dir=(0.6, -0.5), shadow_alpha=0.68)
            comp = relight_pack_3d(bg, passes, bg_ref_bgr=bg)
            g = check_pack_3d_grounding(comp, box, key_dir=(0.6, -0.5), pack_meta=passes["meta"])
            self.assertTrue(g["ok"], f"Grounded 3D failed INV-05: {g}")
            # Counterexample C1: flat 2d_sticker provenance with zero shadow must fail INV-05
            flat = bg.copy()
            flat[130:254, 72:160] = cv2.resize(pk[..., :3], (88, 124))
            g_bad = check_pack_3d_grounding(flat, box, key_dir=(0.6, -0.5), pack_meta={"mode": "2d_sticker"})
            self.assertFalse(g_bad["ok"])
            # Counterexample C3: razor-sharp grid texture over blurred tabletop -> high ratio caught
            blur_bg = cv2.GaussianBlur(bg, (0, 0), 4.0)
            sharp_sticker = blur_bg.copy()
            pat = np.indices((124, 88)).sum(axis=0) % 2 * 200
            sharp_sticker[130:254, 72:160] = np.stack([pat, pat, pat], axis=-1).astype(np.uint8)
            sh_bad = check_pack_sharpness_ratio(sharp_sticker, box, max_ratio=3.0)
            self.assertFalse(sh_bad["ok"], f"Sharp sticker over blurry table escaped INV-04: {sh_bad}")
        # Shallow-DOF blurred tabletop with 3D MTF match passes INV-04 cleanly while crisp C3 sticker fails
        dof_bg = cv2.GaussianBlur(_make_textured_table(random.Random(77), base=130), (0, 0), 1.0)
        pk_hi = _make_pack_rgba(random.Random(78))
        p_dof = pack3d_fast_passes(dof_bg, pk_hi, (72, 130, 88, 124), form_factor="stand_pouch")
        comp_dof = relight_pack_3d(dof_bg, p_dof, bg_ref_bgr=dof_bg)
        self.assertTrue(check_pack_sharpness_ratio(comp_dof, (72, 130, 88, 124), p_dof["pack_rgba"][130:254, 72:160, 3], max_ratio=3.0)["ok"])
        # Highlighted center-lit tabletop (IN6 studio spot) passes INV-05 with bg_ref_bgr, while flat C1 sticker still fails
        spot_bg = _make_textured_table(random.Random(79), base=78)
        spot_bg[240:285, 65:165] = np.clip(spot_bg[240:285, 65:165].astype(np.int16) + 28, 0, 255).astype(np.uint8)
        p_sp = pack3d_fast_passes(spot_bg, pk_hi, (72, 130, 88, 124), form_factor="stand_pouch", shadow_alpha=0.72)
        c_sp = relight_pack_3d(spot_bg, p_sp, bg_ref_bgr=spot_bg)
        self.assertTrue(check_pack_3d_grounding(c_sp, (72, 130, 88, 124), pack_meta=p_sp["meta"], bg_ref_bgr=spot_bg)["ok"])
        flat_sp = spot_bg.copy()
        flat_sp[130:254, 72:160] = cv2.resize(pk_hi[..., :3], (88, 124))
        self.assertFalse(check_pack_3d_grounding(flat_sp, (72, 130, 88, 124), pack_meta={"mode": "2d_sticker"}, bg_ref_bgr=spot_bg)["ok"])
        # Overhead caption stripe above pack top must not distort INV-04 tabletop ratio
        top_txt_comp = comp_dof.copy()
        top_txt_comp[102:122:2, 72:160] = (250, 250, 250)
        self.assertTrue(check_pack_sharpness_ratio(top_txt_comp, (72, 130, 88, 124), p_dof["pack_rgba"][130:254, 72:160, 3], max_ratio=3.0)["ok"])

    def test_inv06_o1_bgm_continuity_rejects_dropouts(self):
        exe = shutil.which("ffmpeg")
        if not exe:
            self.skipTest("ffmpeg required for INV-06 PCM check")
        sr = 16000
        t = np.arange(sr * 5, dtype=np.float32) / sr
        steady = 0.25 * (np.sin(2 * math.pi * 220 * t) + 0.5 * np.sin(2 * math.pi * 330 * t))
        with tempfile.TemporaryDirectory() as d:
            ok_wav, drop_wav = Path(d) / "ok.wav", Path(d) / "drop.wav"
            _write_pcm_wav(ok_wav, steady, sr)
            self.assertTrue(check_bgm_o1_continuity(ok_wav, ffmpeg=exe)["ok"])
            gapped = steady.copy()
            gapped[int(sr * 2.0) : int(sr * 2.35)] *= 0.08  # > 20 dB drop
            _write_pcm_wav(drop_wav, gapped, sr)
            res = check_bgm_o1_continuity(drop_wav, ffmpeg=exe)
            self.assertFalse(res["ok"], f"O-1 dropout escaped INV-06: {res}")

    def test_inv07_early_product_and_inv08_transitions_cuts(self):
        bad_man = {"duration": 30.0, "shots": [{"id": f"S{i:02d}", "dur": 2.8} for i in range(1, 11)], "endcard": {"dur": 2.0, "pack": {"box": [0, 0, 100, 100]}}}
        self.assertFalse(check_early_and_mid_product(bad_man)["ok"])  # Counterexample C4: endcard-only
        good_man = {
            "duration": 30.0,
            "shots": [
                {"id": "S01", "dur": 1.6},
                {"id": "S02", "dur": 2.4, "product_in_shot": True},
                {"id": "S03", "dur": 3.0},
                {"id": "S04", "dur": 3.0},
                {"id": "S05", "dur": 3.0},
                {"id": "S06", "dur": 3.0, "product_in_shot": True},
                {"id": "S07", "dur": 3.0},
                {"id": "S08", "dur": 3.0},
                {"id": "S09", "dur": 3.0},
                {"id": "S10", "dur": 2.8},
            ],
            "endcard": {"dur": 2.2, "pack": {"box": [0, 0, 100, 100]}},
        }
        self.assertTrue(check_early_and_mid_product(good_man)["ok"])
        self.assertTrue(check_early_and_mid_product({"channel": "finance_doc", "shots": []})["ok"])
        self.assertTrue(check_early_and_mid_product({"channel": "history_doc", "shots": []})["ok"])

        # Counterexample C5: verify multi-frame transitions (whip/flash/zoom) are detected cleanly
        rng = np.random.default_rng(99)
        s_a = np.full((170, 96, 3), 25, dtype=np.float32)
        cv2.rectangle(s_a, (10, 20), (50, 120), (200, 80, 40), -1)
        s_b = np.full((170, 96, 3), 210, dtype=np.float32)
        cv2.circle(s_b, (60, 100), 26, (20, 40, 180), -1)
        for kind in TRANSITIONS:
            seq = [s_a.astype(np.uint8) for _ in range(20)]
            tr = [apply_transition(s_a.astype(np.uint8), s_b.astype(np.uint8), (k + 1) / 6.0, kind) for k in range(5)]
            seq.extend(tr)
            seq.extend([s_b.astype(np.uint8) for _ in range(20)])
            grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in seq]
            cuts = detect_cuts(frame_diffs(grays))
            self.assertGreaterEqual(len(cuts), 1, f"Transition {kind} missed by detect_cuts")
        self.assertTrue(is_half_rate([0.1, 14.0] * 10))
        self.assertEqual(freeze_runs([6.0, 0.05, 0.02, 0.01, 6.0]), [(1, 4)])
        self.assertEqual(in_shot_jumps([1.0] * 8 + [35.0] + [1.0] * 8, cuts=[]), [8])
        # Calm-to-fast / fast-to-calm shot cuts must detect cleanly without false in_shot_jumps
        calm_fast = [0.5] * 20 + [43.1] + [14.2] * 20
        fast_calm = [14.2] * 20 + [43.1] + [0.5] * 20
        self.assertEqual(detect_cuts(calm_fast), [20])
        self.assertEqual(in_shot_jumps(calm_fast, cuts=detect_cuts(calm_fast)), [])
        self.assertEqual(detect_cuts(fast_calm), [20])
        self.assertEqual(in_shot_jumps(fast_calm, cuts=detect_cuts(fast_calm)), [])
        self.assertEqual(detect_cuts([14.0] * 20 + [26.0] + [14.0] * 20), [])
        # Cross-shot cut between dynamically paced clips (IN3 boundary) vs intra-shot jump preservation
        dyn_cut = [9.0] * 18 + [58.37] + [16.36] * 18
        self.assertEqual(detect_cuts(dyn_cut), [18])
        self.assertEqual(detect_cuts([14.0] * 18 + [65.0] + [14.0] * 18), [])
        self.assertEqual(in_shot_jumps([14.0] * 18 + [65.0] + [14.0] * 18, cuts=detect_cuts([14.0] * 18 + [65.0] + [14.0] * 18)), [18])

    def test_inv10_privacy_inv11_nfkc_and_inv12_drama_continuity(self):
        self.assertEqual(nfkc_normalize("　減\u200b　肥　＄１９９ "), "減肥$199")
        self.assertFalse(check_compliance_nfkc({"hook": "全 館 減　肥 ＄99"}, ["減肥", "$"])["ok"])
        self.assertTrue(check_compliance_nfkc({"hook": "午後濃醇茶香"}, ["減肥", "$"])["ok"])
        # Private strings must NEVER leak into public repo
        priv = check_public_repo_privacy(ROOT, ["D:/AI_Projects/3" + "5", "C:/Us" + "ers/"])
        self.assertTrue(priv["ok"], f"Private path leaked into repo: {priv['hits']}")
        # Counterexample C8: solo talking head + hawking slogan must fail INV-12
        bad_sb = {
            "why_buy": "",
            "shots": [
                {"id": "S01", "dur": 3.0, "camera_framing": "front_solo", "dialogue": {"speaker": "C01", "line": "官網搜 直接囤！"}},
                {"id": "S02", "dur": 5.0, "camera_framing": "front_solo", "dialogue": {"speaker": "C02", "line": "買兩袋！"}},
            ],
        }
        self.assertFalse(check_drama_continuity(bad_sb)["ok"])
        good_sb = {
            "why_buy": "Clean taste reversal in sunlit office leading to organic link request",
            "shots": [
                {"id": "S01", "dur": 2.8, "camera_framing": "ots_back_vo", "dialogue": {"speaker": "C02", "line": "Wait, is that red wine in a meeting?"}},
                {"id": "S02", "dur": 4.0, "camera_framing": "ots_back_vo", "dialogue": {"speaker": "C01", "line": "It is ruby collagen sparkling drink."}},
                {"id": "S06", "dur": 3.0, "camera_framing": "hero_3d"},
                {"id": "S09", "dur": 4.5, "camera_framing": "two_shot_side", "dialogue": {"speaker": "C02", "line": "Smooth like pomegranate, send me the link!"}},
            ],
        }
        self.assertTrue(check_drama_continuity(good_sb)["ok"])

    def test_c10_c11_c12_c13_whitemodel_cycles_refl_whip_and_slop_counterexamples(self):
        from vsk.gates import check_anti_ai_slop, gate_plan, probe_whitemodel

        # C10: 2 actors colinear with camera line of sight overlap on 2D screen -> INV-13 must reject
        bad_scene = {
            "duration": 6.0, "fps": 24, "size": [1080, 1920],
            "subjects": [
                {"id": "A", "role": "hero", "pos": [0.0, 0.0, 0.0], "height": 1.65},
                {"id": "B", "pos": [0.05, 1.2, 0.0], "height": 1.65},
            ],
            "shots": [{"id": "S01", "dur": 6.0, "camera_pos": [0.0, -3.5, 1.3], "camera_target": [0.0, 0.5, 1.0], "lens_mm": 35.0}],
        }
        self.assertFalse(probe_whitemodel(bad_scene)["ok"])
        good_scene = {**bad_scene, "subjects": [
            {"id": "A", "role": "hero", "pos": [-0.75, 0.0, 0.0], "height": 1.65},
            {"id": "B", "pos": [0.75, 0.4, 0.0], "height": 1.65},
        ]}
        self.assertTrue(probe_whitemodel(good_scene)["ok"])

        # C11: opaque Cycles reflection_rgba (alpha=255) over dark/mid table must pass INV-03 & INV-05
        rng = random.Random(202611)
        bg = _make_textured_table(rng, base=110)
        pk = _make_pack_rgba(rng)
        box = (70, 130, 88, 124)
        passes = pack3d_fast_passes(bg, pk, box, shadow_alpha=0.65)
        opaque_rf = passes["reflection_rgba"].copy()
        opaque_rf[..., :3] = 145
        opaque_rf[..., 3] = 255
        passes["reflection_rgba"] = opaque_rf
        comp = relight_pack_3d(bg, passes, bg_ref_bgr=bg, match_sharpness=False)
        self.assertTrue(check_pack_ring_halo([comp] * 4, passes["pack_rgba"][..., 3])["ok"])
        self.assertTrue(check_pack_3d_grounding(comp, box, pack_meta={"mode": "3d_cycles"})["ok"])

        # C12: 5-frame whip_right & flash_white across active footage never trigger false in_shot_jumps
        base_a = np.full((170, 96, 3), 30, dtype=np.uint8)
        cv2.rectangle(base_a, (8, 25), (48, 125), (180, 90, 40), -1)
        base_b = np.full((170, 96, 3), 210, dtype=np.uint8)
        cv2.circle(base_b, (60, 95), 25, (30, 50, 190), -1)
        seq = [base_a.copy() for _ in range(18)]
        seq.extend([apply_transition(base_a, base_b, (k + 1) / 6.0, "whip_right") for k in range(5)])
        seq.extend([base_b.copy() for _ in range(18)])
        df = frame_diffs([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in seq])
        cuts = detect_cuts(df)
        self.assertGreaterEqual(len(cuts), 1)
        self.assertEqual(in_shot_jumps(df, cuts=cuts), [])

        # C13: AI cliche cluster & uncited finance advice fail INV-14 / Gate 0
        self.assertFalse(check_anti_ai_slop("總而言之，這真是一個值得注意的雙刃劍，不僅如此，綜上所述我們不能忽視。")["ok"])
        bad_fin = {"channel": "finance_doc", "hook": "Big crash", "why_buy": "Explains debt", "sources": []}
        self.assertFalse(gate_plan(bad_fin)["ok"])

    def test_inv15_c14_c15_c16_audio_craft_and_cinema_mix_proofs(self):
        from vsk.post.engine import _mix

        base_sb = {
            "mode": "drama",
            "dialogue_mode": "synced_on_camera",
            "why_buy": "Clean synced workplace taste reveal leading to link ask",
            "shots": [
                {"id": "S01", "dur": 3.3, "camera_framing": "ots_synced", "facing_actors": ["C02"], "dialogue": {"speaker": "C02", "line": "Not wine, try this."}},
                {"id": "S04", "dur": 3.6, "camera_framing": "macro_pour", "foley_context": "iced liquid pour"},
                {"id": "S05", "dur": 3.6, "camera_framing": "macro_spec", "foley_context": "dry roasted beans cascade"},
                {"id": "S06", "dur": 2.0, "camera_framing": "hero_3d"},
                {"id": "S07", "dur": 3.6, "camera_framing": "macro_swirl", "foley_context": "hot steeping tea"},
                {"id": "S10_S11", "dur": 6.9, "camera_framing": "two_shot_synced", "facing_actors": ["C02", "C14"], "dialogue": {"speakers": ["C14", "C02"], "line": "Send link! Search brand name."}},
            ],
        }
        good_man = {
            "duration": 25.2,
            "shots": [
                {"id": "S01", "dur": 3.3, "text": [{"kind": "subtitle", "text": "Not wine."}]},
                {"id": "S04", "dur": 3.6},
                {"id": "S05", "dur": 3.6},
                {"id": "S06", "dur": 2.0, "text": [{"kind": "spec", "text": "Brand"}]},
                {"id": "S07", "dur": 3.6},
                {"id": "S10_S11", "dur": 6.9, "text": [{"kind": "subtitle", "text": "Send link!"}]},
            ],
            "endcard": {"dur": 2.2, "text": [{"kind": "spec", "text": "Brand"}]},
            "audio": {
                "silent_product_showcase": True,
                "duck_mode": "cinema",
                "voice": [{"path": "v1.wav", "at": 0.2, "dur": 2.4}, {"path": "v2.wav", "at": 16.5, "dur": 5.5}],
                "foley": [
                    {"path": "cold_pour.wav", "at": 3.4, "dur": 3.0, "action": "cold_pour"},
                    {"path": "dry_beans.wav", "at": 7.0, "dur": 3.0, "action": "dry_beans"},
                    {"path": "hot_steep.wav", "at": 12.6, "dur": 3.0, "action": "gentle_steep"},
                ],
            },
        }
        self.assertTrue(check_audio_craft(good_man, base_sb)["ok"], f"Clean drama failed INV-15: {check_audio_craft(good_man, base_sb)}")

        # C14: Voiceover or explanatory subtitle overlapping macro/hero/endcard showcase MUST fail
        bad_vo = {**good_man, "audio": {**good_man["audio"], "voice": [*good_man["audio"]["voice"], {"path": "vo.wav", "at": 7.2, "dur": 2.5}]}}
        r_vo = check_audio_craft(bad_vo, base_sb)
        self.assertFalse(r_vo["ok"])
        self.assertTrue(r_vo["showcase_vo_violations"])

        bad_sub = {**good_man, "shots": [{**s, "text": [{"kind": "subtitle", "text": "Explainer"}]} if s["id"] == "S05" else s for s in good_man["shots"]]}
        r_sub = check_audio_craft(bad_sub, base_sb)
        self.assertFalse(r_sub["ok"])
        self.assertEqual(r_sub["showcase_subtitle_violations"], ["S05"])

        # C15: Mismatched foley (pouring on dialogue, water on dry beans, ice on hot steep) MUST fail
        for bad_foley in (
            {"path": "pour.wav", "at": 0.4, "dur": 2.0},
            {"path": "water_pour.wav", "at": 7.2, "dur": 2.0},
            {"path": "ice_clink.wav", "at": 12.8, "dur": 2.0},
        ):
            r_f = check_audio_craft({**good_man, "audio": {**good_man["audio"], "foley": [bad_foley]}}, base_sb)
            self.assertFalse(r_f["ok"], f"Bad foley escaped INV-15: {bad_foley}")
            self.assertTrue(r_f["foley_mismatches"])

        # C16: Speaker mismatch / closed-lip ots_back_vo / hard pumping ratio MUST fail
        bad_sb_spk = {**base_sb, "shots": [{**s, "facing_actors": ["C14"]} if s["id"] == "S01" else s for s in base_sb["shots"]]}
        r_spk = check_audio_craft(good_man, bad_sb_spk)
        self.assertFalse(r_spk["ok"])
        self.assertTrue(r_spk["speaker_mismatches"])

        bad_pump = {**good_man, "audio": {**good_man["audio"], "sidechain_ratio": 6.0}}
        r_pmp = check_audio_craft(bad_pump, base_sb)
        self.assertFalse(r_pmp["ok"])
        self.assertTrue(r_pmp["pumping_violations"])

        with tempfile.TemporaryDirectory() as d:
            for nm in ("bgm.wav", "v1.wav"):
                _write_pcm_wav(Path(d) / nm, np.zeros(16000, dtype=np.float32))
            _, flt = _mix({"bgm": "bgm.wav", "bgm_in": 0.0, "bgm_dur": 25.0, "voice": [{"path": "v1.wav", "at": 0.2, "dur": 1.0}]}, Path(d), 1, total_dur=25.0)
            self.assertIn("ratio=2.4", flt)
            self.assertNotIn("dynaudnorm", flt)

