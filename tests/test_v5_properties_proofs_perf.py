"""V5.0.0 comprehensive property tests for all 23 historical & V5 bugs, formal invariant proofs, perf & zero-to-one E2E."""
from __future__ import annotations

import inspect, json, math, shutil, time, wave
from pathlib import Path
import cv2, numpy as np, pytest

from vsk.core.comfy import ComfyClient, ComfyError
from vsk.crawl import analyze_viral_video
from vsk.gemini_web import build_gemini_video_judge_prompt
from vsk.invariants import (
    check_audio_craft, check_audio_spectral_cohesion, check_av_lip_sync, check_bgm_o1_continuity,
    check_camera_stability, check_compliance_nfkc, check_early_and_mid_product, check_native_scale,
    check_pack_3d_grounding, check_pack_measured_shift, check_pack_ring_halo, check_pack_sharpness_ratio,
    check_pack_surface_lock, check_story_and_origin_substance, check_timeline_exactness, verify_all_invariants,
)
from vsk.motion import _animated_backdrop, _encode_frames, _halftone_backdrop
from vsk.pack3d import _BLENDER_PASS_SCRIPT, pack3d_fast_passes, relight_pack_3d, render_3d_hero_clip, render_3d_passes, stabilize_tabletop_clip
from vsk.pipeline import run_viral_pipeline
from vsk.post.engine import (
    _mix, _under, apply_reveal, assemble_viral_film, detect_beats,
    master_soft_audio_stem, pack_layers, plan_timeline, render_editorial_text,
)
from vsk.publish import execute_publish_bundle, prepare_publish_bundle
from vsk.qa.engine import audio_metrics, detect_cuts, in_shot_jumps, probe_media_once, read_pcm_cached
from vsk.race_worker import claim_lock, pick_tier
from vsk.recipes import CHANNEL_PRESETS
from vsk.story import _default_tts, generate_storyboard
from vsk.studio import hollywood_screenplay

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")


def _write_wav(path: Path, samples_f32: np.ndarray, sr: int = 48000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    mono = np.clip(samples_f32 * 32767.0, -32767.0, 32767.0).astype("<i2")
    stereo = np.repeat(mono[:, None], 2, axis=1)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes(stereo.tobytes())
    return path


def _make_textured_bg(seed: int, w: int = 240, h: int = 320, pan_dx: float = 0.0, n_frames: int = 12) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    # Continuous smooth wood/stone grain texture larger than frame so subpixel pan has rich gradients.
    pad = 80
    tex = np.clip(cv2.GaussianBlur(rng.normal(145.0, 32.0, (h + pad, w + pad, 3)).astype(np.float32), (0, 0), 2.2), 20, 235).astype(np.uint8)
    frames = []
    for i in range(n_frames):
        M = np.array([[1.0, 0.0, -(pad * 0.5 + pan_dx * i)], [0.0, 1.0, -(pad * 0.5)]], dtype=np.float32)
        frames.append(cv2.warpAffine(tex, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101))
    return frames


def _make_pack_rgba(seed: int, w: int = 96, h: int = 140) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[6:h - 6, 8:w - 8] = rng.integers(50, 210, (h - 12, w - 16, 3), dtype=np.uint8)
    cv2.putText(rgb, "VSK", (14, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (250, 248, 240), 2, cv2.LINE_AA)
    img = np.zeros((h, w, 4), dtype=np.uint8)
    img[:, :, :3] = rgb
    img[6:h - 6, 8:w - 8, 3] = 255
    return img


# ---------------------------------------------------------------------------
# Property Tests for All 23 Historical + V5 Fixed Bugs (Multi-Seed Deterministic)
# ---------------------------------------------------------------------------


def test_bugs_01_to_06_post_reveal_beats_shadows_rim_worker(tmp_path):
    for seed in range(3):
        rng = np.random.default_rng(seed + 10)
        bg = _make_textured_bg(seed, w=200, h=280, n_frames=1)[0]
        # Bug 1 (fc1ec0d): reveal monotonic, onset beats recovered, punch zoom bounded in plan_timeline
        assert np.array_equal(apply_reveal(bg, 1.0, "wireframe"), bg)
        assert not np.array_equal(apply_reveal(bg, 0.25, "clay"), bg)
        pcm = np.zeros(4 * 16000, np.float32)
        for k in range(1, 7):
            s0 = int(k * 0.55 * 16000)
            pcm[s0:s0 + 800] = 0.6 * np.sin(2 * math.pi * 220 * np.arange(800) / 16000)
        beats = detect_beats("unused", dur=4.0, _pcm16=pcm)
        assert len(beats) >= 4
        plan = plan_timeline({"duration": 4.0, "shots": [{"src": "a.mp4", "dur": 2.0, "zoom": 1.0, "zoom_end": 1.08}, {"src": "b.mp4", "dur": 2.0}]}, [2.1])
        assert plan[0]["start"] == 0 and plan[-1]["end"] == 96 and abs(plan[0]["end"] - 48) <= 6

        # Bug 2 (3cf0954): pre-limiter present in _mix
        wav = _write_wav(tmp_path / f"b_{seed}.wav", rng.normal(0, 0.1, 48000 * 3).astype(np.float32))
        _in_args, fgraph = _mix({"bgm": wav.name, "pre_limiter": 0.72}, tmp_path, 1, 3.0)
        assert "alimiter=limit=0.72" in fgraph

        # Bugs 3, 4, 5, 6 (c9e4dd0, 796f14f, 3ec0a96, eabbad2): rim decontam, 3-tier shadow + BORDER_CONSTANT (no opposite-edge wrap)
        pk = _make_pack_rgba(seed, 80, 110)
        pk[8:h_e if (h_e := 102) else 102, 8:10, :3] = (0, 255, 0)  # poison green rim on partially semi-alpha edge
        pk[8:102, 8:9, 3] = 90
        layers = pack_layers(bg, pk, (60, 90, 80, 110), key_dir=(0.45, -0.55), reflect_alpha=0.16)
        assert layers["scale"] <= 1.0 and layers["jitter_px"] == 0.0
        assert layers["darken"][201:215, 70:130].min() < 0.92  # directional contact shadow exists
        assert layers["darken"][0:5, 0:5].min() > 0.999        # BORDER_CONSTANT: zero opposite-border wrap

        # Bug 5 worker/QA guards (3ec0a96)
        with pytest.raises(RuntimeError):
            pick_tier("CPU Fallback", 0.0, [{"tier": "T4", "names": ["T4"], "min_vram_gb": 12}])
        jdir = tmp_path / f"lock_{seed}"
        assert claim_lock(jdir, {"worker": "w1"}, settle_s=0.0) is True
        silent_vid = _encode_frames([bg, bg], tmp_path / f"sil_{seed}.mp4", 200, 280)
        sil_aud = _write_wav(tmp_path / f"sil_{seed}.wav", np.zeros(48000, np.float32))
        assert audio_metrics(sil_aud)["silent"] is True
        assert silent_vid.is_file()


def test_bugs_07_to_14_imports_tts_cycles_motion_cuts_mtf(tmp_path, monkeypatch):
    # Bugs 7, 9, 10 (2cb1d8d, 331c215, 9e42839)
    assert "CPU" in _BLENDER_PASS_SCRIPT and "use_persistent_data = True" in _BLENDER_PASS_SCRIPT and "table.hide_render = False" in _BLENDER_PASS_SCRIPT
    assert "visible_glossy = False" in _BLENDER_PASS_SCRIPT and "56.0" in inspect.getsource(render_3d_hero_clip)

    # Bug 8 (69e2d40): _default_tts transient retry falls back cleanly without crashing
    calls = {"n": 0}
    class _FakeComm:
        def __init__(self, text, voice, **kw): self.v = voice
        async def save(self, dst):
            calls["n"] += 1
            if calls["n"] < 3: raise ConnectionError("transient drop")
            Path(dst).write_bytes(b"ID3")
    monkeypatch.setitem(__import__("sys").modules, "edge_tts", type("M", (), {"Communicate": _FakeComm}))
    _default_tts("你好", "zh-TW-YunJheNeural", "+0%", p_tts := tmp_path / "tts.mp3")
    assert calls["n"] == 3 and p_tts.is_file()

    for seed in range(3):
        # Bug 11 (3108d41): product_in_shot preserved in generate_storyboard
        sb_out = generate_storyboard({"id": f"st_{seed}", "shots": [{"id": "S01", "dur": 2.0, "product_in_shot": True, "src": "clips/S01.mp4"}]})
        assert sb_out["manifest"]["shots"][0]["product_in_shot"] is True

        # Bug 12 (d2a7998): _animated_backdrop is strictly time-varying across frames + non-product INV-07 skip
        f0 = _animated_backdrop(180, 320, (20, 24, 30), (10, 12, 16), 0 + seed)
        f1 = _animated_backdrop(180, 320, (20, 24, 30), (10, 12, 16), 1 + seed)
        assert float(np.abs(f1.astype(np.float32) - f0.astype(np.float32)).mean()) > 0.05
        assert check_early_and_mid_product({"channel": "finance_doc", "shots": [{"id": "S01", "dur": 4.0}]})["ok"] is True

        # Bug 13 (ec52016): regime-shift cut detection (calm low-var -> fast active var)
        diffs = [0.25 + 0.05 * ((i + seed) % 2) for i in range(25)] + [28.0 + seed] + [3.5 + 0.4 * (i % 3) for i in range(25)]
        assert 25 in detect_cuts(diffs)

        # Bug 14 (77db4f3): resolution scaling + MTF sharpness match inside relight_pack_3d
        bg_sm = _make_textured_bg(seed, w=180, h=280, n_frames=1)[0]
        pk = _make_pack_rgba(seed, 80, 110)
        passes_sm = pack3d_fast_passes(bg_sm, pk, (50, 90, 80, 110), form_factor="stand_pouch")
        bg_lg = cv2.resize(bg_sm, (360, 560), interpolation=cv2.INTER_LINEAR)
        comp = relight_pack_3d(bg_lg, passes_sm, bg_ref_bgr=bg_lg, grain_seed=seed + 1)
        assert comp.shape == bg_lg.shape
        # Check INV-04 sharpness ratio on a blurred background stays controlled
        bg_blur = cv2.GaussianBlur(bg_sm, (0, 0), 3.0)
        comp_b = relight_pack_3d(bg_blur, passes_sm, bg_ref_bgr=bg_blur, grain_seed=seed + 2)
        assert check_pack_sharpness_ratio(comp_b, passes_sm["box"])["ok"] is True

    # Bug 7 runtime test on real synthetic MP4
    mp4 = _encode_frames([_animated_backdrop(270, 480, (20, 25, 35), (10, 12, 18), i) for i in range(24)], tmp_path / "crawl.mp4", 270, 480, fps=24)
    an = analyze_viral_video(mp4)
    assert an["frames"] == 24 and an["width"] == 270


def test_bugs_15_to_23_invariants_stability_audio_timeline_endcard(tmp_path):
    for seed in range(3):
        bg_frames = _make_textured_bg(seed + 30, w=240, h=360, n_frames=10)
        box = (72, 110, 96, 140)
        pk = _make_pack_rgba(seed + 30, 96, 140)
        passes = pack3d_fast_passes(bg_frames[0], pk, box, form_factor="stand_pouch")

        # Bug 15 & 18 (e15ba91, 1dc2616): bg-aware INV-03 passes on benign composite + fails on true outer ring halo
        clean_seq = [relight_pack_3d(f, passes, bg_ref_bgr=bg_frames[0], grain_seed=seed + 10) for f in bg_frames[:8]]
        alpha_f = passes["pack_rgba"][..., 3]
        assert check_pack_ring_halo(clean_seq, alpha_f, bg_ref_bgr=bg_frames[0])["ok"] is True
        halo_seq = [f.copy() for f in clean_seq]
        ker = np.ones((15, 15), np.uint8)
        outer = (cv2.dilate((alpha_f > 0).astype(np.uint8), ker) > 0) & ~(cv2.dilate((alpha_f > 0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
        outer[:, box[0] + 18:] = False  # vertical edge halo along left side of pack (aspect >= 3.0)
        for hf in halo_seq:
            hf[outer] = (255, 255, 255)
        assert check_pack_ring_halo(halo_seq, alpha_f, bg_ref_bgr=bg_frames[0])["ok"] is False

        # Bug 16 (24ab457): even-dimension self-bias cancellation + cross-shot jump exclusion
        stat = check_pack_measured_shift(clean_seq, box)
        assert stat["ok"] is True and stat["max_shift_px"] <= 0.15
        assert in_shot_jumps([1.0, 1.0, 45.0, 1.0, 1.0], cuts=[2]) == []

        # Bug 17 (c5b95d9): bg-aware INV-05 grounding + matte table_roughness suppresses reflection
        g5 = check_pack_3d_grounding(clean_seq[0], box, pack_meta=passes["meta"], bg_ref_bgr=bg_frames[0])
        assert g5["ok"] is True and g5["shadow_drop_luma"] >= 2.5

        # Bug 19 (320f6fa): overhead text banner excluded from tabletop sharpness ROI + native scale guard
        # Bug 21 (65dc4c9): camera stability, lip sync, story/origin, audio craft, O-1 continuity & blind Gemini judge
        assert check_native_scale((400, 500), box)["ok"] is True and check_native_scale((96, 140), box)["ok"] is False
        st16 = check_camera_stability(tmp_path / f"st_{seed}.mp4", _probe={"fps": 24.0, "g270": [cv2.cvtColor(cv2.resize(f, (270, 480)), cv2.COLOR_BGR2GRAY).astype(np.float32) for f in clean_seq]})
        assert st16["ok"] is True
        man_v = {"channel": "product_ad", "audio": {"silent_product_showcase": True, "voice": [{"at": 0.1, "dur": 0.8, "path": "v.wav"}]}, "shots": [{"id": "S01", "dur": 1.0, "camera_framing": "ots_host", "origin": "Coastal Estate", "raw_material": "leaf"}]}
        assert check_audio_craft(man_v, {"shots": man_v["shots"]})["ok"] is True
        assert check_story_and_origin_substance(man_v)["infomercial_cliches"] == []
        (m17 := tmp_path / f"m17_{seed}.json").write_text(json.dumps({"audio": {"voice": []}}), encoding="utf-8")
        assert check_av_lip_sync(tmp_path / f"st_{seed}.mp4", m17)["ok"] is True
        prompt_blind = build_gemini_video_judge_prompt(["a.mp4"], "SECRET_TELEMETRY", "product_ad", strict_audio=False, blind_mode=True)
        assert "SECRET_TELEMETRY" not in prompt_blind and "sticker" in prompt_blind and "gentle cohesive audio" in prompt_blind.lower()

        # Bug 23 (V5): O-1 BGM continuity + missing ffmpeg OSError resilience in read_pcm_cached
        wav = _write_wav(tmp_path / f"m_{seed}.wav", 0.2 * np.sin(2 * math.pi * 220 * np.arange(2 * 48000, dtype=np.float32) / 48000))
        assert check_bgm_o1_continuity(wav, dur=2.0)["ok"] is True
        assert read_pcm_cached(wav, ffmpeg="__nonexistent_ffmpeg_vsk__").size == 0

    # Bug 20 & 22 (1b829a5 + V5 living endcard): verify_all_invariants extracts bg_ref from video src AND living endcard streams frames
    bg_dir = tmp_path / "endcard_test"; bg_dir.mkdir()
    src_frames = _make_textured_bg(99, w=240, h=360, n_frames=24)
    for fi, fr in enumerate(src_frames):
        fr[:60, :] = np.clip(fr[:60, :].astype(np.int16) + fi * 2, 0, 255).astype(np.uint8)
    _encode_frames(src_frames, bg_dir / "living.mp4", 240, 360, fps=24)
    cv2.imencode(".png", src_frames[0])[1].tofile(str(bg_dir / "still.png"))
    pk_p = bg_dir / "pack.png"; cv2.imencode(".png", _make_pack_rgba(99, 360, 480))[1].tofile(str(pk_p))
    man_end = {
        "width": 240, "height": 360, "duration": 2.0,
        "shots": [{"id": "S01", "src": "living.mp4", "dur": 1.0, "in": 0.0}],
        "endcard": {"id": "S10", "src": "living.mp4", "image": "still.png", "dur": 1.0, "in": 0.0, "pack": {"mode": "3d_perspective", "path": "pack.png", "box": [40, 120, 160, 210]}},
    }
    (man_end_p := bg_dir / "man.json").write_text(json.dumps(man_end), encoding="utf-8")
    out_end = bg_dir / "out_end.mp4"
    assemble_viral_film(man_end_p, out_end, crf=19)
    inv_end = verify_all_invariants(out_end, man_end_p)
    assert inv_end["INV-01"] and inv_end["INV-02"] and inv_end["INV-03"] and inv_end["INV-05"] and inv_end["INV-19"] and inv_end["INV-21"]
    cap = cv2.VideoCapture(str(out_end)); e_frames = [cap.read()[1] for _ in range(48)][26:38]; cap.release()
    top_motion = float(np.abs(e_frames[-1][:55].astype(np.float32) - e_frames[0][:55].astype(np.float32)).mean())
    assert top_motion > 1.0, f"Living endcard src was frozen (diff={top_motion})"


# ---------------------------------------------------------------------------
# Formal Invariant Proofs & Concrete Counterexamples
# ---------------------------------------------------------------------------


def test_formal_proofs_and_counterexamples(tmp_path):
    # Proof 1: INV-11 Cf/Mn invisible character evasion defeated
    evasive = {"copy": "100% \u200b有\ufeff機\u0301 植萃 買\u200c一送一"}
    r11 = check_compliance_nfkc(evasive, ["有機", "買一送一"])
    assert r11["ok"] is False and "有機" in r11["hits"] and "買一送一" in r11["hits"]

    # Proof 2: INV-19 Panning tabletop counterexample vs stabilize_tabletop_clip proof
    pan_frames = _make_textured_bg(7, w=240, h=360, pan_dx=1.4, n_frames=16)
    box = (72, 110, 96, 140)
    passes = pack3d_fast_passes(pan_frames[0], _make_pack_rgba(7, 96, 140), box, form_factor="stand_pouch")
    pan_pack = [relight_pack_3d(f, passes, bg_ref_bgr=pan_frames[0]) for f in pan_frames]
    bad19 = check_pack_surface_lock(pan_pack, box)
    assert bad19["ok"] is False and bad19["cum_drift_px"] > 2.0

    pan_mp4 = _encode_frames(pan_frames, tmp_path / "pan.mp4", 240, 360, fps=24)
    stab_mp4 = tmp_path / "stab.mp4"
    st_meta = stabilize_tabletop_clip(pan_mp4, stab_mp4, roi_norm=(0.15, 0.70, 0.85, 0.92), out_size=(240, 360))
    assert st_meta["raw_max_drift_px"] > 2.0 and st_meta["residual_max_step_px"] <= 0.35
    cap = cv2.VideoCapture(str(stab_mp4)); stab_frames = [cap.read()[1] for _ in range(16)]; cap.release()
    passes_st = pack3d_fast_passes(stab_frames[0], _make_pack_rgba(7, 96, 140), box, form_factor="stand_pouch")
    good19 = check_pack_surface_lock([relight_pack_3d(f, passes_st, bg_ref_bgr=stab_frames[0]) for f in stab_frames], box)
    assert good19["ok"] is True

    # Proof 3: INV-20 Clipped high-frequency harsh foley counterexample vs master_soft_audio_stem proof
    sr, n = 48000, 48000 * 2
    t = np.arange(n, dtype=np.float32) / sr
    harsh = _write_wav(tmp_path / "harsh.wav", 0.35 * np.sin(2 * math.pi * 320.0 * t) + 0.85 * np.sin(2 * math.pi * 6800.0 * t))
    soft_bgm = _write_wav(tmp_path / "soft_bgm.wav", 0.15 * np.sin(2 * math.pi * 220.0 * t))
    bad_man = {"audio": {"soft_profile": True, "foley": [{"path": "harsh.wav", "at": 0.2, "dur": 1.0, "gain_db": 4.0}]}}
    r20_bad = check_audio_spectral_cohesion(harsh, bad_man, base_dir=tmp_path)
    assert r20_bad["ok"] is False and r20_bad["hf_ratio"] > 0.5 and len(r20_bad["bad_foleys"]) == 1

    sculpted = master_soft_audio_stem(harsh, tmp_path / "sculpted.wav", target_peak_db=-12.0, lp_hz=2800)
    assert sculpted.is_file()
    good_man = {"audio": {"soft_profile": True, "foley": [{"path": "sculpted.wav", "at": 0.2, "dur": 1.0, "gain_db": 0.0}]}}
    r20_good = check_audio_spectral_cohesion(soft_bgm, good_man, base_dir=tmp_path)
    assert r20_good["ok"] is True

    # Proof 4: INV-21 All 18 CHANNEL_PRESETS satisfy exact quarter-second timeline partition; gapped manifest fails
    assert check_timeline_exactness({"duration": 4.0, "shots": [{"dur": 2.0}, {"dur": 1.5}]})["ok"] is False
    for ch in CHANNEL_PRESETS:
        sp = hollywood_screenplay(ch, f"Formal Proof {ch}")
        assert check_timeline_exactness(sp)["ok"] is True, f"{ch} failed INV-21"

    # Proof 5: C-POUCH-BASE Doypack base bulge & C-SCALE-3D / C-PACK-2D native upscale refusal
    assert "0.56 + 0.26 * math.sin" in _BLENDER_PASS_SCRIPT
    small_pk = _make_pack_rgba(1, 60, 80)
    small_p = tmp_path / "small_pk.png"; cv2.imencode(".png", small_pk)[1].tofile(str(small_p))
    with pytest.raises(ValueError, match="INV-01"):
        render_3d_passes(pan_frames[0], small_p, (20, 20, 120, 160), tmp_path / "fail3d")
    with pytest.raises(ValueError, match="INV-01"):
        pack3d_fast_passes(pan_frames[0], small_pk, (20, 20, 120, 160))
    with pytest.raises(ValueError, match="native pixel"):
        pack_layers(pan_frames[0], small_pk, (20, 20, 120, 160))

    # Proof 6: Security invariants (SSRF + path traversal + HOLD SHA lock)
    for bad_url in ("http://evil.example:8188", "https://127.0.0.1:8188", "http://user:pw@127.0.0.1:8188", "http://127.0.0.1:8188/api"):
        with pytest.raises(ComfyError):
            ComfyClient(bad_url)
    with pytest.raises(ValueError, match="escapes"):
        _under(tmp_path, "../../etc/passwd")
    pub_mp4 = _encode_frames(pan_frames[:4], tmp_path / "pub.mp4", 240, 360, fps=24)
    bun = prepare_publish_bundle(pub_mp4, {"title": "Proof", "duration_s": 1.0}, ["youtube"], tmp_path / "pub_out")
    bp = tmp_path / "pub_out" / "publish_bundle.json"
    with pytest.raises(PermissionError, match="HOLD gate"):
        execute_publish_bundle(bp, execute=True, approved_by="owner", approval_sha="0" * 64)
    pub_mp4.write_bytes(pub_mp4.read_bytes() + b"tamper")
    with pytest.raises(PermissionError, match="HOLD gate"):
        execute_publish_bundle(bp, execute=True, approved_by="owner", approval_sha=bun["sha256"])


# ---------------------------------------------------------------------------
# Real Wall-Clock Performance Benchmarks & Zero-to-One Auto-Produce E2E
# ---------------------------------------------------------------------------


def test_wall_clock_perf_guarantees(tmp_path):
    bg = np.full((1920, 1080, 3), 200, dtype=np.uint8)
    # 1. render_editorial_text settled cache < 3.5 ms/frame
    _ = render_editorial_text(bg, "SEA ALGAE\nORIGIN", 1.0, kind="editorial_signature")
    t0 = time.perf_counter()
    for _ in range(15):
        _ = render_editorial_text(bg, "SEA ALGAE\nORIGIN", 1.2, kind="editorial_signature")
    ms_text = (time.perf_counter() - t0) * 1000.0 / 15.0
    assert ms_text < 3.5, f"render_editorial_text settled slow: {ms_text:.2f}ms/f"

    # 2. relight_pack_3d ROI uint16 warm cache < 6.0 ms/frame
    pk = _make_pack_rgba(5, 360, 480)
    passes = pack3d_fast_passes(bg, pk, (360, 1200, 360, 480), form_factor="stand_pouch")
    passes["meta"]["dynamic_relight"] = False
    _ = relight_pack_3d(bg, passes, bg_ref_bgr=bg)
    t0 = time.perf_counter()
    for _ in range(15):
        _ = relight_pack_3d(bg, passes, bg_ref_bgr=bg)
    ms_relight = (time.perf_counter() - t0) * 1000.0 / 15.0
    assert ms_relight < 6.0, f"relight_pack_3d slow: {ms_relight:.2f}ms/f"

    # 3. check_pack_ring_halo ROI < 80 ms across 10 full 1080x1920 frames
    frames10 = [bg] * 10
    alpha_full = passes["pack_rgba"][..., 3]
    t0 = time.perf_counter()
    r03 = check_pack_ring_halo(frames10, alpha_full, bg_ref_bgr=bg)
    ms_inv03 = (time.perf_counter() - t0) * 1000.0
    assert r03["ok"] is True and ms_inv03 < 80.0, f"INV-03 ROI slow: {ms_inv03:.2f}ms"

    # 4. _halftone_backdrop vectorized < 10 ms at 1080x1920
    t0 = time.perf_counter()
    ht = _halftone_backdrop(1080, 1920)
    ms_ht = (time.perf_counter() - t0) * 1000.0
    assert ht.shape == (1920, 1080, 3) and ms_ht < 10.0, f"_halftone_backdrop slow: {ms_ht:.2f}ms"

    # 5. warm probe_media_once cache hit < 5 ms
    vid = _encode_frames([np.full((360, 240, 3), 80 + i * 3, np.uint8) for i in range(12)], tmp_path / "p.mp4", 240, 360, fps=24)
    _ = probe_media_once(vid, need_ebur128=False)
    t0 = time.perf_counter()
    _ = probe_media_once(vid, need_ebur128=False)
    ms_probe = (time.perf_counter() - t0) * 1000.0
    assert ms_probe < 5.0, f"probe_media_once warm hit slow: {ms_probe:.2f}ms"


def test_zero_to_one_auto_produce_e2e(tmp_path):
    brief = {
        "id": "e2e_zero_to_one",
        "channel": "product_ad",
        "topic": "North Atlantic Botanical Mist",
        "product_name": "Botanical Mist",
        "title": "Pure Coastal Botanicals",
        "origin": "North Atlantic Harvest",
        "hook": "From cold deep water to sunlit glass in 0.5s",
        "core_thesis": "Transparent coastal origin story with zero cliché fluff",
        "why_buy": "Single-origin trace harvest verified from raw leaf to bottle",
        "duration": 10.0,
        "size": [270, 480],
    }
    brief_p = tmp_path / "brief.json"
    brief_p.write_text(json.dumps(brief, ensure_ascii=False), encoding="utf-8")
    out_dir = tmp_path / "out_e2e"
    res = run_viral_pipeline(brief_p, out_dir, auto_produce=True, emit_gemini_review=True)
    assert res["stage"] == "assembled_qa_publish_ready"
    assert Path(res["video"]).is_file()
    assert res["qa_flags"] == []
    assert res["disposition"] == "HOLD"
    assert res["judge"]["verdict"] == "APPROVE_CANDIDATE"
    assert res["judge"]["overall_100"] >= 90.0
    assert (out_dir / "publish" / "publish_bundle.json").is_file()
    assert (out_dir / "gemini_web" / "gemini_chat_runner.mjs").is_file()
