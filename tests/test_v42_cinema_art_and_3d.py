import sys
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsk.invariants import check_pack_3d_grounding, check_pack_measured_shift, check_pack_ring_halo
from vsk.pack3d import pack3d_fast_passes, relight_pack_3d
from vsk.post.engine import render_kinetic_text, safe_box


def _textured_bg(luma: int = 195) -> np.ndarray:
    rng = np.random.default_rng(42)
    base = np.full((1920, 1080, 3), luma, dtype=np.float32)
    noise = rng.normal(0.0, 5.0, (1920, 1080, 1)).astype(np.float32)
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def _dummy_pack_rgba() -> np.ndarray:
    rgba = np.zeros((320, 260, 4), dtype=np.uint8)
    rgba[:, :, :3] = (232, 238, 236)
    cv2.rectangle(rgba, (30, 50), (230, 180), (40, 40, 40), 4)
    cv2.circle(rgba, (130, 240), 34, (130, 175, 130), -1)
    rgba[:, :, 3] = 255
    return rgba


def test_editorial_typography_zero_box_and_safe_zone():
    bg = _textured_bg(210)
    x0, y0, x1, y1 = safe_box(1080, 1920)
    kinds = [
        ("editorial_corner_whisper", "每天第一杯冰美式\n忙起來總忘了停一下", {"kicker": "08:15 AM · TAIPEI", "anchor": 0.14}),
        ("editorial_vertical", "法國\n布列塔尼", {"kicker": "48°N", "ink": (246, 244, 238), "glow": (12, 28, 34)}),
        ("editorial_horizon", "奧地利  陽光田野", {"kicker": "AUSTRIA · ALPINE VALLEY", "anchor": 0.15}),
        ("editorial_whisper_right", "幫自己留一點空白\n簡單又安心", {"kicker": "A MOMENT OF CALM", "anchor": 0.16, "align": "right"}),
        ("editorial_signature", "晨光海鹽礦物", {"kicker": "VSK STUDIO", "anchor": 0.23}),
    ]
    for kind, txt, st in kinds:
        neg = render_kinetic_text(bg, txt, -0.1, kind=kind, size=42, anchor=st.get("anchor", 0.22), style=st)
        assert np.array_equal(neg, bg), f"{kind} drew before t=0"

        early = render_kinetic_text(bg, txt, 0.08, kind=kind, size=42, anchor=st.get("anchor", 0.22), style=st)
        settled = render_kinetic_text(bg, txt, 0.80, kind=kind, size=42, anchor=st.get("anchor", 0.22), style=st)
        diff_e = np.abs(early.astype(np.float32) - bg.astype(np.float32)).mean()
        diff_s = np.abs(settled.astype(np.float32) - bg.astype(np.float32)).mean()
        assert diff_s > diff_e > 0.0, f"{kind} did not animate smoothly"
        # Guarantee ZERO pixels drawn outside vertical safe margins
        assert np.abs(settled[: y0 - 40].astype(np.float32) - bg[: y0 - 40].astype(np.float32)).max() < 1.0
        assert np.abs(settled[y1 + 20 :].astype(np.float32) - bg[y1 + 20 :].astype(np.float32)).max() < 1.0
        # Zero opaque dark subtitle banner: median pixel luminance stays untouched
        med_delta = float(np.median(np.abs(settled[y0:y1, x0:x1].astype(np.float32) - bg[y0:y1, x0:x1].astype(np.float32))))
        assert med_delta < 1.5, f"{kind} altered median safe area ({med_delta}), unexpected box fill"


def test_pack3d_matte_suppression_and_live_shadow_transfer():
    bg = _textured_bg(205)
    pack = _dummy_pack_rgba()
    box = [420, 720, 260, 320]

    passes_matte = pack3d_fast_passes(bg, pack, box, form_factor="stand_pouch", key_dir=(0.55, -0.55), reflect_alpha=0.20)
    passes_matte["meta"]["table_roughness"] = 0.62
    passes_gloss = pack3d_fast_passes(bg, pack, box, form_factor="stand_pouch", key_dir=(0.55, -0.55), reflect_alpha=0.20)
    passes_gloss["meta"]["table_roughness"] = 0.20

    comp_matte = relight_pack_3d(bg, passes_matte, bg_ref_bgr=bg)
    comp_gloss = relight_pack_3d(bg, passes_gloss, bg_ref_bgr=bg)

    # Below-pack zone (avoiding contact crease) should have less mirror lift on matte stone
    sub_matte = float(comp_matte[1080:1110, 450:640].mean())
    sub_gloss = float(comp_gloss[1080:1110, 450:640].mean())
    assert sub_matte <= sub_gloss

    # Moving leaf shadow across plinth should modulate pouch irradiance without breaking 0.00px lock or outer halo
    bg_shadow = bg.copy()
    cv2.ellipse(bg_shadow, (550, 880), (140, 90), 0, 0, 360, (135, 135, 135), -1)
    bg_shadow = cv2.GaussianBlur(bg_shadow, (0, 0), 25.0)
    comp_shadow = relight_pack_3d(bg_shadow, passes_matte, bg_ref_bgr=bg)

    assert float(comp_shadow[820:940, 490:610].mean()) < float(comp_matte[820:940, 490:610].mean()) - 3.0
    assert check_pack_measured_shift([comp_matte, comp_shadow], box)["ok"]
    assert check_pack_ring_halo([comp_matte, comp_shadow], passes_matte["pack_rgba"][..., 3], bg_ref_bgr=bg)["ok"]
    assert check_pack_3d_grounding(comp_matte, box, key_dir=(0.55, -0.55), pack_meta=passes_matte["meta"], bg_ref_bgr=bg)["ok"]


def test_pack3d_frosted_translucency_sun_and_static_relight():
    bg_lit = _textured_bg(225)
    cv2.rectangle(bg_lit, (0, 0), (1080, 900), (242, 236, 224), -1)
    bg_arm = bg_lit.copy()
    cv2.ellipse(bg_arm, (550, 880), (140, 90), 0, 0, 360, (110, 110, 110), -1)

    pack = _dummy_pack_rgba()
    box = [420, 720, 260, 320]
    passes = pack3d_fast_passes(bg_lit, pack, box, form_factor="stand_pouch", key_dir=(0.55, -0.55), reflect_alpha=0.10)
    passes["meta"]["has_sun"] = True
    passes["meta"]["dynamic_relight"] = False
    passes["meta"]["shadow_strength"] = 0.72
    passes["meta"]["table_roughness"] = 0.65

    tr_mask = np.zeros((1920, 1080), dtype=np.uint8)
    tr_mask[720:790, 420:680] = 88
    passes["translucency_mask"] = tr_mask

    c_lit = relight_pack_3d(bg_lit, passes, bg_ref_bgr=bg_lit)
    c_arm = relight_pack_3d(bg_arm, passes, bg_ref_bgr=bg_lit)

    assert float(np.abs(c_lit[830:920, 450:650].astype(np.float32) - c_arm[830:920, 450:650].astype(np.float32)).max()) < 1.0
    passes_opaque = dict(passes)
    passes_opaque.pop("translucency_mask")
    c_opaque = relight_pack_3d(bg_lit, passes_opaque, bg_ref_bgr=bg_lit)
    assert float(np.abs(c_lit[730:780, 440:660].astype(np.float32) - c_opaque[730:780, 440:660].astype(np.float32)).mean()) > 1.0
    assert check_pack_measured_shift([c_lit, c_arm], box)["ok"]
    assert check_pack_ring_halo([c_lit, c_arm], passes["pack_rgba"][..., 3], bg_ref_bgr=bg_lit)["ok"]
    assert check_pack_3d_grounding(c_lit, box, key_dir=(0.55, -0.55), pack_meta=passes["meta"], bg_ref_bgr=bg_lit)["ok"]
