"""Advisory QA engine: identity, calibration, cuts/freezes/jumps, half-rate, optical flow & viral audit (HOLD)."""
from __future__ import annotations
import json, math, os, re, subprocess
from itertools import combinations
from pathlib import Path
from typing import Iterable, Mapping, Sequence

Box = tuple[int, int, int, int]
MIN_POSITIVE_PAIRS, MIN_NEGATIVE_PAIRS, Z95 = 50, 300, 1.959963984540054
class ThresholdNotConfigured(ValueError): pass
class InsufficientSamples(ValueError): pass

def require_threshold(v) -> float:
    if v is None or isinstance(v, bool) or not isinstance(v, (int, float)) or not -1.0 <= float(v) <= 1.0:
        raise ThresholdNotConfigured("calibrated qa.face_cosine_min in [-1, 1] required (`vsk qa calibrate-face`)")
    return float(v)

_qa = lambda p: p.get("qa") if isinstance(p, Mapping) and isinstance(p.get("qa"), Mapping) else {}
threshold_from_project = lambda p, *, oblique=False: require_threshold(_qa(p).get("face_cosine_min_oblique" if oblique else "face_cosine_min"))

def backend_from_project(project: Mapping) -> str:
    if (name := _qa(project).get("face_backend", "insightface")) not in ("insightface", "yunet_sface"): raise ValueError(f"Unknown face backend: {name}")
    return name

def cosine(a, b) -> float:
    import numpy as np
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if (d := float(np.linalg.norm(a) * np.linalg.norm(b))) == 0.0: raise ValueError("Zero-norm embedding")
    return float(np.dot(a, b) / d)

def score_identity(references: Sequence, candidate, threshold: float | None = None) -> dict:
    t = require_threshold(threshold); best = max(cosine(r, candidate) for r in references)
    return {"best_cosine": round(best, 4), "threshold": t, "flag_for_review": best < t, "disposition": "HOLD"}

def score_frames(references: Sequence, frame_embeddings: Mapping[int, object], threshold: float | None = None) -> dict:
    t = require_threshold(threshold); scores = {f: score_identity(references, e, t) for f, e in frame_embeddings.items()}
    return {"frames": scores, "low_frames": sorted(f for f, s in scores.items() if s["flag_for_review"]), "disposition": "HOLD"}

class FaceBackend:
    name = "base"
    def embeddings(self, bgr_image) -> list: raise NotImplementedError

class InsightFaceBackend(FaceBackend):
    name = "insightface"
    def __init__(self, model_root: str | None = None, name: str = "buffalo_l") -> None:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
        from insightface.app import FaceAnalysis; from ..core import resolve_path
        root = model_root or (str(resolve_path("paths.insightface_root") or "") or None)
        self.app = FaceAnalysis(name=name, providers=["CPUExecutionProvider"], **({"root": root} if root else {})); self.app.prepare(ctx_id=-1, det_size=(640, 640))
    def embeddings(self, bgr_image) -> list:
        return [f.normed_embedding for f in sorted(self.app.get(bgr_image), key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]), reverse=True)]

ArcFaceEngine = InsightFaceBackend

class YuNetSFaceBackend(FaceBackend):
    name = "yunet_sface"
    def __init__(self, yunet_path: str | None = None, sface_path: str | None = None) -> None:
        import cv2; from ..core import resolve_path
        y, s = yunet_path or str(resolve_path("paths.yunet_onnx") or ""), sface_path or str(resolve_path("paths.sface_onnx") or "")
        if not (y and s and os.path.isfile(y) and os.path.isfile(s)): raise FileNotFoundError("YuNet/SFace ONNX files not found")
        self.detector, self.recognizer = cv2.FaceDetectorYN.create(y, "", (320, 320)), cv2.FaceRecognizerSF.create(s, "")
    def embeddings(self, bgr_image) -> list:
        import numpy as np; self.detector.setInputSize((bgr_image.shape[1], bgr_image.shape[0])); _, faces = self.detector.detect(bgr_image)
        return [feat / (np.linalg.norm(feat) or 1.0) for face in sorted(faces if faces is not None else [], key=lambda f: float(f[2])*float(f[3]), reverse=True)
                for feat in (self.recognizer.feature(self.recognizer.alignCrop(bgr_image, face)).reshape(-1).astype(np.float64),)]

BACKENDS = {"insightface": InsightFaceBackend, "yunet_sface": YuNetSFaceBackend}
def make_backend(name: str, **kwargs) -> FaceBackend:
    if name not in BACKENDS: raise ValueError(f"Unknown face backend: {name}; choose from {sorted(BACKENDS)}")
    return BACKENDS[name](**kwargs)

def wilson_interval(successes: int, total: int, z: float = Z95) -> tuple[float, float]:
    if total <= 0 or not 0 <= successes <= total: raise ValueError("Invalid total or successes")
    p, d = successes / total, 1 + z * z / total
    c, h = (p + z * z / (2 * total)) / d, z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / d
    return (0.0 if successes == 0 else max(0.0, c - h), 1.0 if successes == total else min(1.0, c + h))

def recommend_threshold(positive: Sequence[float], negative: Sequence[float], *, max_fpr: float = 0.01, min_positive: int = MIN_POSITIVE_PAIRS, min_negative: int = MIN_NEGATIVE_PAIRS) -> dict:
    pos, neg = [float(x) for x in positive], [float(x) for x in negative]
    if len(pos) < min_positive or len(neg) < min_negative: raise InsufficientSamples(f"need >= {min_positive} pos and >= {min_negative} neg pairs; got {len(pos)} and {len(neg)}")
    if not all(math.isfinite(x) for x in pos + neg) or not 0.0 < max_fpr < 1.0: raise ValueError("Invalid scores or max_fpr")
    fpr = lambda t: sum(1 for x in neg if x >= t) / len(neg)
    rep = math.ceil(next(t for t in sorted([math.nextafter(x, math.inf) for x in set(neg)] + [max(neg + pos) + 1e-9]) if fpr(t) <= max_fpr) * 1e4) / 1e4
    while fpr(rep) > max_fpr: rep = round(rep + 1e-4, 4)
    fp, tp = sum(1 for x in neg if x >= rep), sum(1 for x in pos if x >= rep)
    return {"threshold": rep, "max_fpr": max_fpr, "positive_pairs": len(pos), "negative_pairs": len(neg), "fpr": fp / len(neg),
            "fpr_ci95": [round(v, 4) for v in wilson_interval(fp, len(neg))], "tpr": tp / len(pos),
            "tpr_ci95": [round(v, 4) for v in wilson_interval(tp, len(pos))], "disposition": "HOLD", "note": "advisory only; validate independently."}

scores_from_embeddings = lambda by_p: ([cosine(a, b) for embs in by_p.values() for a, b in combinations(embs, 2)],
                                       [cosine(a, b) for (_, ea), (_, eb) in combinations(sorted(by_p.items()), 2) for a in ea for b in eb])

def _imread(path, flags=None):
    import cv2, numpy as np
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR if flags is None else flags)

def embeddings_from_faces_dir(backend, faces_dir) -> tuple[dict, int]:
    out, skipped = {}, 0
    for person in sorted(p for p in Path(faces_dir).iterdir() if p.is_dir()):
        embs = []
        for img in sorted(i for i in person.iterdir() if i.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}):
            found = backend.embeddings(f) if (f := _imread(img)) is not None else []
            embs += found if len(found) == 1 else []; skipped += len(found) != 1
        if len(embs) >= 2: out[person.name] = embs
    return out, skipped

def frame_diffs(frames: Sequence) -> list[float]:
    import numpy as np
    return [float(np.abs(np.asarray(frames[i], np.float32) - np.asarray(frames[i - 1], np.float32)).mean()) for i in range(1, len(frames))]

def detect_cuts(diffs: Sequence[float], ratio: float = 6.0, floor: float = 12.0) -> list[int]:
    """Detect single-frame cuts and multi-frame editorial transitions without false duplicate hits."""
    import numpy as np
    d = np.asarray(diffs, dtype=np.float64)
    if d.size == 0:
        return []
    n = len(d)
    scores = np.zeros(n, dtype=np.float64)
    for i in range(n):
        lo, hi = max(0, i - 18), min(n, i + 19)
        left, right = d[lo : max(lo, i - 5)], d[min(hi, i + 6) : hi]
        base_win = np.concatenate([left, right]) if (left.size + right.size) >= 3 else np.delete(d[max(0, i - 6) : min(n, i + 7)], i - max(0, i - 6))
        med = max(float(np.median(base_win)) if base_win.size else 0.0, 1e-6)
        side_meds = [float(np.median(w)) for w in (left, right) if w.size >= 3]
        side_hi = max(side_meds) if side_meds else med
        regime_shift, side_shift, lo_m, hi_m = False, False, med, med
        if left.size >= 3 and right.size >= 3:
            lm, rm = float(np.median(left)), float(np.median(right))
            lo_m, hi_m = max(min(lm, rm), 1e-6), max(lm, rm, 1e-6)
            regime_shift = hi_m >= 4.0 * lo_m
            side_shift = hi_m >= 1.45 * lo_m
        v = float(d[i])
        local_peak = v >= float(np.max(d[max(0, i - 2) : min(n, i + 3)]))
        if v > floor and v > 1.5 * side_hi and local_peak and (v > ratio * med or (regime_shift and v > 2.0 * hi_m and v > ratio * lo_m) or (side_shift and v > 2.5 * floor and v > 3.2 * hi_m and v > 4.5 * lo_m)):
            scores[i] = v
        elif i >= 1 and i + 2 < n:
            c3 = float(np.mean(d[i - 1 : i + 2]))
            if c3 > floor * 0.65 and c3 > 1.35 * side_hi and (c3 > (ratio * 0.55) * med or (regime_shift and c3 > 1.6 * hi_m and c3 > (ratio * 0.55) * lo_m)) and float(d[i]) >= float(d[i - 1]) and float(d[i]) >= float(d[i + 1]):
                scores[i] = c3
    picked: list[int] = []
    for i in sorted((idx for idx in range(n) if scores[idx] > 0), key=lambda idx: -scores[idx]):
        if all(abs(i - p) >= 6 for p in picked):
            picked.append(i)
    return sorted(picked)

def freeze_runs(diffs: Sequence[float], eps: float = 0.3, min_len: int = 3) -> list[tuple[int, int]]:
    runs, start = [], None
    for i, v in enumerate(list(diffs) + [float("inf")]):
        if v < eps: start = i if start is None else start
        else:
            if start is not None and i - start >= min_len: runs.append((start, i))
            start = None
    return runs

def in_shot_jumps(diffs: Sequence[float], cuts: Sequence[int], k: float = 4.0, floor: float = 12.0) -> list[int]:
    import numpy as np
    d, n = np.asarray(diffs, dtype=np.float64), len(diffs)
    if n == 0:
        return []
    cut_zone = {j for c in cuts for j in range(max(0, c - 5), min(n, c + 6))}
    keep = np.array([i not in cut_zone for i in range(n)], dtype=bool)
    if not keep.any():
        return []
    global_med = float(np.median(d[keep]))
    out = []
    for i in range(n):
        if not keep[i]:
            continue
        nbrs = [float(d[j]) for j in list(range(max(0, i - 8), max(0, i - 1))) + list(range(min(n, i + 2), min(n, i + 9))) if keep[j]]
        local_med = float(np.median(nbrs)) if nbrs else global_med
        ref_med = max(global_med, local_med, 1e-6)
        if d[i] > floor and d[i] > k * ref_med:
            out.append(i)
    return out

def alt_ratio(diffs: Sequence[float]) -> float:
    import numpy as np
    if (d := np.asarray(diffs, dtype=np.float64)).size < 4: raise ValueError("Need at least 4 frame differences")
    a, b = float(d[0::2].mean()), float(d[1::2].mean()); return min(a, b) / max(a, b, 1e-6)

is_half_rate = lambda diffs, below=0.3: alt_ratio(diffs) < below

def _gray_frames(path: str, size: tuple[int, int]):
    import cv2; cap = cv2.VideoCapture(str(path))
    try:
        while (got := cap.read())[0]: yield got[1], cv2.cvtColor(cv2.resize(got[1], size), cv2.COLOR_BGR2GRAY)
    finally: cap.release()

def video_alt_ratio(path: str, size: tuple[int, int] = (270, 480)) -> tuple[int, float]:
    grays = [g for _, g in _gray_frames(path, size)]; return len(grays), alt_ratio(frame_diffs(grays))

def background_mask(shape: tuple[int, int], boxes: Iterable[Box], margin: float = 0.25):
    import numpy as np; h, w = shape; mask = np.ones((h, w), dtype=bool)
    for x0, y0, x1, y1 in boxes:
        mx, my = int((x1 - x0) * margin), int((y1 - y0) * margin)
        mask[max(0, y0 - my):min(h, y1 + my), max(0, x0 - mx):min(w, x1 + mx)] = False
    return mask

def background_flow(prev_gray, gray, boxes: Iterable[Box] = ()) -> float:
    import cv2, numpy as np
    mag = np.hypot(*cv2.split(cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)))
    mask = background_mask(gray.shape[:2], boxes); return float(mag[mask].mean()) if mask.any() else 0.0

sequence_flow = lambda frames, boxes_per_frame=None: [background_flow(frames[i-1], frames[i], boxes_per_frame[i] if boxes_per_frame else ()) for i in range(1, len(frames))]

def audio_metrics(video_path, ffmpeg: str | None = None) -> dict:
    """EBU R128 loudness and anti-synthesis spectral entropy/peak screen."""
    import numpy as np; from ..post.master import ffmpeg_exe
    exe = ffmpeg or ffmpeg_exe()
    log = subprocess.run([exe, "-hide_banner", "-nostdin", "-i", str(video_path), "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
    pcm = subprocess.run([exe, "-hide_banner", "-nostdin", "-v", "error", "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], capture_output=True).stdout
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if x.size < 4096: return {"has_audio": False}
    power = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, 2048)[::1024] * np.hanning(2048), axis=1)) ** 2
    power = power[power.sum(axis=1) > 1e-6 * max(float(power.sum(axis=1).max()), 1e-12)]
    if not len(power) or not power.sum(): return {"has_audio": True, "silent": True, "synthetic_suspect": False}
    p = power / power.sum(axis=1, keepdims=True)
    ent, pk = float(np.median(-(p * np.log(p + 1e-12)).sum(axis=1) / math.log(p.shape[1]))), float(np.median(p.max(axis=1)))
    val = lambda pat: float(m[-1]) if (m := re.findall(pat, log)) and m[-1] != "-inf" else None
    return {"has_audio": True, "integrated_lufs": val(r"I:\s+(-?[\d.]+|-inf) LUFS"), "true_peak_dbtp": val(r"Peak:\s+(-?[\d.]+|-inf) dBFS"),
            "spectral_entropy": round(ent, 4), "peak_bin_ratio": round(pk, 4), "synthetic_suspect": ent < 0.3 or pk > 0.35}

def _placements(manifest: dict, base: Path, fps: float) -> list[dict]:
    if "placements" in manifest: return manifest["placements"]
    out, t = [], 0.0
    for shot in manifest.get("shots", []) + ([manifest["endcard"]] if isinstance(manifest.get("endcard"), dict) else []):
        if pack := shot.get("pack"):
            sc = pack.get("scale")
            if sc is None and (img := _imread(base / pack["path"], -1)) is not None: sc = max(pack["box"][2] / img.shape[1], pack["box"][3] / img.shape[0])
            out.append({"box": pack["box"], "scale": sc, "jitter_px": pack.get("jitter_px", 0.0), "frame": int(round((t + shot["dur"] / 2) * fps))})
        t += float(shot["dur"])
    return out

def viral_audit(video_path, manifest_path=None, out_dir=None, *, ffmpeg: str | None = None, spec: dict | None = None) -> dict:
    """Screen a 30 s vertical film; emits contact_1s.png, frame0.png, pack_zoom_200.png and qa_report.json (HOLD)."""
    import cv2, numpy as np; from ..post.master import ffmpeg_exe
    video, out = Path(video_path), Path(out_dir) if out_dir else Path(video_path).with_name(Path(video_path).stem + "_qa")
    out.mkdir(parents=True, exist_ok=True); manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8")) if manifest_path else {}
    s = {"width": 1080, "height": 1920, "fps": 24, "duration_s": float(manifest.get("duration", 30.0)), "static_tail_max_s": 2.5, "pack_scale_max": 1.0, "pack_jitter_max_px": 0.1, "lufs": -14.0, "true_peak_max_db": -1.0, **(spec or {})}
    cap = cv2.VideoCapture(str(video)); fps, width, height = cap.get(cv2.CAP_PROP_FPS) or 0.0, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); cap.release()
    places = _placements(manifest, Path(manifest_path).parent, fps or s["fps"]) if manifest_path else []
    zoom_at = {}
    for p in places:
        if "frame" in p: zoom_at.setdefault(p["frame"], []).append(p)
    grays, hashes, thumbs, frame0, zooms = [], [], [], None, {}
    for i, (bgr, gray) in enumerate(_gray_frames(str(video), (96, 170))):
        frame0 = bgr if i == 0 else frame0; grays.append(gray.astype(np.float32)); sm = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
        hashes.append(int("".join("1" if v else "0" for v in (sm[:, 1:] > sm[:, :-1]).flatten()), 2))
        if fps and i % max(1, round(fps)) == 0: thumbs.append(cv2.resize(bgr, (135, 240)))
        for idx, p in enumerate(zoom_at.get(i, [])):
            key = "pack" if not zooms and idx == 0 else f"pack_{len(zooms)}"
            x, y, w, h = (int(v) for v in p["box"]); zooms[key] = cv2.resize(bgr[max(0, y-20):y+h+20, max(0, x-20):x+w+20], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    # Real pixel-level pack shift & sharpness verification inside encoded MP4 frames
    if places and s["width"] == width and s["height"] == height:
        from ..invariants import check_pack_measured_shift, check_pack_sharpness_ratio
        base_m = Path(manifest_path).parent if manifest_path else video.parent
        for p in places:
            seg_st = int((p.get("frames") or [max(0, int(p.get("frame", 0)) - 12)])[0])
            cap2 = cv2.VideoCapture(str(video)); cap2.set(cv2.CAP_PROP_POS_FRAMES, seg_st)
            seg_fr = [fr for _ in range(15) if (got := cap2.read())[0] and (fr := got[1]) is not None]
            cap2.release()
            if seg_fr:
                sh_r = check_pack_measured_shift(seg_fr, p["box"])
                p["jitter_px"] = sh_r["max_shift_px"]
                p["sharpness_ratio"] = check_pack_sharpness_ratio(seg_fr[min(len(seg_fr)//2, 7)], p["box"])["ratio"]
    diffs = frame_diffs(grays); cuts = detect_cuts(diffs); bounds = [0] + [c + 1 for c in cuts] + [len(grays)]
    samples = [hashes[a:b][::max(1, (b - a) // 8)] for a, b in zip(bounds, bounds[1:])]
    reused = [[i, j] for i, j in combinations(range(len(samples)), 2) if samples[i] and sum(any((h ^ q).bit_count() <= 6 for q in samples[j]) for h in samples[i]) / len(samples[i]) >= 0.5]
    tail, expected = next((k for k, d in enumerate(reversed(diffs)) if d >= 0.3), len(diffs)), len(manifest.get("shots", [])) + bool(manifest.get("endcard")) if manifest else None
    try: audio = audio_metrics(video, ffmpeg or ffmpeg_exe())
    except FileNotFoundError: audio = {"skipped": "ffmpeg not found"}
    dur_s, f0_m, st_s = round(len(grays) / fps, 3) if fps else None, round(float(np.mean(diffs[:3])), 3) if diffs else 0.0, round(tail / fps, 3) if fps and tail else 0.0
    flags = [k for k, bad in {
        "resolution": (width, height) != (s["width"], s["height"]), "fps": abs(fps - s["fps"]) > 0.01, "duration": dur_s is None or abs(dur_s - s["duration_s"]) > 0.1,
        "shot_count": expected is not None and expected != len(bounds) - 1, "reused_segments": bool(reused), "static_frame0": f0_m < 0.5, "static_tail": st_s > s["static_tail_max_s"],
        "pack_scale": any((p.get("scale") or 0) > s["pack_scale_max"] for p in places), "pack_jitter": any(p.get("jitter_px", 0.0) > s["pack_jitter_max_px"] for p in places),
        "loudness": audio.get("integrated_lufs") is not None and abs(audio["integrated_lufs"] - s["lufs"]) > 1.0,
        "true_peak": audio.get("true_peak_dbtp") is not None and audio["true_peak_dbtp"] > s["true_peak_max_db"],
        "no_audio": audio.get("has_audio") is False or bool(audio.get("silent") or audio.get("skipped")), "synthetic_audio": bool(audio.get("synthetic_suspect"))}.items() if bad]
    report = {"video": video.name, "width": width, "height": height, "fps": round(fps, 3), "frames": len(grays), "duration_s": dur_s, "cuts": cuts,
              "shots_detected": len(bounds) - 1, "shots_expected": expected, "reused_segments": reused, "frame0_motion": f0_m, "static_tail_s": st_s,
              "packs": places, "audio": audio, "flags": flags, "artifacts": [], "disposition": "HOLD", "note": "advisory screen; human sign-off required"}
    rows = [np.hstack(thumbs[i:i+10] + [np.zeros_like(thumbs[0])] * (10 - len(thumbs[i:i+10]))) for i in range(0, len(thumbs), 10)] if thumbs else []
    extras = {f"{k}_zoom_200.png" if k != "pack" else "pack_zoom_200.png": v for k, v in zooms.items()}
    for name, img in ({"contact_1s.png": np.vstack(rows) if rows else None, "frame0.png": frame0} | extras).items():
        if img is not None and img.size: cv2.imencode(".png", img)[1].tofile(str(out / name)); report["artifacts"].append(name)
    (out / "qa_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
