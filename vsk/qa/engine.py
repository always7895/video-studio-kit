"""Advisory QA engine + single-pass media/PCM probe cache (>10x faster): identity, cuts, optical flow & viral audit (HOLD)."""
from __future__ import annotations

import json, math, os, re, subprocess
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

Box = tuple[int, int, int, int]
MIN_POSITIVE_PAIRS, MIN_NEGATIVE_PAIRS, Z95 = 50, 300, 1.959963984540054
class ThresholdNotConfigured(ValueError): pass
class InsufficientSamples(ValueError): pass
_PROBE_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_PCM_CACHE: dict[tuple[Any, ...], Any] = {}

def require_threshold(v) -> float:
    if v is None or isinstance(v, bool) or not isinstance(v, (int, float)) or not -1.0 <= float(v) <= 1.0:
        raise ThresholdNotConfigured("calibrated qa.face_cosine_min in [-1, 1] required (`vsk qa calibrate-face`)")
    return float(v)

_qa = lambda p: p.get("qa") if isinstance(p, Mapping) and isinstance(p.get("qa"), Mapping) else {}
threshold_from_project = lambda p, *, oblique=False: require_threshold(_qa(p).get("face_cosine_min_oblique" if oblique else "face_cosine_min"))
backend_from_project = lambda p: name if (name := _qa(p).get("face_backend", "insightface")) in ("insightface", "yunet_sface") else (_ for _ in ()).throw(ValueError(f"Unknown face backend: {name}"))

def cosine(a, b) -> float:
    import numpy as np; a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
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
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1"); from insightface.app import FaceAnalysis; from ..core import resolve_path
        root = model_root or (str(resolve_path("paths.insightface_root") or "") or None)
        self.app = FaceAnalysis(name=name, providers=["CPUExecutionProvider"], **({"root": root} if root else {})); self.app.prepare(ctx_id=-1, det_size=(640, 640))
    def embeddings(self, bgr_image) -> list: return [f.normed_embedding for f in sorted(self.app.get(bgr_image), key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]), reverse=True)]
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
        return [feat / (np.linalg.norm(feat) or 1.0) for face in sorted(faces if faces is not None else [], key=lambda f: float(f[2])*float(f[3]), reverse=True) for feat in (self.recognizer.feature(self.recognizer.alignCrop(bgr_image, face)).reshape(-1).astype(np.float64),)]

BACKENDS = {"insightface": InsightFaceBackend, "yunet_sface": YuNetSFaceBackend}
make_backend = lambda name, **kw: BACKENDS[name](**kw) if name in BACKENDS else (_ for _ in ()).throw(ValueError(f"Unknown face backend: {name}; choose from {sorted(BACKENDS)}"))

def wilson_interval(successes: int, total: int, z: float = Z95) -> tuple[float, float]:
    if total <= 0 or not 0 <= successes <= total: raise ValueError("Invalid total or successes")
    p, d = successes / total, 1 + z * z / total; c, h = (p + z * z / (2 * total)) / d, z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / d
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
            "fpr_ci95": [round(v, 4) for v in wilson_interval(fp, len(neg))], "tpr": tp / len(pos), "tpr_ci95": [round(v, 4) for v in wilson_interval(tp, len(pos))], "disposition": "HOLD", "note": "advisory only; validate independently."}

scores_from_embeddings = lambda by_p: ([cosine(a, b) for embs in by_p.values() for a, b in combinations(embs, 2)], [cosine(a, b) for (_, ea), (_, eb) in combinations(sorted(by_p.items()), 2) for a in ea for b in eb])
def _imread(path, flags=None): import cv2, numpy as np; return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR if flags is None else flags)

def embeddings_from_faces_dir(backend, faces_dir) -> tuple[dict, int]:
    out, skipped, exts = {}, 0, {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for person in sorted(p for p in Path(faces_dir).iterdir() if p.is_dir()):
        imgs = [i for i in sorted(person.iterdir()) if i.suffix.lower() in exts]
        embs = [found[0] for img in imgs if (f := _imread(img)) is not None and len(found := backend.embeddings(f)) == 1]
        skipped += max(0, len(imgs) - len(embs))
        if len(embs) >= 2: out[person.name] = embs
    return out, skipped

def frame_diffs(frames: Sequence) -> list[float]:
    import numpy as np; return [float(np.abs(np.asarray(frames[i], np.float32) - np.asarray(frames[i - 1], np.float32)).mean()) for i in range(1, len(frames))]

def detect_cuts(diffs: Sequence[float], ratio: float = 6.0, floor: float = 12.0) -> list[int]:
    """Detect single-frame cuts and multi-frame editorial transitions without false duplicate hits."""
    import numpy as np
    if not (n := len(d := np.asarray(diffs, dtype=np.float64))): return []
    scores = np.zeros(n, dtype=np.float64)
    for i in range(n):
        lo, hi = max(0, i - 18), min(n, i + 19); left, right = d[lo:max(lo, i - 5)], d[min(hi, i + 6):hi]
        bw = np.concatenate([left, right]) if (left.size + right.size) >= 3 else np.delete(d[max(0, i - 6):min(n, i + 7)], i - max(0, i - 6))
        med, side_hi = max(float(np.median(bw)) if bw.size else 0.0, 1e-6), max([float(np.median(w)) for w in (left, right) if w.size >= 3] or [max(float(np.median(bw)) if bw.size else 0.0, 1e-6)])
        rs = ss = False; lo_m = hi_m = med
        if left.size >= 3 and right.size >= 3: lm, rm = float(np.median(left)), float(np.median(right)); lo_m, hi_m = max(min(lm, rm), 1e-6), max(lm, rm, 1e-6); rs, ss = hi_m >= 4.0*lo_m, hi_m >= 1.45*lo_m
        v = float(d[i])
        if v > floor and v > 1.5*side_hi and v >= float(np.max(d[max(0, i-2):min(n, i+3)])) and (v > ratio*med or (rs and v > 2.0*hi_m and v > ratio*lo_m) or (ss and v > 2.5*floor and v > 3.2*hi_m and v > 4.5*lo_m)): scores[i] = v
        elif 1 <= i < n - 2 and (c3 := float(np.mean(d[i-1:i+2]))) > floor*0.65 and c3 > 1.35*side_hi and (c3 > ratio*0.55*med or (rs and c3 > 1.6*hi_m and c3 > ratio*0.55*lo_m)) and v >= float(d[i-1]) and v >= float(d[i+1]): scores[i] = c3
    picked = []
    for i in sorted((idx for idx in range(n) if scores[idx] > 0), key=lambda idx: -scores[idx]):
        if all(abs(i - p) >= 6 for p in picked): picked.append(i)
    return sorted(picked)

def freeze_runs(diffs: Sequence[float], eps: float = 0.3, min_len: int = 3) -> list[tuple[int, int]]:
    runs, start = [], None
    for i, v in enumerate(list(diffs) + [float("inf")]):
        if v < eps: start = i if start is None else start
        elif start is not None:
            if i - start >= min_len: runs.append((start, i))
            start = None
    return runs

def in_shot_jumps(diffs: Sequence[float], cuts: Sequence[int], k: float = 4.0, floor: float = 12.0) -> list[int]:
    import numpy as np
    if not (n := len(diffs)): return []
    d, keep = np.asarray(diffs, dtype=np.float64), np.ones(n, dtype=bool)
    for c in cuts: keep[max(0, c - 5):min(n, c + 6)] = False
    if not keep.any(): return []
    gmed = float(np.median(d[keep]))
    return [int(i) for i in np.flatnonzero(keep & (d > floor)) if d[i] > k * max(gmed, float(np.median(nbr)) if (nbr := [float(d[j]) for j in list(range(max(0,i-8),max(0,i-1)))+list(range(min(n,i+2),min(n,i+9))) if keep[j]]) else gmed, 1e-6)]

def alt_ratio(diffs: Sequence[float]) -> float:
    import numpy as np
    if (d := np.asarray(diffs, dtype=np.float64)).size < 4: raise ValueError("Need at least 4 frame differences")
    a, b = float(d[0::2].mean()), float(d[1::2].mean()); return min(a, b) / max(a, b, 1e-6)

is_half_rate = lambda diffs, below=0.3: alt_ratio(diffs) < below
def _iter_cap(path: str, size: tuple[int, int]):
    import cv2; cap = cv2.VideoCapture(str(path))
    try:
        while (got := cap.read())[0]: yield got[1], cv2.cvtColor(cv2.resize(got[1], size), cv2.COLOR_BGR2GRAY)
    finally: cap.release()
video_alt_ratio = lambda path, size=(270, 480): (len(gs := [g for _, g in _iter_cap(path, size)]), alt_ratio(frame_diffs(gs)))

def background_mask(shape: tuple[int, int], boxes: Iterable[Box], margin: float = 0.25):
    import numpy as np; h, w = shape; mask = np.ones((h, w), dtype=bool)
    for x0, y0, x1, y1 in boxes: mx, my = int((x1 - x0) * margin), int((y1 - y0) * margin); mask[max(0, y0-my):min(h, y1+my), max(0, x0-mx):min(w, x1+mx)] = False
    return mask

def background_flow(prev_gray, gray, boxes: Iterable[Box] = ()) -> float:
    import cv2, numpy as np
    mag = np.hypot(*cv2.split(cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)))
    mask = background_mask(gray.shape[:2], boxes); return float(mag[mask].mean()) if mask.any() else 0.0

sequence_flow = lambda frames, boxes_per_frame=None: [background_flow(frames[i-1], frames[i], boxes_per_frame[i] if boxes_per_frame else ()) for i in range(1, len(frames))]

def read_pcm_cached(media_path: str | Path, *, sr: int = 48000, start_s: float = 0.0, dur: float | None = None, ffmpeg: str | None = None):
    """Extract mono float32 PCM cached by (path, mtime_ns, size, sr, start_s, dur, exe)."""
    import numpy as np; from ..post.master import ffmpeg_exe
    p = Path(media_path).resolve(); st = p.stat(); exe = ffmpeg or ffmpeg_exe()
    ck = (str(p), st.st_mtime_ns, st.st_size, int(sr), round(float(start_s), 3), None if dur is None else round(float(dur), 3), exe)
    if (hit := _PCM_CACHE.get(ck)) is not None: return hit
    cmd = [exe, "-hide_banner", "-nostdin", "-v", "error"] + (["-ss", f"{start_s:.3f}"] if start_s > 0 else []) + (["-t", f"{dur:.3f}"] if dur is not None else []) + ["-i", str(p), "-vn", "-ac", "1", "-ar", str(int(sr)), "-f", "s16le", "-"]
    try: raw = subprocess.run(cmd, capture_output=True).stdout
    except OSError: raw = b""
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if len(_PCM_CACHE) >= 16: _PCM_CACHE.clear()
    _PCM_CACHE[ck] = arr; return arr

def probe_media_once(video_path: str | Path, *, seg_ranges: Sequence[tuple[int, int]] = (), want_thumbs: bool = False, need_ebur128: bool = True, ffmpeg: str | None = None) -> dict[str, Any]:
    """Single-pass video+audio extractor cached by (path, mtime_ns, size) so QA/judge/crawl decode MP4 only once."""
    import cv2, numpy as np; from ..post.master import ffmpeg_exe
    p = Path(video_path).resolve(); st = p.stat(); ck = (str(p), st.st_mtime_ns, st.st_size)
    if (ent := _PROBE_CACHE.get(ck)) is None:
        cap = cv2.VideoCapture(str(p)); fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0); w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        g96, g270, hashes, thumbs, frame0, req_map, fi = [], [], [], [], None, {tuple(r): [] for r in seg_ranges}, 0
        try:
            while (got := cap.read())[0] and (fr := got[1]) is not None:
                if fi == 0: frame0 = fr.copy()
                s270 = cv2.cvtColor(cv2.resize(fr, (270, 480)), cv2.COLOR_BGR2GRAY); s96 = cv2.resize(s270, (96, 170), interpolation=cv2.INTER_AREA)
                g270.append(s270.astype(np.float32)); g96.append(s96.astype(np.float32)); sm = cv2.resize(s96, (9, 8), interpolation=cv2.INTER_AREA)
                hashes.append(int("".join("1" if v else "0" for v in (sm[:, 1:] > sm[:, :-1]).flatten()), 2))
                if want_thumbs and fps and fi % max(1, round(fps)) == 0: thumbs.append(cv2.resize(fr, (135, 240)))
                for rk, lst in req_map.items():
                    if rk[0] <= fi < rk[1]: lst.append(fr)
                fi += 1
        finally: cap.release()
        d96 = frame_diffs(g96); ent = {"fps": fps, "width": w, "height": h, "frames": fi, "g96": g96, "g270": g270, "diffs96": d96, "cuts96": detect_cuts(d96), "hashes": hashes, "frame0": frame0, "thumbs": thumbs, "segs": req_map, "pcm48": read_pcm_cached(p, sr=48000, ffmpeg=ffmpeg), "ebur": None, "inv_cache": {}}
        if len(_PROBE_CACHE) >= 4: _PROBE_CACHE.clear()
        _PROBE_CACHE[ck] = ent
    else:
        if missing_r := [tuple(r) for r in seg_ranges if tuple(r) not in ent["segs"]]:
            cap = cv2.VideoCapture(str(p))
            for a, b in missing_r: cap.set(cv2.CAP_PROP_POS_FRAMES, a); ent["segs"][(a, b)] = [fr for _ in range(max(0, b - a)) if (got := cap.read())[0] and (fr := got[1]) is not None]
            cap.release()
        if want_thumbs and not ent["thumbs"]:
            cap, step = cv2.VideoCapture(str(p)), max(1, round(ent["fps"])) if ent["fps"] else 24
            ent["thumbs"] = [cv2.resize(got[1], (135, 240)) for k in range(0, ent["frames"], step) if (cap.set(cv2.CAP_PROP_POS_FRAMES, k), got := cap.read())[1][0] and got[1] is not None]; cap.release()
    if need_ebur128 and ent["ebur"] is None:
        try: log = subprocess.run([ffmpeg or ffmpeg_exe(), "-hide_banner", "-nostdin", "-i", str(p), "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
        except OSError: log = ""
        val = lambda pat: float(m[-1]) if (m := re.findall(pat, log)) and m[-1] != "-inf" else None; ent["ebur"] = (val(r"I:\s+(-?[\d.]+|-inf) LUFS"), val(r"Peak:\s+(-?[\d.]+|-inf) dBFS"))
    return ent

def audio_metrics(video_path, ffmpeg: str | None = None) -> dict:
    """EBU R128 loudness and anti-synthesis spectral entropy/peak screen."""
    import numpy as np; pr = probe_media_once(video_path, need_ebur128=True, ffmpeg=ffmpeg)
    if (x := pr["pcm48"][::3]).size < 4096: return {"has_audio": False}
    pwr = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, 2048)[::1024] * np.hanning(2048), axis=1)) ** 2
    pwr = pwr[pwr.sum(axis=1) > 1e-6 * max(float(pwr.sum(axis=1).max()), 1e-12)]
    if not len(pwr) or not pwr.sum(): return {"has_audio": True, "silent": True, "synthetic_suspect": False}
    p, (lufs, tp) = pwr / pwr.sum(axis=1, keepdims=True), pr["ebur"] or (None, None)
    ent, pk = float(np.median(-(p * np.log(p + 1e-12)).sum(axis=1) / math.log(p.shape[1]))), float(np.median(p.max(axis=1)))
    return {"has_audio": True, "integrated_lufs": lufs, "true_peak_dbtp": tp, "spectral_entropy": round(ent, 4), "peak_bin_ratio": round(pk, 4), "synthetic_suspect": ent < 0.3 or pk > 0.35}

def viral_audit(video_path, manifest_path=None, out_dir=None, *, ffmpeg: str | None = None, spec: dict | None = None) -> dict:
    """Screen a vertical/horizontal film using single-pass cached probe; emits contact_1s.png, frame0.png & qa_report.json (HOLD)."""
    import cv2, numpy as np
    video, out = Path(video_path), Path(out_dir) if out_dir else Path(video_path).with_name(Path(video_path).stem + "_qa"); out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8")) if manifest_path else {}
    s = {"width": 1080, "height": 1920, "fps": 24, "duration_s": float(manifest.get("duration", 30.0)), "static_tail_max_s": 2.5, "pack_scale_max": 1.0, "pack_jitter_max_px": 0.1, "lufs": -14.0, "true_peak_max_db": -1.0, **(spec or {})}
    if manifest_path and "placements" in manifest: places = manifest["placements"]
    elif manifest_path:
        cap = cv2.VideoCapture(str(video)); fps0 = float(cap.get(cv2.CAP_PROP_FPS) or s["fps"]); cap.release(); places, t = [], 0.0
        for sh in manifest.get("shots", []) + ([manifest["endcard"]] if isinstance(manifest.get("endcard"), dict) else []):
            if pk := sh.get("pack"):
                sc = pk.get("scale") or ((max(pk["box"][2]/img.shape[1], pk["box"][3]/img.shape[0])) if pk.get("path") and (img := _imread(Path(manifest_path).parent / pk["path"], -1)) is not None else None)
                places.append({"box": pk["box"], "scale": sc, "jitter_px": pk.get("jitter_px", 0.0), "frame": int(round((t+sh["dur"]/2)*fps0)), "frames": [round(t*fps0), round((t+sh["dur"])*fps0)]})
            t += float(sh["dur"])
    else: places = []
    seg_reqs = [((st := int((p.get("frames") or [max(0, int(p.get("frame", 0)) - 12)])[0])), st + 15) for p in places]
    pr = probe_media_once(video, seg_ranges=seg_reqs, want_thumbs=True, need_ebur128=True, ffmpeg=ffmpeg)
    fps, width, height, grays, hashes, thumbs, frame0, diffs, cuts = pr["fps"], pr["width"], pr["height"], pr["g96"], pr["hashes"], pr["thumbs"], pr["frame0"], pr["diffs96"], pr["cuts96"]
    bounds = [0] + [c + 1 for c in cuts] + [len(grays)]; samples = [hashes[a:b][::max(1, (b - a) // 8)] for a, b in zip(bounds, bounds[1:])]
    reused, zooms = [[i, j] for i, j in combinations(range(len(samples)), 2) if samples[i] and sum(any((h ^ q).bit_count() <= 6 for q in samples[j]) for h in samples[i]) / len(samples[i]) >= 0.5], {}
    if places and s["width"] == width and s["height"] == height:
        from ..invariants import check_pack_measured_shift, check_pack_sharpness_ratio
        for idx, (p, rk) in enumerate(zip(places, seg_reqs)):
            if sfr := pr["segs"].get(rk):
                p["jitter_px"], mid = check_pack_measured_shift(sfr, p["box"])["max_shift_px"], sfr[min(len(sfr)//2, len(sfr)-1)]
                p["sharpness_ratio"] = check_pack_sharpness_ratio(mid, p["box"])["ratio"]
                x, y, w, h = (int(v) for v in p["box"]); zooms["pack" if not zooms else f"pack_{idx}"] = cv2.resize(mid[max(0,y-20):y+h+20, max(0,x-20):x+w+20], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    tail, exp_s = next((k for k, d in enumerate(reversed(diffs)) if d >= 0.3), len(diffs)), len(manifest.get("shots", [])) + bool(manifest.get("endcard")) if manifest else None
    try: audio = audio_metrics(video, ffmpeg)
    except FileNotFoundError: audio = {"skipped": "ffmpeg not found"}
    dur_s, f0_m, st_s = round(len(grays)/fps, 3) if fps else None, round(float(np.mean(diffs[:3])), 3) if diffs else 0.0, round(tail/fps, 3) if fps and tail else 0.0
    flags = [k for k, bad in {"resolution": (width, height) != (s["width"], s["height"]), "fps": abs(fps - s["fps"]) > 0.01, "duration": dur_s is None or abs(dur_s - s["duration_s"]) > 0.1,
        "shot_count": exp_s is not None and exp_s != len(bounds) - 1, "reused_segments": bool(reused), "static_frame0": f0_m < 0.5, "static_tail": st_s > s["static_tail_max_s"],
        "pack_scale": any((p.get("scale") or 0) > s["pack_scale_max"] for p in places), "pack_jitter": any(p.get("jitter_px", 0.0) > s["pack_jitter_max_px"] for p in places),
        "loudness": audio.get("integrated_lufs") is not None and abs(audio["integrated_lufs"] - s["lufs"]) > 1.0, "true_peak": audio.get("true_peak_dbtp") is not None and audio["true_peak_dbtp"] > s["true_peak_max_db"],
        "no_audio": audio.get("has_audio") is False or bool(audio.get("silent") or audio.get("skipped")), "synthetic_audio": bool(audio.get("synthetic_suspect"))}.items() if bad]
    report = {"video": video.name, "width": width, "height": height, "fps": round(fps, 3), "frames": len(grays), "duration_s": dur_s, "cuts": cuts, "shots_detected": len(bounds) - 1,
              "shots_expected": exp_s, "reused_segments": reused, "frame0_motion": f0_m, "static_tail_s": st_s, "packs": places, "audio": audio, "flags": flags, "artifacts": [], "disposition": "HOLD", "note": "advisory screen; human sign-off required"}
    rows = [np.hstack(thumbs[i:i+10] + [np.zeros_like(thumbs[0])] * (10 - len(thumbs[i:i+10]))) for i in range(0, len(thumbs), 10)] if thumbs else []
    for name, img in ({"contact_1s.png": np.vstack(rows) if rows else None, "frame0.png": frame0} | {f"{k}_zoom_200.png" if k != "pack" else "pack_zoom_200.png": v for k, v in zooms.items()}).items():
        if img is not None and img.size: cv2.imencode(".png", img)[1].tofile(str(out / name)); report["artifacts"].append(name)
    (out / "qa_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8"); return report
