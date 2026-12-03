"""Multi-platform publishing bundle builder with preflight QA/compliance checks and strict HOLD gate."""
from __future__ import annotations
import hashlib, json, os, urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

PLATFORM_SPECS: dict[str, dict[str, Any]] = {
    "youtube": {
        "endpoint": "https://www.googleapis.com/upload/youtube/v3/videos?uploadType=resumable&part=snippet,status",
        "method": "POST", "token_env": "YT_ACCESS_TOKEN", "max_dur_s": 60.0, "max_title": 100, "max_desc": 5000, "tag_prefix": "#Shorts",
    },
    "instagram": {
        "endpoint": "https://graph.facebook.com/v21.0/{IG_USER_ID}/media",
        "method": "POST", "token_env": "IG_ACCESS_TOKEN", "max_dur_s": 90.0, "max_title": 100, "max_desc": 2200, "tag_prefix": "#Reels",
    },
    "tiktok": {
        "endpoint": "https://open.tiktokapis.com/v2/post/publish/video/init/",
        "method": "POST", "token_env": "TIKTOK_ACCESS_TOKEN", "max_dur_s": 600.0, "max_title": 150, "max_desc": 2200, "tag_prefix": "",
    },
    "line_voom": {
        "endpoint": "https://api.line.me/v2/bot/message/broadcast",
        "method": "POST", "token_env": "LINE_VOOM_ACCESS_TOKEN", "max_dur_s": 60.0, "max_title": 100, "max_desc": 1000, "tag_prefix": "",
    },
    "x": {
        "endpoint": "https://upload.twitter.com/1.1/media/upload.json",
        "method": "POST", "token_env": "X_ACCESS_TOKEN", "max_dur_s": 140.0, "max_title": 120, "max_desc": 280, "tag_prefix": "",
    },
    "threads": {
        "endpoint": "https://graph.threads.net/v1.0/me/threads",
        "method": "POST", "token_env": "THREADS_ACCESS_TOKEN", "max_dur_s": 300.0, "max_title": 120, "max_desc": 500, "tag_prefix": "",
    },
}

_sha256 = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def _probe_video(video: Path) -> dict[str, Any]:
    try:
        import cv2
        cap = cv2.VideoCapture(str(video))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps, n = float(cap.get(cv2.CAP_PROP_FPS) or 0.0), int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        return {"width": w, "height": h, "fps": round(fps, 3), "duration_s": round(n / fps, 3) if fps > 0 else 0.0}
    except Exception:
        return {}

def _format_caption(meta: Mapping[str, Any], spec: Mapping[str, Any]) -> str:
    parts = [str(meta.get("description") or meta.get("title") or "").strip()]
    tags = [f"#{str(t).lstrip('#')}" for t in (meta.get("hashtags") or [])]
    if spec["tag_prefix"] and spec["tag_prefix"] not in tags:
        tags.insert(0, spec["tag_prefix"])
    if tags:
        parts.append(" ".join(tags))
    if attr := str(meta.get("attribution") or "").strip():
        parts.append(attr)
    text = "\n\n".join(p for p in parts if p)
    return text if len(text) <= spec["max_desc"] else text[: max(1, spec["max_desc"] - 1)]

def preflight_check(
    video_path: str | Path,
    meta: Mapping[str, Any],
    *,
    qa_report_path: str | Path | None = None,
    forbidden_terms: Sequence[str] = (),
    target_platforms: Sequence[str] = tuple(PLATFORM_SPECS),
) -> dict[str, Any]:
    """Verify file integrity, QA bounds, duration limits, and copy compliance prior to bundling."""
    video = Path(video_path)
    if not video.is_file():
        raise FileNotFoundError(video)
    errors, probe = [], _probe_video(video)
    sha, size = _sha256(video), video.stat().st_size
    from .invariants import nfkc_normalize
    text_blob = nfkc_normalize(json.dumps({"title": meta.get("title", ""), "desc": meta.get("description", ""), "tags": meta.get("hashtags", [])}, ensure_ascii=False))
    for term in forbidden_terms:
        nt = nfkc_normalize(term)
        if nt and nt in text_blob:
            errors.append(f"forbidden term in copy: {term}")
    qa = json.loads(Path(qa_report_path).read_text(encoding="utf-8")) if qa_report_path and Path(qa_report_path).is_file() else {}
    if qa:
        aud = qa.get("audio") or {}
        lufs, tp = aud.get("integrated_lufs"), aud.get("true_peak_dbtp")
        if lufs is not None and not (-14.6 <= float(lufs) <= -13.4):
            errors.append(f"LUFS out of [-14.6, -13.4]: {lufs}")
        if tp is not None and float(tp) > -1.0:
            errors.append(f"true peak > -1.0 dBTP: {tp}")
        if aud.get("synthetic_suspect") is True:
            errors.append("synthetic audio suspected")
        for p in qa.get("packs") or []:
            if (p.get("scale") or 0) > 1.0 + 1e-9 or p.get("jitter_px", 0.0) > 0.1:
                errors.append(f"pack violation scale={p.get('scale')} jitter={p.get('jitter_px')}")
    dur = float(meta.get("duration_s") or qa.get("duration_s") or probe.get("duration_s") or 0.0)
    for plat in target_platforms:
        if plat not in PLATFORM_SPECS:
            errors.append(f"unsupported platform: {plat}")
        elif dur > PLATFORM_SPECS[plat]["max_dur_s"]:
            errors.append(f"{plat}: duration {dur}s exceeds limit {PLATFORM_SPECS[plat]['max_dur_s']}s")
    return {"video": str(video).replace("\\", "/"), "bytes": size, "sha256": sha, "duration_s": dur, "probe": probe, "errors": errors, "ok": not errors, "disposition": "HOLD"}

def _export_cover(video: Path, cover_path: Path, at_s: float = 0.5) -> str | None:
    try:
        import cv2
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, round(at_s * fps)))
        ok, fr = cap.read()
        cap.release()
        if ok and fr is not None and fr.size:
            cv2.imencode(".jpg", fr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(str(cover_path))
            return str(cover_path).replace("\\", "/")
    except Exception:
        return None
    return None

def prepare_publish_bundle(
    video_path: str | Path,
    meta: Mapping[str, Any],
    platforms: Sequence[str],
    out_dir: str | Path,
    *,
    qa_report_path: str | Path | None = None,
    forbidden_terms: Sequence[str] = (),
) -> dict[str, Any]:
    """Emit dry-run publish payloads, cover image, and HOLD governance lock for manual sign-off."""
    check = preflight_check(video_path, meta, qa_report_path=qa_report_path, forbidden_terms=forbidden_terms, target_platforms=platforms)
    if not check["ok"]:
        raise ValueError("Preflight failed: " + "; ".join(check["errors"]))
    od, video = Path(out_dir), Path(video_path)
    od.mkdir(parents=True, exist_ok=True)
    cover = _export_cover(video, od / "cover.jpg", float(meta.get("cover_at_s", 0.5)))
    title = str(meta.get("title") or video.stem).strip()
    requests_out = []
    for plat in platforms:
        spec = PLATFORM_SPECS[plat]
        cap = _format_caption(meta, spec)
        t_trimmed = title[: spec["max_title"]]
        if plat == "youtube":
            payload = {"snippet": {"title": t_trimmed, "description": cap, "categoryId": str(meta.get("category_id", "22")), "tags": list(meta.get("hashtags") or [])}, "status": {"privacyStatus": "private"}}
        elif plat == "tiktok":
            payload = {"post_info": {"title": cap, "privacy_level": "SELF_ONLY", "disable_duet": False}, "source_info": {"source": "FILE_UPLOAD", "video_size": check["bytes"]}}
        elif plat == "instagram":
            payload = {"media_type": "REELS", "caption": cap, "share_to_feed": True}
        elif plat == "threads":
            payload = {"media_type": "VIDEO", "text": cap}
        else:
            payload = {"title": t_trimmed, "caption": cap, "media_path": check["video"]}
        requests_out.append({"platform": plat, "endpoint": spec["endpoint"], "method": spec["method"], "token_env": spec["token_env"], "caption": cap, "payload": payload})
    bundle = {
        "schema_version": 1, "video": check["video"], "bytes": check["bytes"], "sha256": check["sha256"], "duration_s": check["duration_s"],
        "cover": cover, "attribution": meta.get("attribution", ""), "qa_report": str(qa_report_path).replace("\\", "/") if qa_report_path else None,
        "requests": requests_out, "dry_run_only": True, "requires_owner_approval": True, "disposition": "HOLD",
    }
    (od / "publish_bundle.json").write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
    return bundle

def execute_publish_bundle(
    bundle_path: str | Path,
    *,
    execute: bool = False,
    approved_by: str | None = None,
    approval_sha: str | None = None,
    http_client=None,
) -> dict[str, Any]:
    """Dry-run by default; live network dispatch refuses unless owner sign-off and exact SHA-256 match."""
    bundle = json.loads(Path(bundle_path).read_text(encoding="utf-8"))
    if not execute:
        return {"executed": False, "dry_run": True, "disposition": bundle.get("disposition", "HOLD"), "sha256": bundle["sha256"],
                "targets": [{"platform": r["platform"], "endpoint": r["endpoint"], "caption_len": len(r["caption"])} for r in bundle["requests"]]}
    if not str(approved_by or "").strip() or approval_sha != bundle["sha256"]:
        raise PermissionError("HOLD gate: explicit owner approval and matching approval_sha are required before live publishing")
    video = Path(bundle["video"])
    if not video.is_file() or _sha256(video) != bundle["sha256"]:
        raise PermissionError("HOLD gate: media file missing or SHA-256 changed since bundle creation")
    results = []
    for req in bundle["requests"]:
        tok = os.environ.get(req["token_env"], "")
        if not tok:
            results.append({"platform": req["platform"], "status": "skipped_missing_token", "token_env": req["token_env"]}); continue
        ep = req["endpoint"].replace("{IG_USER_ID}", os.environ.get("IG_USER_ID", ""))
        headers = {"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}
        body = json.dumps(req["payload"]).encode("utf-8")
        if http_client is not None:
            resp = http_client(ep, method=req["method"], headers=headers, data=body)
            results.append({"platform": req["platform"], "status": "submitted", "response": resp})
        else:
            r = urllib.request.Request(ep, data=body, headers=headers, method=req["method"])
            with urllib.request.urlopen(r, timeout=30) as fh:
                results.append({"platform": req["platform"], "status": getattr(fh, "status", 200)})
    return {"executed": True, "dry_run": False, "approved_by": approved_by, "sha256": bundle["sha256"], "results": results, "disposition": "HOLD"}
