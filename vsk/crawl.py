"""Compliant multi-platform trend crawler and real-frame viral metric analyzer."""
from __future__ import annotations
import json, math, re, subprocess
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

PLATFORM_SEARCH = {
    "youtube": lambda q, n: f"ytsearch{max(1, min(int(n), 25))}:{q}",
}
OEMBED_ENDPOINTS = {
    "youtube": "https://www.youtube.com/oembed?format=json&url=",
    "tiktok": "https://www.tiktok.com/oembed?url=",
}

def viral_tier(views: int) -> str:
    if views >= 100_000_000: return "100M+"
    if views >= 10_000_000: return "10M+"
    if views >= 1_000_000: return "1M+"
    return "emerging"

def score_trend_item(entry: dict) -> dict:
    """Normalize public metadata and rank viral engagement."""
    views = max(0, int(entry.get("view_count") or entry.get("views") or 0))
    likes = max(0, int(entry.get("like_count") or entry.get("likes") or 0))
    comments = max(0, int(entry.get("comment_count") or entry.get("comments") or 0))
    dur = float(entry.get("duration") or entry.get("duration_s") or 0.0)
    like_rate = round(likes / max(views, 1), 5)
    score = round(math.log10(max(views, 1)) * 11.0 + min(30.0, like_rate * 800.0) + (12.0 if 0 < dur <= 45 else 4.0), 2)
    return {
        "platform": str(entry.get("platform") or entry.get("extractor_key") or "youtube").lower(),
        "id": str(entry.get("id") or ""),
        "title": str(entry.get("title") or "").strip(),
        "channel": str(entry.get("channel") or entry.get("uploader") or "").strip(),
        "url": str(entry.get("webpage_url") or entry.get("url") or ""),
        "views": views, "likes": likes, "comments": comments,
        "duration_s": round(dur, 2), "upload_date": str(entry.get("upload_date") or ""),
        "tags": [str(t) for t in (entry.get("tags") or [])[:12]],
        "like_rate": like_rate, "viral_tier": viral_tier(views), "engagement_score": score,
    }

def _run_ytdlp(target: str, timeout: int, runner) -> tuple[list[dict], str | None]:
    cmd = ["yt-dlp", "--dump-single-json", "--flat-playlist", "--no-warnings", "--skip-download", target]
    try:
        proc = runner(cmd, capture_output=True, text=True, timeout=timeout)
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired) as exc:
        return [], str(exc)
    if proc.returncode != 0:
        return [], (proc.stderr or proc.stdout or f"yt-dlp exited {proc.returncode}").strip()[:240]
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return [], f"invalid JSON from yt-dlp: {exc}"
    return (list(data["entries"]) if isinstance(data, dict) and isinstance(data.get("entries"), list) else [data]), None

def crawl_viral_trends(
    query: str,
    *,
    platforms: Sequence[str] = ("youtube",),
    urls: Sequence[str] = (),
    limit: int = 10,
    timeout: int = 30,
    out_path: str | Path | None = None,
    cmd_runner=subprocess.run,
) -> dict:
    """Query public metadata via yt-dlp without bypassing logins, paywalls, or CAPTCHAs."""
    items, errors, tokens, tags = [], {}, Counter(), Counter()
    for plat in platforms:
        if plat in PLATFORM_SEARCH:
            raw, err = _run_ytdlp(PLATFORM_SEARCH[plat](query, limit), timeout, cmd_runner)
            if err: errors[plat] = err
            items.extend(score_trend_item({**r, "platform": plat}) for r in raw if isinstance(r, dict))
        else:
            errors.setdefault(plat, "pass public post URLs via urls=[...] for non-search platforms")
    for u in urls:
        raw, err = _run_ytdlp(str(u), timeout, cmd_runner)
        if err: errors[str(u)] = err
        items.extend(score_trend_item(r) for r in raw if isinstance(r, dict))
    items.sort(key=lambda x: (x["views"], x["engagement_score"]), reverse=True)
    for it in items:
        tags.update(t.lower() for t in it["tags"])
        tokens.update(w.lower() for w in re.findall(r"[A-Za-z0-9\u4e00-\u9fff]{2,}", it["title"]))
    report = {
        "query": query, "platforms": list(platforms), "count": len(items), "items": items,
        "summary": {
            "max_views": max((x["views"] for x in items), default=0),
            "median_duration_s": round(sorted(x["duration_s"] for x in items)[len(items) // 2], 2) if items else 0.0,
            "top_keywords": [w for w, _ in tokens.most_common(10)],
            "top_tags": [t for t, _ in tags.most_common(12)],
        },
        "errors": errors, "disposition": "HOLD",
    }
    if out_path is not None:
        p = Path(out_path); p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report

def analyze_viral_video(video_path: str | Path, *, ffmpeg: str = "ffmpeg") -> dict:
    """Measure frame0 motion, pacing, cut cadence, static tail, beats, and 100-pt viral score."""
    import cv2, numpy as np
    from ..post.engine import detect_beats
    from ..qa.engine import _gray_frames, detect_cuts, frame_diffs
    video = Path(video_path)
    if not video.is_file(): raise FileNotFoundError(video)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    grays = [gray.astype(np.float32) for _, gray in _gray_frames(str(video), (96, 170))]
    diffs = frame_diffs(grays)
    cuts = detect_cuts(diffs)
    bounds = [0] + [c + 1 for c in cuts] + [len(grays)]
    durs = [round((b - a) / fps, 3) for a, b in zip(bounds, bounds[1:])]
    tail_f = next((k for k, d in enumerate(reversed(diffs)) if d >= 0.3), len(diffs))
    dur_s = round(len(grays) / fps, 3) if grays else 0.0
    f0 = round(float(np.mean(diffs[:min(6, len(diffs))])), 3) if diffs else 0.0
    dyn = round(sum(1 for d in diffs if d >= 0.5) / max(1, len(diffs)), 3)
    tail_s = round(tail_f / fps, 3) if tail_f else 0.0
    beats = detect_beats(video, start_s=0.0, dur=max(1.0, dur_s), ffmpeg=ffmpeg) if dur_s else []
    bpm = round(len(beats) * 60.0 / dur_s, 1) if dur_s > 0 and beats else 0.0
    # Score breakdown (100 pts): hook motion (25), cut pacing (25), dynamic frames (20), beat rhythm (15), tight tail (15)
    avg_s = round(sum(durs) / max(1, len(durs)), 2)
    s_hook = min(25.0, round(f0 * 8.5, 1))
    s_pace = 25.0 if 1.6 <= avg_s <= 3.5 else max(8.0, round(25.0 - abs(avg_s - 2.5) * 6.0, 1))
    s_dyn = min(20.0, round(dyn * 22.0, 1))
    s_beat = 15.0 if len(beats) >= max(4, int(dur_s * 0.4)) else round(len(beats) * 2.0, 1)
    s_tail = 15.0 if tail_s <= 2.55 else max(0.0, round(15.0 - (tail_s - 2.5) * 5.0, 1))
    score = round(min(100.0, s_hook + s_pace + s_dyn + s_beat + s_tail), 1)
    bottlenecks = [m for cond, m in (
        (f0 < 1.2, "weak frame-0 motion hook (<1.2)"),
        (avg_s > 3.5, f"slow average shot ({avg_s}s > 3.5s)"),
        (tail_s > 2.55, f"static tail too long ({tail_s}s > 2.5s)"),
        (dyn < 0.75, f"low dynamic frame ratio ({dyn})"),
    ) if cond]
    return {
        "video": video.name, "width": width, "height": height, "fps": round(fps, 3),
        "frames": len(grays), "duration_s": dur_s, "shots_detected": len(durs),
        "first_cut_s": durs[0] if durs else 0.0, "avg_shot_s": avg_s, "static_tail_s": tail_s,
        "frame0_motion": f0, "dynamic_ratio": dyn, "beat_count": len(beats), "bpm": bpm,
        "viral_score_100": score,
        "subscores": {"hook": s_hook, "pacing": s_pace, "dynamic": s_dyn, "beats": s_beat, "tail": s_tail},
        "bottlenecks": bottlenecks,
        "blueprint": {
            "target_shot_s": 2.4, "hook_window_s": 2.0, "caption_cadence_s": 2.5,
            "cta_window_s": 2.2, "recommended_transitions": ["zoom_punch", "whip_right", "flash_white"],
        },
        "disposition": "HOLD",
    }

def recommend_blueprint(crawl_report: dict | None = None, samples: Iterable[dict] = ()) -> dict:
    """Distill measured trend and sample metrics into an actionable storyboard blueprint."""
    samp = [s for s in samples if isinstance(s, dict) and s.get("avg_shot_s")]
    avg_shot = round(sum(s["avg_shot_s"] for s in samp) / len(samp), 2) if samp else 2.5
    med_dur = (crawl_report or {}).get("summary", {}).get("median_duration_s") or 30.0
    return {
        "target_shot_s": min(3.2, max(2.0, avg_shot)),
        "hook_window_s": 2.2, "cta_window_s": 2.2,
        "median_ref_duration_s": med_dur,
        "recommended_transitions": ["zoom_punch", "whip_right", "flash_white", "crossfade"],
        "top_tags": ((crawl_report or {}).get("summary") or {}).get("top_tags", [])[:8],
    }
