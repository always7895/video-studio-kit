"""Zero-dependency JianYing / CapCut draft exporter (microsecond multi-track JSON, HOLD)."""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any


def _uid() -> str:
    return str(uuid.uuid4()).upper()


def _us(seconds: float) -> int:
    return max(0, int(round(float(seconds) * 1_000_000)))


def _segment(mat_id: str, start_s: float, dur_s: float, src_in_s: float = 0.0) -> dict[str, Any]:
    return {
        "id": _uid(),
        "material_id": mat_id,
        "target_timerange": {"start": _us(start_s), "duration": _us(dur_s)},
        "source_timerange": {"start": _us(src_in_s), "duration": _us(dur_s)},
        "speed": 1.0,
        "volume": 1.0,
        "visible": True,
    }


def export_jianying_draft(
    manifest_path: str | Path,
    out_draft_dir: str | Path,
    *,
    draft_name: str | None = None,
) -> dict[str, Any]:
    """Export render_manifest.json into an editable JianYing/CapCut draft folder (disposition=HOLD)."""
    mp = Path(manifest_path)
    man = json.loads(mp.read_text(encoding="utf-8"))
    base = mp.parent.resolve()
    od = Path(out_draft_dir)
    od.mkdir(parents=True, exist_ok=True)

    fps = 24
    dur_total = float(man.get("duration", 30.0))
    videos, audios, texts = [], [], []
    vid_segs, bgm_segs, voice_segs, text_segs = [], [], [], []

    t_cur = 0.0
    for idx, seg in enumerate(list(man.get("shots", [])) + ([{**man["endcard"], "endcard": True}] if isinstance(man.get("endcard"), dict) else [])):
        sd = float(seg.get("dur", 0.0))
        rel = seg.get("image") if seg.get("endcard") else seg.get("src", "")
        mid = _uid()
        videos.append({
            "id": mid,
            "type": "photo" if seg.get("endcard") else "video",
            "path": str((base / rel).resolve()) if rel else "",
            "material_name": f"shot_{seg.get('id', idx + 1)}",
            "width": 1080,
            "height": 1920,
            "duration": _us(sd),
        })
        vid_segs.append(_segment(mid, t_cur, sd, float(seg.get("in", 0.0))))
        for tx in (seg.get("text") or []):
            t_at = t_cur + float(tx.get("at", 0.0))
            t_until = float(tx.get("until", sd))
            t_dur = max(0.3, min(sd - float(tx.get("at", 0.0)), t_until - float(tx.get("at", 0.0))))
            tid = _uid()
            texts.append({"id": tid, "type": "text", "content": str(tx.get("text", "")), "font_size": tx.get("size", 48)})
            text_segs.append(_segment(tid, t_at, t_dur, 0.0))
        t_cur += sd

    aud = man.get("audio", {})
    if aud.get("bgm"):
        bid = _uid()
        bd = float(aud.get("bgm_dur", dur_total))
        audios.append({"id": bid, "type": "music", "path": str((base / aud["bgm"]).resolve()), "name": Path(aud["bgm"]).name, "duration": _us(bd)})
        bgm_segs.append(_segment(bid, 0.0, dur_total, float(aud.get("bgm_in", 0.0))))
    for kind, lst, seg_acc in (("voiceover", aud.get("voice", []), voice_segs), ("sound", aud.get("foley", []), bgm_segs)):
        for it in lst:
            it_d = it if isinstance(it, dict) else {"path": it}
            aid = _uid()
            ad = float(it_d.get("dur", 2.0))
            audios.append({"id": aid, "type": kind, "path": str((base / it_d["path"]).resolve()), "name": Path(it_d["path"]).name, "duration": _us(ad)})
            seg_acc.append(_segment(aid, float(it_d.get("at", 0.0)), ad, float(it_d.get("in", 0.0))))

    draft_id = _uid()
    draft_content = {
        "id": draft_id,
        "name": draft_name or mp.stem,
        "fps": fps,
        "duration": _us(dur_total),
        "canvas_config": {"width": 1080, "height": 1920, "ratio": "9:16"},
        "materials": {"videos": videos, "audios": audios, "texts": texts},
        "tracks": [
            {"id": _uid(), "type": "video", "segments": vid_segs},
            {"id": _uid(), "type": "audio", "segments": bgm_segs},
            {"id": _uid(), "type": "audio", "segments": voice_segs},
            {"id": _uid(), "type": "text", "segments": text_segs},
        ],
        "disposition": "HOLD",
    }
    draft_meta = {
        "draft_id": draft_id,
        "draft_name": draft_name or mp.stem,
        "tm_duration": _us(dur_total),
        "draft_fold_path": str(od.resolve()),
        "disposition": "HOLD",
    }
    (od / "draft_content.json").write_text(json.dumps(draft_content, indent=2, ensure_ascii=False), encoding="utf-8")
    (od / "draft_meta_info.json").write_text(json.dumps(draft_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "draft_dir": str(od),
        "draft_content": str(od / "draft_content.json"),
        "draft_meta": str(od / "draft_meta_info.json"),
        "video_segments": len(vid_segs),
        "audio_segments": len(bgm_segs) + len(voice_segs),
        "text_segments": len(text_segs),
        "disposition": "HOLD",
    }
