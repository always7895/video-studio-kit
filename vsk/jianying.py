"""Zero-dependency JianYing / CapCut draft exporter (microsecond multi-track JSON, HOLD)."""
from __future__ import annotations
import json, uuid
from pathlib import Path
from typing import Any

_uid = lambda: str(uuid.uuid4()).upper()
_us = lambda s: max(0, int(round(float(s) * 1_000_000)))
_seg = lambda mid, st, dur, sin=0.0: {"id": _uid(), "material_id": mid, "target_timerange": {"start": _us(st), "duration": _us(dur)}, "source_timerange": {"start": _us(sin), "duration": _us(dur)}, "speed": 1.0, "volume": 1.0, "visible": True}

def export_jianying_draft(manifest_path: str | Path, out_draft_dir: str | Path, *, draft_name: str | None = None) -> dict[str, Any]:
    """Export render_manifest.json into an editable JianYing/CapCut draft folder (disposition=HOLD)."""
    mp = Path(manifest_path); man = json.loads(mp.read_text(encoding="utf-8")); base = mp.parent.resolve(); od = Path(out_draft_dir); od.mkdir(parents=True, exist_ok=True)
    dur_total, videos, audios, texts, v_segs, b_segs, vo_segs, t_segs, tc = float(man.get("duration", 30.0)), [], [], [], [], [], [], [], 0.0
    for idx, seg in enumerate(list(man.get("shots", [])) + ([{**man["endcard"], "endcard": True}] if isinstance(man.get("endcard"), dict) else [])):
        sd, rel, mid = float(seg.get("dur", 0.0)), (seg.get("image") if seg.get("endcard") and not seg.get("src") else (seg.get("src") or seg.get("image") or "")), _uid()
        videos.append({"id": mid, "type": "photo" if seg.get("endcard") and not seg.get("src") else "video", "path": str((base / rel).resolve()) if rel else "", "material_name": f"shot_{seg.get('id', idx+1)}", "width": 1080, "height": 1920, "duration": _us(sd)})
        v_segs.append(_seg(mid, tc, sd, float(seg.get("in", 0.0))))
        for tx in (seg.get("text") or []):
            tid = _uid(); texts.append({"id": tid, "type": "text", "content": str(tx.get("text", "")), "font_size": tx.get("size", 48)})
            t_segs.append(_seg(tid, tc + float(tx.get("at", 0.0)), max(0.3, min(sd - float(tx.get("at", 0.0)), float(tx.get("until", sd)) - float(tx.get("at", 0.0))))))
        tc += sd
    aud = man.get("audio", {})
    if aud.get("bgm"):
        bid = _uid(); audios.append({"id": bid, "type": "music", "path": str((base / aud["bgm"]).resolve()), "name": Path(aud["bgm"]).name, "duration": _us(float(aud.get("bgm_dur", dur_total)))})
        b_segs.append(_seg(bid, 0.0, dur_total, float(aud.get("bgm_in", 0.0))))
    for kind, lst, acc in (("voiceover", aud.get("voice", []), vo_segs), ("sound", aud.get("foley", []), b_segs)):
        for it in lst:
            d, aid = (it if isinstance(it, dict) else {"path": it}), _uid(); ad = float(d.get("dur", 2.0))
            audios.append({"id": aid, "type": kind, "path": str((base / d["path"]).resolve()), "name": Path(d["path"]).name, "duration": _us(ad)})
            acc.append(_seg(aid, float(d.get("at", 0.0)), ad, float(d.get("in", 0.0))))
    did = _uid()
    (od / "draft_content.json").write_text(json.dumps({"id": did, "name": draft_name or mp.stem, "fps": 24, "duration": _us(dur_total), "canvas_config": {"width": 1080, "height": 1920, "ratio": "9:16"}, "materials": {"videos": videos, "audios": audios, "texts": texts},
         "tracks": [{"id": _uid(), "type": "video", "segments": v_segs}, {"id": _uid(), "type": "audio", "segments": b_segs}, {"id": _uid(), "type": "audio", "segments": vo_segs}, {"id": _uid(), "type": "text", "segments": t_segs}], "disposition": "HOLD"}, indent=2, ensure_ascii=False), encoding="utf-8")
    (od / "draft_meta_info.json").write_text(json.dumps({"draft_id": did, "draft_name": draft_name or mp.stem, "tm_duration": _us(dur_total), "draft_fold_path": str(od.resolve()), "disposition": "HOLD"}, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"draft_dir": str(od), "draft_content": str(od / "draft_content.json"), "draft_meta": str(od / "draft_meta_info.json"), "video_segments": len(v_segs), "audio_segments": len(b_segs) + len(vo_segs), "text_segments": len(t_segs), "disposition": "HOLD"}
