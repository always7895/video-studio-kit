"""Lightweight stdio JSON-RPC 2.0 MCP server exposing vsk v4.0.0 tools (100% HOLD lock)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable, TextIO

from . import __version__
from .core import doctor
from .gates import gate_image, gate_plan, gate_video, gate_whitemodel
from .gemini_web import build_gemini_carbon_audit_prompt, build_gemini_screenplay_task, run_gemini_web
from .invariants import verify_all_invariants
from .jianying import export_jianying_draft
from .motion import render_candlestick_clip, render_collage_broll_clip, render_science_viz_clip, render_timeline_map_clip
from .post.engine import assemble_viral_film
from .publish import PLATFORM_SPECS, prepare_publish_bundle
from .recipes import compile_channel_brief, list_channels, list_recipes
from .studio import hollywood_screenplay, master_music_brief, viral_judge

TOOLS: dict[str, dict[str, Any]] = {
    "vsk_doctor":            {"description": "Inspect environment, ffmpeg, local backends, and configuration.", "inputSchema": {"type": "object", "properties": {}}},
    "vsk_list_recipes":      {"description": "List channel archetypes and 24+ parametric shot recipes.", "inputSchema": {"type": "object", "properties": {"channel": {"type": "string"}}}},
    "vsk_compile_brief":     {"description": "Compile a multi-channel brief with invariant contracts.", "inputSchema": {"type": "object", "required": ["channel", "topic"], "properties": {"channel": {"type": "string"}, "topic": {"type": "string"}, "duration_s": {"type": "number"}, "aspect": {"type": "string"}}}},
    "vsk_gate_plan":         {"description": "Gate 0: validate hook, compliance (INV-11), anti-AI-slop (INV-14), and channel rules.", "inputSchema": {"type": "object", "required": ["brief"], "properties": {"brief": {"type": "object"}, "forbidden_terms": {"type": "array", "items": {"type": "string"}}}}},
    "vsk_gate_whitemodel":   {"description": "Gate 1 (INV-13): solve 3D camera frustum, 2-actor projection overlap, and framing.", "inputSchema": {"type": "object", "required": ["scene"], "properties": {"scene": {"type": "object"}}}},
    "vsk_gate_image":        {"description": "Gate 2: inspect still/keyframe quality, blur, exposure, and tabletop clarity.", "inputSchema": {"type": "object", "required": ["image_path"], "properties": {"image_path": {"type": "string"}}}},
    "vsk_render_motion":     {"description": "Render deterministic motion-graphics MP4 (candlestick, timeline_map, collage, science).", "inputSchema": {"type": "object", "required": ["kind", "out_mp4", "params"], "properties": {"kind": {"type": "string"}, "out_mp4": {"type": "string"}, "params": {"type": "object"}}}},
    "vsk_assemble":          {"description": "Assemble manifest into 1080x1920/1920x1080 MP4 with 3D pack & LUFS master.", "inputSchema": {"type": "object", "required": ["manifest_path", "out_mp4"], "properties": {"manifest_path": {"type": "string"}, "out_mp4": {"type": "string"}}}},
    "vsk_verify_invariants": {"description": "Gate 3: prove INV-01..INV-12 on an assembled MP4.", "inputSchema": {"type": "object", "required": ["video_path", "manifest_path"], "properties": {"video_path": {"type": "string"}, "manifest_path": {"type": "string"}, "forbidden_terms": {"type": "array", "items": {"type": "string"}}}}},
    "vsk_export_jianying":      {"description": "Export manifest into an editable JianYing/CapCut draft directory (HOLD).", "inputSchema": {"type": "object", "required": ["manifest_path", "out_draft_dir"], "properties": {"manifest_path": {"type": "string"}, "out_draft_dir": {"type": "string"}}}},
    "vsk_prepare_publish":      {"description": "Build SHA-gated dry-run HOLD publish bundle across platforms.", "inputSchema": {"type": "object", "required": ["video_path", "meta", "out_dir"], "properties": {"video_path": {"type": "string"}, "meta": {"type": "object"}, "out_dir": {"type": "string"}}}},
    "vsk_hollywood_screenplay": {"description": "Generate a Hollywood 4-beat micro-screenplay across 18 viral niches.", "inputSchema": {"type": "object", "required": ["channel", "topic"], "properties": {"channel": {"type": "string"}, "topic": {"type": "string"}, "duration_s": {"type": "number"}, "product_name": {"type": "string"}}}},
    "vsk_music_master":         {"description": "Generate conservatory-grade music brief for a channel niche.", "inputSchema": {"type": "object", "required": ["channel"], "properties": {"channel": {"type": "string"}, "mood": {"type": "string"}, "duration_s": {"type": "number"}}}},
    "vsk_viral_judge":          {"description": "Run ruthless 10-dimension 100M-viral adversarial judge (HOLD).", "inputSchema": {"type": "object", "properties": {"video_path": {"type": "string"}, "manifest_path": {"type": "string"}, "brief": {"type": "object"}, "channel": {"type": "string"}}}},
    "vsk_gemini_workflow":      {"description": "Emit or run Gemini Web Chat (4 Hydrogen) / Task (4 Carbon) workflow runner (default highest reasoning).", "inputSchema": {"type": "object", "required": ["out_dir"], "properties": {"mode": {"type": "string"}, "reasoning_level": {"type": "string", "enum": ["high", "medium", "low"], "default": "high"}, "prompt": {"type": "string"}, "brief": {"type": "object"}, "out_dir": {"type": "string"}, "dry_run": {"type": "boolean"}}}},
}


def _call_tool(name: str, args: dict[str, Any]) -> Any:
    if name == "vsk_doctor":
        return doctor()
    if name == "vsk_list_recipes":
        return {"channels": list_channels(), "recipes": list_recipes(args.get("channel"))}
    if name == "vsk_compile_brief":
        return compile_channel_brief(args["channel"], args["topic"], duration_s=args.get("duration_s"), aspect=args.get("aspect"))
    if name == "vsk_gate_plan":
        return gate_plan(args["brief"], forbidden_terms=args.get("forbidden_terms", ()))
    if name == "vsk_gate_whitemodel":
        return gate_whitemodel(args["scene"])
    if name == "vsk_gate_image":
        return gate_image(args["image_path"])
    if name == "vsk_render_motion":
        kind, out, pr = args["kind"], args["out_mp4"], args.get("params", {})
        if kind == "candlestick":
            return {"output": str(render_candlestick_clip(pr["ohlc"], out, **{k: v for k, v in pr.items() if k != "ohlc"}))}
        if kind == "timeline_map":
            return {"output": str(render_timeline_map_clip(pr["waypoints"], pr["years"], out, **{k: v for k, v in pr.items() if k not in ("waypoints", "years")}))}
        if kind == "collage":
            return {"output": str(render_collage_broll_clip(pr["headline"], pr["bullets"], out, **{k: v for k, v in pr.items() if k not in ("headline", "bullets")}))}
        if kind == "science":
            return {"output": str(render_science_viz_clip(pr["title"], pr.get("metric", "Mode Field"), out, **{k: v for k, v in pr.items() if k not in ("title", "metric")}))}
        raise ValueError(f"Unknown motion kind: {kind}")
    if name == "vsk_assemble":
        return assemble_viral_film(args["manifest_path"], args["out_mp4"])
    if name == "vsk_verify_invariants":
        return verify_all_invariants(args["video_path"], args["manifest_path"], forbidden_terms=args.get("forbidden_terms", ()))
    if name == "vsk_export_jianying":
        return export_jianying_draft(args["manifest_path"], args["out_draft_dir"])
    if name == "vsk_prepare_publish":
        return prepare_publish_bundle(args["video_path"], args["meta"], tuple(PLATFORM_SPECS), args["out_dir"])
    if name == "vsk_hollywood_screenplay":
        return hollywood_screenplay(args["channel"], args["topic"], duration_s=args.get("duration_s"), product_name=args.get("product_name"))
    if name == "vsk_music_master":
        return master_music_brief(args["channel"], mood=args.get("mood"), duration_s=args.get("duration_s"))
    if name == "vsk_viral_judge":
        return viral_judge(args.get("video_path"), args.get("manifest_path"), brief=args.get("brief"), channel=args.get("channel"))
    if name == "vsk_gemini_workflow":
        m = str(args.get("mode", "chat")).lower()
        rl = str(args.get("reasoning_level", "high")).lower()
        pr = args.get("prompt") or (build_gemini_screenplay_task(args["brief"]) if args.get("brief") else build_gemini_carbon_audit_prompt("Audit", "Studio audit"))
        return run_gemini_web(mode=m, reasoning_level=rl, prompt=pr, out_dir=args["out_dir"], dry_run=bool(args.get("dry_run", True)))
    raise ValueError(f"Unknown MCP tool: {name}")


def handle_rpc_request(req: dict[str, Any]) -> dict[str, Any] | None:
    """Handle one JSON-RPC 2.0 request and return response dict (or None for notifications)."""
    rid, method, params = req.get("id"), req.get("method", ""), req.get("params") or {}
    if rid is None:
        return None
    try:
        if method == "initialize":
            return {"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "video-studio-kit", "version": __version__}}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": rid, "result": {"tools": [{"name": k, **v} for k, v in TOOLS.items()]}}
        if method == "tools/call":
            res = _call_tool(params["name"], params.get("arguments") or {})
            return {"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": json.dumps(res, ensure_ascii=False)}]}}
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"Method not found: {method}"}}
    except Exception as exc:
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32000, "message": str(exc)}}


def serve_stdio(stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> int:
    """Run line-delimited JSON-RPC stdio loop for MCP clients."""
    for raw in stdin:
        line = raw.strip()
        if not line:
            continue
        resp = handle_rpc_request(json.loads(line))
        if resp is not None:
            stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            stdout.flush()
    return 0
