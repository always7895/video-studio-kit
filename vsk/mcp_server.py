"""Lightweight stdio JSON-RPC 2.0 MCP server exposing vsk v5.0.0 tools (100% HOLD lock)."""
from __future__ import annotations
import json, sys
from typing import Any, TextIO

from . import __version__
from .core import doctor
from .gates import gate_image, gate_plan, gate_whitemodel
from .gemini_web import build_gemini_carbon_audit_prompt, build_gemini_screenplay_task, run_gemini_web
from .invariants import verify_all_invariants
from .jianying import export_jianying_draft
from .motion import render_candlestick_clip, render_collage_broll_clip, render_science_viz_clip, render_timeline_map_clip
from .post.engine import assemble_viral_film
from .publish import PLATFORM_SPECS, prepare_publish_bundle
from .recipes import compile_channel_brief, list_channels, list_recipes
from .studio import hollywood_screenplay, master_music_brief, viral_judge

_o = lambda req, **props: {"type": "object", "required": list(req), "properties": {k: {"type": v} for k, v in props.items()}}
TOOLS: dict[str, dict[str, Any]] = {
    "vsk_doctor": {"description": "Inspect environment, ffmpeg, backends, and configuration.", "inputSchema": _o(())},
    "vsk_list_recipes": {"description": "List 18 channel archetypes and 43 parametric shot recipes.", "inputSchema": _o((), channel="string")},
    "vsk_compile_brief": {"description": "Compile multi-channel brief with invariant contracts.", "inputSchema": _o(("channel", "topic"), channel="string", topic="string", duration_s="number", aspect="string")},
    "vsk_gate_plan": {"description": "Gate 0: validate hook, INV-11 compliance & INV-14 anti-AI-slop.", "inputSchema": _o(("brief",), brief="object", forbidden_terms="array")},
    "vsk_gate_whitemodel": {"description": "Gate 1 (INV-13): 3D camera frustum & overlap check.", "inputSchema": _o(("scene",), scene="object")},
    "vsk_gate_image": {"description": "Gate 2: still/keyframe quality & tabletop clarity.", "inputSchema": _o(("image_path",), image_path="string")},
    "vsk_render_motion": {"description": "Render motion-graphics MP4 (candlestick, timeline_map, collage, science).", "inputSchema": _o(("kind", "out_mp4", "params"), kind="string", out_mp4="string", params="object")},
    "vsk_assemble": {"description": "Assemble manifest into MP4 with 3D pack & LUFS master.", "inputSchema": _o(("manifest_path", "out_mp4"), manifest_path="string", out_mp4="string")},
    "vsk_verify_invariants": {"description": "Gate 3: prove INV-01..21 on an assembled MP4.", "inputSchema": _o(("video_path", "manifest_path"), video_path="string", manifest_path="string", forbidden_terms="array")},
    "vsk_export_jianying": {"description": "Export manifest into JianYing/CapCut draft (HOLD).", "inputSchema": _o(("manifest_path", "out_draft_dir"), manifest_path="string", out_draft_dir="string")},
    "vsk_prepare_publish": {"description": "Build SHA-gated dry-run HOLD publish bundle.", "inputSchema": _o(("video_path", "meta", "out_dir"), video_path="string", meta="object", out_dir="string")},
    "vsk_hollywood_screenplay": {"description": "Generate 4-Act Hollywood micro-screenplay across 18 niches.", "inputSchema": _o(("channel", "topic"), channel="string", topic="string", duration_s="number", product_name="string")},
    "vsk_music_master": {"description": "Generate acoustic music brief for a channel niche.", "inputSchema": _o(("channel",), channel="string", mood="string", duration_s="number")},
    "vsk_viral_judge": {"description": "Run ruthless 10-dimension 100M-viral judge (HOLD).", "inputSchema": _o((), video_path="string", manifest_path="string", brief="object", channel="string")},
    "vsk_gemini_workflow": {"description": "Emit or run Gemini Web Chat (4 Hydrogen) / Task (4 Carbon) workflow.", "inputSchema": _o(("out_dir",), mode="string", reasoning_level="string", prompt="string", brief="object", out_dir="string", dry_run="boolean")},
}

def _call_tool(name: str, args: dict[str, Any]) -> Any:
    if name == "vsk_doctor": return doctor()
    if name == "vsk_list_recipes": return {"channels": list_channels(), "recipes": list_recipes(args.get("channel"))}
    if name == "vsk_compile_brief": return compile_channel_brief(args["channel"], args["topic"], duration_s=args.get("duration_s"), aspect=args.get("aspect"))
    if name == "vsk_gate_plan": return gate_plan(args["brief"], forbidden_terms=args.get("forbidden_terms", ()))
    if name == "vsk_gate_whitemodel": return gate_whitemodel(args["scene"])
    if name == "vsk_gate_image": return gate_image(args["image_path"])
    if name == "vsk_render_motion":
        k, out, pr = args["kind"], args["out_mp4"], args.get("params", {})
        if k == "candlestick": return {"output": str(render_candlestick_clip(pr["ohlc"], out, **{x: v for x, v in pr.items() if x != "ohlc"}))}
        if k == "timeline_map": return {"output": str(render_timeline_map_clip(pr["waypoints"], pr["years"], out, **{x: v for x, v in pr.items() if x not in ("waypoints", "years")}))}
        if k == "collage": return {"output": str(render_collage_broll_clip(pr["headline"], pr["bullets"], out, **{x: v for x, v in pr.items() if x not in ("headline", "bullets")}))}
        if k == "science": return {"output": str(render_science_viz_clip(pr["title"], pr.get("metric", "Mode Field"), out, **{x: v for x, v in pr.items() if x not in ("title", "metric")}))}
        raise ValueError(f"Unknown motion kind: {k}")
    if name == "vsk_assemble": return assemble_viral_film(args["manifest_path"], args["out_mp4"])
    if name == "vsk_verify_invariants": return verify_all_invariants(args["video_path"], args["manifest_path"], forbidden_terms=args.get("forbidden_terms", ()))
    if name == "vsk_export_jianying": return export_jianying_draft(args["manifest_path"], args["out_draft_dir"])
    if name == "vsk_prepare_publish": return prepare_publish_bundle(args["video_path"], args["meta"], tuple(PLATFORM_SPECS), args["out_dir"])
    if name == "vsk_hollywood_screenplay": return hollywood_screenplay(args["channel"], args["topic"], duration_s=args.get("duration_s"), product_name=args.get("product_name"))
    if name == "vsk_music_master": return master_music_brief(args["channel"], mood=args.get("mood"), duration_s=args.get("duration_s"))
    if name == "vsk_viral_judge": return viral_judge(args.get("video_path"), args.get("manifest_path"), brief=args.get("brief"), channel=args.get("channel"))
    if name == "vsk_gemini_workflow":
        pr = args.get("prompt") or (build_gemini_screenplay_task(args["brief"]) if args.get("brief") else build_gemini_carbon_audit_prompt("Audit", "Studio audit"))
        return run_gemini_web(mode=str(args.get("mode", "chat")).lower(), reasoning_level=str(args.get("reasoning_level", "high")).lower(), prompt=pr, out_dir=args["out_dir"], dry_run=bool(args.get("dry_run", True)))
    raise ValueError(f"Unknown MCP tool: {name}")

def handle_rpc_request(req: dict[str, Any]) -> dict[str, Any] | None:
    """Handle one JSON-RPC 2.0 request and return response dict (or None for notifications)."""
    rid, method, params = req.get("id"), req.get("method", ""), req.get("params") or {}
    if rid is None: return None
    try:
        if method == "initialize": return {"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "video-studio-kit", "version": __version__}}}
        if method == "tools/list": return {"jsonrpc": "2.0", "id": rid, "result": {"tools": [{"name": k, **v} for k, v in TOOLS.items()]}}
        if method == "tools/call": return {"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": json.dumps(_call_tool(params["name"], params.get("arguments") or {}), ensure_ascii=False)}]}}
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"Method not found: {method}"}}
    except Exception as exc: return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32000, "message": str(exc)}}

def serve_stdio(stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> int:
    """Run line-delimited JSON-RPC stdio loop for MCP clients."""
    for raw in stdin:
        if line := raw.strip():
            if (resp := handle_rpc_request(json.loads(line))) is not None: stdout.write(json.dumps(resp, ensure_ascii=False) + "\n"); stdout.flush()
    return 0
