"""First-class Gemini Web (Chat 4 Hydrogen & Task 4 Carbon) workflow builders and ego-browser runners (HOLD)."""
from __future__ import annotations

import json, re, shutil, subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

def build_gemini_screenplay_task(brief: Mapping[str, Any]) -> str:
    """Build a Gemini Web Task (4 Carbon) adversarial screenplay & viral benchmark prompt."""
    return (f"You are an adversarial Hollywood short-form Showrunner and 100M-Viral Growth Strategist.\n"
            f"Channel niche: {brief.get('channel', 'workplace_drama')} | Topic: {brief.get('topic') or brief.get('title') or 'Untitled'} | Duration: {brief.get('duration', 45)}s.\n"
            f"Review this structured brief and return a stricter shot-by-shot improvement plan + 3 benchmark mechanics:\n{json.dumps(dict(brief), ensure_ascii=False, indent=2)[:4000]}\n\n"
            "Enforce: (1) 0-2s undeniable hook conflict, (2) zero narrator cliche tone, (3) zero voiceover clutter on pure product macro showcases, "
            "(4) clear why_watch / why_share / why_buy payoff, and (5) strict compliance (no forbidden claims).\nFinish with explicit APPROVE or CHANGES_REQUESTED.")

def build_gemini_music_audit_prompt(track_labels: Sequence[str], channel: str) -> str:
    """Build a blind Gemini Web (4 Hydrogen) commercial music & foley supervisor audit prompt."""
    return (f"Act as a ruthless Commercial Music Supervisor & Sound Designer auditing tracks for a 100M-viral {channel} production.\n"
            f"Listen carefully to ALL uploaded audio files: {', '.join(track_labels)}.\nJudge each file independently without politeness:\n"
            "1. Does it sound genuinely studio-recorded, modern, warm, soft and cohesive, OR weird, repetitive, metallic, clipped, or jarring?\n"
            "2. Are there any sudden volume dropouts, distorted clipping, or harsh >4.5kHz hiss on food/water foley?\n"
            "3. Rank every track 1-10, explicitly REJECT any weak/weird file, and recommend the best pairing.\nEnd with a clear table and verdict APPROVE or CHANGES_REQUESTED.")

def build_gemini_video_judge_prompt(video_names: Sequence[str], telemetry_text: str, channel: str, *, strict_audio: bool = True, blind_mode: bool = True) -> str:
    """Build an uncompromising blind Gemini Web (4 Hydrogen) multimodal judge prompt with zero leading praise."""
    audio_blk = ("1. **Blind Accent & Locale Authenticity**: Listen BLIND first and state the exact accent/locale impression. FAIL (`CHANGES_REQUESTED`, score < 9.0) immediately if dialogue/visuals feel foreign to the target locale.\n"
                 "2. **Frame-by-Frame AV Lip-Sync, Foley & Soft Audio Cohesion**: Check speech sync AND whether BGM/SFX feel gentle, cohesive, warm, and soft vs clipped, booming, jarring, or mismatched.\n"
                 if strict_audio else
                 "1. **Gentle Cohesive Audio & Action Foley**: Listen carefully — FAIL immediately if BGM or SFX feel harsh, clipped, jarring, mismatched, or louder than soft ambient taste.\n")
    telem = "" if blind_mode else f"\nReference telemetry (verify independently):\n{telemetry_text}\n"
    return (f"Act as an unforgiving viewer & Senior Commercial Director blindly reviewing {len(video_names)} finished {channel} cut(s): {'; '.join(video_names)}.\n"
            f"Do NOT give politeness credit. Watch AND genuinely listen to the full audio+video tracks of every uploaded MP4.\n\nMandatory Rejection Rules (FAIL with `CHANGES_REQUESTED` if ANY defect is perceived):\n{audio_blk}"
            "3. **Camera Smoothness, Surface Lock & Real 3D Pack Integration**: FAIL immediately if a product package shifts/floats or sits statically over a panning tabletop, if it looks like a flat 2D sticker (lacking directional contact shadow, warm bounce, soft translucency, or gusset depth), or on any halo/jitter.\n"
            "4. **Story Substance, Origin/Raw Ingredients & 100M-Viral Hook**: FAIL immediately if there is no genuine story conflict/payoff, if product ads lack authentic terroir/origin & raw ingredients, or use cliché infomercial tropes.\n"
            f"{telem}\nList concrete timestamped flaws first, score across the 10 dimensions (1-10 scale; require >= 9.0 cleanly to PASS), and finish with exact verdict: APPROVE or CHANGES_REQUESTED.")

def build_gemini_carbon_audit_prompt(scope_title: str, artifact_summary: str) -> str:
    """Build a Gemini Web Task (4 Carbon) comprehensive repository + media audit prompt."""
    return (f"Execute a full cross-check Task Mode audit for: {scope_title}.\nVerify every artifact summary below for consistency, compliance, zero fabricated metrics, and public-repo privacy:\n"
            f"{artifact_summary[:6000]}\n\nOutput an executive verification ledger marking PASS/FAIL per item and finish with APPROVE or CHANGES_REQUESTED.")

_RUNNER_TMPL = r'''import fs from "node:fs";
import path from "node:path";
const SPACE_NAME = __SPACE_NAME__;
const MODEL_NAME = __MODEL_NAME__;
const SEG_LABEL = __SEG_LABEL__;
const REASONING_LEVEL = __REASONING_LEVEL__;
const PROMPT = __PROMPT__;
const FILES = __FILES__;
const OUT_MD = __OUT_MD__;
const EXPORT_HTML = __EXPORT_HTML__;
const GEM_URL = __GEM_URL__;
const CHIP_SEL = 'button[aria-label="移除附件"], button[aria-label="Remove attachment"]';
const spaces = await listTaskSpaces(), sp = spaces.find((s) => s.name === SPACE_NAME);
const task = !sp ? await taskSpace(SPACE_NAME) : sp.ownership === "user" ? await claimTaskSpace(sp.id) : sp.ownership === "agentDelegatedToUser" ? await takeOverTaskSpace(sp.id) : await taskSpace(sp.id);
let pGem = null;
for (const p of await task.pages()) { const u = await p.url().catch(() => ""); if (u.includes("gemini.google.com") && !u.includes("/sorry/")) { pGem = p; break; } }
if (!pGem) pGem = await task.newPage();
async function closeOverlays() { await pGem.evaluate(`document.querySelectorAll('.cdk-overlay-backdrop').forEach((b) => b.click())`).catch(() => {}); await pGem.keyboard.press("Escape").catch(() => {}); await pGem.waitForTimeout(300); }
await closeOverlays(); await pGem.goto(GEM_URL, { waitUntil: "domcontentloaded", timeout: 45000 }); await pGem.waitForTimeout(2500);
if ((await pGem.url().catch(() => "")).includes("/sorry/")) throw new Error("CAPTCHA_BLOCKED");
const pressed = await pGem.evaluate(`((lbl) => [...document.querySelectorAll('button.gem-segmented-button-action')].find(b => (b.innerText||'').trim() === lbl)?.getAttribute('aria-pressed'))(${JSON.stringify(SEG_LABEL)})`).catch(() => "true");
if (pressed !== "true") { await pGem.evaluate(`((lbl) => [...document.querySelectorAll('button.gem-segmented-button-action')].find(b => (b.innerText||'').trim() === lbl)?.click())(${JSON.stringify(SEG_LABEL)})`).catch(() => {}); await pGem.waitForTimeout(600); }
const shortModel = MODEL_NAME.replace(/^4\s+/, ""), curMode = await pGem.evaluate(`document.querySelector('button[aria-label*="開啟模式挑選器"]')?.innerText || ''`).catch(() => "");
if (!curMode.includes(shortModel)) { await closeOverlays(); await pGem.evaluate(`document.querySelector('button[aria-label*="開啟模式挑選器"]')?.click()`).catch(() => {}); await pGem.waitForTimeout(500); await pGem.evaluate(`((m) => { [...document.querySelectorAll('[role="menuitem"], [role="menuitemradio"], button')].find(e => (e.innerText||'').includes(m))?.click(); })(${JSON.stringify(MODEL_NAME)})`).catch(() => {}); await pGem.waitForTimeout(600); await closeOverlays(); }
const thinkPat = ({ high: String.raw`(?:^|\s)高(?:\s|$)|詳盡|\bHigh\b|\bMax\b`, medium: String.raw`(?:^|\s)中等(?:\s|$)|適中|\bMedium\b`, low: String.raw`(?:^|\s)低(?:\s|$)|快速|\bLow\b` })[REASONING_LEVEL] || String.raw`\bHigh\b|\bMax\b`;
await closeOverlays(); await pGem.evaluate(`document.querySelector('button[aria-label*="開啟模式挑選器"]')?.click()`).catch(() => {}); await pGem.waitForTimeout(500);
const hasThinking = await pGem.evaluate(`(() => { const item = [...document.querySelectorAll('[role="menuitem"], [role="menuitemradio"], button')].find((e) => /思考程度|Thinking/i.test(e.innerText || "")); if (!item) return false; item.click(); return true; })()`).catch(() => false);
if (hasThinking) {
  await pGem.waitForTimeout(500);
  const pickRes = await pGem.evaluate(`((patStr) => { const re = new RegExp(patStr, "i"), cands = [...document.querySelectorAll('[role="menuitemradio"], [role="menuitem"]')].filter((e) => re.test((e.innerText || "").trim())).sort((a, b) => (a.innerText || "").length - (b.innerText || "").length), tgt = cands[0]; if (!tgt) return { status: "option_not_found", checked: false, label: "" }; const lbl = (tgt.innerText || "").replace(/\\s+/g, " ").trim(); if (tgt.getAttribute("aria-checked") === "true") return { status: "already_checked", checked: true, label: lbl }; tgt.click(); return { status: "clicked", checked: tgt.getAttribute("aria-checked") === "true", label: lbl }; })(${JSON.stringify(thinkPat)})`).catch(() => ({ status: "eval_error", checked: false, label: "" }));
  console.log("GEMINI_THINKING:", REASONING_LEVEL, pickRes.status, "verified=", !!pickRes.checked, pickRes.label);
}
await closeOverlays();
if (FILES.length > 0) {
  if (!(await pGem.evaluate(`!!document.querySelector('gem-menu-item[aria-label*="上傳檔案"]')`).catch(() => false))) { await pGem.click('css=button[aria-label="上傳與工具"]', { label: "open upload menu" }); await pGem.waitForTimeout(800); }
  const fcP = pGem.waitForFileChooser({ timeout: 25000 }); await pGem.click('css=gem-menu-item[aria-label*="上傳檔案"]', { label: "upload files" }); await (await fcP).setFiles(FILES);
  for (let w = 0; w < 45; w++) { if ((await pGem.evaluate(`document.querySelectorAll(${JSON.stringify(CHIP_SEL)}).length`)) >= FILES.length) break; await pGem.waitForTimeout(1200); }
  for (let s = 0; s < 50; s++) { const busy = await pGem.evaluate(`(() => { const box = document.querySelector('input-area-v2, .input-area, rich-textarea, form') || document; return [...box.querySelectorAll('mat-spinner, mat-progress-spinner, [role="progressbar"], .loading')].some((e) => e.offsetParent !== null); })()`).catch(() => false); if (!busy) break; await pGem.waitForTimeout(1500); }
  await pGem.waitForTimeout(FILES.some(f => f.endsWith(".mp4")) ? 25000 : 5000);
}
const prevQ = await pGem.evaluate(`document.querySelectorAll('user-query').length`).catch(() => 0), prevR = await pGem.evaluate(`document.querySelectorAll('model-response').length`).catch(() => 0);
await pGem.click('css=[role="textbox"]', { label: "focus prompt box" });
await pGem.evaluate(`((txt) => { const el = document.querySelector('[role="textbox"][aria-label*="Gemini"]') || document.querySelector('[role="textbox"]'); el.focus(); document.execCommand('insertText', false, txt); el.dispatchEvent(new Event('input', { bubbles: true })); })(${JSON.stringify(PROMPT)})`);
await pGem.waitForTimeout(800);
for (let k = 0; k < 20; k++) { if (await pGem.evaluate(`(() => { const b = document.querySelector('button[aria-label*="傳送"], button[aria-label*="Send"]'); if (b && !b.disabled && b.getAttribute('aria-disabled') !== 'true') { b.click(); return true; } return false; })()`)) break; await pGem.waitForTimeout(1500); }
for (let q = 0; q < 15; q++) { if ((await pGem.evaluate(`document.querySelectorAll('user-query').length`)) > prevQ) break; await pGem.waitForTimeout(1200); }
let prevLen = 0, stable = 0, reply = "";
for (let i = 0; i < 180; i++) {
  await pGem.waitForTimeout(3000);
  if ((await pGem.url().catch(() => "")).includes("/sorry/")) throw new Error("CAPTCHA_BLOCKED");
  const st = await pGem.evaluate(`((minR) => { const stop = document.querySelector('button[aria-label*="停止"], button[aria-label*="Stop"], mat-progress-bar, .response-streaming, .thinking-indicator, .pending'), rs = [...document.querySelectorAll('model-response')]; if (rs.length <= minR) return { generating: true, len: 0, txt: "" }; const last = rs.at(-1), txt = (last ? (last.querySelector('message-content') || last).innerText : '') || ''; return { generating: !!stop, len: txt.length, txt }; })(${prevR})`);
  if (!st.generating && st.len > 400 && st.len === prevLen) { if ((/(APPROVE|CHANGES_REQUESTED|REJECT)/.test(st.txt) && ++stable >= 4) || stable >= 7) { reply = st.txt; break; } } else { stable = 0; }
  prevLen = st.len; reply = st.txt;
}
fs.mkdirSync(path.dirname(OUT_MD), { recursive: true });
fs.writeFileSync(OUT_MD, `# Gemini Web Report (${MODEL_NAME} / ${SEG_LABEL})\n\nTime: ${new Date().toISOString()}\nReasoning: ${REASONING_LEVEL}\nSource: ${await pGem.url()}\n\n---\n\n${reply}\n`, "utf8");
if (EXPORT_HTML) fs.writeFileSync(EXPORT_HTML, `<!-- ${await pGem.url()} -->\n<pre>${reply}</pre>`, "utf8");
console.log("GEMINI_DONE:", OUT_MD, "len=", reply.length, "verdict=", /(APPROVE|CHANGES_REQUESTED|REJECT)/.exec(reply)?.[1] || "UNKNOWN");
'''

def emit_gemini_runner_mjs(out_mjs: str | Path, *, mode: str = "chat", model: str | None = None, reasoning_level: str = "high", prompt: str, attachments: Sequence[str | Path] = (), out_md: str | Path, task_space: str = "vsk-studio", export_canvas_html: str | Path | None = None, project_url: str = "https://gemini.google.com/app") -> Path:
    """Emit a self-contained ego-browser ESM runner for Gemini Web Chat (4 Hydrogen) or Task (4 Carbon) defaulting to highest reasoning."""
    m = mode.lower().strip()
    if m not in ("chat", "task"): raise ValueError(f"Unsupported Gemini mode '{mode}'; choose 'chat' or 'task'")
    lvl = str(reasoning_level or "high").lower().strip()
    if lvl not in ("high", "medium", "low"): raise ValueError(f"Unsupported reasoning_level '{reasoning_level}'; choose 'high', 'medium', or 'low'")
    out_p = Path(out_mjs); out_p.parent.mkdir(parents=True, exist_ok=True); src = _RUNNER_TMPL
    rep = {"__SPACE_NAME__": task_space, "__MODEL_NAME__": model or ("4 Carbon" if m == "task" else "4 Hydrogen"), "__SEG_LABEL__": "任務" if m == "task" else "對話",
           "__REASONING_LEVEL__": lvl, "__PROMPT__": prompt, "__FILES__": [Path(f).resolve().as_posix() for f in attachments],
           "__OUT_MD__": Path(out_md).resolve().as_posix(), "__EXPORT_HTML__": Path(export_canvas_html).resolve().as_posix() if export_canvas_html else None, "__GEM_URL__": project_url}
    for k, v in rep.items(): src = src.replace(k, json.dumps(v, ensure_ascii=False))
    out_p.write_text(src, encoding="utf-8"); return out_p

def run_gemini_web(*, mode: str = "chat", model: str | None = None, reasoning_level: str = "high", prompt: str, attachments: Sequence[str | Path] = (), out_dir: str | Path, task_space: str = "vsk-studio", export_canvas_html: str | Path | None = None, dry_run: bool = True, timeout_s: int = 720, cmd_runner=subprocess.run) -> dict[str, Any]:
    """Emit Gemini Web runner artifacts and optionally invoke ego-browser with high reasoning and CAPTCHA fail-closed guard."""
    lvl, od = str(reasoning_level or "high").lower().strip(), Path(out_dir); od.mkdir(parents=True, exist_ok=True)
    stem, mdl = f"gemini_{mode.lower()}", model or ("4 Carbon" if mode.lower() == "task" else "4 Hydrogen")
    prompt_p, report_p = od / f"{stem}.prompt.txt", od / f"{stem}_report_HOLD.md"; prompt_p.write_text(prompt, encoding="utf-8")
    mjs_p = emit_gemini_runner_mjs(od / f"{stem}_runner.mjs", mode=mode, model=model, reasoning_level=lvl, prompt=prompt, attachments=attachments, out_md=report_p, task_space=task_space, export_canvas_html=export_canvas_html)
    if dry_run: return {"mode": mode, "model": mdl, "reasoning_level": lvl, "dry_run": True, "runner_mjs": str(mjs_p), "prompt_path": str(prompt_p), "report_md": str(report_p), "verdict": "DRY_RUN_READY", "disposition": "HOLD"}
    if not (exe := shutil.which("ego-browser")): raise FileNotFoundError("ego-browser CLI not found on PATH; cannot execute live Gemini Web runner")
    proc = cmd_runner([exe, "nodejs", "-e", f"await import('{mjs_p.resolve().as_uri()}')"], capture_output=True, text=True, timeout=timeout_s)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if "CAPTCHA_BLOCKED" in combined or "/sorry/" in combined: raise PermissionError("CAPTCHA_BLOCKED: human intervention required in Gemini Web; aborting fail-closed")
    if proc.returncode != 0: raise RuntimeError(f"ego-browser failed ({proc.returncode}): {combined[-600:]}")
    body = report_p.read_text(encoding="utf-8") if report_p.is_file() else ""; hit = re.search(r"\b(APPROVE|CHANGES_REQUESTED|REJECT)\b", body)
    return {"mode": mode, "model": mdl, "reasoning_level": lvl, "dry_run": False, "runner_mjs": str(mjs_p), "prompt_path": str(prompt_p), "report_md": str(report_p), "bytes": len(body.encode("utf-8")), "verdict": hit.group(1) if hit else "UNKNOWN", "disposition": "HOLD"}
