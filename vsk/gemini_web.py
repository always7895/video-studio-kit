"""First-class Gemini Web (Chat 4 Hydrogen & Task 4 Carbon) workflow builders and ego-browser runners (HOLD)."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence


def build_gemini_screenplay_task(brief: Mapping[str, Any]) -> str:
    """Build a Gemini Web Task (4 Carbon) adversarial screenplay & viral benchmark prompt."""
    ch = brief.get("channel", "workplace_drama")
    topic = brief.get("topic") or brief.get("title") or "Untitled"
    return (
        f"You are an adversarial Hollywood short-form Showrunner and 100M-Viral Growth Strategist.\n"
        f"Channel niche: {ch} | Topic: {topic} | Duration: {brief.get('duration', 45)}s.\n"
        f"Review this structured brief and return a stricter shot-by-shot improvement plan + 3 benchmark mechanics:\n"
        f"{json.dumps(dict(brief), ensure_ascii=False, indent=2)[:4000]}\n\n"
        f"Enforce: (1) 0-2s undeniable hook conflict, (2) zero narrator cliché tone, (3) zero voiceover clutter on pure product macro showcases, "
        f"(4) clear why_watch / why_share / why_buy payoff, and (5) strict compliance (no forbidden claims).\n"
        f"Finish with explicit APPROVE or CHANGES_REQUESTED."
    )


def build_gemini_music_audit_prompt(track_labels: Sequence[str], channel: str) -> str:
    """Build a blind Gemini Web (4 Hydrogen) commercial music & foley supervisor audit prompt."""
    listed = ", ".join(track_labels)
    return (
        f"Act as a ruthless Commercial Music Supervisor & Sound Designer auditing tracks for a 100M-viral {channel} production.\n"
        f"Listen carefully to ALL uploaded audio files: {listed}.\n"
        f"Judge each file independently without politeness:\n"
        f"1. Does it sound genuinely studio-recorded, modern, warm, and high-taste (100M viral quality), OR does it sound weird, repetitive, cheap, metallic, or robotic-looped?\n"
        f"2. Are there any sudden volume dropouts, distorted clipping, or mechanical noises (e.g., industrial machinery rumble on food foley)?\n"
        f"3. Rank every track 1-10, explicitly REJECT any weak/weird file, and recommend the best pairing.\n"
        f"End with a clear table and verdict APPROVE or CHANGES_REQUESTED."
    )


def build_gemini_video_judge_prompt(
    video_names: Sequence[str],
    telemetry_text: str,
    channel: str,
    *,
    strict_audio: bool = True,
    blind_mode: bool = True,
) -> str:
    """Build an uncompromising blind Gemini Web (4 Hydrogen) multimodal judge prompt with zero leading praise."""
    names = "; ".join(video_names)
    audio_block = (
        "1. **Blind Accent & Locale Authenticity**: Listen BLIND first and state the exact accent/nationality impression. FAIL (`CHANGES_REQUESTED`, score < 9.0) immediately if dialogue does not sound/look authentically native to the target locale (e.g., genuine Taiwanese `zh-TW` speakers in real Taiwan settings vs robotic/foreign TTS accents).\n"
        "2. **Frame-by-Frame AV Lip-Sync & Acting Match**: Check speech onset/offset vs mouth/jaw/brow/head acting and foley-to-action sync. FAIL immediately on ANY mouth lag, uncanny jaw-flap on a frozen face, or mismatched SFX.\n"
        if strict_audio
        else ""
    )
    telem_block = "" if blind_mode else f"\nReference telemetry (verify independently, never trust blindly):\n{telemetry_text}\n"
    return (
        f"Act as an unforgiving viewer & Senior Commercial Director blindly reviewing {len(video_names)} finished {channel} cut(s): {names}.\n"
        f"Do NOT give politeness credit. Watch AND genuinely listen to the full audio+video tracks of every uploaded MP4.\n\n"
        f"Mandatory Rejection Rules (FAIL with `CHANGES_REQUESTED` if ANY defect is perceived):\n"
        f"{audio_block}"
        f"3. **Camera Smoothness & World Continuity**: FAIL immediately on ANY subtle crop jitter, stair-step shake, product halo/edge ring, distorted face/hands, or jarring cut to unrelated dark-void stock B-roll that breaks scene continuity.\n"
        f"4. **Story Substance, Origin/Raw Ingredients & 100M-Viral Hook**: FAIL immediately if there is no genuine story conflict/payoff, if product ads only slide pills/capsules/bottles around without real terroir/origin & raw ingredients, or if dialogue uses cliché infomercial tropes.\n"
        f"{telem_block}\n"
        f"List concrete timestamped flaws first, score across the 10 dimensions (1-10 scale; require >= 9.0 cleanly to PASS), and finish with exact verdict: APPROVE or CHANGES_REQUESTED."
    )


def build_gemini_carbon_audit_prompt(scope_title: str, artifact_summary: str) -> str:
    """Build a Gemini Web Task (4 Carbon) comprehensive repository + media audit prompt."""
    return (
        f"Execute a full cross-check Task Mode audit for: {scope_title}.\n"
        f"Verify every artifact summary below for consistency, compliance, zero fabricated metrics, and public-repo privacy:\n"
        f"{artifact_summary[:6000]}\n\n"
        f"Output an executive verification ledger marking PASS/FAIL per item and finish with APPROVE or CHANGES_REQUESTED."
    )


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

const spaces = await listTaskSpaces();
const sp = spaces.find((s) => s.name === SPACE_NAME);
const task = !sp
  ? await taskSpace(SPACE_NAME)
  : sp.ownership === "user"
    ? await claimTaskSpace(sp.id)
    : sp.ownership === "agentDelegatedToUser"
      ? await takeOverTaskSpace(sp.id)
      : await taskSpace(sp.id);

let pGem = null;
for (const p of await task.pages()) {
  const u = await p.url().catch(() => "");
  if (u.includes("gemini.google.com") && !u.includes("/sorry/")) { pGem = p; break; }
}
if (!pGem) pGem = await task.newPage();

async function closeOverlays() {
  await pGem.evaluate(`document.querySelectorAll('.cdk-overlay-backdrop').forEach((b) => b.click())`).catch(() => {});
  await pGem.keyboard.press("Escape").catch(() => {});
  await pGem.waitForTimeout(300);
}
await closeOverlays();
const curUrl = await pGem.url().catch(() => "");
const clickedNew = curUrl.includes("gemini.google.com")
  ? await pGem.evaluate(`(() => { const a = document.querySelector('a[aria-label="新對話"]'); if (a && a.offsetParent !== null) { a.click(); return true; } return false; })()`).catch(() => false)
  : false;
if (!clickedNew) await pGem.goto(GEM_URL, { waitUntil: "domcontentloaded", timeout: 45000 });
await pGem.waitForTimeout(1800);
if ((await pGem.url().catch(() => "")).includes("/sorry/")) throw new Error("CAPTCHA_BLOCKED");

const pressed = await pGem.evaluate(`((lbl) => [...document.querySelectorAll('button.gem-segmented-button-action')].find(b => (b.innerText||'').trim() === lbl)?.getAttribute('aria-pressed'))(${JSON.stringify(SEG_LABEL)})`).catch(() => "true");
if (pressed !== "true") {
  await pGem.evaluate(`((lbl) => [...document.querySelectorAll('button.gem-segmented-button-action')].find(b => (b.innerText||'').trim() === lbl)?.click())(${JSON.stringify(SEG_LABEL)})`).catch(() => {});
  await pGem.waitForTimeout(600);
}

const shortModel = MODEL_NAME.replace(/^4\s+/, "");
const curMode = await pGem.evaluate(`document.querySelector('button[aria-label*="開啟模式挑選器"]')?.innerText || ''`).catch(() => "");
if (!curMode.includes(shortModel)) {
  await closeOverlays();
  await pGem.evaluate(`document.querySelector('button[aria-label*="開啟模式挑選器"]')?.click()`).catch(() => {});
  await pGem.waitForTimeout(500);
  await pGem.evaluate(`((m) => { [...document.querySelectorAll('[role="menuitem"], [role="menuitemradio"], button')].find(e => (e.innerText||'').includes(m))?.click(); })(${JSON.stringify(MODEL_NAME)})`).catch(() => {});
  await pGem.waitForTimeout(600);
  await closeOverlays();
}

const thinkPatterns = {
  high: String.raw`(?:^|\s)高(?:\s|$)|詳盡|\bHigh\b|\bMax\b`,
  medium: String.raw`(?:^|\s)中等(?:\s|$)|適中|\bMedium\b`,
  low: String.raw`(?:^|\s)低(?:\s|$)|快速|\bLow\b`,
};
const thinkPat = thinkPatterns[REASONING_LEVEL] || thinkPatterns.high;
await closeOverlays();
await pGem.evaluate(`document.querySelector('button[aria-label*="開啟模式挑選器"]')?.click()`).catch(() => {});
await pGem.waitForTimeout(500);
const hasThinking = await pGem.evaluate(`(() => {
  const item = [...document.querySelectorAll('[role="menuitem"], [role="menuitemradio"], button')].find((e) => /思考程度|Thinking/i.test(e.innerText || ""));
  if (!item) return false;
  item.click();
  return true;
})()`).catch(() => false);
if (hasThinking) {
  await pGem.waitForTimeout(500);
  const pickRes = await pGem.evaluate(`((patStr) => {
    const re = new RegExp(patStr, "i");
    const cands = [...document.querySelectorAll('[role="menuitemradio"], [role="menuitem"]')].filter((e) => re.test((e.innerText || "").trim()));
    cands.sort((a, b) => (a.innerText || "").length - (b.innerText || "").length);
    const tgt = cands[0];
    if (!tgt) return { status: "option_not_found", checked: false, label: "" };
    const lbl = (tgt.innerText || "").replace(/\s+/g, " ").trim();
    if (tgt.getAttribute("aria-checked") === "true") return { status: "already_checked", checked: true, label: lbl };
    tgt.click();
    return { status: "clicked", checked: tgt.getAttribute("aria-checked") === "true", label: lbl };
  })(${JSON.stringify(thinkPat)})`).catch(() => ({ status: "eval_error", checked: false, label: "" }));
  let verified = !!pickRes.checked;
  if (pickRes.status === "clicked" && !verified) {
    await pGem.waitForTimeout(400);
    await closeOverlays();
    await pGem.evaluate(`document.querySelector('button[aria-label*="開啟模式挑選器"]')?.click()`).catch(() => {});
    await pGem.waitForTimeout(450);
    await pGem.evaluate(`(() => { const item = [...document.querySelectorAll('[role="menuitem"], [role="menuitemradio"], button')].find((e) => /思考程度|Thinking/i.test(e.innerText || "")); item?.click(); })()`).catch(() => {});
    await pGem.waitForTimeout(450);
    verified = await pGem.evaluate(`((patStr) => {
      const re = new RegExp(patStr, "i");
      const cands = [...document.querySelectorAll('[role="menuitemradio"], [role="menuitem"]')].filter((e) => re.test((e.innerText || "").trim()));
      cands.sort((a, b) => (a.innerText || "").length - (b.innerText || "").length);
      return cands[0]?.getAttribute("aria-checked") === "true";
    })(${JSON.stringify(thinkPat)})`).catch(() => false);
  }
  console.log("GEMINI_THINKING:", REASONING_LEVEL, pickRes.status, "verified=", verified, pickRes.label);
} else {
  console.log("GEMINI_THINKING:", REASONING_LEVEL, "not_shown_in_mode", MODEL_NAME, SEG_LABEL);
}
await closeOverlays();

if (FILES.length > 0) {
  const menuOpen = await pGem.evaluate(`!!document.querySelector('gem-menu-item[aria-label*="上傳檔案"]')`).catch(() => false);
  if (!menuOpen) { await pGem.click('css=button[aria-label="上傳與工具"]', { label: "open upload menu" }); await pGem.waitForTimeout(800); }
  const fcP = pGem.waitForFileChooser({ timeout: 25000 });
  await pGem.click('css=gem-menu-item[aria-label*="上傳檔案"]', { label: "upload files" });
  const fc = await fcP;
  await fc.setFiles(FILES);
  for (let w = 0; w < 45; w++) {
    if ((await pGem.evaluate(`document.querySelectorAll(${JSON.stringify(CHIP_SEL)}).length`)) >= FILES.length) break;
    await pGem.waitForTimeout(1200);
  }
  await pGem.waitForTimeout(FILES.some(f => f.endsWith(".mp4")) ? 20000 : 5000);
}

const prevQ = await pGem.evaluate(`document.querySelectorAll('user-query').length`).catch(() => 0);
const prevR = await pGem.evaluate(`document.querySelectorAll('model-response').length`).catch(() => 0);
await pGem.click('css=[role="textbox"]', { label: "focus prompt box" });
await pGem.evaluate(`((txt) => {
  const el = document.querySelector('[role="textbox"][aria-label*="Gemini"]') || document.querySelector('[role="textbox"]');
  el.focus(); document.execCommand('insertText', false, txt); el.dispatchEvent(new Event('input', { bubbles: true }));
})(${JSON.stringify(PROMPT)})`);
await pGem.waitForTimeout(800);
for (let k = 0; k < 20; k++) {
  const sent = await pGem.evaluate(`(() => { const b = document.querySelector('button[aria-label*="傳送"], button[aria-label*="Send"]'); if (b && !b.disabled && b.getAttribute('aria-disabled') !== 'true') { b.click(); return true; } return false; })()`);
  if (sent) break;
  await pGem.waitForTimeout(1500);
}
for (let q = 0; q < 15; q++) {
  if ((await pGem.evaluate(`document.querySelectorAll('user-query').length`)) > prevQ) break;
  await pGem.waitForTimeout(1200);
}

let prevLen = 0, stable = 0, reply = "";
for (let i = 0; i < 180; i++) {
  await pGem.waitForTimeout(3000);
  if ((await pGem.url().catch(() => "")).includes("/sorry/")) throw new Error("CAPTCHA_BLOCKED");
  const st = await pGem.evaluate(`((minR) => {
    const stop = document.querySelector('button[aria-label*="停止"], button[aria-label*="Stop"], mat-progress-bar, .response-streaming, .thinking-indicator, .pending');
    const rs = [...document.querySelectorAll('model-response')];
    if (rs.length <= minR) return { generating: true, len: 0, txt: "" };
    const last = rs.at(-1);
    const txt = (last ? (last.querySelector('message-content') || last).innerText : '') || '';
    return { generating: !!stop, len: txt.length, txt };
  })(${prevR})`);
  if (!st.generating && st.len > 400 && st.len === prevLen) {
    stable++;
    if ((/(APPROVE|CHANGES_REQUESTED|REJECT)/.test(st.txt) && stable >= 4) || stable >= 7) { reply = st.txt; break; }
  } else {
    stable = 0;
  }
  prevLen = st.len; reply = st.txt;
}

fs.mkdirSync(path.dirname(OUT_MD), { recursive: true });
fs.writeFileSync(OUT_MD, `# Gemini Web Report (${MODEL_NAME} / ${SEG_LABEL})\n\nTime: ${new Date().toISOString()}\nReasoning: ${REASONING_LEVEL}\nSource: ${await pGem.url()}\n\n---\n\n${reply}\n`, "utf8");
if (EXPORT_HTML) fs.writeFileSync(EXPORT_HTML, `<!-- ${await pGem.url()} -->\n<pre>${reply}</pre>`, "utf8");
console.log("GEMINI_DONE:", OUT_MD, "len=", reply.length, "verdict=", /(APPROVE|CHANGES_REQUESTED|REJECT)/.exec(reply)?.[1] || "UNKNOWN");
'''


def emit_gemini_runner_mjs(
    out_mjs: str | Path,
    *,
    mode: str = "chat",
    model: str | None = None,
    reasoning_level: str = "high",
    prompt: str,
    attachments: Sequence[str | Path] = (),
    out_md: str | Path,
    task_space: str = "vsk-studio",
    export_canvas_html: str | Path | None = None,
    project_url: str = "https://gemini.google.com/app",
) -> Path:
    """Emit a self-contained ego-browser ESM runner for Gemini Web Chat (4 Hydrogen) or Task (4 Carbon) defaulting to highest reasoning."""
    mode_norm = mode.lower().strip()
    if mode_norm not in ("chat", "task"):
        raise ValueError(f"Unsupported Gemini mode '{mode}'; choose 'chat' or 'task'")
    level_norm = str(reasoning_level or "high").lower().strip()
    if level_norm not in ("high", "medium", "low"):
        raise ValueError(f"Unsupported reasoning_level '{reasoning_level}'; choose 'high', 'medium', or 'low'")
    model_use = model or ("4 Carbon" if mode_norm == "task" else "4 Hydrogen")
    seg_lbl = "任務" if mode_norm == "task" else "對話"
    out_p = Path(out_mjs)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    files_norm = [Path(f).resolve().as_posix() for f in attachments]
    src = _RUNNER_TMPL
    for k, v in {
        "__SPACE_NAME__": json.dumps(task_space, ensure_ascii=False),
        "__MODEL_NAME__": json.dumps(model_use, ensure_ascii=False),
        "__SEG_LABEL__": json.dumps(seg_lbl, ensure_ascii=False),
        "__REASONING_LEVEL__": json.dumps(level_norm, ensure_ascii=False),
        "__PROMPT__": json.dumps(prompt, ensure_ascii=False),
        "__FILES__": json.dumps(files_norm, ensure_ascii=False),
        "__OUT_MD__": json.dumps(Path(out_md).resolve().as_posix(), ensure_ascii=False),
        "__EXPORT_HTML__": json.dumps(Path(export_canvas_html).resolve().as_posix() if export_canvas_html else None, ensure_ascii=False),
        "__GEM_URL__": json.dumps(project_url, ensure_ascii=False),
    }.items():
        src = src.replace(k, v)
    out_p.write_text(src, encoding="utf-8")
    return out_p


def run_gemini_web(
    *,
    mode: str = "chat",
    model: str | None = None,
    reasoning_level: str = "high",
    prompt: str,
    attachments: Sequence[str | Path] = (),
    out_dir: str | Path,
    task_space: str = "vsk-studio",
    export_canvas_html: str | Path | None = None,
    dry_run: bool = True,
    timeout_s: int = 720,
    cmd_runner=subprocess.run,
) -> dict[str, Any]:
    """Emit Gemini Web runner artifacts and optionally invoke ego-browser with high reasoning and CAPTCHA fail-closed guard."""
    level_norm = str(reasoning_level or "high").lower().strip()
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    stem = f"gemini_{mode.lower()}"
    prompt_p = od / f"{stem}.prompt.txt"
    prompt_p.write_text(prompt, encoding="utf-8")
    report_p = od / f"{stem}_report_HOLD.md"
    mjs_p = emit_gemini_runner_mjs(
        od / f"{stem}_runner.mjs",
        mode=mode, model=model, reasoning_level=level_norm, prompt=prompt, attachments=attachments, out_md=report_p,
        task_space=task_space, export_canvas_html=export_canvas_html,
    )
    if dry_run:
        return {
            "mode": mode, "model": model or ("4 Carbon" if mode == "task" else "4 Hydrogen"),
            "reasoning_level": level_norm,
            "dry_run": True, "runner_mjs": str(mjs_p), "prompt_path": str(prompt_p), "report_md": str(report_p),
            "verdict": "DRY_RUN_READY", "disposition": "HOLD",
        }
    exe = shutil.which("ego-browser")
    if not exe:
        raise FileNotFoundError("ego-browser CLI not found on PATH; cannot execute live Gemini Web runner")
    uri = mjs_p.resolve().as_uri()
    proc = cmd_runner([exe, "nodejs", "-e", f"await import('{uri}')"], capture_output=True, text=True, timeout=timeout_s)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if "CAPTCHA_BLOCKED" in combined or "/sorry/" in combined:
        raise PermissionError("CAPTCHA_BLOCKED: human intervention required in Gemini Web; aborting fail-closed")
    if proc.returncode != 0:
        raise RuntimeError(f"ego-browser failed ({proc.returncode}): {combined[-600:]}")
    body = report_p.read_text(encoding="utf-8") if report_p.is_file() else ""
    m = re.search(r"\b(APPROVE|CHANGES_REQUESTED|REJECT)\b", body)
    return {
        "mode": mode, "model": model or ("4 Carbon" if mode == "task" else "4 Hydrogen"),
        "reasoning_level": level_norm,
        "dry_run": False, "runner_mjs": str(mjs_p), "prompt_path": str(prompt_p),
        "report_md": str(report_p), "bytes": len(body.encode("utf-8")),
        "verdict": m.group(1) if m else "UNKNOWN", "disposition": "HOLD",
    }
