#!/usr/bin/env node
/**
 * build_hyperframes_overlays.mjs
 *
 * Stage 1 of the Hybrid Shorts Pipeline:
 * Generates contract-compliant Hyperframes HTML/CSS/GSAP compositions for:
 *   1. Hook Banner (0s - 3.0s)
 *   2. Timed Motion Cards (key stat, infographic callouts, quiz cards)
 *   3. CTA End-Card (3.0s outro)
 *
 * Each composition has a transparent background and renders via `hyperframes render`
 * to VP9 WebM with alpha (`yuva420p`) for compositing inside Remotion.
 */

import fs from "node:fs";
import path from "node:path";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { fileURLToPath } from "node:url";

const execFileAsync = promisify(execFile);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const STUDIO_ROOT = path.resolve(__dirname, "..");
const REPO_ROOT = path.resolve(STUDIO_ROOT, "..");

let WIDTH = 1080;
let HEIGHT = 1920;
const FPS = 30;

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function resolveHyperframesBin() {
  return path.join(STUDIO_ROOT, "node_modules", ".bin", "hyperframes");
}

function findChromeExecutable() {
  if (process.env.CHROME_PATH && fs.existsSync(process.env.CHROME_PATH)) {
    return process.env.CHROME_PATH;
  }
  const candidates = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
  ];
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  return null;
}

function copyIfExists(src, dst) {
  if (src && fs.existsSync(src)) {
    fs.mkdirSync(path.dirname(dst), { recursive: true });
    fs.copyFileSync(src, dst);
    return true;
  }
  return false;
}

function prepareProjectAssets(hfProjectDir, jobData) {
  const vendorDir = path.join(hfProjectDir, "assets", "vendor");
  const fontsDir = path.join(hfProjectDir, "assets", "fonts");
  const brandingDir = path.join(hfProjectDir, "assets", "branding");
  fs.mkdirSync(vendorDir, { recursive: true });
  fs.mkdirSync(fontsDir, { recursive: true });
  fs.mkdirSync(brandingDir, { recursive: true });

  // Local GSAP so Hyperframes works 100% offline
  const gsapSrc = path.join(STUDIO_ROOT, "node_modules", "gsap", "dist", "gsap.min.js");
  if (!copyIfExists(gsapSrc, path.join(vendorDir, "gsap.min.js"))) {
    throw new Error(`Missing local gsap.min.js at ${gsapSrc}`);
  }

  // Local brand fonts
  const repoFontsDir = path.join(REPO_ROOT, "assets", "fonts");
  const fontFiles = [
    "Montserrat-Bold.ttf",
    "Montserrat-ExtraBold.ttf",
    "Montserrat-Black.ttf",
    "Roboto-Regular.ttf",
    "Roboto-Bold.ttf",
  ];
  const availableFonts = [];
  for (const f of fontFiles) {
    if (copyIfExists(path.join(repoFontsDir, f), path.join(fontsDir, f))) {
      availableFonts.push(f);
    }
  }

  // Optional Telegram brand image for CTA end-card
  let brandRelPath = null;
  const brandCandidates = [
    jobData.brandImageAbsPath,
    path.join(REPO_ROOT, "assets", "branding", "tele_brand2.jpg"),
    path.join(REPO_ROOT, "assets", "branding", "tele_brand1.jpg"),
  ];
  for (const candidate of brandCandidates) {
    if (candidate && fs.existsSync(candidate)) {
      const ext = path.extname(candidate) || ".jpg";
      const target = path.join(brandingDir, `brand${ext}`);
      fs.copyFileSync(candidate, target);
      brandRelPath = `assets/branding/brand${ext}`;
      break;
    }
  }

  return { availableFonts, brandRelPath };
}

function buildFontFaceCss(availableFonts) {
  const rules = [];
  if (availableFonts.includes("Montserrat-Bold.ttf")) {
    rules.push(`@font-face { font-family: 'VJMontserrat'; src: url('assets/fonts/Montserrat-Bold.ttf') format('truetype'); font-weight: 700; font-style: normal; }`);
  }
  if (availableFonts.includes("Montserrat-ExtraBold.ttf")) {
    rules.push(`@font-face { font-family: 'VJMontserrat'; src: url('assets/fonts/Montserrat-ExtraBold.ttf') format('truetype'); font-weight: 800; font-style: normal; }`);
  }
  if (availableFonts.includes("Montserrat-Black.ttf")) {
    rules.push(`@font-face { font-family: 'VJMontserrat'; src: url('assets/fonts/Montserrat-Black.ttf') format('truetype'); font-weight: 900; font-style: normal; }`);
  }
  if (availableFonts.includes("Roboto-Regular.ttf")) {
    rules.push(`@font-face { font-family: 'VJRoboto'; src: url('assets/fonts/Roboto-Regular.ttf') format('truetype'); font-weight: 400; font-style: normal; }`);
  }
  if (availableFonts.includes("Roboto-Bold.ttf")) {
    rules.push(`@font-face { font-family: 'VJRoboto'; src: url('assets/fonts/Roboto-Bold.ttf') format('truetype'); font-weight: 700; font-style: normal; }`);
  }
  return rules.join("\n");
}

function wrapCompositionHtml({ compId, duration, fontCss, styles, bodyHtml, scriptBody }) {
  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <style>
    ${fontCss}
    * { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      width: ${WIDTH}px;
      height: ${HEIGHT}px;
      background: transparent !important;
      overflow: hidden;
      font-family: 'Noto Sans Tamil', 'VJMontserrat', 'Montserrat', 'VJRoboto', 'Roboto', sans-serif;
    }
    #root {
      position: relative;
      width: ${WIDTH}px;
      height: ${HEIGHT}px;
      background: transparent !important;
    }
    ${styles}
  </style>
  <script src="assets/vendor/gsap.min.js"></script>
</head>
<body>
  <div id="root" data-composition-id="${escapeHtml(compId)}" data-start="0" data-duration="${duration.toFixed(2)}" data-width="${WIDTH}" data-height="${HEIGHT}" data-fps="${FPS}">
    ${bodyHtml}
  </div>
  <script>
    const tl = gsap.timeline({ paused: true });
    ${scriptBody}
    window.__timelines = window.__timelines || {};
    window.__timelines["${escapeHtml(compId)}"] = tl;
  </script>
</body>
</html>
`;
}

function generateHookComposition({ hookText, category, accentHex, fontCss }) {
  const duration = 3.0;
  const cleanHook = (hookText || "Tech Update You Missed").trim().slice(0, 90);
  const cleanCat = (category || "AI & TECH").toUpperCase().slice(0, 28);

  const styles = `
    .hook-stage {
      position: absolute;
      inset: 0;
      pointer-events: none;
    }
    .hook-wrap {
      position: absolute;
      left: 56px;
      right: 56px;
      top: 470px;
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 22px;
    }
    .hook-pill {
      display: inline-flex;
      align-items: center;
      gap: 12px;
      padding: 12px 28px;
      border-radius: 999px;
      background: rgba(10, 12, 22, 0.86);
      border: 2px solid ${accentHex};
      box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45), 0 0 24px ${accentHex}55;
      color: ${accentHex};
      font-size: 26px;
      font-weight: 800;
      letter-spacing: 2.2px;
      text-transform: uppercase;
    }
    .hook-dot {
      width: 12px;
      height: 12px;
      border-radius: 50%;
      background: ${accentHex};
      box-shadow: 0 0 14px ${accentHex};
    }
    .hook-card {
      width: 100%;
      padding: 38px 42px;
      border-radius: 28px;
      background: linear-gradient(145deg, rgba(12, 14, 24, 0.90), rgba(18, 22, 38, 0.84));
      border: 2px solid rgba(255, 255, 255, 0.14);
      box-shadow: 0 24px 60px rgba(0, 0, 0, 0.55), inset 0 1px 0 rgba(255, 255, 255, 0.16);
      position: relative;
      overflow: hidden;
    }
    .hook-accent-bar {
      position: absolute;
      left: 0;
      top: 0;
      bottom: 0;
      width: 10px;
      background: ${accentHex};
      box-shadow: 0 0 24px ${accentHex};
    }
    .hook-title {
      margin: 0;
      color: #FFFFFF;
      font-size: 58px;
      line-height: 1.16;
      font-weight: 900;
      text-align: center;
      text-shadow: 0 4px 18px rgba(0, 0, 0, 0.65);
      word-wrap: break-word;
    }
    .hook-underline {
      margin: 22px auto 0;
      width: 240px;
      height: 6px;
      border-radius: 999px;
      background: linear-gradient(90deg, transparent, ${accentHex}, transparent);
    }
  `;

  const bodyHtml = `
    <div class="clip hook-stage" data-start="0" data-duration="${duration}" data-track-index="0" data-layout-allow-overlap>
      <div class="hook-wrap" id="hook-wrap">
        <div class="hook-pill" id="hook-pill">
          <span class="hook-dot"></span>
          <span>${escapeHtml(cleanCat)}</span>
        </div>
        <div class="hook-card" id="hook-card">
          <div class="hook-accent-bar"></div>
          <h1 class="hook-title" id="hook-title">${escapeHtml(cleanHook)}</h1>
          <div class="hook-underline" id="hook-underline"></div>
        </div>
      </div>
    </div>
  `;

  const scriptBody = `
    tl.fromTo("#hook-pill",
      { opacity: 0, y: -36, scale: 0.88 },
      { opacity: 1, y: 0, scale: 1, duration: 0.35, ease: "power3.out" },
      0
    );
    tl.fromTo("#hook-card",
      { opacity: 0, y: 48, scale: 0.92 },
      { opacity: 1, y: 0, scale: 1, duration: 0.42, ease: "back.out(1.4)" },
      0.06
    );
    tl.fromTo("#hook-underline",
      { scaleX: 0, opacity: 0 },
      { scaleX: 1, opacity: 1, duration: 0.45, ease: "power2.out" },
      0.32
    );
    tl.fromTo("#hook-wrap",
      { opacity: 1, y: 0 },
      { opacity: 0, y: -28, duration: 0.38, ease: "power2.in" },
      2.52
    );
  `;

  return wrapCompositionHtml({
    compId: "hook_overlay",
    duration,
    fontCss,
    styles,
    bodyHtml,
    scriptBody,
  });
}

function generateCardComposition({ compId, card, accentHex, fontCss }) {
  const duration = Math.max(1.8, Math.min(4.0, Number(card.duration || 2.6)));
  const fadeOutAt = Math.max(1.2, duration - 0.35);
  const kind = card.kind || "stat";
  const badge = escapeHtml(card.badge || "KEY METRIC");
  const headline = escapeHtml(card.headline || "");
  const subtext = escapeHtml(card.subtext || "");
  const leftLabel = escapeHtml(card.leftLabel || "BEFORE");
  const leftVal = escapeHtml(card.leftVal || "");
  const rightLabel = escapeHtml(card.rightLabel || "AFTER");
  const rightVal = escapeHtml(card.rightVal || "");

  let innerHtml = "";
  if (kind === "comparison" && leftVal && rightVal) {
    innerHtml = `
      <div class="card-badge">${badge}</div>
      <div class="comp-grid">
        <div class="comp-col comp-left">
          <div class="comp-lbl">${leftLabel}</div>
          <div class="comp-val">${leftVal}</div>
        </div>
        <div class="comp-vs">VS</div>
        <div class="comp-col comp-right">
          <div class="comp-lbl">${rightLabel}</div>
          <div class="comp-val">${rightVal}</div>
        </div>
      </div>
    `;
  } else if (kind === "quiz_options" && Array.isArray(card.options)) {
    const optsHtml = card.options
      .slice(0, 3)
      .map(
        (opt, idx) => `
      <div class="quiz-opt">
        <span class="quiz-letter">${String.fromCharCode(65 + idx)}</span>
        <span class="quiz-text">${escapeHtml(opt)}</span>
      </div>`
      )
      .join("");
    innerHtml = `
      <div class="card-badge">${badge}</div>
      <div class="quiz-list">${optsHtml}</div>
    `;
  } else {
    innerHtml = `
      <div class="card-badge">${badge}</div>
      <div class="stat-value">${headline}</div>
      ${subtext ? `<div class="stat-label">${subtext}</div>` : ""}
    `;
  }

  const styles = `
    .card-stage {
      position: absolute;
      inset: 0;
      pointer-events: none;
    }
    .motion-card {
      position: absolute;
      left: 64px;
      right: 64px;
      top: 340px;
      padding: 32px 36px;
      border-radius: 26px;
      background: linear-gradient(155deg, rgba(14, 17, 29, 0.90), rgba(22, 27, 46, 0.85));
      border: 2px solid ${accentHex}aa;
      box-shadow: 0 22px 54px rgba(0, 0, 0, 0.52), 0 0 32px ${accentHex}33;
      display: flex;
      flex-direction: column;
      align-items: center;
      text-align: center;
      gap: 14px;
    }
    .card-badge {
      padding: 8px 22px;
      border-radius: 999px;
      background: ${accentHex}24;
      border: 1.5px solid ${accentHex};
      color: ${accentHex};
      font-size: 22px;
      font-weight: 800;
      letter-spacing: 2px;
      text-transform: uppercase;
    }
    .stat-value {
      color: #FFFFFF;
      font-size: 60px;
      font-weight: 900;
      line-height: 1.1;
      text-shadow: 0 4px 16px rgba(0, 0, 0, 0.5);
    }
    .stat-label {
      color: #D4DCFF;
      font-size: 32px;
      font-weight: 600;
      line-height: 1.25;
      max-width: 840px;
    }
    .comp-grid {
      display: flex;
      align-items: center;
      justify-content: space-between;
      width: 100%;
      gap: 16px;
      margin-top: 6px;
    }
    .comp-col {
      flex: 1;
      padding: 20px;
      border-radius: 18px;
      background: rgba(255, 255, 255, 0.06);
      border: 1px solid rgba(255, 255, 255, 0.12);
    }
    .comp-right {
      border-color: ${accentHex};
      background: ${accentHex}18;
    }
    .comp-lbl {
      font-size: 22px;
      font-weight: 800;
      color: ${accentHex};
      margin-bottom: 8px;
    }
    .comp-val {
      font-size: 30px;
      font-weight: 700;
      color: #FFFFFF;
      line-height: 1.2;
    }
    .comp-vs {
      font-size: 28px;
      font-weight: 900;
      color: ${accentHex};
    }
    .quiz-list {
      width: 100%;
      display: flex;
      flex-direction: column;
      gap: 14px;
      margin-top: 6px;
    }
    .quiz-opt {
      display: flex;
      align-items: center;
      gap: 16px;
      padding: 16px 22px;
      border-radius: 16px;
      background: rgba(255, 255, 255, 0.08);
      border: 1.5px solid rgba(255, 255, 255, 0.16);
      text-align: left;
    }
    .quiz-letter {
      width: 44px;
      height: 44px;
      border-radius: 12px;
      background: ${accentHex};
      color: #080A12;
      font-weight: 900;
      font-size: 24px;
      display: flex;
      align-items: center;
      justify-content: center;
      flex-shrink: 0;
    }
    .quiz-text {
      color: #FFFFFF;
      font-size: 28px;
      font-weight: 700;
      line-height: 1.2;
    }
  `;

  const bodyHtml = `
    <div class="clip card-stage" data-start="0" data-duration="${duration}" data-track-index="0" data-layout-allow-overlap>
      <div class="motion-card" id="motion-card">
        ${innerHtml}
      </div>
    </div>
  `;

  const scriptBody = `
    tl.fromTo("#motion-card",
      { opacity: 0, y: 36, scale: 0.92 },
      { opacity: 1, y: 0, scale: 1, duration: 0.36, ease: "back.out(1.4)" },
      0
    );
    tl.fromTo("#motion-card",
      { opacity: 1, y: 0, scale: 1 },
      { opacity: 0, y: -24, scale: 0.96, duration: 0.32, ease: "power2.in" },
      ${fadeOutAt.toFixed(2)}
    );
  `;

  return wrapCompositionHtml({
    compId,
    duration,
    fontCss,
    styles,
    bodyHtml,
    scriptBody,
  });
}

function generateCtaComposition({ ctaHeadline, ctaDescription, brandRelPath, pillHex, accentHex, fontCss }) {
  const duration = 3.0;
  const cleanHead = escapeHtml((ctaHeadline || "Join for Daily AI Drops").slice(0, 72));
  const cleanDesc = escapeHtml((ctaDescription || "Daily tech breakdowns & prompts").slice(0, 96));

  const brandHtml = brandRelPath
    ? `<div class="brand-frame" id="brand-frame"><img src="${escapeHtml(brandRelPath)}" alt="Channel Brand" /></div>`
    : `<div class="brand-fallback" id="brand-frame">@vjtechtips</div>`;

  const styles = `
    .cta-stage {
      position: absolute;
      inset: 0;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: space-between;
      padding: 130px 64px 180px;
      background: radial-gradient(circle at 50% 25%, ${accentHex}22, rgba(10, 10, 15, 0.96) 65%);
    }
    .cta-heading {
      color: #FFFFFF;
      font-size: 54px;
      font-weight: 900;
      text-align: center;
      line-height: 1.15;
      margin: 0;
      text-shadow: 0 6px 24px rgba(0, 0, 0, 0.6);
    }
    .brand-frame {
      width: 920px;
      border-radius: 28px;
      overflow: hidden;
      border: 2px solid ${accentHex}88;
      box-shadow: 0 24px 64px rgba(0, 0, 0, 0.65), 0 0 36px ${accentHex}33;
      background: #0D0F18;
    }
    .brand-frame img {
      width: 100%;
      height: auto;
      max-height: 680px;
      object-fit: contain;
      display: block;
    }
    .brand-fallback {
      padding: 48px 72px;
      border-radius: 28px;
      background: rgba(255, 255, 255, 0.06);
      border: 2px solid ${accentHex};
      color: ${accentHex};
      font-size: 56px;
      font-weight: 900;
    }
    .cta-bottom {
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 26px;
      width: 100%;
    }
    .cta-pill {
      padding: 28px 96px;
      border-radius: 999px;
      background: ${pillHex};
      color: #05070B;
      font-size: 48px;
      font-weight: 900;
      box-shadow: 0 14px 40px ${pillHex}66;
      letter-spacing: 0.5px;
    }
    .cta-desc {
      color: #D2D7E8;
      font-size: 32px;
      font-weight: 600;
      text-align: center;
      margin: 0;
    }
  `;

  const bodyHtml = `
    <div class="clip cta-stage" data-start="0" data-duration="${duration}" data-track-index="0" data-layout-allow-overlap>
      <h2 class="cta-heading" id="cta-heading">${cleanHead}</h2>
      ${brandHtml}
      <div class="cta-bottom">
        <div class="cta-pill" id="cta-pill">Link in Bio</div>
        <p class="cta-desc" id="cta-desc">${cleanDesc}</p>
      </div>
    </div>
  `;

  const scriptBody = `
    tl.fromTo("#cta-heading",
      { opacity: 0, y: -32 },
      { opacity: 1, y: 0, duration: 0.42, ease: "power3.out" },
      0
    );
    tl.fromTo("#brand-frame",
      { opacity: 0, scale: 0.92, y: 24 },
      { opacity: 1, scale: 1, y: 0, duration: 0.48, ease: "back.out(1.2)" },
      0.12
    );
    tl.fromTo("#cta-pill",
      { opacity: 0, scale: 0.85, y: 28 },
      { opacity: 1, scale: 1, y: 0, duration: 0.45, ease: "back.out(1.6)" },
      0.24
    );
    tl.fromTo("#cta-pill",
      { scale: 1 },
      { scale: 1.06, duration: 0.45, yoyo: true, repeat: 2, ease: "sine.inOut" },
      0.85
    );
    tl.fromTo("#cta-desc",
      { opacity: 0, y: 16 },
      { opacity: 1, y: 0, duration: 0.36, ease: "power2.out" },
      0.35
    );
  `;

  return wrapCompositionHtml({
    compId: "cta_endcard",
    duration,
    fontCss,
    styles,
    bodyHtml,
    scriptBody,
  });
}

async function renderHyperframesComposition({
  hfBin,
  hfProjectDir,
  compFile,
  outputWebm,
  chromePath,
  framesCacheDir,
}) {
  const args = [
    "render",
    hfProjectDir,
    "-c",
    compFile,
    "--format",
    "webm",
    "--fps",
    String(FPS),
    "--quality",
    "looks",
    "--low-memory-mode",
    "--frames-cache-dir",
    framesCacheDir,
    "-o",
    outputWebm,
  ];
  if (process.env.CI === "true" || process.env.GITHUB_ACTIONS === "true") {
    args.push("--no-browser-gpu");
  }
  const env = {
    ...process.env,
    HYPERFRAMES_TELEMETRY: "0",
    PRODUCER_LOW_MEMORY_MODE: "1",
  };
  if (chromePath && !env.PUPPETEER_EXECUTABLE_PATH) {
    env.PUPPETEER_EXECUTABLE_PATH = chromePath;
  }
  await execFileAsync(hfBin, args, {
    cwd: hfProjectDir,
    env,
    maxBuffer: 16 * 1024 * 1024,
  });
}

export async function buildHyperframesOverlays(jobData, workDir) {
  const hfBin = resolveHyperframesBin();
  if (!fs.existsSync(hfBin)) {
    throw new Error(`Hyperframes CLI not found at ${hfBin}`);
  }

  WIDTH = Number(jobData.width || 1080);
  HEIGHT = Number(jobData.height || 1920);
  const hfProjectDir = path.join(workDir, "hf_project");
  const compDir = path.join(hfProjectDir, "compositions");
  const outDir = path.join(workDir, "public", "hf");
  const framesCacheDir = path.join(workDir, "hf_frames_cache");
  fs.mkdirSync(compDir, { recursive: true });
  fs.mkdirSync(outDir, { recursive: true });
  fs.mkdirSync(framesCacheDir, { recursive: true });

  const { availableFonts, brandRelPath } = prepareProjectAssets(hfProjectDir, jobData);
  const fontCss = buildFontFaceCss(availableFonts);
  const accentHex = jobData.accentHex || "#00E5FF";
  const pillHex = jobData.ctaPillHex || accentHex;
  const chromePath = findChromeExecutable();

  // Root placeholder index.html so Hyperframes recognizes project root cleanly
  const rootIndexHtml = generateHookComposition({
    hookText: jobData.hookText || jobData.title,
    category: jobData.subCategory,
    accentHex,
    fontCss,
  });
  fs.writeFileSync(path.join(hfProjectDir, "index.html"), rootIndexHtml, "utf-8");

  const overlayResults = {
    hookOverlay: null,
    timedCards: [],
    ctaEndcard: null,
  };

  // 1. Hook Banner (0 - 3.0s)
  if (jobData.enableHookOverlay !== false) {
    const hookWebm = path.join(outDir, "hook_overlay.webm");
    console.log("🎨 [Hyperframes] Rendering Hook Banner (3.0s transparent WebM)...");
    await renderHyperframesComposition({
      hfBin,
      hfProjectDir,
      compFile: "index.html",
      outputWebm: hookWebm,
      chromePath,
      framesCacheDir,
    });
    overlayResults.hookOverlay = {
      src: "hf/hook_overlay.webm",
      startSec: 0,
      durationSec: 3.0,
    };
  }

  // 2. Timed Motion Cards (key stat, metric popups, infographics)
  const cards = Array.isArray(jobData.hyperframesCards) ? jobData.hyperframesCards : [];
  for (let i = 0; i < cards.length; i++) {
    const card = cards[i];
    const compId = `card_${i}`;
    const relComp = `compositions/${compId}.html`;
    const html = generateCardComposition({
      compId,
      card,
      accentHex,
      fontCss,
    });
    fs.writeFileSync(path.join(hfProjectDir, relComp), html, "utf-8");
    const cardWebm = path.join(outDir, `${compId}.webm`);
    console.log(`🎨 [Hyperframes] Rendering Motion Card ${i + 1}/${cards.length} (${card.kind || "stat"} @ ${card.startSec}s)...`);
    await renderHyperframesComposition({
      hfBin,
      hfProjectDir,
      compFile: relComp,
      outputWebm: cardWebm,
      chromePath,
      framesCacheDir,
    });
    overlayResults.timedCards.push({
      src: `hf/${compId}.webm`,
      startSec: Number(card.startSec || 0),
      durationSec: Math.max(1.8, Math.min(4.0, Number(card.duration || 2.6))),
    });
  }

  // 3. CTA End-Card (3.0s)
  if (jobData.enableCtaEndcard !== false) {
    const ctaHtml = generateCtaComposition({
      ctaHeadline: jobData.ctaHeadline,
      ctaDescription: jobData.ctaDescription,
      brandRelPath,
      pillHex,
      accentHex,
      fontCss,
    });
    const relCta = "compositions/cta_endcard.html";
    fs.writeFileSync(path.join(hfProjectDir, relCta), ctaHtml, "utf-8");
    const ctaWebm = path.join(outDir, "cta_endcard.webm");
    console.log("🎨 [Hyperframes] Rendering CTA End-Card (3.0s WebM)...");
    await renderHyperframesComposition({
      hfBin,
      hfProjectDir,
      compFile: relCta,
      outputWebm: ctaWebm,
      chromePath,
      framesCacheDir,
    });
    overlayResults.ctaEndcard = {
      src: "hf/cta_endcard.webm",
      durationSec: 3.0,
    };
  }

  return overlayResults;
}
