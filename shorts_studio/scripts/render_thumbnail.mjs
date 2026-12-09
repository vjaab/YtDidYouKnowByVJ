#!/usr/bin/env node
/**
 * render_thumbnail.mjs
 *
 * Renders high-CTR 16:9 and 9:16 thumbnails via Remotion `renderStill()`.
 * Bundles once per job and renders all requested variants in a single pass.
 */

import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { bundle } from "@remotion/bundler";
import { renderStill, selectComposition } from "@remotion/renderer";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const STUDIO_ROOT = path.resolve(__dirname, "..");

function parseArgs(argv) {
  const args = {};
  for (let i = 2; i < argv.length; i++) {
    if (argv[i] === "--job" && argv[i + 1]) {
      args.job = argv[++i];
    }
  }
  return args;
}

function findChromeExecutable() {
  const envCandidates = [
    process.env.REMOTION_BROWSER_EXECUTABLE,
    process.env.PUPPETEER_EXECUTABLE_PATH,
    process.env.CHROME_PATH,
  ];
  for (const c of envCandidates) {
    if (c && fs.existsSync(c)) return c;
  }
  const sysCandidates = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
  ];
  for (const c of sysCandidates) {
    if (fs.existsSync(c)) return c;
  }
  return undefined;
}

function stageAsset(absSrc, publicDir, targetName) {
  if (!absSrc || !fs.existsSync(absSrc)) return null;
  const ext = path.extname(absSrc) || ".png";
  const rel = `thumb_assets/${targetName}${ext}`;
  const dst = path.join(publicDir, rel);
  fs.mkdirSync(path.dirname(dst), { recursive: true });
  fs.copyFileSync(absSrc, dst);
  return rel;
}

async function main() {
  const args = parseArgs(process.argv);
  if (!args.job || !fs.existsSync(args.job)) {
    throw new Error(`Missing or invalid --job JSON: ${args.job}`);
  }

  const jobData = JSON.parse(fs.readFileSync(args.job, "utf8"));
  const workDir = fs.mkdtempSync(path.join(os.tmpdir(), "remotion_thumb_"));
  const publicDir = path.join(workDir, "public");
  fs.mkdirSync(publicDir, { recursive: true });

  try {
    const bgSrc = stageAsset(jobData.bgImageAbsPath, publicDir, "bg");
    const avatarSrc = stageAsset(jobData.avatarAbsPath, publicDir, "avatar");
    const evidenceSrc = stageAsset(jobData.evidenceAbsPath, publicDir, "evidence");

    const entryPoint = path.join(STUDIO_ROOT, "src", "index.ts");
    const bundleLocation = await bundle({
      entryPoint,
      publicDir,
      onProgress: () => {},
    });

    const browserExecutable = findChromeExecutable();
    const variants = jobData.variants || [];

    for (const v of variants) {
      const compositionId = v.width === 1080 && v.height === 1920 ? "Thumbnail9x16" : "Thumbnail16x9";
      const inputProps = {
        width: v.width || 1280,
        height: v.height || 720,
        hookText: v.hookText || "AI UPDATE",
        eyebrowText: v.eyebrowText || "TECH BREAKTHROUGH",
        archetype: v.archetype || "creator_evidence",
        variantStyle: v.variantStyle || "authority",
        accentHex: v.accentHex || "#00E5FF",
        secondaryHex: v.secondaryHex || "#A855F7",
        heroStat: v.heroStat || "10X",
        leftLabel: v.leftLabel || "OLD WAY",
        rightLabel: v.rightLabel || "NEW AI",
        codeSnippet: v.codeSnippet || undefined,
        bgImageSrc: bgSrc,
        avatarSrc: avatarSrc,
        evidenceSrc: evidenceSrc,
      };

      const composition = await selectComposition({
        serveUrl: bundleLocation,
        id: compositionId,
        inputProps,
        browserExecutable,
      });

      fs.mkdirSync(path.dirname(v.outputPath), { recursive: true });
      await renderStill({
        composition,
        serveUrl: bundleLocation,
        output: v.outputPath,
        inputProps,
        imageFormat: "jpeg",
        jpegQuality: 95,
        browserExecutable,
      });
      console.log(`✅ [Remotion Still] Rendered ${v.variantId || compositionId}: ${v.outputPath}`);
    }
  } finally {
    try {
      fs.rmSync(workDir, { recursive: true, force: true });
    } catch {
      // ignore cleanup error
    }
  }
}

main().catch((err) => {
  console.error(`❌ [Remotion Still] Failed: ${err?.stack || err}`);
  process.exit(1);
});
