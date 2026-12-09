#!/usr/bin/env node
/**
 * render_shorts.mjs
 *
 * Orchestrates the Hybrid Hyperframes + Remotion Shorts render:
 *   1. Stages all job media into `<workDir>/public/`
 *   2. Runs Hyperframes to render HTML/CSS/GSAP overlays as transparent VP9 WebM
 *   3. Bundles & renders the Remotion 9:16 composition (`ShortsVideo`) to MP4
 */

import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { bundle } from "@remotion/bundler";
import { renderMedia, selectComposition } from "@remotion/renderer";
import { buildHyperframesOverlays } from "./build_hyperframes_overlays.mjs";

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

function stageFileIntoPublic(absSrc, publicDir, relTarget) {
  if (!absSrc || !fs.existsSync(absSrc)) return null;
  const dst = path.join(publicDir, relTarget);
  fs.mkdirSync(path.dirname(dst), { recursive: true });
  fs.copyFileSync(absSrc, dst);
  return relTarget.replace(/\\/g, "/");
}

function stageJobAssets(jobData, publicDir) {
  // Stage mastered audio
  const audioExt = path.extname(jobData.masteredAudioAbsPath || "") || ".wav";
  const masteredAudioSrc = stageFileIntoPublic(
    jobData.masteredAudioAbsPath,
    publicDir,
    `audio/mastered${audioExt}`
  );
  if (!masteredAudioSrc) {
    throw new Error(`Mastered audio missing: ${jobData.masteredAudioAbsPath}`);
  }

  // Stage optional pop SFX
  let ctaPopSfxSrc = null;
  if (jobData.ctaPopSfxAbsPath) {
    const sfxExt = path.extname(jobData.ctaPopSfxAbsPath) || ".wav";
    ctaPopSfxSrc = stageFileIntoPublic(
      jobData.ctaPopSfxAbsPath,
      publicDir,
      `audio/cta_pop${sfxExt}`
    );
  }

  // Stage chunk media (deduplicated by absolute path; motion chunks require no file)
  const stagedMediaCache = new Map();
  const stagedChunks = [];
  for (let i = 0; i < (jobData.chunks || []).length; i++) {
    const ch = jobData.chunks[i];
    const isMotion = ch.mediaType === "motion" || !ch.mediaAbsPath;

    if (isMotion) {
      stagedChunks.push({
        chunkId: ch.chunkId ?? i + 1,
        text: ch.text || "",
        start: Number(ch.start || 0),
        end: Number(ch.end || 0),
        duration: Number(ch.duration || 0),
        mediaSrc: "",
        mediaType: "motion",
        motionTemplate: ch.motionTemplate || undefined,
        highlightMetric: ch.highlightMetric || undefined,
        eyebrow: ch.eyebrow || undefined,
        transition: ch.transition || "zoom",
        words: Array.isArray(ch.words) ? ch.words : [],
      });
      continue;
    }

    const absPath = ch.mediaAbsPath;
    if (!absPath || !fs.existsSync(absPath)) continue;

    let relPath = stagedMediaCache.get(absPath);
    if (!relPath) {
      const ext = path.extname(absPath) || (ch.mediaType === "video" ? ".mp4" : ".jpg");
      relPath = stageFileIntoPublic(absPath, publicDir, `chunks/media_${stagedMediaCache.size}${ext}`);
      stagedMediaCache.set(absPath, relPath);
    }

    stagedChunks.push({
      chunkId: ch.chunkId ?? i + 1,
      text: ch.text || "",
      start: Number(ch.start || 0),
      end: Number(ch.end || 0),
      duration: Number(ch.duration || 0),
      mediaSrc: relPath,
      mediaType: ch.mediaType === "video" ? "video" : "image",
      transition: ch.transition || "zoom",
      words: Array.isArray(ch.words) ? ch.words : [],
    });
  }

  if (stagedChunks.length === 0) {
    throw new Error("No valid chunk visual assets available for Remotion render");
  }

  // Stage evidence screenshots
  const stagedScreenshots = [];
  for (let i = 0; i < (jobData.screenshots || []).length; i++) {
    const sc = jobData.screenshots[i];
    if (!sc.absPath || !fs.existsSync(sc.absPath)) continue;
    const ext = path.extname(sc.absPath) || ".png";
    const relPath = stageFileIntoPublic(sc.absPath, publicDir, `screenshots/ss_${i}${ext}`);
    if (relPath) {
      stagedScreenshots.push({
        src: relPath,
        startSec: Number(sc.startSec || 4.0),
        endSec: Number(sc.endSec || 10.0),
        isGithubReadme: Boolean(sc.isGithubReadme),
      });
    }
  }

  // Stage avatar
  const avatarIn = jobData.avatar || {};
  let avatarSrc = null;
  let avatarIsVideo = false;
  if (avatarIn.absPath && fs.existsSync(avatarIn.absPath)) {
    const ext = (path.extname(avatarIn.absPath) || ".mp4").toLowerCase();
    avatarIsVideo = ext === ".mp4" || ext === ".mov" || ext === ".webm";
    avatarSrc = stageFileIntoPublic(avatarIn.absPath, publicDir, `avatar/presenter${ext}`);
  }

  return {
    masteredAudioSrc,
    ctaPopSfxSrc,
    chunks: stagedChunks,
    screenshots: stagedScreenshots,
    avatar: {
      src: avatarSrc,
      isVideo: avatarIsVideo,
      startSec: Number(avatarIn.startSec ?? 2.2),
      durationSec: Number(avatarIn.durationSec ?? 5.0),
      intervalSec: Number(avatarIn.intervalSec ?? 10.0),
      layoutType: avatarIn.layoutType || "asymmetric",
      x: Number(avatarIn.x ?? 40),
      y: Number(avatarIn.y ?? 1240),
      width: Number(avatarIn.width ?? 280),
      height: Number(avatarIn.height ?? 280),
      circular: avatarIn.circular !== false,
    },
  };
}

async function main() {
  const { job } = parseArgs(process.argv);
  if (!job || !fs.existsSync(job)) {
    console.error("Usage: node scripts/render_shorts.mjs --job <path-to-job.json>");
    process.exit(1);
  }

  const jobData = JSON.parse(fs.readFileSync(job, "utf-8"));
  const workDir = path.dirname(path.resolve(job));
  const publicDir = path.join(workDir, "public");
  fs.mkdirSync(publicDir, { recursive: true });

  console.log("📦 [Hybrid Shorts] Staging media assets...");
  const staged = stageJobAssets(jobData, publicDir);

  console.log("✨ [Stage 1/2] Rendering Hyperframes HTML/CSS/GSAP overlays...");
  const hyperframes = await buildHyperframesOverlays(jobData, workDir);

  const inputProps = {
    title: jobData.title || "AI Tech Update",
    subCategory: jobData.subCategory || "AI & Tech Tools",
    brandHandle: jobData.brandHandle || "@vjtechtips",
    accentHex: jobData.accentHex || "#00E5FF",
    backgroundHex: jobData.backgroundHex || "#0F111A",
    audioDurationSec: Number(jobData.audioDurationSec || 15),
    masteredAudioSrc: staged.masteredAudioSrc,
    ctaPopSfxSrc: staged.ctaPopSfxSrc,
    fps: Number(jobData.fps || 30),
    width: Number(jobData.width || 1080),
    height: Number(jobData.height || 1920),
    chunks: staged.chunks,
    screenshots: staged.screenshots,
    avatar: staged.avatar,
    captionStyle: jobData.captionStyle || "neon_glow",
    enableHookOverlay: jobData.enableHookOverlay !== false,
    enableLaserBar: jobData.enableLaserBar !== false,
    enablePersistentHeader: jobData.enablePersistentHeader !== false,
    narrativeFormat: jobData.narrativeFormat || "",
    snapZoomTimestamps: Array.isArray(jobData.snapZoomTimestamps)
      ? jobData.snapZoomTimestamps
      : [],
    retentionCues: Array.isArray(jobData.retentionCues) ? jobData.retentionCues : [],
    hyperframes,
  };

  console.log("🎬 [Stage 2/2] Bundling & rendering Remotion composition...");
  const bundleLocation = await bundle({
    entryPoint: path.join(STUDIO_ROOT, "src", "index.ts"),
    publicDir,
  });

  const browserExecutable = findChromeExecutable();
  const isCi = process.env.CI === "true" || process.env.GITHUB_ACTIONS === "true";
  const detectedCpus = Math.max(2, os.cpus()?.length || 2);
  const concurrency = Number(
    process.env.REMOTION_CONCURRENCY || (isCi ? Math.min(4, detectedCpus) : Math.min(4, detectedCpus))
  );

  const isLandscape = Number(jobData.width || 1080) > Number(jobData.height || 1920);
  const compositionId = jobData.compositionId || (isLandscape ? "LongformVideo" : "ShortsVideo");

  const composition = await selectComposition({
    serveUrl: bundleLocation,
    id: compositionId,
    inputProps,
    browserExecutable,
    chromiumOptions: {
      gl: isCi ? "swiftshader" : undefined,
    },
  });

  const outputLocation = path.resolve(jobData.outputPath);
  fs.mkdirSync(path.dirname(outputLocation), { recursive: true });

  let lastPrintedPct = -1;
  await renderMedia({
    composition,
    serveUrl: bundleLocation,
    codec: "h264",
    audioCodec: "aac",
    pixelFormat: "yuv420p",
    imageFormat: "jpeg",
    jpegQuality: 88,
    x264Preset: "veryfast",
    outputLocation,
    inputProps,
    concurrency,
    browserExecutable,
    chromiumOptions: {
      gl: isCi ? "swiftshader" : undefined,
    },
    onProgress: ({ progress }) => {
      const pct = Math.floor((progress * 100) / 10) * 10;
      if (pct !== lastPrintedPct) {
        lastPrintedPct = pct;
        console.log(`🎞️ [Remotion] Render progress: ${pct}%`);
      }
    },
  });

  if (!fs.existsSync(outputLocation) || fs.statSync(outputLocation).size === 0) {
    throw new Error(`Remotion produced missing/empty file at ${outputLocation}`);
  }

  console.log(`✅ [Hybrid Shorts] Rendered MP4: ${outputLocation}`);
}

main().catch((err) => {
  console.error("❌ [Hybrid Shorts] Render failed:", err);
  process.exit(1);
});
