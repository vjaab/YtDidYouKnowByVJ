import React from "react";
import {
  AbsoluteFill,
  Img,
  Loop,
  OffthreadVideo,
  Sequence,
  interpolate,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import type { ChunkItem, ScreenshotWindow, ShortsCompositionProps } from "../types";

interface AvatarPiPProps {
  avatar: ShortsCompositionProps["avatar"];
  screenshots: ScreenshotWindow[];
  accentHex: string;
  audioDurationSec: number;
  chunks?: ChunkItem[];
}

function getSpeakingEnergy(t: number, chunks?: ChunkItem[]): number {
  if (!chunks || chunks.length === 0) {
    // Fallback rhythmic voice cadence when word timings are absent
    return 0.45 + 0.35 * Math.abs(Math.sin(t * 7.5));
  }
  for (const ch of chunks) {
    if (t < ch.start - 0.1 || t > ch.end + 0.1) continue;
    if (ch.words && ch.words.length > 0) {
      for (const w of ch.words) {
        if (t >= w.start - 0.04 && t <= w.end + 0.04) {
          // Active spoken word -> strong harmonic energy
          return 0.65 + 0.35 * Math.abs(Math.sin(t * 18.0));
        }
      }
      return 0.12;
    }
    return 0.55 + 0.3 * Math.abs(Math.sin(t * 12.0));
  }
  return 0.08;
}

export const AvatarPiP: React.FC<AvatarPiPProps> = ({
  avatar,
  screenshots,
  accentHex,
  audioDurationSec,
  chunks,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  if (!avatar.src) {
    return null;
  }

  const baseStartSec = Math.max(0, avatar.startSec ?? 2.2);
  const visibleSec = Math.max(0.5, avatar.durationSec || 5.0);

  // Show avatar ONLY 3 times across the entire video: Start, Middle, and End
  const candidateStarts: number[] = [
    baseStartSec,
    Math.max(baseStartSec, (audioDurationSec - visibleSec) / 2),
    Math.max(baseStartSec, audioDurationSec - visibleSec),
  ];

  const windows: { startSec: number; endSec: number; startFrame: number; durationFrames: number }[] = [];
  for (const rawStart of candidateStarts) {
    if (rawStart >= audioDurationSec - 0.3) continue;
    // Prevent overlapping windows on very short clips
    if (windows.length > 0 && rawStart < windows[windows.length - 1].endSec + 0.5) {
      continue;
    }
    const winEnd = Math.min(audioDurationSec, rawStart + visibleSec);
    const sFrame = Math.round(rawStart * fps);
    const eFrame = Math.round(winEnd * fps);
    if (eFrame - sFrame > 0) {
      windows.push({
        startSec: rawStart,
        endSec: winEnd,
        startFrame: sFrame,
        durationFrames: eFrame - sFrame,
      });
    }
  }

  if (windows.length === 0) {
    return null;
  }

  const t = frame / fps;
  const activeWin = windows.find((w) => t >= w.startSec && t <= w.endSec);
  if (!activeWin) {
    return null;
  }

  // Smooth fade-in (0.35s) and fade-out (0.3s) for each 5s window
  const enterOpacity = interpolate(
    t,
    [activeWin.startSec, activeWin.startSec + 0.35],
    [0, 1],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" }
  );
  const exitOpacity = interpolate(
    t,
    [Math.max(activeWin.startSec + 0.35, activeWin.endSec - 0.3), activeWin.endSec],
    [1, 0],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" }
  );

  // Smoothly hide avatar during evidence screenshot windows
  let screenshotFade = 1.0;
  for (const s of screenshots) {
    if (t >= s.startSec && t <= s.endSec) {
      const fadeWin = 0.3;
      if (t < s.startSec + fadeWin) {
        screenshotFade = Math.max(0, (s.startSec + fadeWin - t) / fadeWin);
      } else if (t > s.endSec - fadeWin) {
        screenshotFade = Math.max(0, (t - (s.endSec - fadeWin)) / fadeWin);
      } else {
        screenshotFade = 0;
      }
      break;
    }
  }

  const finalOpacity = enterOpacity * exitOpacity * screenshotFade;
  const energy = getSpeakingEnergy(t, chunks);
  const breathe = 1 + 0.012 * Math.sin(t * 2.2) + 0.024 * energy;
  const tilt = 0.5 * Math.sin(t * 1.4 + 0.5);
  const ringExpand = 1 + 0.14 * energy;
  const ringOpacity = finalOpacity * (0.25 + 0.55 * energy);
  const glowSpread = Math.round(18 + 26 * energy);
  const resolvedSrc = staticFile(avatar.src);
  const eqBars = [0.55, 0.95, 0.72, 1.0, 0.6];

  return (
    <>
      {windows.map((w, wIdx) => (
        <Sequence key={wIdx} from={w.startFrame} durationInFrames={w.durationFrames}>
          <AbsoluteFill style={{ pointerEvents: "none" }}>
        {/* Outer audio-reactive voice pulse ring */}
        <div
          style={{
            position: "absolute",
            left: avatar.x,
            top: avatar.y,
            width: avatar.width,
            height: avatar.height,
            opacity: ringOpacity,
            transform: `scale(${ringExpand.toFixed(4)})`,
            borderRadius: "50%",
            border: `3px solid ${accentHex}`,
            boxShadow: `0 0 ${glowSpread}px ${accentHex}`,
          }}
        />

        {/* Main Avatar PiP container */}
        <div
          style={{
            position: "absolute",
            left: avatar.x,
            top: avatar.y,
            width: avatar.width,
            height: avatar.height,
            opacity: finalOpacity,
            transform: `scale(${breathe.toFixed(4)}) rotate(${tilt.toFixed(2)}deg)`,
            borderRadius: "50%",
            overflow: "hidden",
            border: `4px solid ${accentHex}`,
            boxShadow: `0 16px 40px rgba(0,0,0,0.65), 0 0 ${glowSpread}px ${accentHex}88`,
            backgroundColor: "#0B0E17",
          }}
        >
          {avatar.isVideo ? (
            <Loop durationInFrames={Math.max(30, Math.round(5.0 * fps))}>
              <OffthreadVideo
                src={resolvedSrc}
                muted
                style={{
                  width: "100%",
                  height: "100%",
                  objectFit: "cover",
                  objectPosition: "50% 0%",
                  transformOrigin: "center top",
                }}
              />
            </Loop>
          ) : (
            <Img
              src={resolvedSrc}
              style={{
                width: "100%",
                height: "100%",
                objectFit: "cover",
                objectPosition: "50% 0%",
                transformOrigin: "center top",
              }}
            />
          )}

          {/* Mini live audio-reactive equalizer badge */}
          <div
            style={{
              position: "absolute",
              bottom: 12,
              left: "50%",
              transform: "translateX(-50%)",
              display: "flex",
              alignItems: "flex-end",
              gap: 4,
              padding: "6px 12px",
              borderRadius: 999,
              background: "rgba(8, 12, 22, 0.78)",
              border: `1px solid ${accentHex}77`,
              height: 28,
            }}
          >
            {eqBars.map((mult, idx) => {
              const wave = 0.4 + 0.6 * Math.abs(Math.sin(t * 15 + idx * 1.3));
              const hPx = Math.max(4, Math.round(16 * energy * mult * wave));
              return (
                <div
                  key={idx}
                  style={{
                    width: 4,
                    height: hPx,
                    borderRadius: 99,
                    background: accentHex,
                  }}
                />
              );
            })}
          </div>
        </div>
      </AbsoluteFill>
    </Sequence>
      ))}
    </>
  );
};
