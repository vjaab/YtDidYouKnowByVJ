import React from "react";
import { AbsoluteFill, useCurrentFrame, useVideoConfig } from "remotion";
import type { ChunkItem, ShortsCompositionProps } from "../types";

interface KineticCaptionsProps {
  chunks: ChunkItem[];
  audioDurationSec: number;
  accentHex: string;
  captionStyle: ShortsCompositionProps["captionStyle"];
  enableHookOverlay: boolean;
}

export const KineticCaptions: React.FC<KineticCaptionsProps> = ({
  chunks,
  audioDurationSec,
  accentHex,
  captionStyle,
  enableHookOverlay,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const t = frame / fps;

  // Timing collision rule: hide captions while 0 - 3.0s Hyperframes hook overlay is visible
  if (enableHookOverlay && t < 3.0) {
    return null;
  }
  if (t >= audioDurationSec) {
    return null;
  }

  let activeChunk: ChunkItem | null = null;
  for (let i = 0; i < chunks.length; i++) {
    const c = chunks[i];
    const nextStart = i + 1 < chunks.length ? chunks[i + 1].start : audioDurationSec;
    if (c.start - 0.08 <= t && t < nextStart) {
      activeChunk = c;
      break;
    }
  }

  if (!activeChunk || !activeChunk.words || activeChunk.words.length === 0) {
    return null;
  }

  // Show small kinetic bursts of up to 4 words around the active word
  const words = activeChunk.words;
  let activeIdx = words.findIndex((w) => t >= w.start - 0.05 && t <= w.end + 0.05);
  if (activeIdx === -1) {
    activeIdx = words.findIndex((w) => t < w.start);
    if (activeIdx === -1) activeIdx = words.length - 1;
  }

  const groupSize = 4;
  const groupIdx = Math.floor(Math.max(0, activeIdx) / groupSize);
  const visibleWords = words.slice(groupIdx * groupSize, (groupIdx + 1) * groupSize);

  const containerBg =
    captionStyle === "minimal"
      ? "rgba(8, 10, 18, 0.72)"
      : captionStyle === "comic"
      ? "rgba(18, 18, 28, 0.92)"
      : "rgba(10, 12, 22, 0.84)";

  const borderStyle =
    captionStyle === "comic"
      ? `3px solid ${accentHex}`
      : captionStyle === "neon_glow"
      ? `2px solid ${accentHex}aa`
      : "1.5px solid rgba(255,255,255,0.16)";

  return (
    <AbsoluteFill
      style={{
        justifyContent: "flex-end",
        alignItems: "center",
        paddingBottom: 260,
        paddingLeft: 56,
        paddingRight: 56,
        pointerEvents: "none",
      }}
    >
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          justifyContent: "center",
          alignItems: "center",
          gap: "12px 16px",
          padding: "20px 32px",
          borderRadius: 24,
          backgroundColor: containerBg,
          border: borderStyle,
          boxShadow:
            captionStyle === "neon_glow"
              ? `0 16px 42px rgba(0,0,0,0.65), 0 0 28px ${accentHex}44`
              : "0 16px 42px rgba(0,0,0,0.65)",
          maxWidth: 968,
        }}
      >
        {visibleWords.map((w, idx) => {
          const isCurrent = t >= w.start - 0.05 && t <= w.end + 0.05;
          const isSpoken = t > w.end + 0.05;
          const bounceLift = isCurrent && captionStyle === "bounce" ? -6 : 0;

          return (
            <span
              key={`${w.word}_${idx}`}
              style={{
                fontFamily: "'Noto Sans Tamil', Montserrat, Roboto, sans-serif",
                fontWeight: 900,
                fontSize: isCurrent ? 58 : 52,
                lineHeight: 1.15,
                textTransform: "uppercase",
                letterSpacing: 0.6,
                color: isCurrent ? accentHex : isSpoken ? "#FFFFFF" : "#C9D1E6",
                backgroundColor: isCurrent ? `${accentHex}22` : "transparent",
                padding: isCurrent ? "4px 12px" : "4px 4px",
                borderRadius: 12,
                transform: `translateY(${bounceLift}px)`,
                textShadow: isCurrent
                  ? `0 4px 18px ${accentHex}99, 0 3px 10px rgba(0,0,0,0.9)`
                  : "0 3px 10px rgba(0,0,0,0.85)",
              }}
            >
              {w.word}
            </span>
          );
        })}
      </div>
    </AbsoluteFill>
  );
};
