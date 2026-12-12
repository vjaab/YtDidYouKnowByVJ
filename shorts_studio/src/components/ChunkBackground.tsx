import React from "react";
import {
  AbsoluteFill,
  Img,
  OffthreadVideo,
  Sequence,
  interpolate,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import type { ChunkItem, RetentionCue } from "../types";
import { MotionSceneBackground } from "./MotionSceneBackground";

interface ChunkBackgroundProps {
  chunks: ChunkItem[];
  audioDurationSec: number;
  accentHex: string;
  backgroundHex: string;
  snapZoomTimestamps: number[];
  retentionCues: RetentionCue[];
}

const ChunkSlide: React.FC<{
  chunk: ChunkItem;
  index: number;
  durationFrames: number;
  accentHex: string;
  backgroundHex: string;
}> = ({ chunk, index, durationFrames, accentHex, backgroundHex }) => {
  const frame = useCurrentFrame();
  const { width, height, fps } = useVideoConfig();

  const kenBurnsScale = interpolate(
    frame,
    [0, Math.max(1, durationFrames)],
    [1.0, 1.12 + (index % 3) * 0.03],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" }
  );

  const transitionFrames = Math.min(Math.round(0.32 * fps), Math.max(2, Math.floor(durationFrames / 2)));
  const transition = chunk.transition || "zoom";

  let opacity = 1;
  let tx = 0;
  let ty = 0;
  let extraScale = 1;
  let blurPx = 0;

  if (index > 0 && frame < transitionFrames) {
    const p = interpolate(frame, [0, transitionFrames], [0, 1], {
      extrapolateLeft: "clamp",
      extrapolateRight: "clamp",
    });
    const eased = 1 - Math.pow(1 - p, 3);
    opacity = interpolate(p, [0, 0.75], [0, 1], {
      extrapolateLeft: "clamp",
      extrapolateRight: "clamp",
    });

    if (transition === "slide_r") {
      tx = width * (1 - eased);
    } else if (transition === "slide_l") {
      tx = -width * (1 - eased);
    } else if (transition === "slide_t") {
      ty = -height * (1 - eased);
    } else if (transition === "morph") {
      extraScale = 1.18 - 0.18 * eased;
      blurPx = (1 - eased) * 10;
    } else {
      extraScale = 1.2 - 0.2 * eased;
    }
  }

  const mediaStyle: React.CSSProperties = {
    width: "100%",
    height: "100%",
    objectFit: "cover",
    transform: `translate3d(${tx}px, ${ty}px, 0) scale(${(kenBurnsScale * extraScale).toFixed(4)})`,
    filter: blurPx > 0.2 ? `blur(${blurPx.toFixed(1)}px) saturate(1.12) contrast(1.06)` : "saturate(1.12) contrast(1.06)",
  };

  const isMotion = chunk.mediaType === "motion" || !chunk.mediaSrc;
  const resolvedSrc = isMotion ? "" : staticFile(chunk.mediaSrc);

  return (
    <AbsoluteFill style={{ opacity, overflow: "hidden" }}>
      {isMotion ? (
        <AbsoluteFill
          style={{
            transform: `translate3d(${tx}px, ${ty}px, 0) scale(${extraScale.toFixed(4)})`,
            filter: blurPx > 0.2 ? `blur(${blurPx.toFixed(1)}px)` : undefined,
          }}
        >
          <MotionSceneBackground
            chunk={chunk}
            index={index}
            durationFrames={durationFrames}
            accentHex={accentHex}
            backgroundHex={backgroundHex}
          />
        </AbsoluteFill>
      ) : chunk.mediaType === "video" ? (
        <OffthreadVideo src={resolvedSrc} muted style={mediaStyle} />
      ) : (
        <Img src={resolvedSrc} style={mediaStyle} />
      )}
    </AbsoluteFill>
  );
};

export const ChunkBackground: React.FC<ChunkBackgroundProps> = ({
  chunks,
  audioDurationSec,
  accentHex,
  backgroundHex,
  snapZoomTimestamps,
  retentionCues,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const t = frame / fps;

  // Hook studio bokeh blur on 0 - 2.0s so Frame 0 hook card pops cleanly
  const hookBlur = t < 2.0 ? Math.max(0, ((2.0 - t) / 2.0) * 8) : 0;

  // 2.2s snap-zoom pattern interrupt pulse
  let snapZoom = 1.0;
  for (const sz of snapZoomTimestamps) {
    const delta = t - sz;
    if (delta >= 0 && delta < 0.28) {
      const p = delta / 0.28;
      snapZoom = 1.0 + 0.08 * (1 - Math.abs(p - 0.5) * 2);
      break;
    }
  }

  // Retention cues flash/zoom
  let flashOpacity = 0;
  let cueZoom = 1.0;
  for (const cue of retentionCues) {
    const delta = Math.abs(t - cue.timestamp);
    if (delta < 0.18) {
      if (cue.effect === "zoom_snap") {
        cueZoom = 1.12;
      } else if (cue.effect === "flash_accent" || cue.effect === "glitch_digital") {
        flashOpacity = Math.max(flashOpacity, (1 - delta / 0.18) * 0.28);
      }
    }
  }

  const totalMainFrames = Math.max(1, Math.round(audioDurationSec * fps));

  return (
    <AbsoluteFill style={{ backgroundColor: backgroundHex }}>
      <AbsoluteFill
        style={{
          transform: `scale(${(snapZoom * cueZoom).toFixed(4)})`,
          filter: hookBlur > 0.2 ? `blur(${hookBlur.toFixed(1)}px)` : undefined,
        }}
      >
        {chunks.map((chunk, idx) => {
          const startFrame =
            idx === 0 ? 0 : Math.max(0, Math.round(chunk.start * fps));
          const nextStart =
            idx + 1 < chunks.length ? chunks[idx + 1].start : audioDurationSec;
          const endFrame =
            idx === chunks.length - 1
              ? totalMainFrames
              : Math.min(
                  totalMainFrames,
                  Math.max(startFrame + 1, Math.round((nextStart + 0.25) * fps))
                );
          const durationFrames = Math.max(1, endFrame - startFrame);

          return (
            <Sequence
              key={chunk.chunkId || idx}
              from={startFrame}
              durationInFrames={durationFrames}
            >
              <ChunkSlide
                chunk={chunk}
                index={idx}
                durationFrames={durationFrames}
                accentHex={accentHex}
                backgroundHex={backgroundHex}
              />
            </Sequence>
          );
        })}
      </AbsoluteFill>

      {/* Top & bottom subtle gradient scrims for caption readability (keeps center visual bright & clear) */}
      <AbsoluteFill
        style={{
          background:
            "linear-gradient(180deg, rgba(6,8,14,0.48) 0%, rgba(6,8,14,0.04) 22%, rgba(6,8,14,0.04) 60%, rgba(6,8,14,0.68) 100%)",
          pointerEvents: "none",
        }}
      />

      {flashOpacity > 0.01 && (
        <AbsoluteFill
          style={{
            backgroundColor: accentHex,
            opacity: flashOpacity,
            mixBlendMode: "screen",
            pointerEvents: "none",
          }}
        />
      )}
    </AbsoluteFill>
  );
};
