import React from "react";
import {
  AbsoluteFill,
  OffthreadVideo,
  Sequence,
  staticFile,
  useVideoConfig,
} from "remotion";
import type { HyperframesOverlaysBundle } from "../types";

interface HyperframesLayerProps {
  hyperframes: HyperframesOverlaysBundle;
  audioDurationSec: number;
}

export const HyperframesLayer: React.FC<HyperframesLayerProps> = ({
  hyperframes,
  audioDurationSec,
}) => {
  const { fps } = useVideoConfig();
  const mainEndFrame = Math.max(1, Math.round(audioDurationSec * fps));

  return (
    <>
      {/* 1. Hyperframes Hook Banner (0 - 3.0s) */}
      {hyperframes.hookOverlay && (
        <Sequence
          from={Math.max(0, Math.round(hyperframes.hookOverlay.startSec * fps))}
          durationInFrames={Math.max(
            1,
            Math.round(hyperframes.hookOverlay.durationSec * fps)
          )}
        >
          <AbsoluteFill style={{ pointerEvents: "none" }}>
            <OffthreadVideo
              src={staticFile(hyperframes.hookOverlay.src)}
              transparent
              muted
              style={{ width: "100%", height: "100%" }}
            />
          </AbsoluteFill>
        </Sequence>
      )}

      {/* 2. Hyperframes Timed Motion Cards (key stats, comparisons, quiz cards) */}
      {hyperframes.timedCards.map((card, idx) => {
        const startFrame = Math.max(0, Math.round(card.startSec * fps));
        const durationFrames = Math.max(1, Math.round(card.durationSec * fps));
        if (startFrame >= mainEndFrame) {
          return null;
        }
        return (
          <Sequence
            key={`${card.src}_${idx}`}
            from={startFrame}
            durationInFrames={Math.min(durationFrames, mainEndFrame - startFrame)}
          >
            <AbsoluteFill style={{ pointerEvents: "none" }}>
              <OffthreadVideo
                src={staticFile(card.src)}
                transparent
                muted
                style={{ width: "100%", height: "100%" }}
              />
            </AbsoluteFill>
          </Sequence>
        );
      })}

      {/* 3. Hyperframes CTA End-Card (appended right after main Short audio) */}
      {hyperframes.ctaEndcard && (
        <Sequence
          from={mainEndFrame}
          durationInFrames={Math.max(
            1,
            Math.round(hyperframes.ctaEndcard.durationSec * fps)
          )}
        >
          <AbsoluteFill style={{ pointerEvents: "none" }}>
            <OffthreadVideo
              src={staticFile(hyperframes.ctaEndcard.src)}
              transparent
              muted
              style={{ width: "100%", height: "100%" }}
            />
          </AbsoluteFill>
        </Sequence>
      )}
    </>
  );
};
