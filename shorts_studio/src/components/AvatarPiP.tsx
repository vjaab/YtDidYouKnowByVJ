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
import type { ScreenshotWindow, ShortsCompositionProps } from "../types";

interface AvatarPiPProps {
  avatar: ShortsCompositionProps["avatar"];
  screenshots: ScreenshotWindow[];
  accentHex: string;
  audioDurationSec: number;
}

export const AvatarPiP: React.FC<AvatarPiPProps> = ({
  avatar,
  screenshots,
  accentHex,
  audioDurationSec,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  if (!avatar.src) {
    return null;
  }

  const startSec = Math.max(2.2, avatar.startSec || 2.2);
  const maxVisibleSec = Math.max(0.5, avatar.durationSec || 5.0);
  const endSec = Math.min(audioDurationSec, startSec + maxVisibleSec);
  const startFrame = Math.round(startSec * fps);
  const endFrame = Math.round(endSec * fps);
  const durationFrames = endFrame - startFrame;
  if (durationFrames <= 0) {
    return null;
  }

  const t = frame / fps;
  // Fade in over 0.4s after startSec, fade out over 0.3s before endSec
  const enterOpacity = interpolate(
    t,
    [startSec, startSec + 0.4],
    [0, 1],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" }
  );
  const exitOpacity = interpolate(
    t,
    [Math.max(startSec + 0.4, endSec - 0.3), endSec],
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
  const breathe = 1 + 0.012 * Math.sin(t * 2.2);
  const tilt = 0.5 * Math.sin(t * 1.4 + 0.5);
  const resolvedSrc = staticFile(avatar.src);

  return (
    <Sequence from={startFrame} durationInFrames={durationFrames}>
      <AbsoluteFill style={{ pointerEvents: "none" }}>
        <div
          style={{
            position: "absolute",
            left: avatar.x,
            top: avatar.y,
            width: avatar.width,
            height: avatar.height,
            opacity: finalOpacity,
            transform: `scale(${breathe.toFixed(4)}) rotate(${tilt.toFixed(2)}deg)`,
            borderRadius: avatar.circular ? "50%" : 28,
            overflow: "hidden",
            border: `4px solid ${accentHex}`,
            boxShadow: `0 16px 40px rgba(0,0,0,0.65), 0 0 24px ${accentHex}66`,
            backgroundColor: "#0B0E17",
          }}
        >
          {avatar.isVideo ? (
            <OffthreadVideo
              src={resolvedSrc}
              muted
              style={{
                width: "100%",
                height: "100%",
                objectFit: "cover",
                objectPosition: "center 15%",
              }}
            />
          ) : (
            <Img
              src={resolvedSrc}
              style={{
                width: "100%",
                height: "100%",
                objectFit: "cover",
                objectPosition: "center 15%",
              }}
            />
          )}
        </div>
      </AbsoluteFill>
    </Sequence>
  );
};
