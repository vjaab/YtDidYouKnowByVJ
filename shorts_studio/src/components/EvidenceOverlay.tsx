import React from "react";
import {
  AbsoluteFill,
  Img,
  Sequence,
  interpolate,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import type { ScreenshotWindow } from "../types";

interface EvidenceOverlayProps {
  screenshots: ScreenshotWindow[];
  accentHex: string;
}

const EvidenceCard: React.FC<{
  item: ScreenshotWindow;
  durationFrames: number;
  accentHex: string;
}> = ({ item, durationFrames, accentHex }) => {
  const frame = useCurrentFrame();
  const { fps, width, height } = useVideoConfig();
  const isLandscape = width > height;

  const fadeFrames = Math.min(8, Math.floor(durationFrames / 4));
  const opacity = interpolate(
    frame,
    [0, fadeFrames, Math.max(fadeFrames + 1, durationFrames - fadeFrames), durationFrames],
    [0, 1, 1, 0],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" }
  );

  const slideY = interpolate(frame, [0, Math.round(0.3 * fps)], [28, 0], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  const panY = interpolate(frame, [0, Math.max(1, durationFrames)], [0, -28], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  return (
    <AbsoluteFill
      style={{
        justifyContent: "center",
        alignItems: "center",
        opacity,
        pointerEvents: "none",
      }}
    >
      <div
        style={{
          width: isLandscape ? 1560 : 960,
          height: isLandscape ? 790 : 1080,
          marginTop: isLandscape ? -40 : -90,
          transform: `translateY(${slideY.toFixed(1)}px)`,
          borderRadius: 24,
          overflow: "hidden",
          backgroundColor: "#0C101B",
          border: `3px solid ${accentHex}`,
          boxShadow: `0 24px 64px rgba(0, 0, 0, 0.78), 0 0 30px ${accentHex}44`,
          display: "flex",
          flexDirection: "column",
        }}
      >
        <div
          style={{
            height: 46,
            padding: "0 20px",
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            background: "rgba(18, 22, 36, 0.96)",
            borderBottom: "1px solid rgba(255,255,255,0.1)",
          }}
        >
          <div style={{ display: "flex", gap: 8 }}>
            <span style={{ width: 12, height: 12, borderRadius: 6, background: "#FF5F56" }} />
            <span style={{ width: 12, height: 12, borderRadius: 6, background: "#FFBD2E" }} />
            <span style={{ width: 12, height: 12, borderRadius: 6, background: "#27C93F" }} />
          </div>
          <span
            style={{
              color: accentHex,
              fontSize: 18,
              fontWeight: 800,
              letterSpacing: 1.5,
              fontFamily: "Montserrat, Roboto, sans-serif",
            }}
          >
            {item.isGithubReadme ? "GITHUB SOURCE EVIDENCE" : "VERIFIED SOURCE"}
          </span>
        </div>
        <div style={{ flex: 1, overflow: "hidden", position: "relative" }}>
          <Img
            src={staticFile(item.src)}
            style={{
              width: "100%",
              height: "108%",
              objectFit: "cover",
              objectPosition: "top center",
              transform: `translateY(${panY.toFixed(1)}px)`,
            }}
          />
        </div>
      </div>
    </AbsoluteFill>
  );
};

export const EvidenceOverlay: React.FC<EvidenceOverlayProps> = ({
  screenshots,
  accentHex,
}) => {
  const { fps } = useVideoConfig();

  return (
    <>
      {screenshots.map((item, idx) => {
        const startFrame = Math.max(0, Math.round(item.startSec * fps));
        const durationFrames = Math.max(
          1,
          Math.round((item.endSec - item.startSec) * fps)
        );
        return (
          <Sequence
            key={`${item.src}_${idx}`}
            from={startFrame}
            durationInFrames={durationFrames}
          >
            <EvidenceCard
              item={item}
              durationFrames={durationFrames}
              accentHex={accentHex}
            />
          </Sequence>
        );
      })}
    </>
  );
};
