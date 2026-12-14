import React from "react";
import { AbsoluteFill, useCurrentFrame, useVideoConfig } from "remotion";

interface HudOverlaysProps {
  title: string;
  brandHandle: string;
  accentHex: string;
  audioDurationSec: number;
  enableLaserBar: boolean;
  enablePersistentHeader: boolean;
  narrativeFormat: string;
}

export const HudOverlays: React.FC<HudOverlaysProps> = ({
  title,
  brandHandle,
  accentHex,
  audioDurationSec,
  enableLaserBar,
  enablePersistentHeader,
  narrativeFormat,
}) => {
  const frame = useCurrentFrame();
  const { fps, width } = useVideoConfig();
  const t = frame / fps;

  if (t >= audioDurationSec) {
    return null;
  }

  const progress = Math.min(1, Math.max(0, t / Math.max(0.1, audioDurationSec)));
  const remaining = audioDurationSec - t;
  const barColor = remaining <= 10 ? "#FF2A3C" : accentHex;

  return (
    <AbsoluteFill style={{ pointerEvents: "none" }}>
      {/* Persistent Topic Header inside Shorts top safe zone */}
      {enablePersistentHeader && title && (
        <div
          style={{
            position: "absolute",
            top: 118,
            left: 64,
            right: 64,
            display: "flex",
            justifyContent: "center",
          }}
        >
          <div
            style={{
              padding: "12px 26px",
              borderRadius: 999,
              backgroundColor: "rgba(10, 12, 22, 0.78)",
              border: `1.5px solid ${accentHex}88`,
              boxShadow: "0 8px 24px rgba(0,0,0,0.45)",
              color: "#FFFFFF",
              fontSize: 28,
              fontWeight: 800,
              fontFamily: "'Noto Sans Tamil', Montserrat, Roboto, sans-serif",
              textAlign: "center",
              maxWidth: 920,
              whiteSpace: "nowrap",
              overflow: "hidden",
              textOverflow: "ellipsis",
            }}
          >
            {title}
          </div>
        </div>
      )}

      {/* Format-specific micro HUD */}
      {narrativeFormat === "SPEEDRUN" && (
        <div
          style={{
            position: "absolute",
            top: 196,
            right: 54,
            padding: "8px 18px",
            borderRadius: 12,
            backgroundColor: "rgba(255, 42, 60, 0.88)",
            color: "#FFFFFF",
            fontSize: 24,
            fontWeight: 900,
            fontFamily: "monospace",
          }}
        >
          {t.toFixed(1)}s
        </div>
      )}

      {/* Compliance & Brand Handle Watermark */}
      <div
        style={{
          position: "absolute",
          bottom: 146,
          left: 56,
          right: 56,
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          opacity: 0.72,
          color: "#E4EAFF",
          fontSize: 22,
          fontWeight: 700,
          fontFamily: "'Noto Sans Tamil', Roboto, sans-serif",
          textShadow: "0 2px 6px rgba(0,0,0,0.9)",
        }}
      >
        <span>{brandHandle || "@vjtechtips"}</span>
        <span>AI-assisted production</span>
      </div>

      {/* Glowing Laser Progress Bar above YouTube Shorts bottom UI */}
      {enableLaserBar && (
        <div
          style={{
            position: "absolute",
            left: 0,
            bottom: 124,
            width,
            height: 8,
            backgroundColor: "rgba(255, 255, 255, 0.16)",
          }}
        >
          <div
            style={{
              width: `${(progress * 100).toFixed(2)}%`,
              height: "100%",
              backgroundColor: barColor,
              boxShadow: `0 0 18px ${barColor}`,
            }}
          />
        </div>
      )}
    </AbsoluteFill>
  );
};
