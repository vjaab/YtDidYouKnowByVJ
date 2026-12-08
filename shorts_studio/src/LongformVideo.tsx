import React from "react";
import {
  AbsoluteFill,
  Audio,
  Sequence,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import type { ShortsCompositionProps } from "./types";
import { ChunkBackground } from "./components/ChunkBackground";
import { EvidenceOverlay } from "./components/EvidenceOverlay";
import { AvatarPiP } from "./components/AvatarPiP";
import { HyperframesLayer } from "./components/HyperframesLayer";

const LongformLowerThirdCaptions: React.FC<{
  chunks: ShortsCompositionProps["chunks"];
  accentHex: string;
}> = ({ chunks, accentHex }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const t = frame / fps;

  const activeChunk = chunks.find((c) => t >= c.start && t <= c.end);
  if (!activeChunk) return null;

  const words = activeChunk.words || [];
  let activeIdx = -1;
  for (let i = 0; i < words.length; i++) {
    if (t >= words[i].start && t <= words[i].end) {
      activeIdx = i;
      break;
    }
  }

  return (
    <div
      style={{
        position: "absolute",
        bottom: 64,
        left: 140,
        right: 360,
        display: "flex",
        justifyContent: "center",
        pointerEvents: "none",
      }}
    >
      <div
        style={{
          padding: "16px 32px",
          borderRadius: 18,
          background: "rgba(8, 12, 22, 0.84)",
          border: `1.5px solid ${accentHex}55`,
          boxShadow: "0 14px 40px rgba(0, 0, 0, 0.55)",
          fontFamily: "Montserrat, Roboto, sans-serif",
          fontSize: 34,
          fontWeight: 800,
          lineHeight: 1.32,
          color: "#FFFFFF",
          textAlign: "center",
          maxWidth: 1380,
        }}
      >
        {words.length > 0
          ? words.map((w, idx) => (
              <span
                key={idx}
                style={{
                  color: idx === activeIdx ? accentHex : "#FFFFFF",
                  textShadow:
                    idx === activeIdx ? `0 0 18px ${accentHex}88` : "none",
                  marginRight: 10,
                }}
              >
                {w.word}
              </span>
            ))
          : activeChunk.text}
      </div>
    </div>
  );
};

const LongformHud: React.FC<{
  title: string;
  brandHandle: string;
  accentHex: string;
  audioDurationSec: number;
  enableLaserBar: boolean;
}> = ({ title, brandHandle, accentHex, audioDurationSec, enableLaserBar }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const progress = Math.min(1, Math.max(0, frame / Math.max(1, audioDurationSec * fps)));

  return (
    <AbsoluteFill style={{ pointerEvents: "none" }}>
      {/* Top widescreen brand & topic bar */}
      <div
        style={{
          position: "absolute",
          top: 28,
          left: 48,
          right: 48,
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
        }}
      >
        <div
          style={{
            padding: "10px 22px",
            borderRadius: 999,
            background: "rgba(10, 14, 26, 0.82)",
            border: `1.5px solid ${accentHex}66`,
            color: "#FFFFFF",
            fontSize: 22,
            fontWeight: 800,
            fontFamily: "Montserrat, Roboto, sans-serif",
            maxWidth: 1180,
            whiteSpace: "nowrap",
            overflow: "hidden",
            textOverflow: "ellipsis",
          }}
        >
          <span style={{ color: accentHex, marginRight: 10 }}>●</span>
          {title}
        </div>
        <div
          style={{
            padding: "8px 18px",
            borderRadius: 999,
            background: "rgba(10, 14, 26, 0.78)",
            border: "1px solid rgba(255,255,255,0.16)",
            color: "#DCE7FF",
            fontSize: 20,
            fontWeight: 700,
            fontFamily: "Montserrat, Roboto, sans-serif",
          }}
        >
          {brandHandle || "@vjtechtips"}
        </div>
      </div>

      {/* Bottom 16:9 laser progress bar */}
      {enableLaserBar && (
        <div
          style={{
            position: "absolute",
            left: 0,
            right: 0,
            bottom: 0,
            height: 8,
            background: "rgba(255,255,255,0.12)",
          }}
        >
          <div
            style={{
              width: `${(progress * 100).toFixed(2)}%`,
              height: "100%",
              background: `linear-gradient(90deg, ${accentHex}, #FFFFFF)`,
              boxShadow: `0 0 18px ${accentHex}`,
            }}
          />
        </div>
      )}
    </AbsoluteFill>
  );
};

export const LongformVideo: React.FC<ShortsCompositionProps> = (props) => {
  const { fps } = useVideoConfig();
  const mainEndFrame = Math.max(1, Math.round(props.audioDurationSec * fps));

  return (
    <AbsoluteFill style={{ backgroundColor: props.backgroundHex || "#0B0D14" }}>
      {/* Mastered narration + BGM + SFX audio */}
      {props.masteredAudioSrc && (
        <Sequence from={0} durationInFrames={mainEndFrame}>
          <Audio src={staticFile(props.masteredAudioSrc)} />
        </Sequence>
      )}

      {/* Optional Pop SFX at start of CTA End-Card */}
      {props.hyperframes.ctaEndcard && props.ctaPopSfxSrc && (
        <Sequence
          from={mainEndFrame}
          durationInFrames={Math.max(
            1,
            Math.round(props.hyperframes.ctaEndcard.durationSec * fps)
          )}
        >
          <Audio src={staticFile(props.ctaPopSfxSrc)} volume={0.5} />
        </Sequence>
      )}

      {/* Widescreen 16:9 Motion Graphics / B-Roll Chunks */}
      <Sequence from={0} durationInFrames={mainEndFrame}>
        <ChunkBackground
          chunks={props.chunks}
          audioDurationSec={props.audioDurationSec}
          accentHex={props.accentHex}
          backgroundHex={props.backgroundHex}
          snapZoomTimestamps={props.snapZoomTimestamps}
          retentionCues={props.retentionCues}
        />
      </Sequence>

      {/* Evidence / Article Screenshots */}
      <Sequence from={0} durationInFrames={mainEndFrame}>
        <EvidenceOverlay
          screenshots={props.screenshots}
          accentHex={props.accentHex}
        />
      </Sequence>

      {/* Presenter Avatar PiP (bottom-right, audio-reactive speaking ring) */}
      <AvatarPiP
        avatar={props.avatar}
        screenshots={props.screenshots}
        accentHex={props.accentHex}
        audioDurationSec={props.audioDurationSec}
        chunks={props.chunks}
      />

      {/* Widescreen HUD & Laser Progress Bar */}
      <LongformHud
        title={props.title}
        brandHandle={props.brandHandle}
        accentHex={props.accentHex}
        audioDurationSec={props.audioDurationSec}
        enableLaserBar={props.enableLaserBar}
      />

      {/* Lower-Third Word-Synced Captions */}
      <Sequence from={0} durationInFrames={mainEndFrame}>
        <LongformLowerThirdCaptions
          chunks={props.chunks}
          accentHex={props.accentHex}
        />
      </Sequence>

      {/* Hyperframes Transparent HTML/GSAP Overlays & CTA End-Card */}
      <HyperframesLayer
        hyperframes={props.hyperframes}
        audioDurationSec={props.audioDurationSec}
      />
    </AbsoluteFill>
  );
};
