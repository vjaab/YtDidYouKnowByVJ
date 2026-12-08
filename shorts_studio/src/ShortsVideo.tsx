import React from "react";
import { AbsoluteFill, Audio, Sequence, staticFile, useVideoConfig } from "remotion";
import type { ShortsCompositionProps } from "./types";
import { ChunkBackground } from "./components/ChunkBackground";
import { EvidenceOverlay } from "./components/EvidenceOverlay";
import { AvatarPiP } from "./components/AvatarPiP";
import { KineticCaptions } from "./components/KineticCaptions";
import { HudOverlays } from "./components/HudOverlays";
import { HyperframesLayer } from "./components/HyperframesLayer";

export const ShortsVideo: React.FC<ShortsCompositionProps> = (props) => {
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

      {/* Remotion Base B-Roll Chunks + Ken Burns + Snap-Zooms */}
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

      {/* Avatar PiP (delayed to 2.2s to preserve Frame 0, audio-reactive speaking ring) */}
      <AvatarPiP
        avatar={props.avatar}
        screenshots={props.screenshots}
        accentHex={props.accentHex}
        audioDurationSec={props.audioDurationSec}
        chunks={props.chunks}
      />

      {/* Persistent Topic Header, Watermark, Laser Progress Bar */}
      <HudOverlays
        title={props.title}
        brandHandle={props.brandHandle}
        accentHex={props.accentHex}
        audioDurationSec={props.audioDurationSec}
        enableLaserBar={props.enableLaserBar}
        enablePersistentHeader={props.enablePersistentHeader}
        narrativeFormat={props.narrativeFormat}
      />

      {/* Word-Synced Kinetic Captions */}
      <KineticCaptions
        chunks={props.chunks}
        audioDurationSec={props.audioDurationSec}
        accentHex={props.accentHex}
        captionStyle={props.captionStyle}
        enableHookOverlay={props.enableHookOverlay}
      />

      {/* Hyperframes Transparent HTML/GSAP Overlays & CTA End-Card */}
      <HyperframesLayer
        hyperframes={props.hyperframes}
        audioDurationSec={props.audioDurationSec}
      />
    </AbsoluteFill>
  );
};
