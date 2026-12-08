import React from "react";
import { Composition } from "remotion";
import { ShortsVideo } from "./ShortsVideo";
import { LongformVideo } from "./LongformVideo";
import type { ShortsCompositionProps } from "./types";

const defaultProps: ShortsCompositionProps = {
  title: "AI Tech Update",
  subCategory: "AI & Tech Tools",
  brandHandle: "@vjtechtips",
  accentHex: "#00E5FF",
  backgroundHex: "#0F111A",
  audioDurationSec: 5,
  masteredAudioSrc: "",
  ctaPopSfxSrc: null,
  fps: 30,
  width: 1080,
  height: 1920,
  chunks: [],
  screenshots: [],
  avatar: {
    src: null,
    isVideo: false,
    startSec: 2.2,
    durationSec: 5.0,
    layoutType: "asymmetric",
    x: 40,
    y: 1200,
    width: 300,
    height: 300,
    circular: true,
  },
  captionStyle: "neon_glow",
  enableHookOverlay: true,
  enableLaserBar: true,
  enablePersistentHeader: true,
  narrativeFormat: "",
  snapZoomTimestamps: [],
  retentionCues: [],
  hyperframes: {
    hookOverlay: null,
    timedCards: [],
    ctaEndcard: null,
  },
};

export const RemotionRoot: React.FC = () => {
  return (
    <>
      <Composition
        id="ShortsVideo"
        component={ShortsVideo}
        durationInFrames={150}
        fps={30}
        width={1080}
        height={1920}
        defaultProps={defaultProps}
        calculateMetadata={({ props }) => {
          const p = props;
          const fps = p.fps || 30;
          const ctaSec = p.hyperframes?.ctaEndcard?.durationSec || 0;
          const totalSec = Math.max(1, (p.audioDurationSec || 5) + ctaSec);
          return {
            durationInFrames: Math.max(1, Math.round(totalSec * fps)),
            fps,
            width: p.width || 1080,
            height: p.height || 1920,
          };
        }}
      />
      <Composition
        id="LongformVideo"
        component={LongformVideo}
        durationInFrames={300}
        fps={30}
        width={1920}
        height={1080}
        defaultProps={{ ...defaultProps, width: 1920, height: 1080 }}
        calculateMetadata={({ props }) => {
          const p = props;
          const fps = p.fps || 30;
          const ctaSec = p.hyperframes?.ctaEndcard?.durationSec || 0;
          const totalSec = Math.max(1, (p.audioDurationSec || 10) + ctaSec);
          return {
            durationInFrames: Math.max(1, Math.round(totalSec * fps)),
            fps,
            width: p.width || 1920,
            height: p.height || 1080,
          };
        }}
      />
    </>
  );
};
