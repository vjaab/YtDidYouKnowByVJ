export interface WordTiming {
  word: string;
  start: number;
  end: number;
}

export type MotionTemplate =
  | "terminal_code"
  | "metric_pulse"
  | "network_nodes"
  | "kinetic_spotlight"
  | "chart_trend"
  | "before_after"
  | "minimalistic_graphics"
  | "exploded_breakdown"
  | "map_route"
  | "live_graph"
  | "stick_figure"
  | "kurzgesagt"
  | "cad_mechanism"
  | "xray_scanner"
  | "split_timeline";

export interface ChunkItem {
  chunkId: number;
  text: string;
  start: number;
  end: number;
  duration: number;
  mediaSrc: string;
  mediaType: "video" | "image" | "motion";
  motionTemplate?: MotionTemplate;
  highlightMetric?: string;
  eyebrow?: string;
  transition?: "zoom" | "slide_r" | "slide_l" | "slide_t" | "morph" | "glitch";
  words: WordTiming[];
}

export interface ScreenshotWindow {
  src: string;
  startSec: number;
  endSec: number;
  isGithubReadme?: boolean;
}

export interface RetentionCue {
  timestamp: number;
  effect: string;
}

export interface HyperframesOverlayClip {
  src: string;
  startSec: number;
  durationSec: number;
}

export interface HyperframesOverlaysBundle {
  hookOverlay: HyperframesOverlayClip | null;
  timedCards: HyperframesOverlayClip[];
  ctaEndcard: {
    src: string;
    durationSec: number;
  } | null;
}

export type ShortsCompositionProps = {
  title: string;
  subCategory: string;
  brandHandle: string;
  accentHex: string;
  backgroundHex: string;
  audioDurationSec: number;
  masteredAudioSrc: string;
  ctaPopSfxSrc?: string | null;
  fps: number;
  width: number;
  height: number;
  chunks: ChunkItem[];
  screenshots: ScreenshotWindow[];
  avatar: {
    src: string | null;
    isVideo: boolean;
    startSec: number;
    durationSec: number;
    intervalSec?: number;
    layoutType: string;
    x: number;
    y: number;
    width: number;
    height: number;
    circular: boolean;
  };
  captionStyle:
    | "neon_glow"
    | "typewriter"
    | "bounce"
    | "gradient"
    | "glitch"
    | "minimal"
    | "comic";
  enableHookOverlay: boolean;
  enableLaserBar: boolean;
  enablePersistentHeader: boolean;
  narrativeFormat: string;
  snapZoomTimestamps: number[];
  retentionCues: RetentionCue[];
  hyperframes: HyperframesOverlaysBundle;
}
