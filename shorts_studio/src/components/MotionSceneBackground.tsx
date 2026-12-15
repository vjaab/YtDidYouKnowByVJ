import React from "react";
import {
  AbsoluteFill,
  interpolate,
  spring,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import type { ChunkItem, MotionTemplate } from "../types";
import {
  MinimalisticGraphicsScene,
  ExplodedBreakdownScene,
  MapRouteScene,
  LiveGraphScene,
  StickFigureScene,
  KurzgesagtScene,
  CadMechanismScene,
  XrayScannerScene,
  SplitTimelineScene,
} from "./AnimationSkillScenes";

interface MotionSceneBackgroundProps {
  chunk: ChunkItem;
  index: number;
  durationFrames: number;
  accentHex: string;
  backgroundHex: string;
}

function splitHeadlineLines(text: string, maxChars = 24): string[] {
  const words = (text || "").trim().split(/\s+/).filter(Boolean);
  const lines: string[] = [];
  let cur = "";
  for (const w of words) {
    if ((cur + " " + w).trim().length > maxChars && cur) {
      lines.push(cur);
      cur = w;
    } else {
      cur = (cur + " " + w).trim();
    }
    if (lines.length >= 3) break;
  }
  if (cur && lines.length < 3) lines.push(cur);
  return lines.length ? lines : ["TECH UPDATE"];
}

function extractMetricFallback(text: string): string {
  const m = text.match(
    /(\$?\d+(?:\.\d+)?(?:\s?(?:%|x|X|B|M|K|GB|TB|ms|fps|FPS|hrs?|mins?))?)/
  );
  return m ? m[1].toUpperCase() : "NEW";
}

function formatCountUpMetric(rawMetric: string, progress: number): string {
  const m = rawMetric.match(/^([^0-9-]*)(\d+(?:\.\d+)?)(.*)$/);
  if (!m) return rawMetric;
  const [, prefix, numStr, suffix] = m;
  const target = parseFloat(numStr);
  if (!Number.isFinite(target) || target === 0) return rawMetric;
  const decimals = numStr.includes(".") ? numStr.split(".")[1].length : 0;
  const eased = 1 - Math.pow(1 - Math.max(0, Math.min(1, progress)), 3);
  const current = target * eased;
  const formatted = decimals > 0 ? current.toFixed(decimals) : String(Math.round(current));
  return `${prefix}${formatted}${suffix}`;
}

const TerminalCodeScene: React.FC<{
  chunk: ChunkItem;
  accentHex: string;
  frame: number;
  fps: number;
}> = ({ chunk, accentHex, frame, fps }) => {
  const enter = spring({ frame, fps, config: { damping: 16, stiffness: 130 } });
  const lines = splitHeadlineLines(chunk.text, 30);
  const eyebrow = chunk.eyebrow || "SYSTEM // EXEC";
  const cursorVisible = Math.floor(frame / 10) % 2 === 0;

  return (
    <div
      style={{
        width: 900,
        borderRadius: 28,
        background: "rgba(11, 16, 28, 0.92)",
        border: `2px solid ${accentHex}66`,
        boxShadow: `0 28px 90px rgba(0,0,0,0.65), 0 0 42px ${accentHex}28`,
        overflow: "hidden",
        transform: `translateY(${interpolate(enter, [0, 1], [60, 0])}px) scale(${interpolate(enter, [0, 1], [0.94, 1])})`,
        opacity: enter,
      }}
    >
      {/* Window chrome */}
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          padding: "20px 28px",
          background: "rgba(255,255,255,0.04)",
          borderBottom: `1px solid ${accentHex}33`,
        }}
      >
        <div style={{ display: "flex", gap: 12 }}>
          <div style={{ width: 16, height: 16, borderRadius: 99, background: "#FF5F56" }} />
          <div style={{ width: 16, height: 16, borderRadius: 99, background: "#FFBD2E" }} />
          <div style={{ width: 16, height: 16, borderRadius: 99, background: "#27C93F" }} />
        </div>
        <div
          style={{
            fontFamily: "monospace",
            fontSize: 22,
            letterSpacing: 2,
            color: accentHex,
            fontWeight: 700,
          }}
        >
          {eyebrow}
        </div>
      </div>

      {/* Animated terminal lines */}
      <div
        style={{
          padding: "36px 34px 44px",
          fontFamily: "'SF Mono', 'Roboto Mono', monospace",
          display: "flex",
          flexDirection: "column",
          gap: 20,
        }}
      >
        <div style={{ fontSize: 24, color: "#7C8BA1" }}>
          <span style={{ color: accentHex }}>$</span> analyze --live --fast
        </div>
        {lines.map((line, i) => {
          const lineProg = interpolate(frame, [4 + i * 7, 14 + i * 7], [0, 1], {
            extrapolateLeft: "clamp",
            extrapolateRight: "clamp",
          });
          const charsToShow = Math.max(1, Math.round(line.length * lineProg));
          return (
            <div
              key={i}
              style={{
                fontSize: 36,
                fontWeight: 700,
                lineHeight: 1.28,
                color: i === 0 ? "#FFFFFF" : "#D6E2F5",
                opacity: lineProg > 0.05 ? 1 : 0,
              }}
            >
              <span style={{ color: accentHex, marginRight: 14 }}>›</span>
              {line.slice(0, charsToShow)}
              {i === lines.length - 1 && cursorVisible ? (
                <span
                  style={{
                    display: "inline-block",
                    width: 16,
                    height: 34,
                    marginLeft: 8,
                    background: accentHex,
                    verticalAlign: "middle",
                  }}
                />
              ) : null}
            </div>
          );
        })}
      </div>
    </div>
  );
};

const MetricPulseScene: React.FC<{
  chunk: ChunkItem;
  accentHex: string;
  frame: number;
  fps: number;
}> = ({ chunk, accentHex, frame, fps }) => {
  const pop = spring({ frame, fps, config: { damping: 13, stiffness: 150 } });
  const rawMetric = chunk.highlightMetric || extractMetricFallback(chunk.text);
  const countUpProg = interpolate(frame, [0, Math.max(1, Math.round(0.8 * fps))], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const metric = formatCountUpMetric(rawMetric, countUpProg);
  const subtitle = splitHeadlineLines(chunk.text, 28).slice(0, 2).join(" ");
  const ringProgress = interpolate(frame, [0, 26], [0, 0.82], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const radius = 155;
  const circumference = 2 * Math.PI * radius;
  const dashOffset = circumference * (1 - ringProgress);
  const bars = [0.42, 0.68, 0.55, 0.92, 0.78];

  return (
    <div
      style={{
        width: 880,
        padding: "46px 40px",
        borderRadius: 34,
        background: "linear-gradient(155deg, rgba(16,22,38,0.92), rgba(8,12,22,0.94))",
        border: `2px solid ${accentHex}55`,
        boxShadow: `0 28px 80px rgba(0,0,0,0.6), 0 0 50px ${accentHex}24`,
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        gap: 28,
        transform: `scale(${interpolate(pop, [0, 1], [0.88, 1])})`,
        opacity: pop,
      }}
    >
      <div
        style={{
          fontSize: 22,
          fontWeight: 800,
          letterSpacing: 3,
          color: accentHex,
          textTransform: "uppercase",
          padding: "8px 22px",
          borderRadius: 999,
          background: `${accentHex}1A`,
          border: `1px solid ${accentHex}55`,
        }}
      >
        {chunk.eyebrow || "KEY METRIC"}
      </div>

      {/* Glowing radial metric ring */}
      <div style={{ position: "relative", width: 350, height: 350, display: "flex", alignItems: "center", justifyContent: "center" }}>
        <svg width={350} height={350} style={{ position: "absolute", transform: "rotate(-90deg)" }}>
          <circle
            cx={175}
            cy={175}
            r={radius}
            fill="none"
            stroke="rgba(255,255,255,0.08)"
            strokeWidth={18}
          />
          <circle
            cx={175}
            cy={175}
            r={radius}
            fill="none"
            stroke={accentHex}
            strokeWidth={18}
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={dashOffset}
          />
        </svg>
        <div
          style={{
            fontSize: metric.length > 5 ? 68 : 92,
            fontWeight: 900,
            color: "#FFFFFF",
            textShadow: `0 0 30px ${accentHex}88`,
            letterSpacing: -1,
          }}
        >
          {metric}
        </div>
      </div>

      {/* Animated mini bar graph */}
      <div style={{ display: "flex", alignItems: "flex-end", gap: 18, height: 84 }}>
        {bars.map((h, i) => {
          const bh = interpolate(frame, [4 + i * 3, 20 + i * 3], [8, Math.round(h * 84)], {
            extrapolateLeft: "clamp",
            extrapolateRight: "clamp",
          });
          return (
            <div
              key={i}
              style={{
                width: 44,
                height: bh,
                borderRadius: 10,
                background: i === 3 ? accentHex : `${accentHex}55`,
                boxShadow: i === 3 ? `0 0 22px ${accentHex}77` : "none",
              }}
            />
          );
        })}
      </div>

      <div
        style={{
          fontSize: 30,
          fontWeight: 700,
          color: "#E8F0FF",
          textAlign: "center",
          lineHeight: 1.32,
          maxWidth: 760,
        }}
      >
        {subtitle}
      </div>
    </div>
  );
};

const NetworkNodesScene: React.FC<{
  chunk: ChunkItem;
  accentHex: string;
  frame: number;
  fps: number;
}> = ({ chunk, accentHex, frame, fps }) => {
  const enter = spring({ frame, fps, config: { damping: 16, stiffness: 120 } });
  const pulse = 0.5 + 0.5 * Math.sin(frame * 0.22);
  const packetT = (frame % 36) / 36;
  const lines = splitHeadlineLines(chunk.text, 26);

  const nodes = [
    { x: 170, y: 170, label: "INPUT" },
    { x: 440, y: 95, label: "CORE AI" },
    { x: 710, y: 175, label: "OUTPUT" },
    { x: 290, y: 315, label: "VERIFY" },
    { x: 590, y: 315, label: "SCALE" },
  ];
  const edges: [number, number][] = [
    [0, 1],
    [1, 2],
    [0, 3],
    [3, 4],
    [4, 2],
    [1, 3],
    [1, 4],
  ];

  return (
    <div
      style={{
        width: 900,
        padding: "36px 32px 42px",
        borderRadius: 32,
        background: "rgba(10, 15, 26, 0.9)",
        border: `2px solid ${accentHex}55`,
        boxShadow: `0 26px 80px rgba(0,0,0,0.6), 0 0 40px ${accentHex}22`,
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        gap: 24,
        opacity: enter,
        transform: `translateY(${interpolate(enter, [0, 1], [40, 0])}px)`,
      }}
    >
      <div
        style={{
          fontSize: 22,
          fontWeight: 800,
          letterSpacing: 3,
          color: accentHex,
          textTransform: "uppercase",
        }}
      >
        {chunk.eyebrow || "ARCHITECTURE FLOW"}
      </div>

      <svg width={840} height={380} viewBox="0 0 880 390">
        {edges.map(([a, b], idx) => {
          const n1 = nodes[a];
          const n2 = nodes[b];
          const px = n1.x + (n2.x - n1.x) * ((packetT + idx * 0.17) % 1);
          const py = n1.y + (n2.y - n1.y) * ((packetT + idx * 0.17) % 1);
          return (
            <g key={idx}>
              <line
                x1={n1.x}
                y1={n1.y}
                x2={n2.x}
                y2={n2.y}
                stroke={`${accentHex}55`}
                strokeWidth={3.5}
              />
              <circle cx={px} cy={py} r={7} fill={accentHex} />
            </g>
          );
        })}
        {nodes.map((n, idx) => (
          <g key={idx}>
            <circle
              cx={n.x}
              cy={n.y}
              r={46 + (idx === 1 ? pulse * 8 : 0)}
              fill={`${accentHex}18`}
              stroke={`${accentHex}66`}
              strokeWidth={2}
            />
            <circle
              cx={n.x}
              cy={n.y}
              r={34}
              fill="#0E1629"
              stroke={accentHex}
              strokeWidth={3}
            />
            <text
              x={n.x}
              y={n.y + 6}
              textAnchor="middle"
              fill="#FFFFFF"
              fontSize={16}
              fontWeight={800}
              fontFamily="sans-serif"
            >
              {n.label}
            </text>
          </g>
        ))}
      </svg>

      <div
        style={{
          fontSize: 34,
          fontWeight: 800,
          color: "#FFFFFF",
          textAlign: "center",
          lineHeight: 1.28,
          maxWidth: 780,
        }}
      >
        {lines.join(" ")}
      </div>
    </div>
  );
};

const KineticSpotlightScene: React.FC<{
  chunk: ChunkItem;
  accentHex: string;
  frame: number;
  fps: number;
}> = ({ chunk, accentHex, frame, fps }) => {
  const lines = splitHeadlineLines(chunk.text, 22);
  const badgePop = spring({ frame, fps, config: { damping: 14, stiffness: 160 } });

  return (
    <div
      style={{
        width: 900,
        padding: "52px 46px",
        borderRadius: 36,
        background: "linear-gradient(145deg, rgba(18,24,42,0.92), rgba(9,13,24,0.94))",
        border: `2px solid ${accentHex}60`,
        boxShadow: `0 30px 90px rgba(0,0,0,0.65), 0 0 46px ${accentHex}25`,
        display: "flex",
        flexDirection: "column",
        gap: 24,
      }}
    >
      <div
        style={{
          alignSelf: "flex-start",
          padding: "10px 24px",
          borderRadius: 999,
          background: `${accentHex}22`,
          border: `1.5px solid ${accentHex}`,
          color: accentHex,
          fontSize: 22,
          fontWeight: 800,
          letterSpacing: 3,
          textTransform: "uppercase",
          transform: `scale(${badgePop})`,
        }}
      >
        {chunk.eyebrow || "TECH BREAKDOWN"}
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
        {lines.map((line, i) => {
          const lineSpring = spring({
            frame: Math.max(0, frame - i * 4),
            fps,
            config: { damping: 15, stiffness: 140 },
          });
          return (
            <div
              key={i}
              style={{
                fontSize: 54,
                fontWeight: 900,
                lineHeight: 1.15,
                color: i === 0 ? "#FFFFFF" : i === 1 ? accentHex : "#DCE7FF",
                transform: `translateX(${interpolate(lineSpring, [0, 1], [-45, 0])}px)`,
                opacity: lineSpring,
                textShadow: i === 1 ? `0 0 28px ${accentHex}55` : "0 4px 16px rgba(0,0,0,0.5)",
              }}
            >
              {line}
            </div>
          );
        })}
      </div>

      {/* Animated accent underline bar */}
      <div
        style={{
          height: 8,
          width: `${interpolate(frame, [0, 22], [10, 100], {
            extrapolateLeft: "clamp",
            extrapolateRight: "clamp",
          })}%`,
          borderRadius: 99,
          background: `linear-gradient(90deg, ${accentHex}, #FFFFFF)`,
        }}
      />
    </div>
  );
};

const ChartTrendScene: React.FC<{
  chunk: ChunkItem;
  accentHex: string;
  frame: number;
  fps: number;
}> = ({ chunk, accentHex, frame, fps }) => {
  const enter = spring({ frame, fps, config: { damping: 16, stiffness: 130 } });
  const drawProg = interpolate(frame, [2, 28], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const rawMetric = chunk.highlightMetric || extractMetricFallback(chunk.text);
  const metric = formatCountUpMetric(rawMetric, drawProg);
  const headline = splitHeadlineLines(chunk.text, 26).slice(0, 2).join(" ");

  const pts = [
    { x: 60, y: 270 },
    { x: 195, y: 245 },
    { x: 330, y: 215 },
    { x: 465, y: 155 },
    { x: 600, y: 110 },
    { x: 735, y: 55 },
  ];
  const linePath = pts.map((p, i) => `${i === 0 ? "M" : "L"} ${p.x} ${p.y}`).join(" ");
  const areaPath = `${linePath} L 735 300 L 60 300 Z`;
  const totalLen = 820;

  return (
    <div
      style={{
        width: "100%",
        maxWidth: 870,
        padding: "36px 34px 40px",
        borderRadius: 32,
        background: "linear-gradient(155deg, rgba(13,19,34,0.93), rgba(7,11,20,0.95))",
        border: `2px solid ${accentHex}55`,
        boxShadow: `0 26px 80px rgba(0,0,0,0.62), 0 0 42px ${accentHex}24`,
        display: "flex",
        flexDirection: "column",
        gap: 22,
        opacity: enter,
        transform: `translateY(${interpolate(enter, [0, 1], [44, 0])}px)`,
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div
          style={{
            fontSize: 20,
            fontWeight: 800,
            letterSpacing: 3,
            color: accentHex,
            textTransform: "uppercase",
          }}
        >
          {chunk.eyebrow || "TREND // BENCHMARK"}
        </div>
        <div
          style={{
            padding: "6px 18px",
            borderRadius: 999,
            background: `${accentHex}24`,
            border: `1.5px solid ${accentHex}`,
            color: "#FFFFFF",
            fontSize: 22,
            fontWeight: 900,
          }}
        >
          ↗ {metric}
        </div>
      </div>

      <svg width="100%" viewBox="0 0 790 320" style={{ overflow: "visible" }}>
        <defs>
          <linearGradient id="chartFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={accentHex} stopOpacity={0.42} />
            <stop offset="100%" stopColor={accentHex} stopOpacity={0.0} />
          </linearGradient>
        </defs>
        {[80, 150, 220, 290].map((gy) => (
          <line key={gy} x1={40} y1={gy} x2={750} y2={gy} stroke="rgba(255,255,255,0.08)" strokeWidth={1.5} />
        ))}
        <path d={areaPath} fill="url(#chartFill)" opacity={drawProg} />
        <path
          d={linePath}
          fill="none"
          stroke={accentHex}
          strokeWidth={6}
          strokeLinecap="round"
          strokeLinejoin="round"
          strokeDasharray={totalLen}
          strokeDashoffset={totalLen * (1 - drawProg)}
        />
        {pts.map((p, i) => {
          const threshold = i / (pts.length - 1);
          const visible = drawProg >= threshold;
          return (
            <circle
              key={i}
              cx={p.x}
              cy={p.y}
              r={i === pts.length - 1 ? 11 : 7}
              fill={i === pts.length - 1 ? "#FFFFFF" : accentHex}
              stroke={accentHex}
              strokeWidth={3}
              opacity={visible ? 1 : 0}
            />
          );
        })}
      </svg>

      <div
        style={{
          fontSize: 32,
          fontWeight: 800,
          color: "#FFFFFF",
          lineHeight: 1.28,
        }}
      >
        {headline}
      </div>
    </div>
  );
};

const BeforeAfterScene: React.FC<{
  chunk: ChunkItem;
  accentHex: string;
  frame: number;
  fps: number;
}> = ({ chunk, accentHex, frame, fps }) => {
  const leftSpring = spring({ frame, fps, config: { damping: 16, stiffness: 130 } });
  const rightSpring = spring({ frame: Math.max(0, frame - 6), fps, config: { damping: 15, stiffness: 140 } });
  const words = (chunk.text || "").trim().split(/\s+/).filter(Boolean);
  const mid = Math.max(1, Math.floor(words.length / 2));
  const beforeText = words.slice(0, mid).join(" ") || "Legacy manual workflow";
  const afterText = words.slice(mid).join(" ") || "Automated AI breakthrough";

  return (
    <div
      style={{
        width: "100%",
        maxWidth: 870,
        display: "flex",
        flexDirection: "column",
        gap: 22,
      }}
    >
      <div
        style={{
          alignSelf: "flex-start",
          padding: "8px 20px",
          borderRadius: 999,
          background: `${accentHex}22`,
          border: `1.5px solid ${accentHex}`,
          color: accentHex,
          fontSize: 20,
          fontWeight: 800,
          letterSpacing: 3,
          textTransform: "uppercase",
        }}
      >
        {chunk.eyebrow || "BEFORE VS AFTER"}
      </div>

      {/* Before card */}
      <div
        style={{
          padding: "32px 34px",
          borderRadius: 28,
          background: "rgba(32, 18, 24, 0.88)",
          border: "2px solid rgba(255, 95, 86, 0.45)",
          transform: `translateX(${interpolate(leftSpring, [0, 1], [-50, 0])}px)`,
          opacity: leftSpring,
        }}
      >
        <div style={{ fontSize: 20, fontWeight: 800, color: "#FF6B6B", letterSpacing: 2, marginBottom: 10 }}>
          ✕ BEFORE
        </div>
        <div style={{ fontSize: 34, fontWeight: 700, color: "#D6C9CE", lineHeight: 1.28 }}>
          {beforeText}
        </div>
      </div>

      {/* After card */}
      <div
        style={{
          padding: "36px 34px",
          borderRadius: 28,
          background: "linear-gradient(145deg, rgba(14,28,44,0.94), rgba(8,14,26,0.95))",
          border: `2.5px solid ${accentHex}`,
          boxShadow: `0 22px 64px rgba(0,0,0,0.6), 0 0 36px ${accentHex}30`,
          transform: `translateX(${interpolate(rightSpring, [0, 1], [50, 0])}px)`,
          opacity: rightSpring,
        }}
      >
        <div style={{ fontSize: 20, fontWeight: 800, color: accentHex, letterSpacing: 2, marginBottom: 10 }}>
          ✓ NOW
        </div>
        <div style={{ fontSize: 38, fontWeight: 900, color: "#FFFFFF", lineHeight: 1.25 }}>
          {afterText}
        </div>
      </div>
    </div>
  );
};

export const MotionSceneBackground: React.FC<MotionSceneBackgroundProps> = ({
  chunk,
  index,
  durationFrames,
  accentHex,
  backgroundHex,
}) => {
  const frame = useCurrentFrame();
  const { fps, width, height } = useVideoConfig();
  const isLandscape = width > height;

  const templates: MotionTemplate[] = [
    "kinetic_spotlight",
    "cad_mechanism",
    "xray_scanner",
    "split_timeline",
    "minimalistic_graphics",
    "exploded_breakdown",
    "live_graph",
    "map_route",
    "stick_figure",
    "kurzgesagt",
    "network_nodes",
    "metric_pulse",
    "terminal_code",
    "chart_trend",
    "before_after",
  ];
  const template: MotionTemplate =
    chunk.motionTemplate || templates[index % templates.length];

  // Subtle animated ambient background grid + drifting radial glow orbs
  const gridOffset = (frame * 1.4) % 80;
  const orbX = interpolate(frame, [0, Math.max(1, durationFrames)], [-60, 60]);
  const orbY = interpolate(frame, [0, Math.max(1, durationFrames)], [40, -40]);

  return (
    <AbsoluteFill
      style={{
        background: `radial-gradient(circle at 25% 20%, ${accentHex}2A 0%, ${backgroundHex || "#0B0D14"} 58%, #05070D 100%)`,
        overflow: "hidden",
      }}
    >
      {/* Animated subtle tech grid */}
      <AbsoluteFill
        style={{
          backgroundImage: `linear-gradient(${accentHex}14 1px, transparent 1px), linear-gradient(90deg, ${accentHex}14 1px, transparent 1px)`,
          backgroundSize: "80px 80px",
          backgroundPosition: `0px ${gridOffset}px`,
          opacity: 0.7,
        }}
      />

      {/* Ambient glowing orbs (pure radial gradients — zero CSS blur for fast CPU/SwiftShader rendering) */}
      <div
        style={{
          position: "absolute",
          top: 180 + orbY,
          left: 120 + orbX,
          width: 520,
          height: 520,
          borderRadius: "50%",
          background: `radial-gradient(circle, ${accentHex}34 0%, ${accentHex}12 42%, transparent 72%)`,
        }}
      />
      <div
        style={{
          position: "absolute",
          bottom: 420 - orbY,
          right: 80 - orbX,
          width: 480,
          height: 480,
          borderRadius: "50%",
          background: "radial-gradient(circle, rgba(124,77,255,0.26) 0%, rgba(124,77,255,0.08) 44%, transparent 72%)",
        }}
      />

      {/* Main motion-graphic visual: 16:9 centered widescreen OR 9:16 Shorts/Reels UI safe zone */}
      <div
        style={{
          position: "absolute",
          top: isLandscape ? 115 : 270,
          left: 0,
          right: 0,
          height: isLandscape ? 740 : 920,
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          paddingLeft: isLandscape ? 140 : 52,
          paddingRight: isLandscape ? 140 : 150,
        }}
      >
        {template === "terminal_code" ? (
          <TerminalCodeScene chunk={chunk} accentHex={accentHex} frame={frame} fps={fps} />
        ) : template === "metric_pulse" ? (
          <MetricPulseScene chunk={chunk} accentHex={accentHex} frame={frame} fps={fps} />
        ) : template === "network_nodes" ? (
          <NetworkNodesScene chunk={chunk} accentHex={accentHex} frame={frame} fps={fps} />
        ) : template === "chart_trend" ? (
          <ChartTrendScene chunk={chunk} accentHex={accentHex} frame={frame} fps={fps} />
        ) : template === "before_after" ? (
          <BeforeAfterScene chunk={chunk} accentHex={accentHex} frame={frame} fps={fps} />
        ) : template === "minimalistic_graphics" ? (
          <MinimalisticGraphicsScene chunk={chunk} accentHex={accentHex} frame={frame} fps={fps} />
        ) : template === "exploded_breakdown" ? (
          <ExplodedBreakdownScene chunk={chunk} accentHex={accentHex} frame={frame} fps={fps} />
        ) : template === "map_route" ? (
          <MapRouteScene chunk={chunk} accentHex={accentHex} frame={frame} fps={fps} />
        ) : template === "live_graph" ? (
          <LiveGraphScene chunk={chunk} accentHex={accentHex} frame={frame} fps={fps} />
        ) : template === "stick_figure" ? (
          <StickFigureScene chunk={chunk} accentHex={accentHex} frame={frame} fps={fps} />
        ) : template === "kurzgesagt" ? (
          <KurzgesagtScene chunk={chunk} accentHex={accentHex} frame={frame} fps={fps} />
        ) : template === "cad_mechanism" ? (
          <CadMechanismScene chunk={chunk} accentHex={accentHex} frame={frame} fps={fps} />
        ) : template === "xray_scanner" ? (
          <XrayScannerScene chunk={chunk} accentHex={accentHex} frame={frame} fps={fps} />
        ) : template === "split_timeline" ? (
          <SplitTimelineScene chunk={chunk} accentHex={accentHex} frame={frame} fps={fps} />
        ) : (
          <KineticSpotlightScene chunk={chunk} accentHex={accentHex} frame={frame} fps={fps} />
        )}
      </div>
    </AbsoluteFill>
  );
};
