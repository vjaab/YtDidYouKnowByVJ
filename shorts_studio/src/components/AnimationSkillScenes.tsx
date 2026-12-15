import React from "react";
import { interpolate, spring } from "remotion";
import type { ChunkItem } from "../types";

interface SceneProps {
  chunk: ChunkItem;
  accentHex: string;
  frame: number;
  fps: number;
}

function splitLines(text: string, maxChars = 24): string[] {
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
    if (lines.length >= 2) break;
  }
  if (cur && lines.length < 2) lines.push(cur);
  return lines.length ? lines : ["TECH INSIGHT"];
}

function extractNumberTarget(raw?: string, fallbackText = ""): { prefix: string; value: number; suffix: string } {
  const src = raw || fallbackText;
  const m = src.match(/(\$?)(\d+(?:\.\d+)?)(%|x|X|B|M|K|ms|s)?/);
  if (!m) return { prefix: "", value: 94, suffix: "%" };
  return {
    prefix: m[1] || "",
    value: parseFloat(m[2]) || 94,
    suffix: (m[3] || "").toUpperCase(),
  };
}

/**
 * 1. /minimalistic-graphics & /dan-koe:
 * Pure black-and-white line-art + animated compounding dots and self-drawing vector arc.
 */
export const MinimalisticGraphicsScene: React.FC<SceneProps> = ({
  chunk,
  frame,
  fps,
}) => {
  const enter = spring({ frame, fps, config: { damping: 18, stiffness: 110 } });
  const drawProgress = interpolate(frame, [4, 42], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const lines = splitLines(chunk.text, 26);
  const pathLen = 680;
  const dashOffset = pathLen * (1 - drawProgress);
  const dots = [
    { x: 110, y: 290 },
    { x: 240, y: 270 },
    { x: 380, y: 230 },
    { x: 520, y: 165 },
    { x: 660, y: 80 },
  ];

  return (
    <div
      style={{
        width: 880,
        padding: "44px 42px",
        borderRadius: 28,
        background: "#050505",
        border: "2px solid rgba(255,255,255,0.22)",
        boxShadow: "0 28px 80px rgba(0,0,0,0.8)",
        transform: `translateY(${interpolate(enter, [0, 1], [40, 0])}px)`,
        opacity: enter,
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        gap: 24,
      }}
    >
      <div
        style={{
          fontFamily: "'Inter', sans-serif",
          fontSize: 20,
          letterSpacing: 5,
          color: "rgba(255,255,255,0.65)",
          textTransform: "uppercase",
          fontWeight: 700,
        }}
      >
        {chunk.eyebrow || "COMPOUNDING // SIGNAL"}
      </div>

      <svg width="780" height="340" viewBox="0 0 780 340" fill="none">
        {/* Minimal baseline grid */}
        <line x1="70" y1="300" x2="710" y2="300" stroke="rgba(255,255,255,0.25)" strokeWidth="2" />
        <line x1="70" y1="50" x2="70" y2="300" stroke="rgba(255,255,255,0.25)" strokeWidth="2" />

        {/* Concentric minimalist rings around final peak */}
        <circle
          cx="660"
          cy="80"
          r={interpolate(drawProgress, [0.7, 1], [12, 46], { extrapolateLeft: "clamp", extrapolateRight: "clamp" })}
          stroke="rgba(255,255,255,0.28)"
          strokeWidth="2"
        />
        <circle
          cx="660"
          cy="80"
          r={interpolate(drawProgress, [0.75, 1], [8, 28], { extrapolateLeft: "clamp", extrapolateRight: "clamp" })}
          stroke="rgba(255,255,255,0.55)"
          strokeWidth="2"
        />

        {/* Self-drawing exponential curve */}
        <path
          d="M 110 290 C 260 285, 450 235, 660 80"
          stroke="#FFFFFF"
          strokeWidth="5"
          strokeLinecap="round"
          strokeDasharray={pathLen}
          strokeDashoffset={dashOffset}
        />

        {/* Step dots */}
        {dots.map((d, i) => {
          const dotScale = spring({
            frame: Math.max(0, frame - i * 7),
            fps,
            config: { damping: 14, stiffness: 160 },
          });
          return (
            <circle
              key={i}
              cx={d.x}
              cy={d.y}
              r={9 * dotScale}
              fill={i === dots.length - 1 ? "#FFFFFF" : "#050505"}
              stroke="#FFFFFF"
              strokeWidth="3.5"
            />
          );
        })}
      </svg>

      <div
        style={{
          textAlign: "center",
          fontFamily: "'Inter', 'Montserrat', sans-serif",
          fontSize: 42,
          fontWeight: 800,
          color: "#FFFFFF",
          lineHeight: 1.15,
          letterSpacing: "-0.02em",
        }}
      >
        {lines.map((l, i) => (
          <div key={i}>{l}</div>
        ))}
      </div>
    </div>
  );
};

/**
 * 2. /breakdown:
 * Exploded-view isometric hardware/architecture layers with animated leader lines.
 */
export const ExplodedBreakdownScene: React.FC<SceneProps> = ({
  chunk,
  accentHex,
  frame,
  fps,
}) => {
  const explode = spring({ frame: Math.max(0, frame - 4), fps, config: { damping: 14, stiffness: 95 } });
  const lines = splitLines(chunk.text, 24);
  const layers = [
    { label: "INTERFACE LAYER", yBase: 145, offset: -78, fill: `${accentHex}33`, stroke: accentHex },
    { label: "CORE ENGINE", yBase: 185, offset: 0, fill: "rgba(255,255,255,0.12)", stroke: "#FFFFFF" },
    { label: "DATA / HARDWARE", yBase: 225, offset: 78, fill: "rgba(168,85,247,0.22)", stroke: "#A855F7" },
  ];

  return (
    <div
      style={{
        width: 900,
        padding: "36px 38px",
        borderRadius: 28,
        background: "rgba(9, 13, 22, 0.94)",
        border: `2px solid ${accentHex}55`,
        boxShadow: `0 24px 70px rgba(0,0,0,0.75), 0 0 36px ${accentHex}22`,
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        gap: 18,
      }}
    >
      <div
        style={{
          fontFamily: "monospace",
          fontSize: 22,
          letterSpacing: 3,
          color: accentHex,
          fontWeight: 700,
        }}
      >
        {chunk.eyebrow || "ARCHITECTURE // BREAKDOWN"}
      </div>

      <svg width="820" height="410" viewBox="0 0 820 410" fill="none">
        {layers.map((layer, idx) => {
          const y = layer.yBase + layer.offset * explode;
          const labelOpacity = interpolate(explode, [0.45, 0.95], [0, 1], {
            extrapolateLeft: "clamp",
            extrapolateRight: "clamp",
          });
          return (
            <g key={idx}>
              {/* Isometric diamond plate */}
              <polygon
                points={`290,${y - 42} 450,${y} 290,${y + 42} 130,${y}`}
                fill={layer.fill}
                stroke={layer.stroke}
                strokeWidth="3.5"
              />
              {/* Animated leader line */}
              <polyline
                points={`450,${y} 520,${y} 548,${y}`}
                stroke={layer.stroke}
                strokeWidth="2.5"
                strokeDasharray="6 4"
                opacity={labelOpacity}
              />
              <circle cx="450" cy={y} r="5" fill={layer.stroke} opacity={labelOpacity} />
              <text
                x="560"
                y={y + 7}
                fill="#FFFFFF"
                fontSize="21"
                fontWeight="800"
                fontFamily="monospace"
                opacity={labelOpacity}
              >
                {layer.label}
              </text>
            </g>
          );
        })}
      </svg>

      <div
        style={{
          textAlign: "center",
          fontFamily: "'Inter', sans-serif",
          fontSize: 38,
          fontWeight: 800,
          color: "#FFFFFF",
          lineHeight: 1.15,
        }}
      >
        {lines.map((l, i) => (
          <div key={i}>{l}</div>
        ))}
      </div>
    </div>
  );
};

/**
 * 3. /map-route:
 * Stylized 3D-feel dark city/global route map with self-drawing glowing path, pin drops & ETA.
 */
export const MapRouteScene: React.FC<SceneProps> = ({
  chunk,
  accentHex,
  frame,
  fps,
}) => {
  const routeProg = interpolate(frame, [5, 48], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const startPin = spring({ frame, fps, config: { damping: 12, stiffness: 160 } });
  const endPin = spring({ frame: Math.max(0, frame - 34), fps, config: { damping: 11, stiffness: 150 } });
  const pathLen = 740;
  const etaMins = Math.max(1, Math.round(interpolate(routeProg, [0, 1], [18, 1])));
  const lines = splitLines(chunk.text, 26);

  return (
    <div
      style={{
        width: 900,
        padding: "34px 36px",
        borderRadius: 28,
        background: "rgba(8, 12, 22, 0.95)",
        border: `2px solid ${accentHex}66`,
        boxShadow: "0 28px 80px rgba(0,0,0,0.78)",
        display: "flex",
        flexDirection: "column",
        gap: 18,
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div style={{ fontFamily: "monospace", fontSize: 22, color: accentHex, fontWeight: 700, letterSpacing: 2 }}>
          {chunk.eyebrow || "GLOBAL // ROUTE"}
        </div>
        <div
          style={{
            padding: "8px 18px",
            borderRadius: 999,
            background: `${accentHex}22`,
            border: `2px solid ${accentHex}`,
            color: "#FFFFFF",
            fontFamily: "monospace",
            fontSize: 22,
            fontWeight: 800,
          }}
        >
          ETA {etaMins} MIN
        </div>
      </div>

      <svg width="828" height="350" viewBox="0 0 828 350" fill="none">
        {/* Stylized city blocks */}
        {[90, 210, 330, 450, 570, 690].map((x) => (
          <line key={x} x1={x} y1="20" x2={x} y2="330" stroke="rgba(255,255,255,0.08)" strokeWidth="2" />
        ))}
        {[70, 150, 230, 310].map((y) => (
          <line key={y} x1="20" y1={y} x2="808" y2={y} stroke="rgba(255,255,255,0.08)" strokeWidth="2" />
        ))}

        {/* Self-drawing route */}
        <path
          d="M 110 275 L 250 275 L 250 165 L 490 165 L 490 85 L 700 85"
          stroke={accentHex}
          strokeWidth="8"
          strokeLinecap="round"
          strokeLinejoin="round"
          strokeDasharray={pathLen}
          strokeDashoffset={pathLen * (1 - routeProg)}
        />

        {/* Origin pin */}
        <g transform={`translate(110, 275) scale(${startPin})`}>
          <circle cx="0" cy="0" r="14" fill="#FFFFFF" stroke={accentHex} strokeWidth="5" />
        </g>

        {/* Destination pin */}
        <g transform={`translate(700, 85) scale(${endPin})`}>
          <circle cx="0" cy="0" r="24" fill={`${accentHex}33`} />
          <circle cx="0" cy="0" r="12" fill="#FF2E54" stroke="#FFFFFF" strokeWidth="4" />
        </g>
      </svg>

      <div style={{ fontSize: 36, fontWeight: 800, color: "#FFFFFF", textAlign: "center", lineHeight: 1.15 }}>
        {lines.map((l, i) => (
          <div key={i}>{l}</div>
        ))}
      </div>
    </div>
  );
};

/**
 * 8. X-Ray Cutaway Scanner:
 * Sweeping neon X-ray beam scanning across a device shell to reveal glowing internal circuits/sensors.
 */
export const XrayScannerScene: React.FC<SceneProps> = ({
  chunk,
  accentHex,
  frame,
  fps,
}) => {
  const enter = spring({ frame, fps, config: { damping: 16, stiffness: 120 } });
  const scanY = 60 + ((Math.sin(frame * 0.09) + 1) * 0.5) * 260;
  const lines = splitLines(chunk.text, 24);

  return (
    <div
      style={{
        width: 900,
        padding: "36px 38px",
        borderRadius: 28,
        background: "linear-gradient(160deg, #060C18 0%, #0D1B2A 100%)",
        border: `2px solid ${accentHex}77`,
        boxShadow: `0 28px 80px rgba(0,0,0,0.8), 0 0 40px ${accentHex}28`,
        transform: `scale(${interpolate(enter, [0, 1], [0.95, 1])})`,
        opacity: enter,
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        gap: 18,
      }}
    >
      <div style={{ fontFamily: "monospace", fontSize: 22, letterSpacing: 3, color: accentHex, fontWeight: 800 }}>
        {chunk.eyebrow || "X-RAY // INSIDE SCAN"}
      </div>

      <svg width="820" height="360" viewBox="0 0 820 360" fill="none">
        {/* Outer device casing */}
        <rect x="210" y="34" width="400" height="292" rx="34" fill="rgba(255,255,255,0.04)" stroke="rgba(255,255,255,0.35)" strokeWidth="4" />
        {/* Internal microchip & sensor traces */}
        <rect x="335" y="110" width="150" height="140" rx="18" fill={`${accentHex}22`} stroke={accentHex} strokeWidth="3.5" />
        <circle cx="410" cy="180" r="34" fill="rgba(255,214,0,0.22)" stroke="#FFD600" strokeWidth="3.5" />
        {[130, 160, 190, 220].map((y) => (
          <g key={y}>
            <line x1="245" y1={y} x2="335" y2={y} stroke={accentHex} strokeWidth="3" strokeDasharray="8 6" />
            <line x1="485" y1={y} x2="575" y2={y} stroke={accentHex} strokeWidth="3" strokeDasharray="8 6" />
          </g>
        ))}
        {/* Sweeping X-Ray scan beam */}
        <rect x="180" y={scanY - 14} width="460" height="28" fill={`${accentHex}2A`} />
        <line x1="170" y1={scanY} x2="650" y2={scanY} stroke={accentHex} strokeWidth="5" />
        <circle cx="170" cy={scanY} r="7" fill="#FFFFFF" />
        <circle cx="650" cy={scanY} r="7" fill="#FFFFFF" />
      </svg>

      <div style={{ fontSize: 36, fontWeight: 800, color: "#FFFFFF", textAlign: "center", lineHeight: 1.15 }}>
        {lines.map((l, i) => (
          <div key={i}>{l}</div>
        ))}
      </div>
    </div>
  );
};

/**
 * 9. Split Evolution Timeline:
 * Animated 3-step visual progression (STEP 1 -> STEP 2 -> STEP 3) with glowing connector bar.
 */
export const SplitTimelineScene: React.FC<SceneProps> = ({
  chunk,
  accentHex,
  frame,
  fps,
}) => {
  const prog = interpolate(frame, [4, 42], [0, 1], { extrapolateLeft: "clamp", extrapolateRight: "clamp" });
  const lines = splitLines(chunk.text, 26);
  const steps = [
    { num: "01", title: "INPUT", color: "#94A3B8" },
    { num: "02", title: "PROCESS", color: "#FFD600" },
    { num: "03", title: "OUTPUT", color: accentHex },
  ];

  return (
    <div
      style={{
        width: 900,
        padding: "40px 38px",
        borderRadius: 28,
        background: "linear-gradient(145deg, #0D111C 0%, #161B2E 100%)",
        border: `2px solid ${accentHex}55`,
        boxShadow: "0 28px 80px rgba(0,0,0,0.8)",
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        gap: 28,
      }}
    >
      <div style={{ fontFamily: "monospace", fontSize: 22, letterSpacing: 3, color: accentHex, fontWeight: 800 }}>
        {chunk.eyebrow || "STEP-BY-STEP // FLOW"}
      </div>

      <div style={{ position: "relative", width: "100%", display: "flex", justifyContent: "space-between", alignItems: "center", padding: "18px 24px" }}>
        {/* Animated progress rail */}
        <div style={{ position: "absolute", left: 90, right: 90, top: "50%", height: 6, background: "rgba(255,255,255,0.12)", borderRadius: 4 }} />
        <div style={{ position: "absolute", left: 90, width: `${Math.round(prog * 76)}%`, top: "50%", height: 6, background: accentHex, borderRadius: 4 }} />

        {steps.map((st, idx) => {
          const s = spring({ frame: Math.max(0, frame - idx * 9), fps, config: { damping: 14, stiffness: 150 } });
          return (
            <div
              key={st.num}
              style={{
                position: "relative",
                zIndex: 2,
                width: 210,
                padding: "26px 18px",
                borderRadius: 22,
                background: "#0B0F1A",
                border: `3px solid ${st.color}`,
                transform: `scale(${s})`,
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                gap: 8,
              }}
            >
              <div style={{ fontSize: 44, fontWeight: 900, color: st.color, fontFamily: "monospace" }}>{st.num}</div>
              <div style={{ fontSize: 22, fontWeight: 800, color: "#FFFFFF", letterSpacing: 2 }}>{st.title}</div>
            </div>
          );
        })}
      </div>

      <div style={{ fontSize: 36, fontWeight: 800, color: "#FFFFFF", textAlign: "center", lineHeight: 1.15 }}>
        {lines.map((l, i) => (
          <div key={i}>{l}</div>
        ))}
      </div>
    </div>
  );
};

/**
 * 4. /graph:
 * Smooth animated line chart with live-counting metric header.
 */
export const LiveGraphScene: React.FC<SceneProps> = ({
  chunk,
  accentHex,
  frame,
  fps,
}) => {
  const prog = interpolate(frame, [4, 42], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const enter = spring({ frame, fps, config: { damping: 16, stiffness: 120 } });
  const metric = extractNumberTarget(chunk.highlightMetric, chunk.text);
  const eased = 1 - Math.pow(1 - prog, 3);
  const liveVal = metric.value % 1 === 0 ? Math.round(metric.value * eased) : (metric.value * eased).toFixed(1);
  const pathLen = 760;
  const lines = splitLines(chunk.text, 26);

  return (
    <div
      style={{
        width: 900,
        padding: "36px 40px",
        borderRadius: 28,
        background: "rgba(9, 13, 24, 0.94)",
        border: `2px solid ${accentHex}66`,
        boxShadow: `0 28px 80px rgba(0,0,0,0.75), 0 0 36px ${accentHex}22`,
        transform: `scale(${interpolate(enter, [0, 1], [0.95, 1])})`,
        opacity: enter,
        display: "flex",
        flexDirection: "column",
        gap: 16,
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline" }}>
        <div style={{ fontFamily: "monospace", fontSize: 22, color: "#94A3B8", fontWeight: 700 }}>
          {chunk.eyebrow || "LIVE TELEMETRY // GRAPH"}
        </div>
        <div
          style={{
            fontFamily: "'Montserrat', 'Inter', sans-serif",
            fontSize: 78,
            fontWeight: 900,
            color: accentHex,
            lineHeight: 1,
          }}
        >
          {metric.prefix}
          {liveVal}
          {metric.suffix}
        </div>
      </div>

      <svg width="820" height="300" viewBox="0 0 820 300" fill="none">
        {[60, 130, 200, 270].map((y) => (
          <line key={y} x1="20" y1={y} x2="800" y2={y} stroke="rgba(255,255,255,0.08)" strokeWidth="2" />
        ))}
        <path
          d="M 30 260 C 160 250, 240 220, 360 190 C 490 155, 600 95, 780 42"
          stroke={accentHex}
          strokeWidth="7"
          strokeLinecap="round"
          strokeDasharray={pathLen}
          strokeDashoffset={pathLen * (1 - prog)}
        />
        <circle
          cx={interpolate(prog, [0, 1], [30, 780])}
          cy={interpolate(prog, [0, 1], [260, 42])}
          r="11"
          fill="#FFFFFF"
          stroke={accentHex}
          strokeWidth="5"
        />
      </svg>

      <div style={{ fontSize: 36, fontWeight: 800, color: "#FFFFFF", textAlign: "center", lineHeight: 1.15 }}>
        {lines.map((l, i) => (
          <div key={i}>{l}</div>
        ))}
      </div>
    </div>
  );
};

/**
 * 8. X-Ray Cutaway Scanner:
 * Sweeping neon X-ray beam scanning across a device shell to reveal glowing internal circuits/sensors.
 */
export const XrayScannerScene: React.FC<SceneProps> = ({
  chunk,
  accentHex,
  frame,
  fps,
}) => {
  const enter = spring({ frame, fps, config: { damping: 16, stiffness: 120 } });
  const scanY = 60 + ((Math.sin(frame * 0.09) + 1) * 0.5) * 260;
  const lines = splitLines(chunk.text, 24);

  return (
    <div
      style={{
        width: 900,
        padding: "36px 38px",
        borderRadius: 28,
        background: "linear-gradient(160deg, #060C18 0%, #0D1B2A 100%)",
        border: `2px solid ${accentHex}77`,
        boxShadow: `0 28px 80px rgba(0,0,0,0.8), 0 0 40px ${accentHex}28`,
        transform: `scale(${interpolate(enter, [0, 1], [0.95, 1])})`,
        opacity: enter,
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        gap: 18,
      }}
    >
      <div style={{ fontFamily: "monospace", fontSize: 22, letterSpacing: 3, color: accentHex, fontWeight: 800 }}>
        {chunk.eyebrow || "X-RAY // INSIDE SCAN"}
      </div>

      <svg width="820" height="360" viewBox="0 0 820 360" fill="none">
        {/* Outer device casing */}
        <rect x="210" y="34" width="400" height="292" rx="34" fill="rgba(255,255,255,0.04)" stroke="rgba(255,255,255,0.35)" strokeWidth="4" />
        {/* Internal microchip & sensor traces */}
        <rect x="335" y="110" width="150" height="140" rx="18" fill={`${accentHex}22`} stroke={accentHex} strokeWidth="3.5" />
        <circle cx="410" cy="180" r="34" fill="rgba(255,214,0,0.22)" stroke="#FFD600" strokeWidth="3.5" />
        {[130, 160, 190, 220].map((y) => (
          <g key={y}>
            <line x1="245" y1={y} x2="335" y2={y} stroke={accentHex} strokeWidth="3" strokeDasharray="8 6" />
            <line x1="485" y1={y} x2="575" y2={y} stroke={accentHex} strokeWidth="3" strokeDasharray="8 6" />
          </g>
        ))}
        {/* Sweeping X-Ray scan beam */}
        <rect x="180" y={scanY - 14} width="460" height="28" fill={`${accentHex}2A`} />
        <line x1="170" y1={scanY} x2="650" y2={scanY} stroke={accentHex} strokeWidth="5" />
        <circle cx="170" cy={scanY} r="7" fill="#FFFFFF" />
        <circle cx="650" cy={scanY} r="7" fill="#FFFFFF" />
      </svg>

      <div style={{ fontSize: 36, fontWeight: 800, color: "#FFFFFF", textAlign: "center", lineHeight: 1.15 }}>
        {lines.map((l, i) => (
          <div key={i}>{l}</div>
        ))}
      </div>
    </div>
  );
};

/**
 * 9. Split Evolution Timeline:
 * Animated 3-step visual progression (STEP 1 -> STEP 2 -> STEP 3) with glowing connector bar.
 */
export const SplitTimelineScene: React.FC<SceneProps> = ({
  chunk,
  accentHex,
  frame,
  fps,
}) => {
  const prog = interpolate(frame, [4, 42], [0, 1], { extrapolateLeft: "clamp", extrapolateRight: "clamp" });
  const lines = splitLines(chunk.text, 26);
  const steps = [
    { num: "01", title: "INPUT", color: "#94A3B8" },
    { num: "02", title: "PROCESS", color: "#FFD600" },
    { num: "03", title: "OUTPUT", color: accentHex },
  ];

  return (
    <div
      style={{
        width: 900,
        padding: "40px 38px",
        borderRadius: 28,
        background: "linear-gradient(145deg, #0D111C 0%, #161B2E 100%)",
        border: `2px solid ${accentHex}55`,
        boxShadow: "0 28px 80px rgba(0,0,0,0.8)",
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        gap: 28,
      }}
    >
      <div style={{ fontFamily: "monospace", fontSize: 22, letterSpacing: 3, color: accentHex, fontWeight: 800 }}>
        {chunk.eyebrow || "STEP-BY-STEP // FLOW"}
      </div>

      <div style={{ position: "relative", width: "100%", display: "flex", justifyContent: "space-between", alignItems: "center", padding: "18px 24px" }}>
        {/* Animated progress rail */}
        <div style={{ position: "absolute", left: 90, right: 90, top: "50%", height: 6, background: "rgba(255,255,255,0.12)", borderRadius: 4 }} />
        <div style={{ position: "absolute", left: 90, width: `${Math.round(prog * 76)}%`, top: "50%", height: 6, background: accentHex, borderRadius: 4 }} />

        {steps.map((st, idx) => {
          const s = spring({ frame: Math.max(0, frame - idx * 9), fps, config: { damping: 14, stiffness: 150 } });
          return (
            <div
              key={st.num}
              style={{
                position: "relative",
                zIndex: 2,
                width: 210,
                padding: "26px 18px",
                borderRadius: 22,
                background: "#0B0F1A",
                border: `3px solid ${st.color}`,
                transform: `scale(${s})`,
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                gap: 8,
              }}
            >
              <div style={{ fontSize: 44, fontWeight: 900, color: st.color, fontFamily: "monospace" }}>{st.num}</div>
              <div style={{ fontSize: 22, fontWeight: 800, color: "#FFFFFF", letterSpacing: 2 }}>{st.title}</div>
            </div>
          );
        })}
      </div>

      <div style={{ fontSize: 36, fontWeight: 800, color: "#FFFFFF", textAlign: "center", lineHeight: 1.15 }}>
        {lines.map((l, i) => (
          <div key={i}>{l}</div>
        ))}
      </div>
    </div>
  );
};

/**
 * 8. X-Ray Cutaway Scanner:
 * Sweeping neon X-ray beam scanning across a device shell to reveal glowing internal circuits/sensors.
 */
export const XrayScannerScene: React.FC<SceneProps> = ({
  chunk,
  accentHex,
  frame,
  fps,
}) => {
  const enter = spring({ frame, fps, config: { damping: 16, stiffness: 120 } });
  const scanY = 60 + ((Math.sin(frame * 0.09) + 1) * 0.5) * 260;
  const lines = splitLines(chunk.text, 24);

  return (
    <div
      style={{
        width: 900,
        padding: "36px 38px",
        borderRadius: 28,
        background: "linear-gradient(160deg, #060C18 0%, #0D1B2A 100%)",
        border: `2px solid ${accentHex}77`,
        boxShadow: `0 28px 80px rgba(0,0,0,0.8), 0 0 40px ${accentHex}28`,
        transform: `scale(${interpolate(enter, [0, 1], [0.95, 1])})`,
        opacity: enter,
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        gap: 18,
      }}
    >
      <div style={{ fontFamily: "monospace", fontSize: 22, letterSpacing: 3, color: accentHex, fontWeight: 800 }}>
        {chunk.eyebrow || "X-RAY // INSIDE SCAN"}
      </div>

      <svg width="820" height="360" viewBox="0 0 820 360" fill="none">
        {/* Outer device casing */}
        <rect x="210" y="34" width="400" height="292" rx="34" fill="rgba(255,255,255,0.04)" stroke="rgba(255,255,255,0.35)" strokeWidth="4" />
        {/* Internal microchip & sensor traces */}
        <rect x="335" y="110" width="150" height="140" rx="18" fill={`${accentHex}22`} stroke={accentHex} strokeWidth="3.5" />
        <circle cx="410" cy="180" r="34" fill="rgba(255,214,0,0.22)" stroke="#FFD600" strokeWidth="3.5" />
        {[130, 160, 190, 220].map((y) => (
          <g key={y}>
            <line x1="245" y1={y} x2="335" y2={y} stroke={accentHex} strokeWidth="3" strokeDasharray="8 6" />
            <line x1="485" y1={y} x2="575" y2={y} stroke={accentHex} strokeWidth="3" strokeDasharray="8 6" />
          </g>
        ))}
        {/* Sweeping X-Ray scan beam */}
        <rect x="180" y={scanY - 14} width="460" height="28" fill={`${accentHex}2A`} />
        <line x1="170" y1={scanY} x2="650" y2={scanY} stroke={accentHex} strokeWidth="5" />
        <circle cx="170" cy={scanY} r="7" fill="#FFFFFF" />
        <circle cx="650" cy={scanY} r="7" fill="#FFFFFF" />
      </svg>

      <div style={{ fontSize: 36, fontWeight: 800, color: "#FFFFFF", textAlign: "center", lineHeight: 1.15 }}>
        {lines.map((l, i) => (
          <div key={i}>{l}</div>
        ))}
      </div>
    </div>
  );
};

/**
 * 9. Split Evolution Timeline:
 * Animated 3-step visual progression (STEP 1 -> STEP 2 -> STEP 3) with glowing connector bar.
 */
export const SplitTimelineScene: React.FC<SceneProps> = ({
  chunk,
  accentHex,
  frame,
  fps,
}) => {
  const prog = interpolate(frame, [4, 42], [0, 1], { extrapolateLeft: "clamp", extrapolateRight: "clamp" });
  const lines = splitLines(chunk.text, 26);
  const steps = [
    { num: "01", title: "INPUT", color: "#94A3B8" },
    { num: "02", title: "PROCESS", color: "#FFD600" },
    { num: "03", title: "OUTPUT", color: accentHex },
  ];

  return (
    <div
      style={{
        width: 900,
        padding: "40px 38px",
        borderRadius: 28,
        background: "linear-gradient(145deg, #0D111C 0%, #161B2E 100%)",
        border: `2px solid ${accentHex}55`,
        boxShadow: "0 28px 80px rgba(0,0,0,0.8)",
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        gap: 28,
      }}
    >
      <div style={{ fontFamily: "monospace", fontSize: 22, letterSpacing: 3, color: accentHex, fontWeight: 800 }}>
        {chunk.eyebrow || "STEP-BY-STEP // FLOW"}
      </div>

      <div style={{ position: "relative", width: "100%", display: "flex", justifyContent: "space-between", alignItems: "center", padding: "18px 24px" }}>
        {/* Animated progress rail */}
        <div style={{ position: "absolute", left: 90, right: 90, top: "50%", height: 6, background: "rgba(255,255,255,0.12)", borderRadius: 4 }} />
        <div style={{ position: "absolute", left: 90, width: `${Math.round(prog * 76)}%`, top: "50%", height: 6, background: accentHex, borderRadius: 4 }} />

        {steps.map((st, idx) => {
          const s = spring({ frame: Math.max(0, frame - idx * 9), fps, config: { damping: 14, stiffness: 150 } });
          return (
            <div
              key={st.num}
              style={{
                position: "relative",
                zIndex: 2,
                width: 210,
                padding: "26px 18px",
                borderRadius: 22,
                background: "#0B0F1A",
                border: `3px solid ${st.color}`,
                transform: `scale(${s})`,
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                gap: 8,
              }}
            >
              <div style={{ fontSize: 44, fontWeight: 900, color: st.color, fontFamily: "monospace" }}>{st.num}</div>
              <div style={{ fontSize: 22, fontWeight: 800, color: "#FFFFFF", letterSpacing: 2 }}>{st.title}</div>
            </div>
          );
        })}
      </div>

      <div style={{ fontSize: 36, fontWeight: 800, color: "#FFFFFF", textAlign: "center", lineHeight: 1.15 }}>
        {lines.map((l, i) => (
          <div key={i}>{l}</div>
        ))}
      </div>
    </div>
  );
};

/**
 * 5. /stick-figure & /zach-d-films explainer:
 * Clean animated vector stick-figure reacting to a tech concept with impact rings.
 */
export const StickFigureScene: React.FC<SceneProps> = ({
  chunk,
  accentHex,
  frame,
  fps,
}) => {
  const enter = spring({ frame, fps, config: { damping: 14, stiffness: 130 } });
  const wave = Math.sin(frame * 0.22) * 16;
  const pulse = 1 + Math.sin(frame * 0.18) * 0.08;
  const lines = splitLines(chunk.text, 26);

  return (
    <div
      style={{
        width: 880,
        padding: "36px 40px",
        borderRadius: 28,
        background: "#0A0C12",
        border: "2px solid rgba(255,255,255,0.2)",
        boxShadow: "0 28px 80px rgba(0,0,0,0.8)",
        opacity: enter,
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        gap: 20,
      }}
    >
      <div style={{ fontFamily: "monospace", fontSize: 22, color: accentHex, fontWeight: 700, letterSpacing: 2 }}>
        {chunk.eyebrow || "EXPLAINER // WHAT IF"}
      </div>

      <svg width="760" height="330" viewBox="0 0 760 330" fill="none">
        {/* Ground line */}
        <line x1="80" y1="290" x2="680" y2="290" stroke="rgba(255,255,255,0.3)" strokeWidth="3" />

        {/* Stick figure on left */}
        <g transform="translate(220, 120)">
          <circle cx="0" cy="0" r="28" stroke="#FFFFFF" strokeWidth="6" />
          <line x1="0" y1="28" x2="0" y2="112" stroke="#FFFFFF" strokeWidth="6" strokeLinecap="round" />
          {/* Left arm */}
          <line x1="0" y1="52" x2="-46" y2="92" stroke="#FFFFFF" strokeWidth="6" strokeLinecap="round" />
          {/* Pointing animated right arm */}
          <line x1="0" y1="52" x2="64" y2={34 + wave} stroke="#FFFFFF" strokeWidth="6" strokeLinecap="round" />
          {/* Legs */}
          <line x1="0" y1="112" x2="-34" y2="170" stroke="#FFFFFF" strokeWidth="6" strokeLinecap="round" />
          <line x1="0" y1="112" x2="34" y2="170" stroke="#FFFFFF" strokeWidth="6" strokeLinecap="round" />
        </g>

        {/* Idea / Tech node on right with kinetic impact rings */}
        <g transform={`translate(520, 145) scale(${pulse})`}>
          <circle cx="0" cy="0" r="78" stroke={`${accentHex}44`} strokeWidth="3" strokeDasharray="10 8" />
          <circle cx="0" cy="0" r="52" fill={`${accentHex}22`} stroke={accentHex} strokeWidth="5" />
          <path d="M -12 8 L 0 -22 L 16 -2 L 4 24 Z" fill="#FFD600" />
        </g>
      </svg>

      <div style={{ fontSize: 38, fontWeight: 800, color: "#FFFFFF", textAlign: "center", lineHeight: 1.15 }}>
        {lines.map((l, i) => (
          <div key={i}>{l}</div>
        ))}
      </div>
    </div>
  );
};

/**
 * 6. /kurzgesagt:
 * Bold flat-vector cosmic geometric explainer with orbiting satellites & high-contrast rings.
 */
export const KurzgesagtScene: React.FC<SceneProps> = ({
  chunk,
  accentHex,
  frame,
  fps,
}) => {
  const enter = spring({ frame, fps, config: { damping: 15, stiffness: 110 } });
  const angle = frame * 0.05;
  const satX = 410 + Math.cos(angle) * 190;
  const satY = 175 + Math.sin(angle) * 85;
  const lines = splitLines(chunk.text, 26);

  return (
    <div
      style={{
        width: 900,
        padding: "36px 40px",
        borderRadius: 32,
        background: "linear-gradient(145deg, #0D1B3E 0%, #1B103A 100%)",
        border: `3px solid ${accentHex}77`,
        boxShadow: "0 28px 80px rgba(0,0,0,0.75)",
        transform: `scale(${interpolate(enter, [0, 1], [0.94, 1])})`,
        opacity: enter,
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        gap: 18,
      }}
    >
      <div style={{ fontFamily: "'Montserrat', sans-serif", fontSize: 22, color: "#FFD600", fontWeight: 800, letterSpacing: 3 }}>
        {chunk.eyebrow || "DEEP DIVE // SCALE"}
      </div>

      <svg width="820" height="350" viewBox="0 0 820 350" fill="none">
        {/* Stars */}
        {[
          [90, 60], [180, 290], [670, 75], [730, 240], [310, 45], [560, 300],
        ].map(([x, y], i) => (
          <circle key={i} cx={x} cy={y} r={i % 2 === 0 ? 4 : 6} fill="#FFFFFF" opacity="0.7" />
        ))}

        {/* Orbit ring */}
        <ellipse cx="410" cy="175" rx="190" ry="85" stroke="rgba(255,255,255,0.28)" strokeWidth="3" strokeDasharray="12 10" />

        {/* Central flat-vector planet/core */}
        <circle cx="410" cy="175" r="88" fill={accentHex} />
        <path d="M 355 120 A 88 88 0 0 1 498 175 A 88 88 0 0 1 410 263" fill="rgba(0,0,0,0.18)" />
        <circle cx="385" cy="150" r="18" fill="rgba(255,255,255,0.25)" />
        <circle cx="440" cy="200" r="12" fill="rgba(255,255,255,0.2)" />

        {/* Orbiting satellite */}
        <circle cx={satX} cy={satY} r="20" fill="#FFD600" stroke="#FFFFFF" strokeWidth="4" />
      </svg>

      <div style={{ fontSize: 38, fontWeight: 900, color: "#FFFFFF", textAlign: "center", lineHeight: 1.15 }}>
        {lines.map((l, i) => (
          <div key={i}>{l}</div>
        ))}
      </div>
    </div>
  );
};

/**
 * 7. Pivot & Pinion style 3D CAD Mechanism:
 * Interlocking color-coded meshing gears + linear rack/piston + technical CAD leader lines.
 */
function buildGearPath(teeth: number, outerR: number, innerR: number): string {
  const pts: string[] = [];
  const step = (Math.PI * 2) / (teeth * 2);
  for (let i = 0; i < teeth * 2; i++) {
    const a1 = i * step;
    const a2 = a1 + step * 0.55;
    const r = i % 2 === 0 ? outerR : innerR;
    pts.push(`${i === 0 ? "M" : "L"} ${(Math.cos(a1) * r).toFixed(1)} ${(Math.sin(a1) * r).toFixed(1)}`);
    pts.push(`L ${(Math.cos(a2) * r).toFixed(1)} ${(Math.sin(a2) * r).toFixed(1)}`);
  }
  return pts.join(" ") + " Z";
}

export const CadMechanismScene: React.FC<SceneProps> = ({
  chunk,
  accentHex,
  frame,
  fps,
}) => {
  const enter = spring({ frame, fps, config: { damping: 16, stiffness: 115 } });
  const driverAngle = frame * 2.4;
  const pinionAngle = -driverAngle * 1.5 + 15; // 12-tooth driver : 8-tooth pinion exact mesh ratio
  const pistonShift = Math.sin((frame * 2.4 * Math.PI) / 180) * 34;
  const lines = splitLines(chunk.text, 24);
  const driverPath = buildGearPath(12, 92, 72);
  const pinionPath = buildGearPath(8, 62, 46);

  return (
    <div
      style={{
        width: 900,
        padding: "36px 38px",
        borderRadius: 28,
        background: "linear-gradient(150deg, #0B101B 0%, #121A2B 100%)",
        border: `2px solid ${accentHex}66`,
        boxShadow: `0 28px 80px rgba(0,0,0,0.8), 0 0 36px ${accentHex}22`,
        transform: `scale(${interpolate(enter, [0, 1], [0.95, 1])})`,
        opacity: enter,
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        gap: 18,
      }}
    >
      <div
        style={{
          fontFamily: "monospace",
          fontSize: 22,
          letterSpacing: 3,
          color: accentHex,
          fontWeight: 800,
        }}
      >
        {chunk.eyebrow || "3D CAD // MECHANISM"}
      </div>

      <svg width="820" height="380" viewBox="0 0 820 380" fill="none">
        {/* Blueprint grid */}
        {[80, 180, 280, 380, 480, 580, 680].map((x) => (
          <line key={x} x1={x} y1="20" x2={x} y2="360" stroke="rgba(255,255,255,0.06)" strokeWidth="1.5" />
        ))}
        {[70, 150, 230, 310].map((y) => (
          <line key={y} x1="30" y1={y} x2="790" y2={y} stroke="rgba(255,255,255,0.06)" strokeWidth="1.5" />
        ))}

        {/* Driver gear (Cyan) */}
        <g transform={`translate(245, 200) rotate(${driverAngle.toFixed(1)})`}>
          <path d={driverPath} fill={`${accentHex}2E`} stroke={accentHex} strokeWidth="4" />
          <circle cx="0" cy="0" r="34" fill="#0B101B" stroke={accentHex} strokeWidth="4" />
          <circle cx="0" cy="0" r="10" fill="#FFFFFF" />
        </g>

        {/* Driven pinion gear (Amber) */}
        <g transform={`translate(384, 200) rotate(${pinionAngle.toFixed(1)})`}>
          <path d={pinionPath} fill="rgba(255,183,0,0.28)" stroke="#FFB700" strokeWidth="4" />
          <circle cx="0" cy="0" r="22" fill="#0B101B" stroke="#FFB700" strokeWidth="4" />
          <circle cx="0" cy="0" r="7" fill="#FFFFFF" />
        </g>

        {/* Connecting rod + linear output piston (Violet/White) */}
        <line
          x1="384"
          y1="200"
          x2={550 + pistonShift}
          y2="200"
          stroke="#E2E8F0"
          strokeWidth="8"
          strokeLinecap="round"
        />
        <rect
          x={548 + pistonShift}
          y="164"
          width="110"
          height="72"
          rx="14"
          fill="rgba(168,85,247,0.3)"
          stroke="#A855F7"
          strokeWidth="4"
        />
        <rect
          x="520"
          y="150"
          width="210"
          height="100"
          rx="18"
          stroke="rgba(255,255,255,0.25)"
          strokeWidth="2.5"
          strokeDasharray="8 6"
        />

        {/* CAD Leader lines & labels */}
        <polyline points="245,105 245,62 120,62" stroke={accentHex} strokeWidth="2.5" strokeDasharray="5 4" />
        <text x="55" y="54" fill={accentHex} fontSize="18" fontWeight="800" fontFamily="monospace">INPUT DRIVE</text>

        <polyline points="384,135 384,62 470,62" stroke="#FFB700" strokeWidth="2.5" strokeDasharray="5 4" />
        <text x="478" y="68" fill="#FFB700" fontSize="18" fontWeight="800" fontFamily="monospace">PINION 1.5X</text>

        <polyline points="625,252 625,318 710,318" stroke="#A855F7" strokeWidth="2.5" strokeDasharray="5 4" />
        <text x="515" y="346" fill="#E9D5FF" fontSize="18" fontWeight="800" fontFamily="monospace">LINEAR OUTPUT</text>
      </svg>

      <div style={{ fontSize: 36, fontWeight: 800, color: "#FFFFFF", textAlign: "center", lineHeight: 1.15 }}>
        {lines.map((l, i) => (
          <div key={i}>{l}</div>
        ))}
      </div>
    </div>
  );
};

/**
 * 8. X-Ray Cutaway Scanner:
 * Sweeping neon X-ray beam scanning across a device shell to reveal glowing internal circuits/sensors.
 */
export const XrayScannerScene: React.FC<SceneProps> = ({
  chunk,
  accentHex,
  frame,
  fps,
}) => {
  const enter = spring({ frame, fps, config: { damping: 16, stiffness: 120 } });
  const scanY = 60 + ((Math.sin(frame * 0.09) + 1) * 0.5) * 260;
  const lines = splitLines(chunk.text, 24);

  return (
    <div
      style={{
        width: 900,
        padding: "36px 38px",
        borderRadius: 28,
        background: "linear-gradient(160deg, #060C18 0%, #0D1B2A 100%)",
        border: `2px solid ${accentHex}77`,
        boxShadow: `0 28px 80px rgba(0,0,0,0.8), 0 0 40px ${accentHex}28`,
        transform: `scale(${interpolate(enter, [0, 1], [0.95, 1])})`,
        opacity: enter,
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        gap: 18,
      }}
    >
      <div style={{ fontFamily: "monospace", fontSize: 22, letterSpacing: 3, color: accentHex, fontWeight: 800 }}>
        {chunk.eyebrow || "X-RAY // INSIDE SCAN"}
      </div>

      <svg width="820" height="360" viewBox="0 0 820 360" fill="none">
        {/* Outer device casing */}
        <rect x="210" y="34" width="400" height="292" rx="34" fill="rgba(255,255,255,0.04)" stroke="rgba(255,255,255,0.35)" strokeWidth="4" />
        {/* Internal microchip & sensor traces */}
        <rect x="335" y="110" width="150" height="140" rx="18" fill={`${accentHex}22`} stroke={accentHex} strokeWidth="3.5" />
        <circle cx="410" cy="180" r="34" fill="rgba(255,214,0,0.22)" stroke="#FFD600" strokeWidth="3.5" />
        {[130, 160, 190, 220].map((y) => (
          <g key={y}>
            <line x1="245" y1={y} x2="335" y2={y} stroke={accentHex} strokeWidth="3" strokeDasharray="8 6" />
            <line x1="485" y1={y} x2="575" y2={y} stroke={accentHex} strokeWidth="3" strokeDasharray="8 6" />
          </g>
        ))}
        {/* Sweeping X-Ray scan beam */}
        <rect x="180" y={scanY - 14} width="460" height="28" fill={`${accentHex}2A`} />
        <line x1="170" y1={scanY} x2="650" y2={scanY} stroke={accentHex} strokeWidth="5" />
        <circle cx="170" cy={scanY} r="7" fill="#FFFFFF" />
        <circle cx="650" cy={scanY} r="7" fill="#FFFFFF" />
      </svg>

      <div style={{ fontSize: 36, fontWeight: 800, color: "#FFFFFF", textAlign: "center", lineHeight: 1.15 }}>
        {lines.map((l, i) => (
          <div key={i}>{l}</div>
        ))}
      </div>
    </div>
  );
};

/**
 * 9. Split Evolution Timeline:
 * Animated 3-step visual progression (STEP 1 -> STEP 2 -> STEP 3) with glowing connector bar.
 */
export const SplitTimelineScene: React.FC<SceneProps> = ({
  chunk,
  accentHex,
  frame,
  fps,
}) => {
  const prog = interpolate(frame, [4, 42], [0, 1], { extrapolateLeft: "clamp", extrapolateRight: "clamp" });
  const lines = splitLines(chunk.text, 26);
  const steps = [
    { num: "01", title: "INPUT", color: "#94A3B8" },
    { num: "02", title: "PROCESS", color: "#FFD600" },
    { num: "03", title: "OUTPUT", color: accentHex },
  ];

  return (
    <div
      style={{
        width: 900,
        padding: "40px 38px",
        borderRadius: 28,
        background: "linear-gradient(145deg, #0D111C 0%, #161B2E 100%)",
        border: `2px solid ${accentHex}55`,
        boxShadow: "0 28px 80px rgba(0,0,0,0.8)",
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        gap: 28,
      }}
    >
      <div style={{ fontFamily: "monospace", fontSize: 22, letterSpacing: 3, color: accentHex, fontWeight: 800 }}>
        {chunk.eyebrow || "STEP-BY-STEP // FLOW"}
      </div>

      <div style={{ position: "relative", width: "100%", display: "flex", justifyContent: "space-between", alignItems: "center", padding: "18px 24px" }}>
        {/* Animated progress rail */}
        <div style={{ position: "absolute", left: 90, right: 90, top: "50%", height: 6, background: "rgba(255,255,255,0.12)", borderRadius: 4 }} />
        <div style={{ position: "absolute", left: 90, width: `${Math.round(prog * 76)}%`, top: "50%", height: 6, background: accentHex, borderRadius: 4 }} />

        {steps.map((st, idx) => {
          const s = spring({ frame: Math.max(0, frame - idx * 9), fps, config: { damping: 14, stiffness: 150 } });
          return (
            <div
              key={st.num}
              style={{
                position: "relative",
                zIndex: 2,
                width: 210,
                padding: "26px 18px",
                borderRadius: 22,
                background: "#0B0F1A",
                border: `3px solid ${st.color}`,
                transform: `scale(${s})`,
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                gap: 8,
              }}
            >
              <div style={{ fontSize: 44, fontWeight: 900, color: st.color, fontFamily: "monospace" }}>{st.num}</div>
              <div style={{ fontSize: 22, fontWeight: 800, color: "#FFFFFF", letterSpacing: 2 }}>{st.title}</div>
            </div>
          );
        })}
      </div>

      <div style={{ fontSize: 36, fontWeight: 800, color: "#FFFFFF", textAlign: "center", lineHeight: 1.15 }}>
        {lines.map((l, i) => (
          <div key={i}>{l}</div>
        ))}
      </div>
    </div>
  );
};
