import React from "react";
import { AbsoluteFill, Img, staticFile } from "remotion";

export type ThumbnailArchetype =
  | "split_vs"
  | "ui_alert"
  | "hero_stat"
  | "creator_evidence"
  | "dan_koe_minimal";

export type ThumbnailVariantStyle = "authority" | "curiosity" | "urgency";

export type ThumbnailStudioProps = {
  width: number;
  height: number;
  hookText: string;
  eyebrowText?: string;
  archetype: ThumbnailArchetype;
  variantStyle: ThumbnailVariantStyle;
  accentHex: string;
  secondaryHex: string;
  heroStat?: string;
  leftLabel?: string;
  rightLabel?: string;
  codeSnippet?: string;
  bgImageSrc?: string | null;
  avatarSrc?: string | null;
  evidenceSrc?: string | null;
}

const STYLE_PALETTES: Record<
  ThumbnailVariantStyle,
  { glow: string; badgeBg: string; badgeText: string; highlight: string }
> = {
  authority: {
    glow: "#00E5FF",
    badgeBg: "rgba(0, 229, 255, 0.16)",
    badgeText: "#00E5FF",
    highlight: "#FFD600",
  },
  curiosity: {
    glow: "#A855F7",
    badgeBg: "rgba(168, 85, 247, 0.22)",
    badgeText: "#E9D5FF",
    highlight: "#00FF9D",
  },
  urgency: {
    glow: "#FF2E54",
    badgeBg: "rgba(255, 46, 84, 0.24)",
    badgeText: "#FF6B81",
    highlight: "#FFE600",
  },
};

function resolveAsset(src?: string | null): string | null {
  if (!src) return null;
  if (src.startsWith("http://") || src.startsWith("https://") || src.startsWith("data:")) {
    return src;
  }
  return staticFile(src);
}

const HookHeadline: React.FC<{
  text: string;
  highlightHex: string;
  isVertical: boolean;
  align?: "left" | "center";
}> = ({ text, highlightHex, isVertical, align = "left" }) => {
  const lines = (text || "AI BREAKTHROUGH")
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean)
    .slice(0, 3);

  const fontSize = isVertical
    ? lines.length >= 3
      ? 86
      : 102
    : lines.length >= 3
      ? 84
      : 98;

  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        alignItems: align === "center" ? "center" : "flex-start",
        textAlign: align,
        gap: isVertical ? 10 : 6,
      }}
    >
      {lines.map((line, idx) => {
        const isAccentLine = idx === lines.length - 1 && lines.length > 1;
        return (
          <div
            key={idx}
            style={{
              fontFamily:
                "'Montserrat', 'Inter', 'Arial Black', system-ui, sans-serif",
              fontWeight: 900,
              fontSize,
              lineHeight: 0.96,
              letterSpacing: "-0.03em",
              textTransform: "uppercase",
              color: isAccentLine ? highlightHex : "#FFFFFF",
              WebkitTextStroke: isVertical ? "3px #05070D" : "3px #05070D",
              textShadow: isAccentLine
                ? `0 8px 32px ${highlightHex}66, 0 6px 0 #05070D`
                : "0 10px 30px rgba(0,0,0,0.95), 0 6px 0 #05070D",
            }}
          >
            {line}
          </div>
        );
      })}
    </div>
  );
};

const AvatarCutout: React.FC<{
  src: string | null;
  glowHex: string;
  style?: React.CSSProperties;
}> = ({ src, glowHex, style }) => {
  if (!src) return null;
  return (
    <div
      style={{
        position: "relative",
        display: "flex",
        alignItems: "flex-end",
        justifyContent: "center",
        ...style,
      }}
    >
      <div
        style={{
          position: "absolute",
          inset: "8% 10% 0% 10%",
          borderRadius: "50%",
          background: `radial-gradient(circle, ${glowHex}55 0%, transparent 70%)`,
          filter: "blur(26px)",
        }}
      />
      <Img
        src={src}
        style={{
          width: "100%",
          height: "100%",
          objectFit: "contain",
          objectPosition: "bottom center",
          filter: `drop-shadow(0 0 14px ${glowHex}88) drop-shadow(0 18px 36px rgba(0,0,0,0.9))`,
        }}
      />
    </div>
  );
};

const NeonArrowSvg: React.FC<{ color: string; flip?: boolean }> = ({
  color,
  flip = false,
}) => (
  <svg
    width="150"
    height="90"
    viewBox="0 0 150 90"
    fill="none"
    style={{
      transform: flip ? "scaleX(-1)" : undefined,
      filter: `drop-shadow(0 0 12px ${color})`,
    }}
  >
    <path
      d="M12 72 C 45 20, 92 16, 132 34"
      stroke={color}
      strokeWidth="9"
      strokeLinecap="round"
    />
    <path
      d="M112 14 L138 36 L108 50"
      stroke={color}
      strokeWidth="9"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
  </svg>
);

export const ThumbnailStudio: React.FC<ThumbnailStudioProps> = (props) => {
  const {
    width,
    height,
    hookText,
    eyebrowText = "AI UPDATE",
    archetype,
    variantStyle,
    accentHex,
    secondaryHex,
    heroStat = "10X",
    leftLabel = "OLD WAY",
    rightLabel = "NEW AI",
    codeSnippet = "status: 404 -> FIXED\nlatency: -84% (12ms)\ncost: $0.00 / run",
    bgImageSrc,
    avatarSrc,
    evidenceSrc,
  } = props;

  const isVertical = height > width;
  const palette = STYLE_PALETTES[variantStyle] || STYLE_PALETTES.authority;
  const primaryGlow = accentHex || palette.glow;
  const resolvedBg = resolveAsset(bgImageSrc);
  const resolvedAvatar = resolveAsset(avatarSrc);
  const resolvedEvidence = resolveAsset(evidenceSrc);

  return (
    <AbsoluteFill
      style={{
        backgroundColor: "#06080F",
        overflow: "hidden",
        fontFamily: "'Inter', system-ui, sans-serif",
      }}
    >
      {/* 1. Background image or procedural dark studio backdrop */}
      {resolvedBg ? (
        <Img
          src={resolvedBg}
          style={{
            position: "absolute",
            inset: 0,
            width: "100%",
            height: "100%",
            objectFit: "cover",
            opacity: 0.48,
            transform: "scale(1.04)",
          }}
        />
      ) : null}

      {/* Atmospheric radial color contrast */}
      <div
        style={{
          position: "absolute",
          inset: 0,
          background: isVertical
            ? `radial-gradient(circle at 75% 28%, ${primaryGlow}44 0%, transparent 48%),
               radial-gradient(circle at 20% 72%, ${secondaryHex}33 0%, transparent 50%),
               linear-gradient(180deg, rgba(6,8,15,0.88) 0%, rgba(6,8,15,0.62) 45%, rgba(6,8,15,0.95) 100%)`
            : `radial-gradient(circle at 76% 44%, ${primaryGlow}44 0%, transparent 46%),
               radial-gradient(circle at 18% 82%, ${secondaryHex}2e 0%, transparent 45%),
               linear-gradient(95deg, rgba(6,8,15,0.96) 0%, rgba(6,8,15,0.84) 48%, rgba(6,8,15,0.45) 100%)`,
        }}
      />

      {/* Subtle cyber grid */}
      <div
        style={{
          position: "absolute",
          inset: 0,
          backgroundImage: `linear-gradient(rgba(255,255,255,0.035) 1px, transparent 1px),
                            linear-gradient(90deg, rgba(255,255,255,0.035) 1px, transparent 1px)`,
          backgroundSize: "56px 56px",
          opacity: 0.55,
        }}
      />

      {/* 2. Archetype-specific High-CTR Layout */}
      {archetype === "split_vs" ? (
        <AbsoluteFill>
          {/* Split tint panels */}
          <div
            style={{
              position: "absolute",
              inset: 0,
              display: "flex",
              flexDirection: isVertical ? "column" : "row",
            }}
          >
            <div
              style={{
                flex: 1,
                background:
                  "linear-gradient(135deg, rgba(255,46,84,0.22), rgba(10,12,20,0.75))",
                borderRight: isVertical ? "none" : "4px solid rgba(255,255,255,0.22)",
                borderBottom: isVertical ? "4px solid rgba(255,255,255,0.22)" : "none",
                display: "flex",
                flexDirection: "column",
                justifyContent: "flex-end",
                padding: isVertical ? "150px 56px 90px" : "48px 56px 76px",
              }}
            >
              <div
                style={{
                  fontSize: 28,
                  fontWeight: 800,
                  color: "#FF6B81",
                  letterSpacing: "0.08em",
                  marginBottom: 10,
                }}
              >
                BEFORE
              </div>
              <div
                style={{
                  fontSize: isVertical ? 64 : 68,
                  fontWeight: 900,
                  color: "#FFFFFF",
                  textShadow: "0 6px 20px rgba(0,0,0,0.8)",
                }}
              >
                {leftLabel}
              </div>
            </div>
            <div
              style={{
                flex: 1,
                background: `linear-gradient(135deg, ${primaryGlow}28, rgba(10,12,20,0.75))`,
                display: "flex",
                flexDirection: "column",
                justifyContent: "flex-end",
                alignItems: isVertical ? "flex-start" : "flex-end",
                padding: isVertical ? "90px 56px 260px" : "48px 56px 76px",
              }}
            >
              <div
                style={{
                  fontSize: 28,
                  fontWeight: 800,
                  color: palette.highlight,
                  letterSpacing: "0.08em",
                  marginBottom: 10,
                }}
              >
                AFTER
              </div>
              <div
                style={{
                  fontSize: isVertical ? 64 : 68,
                  fontWeight: 900,
                  color: "#FFFFFF",
                  textShadow: `0 0 24px ${primaryGlow}66`,
                }}
              >
                {rightLabel}
              </div>
            </div>
          </div>

          {/* Center VS badge */}
          <div
            style={{
              position: "absolute",
              left: "50%",
              top: isVertical ? "50%" : "58%",
              transform: "translate(-50%, -50%)",
              width: 112,
              height: 112,
              borderRadius: "50%",
              background: "linear-gradient(135deg, #FF2E54, #FFB300)",
              border: "5px solid #FFFFFF",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              fontSize: 42,
              fontWeight: 900,
              color: "#FFFFFF",
              boxShadow: "0 0 40px rgba(255,46,84,0.75)",
            }}
          >
            VS
          </div>

          {/* Top Hook Overlay */}
          <div
            style={{
              position: "absolute",
              top: isVertical ? 140 : 42,
              left: 56,
              right: 56,
              display: "flex",
              flexDirection: "column",
              alignItems: "center",
            }}
          >
            <HookHeadline
              text={hookText}
              highlightHex={palette.highlight}
              isVertical={isVertical}
              align="center"
            />
          </div>
        </AbsoluteFill>
      ) : archetype === "ui_alert" ? (
        <AbsoluteFill>
          {/* Left / Top Hook */}
          <div
            style={{
              position: "absolute",
              top: isVertical ? 150 : 64,
              left: isVertical ? 60 : 64,
              width: isVertical ? width - 120 : 610,
              zIndex: 4,
            }}
          >
            <div
              style={{
                display: "inline-flex",
                padding: "10px 20px",
                borderRadius: 999,
                background: palette.badgeBg,
                border: `2px solid ${primaryGlow}`,
                color: palette.badgeText,
                fontSize: 22,
                fontWeight: 800,
                letterSpacing: "0.08em",
                textTransform: "uppercase",
                marginBottom: 22,
              }}
            >
              {eyebrowText}
            </div>
            <HookHeadline
              text={hookText}
              highlightHex={palette.highlight}
              isVertical={isVertical}
            />
            <div style={{ marginTop: 18 }}>
              <NeonArrowSvg color={palette.highlight} />
            </div>
          </div>

          {/* Glassmorphic UI / Terminal Alert Card */}
          <div
            style={{
              position: "absolute",
              right: isVertical ? 64 : 58,
              top: isVertical ? 760 : 90,
              width: isVertical ? width - 128 : 540,
              borderRadius: 24,
              background: "rgba(13, 18, 30, 0.86)",
              backdropFilter: "blur(18px)",
              border: `2px solid ${primaryGlow}88`,
              boxShadow: `0 24px 70px rgba(0,0,0,0.85), 0 0 40px ${primaryGlow}33`,
              transform: isVertical ? "rotate(-1.5deg)" : "rotate(2.2deg)",
              overflow: "hidden",
              zIndex: 2,
            }}
          >
            <div
              style={{
                display: "flex",
                alignItems: "center",
                gap: 10,
                padding: "16px 22px",
                background: "rgba(255,255,255,0.05)",
                borderBottom: "1px solid rgba(255,255,255,0.1)",
              }}
            >
              <span style={{ width: 14, height: 14, borderRadius: "50%", background: "#FF5F56" }} />
              <span style={{ width: 14, height: 14, borderRadius: "50%", background: "#FFBD2E" }} />
              <span style={{ width: 14, height: 14, borderRadius: "50%", background: "#27C93F" }} />
              <span style={{ marginLeft: 10, color: "#94A3B8", fontSize: 18, fontWeight: 600 }}>
                live-monitor.ts
              </span>
            </div>
            {resolvedEvidence ? (
              <Img
                src={resolvedEvidence}
                style={{
                  width: "100%",
                  height: isVertical ? 420 : 320,
                  objectFit: "cover",
                }}
              />
            ) : (
              <pre
                style={{
                  margin: 0,
                  padding: "28px 26px",
                  fontFamily: "'Fira Code', 'JetBrains Mono', monospace",
                  fontSize: isVertical ? 28 : 26,
                  lineHeight: 1.55,
                  color: "#E2E8F0",
                  whiteSpace: "pre-wrap",
                }}
              >
                {codeSnippet}
              </pre>
            )}
            <div
              style={{
                margin: "0 22px 22px",
                padding: "12px 18px",
                borderRadius: 12,
                background: "rgba(255, 46, 84, 0.2)",
                border: "2px solid #FF2E54",
                color: "#FFE4E6",
                fontSize: 22,
                fontWeight: 800,
              }}
            >
              ALERT: VERIFIED LIVE RESULT
            </div>
          </div>

          <AvatarCutout
            src={resolvedAvatar}
            glowHex={primaryGlow}
            style={{
              position: "absolute",
              left: isVertical ? undefined : 460,
              right: isVertical ? 40 : undefined,
              bottom: isVertical ? 150 : 0,
              width: isVertical ? 420 : 340,
              height: isVertical ? 460 : 380,
              zIndex: 5,
            }}
          />
        </AbsoluteFill>
      ) : archetype === "hero_stat" ? (
        <AbsoluteFill>
          <div
            style={{
              position: "absolute",
              top: isVertical ? 160 : 72,
              left: 64,
              width: isVertical ? width - 128 : 700,
              zIndex: 4,
            }}
          >
            <div
              style={{
                display: "inline-flex",
                padding: "10px 22px",
                borderRadius: 999,
                background: palette.badgeBg,
                border: `2px solid ${primaryGlow}`,
                color: palette.badgeText,
                fontSize: 22,
                fontWeight: 800,
                letterSpacing: "0.08em",
                textTransform: "uppercase",
                marginBottom: 20,
              }}
            >
              {eyebrowText}
            </div>
            <HookHeadline
              text={hookText}
              highlightHex={palette.highlight}
              isVertical={isVertical}
            />
          </div>

          {/* Massive Hero Stat */}
          <div
            style={{
              position: "absolute",
              left: 64,
              bottom: isVertical ? 760 : 72,
              fontFamily: "'Montserrat', 'Inter', sans-serif",
              fontWeight: 900,
              fontSize: isVertical ? 176 : 168,
              lineHeight: 0.9,
              letterSpacing: "-0.04em",
              background: `linear-gradient(135deg, ${palette.highlight} 0%, ${primaryGlow} 100%)`,
              WebkitBackgroundClip: "text",
              WebkitTextFillColor: "transparent",
              filter: `drop-shadow(0 12px 32px ${primaryGlow}55)`,
              zIndex: 4,
            }}
          >
            {heroStat}
          </div>

          <AvatarCutout
            src={resolvedAvatar}
            glowHex={primaryGlow}
            style={{
              position: "absolute",
              right: isVertical ? 60 : 28,
              bottom: isVertical ? 160 : 0,
              width: isVertical ? 560 : 540,
              height: isVertical ? 640 : 620,
              zIndex: 3,
            }}
          />
        </AbsoluteFill>
      ) : archetype === "dan_koe_minimal" ? (
        /* Dark-background, crisp white line-art & minimalist dots (Dan Koe / minimalistic-graphics style) */
        <AbsoluteFill style={{ backgroundColor: "#050505" }}>
          <svg
            width={width}
            height={height}
            viewBox={isVertical ? "0 0 1080 1920" : "0 0 1280 720"}
            fill="none"
            style={{ position: "absolute", inset: 0 }}
          >
            {/* Minimalist white line-art compounding arc & concentric focus rings */}
            <circle
              cx={isVertical ? 540 : 950}
              cy={isVertical ? 1150 : 340}
              r={isVertical ? 260 : 210}
              stroke="rgba(255,255,255,0.22)"
              strokeWidth="3"
            />
            <circle
              cx={isVertical ? 540 : 950}
              cy={isVertical ? 1150 : 340}
              r={isVertical ? 150 : 120}
              stroke="rgba(255,255,255,0.45)"
              strokeWidth="3"
              strokeDasharray="10 10"
            />
            <path
              d={
                isVertical
                  ? "M 140 1520 C 380 1480, 620 1320, 880 920"
                  : "M 540 600 C 720 575, 840 440, 1080 150"
              }
              stroke="#FFFFFF"
              strokeWidth="6"
              strokeLinecap="round"
            />
            <circle
              cx={isVertical ? 880 : 1080}
              cy={isVertical ? 920 : 150}
              r="14"
              fill="#FFFFFF"
            />
          </svg>
          <div
            style={{
              position: "absolute",
              top: isVertical ? 200 : 110,
              left: 68,
              width: isVertical ? width - 136 : 680,
              zIndex: 4,
            }}
          >
            <div
              style={{
                display: "inline-flex",
                padding: "8px 18px",
                borderRadius: 999,
                border: "2px solid rgba(255,255,255,0.5)",
                color: "#FFFFFF",
                fontSize: 20,
                fontWeight: 700,
                letterSpacing: "0.14em",
                textTransform: "uppercase",
                marginBottom: 24,
              }}
            >
              {eyebrowText}
            </div>
            <HookHeadline
              text={hookText}
              highlightHex="#FFFFFF"
              isVertical={isVertical}
            />
          </div>
          <AvatarCutout
            src={resolvedAvatar}
            glowHex="#FFFFFF"
            style={{
              position: "absolute",
              right: isVertical ? 60 : 40,
              bottom: isVertical ? 160 : 0,
              width: isVertical ? 460 : 420,
              height: isVertical ? 520 : 480,
              zIndex: 5,
            }}
          />
        </AbsoluteFill>
      ) : (
        /* creator_evidence (default high-CTR pattern) */
        <AbsoluteFill>
          <div
            style={{
              position: "absolute",
              top: isVertical ? 150 : 68,
              left: 64,
              width: isVertical ? width - 128 : 680,
              zIndex: 4,
            }}
          >
            <div
              style={{
                display: "inline-flex",
                padding: "10px 22px",
                borderRadius: 999,
                background: palette.badgeBg,
                border: `2px solid ${primaryGlow}`,
                color: palette.badgeText,
                fontSize: 22,
                fontWeight: 800,
                letterSpacing: "0.08em",
                textTransform: "uppercase",
                marginBottom: 20,
              }}
            >
              {eyebrowText}
            </div>
            <HookHeadline
              text={hookText}
              highlightHex={palette.highlight}
              isVertical={isVertical}
            />
          </div>

          {resolvedEvidence ? (
            <div
              style={{
                position: "absolute",
                left: 64,
                bottom: isVertical ? 660 : 56,
                width: isVertical ? width - 128 : 560,
                height: isVertical ? 380 : 240,
                borderRadius: 20,
                overflow: "hidden",
                border: `3px solid ${primaryGlow}`,
                boxShadow: `0 20px 60px rgba(0,0,0,0.85), 0 0 36px ${primaryGlow}44`,
                transform: "rotate(-2deg)",
                zIndex: 3,
              }}
            >
              <Img
                src={resolvedEvidence}
                style={{ width: "100%", height: "100%", objectFit: "cover" }}
              />
            </div>
          ) : null}

          <AvatarCutout
            src={resolvedAvatar}
            glowHex={primaryGlow}
            style={{
              position: "absolute",
              right: isVertical ? 40 : 24,
              bottom: isVertical ? 150 : 0,
              width: isVertical ? 540 : 520,
              height: isVertical ? 600 : 600,
              zIndex: 5,
            }}
          />
        </AbsoluteFill>
      )}
    </AbsoluteFill>
  );
};
