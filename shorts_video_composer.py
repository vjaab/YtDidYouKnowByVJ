# -*- coding: utf-8 -*-
"""
shorts_video_composer.py — Hybrid Hyperframes + Remotion Shorts Renderer.

Stage 1 (Hyperframes): Renders deterministic HTML/CSS/GSAP motion overlays
(hook banner, timed stat/infographic/quiz cards, CTA end-card) into transparent
VP9 WebM clips.

Stage 2 (Remotion): Composes the final 1080x1920 30fps MP4 with chunk-synced
B-roll, Ken Burns motion, snap-zoom pattern interrupts, evidence screenshots,
Frame-0-delayed talking-head avatar PiP, word-synced kinetic captions, HUD,
mastered audio, and the Hyperframes transparent WebM layers.
"""

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from config import ASSETS_DIR, BASE_DIR, BGM_VOLUME, MUSIC_DIR, OUTPUT_DIR, SHORTS_AVATAR_VISIBLE_SEC

SHORTS_STUDIO_DIR = os.path.join(BASE_DIR, "shorts_studio")
RENDER_SHORTS_SCRIPT = os.path.join(SHORTS_STUDIO_DIR, "scripts", "render_shorts.mjs")

CAPTION_STYLES_BY_WEEKDAY = [
    "neon_glow",   # Monday
    "typewriter",  # Tuesday
    "bounce",      # Wednesday
    "gradient",    # Thursday
    "glitch",      # Friday
    "minimal",     # Saturday
    "comic",       # Sunday
]

EXCLUDED_SHORTS_DIAGRAMS = {
    "flowchart",
    "architecture",
    "pipeline",
    "data_flow",
    "cluster_diagram",
    "container_diagram",
    "branch_diagram",
    "ci_cd_pipeline",
    "attack_defense_flow",
    "service_architecture",
    "process",
    "slide",
    "comparison",
}

CHUNK_TRANSITIONS = ["zoom", "slide_r", "slide_l", "slide_t", "morph", "glitch"]


def is_hybrid_renderer_ready() -> bool:
    """Return True if Node, render_shorts.mjs, Hyperframes, and Remotion are installed."""
    if not shutil.which("node"):
        return False
    if not os.path.exists(RENDER_SHORTS_SCRIPT):
        return False
    hf_bin = os.path.join(SHORTS_STUDIO_DIR, "node_modules", ".bin", "hyperframes")
    remotion_pkg = os.path.join(SHORTS_STUDIO_DIR, "node_modules", "remotion")
    return os.path.exists(hf_bin) and os.path.exists(remotion_pkg)


def _normalize_hex(color_val: Any, default: str = "#00E5FF") -> str:
    if isinstance(color_val, str):
        cleaned = color_val.strip()
        if re.fullmatch(r"#?[0-9A-Fa-f]{6}", cleaned):
            return cleaned if cleaned.startswith("#") else f"#{cleaned}"
    if isinstance(color_val, (tuple, list)) and len(color_val) >= 3:
        r, g, b = [max(0, min(255, int(c))) for c in color_val[:3]]
        return f"#{r:02X}{g:02X}{b:02X}"
    return default


def _get_audio_duration(audio_path: str) -> float:
    """Measure audio duration using moviepy or wave/ffprobe."""
    try:
        from moviepy import AudioFileClip

        clip = AudioFileClip(audio_path)
        dur = float(clip.duration or 0.0)
        clip.close()
        if dur > 0:
            return dur
    except Exception:
        pass

    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        try:
            res = subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    audio_path,
                ],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if res.returncode == 0 and res.stdout.strip():
                return float(res.stdout.strip())
        except Exception:
            pass
    return 0.0


def _mix_mastered_audio(
    audio_path: str,
    audio_duration: float,
    script_json: Dict[str, Any],
    chunks: List[Dict[str, Any]],
    out_wav_path: str,
) -> str:
    """Mix narration with topic-aware BGM & kinetic SFX using existing audio mixer."""
    try:
        from music_fetcher import select_music_for_topic
        from video_gen import TOGGLE_FLIP_OFFSET_SEC, _mix_and_master_audio

        headline = script_json.get("original_news_headline", script_json.get("title", ""))
        category = script_json.get("category", "")
        topic_type = script_json.get("topic_type", "")
        bgm_path = select_music_for_topic(headline, category=category, topic_type=topic_type)
        if not bgm_path or not os.path.exists(bgm_path):
            fallback_bgm = os.path.join(MUSIC_DIR, "modern_tech.mp3")
            bgm_path = fallback_bgm if os.path.exists(fallback_bgm) else None

        sfx_cues = list(script_json.get("sfx_cues", []))
        last_whoosh = -5.0
        for c in chunks:
            start_t = float(c.get("start", 0.0))
            if start_t - last_whoosh >= 2.0 and start_t < audio_duration:
                sfx_cues.append({"type": "woosh", "timestamp": start_t})
                last_whoosh = start_t
            if c.get("is_setting_chunk"):
                toggle_t = start_t + TOGGLE_FLIP_OFFSET_SEC
                if toggle_t < audio_duration:
                    sfx_cues.append({"type": "pop", "timestamp": toggle_t})
            if c.get("has_infographic") and c.get("infographic_type") and start_t < audio_duration:
                sfx_cues.append({"type": "pop", "timestamp": start_t})

        narrative_fmt = script_json.get("narrative_format", "")
        if narrative_fmt == "MYTH_BUSTER":
            sfx_cues.append({"type": "glitch", "timestamp": 0.2})
            if audio_duration > 7.5:
                sfx_cues.append({"type": "pop", "timestamp": 7.0})
        elif narrative_fmt == "PAUSE_AND_GUESS":
            sfx_cues.append({"type": "woosh", "timestamp": 4.0})
            if audio_duration > 8.0:
                sfx_cues.append({"type": "pop", "timestamp": 7.5})
        elif narrative_fmt == "SPEEDRUN":
            sfx_cues.append({"type": "woosh", "timestamp": 0.2})

        _mix_and_master_audio(
            voice_path=audio_path,
            bgm_path=bgm_path,
            sfx_cues=sfx_cues,
            chunks=chunks,
            retention_hooks=script_json.get("retention_cues", []),
            output_duration=audio_duration,
            bgm_volume_config=BGM_VOLUME,
            output_path=out_wav_path,
            fact_timestamps=script_json.get("fact_timestamps", []),
            retention_map=script_json.get("retention_map", {}),
        )
        if os.path.exists(out_wav_path) and os.path.getsize(out_wav_path) > 0:
            return out_wav_path
    except Exception as exc:
        print(f"⚠️ [Hybrid Shorts] Audio mastering fallback to raw voiceover: {exc}")

    return audio_path


def _extract_hyperframes_cards(
    script_json: Dict[str, Any],
    chunks: List[Dict[str, Any]],
    audio_duration: float,
) -> List[Dict[str, Any]]:
    """Collect up to 4 high-signal motion cards for Hyperframes transparent overlay rendering."""
    cards: List[Dict[str, Any]] = []
    max_cards = 4

    # 1. Key stat callout from script
    key_stat = (script_json.get("key_stat") or "").strip()
    key_stat_ts = float(script_json.get("key_stat_timestamp") or 0.0)
    if key_stat and 3.0 <= key_stat_ts < audio_duration - 2.0:
        m = re.match(r"([\d\.,]+[%BMKx+]*)\s*(.*)", key_stat)
        if m:
            val, lbl = m.groups()
            cards.append(
                {
                    "kind": "stat",
                    "badge": "KEY STAT",
                    "headline": val,
                    "subtext": lbl.strip() or "Verified Benchmark",
                    "startSec": key_stat_ts,
                    "duration": 2.6,
                }
            )
        else:
            cards.append(
                {
                    "kind": "stat",
                    "badge": "KEY INSIGHT",
                    "headline": key_stat[:36],
                    "subtext": "",
                    "startSec": key_stat_ts,
                    "duration": 2.6,
                }
            )

    # 2. Metric popups
    for mp in (script_json.get("metric_popups") or []):
        if len(cards) >= max_cards:
            break
        if not isinstance(mp, dict):
            continue
        ts_val = float(mp.get("timestamp", 0.0) or 0.0)
        val = str(mp.get("value") or mp.get("text") or "").strip()
        lbl = str(mp.get("label") or "Metric").strip()
        if val and 3.0 < ts_val < audio_duration - 2.2:
            cards.append(
                {
                    "kind": "stat",
                    "badge": "BENCHMARK",
                    "headline": val[:28],
                    "subtext": lbl[:80],
                    "startSec": ts_val,
                    "duration": 2.5,
                }
            )

    # 3. Chunk infographics (filtering out heavy diagrams excluded from Shorts)
    for chunk in chunks:
        if len(cards) >= max_cards:
            break
        if not (chunk.get("has_infographic") and chunk.get("infographic_type")):
            continue
        itype = str(chunk.get("infographic_type", "")).lower()
        if itype in EXCLUDED_SHORTS_DIAGRAMS:
            continue
        start_t = float(chunk.get("start", 0.0))
        if start_t < 3.0 or start_t >= audio_duration - 2.0:
            continue
        raw_idata = chunk.get("infographic_data")
        idata = raw_idata if isinstance(raw_idata, dict) else {}
        if itype == "quiz_options":
            opts = idata.get("options") or [
                idata.get("option_a", "Option A"),
                idata.get("option_b", "Option B"),
                idata.get("option_c", "Option C"),
            ]
            cards.append(
                {
                    "kind": "quiz_options",
                    "badge": "QUICK QUIZ",
                    "options": [str(o)[:64] for o in opts if o][:3],
                    "startSec": start_t,
                    "duration": max(2.2, min(3.5, float(chunk.get("duration", 2.8)))),
                }
            )
        elif itype == "definition":
            cards.append(
                {
                    "kind": "stat",
                    "badge": "CONCEPT",
                    "headline": str(idata.get("term", ""))[:32],
                    "subtext": str(idata.get("definition", ""))[:100],
                    "startSec": start_t,
                    "duration": 2.6,
                }
            )
        else:
            headline = str(
                idata.get("stat_value")
                or idata.get("title")
                or idata.get("headline")
                or chunk.get("highlight_word")
                or ""
            ).strip()
            subtext = str(
                idata.get("stat_label")
                or idata.get("subtitle")
                or idata.get("summary")
                or ""
            ).strip()
            if headline:
                cards.append(
                    {
                        "kind": "stat",
                        "badge": itype.replace("_", " ").upper()[:18],
                        "headline": headline[:36],
                        "subtext": subtext[:96],
                        "startSec": start_t,
                        "duration": 2.5,
                    }
                )

    return cards


AVATAR_CURSOR_FILE = os.path.join(BASE_DIR, "logs", "avatar_video_cursor.json")


def pick_next_avatar_video(
    video_dir: Optional[str] = None,
    cursor_file: Optional[str] = None,
) -> Optional[str]:
    """
    Sequentially rotate through all `assets/video/*.mp4` presenter clips so every
    Short and Longform video gets a fresh avatar clip at $0 cost (no Kaggle GPU needed).
    """
    vdir = video_dir or os.path.join(ASSETS_DIR, "video")
    if not os.path.isdir(vdir):
        return None
    mp4s = sorted(
        os.path.join(vdir, f)
        for f in os.listdir(vdir)
        if f.lower().endswith(".mp4") and not f.startswith(".")
    )
    if not mp4s:
        return None

    cfile = cursor_file or AVATAR_CURSOR_FILE
    idx = 0
    try:
        if os.path.exists(cfile):
            with open(cfile, "r", encoding="utf-8") as f:
                state = json.load(f)
            idx = int(state.get("next_index", 0)) % len(mp4s)
    except Exception:
        idx = 0

    chosen = mp4s[idx]
    next_idx = (idx + 1) % len(mp4s)
    try:
        os.makedirs(os.path.dirname(cfile), exist_ok=True)
        with open(cfile, "w", encoding="utf-8") as f:
            json.dump(
                {"next_index": next_idx, "last_file": os.path.basename(chosen), "total": len(mp4s)},
                f,
                indent=2,
            )
    except Exception:
        pass
    print(f"🎭 [Avatar Rotation] Selected {os.path.basename(chosen)} ({idx + 1}/{len(mp4s)})")
    return chosen


def _resolve_avatar_config(
    script_json: Dict[str, Any],
    layout: Dict[str, Any],
) -> Dict[str, Any]:
    """Resolve avatar asset and safe-zone geometry with Frame 0 delay (2.2s)."""
    if script_json.get("skip_avatar", False):
        return {"absPath": None, "startSec": 2.2, "durationSec": SHORTS_AVATAR_VISIBLE_SEC}

    candidates = [
        script_json.get("avatar_video_path"),
    ]
    avatar_path = next((p for p in candidates if p and os.path.exists(p)), None)
    if not avatar_path:
        avatar_path = pick_next_avatar_video()
    if not avatar_path:
        face_fallback = script_json.get("lipsync_face_path")
        if face_fallback and os.path.exists(face_fallback):
            avatar_path = face_fallback
    if not avatar_path:
        return {"absPath": None, "startSec": 2.2, "durationSec": SHORTS_AVATAR_VISIBLE_SEC}

    layout_type = layout.get("layout_type", "asymmetric")
    # Strictly circular PiP positioned at right-bottom safe zone (1080x1920 Shorts)
    w, h = 250, 250
    x = 1080 - w - 36    # 794 (right side with safe margin)
    y = 1920 - h - 380   # 1290 (right-bottom above Shorts description/nav overlay)
    circular = True

    return {
        "absPath": os.path.abspath(avatar_path),
        "startSec": 2.2,
        "durationSec": SHORTS_AVATAR_VISIBLE_SEC,
        "intervalSec": 10.0,
        "layoutType": layout_type,
        "x": x,
        "y": y,
        "width": w,
        "height": h,
        "circular": circular,
    }


_MOTION_METRIC_RE = re.compile(
    r"(\$?\d+(?:\.\d+)?(?:\s?(?:%|x|X|B|M|K|GB|TB|ms|fps|FPS|hrs?|mins?))?)"
)
_MOTION_CODE_KEYWORDS = (
    "code", "github", "repo", "api", "cli", "python", "script", "terminal",
    "prompt", "install", "open source", "open-source", "developer", "sdk",
    "framework", "npm", "docker", "linux", "deploy",
)
_MOTION_NETWORK_KEYWORDS = (
    "ai", "model", "agent", "cloud", "server", "cyber", "hack", "breach",
    "network", "chip", "gpu", "quantum", "security", "data", "system",
    "architecture", "satellite", "robot", "neural",
)
_MOTION_BEFORE_AFTER_KEYWORDS = (
    " vs ", "versus", "instead of", "used to", "before ", "replaced",
    "faster than", "cheaper than", "old way", "upgrade from", "switched from",
)
_MOTION_CHART_KEYWORDS = (
    "growth", "surge", "benchmark", "record", "spike", "trend", "market",
    "revenue", "adoption", "drop", "jumped", "soared", "forecast", "chart",
)


def _fetch_hybrid_image_for_chunk(
    chunk: Dict[str, Any],
    chunk_idx: int,
    topic_context: str = "",
    is_longform: bool = False,
    prefer_pollinations: bool = True,
    prefer_mode: str = "ai",
    used_paths: Optional[set] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Fetch a visually diverse asset for a chunk across multiple modalities:
      - 'ai': Pollinations/FLUX rotating across 6 distinct art styles (3D CAD Cutaway,
              Cinematic Macro Photo, Exploded Assembly, Kurzgesagt Vector, Neon Blueprint, Dark Hero)
      - 'stock_video': Real HD moving stock video clips from Pexels/Pixabay (is_video=True)
      - 'stock_photo': Real HD editorial stock photos from Pexels/Pixabay
    Deduplicates via `used_paths` so the same visual asset is never repeated in one video.
    """
    try:
        import pexels_fetcher as pf
    except Exception:
        return None, None

    used_paths = used_paths if used_paths is not None else set()
    aspect = "16:9" if is_longform else "9:16"
    dur = max(2.0, float(chunk.get("duration") or 2.5))
    text = str(chunk.get("text", "") or "").strip()
    visual_prompt = str(chunk.get("nano_visual_prompt") or text or topic_context).strip()
    cid = chunk.get("chunk_id", chunk_idx + 1)
    out_jpg = os.path.join(OUTPUT_DIR, f"hybrid_img_{'lf_' if is_longform else ''}{cid}_{int(time.time() * 1000)}.jpg")

    _CAMERA_ANGLES = [
        "wide establishing angle",
        "dramatic low-angle close-up",
        "isometric 45-degree overhead view",
        "shallow depth-of-field macro focus",
        "dynamic diagonal three-quarter view",
        "clean symmetrical front elevation",
    ]

    def _build_diverse_visual_prompt(raw_visual: str, fallback_topic: str, idx: int) -> Tuple[str, str]:
        ascii_chars = sum(1 for c in raw_visual if ord(c) < 128)
        subject = raw_visual if (raw_visual and ascii_chars >= len(raw_visual) * 0.5) else (fallback_topic or "modern tech device")
        subject = subject.strip()[:130]
        angle = _CAMERA_ANGLES[idx % len(_CAMERA_ANGLES)]
        style_catalog = [
            (
                "3D CAD Cutaway",
                f"Clean 3D CAD isometric cutaway render of {subject}, {angle}, color-coded matte engineering components "
                f"(electric cyan, warm amber, brushed aluminum), soft studio lighting, Blender Cycles explainer style, 8k, no text, no watermark"
            ),
            (
                "Cinematic Macro Photo",
                f"Photorealistic editorial macro photography of {subject}, {angle}, warm natural daylight and crisp studio rim light, "
                f"real-world human-scale context, Sony A7R IV 85mm lens, shallow bokeh, vibrant colors, 8k, no text, no watermark"
            ),
            (
                "Exploded 3D Assembly",
                f"Exploded 3D engineering assembly view of {subject}, {angle}, internal parts floating cleanly apart with precise alignment, "
                f"vibrant matte plastic and metallic textures, crisp softbox lighting, 8k, no text, no labels, no watermark"
            ),
            (
                "Flat-Vector Illustration",
                f"Vibrant flat-vector science explainer illustration of {subject}, {angle}, Kurzgesagt inspired bold geometric shapes, "
                f"rich teal coral gold and deep indigo palette, clean glowing accents, crisp vector art, no text, no watermark"
            ),
            (
                "Neon Technical Blueprint",
                f"Futuristic luminous architectural technical blueprint schematic of {subject}, {angle}, glowing electric cyan and white "
                f"precision engineering lines on deep midnight navy grid, ultra-sharp isometric detail, no text, no letters, no watermark"
            ),
            (
                "Dark Studio Hero Shot",
                f"Dramatic dark studio product photography of {subject}, {angle}, volumetric rim lighting, glossy reflections, "
                f"high-contrast obsidian backdrop with neon accent highlights, 8k octane render, no text, no watermark"
            ),
        ]
        style_name, prompt = style_catalog[idx % len(style_catalog)]
        return style_name, prompt

    def _accept_path(p: Optional[str]) -> bool:
        if not p or not os.path.exists(p) or os.path.getsize(p) <= 2048:
            return False
        abs_p = os.path.abspath(p)
        if abs_p in used_paths:
            return False
        used_paths.add(abs_p)
        return True

    def _try_pollinations_or_ai() -> Tuple[Optional[str], Optional[str]]:
        style_name, prompt_str = _build_diverse_visual_prompt(visual_prompt, topic_context, chunk_idx)
        if hasattr(pf, "_generate_pollinations_image"):
            p = pf._generate_pollinations_image(prompt_str, out_jpg, aspect_ratio=aspect)
            if _accept_path(p):
                return p, f"Pollinations ({style_name})"
        if hasattr(pf, "_generate_fallback_image"):
            p, src = pf._generate_fallback_image(prompt_str, out_jpg, aspect_ratio=aspect)
            if _accept_path(p):
                return p, f"{src or 'AI Image'} ({style_name})"
        return None, None

    def _try_stock_video() -> Tuple[Optional[str], Optional[str]]:
        if hasattr(pf, "_fetch_pexels_fallback"):
            p, desc, _ = pf._fetch_pexels_fallback(
                chunk, dur, is_video=True, is_longform=is_longform, topic_context=topic_context
            )
            if _accept_path(p):
                return p, f"Pexels Video ({desc})"
        if hasattr(pf, "_fetch_pixabay_primary"):
            p, desc, _ = pf._fetch_pixabay_primary(
                chunk, dur, is_video=True, is_longform=is_longform, topic_context=topic_context
            )
            if _accept_path(p):
                return p, f"Pixabay Video ({desc})"
        return None, None

    def _try_stock_photo() -> Tuple[Optional[str], Optional[str]]:
        if hasattr(pf, "_fetch_pexels_fallback"):
            p, desc, _ = pf._fetch_pexels_fallback(
                chunk, dur, is_video=False, is_longform=is_longform, topic_context=topic_context
            )
            if _accept_path(p):
                return p, f"Pexels Stock ({desc})"
        if hasattr(pf, "_fetch_pixabay_primary"):
            p, desc, _ = pf._fetch_pixabay_primary(
                chunk, dur, is_video=False, is_longform=is_longform, topic_context=topic_context
            )
            if _accept_path(p):
                return p, f"Pixabay Stock ({desc})"
        return None, None

    if prefer_mode == "stock_video":
        order = (_try_stock_video, _try_pollinations_or_ai, _try_stock_photo)
    elif prefer_mode == "stock_photo" or not prefer_pollinations:
        order = (_try_stock_photo, _try_pollinations_or_ai, _try_stock_video)
    else:
        order = (_try_pollinations_or_ai, _try_stock_video, _try_stock_photo)

    for fn in order:
        try:
            path, src = fn()
            if path:
                return path, src
        except Exception:
            continue
    return None, None


def assign_hyperframes_remotion_visuals(
    chunks: List[Dict[str, Any]],
    script_json: Optional[Dict[str, Any]] = None,
    image_ratio: Optional[float] = None,
    is_longform: bool = False,
) -> List[Dict[str, Any]]:
    """
    Assign a 40/60 visual mix across Shorts and Longform chunks:
      - ~40% procedural Hyperframes + Remotion motion-graphic scenes
        (terminal_code, metric_pulse, network_nodes, kinetic_spotlight, chart_trend, before_after)
      - ~60% Pollinations AI images or Pexels/Pixabay stock photos (rendered in Remotion with Ken Burns)
    Falls back gracefully to the motion-graphic scene if an image fetch fails.
    """
    script_json = script_json or {}
    sub_cat = str(script_json.get("sub_category") or "TECH UPDATE").upper()[:24]
    topic_context = str(script_json.get("original_news_headline") or script_json.get("title") or sub_cat)
    if image_ratio is None:
        try:
            image_ratio = float(os.environ.get("VISUAL_IMAGE_RATIO", "0.60"))
        except Exception:
            image_ratio = 0.60
    image_ratio = max(0.0, min(0.9, float(image_ratio)))

    rotation = [
        "kinetic_spotlight",
        "cad_mechanism",
        "xray_scanner",
        "split_timeline",
        "exploded_breakdown",
        "minimalistic_graphics",
        "live_graph",
        "map_route",
        "stick_figure",
        "kurzgesagt",
        "network_nodes",
        "metric_pulse",
        "terminal_code",
        "chart_trend",
        "before_after",
    ]
    prev_tpl: Optional[str] = None
    used_motion_tpls: set = set()

    _CAD_MECH_KW = ("gear", "motor", "engine", "mechanism", "machine", "robot", "spring", "turbine", "pump", "how it works", "works inside", "mechanical")
    _XRAY_KW = ("scan", "x-ray", "xray", "hidden", "secret", "inside", "sensor", "microchip", "camera", "detect")
    _TIMELINE_KW = ("step", "first", "then", "finally", "stage", "process", "evolution", "before", "next")
    _BREAKDOWN_KW = ("hardware", "chip", "gpu", "cpu", "device", "layer", "architecture", "battery", "under the hood")
    _MAP_ROUTE_KW = ("country", "city", "china", "usa", "india", "europe", "global", "route", "map", "delivery", "flight", "travel", "region", "border")
    _MINIMAL_KW = ("habit", "compound", "rule", "focus", "mindset", "simple", "minimal", "strategy", "secret", "principle", "daily")
    _STICK_KW = ("what if", "imagine", "human", "person", "worker", "developer", "creator", "you ", "your ", "someone", "mistake")
    _KURZ_KW = ("planet", "space", "world", "scale", "billion", "future", "universe", "energy", "quantum", "brain", "science")

    # 1. Assign Hyperframes + Remotion motion scenes to all chunks as baseline (40% + safe fallback)
    for idx, ch in enumerate(chunks):
        text = str(ch.get("text", "") or "")
        low = text.lower()
        metric_match = _MOTION_METRIC_RE.search(text)
        highlight_metric = metric_match.group(1).strip().upper() if metric_match else ""

        if idx == 0:
            tpl = "kinetic_spotlight"
            eyebrow = "BREAKING // " + sub_cat[:14]
        elif any(k in low for k in _MOTION_BEFORE_AFTER_KEYWORDS):
            tpl = "before_after"
            eyebrow = "BEFORE VS AFTER"
        elif any(k in low for k in _MOTION_CHART_KEYWORDS):
            tpl = "live_graph" if idx % 2 == 1 else "chart_trend"
            eyebrow = "LIVE TELEMETRY // GRAPH"
        elif metric_match and len(highlight_metric) <= 10:
            tpl = "metric_pulse"
            eyebrow = "KEY METRIC"
        elif any(k in low for k in _MOTION_CODE_KEYWORDS):
            tpl = "terminal_code"
            eyebrow = "DEV // LIVE"
        elif any(k in low for k in _MAP_ROUTE_KW):
            tpl = "map_route"
            eyebrow = "GLOBAL // ROUTE"
        elif any(k in low for k in _CAD_MECH_KW):
            tpl = "cad_mechanism"
            eyebrow = "3D CAD // MECHANISM"
        elif any(k in low for k in _XRAY_KW):
            tpl = "xray_scanner"
            eyebrow = "X-RAY // INSIDE SCAN"
        elif any(k in low for k in _TIMELINE_KW):
            tpl = "split_timeline"
            eyebrow = "STEP-BY-STEP // FLOW"
        elif any(k in low for k in _BREAKDOWN_KW):
            tpl = "exploded_breakdown"
            eyebrow = "ARCHITECTURE // BREAKDOWN"
        elif any(k in low for k in _KURZ_KW):
            tpl = "kurzgesagt"
            eyebrow = "DEEP DIVE // SCALE"
        elif any(k in low for k in _MINIMAL_KW):
            tpl = "minimalistic_graphics"
            eyebrow = "COMPOUNDING // SIGNAL"
        elif any(k in low for k in _STICK_KW):
            tpl = "stick_figure"
            eyebrow = "EXPLAINER // WHAT IF"
        elif any(k in low for k in _MOTION_NETWORK_KEYWORDS):
            tpl = "network_nodes"
            eyebrow = "SYSTEM FLOW"
        else:
            tpl = rotation[idx % len(rotation)]
            eyebrow = sub_cat

        # Enforce strong variety: avoid repeating any motion template until the rotation cycle completes
        if tpl == prev_tpl or (tpl in used_motion_tpls and len(used_motion_tpls) < len(rotation)):
            for cand in rotation:
                if cand != prev_tpl and cand not in used_motion_tpls:
                    tpl = cand
                    break
            else:
                tpl = rotation[(rotation.index(tpl) + 1) % len(rotation)]
        used_motion_tpls.add(tpl)
        if len(used_motion_tpls) >= len(rotation):
            used_motion_tpls.clear()
        prev_tpl = tpl

        ch["visual_type"] = "motion"
        ch["motion_template"] = tpl
        ch["highlight_metric"] = highlight_metric
        ch["eyebrow"] = eyebrow
        ch["source"] = f"Hyperframes+Remotion ({tpl})"
        ch["relevance_score"] = 9
        if not ch.get("visual_path"):
            ch["visual_path"] = None

    # 2. LIHniS-PkbE style: when a valid article evidence screenshot exists, use it full-bleed
    #    across ~70% of chunks (including Frame 1) and insert relevant visual cutaways in between.
    valid_evidence_paths: List[str] = []
    if image_ratio > 0:
        def _check_ev(p: Optional[str]) -> Optional[str]:
            if not p or not os.path.exists(p):
                return None
            try:
                from screenshot_gen import validate_evidence_screenshot
                ok, _ = validate_evidence_screenshot(p)
                return os.path.abspath(p) if ok else None
            except Exception:
                return os.path.abspath(p) if os.path.getsize(p) >= 8000 else None

        main_valid = _check_ev(script_json.get("screenshot_path"))
        if main_valid:
            valid_evidence_paths.append(main_valid)
        if is_longform:
            for t in (script_json.get("longform_topics") or []):
                tv = _check_ev(t.get("screenshot_path") if isinstance(t, dict) else None)
                if tv and tv not in valid_evidence_paths:
                    valid_evidence_paths.append(tv)

    if valid_evidence_paths and len(chunks) >= 2:
        # Pivot & Pinion "How Everyday Tech Works" visual mix:
        #   - ~15% (1-2 proof beats, skipping Frame 1) = Validated Full-Bleed Article Evidence Screenshot
        #   - ~60% (including Frame 1!) = 3D CAD Cutaway / Exploded-View AI Renders (Pollinations/FLUX)
        #   - ~25% = Remotion Vector Animations (CadMechanismScene, ExplodedBreakdownScene, etc.)
        ev_ratio = float(os.environ.get("EVIDENCE_CHUNK_RATIO", "0.15"))
        ev_ratio = max(0.10, min(0.50, ev_ratio))
        non_hook_indices = [i for i in range(1, len(chunks))]
        target_ev = max(1, min(len(non_hook_indices), round(len(chunks) * ev_ratio)))
        ev_step = len(non_hook_indices) / float(target_ev)
        ev_set = {
            non_hook_indices[min(len(non_hook_indices) - 1, int((k + 0.5) * ev_step))]
            for k in range(target_ev)
        }

        ev_count = 0
        photo_cutaways = 0
        video_cutaways = 0
        motion_cutaways = 0
        visual_slot = 0
        used_paths: set = set()
        # 6-slot multi-modal visual cycle:
        # AI (6 styles) -> HD Moving Stock Video -> Remotion Motion -> AI (next style) -> Stock Photo -> Remotion Motion
        _MODALITY_CYCLE = ("ai", "stock_video", "motion", "ai", "stock_photo", "motion")
        for idx, ch in enumerate(chunks):
            if idx in ev_set:
                ev_path = valid_evidence_paths[
                    min(len(valid_evidence_paths) - 1, int(idx * len(valid_evidence_paths) / max(1, len(chunks))))
                ]
                ch["visual_path"] = ev_path
                ch["visual_type"] = "photo"
                ch["source"] = "Article Evidence (Full-Bleed)"
                ev_count += 1
            else:
                mode = _MODALITY_CYCLE[visual_slot % len(_MODALITY_CYCLE)]
                if mode == "motion":
                    motion_cutaways += 1
                else:
                    try:
                        img_path, img_src = _fetch_hybrid_image_for_chunk(
                            ch,
                            chunk_idx=idx,
                            topic_context=topic_context,
                            is_longform=is_longform,
                            prefer_pollinations=(mode == "ai"),
                            prefer_mode=mode,
                            used_paths=used_paths,
                        )
                    except TypeError:
                        # Backwards compatibility for tests mocking the 5-arg signature
                        img_path, img_src = _fetch_hybrid_image_for_chunk(
                            ch,
                            chunk_idx=idx,
                            topic_context=topic_context,
                            is_longform=is_longform,
                            prefer_pollinations=(mode == "ai"),
                        )
                    if img_path and os.path.exists(img_path):
                        ch["visual_path"] = img_path
                        is_vid = img_path.lower().endswith((".mp4", ".mov", ".webm"))
                        ch["visual_type"] = "video" if is_vid else "photo"
                        ch["source"] = img_src or ("Stock Video" if is_vid else "AI Visual")
                        if is_vid:
                            video_cutaways += 1
                        else:
                            photo_cutaways += 1
                    else:
                        motion_cutaways += 1
                visual_slot += 1

        print(
            f"🎬 [Diverse Visual Mix] {photo_cutaways} AI/Photo + {video_cutaways} HD Stock Video "
            f"+ {motion_cutaways} Remotion Motion + {ev_count} Proof Screenshot (total {len(chunks)} chunks)"
        )
        return chunks

    # Fallback when no valid article screenshot is attached: 40% Remotion motion + 60% Pollinations/Stock
    if image_ratio > 0 and len(chunks) >= 2:
        target_img_count = max(1, round(len(chunks) * image_ratio))
        candidate_indices = [i for i in range(1, len(chunks))]
        # Evenly spread image slots across the timeline
        if target_img_count >= len(candidate_indices):
            chosen_indices = candidate_indices
        else:
            step = len(candidate_indices) / float(target_img_count)
            chosen_indices = [candidate_indices[min(len(candidate_indices) - 1, int(k * step))] for k in range(target_img_count)]
            chosen_indices = list(dict.fromkeys(chosen_indices))

        img_ok = 0
        used_paths_fb: set = set()
        _FB_MODES = ("ai", "stock_video", "stock_photo")
        for slot_i, c_idx in enumerate(chosen_indices):
            ch = chunks[c_idx]
            mode = _FB_MODES[slot_i % len(_FB_MODES)]
            prefer_pollinations = (slot_i % 2 == 0)
            try:
                img_path, img_src = _fetch_hybrid_image_for_chunk(
                    ch,
                    chunk_idx=c_idx,
                    topic_context=topic_context,
                    is_longform=is_longform,
                    prefer_pollinations=prefer_pollinations,
                    prefer_mode=mode,
                    used_paths=used_paths_fb,
                )
            except TypeError:
                img_path, img_src = _fetch_hybrid_image_for_chunk(
                    ch,
                    chunk_idx=c_idx,
                    topic_context=topic_context,
                    is_longform=is_longform,
                    prefer_pollinations=prefer_pollinations,
                )
            if img_path and os.path.exists(img_path):
                ch["visual_path"] = img_path
                is_vid = img_path.lower().endswith((".mp4", ".mov", ".webm"))
                ch["visual_type"] = "video" if is_vid else "photo"
                ch["source"] = img_src or ("Stock Video" if is_vid else "Pollinations/Stock")
                img_ok += 1
        print(
            f"🎨 [Visual Mix] {len(chunks) - img_ok}/{len(chunks)} Hyperframes+Remotion motion "
            f"+ {img_ok}/{len(chunks)} Pollinations/Stock images (~{int(round(100 * img_ok / max(1, len(chunks))))}%)"
        )

    return chunks


def build_shorts_job_payload(
    audio_path: str,
    mastered_audio_path: str,
    audio_duration: float,
    script_json: Dict[str, Any],
    chunks: List[Dict[str, Any]],
    output_path: str,
    layout: Optional[Dict[str, Any]] = None,
    is_longform: bool = False,
) -> Dict[str, Any]:
    """Build the JSON specification consumed by Hyperframes + Remotion (9:16 Shorts or 16:9 Longform)."""
    layout = layout if isinstance(layout, dict) else {}
    raw_theme = script_json.get("color_theme")
    color_theme = raw_theme if isinstance(raw_theme, dict) else {}
    accent_hex = _normalize_hex(color_theme.get("accent"), "#00E5FF")
    bg_hex = _normalize_hex(color_theme.get("background"), "#0F111A")

    # Article evidence covers the entire video with brief relevant visual cutaways in between
    screenshots: List[Dict[str, Any]] = []
    valid_evidence_items: List[Tuple[str, bool]] = []

    def _is_valid_ss(path: Optional[str]) -> bool:
        if not path or not os.path.exists(path):
            return False
        try:
            from screenshot_gen import validate_evidence_screenshot
            ok, reason = validate_evidence_screenshot(path)
            if not ok:
                print(f"⚠️ Skipping invalid article evidence screenshot '{path}': {reason}")
                return False
            return True
        except Exception:
            return os.path.getsize(path) >= 8000

    main_ss = script_json.get("screenshot_path")
    ev_ss = script_json.get("evidence_screenshot_path")
    if _is_valid_ss(main_ss):
        valid_evidence_items.append((os.path.abspath(main_ss), False))
    if _is_valid_ss(ev_ss) and (not main_ss or os.path.abspath(ev_ss) != os.path.abspath(main_ss)):
        valid_evidence_items.append((os.path.abspath(ev_ss), bool(script_json.get("is_github_readme"))))

    # For multi-topic longform, also collect each valid topic screenshot
    if is_longform:
        for topic in (script_json.get("longform_topics") or []):
            tss = topic.get("screenshot_path") if isinstance(topic, dict) else None
            if _is_valid_ss(tss):
                abs_t = os.path.abspath(tss)
                if all(abs_t != existing[0] for existing in valid_evidence_items):
                    valid_evidence_items.append((abs_t, False))

    # Skip floating EvidenceOverlay for screenshots already rendered full-bleed in chunks (LIHniS-PkbE look)
    full_bleed_paths = {
        os.path.abspath(c["visual_path"])
        for c in chunks
        if c.get("visual_path") and os.path.exists(c["visual_path"])
    }
    valid_evidence_items = [
        (p, is_gh) for (p, is_gh) in valid_evidence_items if p not in full_bleed_paths
    ]

    if valid_evidence_items and audio_duration > 1.0:
        # Evidence covers ~70-75% of the full video duration from 0.0s -> end,
        # leaving brief cutaway windows in between for relevant Pollinations/stock/Remotion visuals.
        ev_seg_sec = float(os.environ.get("LONGFORM_EVIDENCE_SEG_SEC", "14.0")) if is_longform else float(os.environ.get("SHORTS_EVIDENCE_SEG_SEC", "8.0"))
        cutaway_sec = float(os.environ.get("LONGFORM_VISUAL_CUTAWAY_SEC", "4.5")) if is_longform else float(os.environ.get("SHORTS_VISUAL_CUTAWAY_SEC", "3.5"))
        ev_seg_sec = max(3.0, ev_seg_sec)
        cutaway_sec = max(1.5, cutaway_sec)

        cursor = 0.0
        seg_idx = 0
        while cursor < audio_duration - 0.5:
            win_end = min(cursor + ev_seg_sec, audio_duration)
            # If the remaining tail after a cutaway would be too tiny, extend evidence through the end
            if audio_duration - win_end < cutaway_sec + 2.0:
                win_end = audio_duration
            abs_ss, is_gh = valid_evidence_items[seg_idx % len(valid_evidence_items)]
            if win_end - cursor >= 1.0:
                screenshots.append(
                    {
                        "absPath": abs_ss,
                        "startSec": round(cursor, 2),
                        "endSec": round(win_end, 2),
                        "isGithubReadme": is_gh,
                    }
                )
            if win_end >= audio_duration:
                break
            cursor = win_end + cutaway_sec
            seg_idx += 1
        print(f"📰 [Evidence Timeline] Scheduled {len(screenshots)} full-coverage evidence windows across {audio_duration:.1f}s (cutaways={cutaway_sec:.1f}s).")
    else:
        print("⚠️ [Evidence Timeline] No valid article evidence screenshot found — using full visual scenes.")

    # Chunks payload (supports video, image, and native Hyperframes+Remotion motion scenes)
    job_chunks: List[Dict[str, Any]] = []
    for i, ch in enumerate(chunks):
        vp = ch.get("visual_path")
        has_file = bool(vp and os.path.exists(vp))
        is_motion = ch.get("visual_type") == "motion" or not has_file

        start_t = float(ch.get("start", 0.0))
        end_t = float(ch.get("end", start_t + 1.5))
        if end_t <= start_t:
            end_t = start_t + 1.0
        words = [
            {
                "word": str(w.get("word", "")),
                "start": float(w.get("start", start_t)),
                "end": float(w.get("end", end_t)),
            }
            for w in (ch.get("words") or [])
            if isinstance(w, dict) and str(w.get("word", "")).strip()
        ]
        if is_motion:
            media_type = "motion"
            media_abs_path = None
        else:
            media_type = "video" if vp.lower().endswith((".mp4", ".mov", ".webm")) else "image"
            media_abs_path = os.path.abspath(vp)

        job_chunks.append(
            {
                "chunkId": int(ch.get("chunk_id", i + 1)),
                "text": str(ch.get("text", "")),
                "start": start_t,
                "end": end_t,
                "duration": end_t - start_t,
                "mediaAbsPath": media_abs_path,
                "mediaType": media_type,
                "motionTemplate": ch.get("motion_template"),
                "highlightMetric": ch.get("highlight_metric"),
                "eyebrow": ch.get("eyebrow"),
                "transition": CHUNK_TRANSITIONS[i % len(CHUNK_TRANSITIONS)],
                "words": words,
            }
        )

    # 2.2s snap-zoom pattern interrupts
    snap_zooms: List[float] = []
    t_sz = 2.2
    while t_sz < audio_duration - 1.0:
        snap_zooms.append(round(t_sz, 2))
        t_sz += 2.2

    topic = script_json.get("topic") or script_json.get("sub_category") or "AI"
    cta_template = layout.get("cta_headline_template", "Master {topic} on Telegram")
    cta_headline = cta_template.format(topic=topic)
    cta_desc = layout.get("cta_description", "Daily AI breakdowns, prompts & repos")
    cta_pill_hex = _normalize_hex(layout.get("cta_pill_color"), accent_hex)

    brand_img = os.path.join(ASSETS_DIR, "branding", "tele_brand2.jpg")
    pop_sfx = os.path.join(ASSETS_DIR, "sfx", "pop.wav")

    avatar_cfg = _resolve_avatar_config(script_json, layout)
    if is_longform and avatar_cfg.get("absPath"):
        # Strictly circular PiP at right-bottom corner (1920x1080 Longform), every 10s for 5s
        lf_size = 260
        avatar_cfg.update(
            {
                "startSec": 0.0,
                "durationSec": SHORTS_AVATAR_VISIBLE_SEC,
                "intervalSec": 10.0,
                "x": 1920 - lf_size - 48,   # 1612 (right side)
                "y": 1080 - lf_size - 56,   # 764 (bottom-right above laser progress bar)
                "width": lf_size,
                "height": lf_size,
                "circular": True,
            }
        )

    return {
        "compositionId": "LongformVideo" if is_longform else "ShortsVideo",
        "title": script_json.get("title", "Tech News"),
        "hookText": script_json.get("hook_text") or script_json.get("hook") or script_json.get("title", "Tech News"),
        "subCategory": script_json.get("sub_category", "AI & Tech Tools"),
        "brandHandle": "@vjtechtips",
        "accentHex": accent_hex,
        "backgroundHex": bg_hex,
        "audioDurationSec": round(audio_duration, 3),
        "masteredAudioAbsPath": os.path.abspath(mastered_audio_path),
        "ctaPopSfxAbsPath": os.path.abspath(pop_sfx) if os.path.exists(pop_sfx) else None,
        "brandImageAbsPath": os.path.abspath(brand_img) if os.path.exists(brand_img) else None,
        "fps": 30,
        "width": 1920 if is_longform else 1080,
        "height": 1080 if is_longform else 1920,
        "outputPath": os.path.abspath(output_path),
        "chunks": job_chunks,
        "screenshots": screenshots,
        "avatar": avatar_cfg,
        "captionStyle": CAPTION_STYLES_BY_WEEKDAY[datetime.now().weekday()],
        "enableHookOverlay": os.environ.get("ENABLE_HOOK_OVERLAY", "1") == "1",
        "enableLaserBar": bool(script_json.get("enable_laser_bar", True))
        and os.environ.get("ENABLE_LASER_PROGRESS_BAR", "1") == "1",
        "enablePersistentHeader": os.environ.get("ENABLE_PERSISTENT_HEADER", "1") == "1",
        "enableCtaEndcard": os.environ.get("ENABLE_CTA_ENDCARD", "1") == "1",
        "narrativeFormat": script_json.get("narrative_format", ""),
        "snapZoomTimestamps": snap_zooms,
        "retentionCues": [
            {
                "timestamp": float(c.get("timestamp", 0) or 0),
                "effect": str(c.get("effect", "")),
            }
            for c in (script_json.get("retention_cues") or [])
            if isinstance(c, dict)
        ],
        "hyperframesCards": _extract_hyperframes_cards(script_json, chunks, audio_duration),
        "ctaHeadline": cta_headline,
        "ctaDescription": cta_desc,
        "ctaPillHex": cta_pill_hex,
    }


def _apply_faststart_remux(mp4_path: str) -> bool:
    """Losslessly remux an MP4 with -movflags +faststart for instant mobile playback."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        try:
            import imageio_ffmpeg
            ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return False
    if not ffmpeg_bin or not os.path.exists(mp4_path):
        return False

    tmp_path = f"{mp4_path}.faststart.mp4"
    try:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                mp4_path,
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                tmp_path,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=60,
        )
        if proc.returncode == 0 and os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 0:
            os.replace(tmp_path, mp4_path)
            return True
    except Exception:
        pass
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    return False


def verify_rendered_short_visual_qa(
    mp4_path: str,
    expected_duration: float = 0.0,
    orientation: str = "vertical",
) -> Tuple[bool, List[str]]:
    """
    Post-Render Visual QA Gate (works for both 9:16 Shorts and 16:9 Longform):
    Extracts 4 keyframes (10%, 35%, 65%, 88%) via FFmpeg and checks for:
      - Missing/corrupt file or missing audio/video stream
      - Orientation mismatch (vertical 9:16 vs landscape 16:9)
      - Blank / solid-black / solid-color frames (low RGB std-dev)
      - Frozen video (all sampled keyframes identical)
    Returns (passed, issues).
    """
    issues: List[str] = []
    if not mp4_path or not os.path.exists(mp4_path):
        return False, ["Output MP4 does not exist"]
    if os.path.getsize(mp4_path) < 50_000:
        return False, [f"Output MP4 suspiciously small ({os.path.getsize(mp4_path)} bytes)"]

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        try:
            import imageio_ffmpeg
            ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg_bin = None
    if not ffmpeg_bin:
        return True, []

    duration = float(expected_duration or 0.0)
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin:
        try:
            probe = subprocess.run(
                [
                    ffprobe_bin, "-v", "error",
                    "-show_entries", "stream=codec_type,width,height:format=duration",
                    "-of", "json", mp4_path,
                ],
                capture_output=True, text=True, timeout=15,
            )
            if probe.returncode == 0 and probe.stdout.strip():
                meta = json.loads(probe.stdout)
                streams = meta.get("streams") or []
                v_streams = [s for s in streams if s.get("codec_type") == "video"]
                a_streams = [s for s in streams if s.get("codec_type") == "audio"]
                if not v_streams:
                    issues.append("No video stream found")
                elif orientation == "vertical" and v_streams[0].get("height", 0) <= v_streams[0].get("width", 0):
                    issues.append(
                        f"Expected vertical 9:16 video, got {v_streams[0].get('width')}x{v_streams[0].get('height')}"
                    )
                elif orientation == "landscape" and v_streams[0].get("width", 0) <= v_streams[0].get("height", 0):
                    issues.append(
                        f"Expected landscape 16:9 video, got {v_streams[0].get('width')}x{v_streams[0].get('height')}"
                    )
                if not a_streams:
                    issues.append("No audio stream found")
                fmt_dur = float((meta.get("format") or {}).get("duration") or 0.0)
                if fmt_dur > 0:
                    duration = fmt_dur
        except Exception:
            pass

    if duration <= 0:
        duration = 10.0

    # Extract 4 keyframes across the timeline
    sample_fracs = (0.10, 0.35, 0.65, 0.88)
    tmp_dir = tempfile.mkdtemp(prefix="shorts_qa_")
    frame_paths: List[str] = []
    try:
        for idx, frac in enumerate(sample_fracs):
            ts = round(max(0.1, duration * frac), 2)
            out_png = os.path.join(tmp_dir, f"frame_{idx}.png")
            proc = subprocess.run(
                [ffmpeg_bin, "-y", "-ss", str(ts), "-i", mp4_path, "-vframes", "1", out_png],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20,
            )
            if proc.returncode == 0 and os.path.exists(out_png) and os.path.getsize(out_png) > 0:
                frame_paths.append(out_png)

        if not frame_paths:
            issues.append("FFmpeg could not extract any keyframes from rendered MP4")
            return False, issues

        try:
            from PIL import Image, ImageStat

            blank_count = 0
            thumbs: List[bytes] = []
            for fp in frame_paths:
                with Image.open(fp) as im:
                    rgb = im.convert("RGB")
                    stat = ImageStat.Stat(rgb)
                    if max(stat.stddev) < 4.0 or max(stat.mean) < 3.0:
                        blank_count += 1
                    thumbs.append(rgb.convert("L").resize((32, 32)).tobytes())

            if blank_count >= 2:
                issues.append(f"{blank_count}/{len(frame_paths)} sampled keyframes are blank or solid black")
            if len(thumbs) >= 3 and len(set(thumbs)) == 1:
                issues.append("All sampled keyframes are identical (frozen video)")
        except ImportError:
            pass
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return len(issues) == 0, issues


def render_shorts_with_hyperframes_and_remotion(
    audio_path: str,
    script_json: Dict[str, Any],
    chunks: List[Dict[str, Any]],
    output_path: Optional[str] = None,
    layout: Optional[Dict[str, Any]] = None,
    is_longform: bool = False,
) -> Optional[str]:
    """
    Execute the Hybrid Hyperframes + Remotion render pipeline (9:16 Shorts or 16:9 Longform).
    Returns output MP4 path on success, or None if unavailable/failed so caller
    can fall back to MoviePy cleanly.
    """
    label = "Hybrid Longform 16:9" if is_longform else "Hybrid Shorts"
    if not is_hybrid_renderer_ready():
        print(f"⚠️ [{label}] Node/Hyperframes/Remotion not ready; skipping hybrid renderer.")
        return None

    if not audio_path or not os.path.exists(audio_path):
        print(f"⚠️ [{label}] Missing audio file: {audio_path}")
        return None

    audio_duration = _get_audio_duration(audio_path)
    if audio_duration <= 0:
        print(f"⚠️ [{label}] Invalid audio duration for {audio_path}")
        return None

    today = datetime.now().strftime("%Y-%m-%d")
    if output_path is None:
        prefix = "longform" if is_longform else "video"
        output_path = os.path.join(OUTPUT_DIR, f"{prefix}_{today}.mp4")

    job_dir = os.path.join(OUTPUT_DIR, f"_{'longform' if is_longform else 'shorts'}_hybrid_{int(time.time() * 1000)}")
    os.makedirs(job_dir, exist_ok=True)
    mastered_wav = os.path.join(job_dir, "master_soundtrack.wav")

    try:
        mastered_audio_path = _mix_mastered_audio(
            audio_path=audio_path,
            audio_duration=audio_duration,
            script_json=script_json,
            chunks=chunks,
            out_wav_path=mastered_wav,
        )

        job_payload = build_shorts_job_payload(
            audio_path=audio_path,
            mastered_audio_path=mastered_audio_path,
            audio_duration=audio_duration,
            script_json=script_json,
            chunks=chunks,
            output_path=output_path,
            layout=layout,
            is_longform=is_longform,
        )

        if not job_payload["chunks"]:
            print(f"⚠️ [{label}] No valid chunk visual assets found.")
            return None

        job_json_path = os.path.join(job_dir, "job.json")
        with open(job_json_path, "w", encoding="utf-8") as f:
            json.dump(job_payload, f, indent=2)

        default_timeout = "3600" if is_longform else "1500"
        timeout_env = "LONGFORM_HYBRID_TIMEOUT_SEC" if is_longform else "SHORTS_HYBRID_TIMEOUT_SEC"
        timeout_sec = int(os.environ.get(timeout_env, default_timeout))
        print(
            f"🚀 [{label}] Launching Hyperframes + Remotion render "
            f"({audio_duration:.1f}s, {job_payload['width']}x{job_payload['height']}, "
            f"{len(job_payload['chunks'])} chunks, "
            f"{len(job_payload['hyperframesCards'])} Hyperframes cards)..."
        )
        proc = subprocess.run(
            ["node", RENDER_SHORTS_SCRIPT, "--job", job_json_path],
            cwd=SHORTS_STUDIO_DIR,
            timeout=timeout_sec,
        )
        if proc.returncode != 0:
            print(f"❌ [{label}] Node renderer exited with code {proc.returncode}")
            return None

        if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
            _apply_faststart_remux(output_path)
            qa_env = "ENABLE_LONGFORM_VISUAL_QA" if is_longform else "ENABLE_SHORTS_VISUAL_QA"
            if os.environ.get(qa_env, "1").strip().lower() in ("1", "true", "yes"):
                qa_ok, qa_issues = verify_rendered_short_visual_qa(
                    output_path,
                    expected_duration=audio_duration,
                    orientation="landscape" if is_longform else "vertical",
                )
                if not qa_ok:
                    print(f"❌ [Visual QA] Failed for {output_path}: {'; '.join(qa_issues)}")
                    return None
                print(f"✅ [Visual QA] Passed ({'16:9' if is_longform else '9:16'}, 4 keyframes verified)")
            size_mb = os.path.getsize(output_path) / (1024 * 1024)
            print(f"✅ [{label}] Render succeeded: {output_path} ({size_mb:.1f} MB)")
            return output_path

        print(f"❌ [{label}] Output missing or empty: {output_path}")
        return None
    except Exception as exc:
        import traceback
        print(f"❌ [{label}] Render exception: {exc}")
        traceback.print_exc()
        return None
    finally:
        if os.environ.get("KEEP_SHORTS_JOB_DIR", "0") != "1":
            shutil.rmtree(job_dir, ignore_errors=True)


def render_longform_with_hyperframes_and_remotion(
    audio_path: str,
    script_json: Dict[str, Any],
    chunks: List[Dict[str, Any]],
    output_path: Optional[str] = None,
    layout: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Execute the 16:9 (1920x1080) Hybrid Hyperframes + Remotion Longform render pipeline."""
    return render_shorts_with_hyperframes_and_remotion(
        audio_path=audio_path,
        script_json=script_json,
        chunks=chunks,
        output_path=output_path,
        layout=layout,
        is_longform=True,
    )
