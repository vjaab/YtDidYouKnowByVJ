# -*- coding: utf-8 -*-
"""
video_gen.py — Hyperframes + Remotion-ONLY Video Rendering Entrypoint.

All 9:16 Shorts and 16:9 Longform videos are rendered exclusively through the
Hybrid Hyperframes + Remotion engine (`shorts_video_composer.py` + `shorts_studio/`).
Legacy MoviePy, MoneyPrinterTurbo, and Whiteboard video renderers have been removed.
"""

import gc
import math
import os
from datetime import datetime

import numpy as np

from config import ASSETS_DIR, OUTPUT_DIR

# Shared constants kept for audio mastering & character skin metadata
TOGGLE_FLIP_OFFSET_SEC = 0.0
SHORTS_AVATAR_START_TIME = 2.2  # Frame 0 hook protection for Shorts (avatar_start_time = 2.2)


# ─────────────────────────────────────────────────────────────────────────────
# 1. PYDUB AUDIO MASTERING ENGINE (used by shorts_video_composer.py)
# ─────────────────────────────────────────────────────────────────────────────
def _mix_and_master_audio(
    voice_path,
    bgm_path,
    sfx_cues,
    chunks,
    retention_hooks,
    output_duration,
    bgm_volume_config,
    output_path,
    fact_timestamps=None,
    retention_map=None,
):
    """
    Composes and masters the video soundtrack using Pydub:
    1. Load voiceover (44.1kHz stereo).
    2. Loop BGM with sidechain speech ducking + dynamic energy curve.
    3. Mix subtle room tone and cached SFX cues.
    4. Normalize to -1.0dB headroom and export WAV.
    """
    from pydub import AudioSegment
    from pydub.effects import normalize

    print("🎙️ Starting Pydub Audio Mastering Engine...")

    voice = AudioSegment.from_file(voice_path).set_frame_rate(44100).set_channels(2)
    target_duration_ms = int(output_duration * 1000)

    sfx_cues = list(sfx_cues) if sfx_cues is not None else []
    if fact_timestamps:
        for ft in fact_timestamps:
            start_s = float(ft.get("approx_start_seconds", 0))
            if 2.0 < start_s < output_duration:
                sfx_cues.append({"type": "glitch", "timestamp": start_s})

    from config import ENABLE_DYNAMIC_BGM_CURVE, ENABLE_STRATEGIC_SFX

    if ENABLE_STRATEGIC_SFX and retention_map:
        for pi in retention_map.get("pattern_interrupts", []):
            pi_time_s = pi.get("at_word", 0) / 3.0
            pi_type = pi.get("type", "contradiction")
            if pi_type in ("contradiction", "stat_bomb"):
                sfx_type = "glitch"
            elif pi_type in ("rhetorical_question", "direct_address"):
                sfx_type = "pop"
            else:
                sfx_type = "woosh"
            if pi_time_s < output_duration:
                sfx_cues.append({"type": sfx_type, "timestamp": pi_time_s})

    ducked_bgm = AudioSegment.silent(duration=target_duration_ms, frame_rate=44100).set_channels(2)
    if bgm_path and os.path.exists(bgm_path) and os.path.getsize(bgm_path) > 0:
        try:
            bgm = AudioSegment.from_file(bgm_path).set_frame_rate(44100).set_channels(2)
            looped_bgm = AudioSegment.empty()
            while len(looped_bgm) < target_duration_ms:
                looped_bgm += bgm
            looped_bgm = looped_bgm[:target_duration_ms]

            step_ms = 20
            n_steps = max(1, target_duration_ms // step_ms)

            speech_active = np.zeros(n_steps)
            for c in chunks or []:
                s_idx = max(0, int(c.get("start", 0) * 1000 / step_ms))
                e_idx = min(n_steps - 1, int(c.get("end", 0) * 1000 / step_ms))
                if s_idx <= e_idx:
                    speech_active[s_idx : e_idx + 1] = 1.0

            silence_active = np.ones(n_steps)
            for cue in retention_hooks or []:
                if cue.get("effect") in ("zoom_snap", "flash_accent"):
                    cue_t = float(cue.get("timestamp", 0))
                    s_sil = max(0, int((cue_t - 0.2) * 1000 / step_ms))
                    e_sil = min(n_steps - 1, int((cue_t + 0.2) * 1000 / step_ms))
                    silence_active[s_sil : e_sil + 1] = 0.0

            duck_envelope = np.zeros(n_steps)
            alpha_att = 1.0 - math.exp(-step_ms / 80.0)
            alpha_rel = 1.0 - math.exp(-step_ms / 500.0)
            cur_duck = 0.0
            for i in range(n_steps):
                tgt = speech_active[i]
                cur_duck += (tgt - cur_duck) * (alpha_att if tgt > cur_duck else alpha_rel)
                duck_envelope[i] = cur_duck

            smooth_sil = np.ones(n_steps)
            a_sa = 1.0 - math.exp(-step_ms / 30.0)
            a_sr = 1.0 - math.exp(-step_ms / 120.0)
            cur_sil = 1.0
            for i in range(n_steps):
                tgt = silence_active[i]
                cur_sil += (tgt - cur_sil) * (a_sa if tgt < cur_sil else a_sr)
                smooth_sil[i] = cur_sil

            base_bgm_gain_db = 20 * math.log10(bgm_volume_config) if bgm_volume_config > 0 else -100.0
            bgm_chunks = []
            for i in range(n_steps):
                chunk_start = i * step_ms
                bgm_chunk = looped_bgm[chunk_start : chunk_start + step_ms]
                vol_mult = (1.5 * (1.0 - duck_envelope[i]) + 0.30 * duck_envelope[i]) * smooth_sil[i]
                prog = i / max(1, n_steps)
                if ENABLE_DYNAMIC_BGM_CURVE:
                    if prog < 0.06:
                        vol_mult *= 1.5
                    elif prog < 0.80:
                        vol_mult *= 0.90
                    elif prog < 0.92:
                        vol_mult *= 0.90 + 0.45 * ((prog - 0.80) / 0.12)
                    else:
                        vol_mult *= 0.6
                if chunk_start < 3500:
                    vol_mult = max(vol_mult * 1.35, 0.75)
                if chunk_start > target_duration_ms - 5000:
                    vol_mult *= 0.3

                gain_db = -100.0 if (vol_mult < 0.0001 or base_bgm_gain_db < -90.0) else (
                    base_bgm_gain_db + 20 * math.log10(vol_mult)
                )
                bgm_chunks.append(bgm_chunk.apply_gain(gain_db))

            ducked_bgm = bgm_chunks[0]
            for seg in bgm_chunks[1:]:
                ducked_bgm += seg
            ducked_bgm = ducked_bgm.fade_out(min(2000, max(100, len(ducked_bgm) // 4)))
            print("   🎵 BGM looped and processed with sidechain compression.")
        except Exception as exc:
            print(f"   ⚠️ BGM processing failed: {exc}")

    composite = ducked_bgm.overlay(voice, position=0)

    sfx_cache = {}

    def get_sfx(ctype):
        key = str(ctype).lower().strip()
        if key not in sfx_cache:
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "sfx", f"{key}.wav")
            if os.path.exists(path) and os.path.getsize(path) > 0:
                try:
                    sfx_cache[key] = AudioSegment.from_file(path).set_frame_rate(44100).set_channels(2)
                except Exception:
                    sfx_cache[key] = None
            else:
                sfx_cache[key] = None
        return sfx_cache.get(key)

    sfx_count = 0
    last_sfx_ms = -2000
    for cue in sfx_cues:
        if sfx_count >= 12:
            break
        ctype = cue.get("type", "woosh").lower()
        cue_ts = float(cue.get("timestamp", 0))
        pos_ms = int(cue_ts * 1000)
        if pos_ms - last_sfx_ms < 800 or cue_ts >= output_duration:
            continue
        raw_sfx = get_sfx(ctype)
        if raw_sfx:
            atten = {"woosh": 10, "pop": 6, "glitch": 4, "bass": 2}.get(ctype, 8)
            composite = composite.overlay(raw_sfx - atten, position=pos_ms)
            sfx_count += 1
            last_sfx_ms = pos_ms

    sfx_cache.clear()
    gc.collect()

    mastered = normalize(composite, headroom=1.0)
    mastered.export(output_path, format="wav")
    print(f"⭐ Audio mastering complete! Output saved to: {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. VJ ALTER-EGO & CO-HOST REGISTRIES (metadata used by script/thumbnail gen)
# ─────────────────────────────────────────────────────────────────────────────
VJ_ALTER_EGO_REGISTRY = {
    "hacker": {
        "name": "Cyber VJ",
        "tag": "🛡️ CYBER VJ",
        "description": "Cybersecurity & digital exploits specialist",
        "paths": [
            os.path.join(ASSETS_DIR, "characters", "vj_hacker.png"),
            os.path.join(ASSETS_DIR, "characters", "vj", "hacker.png"),
        ],
        "keywords": [
            "hack", "hacker", "exploit", "zero-day", "zeroday", "malware", "ransomware",
            "cyber", "breach", "backdoor", "vulnerability", "ddos", "dark web", "firewall",
            "phishing", "spyware", "security flaw", "infiltrat", "bypass",
        ],
        "accent_color": (0, 242, 254),
    },
    "detective": {
        "name": "Detective VJ",
        "tag": "🔍 DETECTIVE VJ",
        "description": "Tech detective investigating hidden settings & mysteries",
        "paths": [
            os.path.join(ASSETS_DIR, "characters", "vj_detective.png"),
            os.path.join(ASSETS_DIR, "characters", "vj", "detective.png"),
        ],
        "keywords": [
            "detective", "secret", "hidden", "mystery", "investigat", "deleted", "myth",
            "uncovered", "behind the scenes", "easter egg", "expose", "truth", "conspiracy",
            "confidential", "banned", "unsolved", "declassified", "hidden setting",
            "why apple", "why google", "the real reason", "what happened",
        ],
        "accent_color": (255, 184, 0),
    },
    "hologram": {
        "name": "Holo VJ",
        "tag": "⚡ HOLO VJ",
        "description": "Futuristic cyan wireframe hologram for quantum AI & 2050 tech",
        "paths": [
            os.path.join(ASSETS_DIR, "characters", "vj_hologram.png"),
            os.path.join(ASSETS_DIR, "characters", "vj", "hologram.png"),
        ],
        "keywords": [
            "hologram", "quantum", "singularity", "future", "futuristic", "neural",
            "brain-computer", "bci", "cyborg", "2050", "superintelligence", "agi",
            "sci-fi", "digital twin", "nanotech", "teleportation", "metaverse", "robotics",
        ],
        "accent_color": (0, 240, 255),
    },
}

COHOST_MASCOT_REGISTRY = {
    "byte": {"name": "Byte", "tag": "🤖 BYTE", "role": "Curious AI Robot Co-Host", "keywords": ["ai", "robot", "chatgpt", "gemini", "claude", "algorithm", "intelligence", "neural", "software"]},
    "phone": {"name": "Phony", "tag": "📱 PHONE", "role": "Smartphone & Mobile Co-Host", "keywords": ["phone", "smartphone", "iphone", "android", "mobile", "app", "touchscreen", "cellular", "5g", "sim", "screen"]},
    "computer": {"name": "Compute", "tag": "💻 COMPUTER", "role": "PC & Code Co-Host", "keywords": ["computer", "laptop", "pc", "linux", "windows", "macbook", "code", "programming", "software", "terminal"]},
    "server": {"name": "Server", "tag": "🗄️ SERVER", "role": "Cloud & Infrastructure Co-Host", "keywords": ["server", "cloud", "datacenter", "data center", "submarine", "underwater cable", "internet backbone", "fiber optic"]},
    "chip": {"name": "Silicon", "tag": "⚡ CHIP", "role": "Semiconductor & Hardware Co-Host", "keywords": ["chip", "semiconductor", "transistor", "nanometer", "gpu", "tpu", "nvidia", "silicon", "processor", "hardware"]},
    "controller": {"name": "Pixel", "tag": "🎮 CONTROLLER", "role": "Gaming & Graphics Co-Host", "keywords": ["game", "gaming", "controller", "playstation", "ps5", "xbox", "nintendo", "unreal engine", "ray tracing", "gta"]},
    "camera": {"name": "Optic", "tag": "📷 CAMERA", "role": "Imaging & Optics Co-Host", "keywords": ["camera", "photo", "lens", "pixel", "sensor", "aperture", "optical", "shutter", "zoom"]},
    "watch": {"name": "Chrono", "tag": "⌚ WATCH", "role": "Wearable & Health Tech Co-Host", "keywords": ["watch", "smartwatch", "heart rate", "biometric", "pulse", "wearable", "chrono", "apple watch"]},
    "drone": {"name": "Aero", "tag": "🛸 DRONE", "role": "Aviation & Robotics Co-Host", "keywords": ["drone", "satellite", "gps", "flying", "orbit", "space", "uav", "aerospace"]},
    "vr": {"name": "Visor", "tag": "🥽 VR", "role": "Spatial & Metaverse Co-Host", "keywords": ["vr", "ar", "headset", "spatial", "metaverse", "vision pro", "quest", "virtual reality"]},
    "earbuds": {"name": "Wave", "tag": "🎧 EARBUDS", "role": "Audio & Sound Co-Host", "keywords": ["earbuds", "headphone", "audio", "noise cancell", "sound", "acoustics", "airpods"]},
    "battery": {"name": "Volt", "tag": "🔋 BATTERY", "role": "Energy & Power Co-Host", "keywords": ["battery", "charge", "lithium", "power bank", "overheat", "voltage", "energy", "mah"]},
}


def get_vj_alter_ego_skin(topic_text="", category="", script_text="", requested_skin=None):
    """Resolve contextual alter-ego skin for VJ."""
    req = (requested_skin or "").strip().lower()
    if req in VJ_ALTER_EGO_REGISTRY:
        info = VJ_ALTER_EGO_REGISTRY[req]
        for p in info["paths"]:
            if os.path.exists(p):
                return {"skin": req, "name": info["name"], "tag": info["tag"], "path": p, "accent_color": info["accent_color"]}

    corpus = f"{topic_text} {category} {script_text}".lower()
    for skin_key, info in VJ_ALTER_EGO_REGISTRY.items():
        if any(kw in corpus for kw in info["keywords"]):
            for p in info["paths"]:
                if os.path.exists(p):
                    return {"skin": skin_key, "name": info["name"], "tag": info["tag"], "path": p, "accent_color": info["accent_color"]}

    return {
        "skin": "standard",
        "name": "VJ Standard",
        "tag": "👨‍💻 VJ",
        "path": os.path.join(ASSETS_DIR, "video", "vj_tech_ai.mp4"),
        "accent_color": (0, 210, 255),
    }


def get_cohost_sidekick_for_topic(topic_text="", category="", script_text="", requested_mascot=None):
    """Select the thematic gadget mascot companion metadata for a topic."""
    req = (requested_mascot or "").strip().lower()
    selected_mascot = "byte"
    if req in COHOST_MASCOT_REGISTRY:
        selected_mascot = req
    else:
        corpus = f"{topic_text} {category} {script_text}".lower()
        for mascot_key, meta in COHOST_MASCOT_REGISTRY.items():
            if any(kw in corpus for kw in meta["keywords"]):
                selected_mascot = mascot_key
                break

    meta = COHOST_MASCOT_REGISTRY[selected_mascot]
    char_dir = os.path.join(ASSETS_DIR, "characters", selected_mascot)
    emotions = {}
    for emo in ("neutral", "curious", "excited", "thinking", "shocked", "smug"):
        for cand in (
            os.path.join(char_dir, f"{emo}.png"),
            os.path.join(ASSETS_DIR, "characters", f"{selected_mascot}_{emo}.png"),
            os.path.join(ASSETS_DIR, "characters", f"{selected_mascot}_neutral.png"),
        ):
            if os.path.exists(cand):
                emotions[emo] = cand
                break

    if not emotions:
        fallback_dir = os.path.join(ASSETS_DIR, "characters", "byte")
        for emo in ("neutral", "curious", "excited", "thinking", "shocked", "smug"):
            p = os.path.join(fallback_dir, f"{emo}.png")
            if os.path.exists(p):
                emotions[emo] = p
        selected_mascot = "byte"
        meta = COHOST_MASCOT_REGISTRY["byte"]

    return {
        "mascot": selected_mascot,
        "name": meta["name"],
        "tag": meta["tag"],
        "role": meta["role"],
        "emotions": emotions,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3. HYPERFRAMES + REMOTION-ONLY VIDEO RENDER ENTRYPOINT
# ─────────────────────────────────────────────────────────────────────────────
def create_video(audio_path, script_json, chunks, output_path=None):
    """Render a 9:16 Short or 16:9 Longform video exclusively via Hyperframes + Remotion."""
    return _create_video_internal(audio_path, script_json, chunks, output_path=output_path)


def _create_video_internal(audio_path, script_json, chunks, output_path=None):
    """
    Single-engine Hyperframes + Remotion render entrypoint.
    No MoviePy, MoneyPrinterTurbo, or Whiteboard fallbacks.
    """
    if not chunks:
        print("ERROR: no chunks provided to create_video")
        return None
    if not audio_path or not os.path.exists(audio_path):
        print(f"ERROR: audio file missing: {audio_path}")
        return None

    is_longform = script_json.get("is_longform", False) or script_json.get("aspect_ratio") == "16:9"
    if output_path is None:
        today = datetime.now().strftime("%Y-%m-%d")
        prefix = "longform" if is_longform else "video"
        output_path = os.path.join(OUTPUT_DIR, f"{prefix}_{today}.mp4")

    layout = {}
    try:
        from layout_engine import select_daily_layout
        layout = select_daily_layout(script_json.get("sub_category", "AI & Tech Tools"))
    except Exception:
        pass

    from shorts_video_composer import (
        assign_hyperframes_remotion_visuals,
        render_longform_with_hyperframes_and_remotion,
        render_shorts_with_hyperframes_and_remotion,
    )

    # Ensure every chunk has a valid Hyperframes + Remotion visual definition
    if not any(c.get("visual_type") == "motion" or (c.get("visual_path") and os.path.exists(c["visual_path"])) for c in chunks):
        chunks = assign_hyperframes_remotion_visuals(chunks, script_json=script_json)

    if is_longform:
        print("✨ Rendering 16:9 Longform exclusively with Hyperframes + Remotion...")
        return render_longform_with_hyperframes_and_remotion(
            audio_path=audio_path,
            script_json=script_json,
            chunks=chunks,
            output_path=output_path,
            layout=layout,
        )

    print("✨ Rendering 9:16 Short exclusively with Hyperframes + Remotion...")
    return render_shorts_with_hyperframes_and_remotion(
        audio_path=audio_path,
        script_json=script_json,
        chunks=chunks,
        output_path=output_path,
        layout=layout,
    )
