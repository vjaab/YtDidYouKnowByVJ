"""Regression tests for Shorts script sanitization and ElevenLabs cloned-voice pronunciation."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import audio_gen as ag


def test_elevenlabs_clean_tts_preserves_normal_english_and_brands():
    raw = (
        "Apple and NVIDIA just updated Claude infrastructure locally for millions of users. "
        "It costs $3.99 with 99.9% uptime and 4.6B parameters."
    )
    cleaned = ag.clean_tts_text(raw, phonetic=True, engine="elevenlabs")

    # Must NOT mangle normal English or major brands with F5-TTS hyphenations
    for expected in ["Apple", "NVIDIA", "Claude", "infrastructure", "locally", "millions", "$3.99", "99.9%", "4.6B"]:
        assert expected in cleaned, f"Expected '{expected}' intact in: {cleaned}"

    for forbidden in ["Clod", "in-fra-struc-ture", "lo-cal-ly", "mil-yun", "In-vid-yah", "three point ninety-nine"]:
        assert forbidden not in cleaned, f"Forbidden mangling '{forbidden}' found in: {cleaned}"


def test_elevenlabs_clean_tts_normalizes_tricky_tech_acronyms_and_versions():
    raw = "Run GGUF models on vLLM behind NGINX with kubectl and CI/CD on v2.5."
    cleaned = ag.clean_tts_text(raw, phonetic=True, engine="elevenlabs")

    assert "G G U F" in cleaned
    assert "V L L M" in cleaned
    assert "Engine X" in cleaned
    assert "kube control" in cleaned
    assert "C I C D" in cleaned
    assert "two point five" in cleaned


def test_elevenlabs_rejects_hyphen_chopped_custom_english_words():
    raw = "Qwen automatically updates your environment."
    cleaned = ag.clean_tts_text(
        raw,
        phonetic=True,
        custom_phonetic_map={"automatically": "aw-to-mat-ik-lee", "Qwen": "Chwen"},
        engine="elevenlabs",
    )
    assert "Chwen" in cleaned
    assert "automatically" in cleaned
    assert "aw-to-mat-ik-lee" not in cleaned


def test_sanitize_script_strips_shorts_skill_cues_and_timestamps():
    raw = (
        "0:00 - 0:04 | [ON-SCREEN TEXT: Stop Doing This] [CUT / ZOOM] "
        "Apple just changed a hidden iPhone setting. "
        "[B-ROLL / SCREEN RECORDING] Open Settings -> Privacy -> Tracking."
    )
    cleaned = ag.clean_tts_text(raw, phonetic=True, engine="elevenlabs")

    assert "0:00" not in cleaned
    assert "ON-SCREEN" not in cleaned
    assert "B-ROLL" not in cleaned
    assert "CUT / ZOOM" not in cleaned
    assert "Apple just changed a hidden iPhone setting." in cleaned
    assert "Open Settings, then Privacy, then Tracking." in cleaned
