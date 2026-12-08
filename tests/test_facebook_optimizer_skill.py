"""Unit tests for the facebook-content-optimizer skill and Facebook caption linter."""
import os
import sys
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import post_to_facebook as ptf
import generate_decorator_images as gdi


def test_facebook_skill_file_exists_and_has_rules():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    skill_path = os.path.join(repo_root, ".agents", "skills", "facebook-content-optimizer", "SKILL.md")
    assert os.path.exists(skill_path)
    txt = open(skill_path, "r", encoding="utf-8").read()
    assert "Zero Outbound Link Penalty" in txt
    assert "Strict Hashtag Cap" in txt


def test_lint_facebook_caption_strips_urls_caps_hashtags_and_adds_question():
    raw = (
        "OpenAI just dropped a faster local coding model. [pause]\n"
        "Swipe left to see the architecture breakdown and check the link in bio!\n"
        "🔗 https://example.com/openai-release\n"
        "#AI #TechNews #OpenAI #Coding #DevTools #MachineLearning"
    )
    cleaned = ptf.lint_facebook_caption(raw)

    assert "https://" not in cleaned
    assert "[pause]" not in cleaned.lower()
    assert "link in bio" not in cleaned.lower()
    assert "swipe left" not in cleaned.lower()
    assert "?" in cleaned  # Discussion prompt added for FB engagement
    tags = [w for w in cleaned.split() if w.startswith("#")]
    assert len(tags) == 3
    assert tags == ["#AI", "#TechNews", "#OpenAI"]


def test_generate_caption_facebook_platform_format():
    carousel = {
        "headline": "Apple Ships Local AI Runtime",
        "summary": "On-device inference now runs 2x faster without cloud latency.",
        "source": "The Verge",
        "source_url": "https://theverge.com/apple-ai",
        "date": "07 Dec 26",
    }
    hashtags = "#AI #Apple #TechNews #Developers #Coding #Mobile"
    fb_cap = gdi.generate_caption(carousel, hashtags, platform="facebook")

    assert "https://" not in fb_cap
    assert "?" in fb_cap
    tags = [w for w in fb_cap.split() if w.startswith("#")]
    assert len(tags) == 3


def test_post_to_facebook_applies_linter_before_graph_api():
    captured = {}

    def fake_post(url, data=None, files=None, timeout=30):
        captured["data"] = dict(data or {})
        resp = MagicMock()
        resp.json.return_value = {"id": "fb_post_999"}
        resp.raise_for_status.return_value = None
        return resp

    with patch.object(ptf, "FB_PAGE_ID", "12345"), \
         patch.object(ptf, "FB_PAGE_ACCESS_TOKEN", "secret-token"), \
         patch.object(ptf, "_post_fb_with_ai_fallback", side_effect=fake_post):
        post_id = ptf.post_to_facebook(
            "https://cdn.example.com/slide1.jpg",
            "Big GPU launch today!\n🔗 https://example.com/gpu\n#GPU #AI #Tech #Hardware #Cloud",
        )

    assert post_id == "fb_post_999"
    sent_caption = captured["data"]["caption"]
    assert "https://example.com/gpu" not in sent_caption
    assert len([w for w in sent_caption.split() if w.startswith("#")]) == 3


def test_format_facebook_caption_no_cutoff_no_dangling_source_and_3_tags():
    import main as shorts_main

    raw_desc = (
        "Your Apple Watch is lying.\n\n"
        "Did you know older sensors miss periods of hidden data. The new\n\n"
        "📰 Source: https://example.com/watch\n"
    )
    tags = ["#Apple", "#Smartwatch", "#AppleWatch", "#HealthTech", "#Gadgets", "#WearableTech"]
    cap = shorts_main.format_facebook_caption(
        raw_desc, tags, youtube_url="https://youtu.be/abc", script_data={"hook_text": "Apple Watch hidden sensor"}
    )
    assert "📰 Source:" not in cap
    assert "The new" not in cap
    assert "hidden data." in cap
    assert len([w for w in cap.split() if w.startswith("#")]) == 3
