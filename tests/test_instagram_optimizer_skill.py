"""Unit tests for the instagram-content-optimizer skill and pipeline wiring."""
import os
import sys
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ai_news_carousel as anc
import post_to_instagram as pti


def test_instagram_skill_injected_into_carousel_prompt():
    anc._IG_SKILL_CACHE = None
    skill_text = anc._load_instagram_optimizer_skill()
    assert "125-Character Fold Rule" in skill_text

    story = {
        "title": "Anthropic launches new Claude model",
        "description": "Faster reasoning and lower latency for developers.",
        "source": {"name": "TechCrunch"},
        "url": "https://example.com/claude",
    }
    topic_intel = {
        "primary_entity": "Claude",
        "topic_type": "model_release",
        "domain": "ai_ml",
        "audience": ["engineers"],
        "key_questions": ["What changed?"],
    }
    research_brief = {
        "versions": ["4.0"],
        "param_sizes": [],
        "context_windows": [],
        "metrics": [],
        "benchmarks": [],
        "technologies": ["Claude"],
        "unspecified_aspects": [],
    }
    archetype = {
        "name": "Model Release",
        "story_angle": "technical_breakdown",
        "conditional_rules": "Stay factual.",
        "narrative_roles": [
            {"role": "hook", "layout": "cover", "eyebrow": "{ENTITY}", "focus": "Hook"},
        ],
    }

    prompt = anc.build_carousel_prompt(story, topic_intel, research_brief, archetype, slide_count=1)
    assert "INSTAGRAM CONTENT OPTIMIZER SKILL GUIDELINES" in prompt
    assert "125-Character Fold Rule" in prompt
    assert "strictly under 22 words" in prompt
    assert "Deep contextual paragraph" not in prompt


def test_lint_instagram_caption_cleans_yt_cta_and_fold():
    raw = (
        "Most devs still deploy AI agents without guardrails! [pause] "
        "Here is the 3-step architecture that prevents runaway token bills in production.\n"
        "Check the link in pinned comment and subscribe to my channel for more.\n\n\n"
        "#AIEngineering #TechNews"
    )
    cleaned = pti.lint_instagram_caption(raw, post_type="carousel")
    lines = cleaned.split("\n")

    # Line 1 sits cleanly inside Instagram's 125-char "...more" preview fold
    assert len(lines[0]) <= 125
    assert lines[0] == "Most devs still deploy AI agents without guardrails!"
    # Breathing room after Line 1
    assert lines[1] == ""
    # No script artifacts or YouTube-only CTA phrases
    assert "[pause]" not in cleaned.lower()
    assert "pinned comment" not in cleaned.lower()
    assert "subscribe to my channel" not in cleaned.lower()
    assert "save this post" in cleaned.lower()
    assert "follow for daily ai & tech updates" in cleaned.lower()


def test_lint_instagram_caption_enforces_max_length():
    long_caption = "Big AI breakthrough today.\n\n" + ("word " * 600)
    cleaned = pti.lint_instagram_caption(long_caption)
    assert len(cleaned) <= pti.IG_MAX_CAPTION_CHARS
    assert cleaned.endswith("…")


def test_post_to_instagram_applies_caption_linter():
    captured = {}

    def fake_upload_carousel(paths, caption):
        captured["caption"] = caption
        return True, "ig_post_123"

    with patch.object(pti, "upload_carousel_to_instagram", side_effect=fake_upload_carousel), \
         patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "", "TELEGRAM_CHAT_ID": ""}):
        post_id = pti.post_to_instagram(
            "slide1.png,slide2.png",
            "New AI chip just dropped. [beat] Check the link in pinned comment!",
        )

    assert post_id == "ig_post_123"
    assert "[beat]" not in captured["caption"]
    assert "pinned comment" not in captured["caption"].lower()
