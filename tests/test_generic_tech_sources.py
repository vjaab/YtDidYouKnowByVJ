"""Tests verifying broad generic tech topic sourcing across multiple sites."""
import os
import sys
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
import trending_engine


def test_generic_tech_mode_and_broad_sources():
    assert config.GENERIC_TECH_MODE is True
    for src in ["tech_news", "google_trends", "hackernews", "youtube", "reddit", "github", "medium"]:
        assert src in config.TRENDING_SOURCES


def test_fetch_all_trending_signals_includes_general_tech_news():
    sample_tech_news = [
        {
            "title": "Apple releases iOS battery privacy update",
            "description": "New iPhone privacy protection limits background tracking.",
            "source": {"name": "The Verge"},
            "url": "https://www.theverge.com/2026/ios-battery-privacy-update",
            "type": "tech_news",
        }
    ]
    sample_github = [
        {
            "title": "GitHub Trending: some/repo",
            "description": "CLI tool",
            "source": {"name": "GitHub"},
            "url": "https://github.com/some/repo",
            "type": "github_trending",
        }
    ]

    with patch.object(trending_engine, "fetch_general_tech_news", return_value=sample_tech_news) as m_news, \
         patch.object(trending_engine, "fetch_google_trending_tech", return_value=[]), \
         patch.object(trending_engine, "fetch_hacker_news_trending", return_value=[]), \
         patch.object(trending_engine, "fetch_youtube_trending_shorts", return_value=[]), \
         patch.object(trending_engine, "fetch_youtube_outlier_trends", return_value=[]), \
         patch.object(trending_engine, "fetch_youtube_most_popular", return_value=[]), \
         patch.object(trending_engine, "fetch_reddit_hot_ai", return_value=[]), \
         patch.object(trending_engine, "fetch_github_trending_ai", return_value=sample_github), \
         patch.object(trending_engine, "fetch_medium_rss", return_value=[]), \
         patch.object(trending_engine, "fetch_huggingface_hub_trending", return_value=[]), \
         patch.object(config, "SOURCE_ROTATION_ENABLED", False):
        results = trending_engine.fetch_all_trending_signals(
            target_country="US",
            category="AI & Tech Tools",
            active_source="all",
        )

    assert m_news.called
    urls = [r["url"] for r in results]
    assert "https://www.theverge.com/2026/ios-battery-privacy-update" in urls
    assert "https://github.com/some/repo" in urls


def test_gemini_script_does_not_drop_general_tech_articles():
    import gemini_script

    articles = [
        {
            "title": "Android hidden WiFi privacy setting drains less battery",
            "description": "A new smartphone feature improves battery life and privacy.",
            "source": {"name": "9to5Google"},
            "url": "https://9to5google.com/android-battery-setting",
            "type": "tech_news",
            "_engagement_score": 85,
        },
        {
            "title": "GitHub Trending: owner/cli-tool",
            "description": "Developer CLI",
            "source": {"name": "GitHub"},
            "url": "https://github.com/owner/cli-tool",
            "type": "github_trending",
            "_engagement_score": 50,
        },
    ]

    captured_prompts = []

    def fake_viability(client, title, desc):
        return {"overall_viable": True, "reason": "Strong mass-appeal tech update"}

    with patch.object(gemini_script, "get_hottest_tech_topic", return_value=None), \
         patch.object(gemini_script, "check_story_uniqueness", return_value=(True, "")), \
         patch.object(gemini_script, "check_shorts_viability_via_gemini", side_effect=fake_viability), \
         patch.object(gemini_script, "_get_active_gemini_key", return_value="mock-key"), \
         patch.object(gemini_script.genai, "Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        def capture_generate_content(*args, **kwargs):
            captured_prompts.append(kwargs.get("contents", ""))
            raise RuntimeError("stop after prompt capture")

        mock_client.models.generate_content.side_effect = capture_generate_content
        try:
            gemini_script._pick_and_generate_script_attempt(
                articles=articles,
                topic_type="news",
                target_country="US",
                target_source="all",
            )
        except Exception:
            pass

    assert captured_prompts, "Expected prompt to be built and sent"
    prompt_text = str(captured_prompts[0])
    assert "https://9to5google.com/android-battery-setting" in prompt_text
    assert "https://github.com/owner/cli-tool" in prompt_text


def test_tech_news_pillars_boosted_in_reach_and_rss():
    import fetch_research_papers as frp

    rss_blob = " ".join(frp.RSS_FEEDS).lower()
    assert "bleepingcomputer" in rss_blob
    assert "thehackersnews" in rss_blob
    assert hasattr(frp, "fetch_global_tech_news_google_rss")

    cyber_art = {
        "title": "Massive ransomware cyber attack hits global cloud provider",
        "description": "Zero-day exploit exposes millions of records worldwide.",
    }
    ceo_art = {
        "title": "NVIDIA CEO Jensen Huang announces next-gen chip upgrade",
        "description": "Global impact on AI infrastructure and power grid.",
    }
    assert trending_engine.compute_audience_reach_multiplier(cyber_art) >= 1.25
    assert trending_engine.compute_audience_reach_multiplier(ceo_art) >= 1.5


def test_shorts_creator_skill_loaded_and_referenced():
    import gemini_script

    assert os.path.exists(gemini_script.SHORTS_CREATOR_SKILL_PATH)
    skill_text = gemini_script._load_shorts_creator_skill()
    assert "English Edutainment Shorts Creator" in skill_text
    assert "Step 1: Hook & Angle Selection" in skill_text
    assert not skill_text.startswith("---")


