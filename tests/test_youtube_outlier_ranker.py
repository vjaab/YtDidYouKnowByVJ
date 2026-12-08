"""Unit tests for YouTube Tech Shorts Outlier Ranker."""
import os
import sys
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import youtube_outlier_ranker as yor


def test_fetch_youtube_tech_outliers_computes_velocity_and_ratio():
    now = datetime.now(timezone.utc)
    pub_fast = (now - timedelta(hours=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
    pub_slow = (now - timedelta(hours=40)).strftime("%Y-%m-%dT%H:%M:%SZ")

    search_resp = MagicMock(status_code=200)
    search_resp.json.return_value = {
        "items": [{"id": {"videoId": "vid1"}}, {"id": {"videoId": "vid2"}}]
    }

    stats_resp = MagicMock(status_code=200)
    stats_resp.json.return_value = {
        "items": [
            {
                "id": "vid1",
                "snippet": {"title": "Nvidia Blackwell Ultra Shocked Everyone", "channelTitle": "TechLab", "publishedAt": pub_fast},
                "statistics": {"viewCount": "250000"},
            },
            {
                "id": "vid2",
                "snippet": {"title": "Minor CSS update notes", "channelTitle": "DevNotes", "publishedAt": pub_slow},
                "statistics": {"viewCount": "8000"},
            },
        ]
    }

    with patch.object(yor.requests, "get", side_effect=[search_resp, stats_resp]):
        outliers = yor.fetch_youtube_tech_outliers(api_key="test-yt-key", use_cache=False)

    assert len(outliers) == 2
    assert outliers[0]["video_id"] == "vid1"
    assert outliers[0]["velocity"] > outliers[1]["velocity"]
    assert outliers[0]["outlier_ratio"] > 1.0
    assert "nvidia" in outliers[0]["keywords"]


def test_boost_articles_with_youtube_outliers_promotes_matching_story():
    articles = [
        {"title": "Quarterly enterprise ERP patch released", "description": "Routine bug fixes.", "_rank_score": 50.0},
        {"title": "Nvidia unveils Blackwell Ultra AI chip", "description": "Major leap in inference speed.", "_rank_score": 45.0},
    ]
    outliers = [
        {
            "title": "Nvidia Blackwell Ultra AI Chip Breaks Records",
            "views": 300000,
            "outlier_ratio": 2.8,
            "keywords": ["nvidia", "blackwell", "ultra", "chip"],
        }
    ]

    ranked, used = yor.boost_articles_with_youtube_outliers(articles, outliers=outliers)
    assert len(used) == 1
    assert ranked[0]["title"].startswith("Nvidia unveils Blackwell")
    assert ranked[0]["_outlier_boost"] > 0
    assert "nvidia" in ranked[0]["_youtube_outlier_keywords"]

    hint = yor.build_outlier_prompt_hint(used)
    assert "LIVE YOUTUBE SHORTS OUTLIER MOMENTUM" in hint
    assert "Nvidia Blackwell Ultra" in hint
