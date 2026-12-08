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

    lf_hint = yor.build_outlier_prompt_hint(used, format_label="LONGFORM")
    assert "LIVE YOUTUBE LONGFORM OUTLIER MOMENTUM" in lf_hint


def test_longform_storytelling_flow_and_landscape_qa_gate(tmp_path):
    import json as _json
    from PIL import Image, ImageDraw
    import gemini_script_longform as gsl
    import shorts_video_composer as svc

    flows = [
        gsl.select_longform_storytelling_flow(day_offset=i)["id"]
        for i in range(len(gsl.LONGFORM_STORYTELLING_FLOWS))
    ]
    assert len(set(flows)) == len(gsl.LONGFORM_STORYTELLING_FLOWS)

    fake_mp4 = tmp_path / "longform.mp4"
    fake_mp4.write_bytes(b"L" * 80_000)

    probe_16x9 = MagicMock(
        returncode=0,
        stdout=_json.dumps({
            "streams": [
                {"codec_type": "video", "width": 1920, "height": 1080},
                {"codec_type": "audio"},
            ],
            "format": {"duration": "420.0"},
        }),
    )
    idx = {"n": 0}

    def fake_run(cmd, **kwargs):
        if "ffprobe" in cmd[0]:
            return probe_16x9
        out_png = cmd[-1]
        img = Image.new("RGB", (320, 180), (12, 16, 30))
        d = ImageDraw.Draw(img)
        n = idx["n"]
        idx["n"] += 1
        d.rectangle([20 + n * 25, 30, 180 + n * 25, 140], fill=(0, 229, 255))
        img.save(out_png)
        return MagicMock(returncode=0)

    with patch.object(svc.shutil, "which", side_effect=lambda b: f"/usr/bin/{b}"), \
         patch.object(svc.subprocess, "run", side_effect=fake_run):
        ok, issues = svc.verify_rendered_short_visual_qa(
            str(fake_mp4), expected_duration=420.0, orientation="landscape"
        )
    assert ok is True
    assert issues == []
