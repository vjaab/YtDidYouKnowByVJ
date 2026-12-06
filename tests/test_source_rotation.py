import unittest
import os
import json
import tempfile
import sys

# Add parent directory to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import SOURCE_SEQUENCE, TRENDING_SOURCES
from topic_tracker import (
    get_next_topic_source,
    record_topic_source,
    detect_source_from_url,
    record_story,
    load_tracker
)
from trending_engine import compute_engagement_score


class TestSequentialSourceRotation(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.TemporaryDirectory()
        self.tracker_file = os.path.join(self.test_dir.name, "test_news_log.json")
        self.state_file = os.path.join(self.test_dir.name, "test_source_tracker.json")

    def tearDown(self):
        self.test_dir.cleanup()

    def test_source_sequence_configuration(self):
        self.assertIn("tech_news", SOURCE_SEQUENCE)
        self.assertIn("google_trends", SOURCE_SEQUENCE)
        self.assertIn("hackernews", SOURCE_SEQUENCE)
        self.assertIn("github", TRENDING_SOURCES)
        self.assertIn("medium", TRENDING_SOURCES)
        self.assertIn("huggingface_hub", TRENDING_SOURCES)
        self.assertIn("tech_news", TRENDING_SOURCES)

    def test_detect_source_from_url(self):
        self.assertEqual(detect_source_from_url("https://github.com/torvalds/linux"), "github")
        self.assertEqual(detect_source_from_url("https://medium.com/@author/great-ai-article"), "medium")
        self.assertEqual(detect_source_from_url("https://towardsdatascience.com/fast-rag"), "medium")
        self.assertEqual(detect_source_from_url("https://towardsdev.com/tools-for-devs"), "medium")
        self.assertEqual(detect_source_from_url("https://huggingface.co/models/deepseek-ai"), "huggingface_hub")
        self.assertEqual(detect_source_from_url("https://huggingface.co/datasets/wikipedia"), "huggingface_hub")
        self.assertEqual(detect_source_from_url("https://news.ycombinator.com/item?id=123"), "hackernews")
        self.assertEqual(detect_source_from_url("https://www.theverge.com/2026/tech-update"), "tech_news")
        self.assertIsNone(detect_source_from_url(""))

    def test_cold_start_defaults_to_first_source(self):
        next_source = get_next_topic_source(tracker_file=self.tracker_file, state_file=self.state_file)
        self.assertEqual(next_source, SOURCE_SEQUENCE[0])

    def test_sequential_rotation_cycle(self):
        seen = []
        for expected in SOURCE_SEQUENCE:
            nxt = get_next_topic_source(tracker_file=self.tracker_file, state_file=self.state_file)
            self.assertEqual(nxt, expected)
            seen.append(nxt)
            record_topic_source(nxt, state_file=self.state_file)

        # Wraps back around to the first source
        wrapped = get_next_topic_source(tracker_file=self.tracker_file, state_file=self.state_file)
        self.assertEqual(wrapped, SOURCE_SEQUENCE[0])
        self.assertEqual(seen, SOURCE_SEQUENCE)

    def test_rotation_from_news_log_history(self):
        last_src = SOURCE_SEQUENCE[-1]
        initial_tracker = {
            "used_titles": [],
            "history": [
                {
                    "date": "2026-09-20",
                    "title": "A Cool Tool",
                    "news_source_url": "https://github.com/foo/bar",
                    "topic_source": "github"
                },
                {
                    "date": "2026-09-22",
                    "title": "Latest Tech Story",
                    "news_source_url": "https://www.theverge.com/story",
                    "topic_source": last_src
                }
            ]
        }
        with open(self.tracker_file, "w") as f:
            json.dump(initial_tracker, f)

        # State file doesn't exist yet, should infer from history and wrap to SOURCE_SEQUENCE[0]
        next_source = get_next_topic_source(tracker_file=self.tracker_file, state_file=self.state_file)
        self.assertEqual(next_source, SOURCE_SEQUENCE[0])

    def test_record_story_stores_topic_source(self):
        record_story(
            title="Medium AI Story",
            news_headline="Big AI Update",
            subcategory="AI Tools",
            companies=["OpenAI"],
            keywords=["AI"],
            breaking_news_level=8,
            voice_used="en-US-GuyNeural",
            youtube_url="https://youtube.com/shorts/123",
            news_source_url="https://medium.com/@dev/big-ai-update",
            topic_type="tools",
            topic_source="medium",
            tracker_file=self.tracker_file
        )

        tracker = load_tracker(self.tracker_file)
        history = tracker.get("history", [])
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0].get("topic_source"), "medium")

    def test_medium_engagement_score(self):
        med_art = {
            "title": "Medium: Future of AI",
            "type": "medium_rss",
            "_engagement": {"curated_score": 35, "tag": "artificial-intelligence"}
        }
        score = compute_engagement_score(med_art)
        self.assertGreaterEqual(score, 60)


if __name__ == "__main__":
    unittest.main()
