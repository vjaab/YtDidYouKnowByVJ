import os
from unittest.mock import patch

import facebook_comment_responder as fcr


def test_is_spam_or_skip_comment_filters_correctly():
    replied = {"c_done"}
    page_id = "PAGE_123"

    # Already replied in log
    assert fcr.is_spam_or_skip_comment({"id": "c_done", "message": "Nice!", "from": {"id": "U1"}}, page_id, replied)
    # Page's own comment
    assert fcr.is_spam_or_skip_comment({"id": "c_own", "message": "Check link", "from": {"id": "PAGE_123"}}, page_id, replied)
    # Already has replies
    assert fcr.is_spam_or_skip_comment({"id": "c_thr", "message": "Cool", "from": {"id": "U2"}, "comment_count": 1}, page_id, replied)
    # Spam link
    assert fcr.is_spam_or_skip_comment({"id": "c_spam", "message": "Earn $500 daily https://scam.example", "from": {"id": "U3"}}, page_id, replied)
    # Valid viewer comment
    assert not fcr.is_spam_or_skip_comment({"id": "c_ok", "message": "Does this work locally?", "from": {"id": "U4"}, "comment_count": 0}, page_id, replied)


def test_run_comment_responder_replies_and_persists_log(tmp_path, monkeypatch):
    monkeypatch.setenv("FB_PAGE_ID", "PAGE_123")
    monkeypatch.setenv("FB_PAGE_ACCESS_TOKEN", "FAKE_TOKEN")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    log_file = tmp_path / "fb_replied_comments.json"
    posted = []

    fake_posts = [{"id": "post_1", "message": "New open-source AI model runs locally."}]
    fake_comments = [
        {"id": "c_1", "message": "Does it run on Mac?", "from": {"id": "U1", "name": "Alex Chen"}, "comment_count": 0},
        {"id": "c_own", "message": "Source in first comment", "from": {"id": "PAGE_123", "name": "VJ"}, "comment_count": 0},
        {"id": "c_spam", "message": "DM me for crypto profit!", "from": {"id": "U2", "name": "Bot"}, "comment_count": 0},
    ]

    with patch.object(fcr, "fetch_recent_posts", return_value=fake_posts), \
         patch.object(fcr, "fetch_post_comments", return_value=fake_comments), \
         patch.object(fcr, "post_comment_reply", side_effect=lambda cid, txt, tok: posted.append((cid, txt)) or "reply_99"):
        count = fcr.run_comment_responder(max_replies=5, dry_run=False, log_path=log_file)

    assert count == 1
    assert len(posted) == 1
    assert posted[0][0] == "c_1"
    assert "Alex" in posted[0][1]
    assert "c_1" in fcr.load_replied_ids(log_file)
