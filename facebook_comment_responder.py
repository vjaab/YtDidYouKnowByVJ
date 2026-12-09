#!/usr/bin/env python3
"""
facebook_comment_responder.py — Automated First-Hour Comment Responder for Facebook Page.

Inspired by `sergebulaev/facebook-skills` community engagement guidelines:
- Fetches recent Facebook Page posts and unreplied top-level comments
- Skips the Page's own comments, already-replied threads, and obvious link/spam comments
- Generates concise, human-sounding 1-2 sentence replies (via Gemini with clean fallback)
  designed to spark back-and-forth conversation threads that boost organic reach
- Persists replied comment IDs in `logs/fb_replied_comments.json` to prevent duplicates
"""

import argparse
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import requests
from dotenv import load_dotenv

load_dotenv()

GRAPH_API_VERSION = "v25.0"
GRAPH_API_BASE = f"https://graph.facebook.com/{GRAPH_API_VERSION}"
REPLIED_LOG_PATH = Path(__file__).parent / "logs" / "fb_replied_comments.json"

_SPAM_RE = re.compile(
    r"(https?://|www\.|wa\.me|t\.me|whatsapp|telegram|dm\s+me|inbox\s+me|crypto\s+profit|forex|earn\s+\$\d+)",
    re.IGNORECASE,
)


def is_spam_or_skip_comment(
    comment: Dict[str, Any],
    page_id: str,
    replied_ids: Set[str],
) -> bool:
    """Return True if a comment should be skipped (own comment, already replied, empty, or spam)."""
    cid = str(comment.get("id") or "").strip()
    if not cid or cid in replied_ids:
        return True
    author_id = str((comment.get("from") or {}).get("id") or "").strip()
    if author_id and author_id == str(page_id):
        return True
    if int(comment.get("comment_count") or 0) > 0:
        return True
    msg = str(comment.get("message") or "").strip()
    if len(msg) < 2:
        return True
    if _SPAM_RE.search(msg):
        return True
    return False


def load_replied_ids(log_path: Path = REPLIED_LOG_PATH) -> Set[str]:
    if not log_path.exists():
        return set()
    try:
        data = json.loads(log_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("replied_ids"), list):
            return {str(x) for x in data["replied_ids"]}
    except Exception:
        pass
    return set()


def save_replied_ids(replied_ids: Set[str], log_path: Path = REPLIED_LOG_PATH) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    trimmed = sorted(replied_ids)[-500:]
    payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "replied_ids": trimmed,
    }
    log_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def generate_conversational_reply(
    post_message: str,
    comment_text: str,
    author_name: str = "",
) -> str:
    """Generate a natural 1-2 sentence reply that encourages back-and-forth discussion."""
    first_name = (author_name or "").strip().split()[0] if author_name else ""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if api_key:
        try:
            from google import genai

            client = genai.Client(api_key=api_key)
            prompt = (
                "You are VJ replying as the creator of a tech & AI Facebook Page.\n"
                "Write a warm, sharp, human 1-2 sentence reply (max 28 words) to this viewer comment.\n"
                "Rules:\n"
                "- Sound like a real engineer chatting with a friend — zero corporate fluff or AI clichés.\n"
                "- Do NOT include URLs, hashtags, or self-promo.\n"
                "- End with one short, easy-to-answer follow-up question to keep the thread going.\n"
                f"Post excerpt: {(post_message or '')[:260]}\n"
                f"Viewer name: {first_name or 'there'}\n"
                f"Viewer comment: {comment_text[:300]}\n"
                "Reply text only:"
            )
            resp = client.models.generate_content(
                model=os.getenv("GEMINI_FLASH_MODEL", "gemini-2.5-flash"),
                contents=prompt,
            )
            text = (getattr(resp, "text", "") or "").strip().strip('"').strip("'")
            if 6 <= len(text) <= 280 and not _SPAM_RE.search(text):
                return text
        except Exception as e:
            print(f"⚠️ Gemini reply generation skipped (using fallback): {e}")

    greeting = f"Appreciate that, {first_name}! " if first_name else "Appreciate you chiming in! "
    if "?" in comment_text:
        return f"{greeting}Great question — are you testing this in a real project or just exploring it?"
    return f"{greeting}Have you tried anything similar in your daily workflow yet?"


def fetch_recent_posts(
    page_id: str,
    token: str,
    limit: int = 8,
    max_age_hours: int = 48,
) -> List[Dict[str, Any]]:
    resp = requests.get(
        f"{GRAPH_API_BASE}/{page_id}/posts",
        params={
            "fields": "id,message,created_time",
            "limit": limit,
            "access_token": token,
        },
        timeout=25,
    )
    if resp.status_code != 200:
        print(f"⚠️ Failed to fetch Page posts (HTTP {resp.status_code}): {resp.text[:250]}")
        return []

    cutoff = datetime.now(timezone.utc) - timedelta(hours=max_age_hours)
    posts = []
    for item in resp.json().get("data", []):
        created_raw = item.get("created_time", "")
        try:
            dt = datetime.strptime(created_raw, "%Y-%m-%dT%H:%M:%S%z")
            if dt < cutoff:
                continue
        except Exception:
            pass
        posts.append(item)
    return posts


def fetch_post_comments(post_id: str, token: str, limit: int = 25) -> List[Dict[str, Any]]:
    resp = requests.get(
        f"{GRAPH_API_BASE}/{post_id}/comments",
        params={
            "fields": "id,message,from,created_time,comment_count",
            "limit": limit,
            "order": "reverse_chronological",
            "access_token": token,
        },
        timeout=25,
    )
    if resp.status_code != 200:
        print(f"⚠️ Failed to fetch comments for {post_id} (HTTP {resp.status_code}): {resp.text[:200]}")
        return []
    return resp.json().get("data", [])


def post_comment_reply(comment_id: str, reply_text: str, token: str) -> Optional[str]:
    resp = requests.post(
        f"{GRAPH_API_BASE}/{comment_id}/comments",
        data={"message": reply_text, "access_token": token},
        timeout=25,
    )
    if resp.status_code == 200:
        return resp.json().get("id")
    print(f"⚠️ Failed to reply to {comment_id} (HTTP {resp.status_code}): {resp.text[:200]}")
    return None


def run_comment_responder(
    max_replies: int = 10,
    max_age_hours: int = 48,
    dry_run: bool = False,
    log_path: Path = REPLIED_LOG_PATH,
) -> int:
    page_id = os.getenv("FB_PAGE_ID", "").strip()
    token = os.getenv("FB_PAGE_ACCESS_TOKEN", "").strip()
    if not page_id or not token:
        print("⚠️ FB_PAGE_ID or FB_PAGE_ACCESS_TOKEN not configured — skipping comment responder.")
        return 0

    replied_ids = load_replied_ids(log_path)
    posts = fetch_recent_posts(page_id, token, max_age_hours=max_age_hours)
    print(f"🔎 Checked {len(posts)} recent Facebook Page posts (last {max_age_hours}h).")

    replies_sent = 0
    for post in posts:
        if replies_sent >= max_replies:
            break
        post_id = post.get("id", "")
        post_msg = post.get("message", "")
        comments = fetch_post_comments(post_id, token)

        for comment in comments:
            if replies_sent >= max_replies:
                break
            if is_spam_or_skip_comment(comment, page_id, replied_ids):
                continue

            cid = str(comment["id"])
            author_name = (comment.get("from") or {}).get("name", "")
            comment_msg = comment.get("message", "")
            reply_text = generate_conversational_reply(post_msg, comment_msg, author_name)

            if dry_run:
                print(f"🧪 [DRY-RUN] Would reply to {cid} ({author_name}): {reply_text}")
                replies_sent += 1
                continue

            reply_id = post_comment_reply(cid, reply_text, token)
            if reply_id:
                print(f"✅ Replied to comment {cid} -> {reply_id}: {reply_text}")
                replied_ids.add(cid)
                replies_sent += 1

    if not dry_run and replies_sent > 0:
        save_replied_ids(replied_ids, log_path)
    print(f"🏁 Facebook Comment Responder complete: {replies_sent} reply(ies) processed.")
    return replies_sent


def main() -> int:
    parser = argparse.ArgumentParser(description="Auto-reply to recent Facebook Page comments.")
    parser.add_argument("--max-replies", type=int, default=10, help="Max replies per run")
    parser.add_argument("--max-age-hours", type=int, default=48, help="Only check posts from last N hours")
    parser.add_argument("--dry-run", action="store_true", help="Log replies without posting to Facebook")
    args = parser.parse_args()
    run_comment_responder(
        max_replies=args.max_replies,
        max_age_hours=args.max_age_hours,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
