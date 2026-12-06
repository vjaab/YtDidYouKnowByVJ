#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
post_to_instagram.py — Post images/carousels to Instagram via Graph API.
Supports both single image posts and multi-image carousels.
"""

import os
import re
import sys
import argparse
import requests
from pathlib import Path

# Add parent to path for instagram_upload module
sys.path.insert(0, str(Path(__file__).parent))

from instagram_upload import (
    upload_reel_to_instagram,
    upload_carousel_to_instagram,
    _check_credentials,
)

def upload_single_image_to_instagram(image_path: str, caption: str):
    """Upload single static image (JPG/PNG) to Instagram using Graph API."""
    from instagram_upload import (
        _check_credentials, _check_rate_limit, _load_token, _refresh_token_if_needed,
        upload_video_to_github_releases, create_image_container, wait_for_container,
        publish_container, _increment_rate_limit
    )
    if not _check_credentials():
        return False, "Skipped: Instagram credentials not configured (IG_USER_ID, IG_ACCESS_TOKEN)"
    
    allowed, current_count = _check_rate_limit()
    if not allowed:
        return False, f"Skipped: Instagram rate limit reached ({current_count} posts today)"
    
    token, expiry = _load_token()
    token = _refresh_token_if_needed(token, expiry)
    if token != os.getenv("IG_ACCESS_TOKEN"):
        os.environ["IG_ACCESS_TOKEN"] = token

    public_url, upload_key = upload_video_to_github_releases(image_path)
    if not public_url:
        return False, f"Failed to host image publicly: {upload_key}"

    print(f"📡 [Instagram Image] Creating image container...")
    container_id = create_image_container(public_url, caption=caption, is_carousel_item=False)
    print(f"✔ Container created: {container_id}")

    print(f"📡 [Instagram Image] Waiting for container processing...")
    wait_for_container(container_id)
    print(f"✔ Container processing finished")

    print(f"📡 [Instagram Image] Publishing post...")
    published_id = publish_container(container_id)
    print(f"🎉 Instagram Image published! ID: {published_id}")

    _increment_rate_limit()
    return True, published_id


IG_MAX_CAPTION_CHARS = 2200
IG_FOLD_CHARS = 125

_YT_TO_IG_CTA_PATTERNS = [
    (re.compile(r"\blink\s+in\s+(?:the\s+)?pinned\s+comment\b", re.IGNORECASE), "save this post and comment below"),
    (re.compile(r"\bpinned\s+comment\b", re.IGNORECASE), "comments below"),
    (re.compile(r"\bsubscribe\s+to\s+(?:my|the|our)\s+channel\b", re.IGNORECASE), "follow for daily AI & tech updates"),
    (re.compile(r"\bhit\s+the\s+(?:notification\s+)?bell\b", re.IGNORECASE), "save this post for later"),
]
_SCRIPT_ARTIFACT_RE = re.compile(r"\[(?:pause|beat|cut|zoom|break|continue)\]|\((?:pause|beat|break|continue)\)", re.IGNORECASE)


def lint_instagram_caption(caption: str, post_type: str = "carousel") -> str:
    """
    Apply Instagram Content Optimizer caption linting rules before publishing:
    - Removes script stage artifacts and YouTube-only CTA phrasing
    - Keeps Line 1 crisp above Instagram's ~125-char '...more' fold with a blank line after it
    - Collapses excessive blank lines and enforces the 2,200-char Instagram cap
    """
    if not caption or not caption.strip():
        return ""

    text = caption.replace("\r\n", "\n").replace("\r", "\n").strip()
    text = _SCRIPT_ARTIFACT_RE.sub("", text)

    for pattern, replacement in _YT_TO_IG_CTA_PATTERNS:
        text = pattern.sub(replacement, text)

    # Clean up excessive spacing and collapse multi-blank lines
    lines = [re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in text.split("\n")]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()

    if not lines:
        return ""

    # Optimize Line 1 for the ~125-char "...more" preview fold
    first_line = lines[0]
    rest_lines = lines[1:]

    if len(first_line) > IG_FOLD_CHARS:
        # Split cleanly at the first sentence boundary within the fold if available
        m = re.search(r"^(.{20,120}?[.!?])(?:\s+)(.+)$", first_line)
        if m:
            first_line = m.group(1).strip()
            remainder = m.group(2).strip()
            rest_lines = ([remainder, ""] if rest_lines and rest_lines[0] else [remainder]) + rest_lines

    # Ensure breathing room right after the above-the-fold hook
    if rest_lines and rest_lines[0] != "":
        rebuilt = [first_line, ""] + rest_lines
    else:
        rebuilt = [first_line] + rest_lines

    cleaned = "\n".join(rebuilt)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    if len(cleaned) > IG_MAX_CAPTION_CHARS:
        cutoff = cleaned[: IG_MAX_CAPTION_CHARS - 1].rfind(" ")
        cleaned = (cleaned[:cutoff] if cutoff > 100 else cleaned[: IG_MAX_CAPTION_CHARS - 1]).rstrip() + "…"

    return cleaned


def post_to_instagram(image_path: str, caption: str) -> str:
    """Post single image, video reel, or multi-image carousel to Instagram.
    
    If image_path contains comma-separated paths, treats as carousel.
    """
    paths = [p.strip() for p in image_path.split(",") if p.strip()]
    if not paths:
        raise ValueError("No images or videos provided for Instagram post")

    post_kind = (
        "carousel" if len(paths) > 1
        else ("reel" if Path(paths[0]).suffix.lower() in [".mp4", ".mov", ".m4v"] else "image")
    )
    caption = lint_instagram_caption(caption, post_type=post_kind)
    
    if len(paths) > 1:
        print(f"📸 Posting CAROUSEL to Instagram: {len(paths)} images")
        success, result = upload_carousel_to_instagram(paths, caption)
    else:
        single_path = paths[0]
        ext = Path(single_path).suffix.lower()
        if ext in [".mp4", ".mov", ".m4v"]:
            print(f"📹 Posting REEL to Instagram: {single_path}")
            success, result = upload_reel_to_instagram(single_path, caption)
        else:
            print(f"📸 Posting single IMAGE to Instagram: {single_path}")
            success, result = upload_single_image_to_instagram(single_path, caption)
    
    if not success:
        raise RuntimeError(result)

    # Optional informational Telegram notification
    tg_token = os.getenv("TELEGRAM_BOT_TOKEN")
    tg_chat = os.getenv("TELEGRAM_CHAT_ID")
    if tg_token and tg_chat:
        try:
            post_type = f"Carousel ({len(paths)} slides)" if len(paths) > 1 else "Single Image"
            msg = f"🎉 <b>Posted to Instagram!</b>\n\n📌 <b>Type:</b> {post_type}\n🆔 <b>Post ID:</b> <code>{result}</code>"
            requests.post(
                f"https://api.telegram.org/bot{tg_token}/sendMessage",
                json={"chat_id": tg_chat, "text": msg, "parse_mode": "HTML"},
                timeout=10
            )
        except Exception as e:
            print(f"ℹ️ Telegram notice note: {e}")

    return result

def main():
    parser = argparse.ArgumentParser(description="Post to Instagram (image, reel, or carousel)")
    parser.add_argument("--image", required=True, help="Image file path(s) - comma separated for carousel")
    parser.add_argument("--caption", default="", help="Post caption string")
    parser.add_argument("--caption-file", default="", help="Path to text file containing post caption")
    args = parser.parse_args()
    
    if not _check_credentials():
        print("❌ Instagram credentials not configured")
        sys.exit(1)

    caption = args.caption
    if args.caption_file and Path(args.caption_file).exists():
        caption = Path(args.caption_file).read_text(encoding="utf-8")
    
    try:
        post_id = post_to_instagram(args.image, caption)
        print(f"✅ Instagram post published: {post_id}")
        print(f"POST_ID={post_id}")
    except Exception as e:
        print(f"❌ Instagram post failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()