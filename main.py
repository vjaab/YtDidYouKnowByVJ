# -*- coding: utf-8 -*-
"""
YT Did You Know - Main Pipeline Orchestrator

High-Level Flow:
```mermaid
flowchart TD
    Start([Scheduler Trigger]) --> Config[Load Config & Secrets]
    Config --> Slot{Get Current Slot<br/>A/B/C/D}
    Slot --> Fetch[Fetch Trending Signals<br/>Priority: Medium→GitHub→HF Hub→ArXiv...]
    Fetch --> Rotate[Apply Source Rotation Boost]
    Rotate --> Score[Score & Rank Articles]
    Score --> Classify[Embedding Dedup + Zero-Shot]
    Classify --> Select[Select Top Topic]
    Select --> Script[Gemini Script Generation]
    Script --> Audio[Generate Voiceover + Timestamps]
    Audio --> Chunks[Build Visual Chunks]
    Chunks --> Visuals[Fetch B-Roll Assets]
    Visuals --> Render[Compose Video Frames]
    Render --> Upload[Upload to Platforms]
    Upload --> Notify[Telegram Notification]
    Notify --> Done([Video Live])
    
    Style1[Retention Hooks<br/>Every 2-5s] -.-> Render
    Style2[Day-Style Captions<br/>7-Day Variety] -.-> Render
    Style3[Layout Variation<br/>Per Video] -.-> Render
```
"""
import os
os.environ["PYTHONHASHSEED"] = "0"
import argparse
import subprocess
import time
import sys
import socket
socket.setdefaulttimeout(20) # Prevent network socket calls (e.g. feedparser) from hanging indefinitely
import requests
import glob
import hashlib
import random
import traceback
import json
from datetime import datetime

from config import TARGET_AUDIO_DURATION, MAX_RETRY_ATTEMPTS, LOGS_DIR, OUTPUT_DIR, GEMINI_API_KEY, ENABLE_TRENDING_ENGINE, TRENDING_SOURCES, TRACKER_FILE, DISABLE_ENTITY_TAGS, GENERIC_TECH_MODE
from fetch_research_papers import fetch_tech_news, fetch_ai_tools
from topic_tracker import record_story, update_youtube_url, update_facebook_post_id, get_next_topic_type_by_ratio, get_next_target_country, get_next_avatar, get_next_topic_source, detect_source_from_url
from gemini_script import pick_and_generate_script
from ecosystem_logic import get_slot_info, get_series_identity, get_next_slot, get_narrative_format
from audio_gen import generate_voiceover, clean_tts_text
from chunk_builder import build_chunks, redistribute_to_audio_duration
from pexels_fetcher import fetch_all_chunk_visuals, generate_visual_style_guide
from nano_scene_gen import generate_nano_scene_visuals
from video_gen import create_video
from screenshot_gen import capture_article_screenshot, is_github_repo_url, capture_github_readme_with_fallback
from thumbnail_gen import generate_thumbnail
from youtube_upload import upload_video
from x_upload import upload_video_to_x
from instagram_upload import upload_reel_to_instagram
from facebook_upload import post_video_to_facebook_page, post_video_to_facebook_page_fallback
from telegram_selector import notify_telegram as real_notify_telegram, send_video_to_telegram
from threads_upload import upload_video_to_threads
from entity_fetcher import get_retention_layers_config
from kaggle_handover import trigger_kaggle_gpu_job
from tags_helper import get_optimized_metadata



def log_message(msg):
    today    = datetime.now().strftime("%Y-%m-%d")
    log_path = os.path.join(LOGS_DIR, f"log_{today}.txt")
    with open(log_path, "a") as f:
        f.write(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}\n")
    print(msg)


def format_description(ai_description, script, hashtags, slot="Slot A", chunks=None, relevant_links=[], source_url="", script_data=None):
    # Ensure #Shorts is present in YouTube hashtags for Shorts shelf indexing
    cleaned_tags = []
    if hashtags:
        for t in hashtags:
            clean = t.strip()
            if not clean.startswith("#"):
                clean = f"#{clean.replace(' ', '')}"
            if clean and clean not in cleaned_tags:
                cleaned_tags.append(clean)
    if "Slot C" not in slot and "#Shorts" not in cleaned_tags and "#shorts" not in cleaned_tags:
        cleaned_tags.insert(0, "#Shorts")
    hashtag_str = " ".join(cleaned_tags[:8])
    
    # ── Action-Oriented Summary ──
    clean_summary = ai_description.split(". ")[0] + "."
    if len(clean_summary) > 150: clean_summary = clean_summary[:147] + "..."

    # ── Timestamp Logic (for Slot C / Long-form) ──
    timestamps_str = ""
    if "Slot C" in slot and chunks:
        timestamps_str = "\n📌 TECHNICAL BREAKDOWN:\n"
        step = max(1, len(chunks) // 4)
        for i in range(0, len(chunks), step):
            if i >= len(chunks): break
            chunk = chunks[i]
            t = chunk["start"]
            m, s = divmod(int(t), 60)
            h, m = divmod(m, 60)
            ts = f"[{h:02d}:{m:02d}:{s:02d}]"
            label = chunk["text"].split(".")[0][:40] + "..."
            timestamps_str += f"{ts} {label}\n"
        timestamps_str += "━━━━━━━━━━━━━━━━━━━━━━\n"

    # ── Resources & Blueprints ──
    links_str = ""
    if relevant_links:
        links_str = "\n".join([f"🔗 {link}" for link in relevant_links[:3]]) + "\n"
        
    source_str = f"📰 SOURCE ARTICLE: {source_url}\n" if source_url else ""

    # ── YPP COMPLIANCE: Editorial Perspective Display ──
    editorial_section = ""
    if script_data:
        perspective = script_data.get("editorial_perspective")
        angle = script_data.get("editorial_angle")
        fingerprint = script_data.get("content_fingerprint")
        if perspective:
            editorial_section = f"\n🎯 EDITORIAL LENS: {perspective}\n   {angle}\n   Content ID: {fingerprint}\n━━━━━━━━━━━━━━━━━━━━━━\n"

    # ── SHORTS-ONLY: Incentive Loop Elements ──
    incentive_section = ""
    is_shorts = "Slot C" not in slot
    if is_shorts and script_data:
        comment_keyword = script_data.get("comment_trigger_keyword", "")
        incentive_type = script_data.get("incentive_cta_type", "")
        digital_asset = script_data.get("digital_asset_offer", "")
        
        incentive_lines = []
        incentive_lines.append("━━━━━━━━━━━━━━━━━━━━━━")
        incentive_lines.append("🎁 SUBSCRIBER INCENTIVE LOOP")
        incentive_lines.append("━━━━━━━━━━━━━━━━━━━━━━")
        
        if incentive_type == "digital_vault" or incentive_type == "comment_trigger":
            incentive_lines.append(f"🎁 DIGITAL VAULT OFFER: {digital_asset}")
            incentive_lines.append("🔗 Get it free → https://t.me/technewsbyvj")
            if comment_keyword:
                incentive_lines.append(f"💬 COMMENT TRIGGER: Comment '{comment_keyword}' below for the direct template link!")
        elif incentive_type == "benchmark_challenge":
            incentive_lines.append(f"🏆 BENCHMARK CHALLENGE: {digital_asset}")
            if comment_keyword:
                incentive_lines.append(f"💬 Comment '{comment_keyword}' with your hardware specs to enter!")
        elif incentive_type == "community_audit":
            incentive_lines.append(f"🏆 COMMUNITY AUDIT & GIVEAWAY: {digital_asset}")
            incentive_lines.append("💰 Monthly $100 API Credit Giveaway for subscribers!")
            if comment_keyword:
                incentive_lines.append(f"💬 Comment '{comment_keyword}' with your setup to enter!")
        
        incentive_lines.append("━━━━━━━━━━━━━━━━━━━━━━")
        incentive_section = "\n".join(incentive_lines) + "\n"

    # ── YPP COMPLIANCE: Rotate between 4 description templates ──
    # Deterministic selection via headline hash to avoid identical descriptions
    import hashlib
    desc_seed = int(hashlib.md5(clean_summary.encode()).hexdigest(), 16)
    template_idx = desc_seed % 4

    templates = [
        # Template 0: Original style
        f"""🎙️ Curated & analyzed by VJ — daily AI news for engineers.
🚀 JOIN FOR MORE AI NEWS → https://t.me/technewsbyvj
━━━━━━━━━━━━━━━━━━━━━━
💡 {clean_summary}
{timestamps_str}
━━━━━━━━━━━━━━━━━━━━━━
{source_str}━━━━━━━━━━━━━━━━━━━━━━
{editorial_section}🛠️ RESOURCES & DEEP DIVES:

{links_str if links_str else "🚀 FULL AI NEWS ARCHIVE ON TELEGRAM"}
💼 Career & Industry Insights
🛠️ Open Source Tools & Reviews
📰 Daily Research Breakdowns

Join the community 👇

🚀 Telegram → https://t.me/technewsbyvj
💼 LinkedIn → https://www.linkedin.com/in/vijayakumar-j/
💬 WhatsApp Dev Channel → https://whatsapp.com/channel/0029Vb75sw08vd1GsBm3RD1Z

{incentive_section}
⚠️ AI DISCLOSURE: This video uses AI-assisted production tools (AI voiceover narration, AI-generated conceptual visuals). All editorial decisions — topic selection, research, scriptwriting, analysis, and fact-checking — are performed by VJ. No realistic synthetic media of real people or fabricated events is depicted.

{hashtag_str}""",

        # Template 1: Minimalist authority style
        f"""⚡ {clean_summary}
{timestamps_str}
{source_str}
{links_str}
▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬
📬 Get daily AI news before it trends:
→ Telegram: https://t.me/technewsbyvj
→ WhatsApp: https://whatsapp.com/channel/0029Vb75sw08vd1GsBm3RD1Z
→ LinkedIn: https://www.linkedin.com/in/vijayakumar-j/

🔧 Full analysis & deep dives → Telegram

{editorial_section}{incentive_section}
⚠️ AI DISCLOSURE: AI tools used for production (voiceover narration, conceptual visuals). Topic selection, research, commentary, and analysis by VJ. No deepfakes or synthetic depictions of real individuals.

{hashtag_str}""",

        # Template 2: Newsletter/community style
        f"""What happened: {clean_summary}
{timestamps_str}
Why it matters: This changes how engineers build, deploy, and scale AI systems.

{source_str}
📚 Resources mentioned in this video:
{links_str if links_str else "→ Check the pinned comment for links"}

━━━━━━━━━━━━━━━━━━━━━━
🧠 Want the full breakdown?
Join engineers getting daily AI research drops:

📲 Telegram → https://t.me/technewsbyvj
💬 WhatsApp → https://whatsapp.com/channel/0029Vb75sw08vd1GsBm3RD1Z
🔗 All links → bio

{editorial_section}{incentive_section}
⚠️ AI DISCLOSURE: AI-assisted production (narration, visuals). All editorial decisions and analysis human-driven by VJ. No realistic synthetic media of real people.

{hashtag_str}""",

        # Template 3: Hook-first engagement style
        f"""👆 If this blew your mind, you need to see what's on Telegram.
━━━━━━━━━━━━━━━━━━━━━━
💡 {clean_summary}
{timestamps_str}
{source_str}
{links_str}
━━━━━━━━━━━━━━━━━━━━━━
🏗️ Follow for more AI news:
• Daily AI research & industry analysis
• Curated by VJ — no fluff, no filler
• The stories that matter for engineers

📲 https://t.me/technewsbyvj
💬 https://whatsapp.com/channel/0029Vb75sw08vd1GsBm3RD1Z
💼 https://www.linkedin.com/in/vijayakumar-j/

{editorial_section}{incentive_section}
⚠️ AI DISCLOSURE: AI-assisted production (voiceover, conceptual visuals). Editorial direction & analysis by VJ. No deepfakes or fabricated events.

{hashtag_str}""",
    ]

    return templates[template_idx]


def generate_pinned_comment(script_data, next_series_slot):
    if script_data.get("pinned_comment"):
        return script_data["pinned_comment"]
    series = get_series_identity(next_series_slot)
    tease  = (script_data.get("next_video_tease") or "").strip()
    hook   = script_data.get("comment_hook") or "What do you think?"
    cta    = script_data.get("identity_cta") or "Follow for more tech secrets."

    parts = [f"🔔 {hook}"]
    # Only tease the next video when we have a concrete teaser — a generic
    # placeholder ("something big tomorrow") reads as spam and hurts trust.
    if tease and tease.lower() not in {"something big tomorrow", "something big"}:
        parts.append(f"Tomorrow on {series['name']}: {tease}")
    parts.append(f"👇 {cta}")
    return "\n\n".join(parts)


def format_instagram_caption(description, hashtags, youtube_url, script_data=None):
    """
    Instagram Reels caption:
    - First 125 chars optimized for "before more" hook visibility.
    - Clean description with no unclickable raw URLs (avoids Meta algorithm penalty).
    - Engagement CTA to encourage comments/saves.
    - Hashtags placed STRICTLY AT THE VERY LAST.
    """
    import re
    base_hook = script_data.get("hook_text", "") if script_data else ""
    hook_line = generate_platform_hook(script_data, "instagram", base_hook) if script_data else base_hook
    
    # First line: Punchy hook (truncated for preview before "more")
    short_hook = hook_line[:120].strip() if hook_line else "Check out this AI breakthrough"
    
    # Clean description body: strip raw unclickable URLs that hurt Instagram reach
    clean_desc = re.sub(r'https?://\S+|www\.\S+|t\.me/\S+|whatsapp\.com/\S+', '', description).strip()
    clean_lines = [l.strip() for l in clean_desc.split('\n') if l.strip() and not l.startswith("⚠️ AI DISCLOSURE") and not l.startswith("#")]
    body_text = "\n\n".join(clean_lines[:4]) if clean_lines else "The latest breakthrough in AI and tech tools."
    
    # 5-7 focused high-engagement hashtags (strictly at the last)
    ig_tags = []
    if hashtags:
        for tag in hashtags:
            cleaned = tag.strip()
            if not cleaned.startswith("#"):
                cleaned = f"#{cleaned.replace(' ', '')}"
            # Exclude @mention tags from hashtags
            if not cleaned.startswith("@") and cleaned not in ig_tags:
                ig_tags.append(cleaned)
    
    default_tags = ["#AI", "#TechNews", "#ArtificialIntelligence", "#MachineLearning", "#Coding", "#TechTools", "#OpenSource"]
    for dt in default_tags:
        if dt not in ig_tags and len(ig_tags) < 7:
            ig_tags.append(dt)
    
    hashtag_str = " ".join(ig_tags[:7])
    
    ig_caption = f"""🔥 {short_hook}

{body_text[:1100]}

💬 What do you think about this? Drop your thoughts below!
🔗 Link in bio for full breakdown and resources!

{hashtag_str}"""
    
    return ig_caption[:2200].strip()


def format_facebook_caption(description, hashtags, youtube_url="", script_data=None):
    """
    Facebook Reels caption: Native focus, no external link in caption body (prevents algorithmic reach suppression).
    3 hashtags max, complete sentences (no mid-sentence cutoffs), no dangling 'Source:' lines.
    """
    import re
    base_hook = script_data.get("hook_text", "") if script_data else ""
    hook_line = generate_platform_hook(script_data, "facebook", base_hook) if script_data else base_hook

    # Clean description body: remove URLs and dangling label-only lines (e.g. "📰 Source:")
    clean_desc = re.sub(r'https?://\S+|www\.\S+|t\.me/\S+|whatsapp\.com/\S+', '', description or '').strip()
    clean_lines = []
    for raw_l in clean_desc.split('\n'):
        l = raw_l.strip()
        if not l or l.startswith("⚠️ AI DISCLOSURE") or l.startswith("#"):
            continue
        if re.fullmatch(r'(?:📰\s*)?source\s*:?\s*', l, flags=re.IGNORECASE) or l in ("🔗", "📰"):
            continue
        clean_lines.append(l)

    if len(clean_lines) > 1:
        body_text = "\n\n".join(clean_lines[:2])
    elif len(clean_lines) == 1:
        body_text = clean_lines[0]
    else:
        body_text = "Check out this latest breakthrough in AI and tech."

    # Trim to complete sentence boundary so captions never end mid-sentence (e.g. "...The new")
    body_text = body_text[:600].strip()
    if body_text and body_text[-1] not in ".!?":
        last_end = max(body_text.rfind("."), body_text.rfind("!"), body_text.rfind("?"))
        if last_end >= 40:
            body_text = body_text[: last_end + 1].strip()

    # Cap at 3 focused hashtags (Facebook penalizes hashtag stuffing)
    default_tags = ["#AI", "#TechNews", "#Innovation"]
    fb_tags = []
    if hashtags:
        for tag in hashtags:
            cleaned = tag.strip()
            if not cleaned.startswith("#"):
                cleaned = f"#{cleaned.replace(' ', '')}"
            if not cleaned.startswith("@") and cleaned not in fb_tags:
                fb_tags.append(cleaned)
    for dt in default_tags:
        if dt not in fb_tags and len(fb_tags) < 3:
            fb_tags.append(dt)

    hashtag_str = " ".join(fb_tags[:3])

    fb_caption = f"""🔥 {hook_line}

{body_text}

💬 Have you tried this or seen similar tools in your workflow? Share your take below!
🔗 Full breakdown and resources in the FIRST comment 👇

{hashtag_str}"""

    return fb_caption[:2200].strip()


def get_facebook_first_comment(youtube_url, hashtags=None, script_data=None):
    """
    First comment on Facebook Reel with YouTube link and an engagement question.
    Placing the link in the first comment avoids the Facebook algorithmic link suppression penalty.
    """
    base_hook = script_data.get("hook_text", "") if script_data else ""
    hook = generate_platform_hook(script_data, "facebook", base_hook) if script_data else base_hook
    
    question = "💬 Have you tested this yet or seen similar tools in your workflow?"
    if hook:
        clean_hook = hook.rstrip(".!?")
        question = f"💬 What do you think about {clean_hook}? Would you use this?"
        
    # Handle None youtube_url
    yt_link = youtube_url if youtube_url else "YouTube upload pending — check channel"
    
    comment = f"""{question}

🔗 Watch the full video breakdown on YouTube:
{yt_link}

#TechCommunity #AIDevelopment #TechNews"""
    return comment.strip()


def format_telegram_caption(title, description, hashtags, youtube_url, script_data=None):
    """
    Telegram caption for Shorts: concise, HTML formatting, clickable link.
    Max 1024 chars for caption.
    """
    base_hook = script_data.get("hook_text", title) if script_data else title
    hook = generate_platform_hook(script_data, "telegram", base_hook) if script_data else base_hook
    if len(hook) > 100:
        hook = hook[:97] + "..."
    
    # 3-5 clean hashtags
    clean_tags = [f"#{t.lstrip('#').replace(' ', '')}" for t in hashtags if t and not t.startswith("@")] if hashtags else ["#AI", "#TechNews", "#Shorts"]
    hashtag_str = " ".join(clean_tags[:5])
    
    # Short description snippet
    desc_snippet = description[:200] if description else ""
    
    # Source article URL (from script_data)
    source_url = script_data.get("original_news_url", "") if script_data else ""
    source_line = f'\n📰 <a href="{source_url}">Source Article</a>' if source_url else ""
    
    # Handle None youtube_url
    yt_link = youtube_url if youtube_url else "YouTube upload pending — check channel"
    
    tg_caption = f"""🔥 <b>{hook}</b>

{desc_snippet}
{source_line}

🎥 <a href="{yt_link}">Watch on YouTube</a>

📲 <a href="https://t.me/technewsbyvj">Telegram</a> | <a href="https://whatsapp.com/channel/0029Vb75sw08vd1GsBm3RD1Z">WhatsApp</a>

{hashtag_str}"""
    
    return tg_caption[:1024]


def format_threads_caption(title, description, hashtags, youtube_url, script_data=None):
    """
    Threads caption for Shorts:
    - High-engagement native conversation hook (NO fake 'Thread 🧵' prefix for video).
    - NO mass media spam tags (@techcrunch @verge etc.) that trigger Meta spam shadowbans.
    - Question to trigger replies (Threads algorithm rewards comment depth).
    - Hashtags placed STRICTLY AT THE VERY LAST.
    Max 500 chars recommended.
    """
    import re
    base_hook = script_data.get("hook_text", title) if script_data else title
    hook = generate_platform_hook(script_data, "threads", base_hook) if script_data else base_hook
    if len(hook) > 120:
        hook = hook[:117] + "..."
    
    # 2-3 focused hashtags (Threads uses the first hashtag as an official Topic Tag)
    th_hashtags = []
    if hashtags:
        for tag in hashtags:
            cleaned = tag.strip()
            if not cleaned.startswith("#"):
                cleaned = f"#{cleaned.replace(' ', '')}"
            if not cleaned.startswith("@") and cleaned not in th_hashtags:
                th_hashtags.append(cleaned)
    if not th_hashtags:
        th_hashtags = ["#AI", "#TechNews", "#Shorts"]
    hashtag_str = " ".join(th_hashtags[:3])
    
    # Clean value text (no raw links)
    clean_desc = re.sub(r'https?://\S+|www\.\S+|t\.me/\S+|whatsapp\.com/\S+', '', description).strip()
    clean_lines = [l.strip() for l in clean_desc.split('\n') if l.strip() and not l.startswith("⚠️") and not l.startswith("#")]
    value = clean_lines[0] if clean_lines else "Here is what happened and why it matters for engineers."
    if len(value) > 180:
        value = value[:177] + "..."
    
    question = "What's your take on this? Drop your thoughts below!"
    
    threads_caption = f"""🔥 {hook}

💡 {value}

💬 {question}
🔗 Full breakdown & links in bio!

{hashtag_str}"""
    
    return threads_caption[:500].strip()


def generate_platform_hook(script_data: dict, platform: str, base_hook: str) -> str:
    """
    Generate a platform-native hook from the same topic data.
    Each platform has different optimal hook styles and character limits.
    """
    import random
    
    companies = script_data.get("companies_mentioned", [])
    company_names = []
    for c in companies[:2]:
        if isinstance(c, dict):
            name = c.get("name", "")
        elif isinstance(c, str):
            name = c
        else:
            name = ""
        if name:
            company_names.append(name)
    
    companies_str = " ".join(company_names) if company_names else "this tool"
    subcat = script_data.get("sub_category", "AI & Tech Tools")
    keywords = script_data.get("keywords", [])
    
    # Platform-specific hook patterns
    hooks_by_platform = {
        "instagram": [
            # Visual-first, emoji-rich, community-oriented
            f"POV: You're using {companies_str} wrong 😱",
            f"This {companies_str} feature changes EVERYTHING ✨",
            f"Stop scrolling — this {companies_str} hack saves hours ⏰",
            f"The {companies_str} setting nobody told you about 🤫",
            f"Your {companies_str} workflow is about to get 10x better 🚀",
        ],
        "facebook": [
            # Discussion-driven, question-oriented, share-worthy
            f"Has anyone else noticed this {companies_str} issue? 🤔",
            f"I can't believe {companies_str} has been doing this...",
            f"Real talk: this {companies_str} feature is a game-changer for developers",
            f"Anyone using {companies_str}? You need to see this update.",
            f"The {companies_str} feature you've been missing 👀",
        ],
        "tiktok": [
            # Trend-aware, sound-first, ultra-short, hook-heavy
            f"POV: {companies_str} just dropped this 🔥",
            f"Stop using {companies_str} like this! 🛑",
            f"This {companies_str} trick is VIRAL for a reason 📈",
            f"Nobody talks about this {companies_str} feature... 🤫",
            f"Wait for it... {companies_str} just changed the game ⚡",
        ],
        "threads": [
            # Conversational, thread-native, opinion-driven
            f"Unpopular opinion: {companies_str} is actually better when you... 🧵",
            f"Hot take on the {companies_str} update: 👇",
            f"Been using {companies_str} for months and just discovered this 🤯",
            f"{companies_str} shipped something wild. Here's why it matters: 🧵",
            f"Everyone's sleeping on this {companies_str} feature. Don't. 💤",
        ],
        "telegram": [
            # Direct, value-first, concise, link-ready
            f"🔥 {companies_str} update you missed: {base_hook[:80]}",
            f"⚡ Breaking: {companies_str} just released this game-changer",
            f"💡 Pro tip: This {companies_str} setting saves hours",
            f"🚨 {companies_str} users: Check this immediately",
            f"🎯 The {companies_str} feature everyone's asking about",
        ],
        "x": [
            # Character-limited, hashtag-ready, viral-optimized
            f"{companies_str} just dropped a feature that changes everything 🧵👇",
            f"Stop using {companies_str} wrong. Here's the fix: 👇",
            f"This {companies_str} update is flying under the radar 👀",
            f"Free {companies_str} alternative that's actually better: 👇",
            f"90% of devs don't know this {companies_str} trick 🤯",
        ],
    }
    
    platform_hooks = hooks_by_platform.get(platform, hooks_by_platform["instagram"])
    return random.choice(platform_hooks)


def run_pipeline(topic_type="auto", dry_run=False, topic_source="auto"):
    # Local mock or real Telegram notification based on dry_run
    def notify_telegram(msg, emoji=""):
        if dry_run:
            print(f"📢 [TELEGRAM MOCK] {emoji} {msg}")
        else:
            real_notify_telegram(msg, emoji)

    if topic_type == "auto":
        topic_type = get_next_topic_type_by_ratio()
    target_country = get_next_target_country()

    # ── Broad Multi-Source Generic Tech Mode (not locked to specific sites) ──
    if not topic_source or topic_source == "auto":
        target_source = "all" if GENERIC_TECH_MODE else get_next_topic_source()
    else:
        target_source = topic_source.lower()

    log_message(f"=== STARTING DAILY TECH PIPELINE ({topic_type.upper()}) | COUNTRY: {target_country} | SOURCE: {target_source.upper()} ===")
    if target_source == "all":
        log_message(f"🌐 Generic Tech Mode: Aggregating across ALL tech sources ({', '.join(TRENDING_SOURCES)})")
    else:
        log_message(f"🎯 Targeted Topic Source: Active='{target_source.upper()}'")

    # ── Clean output folder before starting ───────────────────────────────────
    if os.path.exists(OUTPUT_DIR):
        for f in glob.glob(os.path.join(OUTPUT_DIR, "*")):
            try:
                if os.path.isfile(f):
                    os.remove(f)
            except Exception:
                pass
        log_message(f"Output folder cleaned: {OUTPUT_DIR}")

    # ── STEP 1: Content Ecosystem Check ───────────────────────────────────────
    from config import UPLOAD_SCHEDULE, TIMEZONE
    import pytz
    now = datetime.now(pytz.timezone(TIMEZONE))
    day_name = now.strftime("%a")
    current_time_str = now.strftime("%H:%M")
    day_times = UPLOAD_SCHEDULE.get(day_name, UPLOAD_SCHEDULE["Mon"])
    run_index = 0
    if current_time_str in day_times:
        run_index = day_times.index(current_time_str)
    day_name, slot, category = get_slot_info(run_index=run_index)
    narrative_format = get_narrative_format(day_name=day_name, category=category, run_index=run_index)
    log_message(f"STEP 1: Content Ecosystem Check -> Day: {day_name}, Slot: {slot}, Category: {category}, Format: {narrative_format} (Run {run_index+1}/{len(day_times)})")
    
    # ── QUIZ SHORTS: Force quiz topic_type for Quiz & Trivia days ──
    if category == "Quiz & Trivia":
        topic_type = "quiz"
        log_message(f"🎯 QUIZ MODE: Category is 'Quiz & Trivia' — forcing topic_type=quiz")
    
    # ── STEP 2: Selection Strategy (RSS + Trending Engine) ─────────────────────
    log_message(f"STEP 2: Fetching articles (RSS + Trending Engine)...")
    rss_articles = []
    try:
        # Build ordered sources (evaluate all sources equally when target_source == "all")
        if target_source == "all":
            ordered_sources = list(TRENDING_SOURCES)
        else:
            ordered_sources = [target_source] + [s for s in TRENDING_SOURCES if s != target_source]

        trending_articles = []
        if ENABLE_TRENDING_ENGINE:
            try:
                from trending_engine import fetch_all_trending_signals
                trending_articles = fetch_all_trending_signals(
                    target_country=target_country, 
                    category=category, 
                    sources=ordered_sources,
                    active_source=target_source
                )
                log_message(f"🔥 Trending Engine injected {len(trending_articles)} high-signal articles (active_source='{target_source}', sources={ordered_sources}).")
            except Exception as ex:
                log_message(f"⚠️ Trending Engine failed (non-fatal): {ex}")

        # Fetch vidIQ trending topics
        vidiq_news = []
        try:
            from vidiq_trending import get_pipeline_topics
            vidiq_raw = get_pipeline_topics(category=category)
            for item in vidiq_raw:
                vidiq_news.append({
                    "title": item["original_title"] if item.get("original_title") else item["title"],
                    "description": f"vidIQ Opportunity Score: {item.get('score', 60)} (Volume: {item.get('search_volume')}, Competition: {item.get('competition')})",
                    "source": {"name": item.get("source", "vidIQ")},
                    "url": item.get("url", ""),
                    "publishedAt": datetime.now().isoformat(),
                    "type": "trending",
                    "_engagement_score": item.get("score", 60)
                })
            log_message(f"📈 vidIQ: Injected {len(vidiq_news)} high-signal topics.")
        except Exception as ex:
            log_message(f"⚠️ vidIQ Fetch failed (non-fatal): {ex}")

        # Fetch secondary feeds to give Gemini fallback options
        research_news = fetch_tech_news()
        ai_tool_news = fetch_ai_tools()
        
        # Fetch X.com trending AI topics
        try:
            from fetch_research_papers import fetch_x_trending_ai_topics
            x_news = fetch_x_trending_ai_topics()
        except Exception as ex:
            log_message(f"⚠️ Failed to import x_trending_fetcher: {ex}")
            x_news = []
            
        rss_articles = trending_articles + vidiq_news + research_news + ai_tool_news + x_news
        
        if not rss_articles:
            log_message("⚠️ All feeds returned 0 articles.")
        else:
            log_message(f"✅ Fetched {len(rss_articles)} total articles ({len(trending_articles)} trending engine [{target_source}], {len(vidiq_news)} vidIQ, {len(research_news)} research, {len(ai_tool_news)} tools, {len(x_news)} X.com).")
    
    except Exception as e:
        log_message(f"⚠️ RSS/Trending Fetch failed: {e}")

    # ── STEP 2.5: Embedding-based deduplication & Zero-shot classification ──
    try:
        from topic_classifier import filter_and_classify_candidates, get_recent_topic_embeddings
        from config import TRACKER_FILE
        
        # Load recent topics for deduplication
        recent_topics = get_recent_topic_embeddings(TRACKER_FILE, limit=30)
        log_message(f"📚 Loaded {len(recent_topics)} recent topics for deduplication")
        
        # Sort all incoming signals by audience-weighted rank score BEFORE deduplicating
        # so the top 20 candidates are the highest-potential mass-appeal topics
        rss_articles.sort(key=lambda x: x.get("_rank_score", x.get("_engagement_score", 0)), reverse=True)

        # Filter and classify candidates
        original_count = len(rss_articles)
        rss_articles = filter_and_classify_candidates(rss_articles, recent_topics, max_candidates=20)
        log_message(f"🔍 Deduplication & classification: {original_count} → {len(rss_articles)} candidates")
        
        # Re-sort by audience-weighted rank score after filtering
        rss_articles.sort(key=lambda x: x.get("_rank_score", x.get("_engagement_score", 0)), reverse=True)

        # Boost candidates aligned with live YouTube Tech Shorts outliers (72h velocity)
        outlier_prompt_hint = ""
        if "Slot C" not in slot:
            try:
                from youtube_outlier_ranker import (
                    boost_articles_with_youtube_outliers,
                    build_outlier_prompt_hint,
                )
                rss_articles, yt_outliers = boost_articles_with_youtube_outliers(rss_articles)
                if yt_outliers:
                    boosted_n = sum(1 for a in rss_articles if a.get("_outlier_boost", 0) > 0)
                    log_message(
                        f"📈 YouTube Shorts Outlier Ranker: loaded {len(yt_outliers)} surging Shorts, "
                        f"boosted {boosted_n}/{len(rss_articles)} candidates"
                    )
                    outlier_prompt_hint = build_outlier_prompt_hint(yt_outliers)
            except Exception as oe:
                log_message(f"⚠️ YouTube outlier ranker skipped (non-fatal): {oe}")
        
        # Update category based on zero-shot classification if available
        if rss_articles and rss_articles[0].get("_predicted_category"):
            predicted_cat = rss_articles[0]["_predicted_category"]
            if predicted_cat != category:
                log_message(f"🏷️ Zero-shot re-categorized top candidate: {category} → {predicted_cat}")
                category = predicted_cat
                
    except Exception as e:
        outlier_prompt_hint = ""
        log_message(f"⚠️ Topic classification failed (non-fatal): {e}")

    # ── STEP 3: Script Generation (with retry) ────────────────────────────────
    # Screenshot is MANDATORY — if we can't capture it, we reject the topic and retry.
    attempts = 0
    script_data = None
    audio_path  = None
    word_timestamps = []
    duration    = 0
    extra_instruction = outlier_prompt_hint if 'outlier_prompt_hint' in locals() else ""
    min_dur, max_dur = TARGET_AUDIO_DURATION
    # NOTE: vaibhav duration override removed — YouTube's algorithm strongly
    # rewards 15-35s Shorts with higher completion rates. All types now use
    # the config-level TARGET_AUDIO_DURATION (15, 35).
    failed_topics = []  # Track topics whose screenshots failed so Gemini avoids them
    shorten_retries = 0  # Over-length script rewrites requested this run (capped)

    while attempts < MAX_RETRY_ATTEMPTS:
        log_message(f"STEP 3 (Attempt {attempts+1}/{MAX_RETRY_ATTEMPTS}): Gemini Searching & Generating Script...")
        
        # Build avoidance instruction from failed topics (duplicates or screenshot failures)
        screenshot_avoid = ""
        if failed_topics:
            avoid_lines = "\n".join([f"- {t}" for t in failed_topics])
            screenshot_avoid = (
                f"\n\nCRITICAL: The following topics/URLs were REJECTED (either because they are duplicates or their article screenshot could not be captured). "
                f"DO NOT pick these again. Choose a DIFFERENT unique story:\n{avoid_lines}\n"
            )
        
        combined_instruction = extra_instruction + screenshot_avoid
        
        script_data = pick_and_generate_script(
            articles=rss_articles, extra_instruction=combined_instruction, forced_article=None, topic_type=topic_type, failed_topics=failed_topics, target_country=target_country, run_index=run_index, target_source=target_source
        )

        if not script_data:
            log_message("ERROR: Script generation failed.")
            attempts += 1
            if attempts % 3 == 0:
                log_message("⏳ Gemini API potentially rate-limited. Sleeping 60s before next attempt...")
                time.sleep(60)
            continue
            
        # Store target_country for hashtag generation
        script_data["target_country"] = target_country
        
        # Store slot info for downstream rendering (e.g. aspect ratio)
        script_data["slot"] = slot

        title  = script_data.get("title", "Tech News!")
        category_or_type = script_data.get("topic_category", "") or topic_type
        if category_or_type.startswith("student") or topic_type == "student":
            sub_vec = script_data.get("topic_category", "")
            prefix_map = {
                "student_academic_ai": "[STUDY HACK]",
                "student_dev": "[FREE]",
                "student_capstone": "[FINAL YEAR PROJECT]",
                "student_contrarian": "[VS CODE TRICK]",
            }
            prefix = prefix_map.get(sub_vec, "[FREE]")
            if not title.startswith("["):
                title = f"{prefix} {title}"
                script_data["title"] = title
        script = script_data.get("script", "")
        log_message(f"Selected Headline: {script_data.get('original_news_headline')}")
        log_message(f"Selected URL: {script_data.get('original_news_url')}")
        log_message(f"Breaking Level: {script_data.get('breaking_news_level')}")

        # ── STEP 3b: Capture Article Screenshot FIRST (MANDATORY) ────────────
        # Capture screenshot BEFORE audio to fail fast and avoid wasting API costs.
        log_message("STEP 3b: Capturing article screenshot (MANDATORY — before audio)...")
        news_url = script_data.get("original_news_url")
        screenshot_captured = False
        
        if news_url:
            screenshot_filename = f"screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            screenshot_path = capture_article_screenshot(
                news_url, 
                screenshot_filename, 
                headline=script_data.get("original_news_headline")
            )
            if screenshot_path:
                script_data["screenshot_path"] = screenshot_path
                log_message(f"✅ Main screenshot captured: {screenshot_path}")
                screenshot_captured = True
                
                # ── Auto-capture GitHub README for GitHub repo topics (MANDATORY) ──
                news_url = script_data.get("original_news_url", "")
                if is_github_repo_url(news_url):
                    log_message("🐙 GitHub repo detected — capturing README as evidence screenshot (MANDATORY)...")
                    evidence_filename = f"evidence_readme_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                    evidence_path = capture_github_readme_with_fallback(
                        news_url,
                        evidence_filename,
                        headline=script_data.get("title")
                    )
                    if evidence_path:
                        script_data["evidence_screenshot_path"] = evidence_path
                        script_data["use_case_evidence_url"] = f"{news_url}/blob/main/README.md"
                        script_data["is_github_readme"] = True
                        log_message(f"✅ GitHub README captured: {evidence_path}")
                    else:
                        # GitHub README is MANDATORY for repo topics - reject and try another topic
                        failed_headline = script_data.get("original_news_headline", title)
                        failed_url = news_url or "unknown"
                        failed_topics.append(failed_headline)
                        if failed_url != "unknown":
                            failed_topics.append(failed_url)
                        log_message(f"❌ GitHub README screenshot FAILED for: {failed_headline}")
                        log_message(f"   URL was: {failed_url}")
                        log_message(f"   Rejecting this topic and picking a different one... ({len(failed_topics)} items rejected so far)")
                        script_data = None
                        attempts += 1
                        continue
        
        if not screenshot_captured:
            # Screenshot is MANDATORY — reject this topic and try another
            failed_headline = script_data.get("original_news_headline", title)
            failed_url = news_url or "unknown"
            failed_topics.append(failed_headline)
            if failed_url != "unknown":
                failed_topics.append(failed_url)
            log_message(f"❌ Article screenshot FAILED for: {failed_headline}")
            log_message(f"   URL was: {failed_url}")
            log_message(f"   Rejecting this topic and picking a different one... ({len(failed_topics)} items rejected so far)")
            
            # Reset — skip audio generation entirely for this topic
            script_data = None
            attempts += 1
            continue

        # ── STEP 3c: Capture Evidence Screenshot (optional) ──────────────────
        # Skip if we already captured a GitHub README
        if script_data.get("is_github_readme"):
            log_message("ℹ️ GitHub README already captured as evidence — skipping secondary screenshot")
        else:
            evidence_url = script_data.get("use_case_evidence_url")
            if evidence_url and "http" in evidence_url:
                evidence_filename = f"evidence_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                evidence_path = capture_article_screenshot(
                    evidence_url, 
                    evidence_filename, 
                    headline=script_data.get("title")
                )
                if evidence_path:
                    script_data["evidence_screenshot_path"] = evidence_path
                    log_message(f"Evidence screenshot captured: {evidence_path}")
            else:
                log_message("No valid evidence URL found for secondary screenshot.")

        # ── STEP 3d: Entity Tags (Removed / Disabled) ───────────────────────
        # Entity fetching is completely disabled across the pipeline.

        # ── STEP 4: Generate Audio + Word Timestamps ──────────────────────────
        log_message("STEP 4: Generating voiceover + word timestamps...")
        custom_map = script_data.get("custom_map", {})
        
        # Select Avatar Video Sequentially from assets/video/*.mp4 (for Remotion Audio-Reactive Avatar)
        intro_videos = sorted(glob.glob("assets/video/*.mp4"))
        if not intro_videos:
            intro_videos = ["assets/video/Firefly_video_final.mp4"]
            
        selected_avatar = get_next_avatar(intro_videos)
        script_data["lipsync_face_path"] = selected_avatar
        script_data["avatar_video_path"] = selected_avatar
        log_message(f"🎭 Selected Sequential Avatar Video: {selected_avatar} (from {len(intro_videos)} options)")
        
        # Kaggle GPU handover is disabled by default (USE_KAGGLE_LIPSYNC=0) in favor of $0 Remotion Audio-Reactive Avatar
        use_kaggle_lipsync = os.environ.get("USE_KAGGLE_LIPSYNC", "0").strip().lower() in ("1", "true", "yes")
        has_kaggle = use_kaggle_lipsync and os.path.exists(os.path.expanduser("~/.kaggle/kaggle.json"))
        use_local_only = os.environ.get("USE_LOCAL_ONLY") == "true"
        # ── Word Count Pre-Flight Gate ────────────────────────────────────────
        script = script_data.get("script", "")
        word_count = len(script.split())
        expected_dur = word_count / 2.33  # ~140 WPM (2.33 words per second)
        
        if expected_dur < min_dur:
            log_message(f"⚠️ Script word count too low ({word_count} words, expected ~{expected_dur:.1f}s < {min_dur}s). Retrying script generation early to save GPU time.")
            if (attempts % 3 == 2):
                failed_headline = script_data.get("original_news_headline", title)
                failed_topics.append(failed_headline)
                log_message(f"⚠️ Topic '{failed_headline}' repeatedly too short. Skipping.")
                extra_instruction = ""
            else:
                extra_instruction = f"The previous script was too short at {word_count} words (expected ~{expected_dur:.0f}s). Make the script longer, aim for at least {int(min_dur * 2.4)} words (approx 25-35 seconds)."
            attempts += 1
            script_data = None
            continue

        # Upper bound: long Shorts kill completion rate. Measured TTS pace is
        # ~2.1-2.6 words/sec, so cap at ~85 words (≈ 33-40s). Retry at most
        # twice per run, then accept to avoid starving the pipeline.
        MAX_SCRIPT_WORDS = int(max_dur * 2.4)  # 35s → 84 words
        if word_count > MAX_SCRIPT_WORDS and shorten_retries < 2:
            shorten_retries += 1
            log_message(f"⚠️ Script too long ({word_count} words > {MAX_SCRIPT_WORDS}). Asking for a tighter rewrite (shorten retry {shorten_retries}/2) before GPU work.")
            extra_instruction = (
                f"The previous script was TOO LONG at {word_count} words. Rewrite it in {int(max_dur * 1.9)}-{MAX_SCRIPT_WORDS} words "
                f"(20-35 seconds). Keep the hook in the first 8 words, cut filler, keep the loop ending."
            )
            attempts += 1
            script_data = None
            continue
        if has_kaggle and not use_local_only:
            results = trigger_kaggle_gpu_job(script_data, custom_map)
            
            # Check if Kaggle returned a structured error (new: dict with "error" key)
            kaggle_failed = False
            if results is None:
                kaggle_failed = True
                log_message("❌ Kaggle Handover returned None (unexpected failure).")
            elif isinstance(results, dict) and "error" in results:
                kaggle_failed = True
                error_type = results["error"]
                error_msg = results.get("message", "Unknown")
                log_message(f"❌ Kaggle Handover failed: [{error_type}] {error_msg}")
            
            if not kaggle_failed:
                # Kaggle succeeded — use its results
                audio_path = results.get("audio_path")
                duration = results.get("duration")
                word_timestamps = results.get("word_timestamps")
                ls_path = results.get("lipsync_path")
                script_data["kaggle_lipsync_path"] = ls_path
                
                # Verify files exist on disk before reporting success
                ls_received = ls_path and os.path.exists(ls_path)
                audio_received = audio_path and os.path.exists(audio_path)
                
                if audio_received and ls_received:
                    log_message("✅ Received Audio and Lip-Sync from Kaggle GPU!")
                elif audio_received:
                    log_message("✅ Received Audio from Kaggle GPU! (Lip-Sync was missing/failed)")
                else:
                    # CRITICAL: Kaggle results missing audio — pipeline failure
                    log_message("❌ Kaggle job finished but critical audio output is missing.")
                    return False
            else:
                # ── FALLBACK: Generate audio via cloud TTS (no GPU needed) ──
                log_message("🔄 Kaggle GPU unavailable. Falling back to cloud TTS (ElevenLabs/Edge)...")
                log_message("⚠️ Lip-sync will be SKIPPED for this video (requires GPU).")
                
                try:
                    notify_telegram(
                        f"🔄 Kaggle GPU fallback activated\n\n"
                        f"Using cloud TTS instead. Lip-sync skipped.\n"
                        f"Topic: {script_data.get('original_news_headline', 'Unknown')}",
                        "⚠️"
                    )
                except Exception:
                    pass
                
                audio_path, duration, word_timestamps = generate_voiceover(
                    script, custom_phonetic_map=custom_map, api_key=GEMINI_API_KEY
                )
                script_data["kaggle_lipsync_path"] = None  # No lip-sync available
                script_data["skip_avatar"] = True           # Skip avatar PiP in video render
                kaggle_fallback_used = True
        else:
            audio_path, duration, word_timestamps = generate_voiceover(script, custom_phonetic_map=custom_map, api_key=GEMINI_API_KEY)
        

        if not audio_path:
            log_message("ERROR: Audio generation failed.")
            failed_headline = script_data.get("original_news_headline", title)
            failed_topics.append(failed_headline)
            attempts += 1
            continue

        if duration < min_dur:
            log_message(f"Audio too short ({duration:.1f}s < {min_dur}s). Retrying...")
            # If we've tried multiple times and it's still too short, maybe just skip this topic
            if (attempts % 3 == 2):
                failed_headline = script_data.get("original_news_headline", title)
                failed_topics.append(failed_headline)
                log_message(f"⚠️ Topic '{failed_headline}' repeatedly too short. Skipping.")
                extra_instruction = ""
            else:
                extra_instruction = f"The previous script was too short at {duration:.0f}s. Make the script slightly longer, aim for 25-35 seconds of speaking."
            attempts += 1
            continue

        log_message(f"Audio OK: {duration:.1f}s | {len(word_timestamps)} word timestamps")
        
        break   # ← full success (script + screenshot + audio all OK)

    if not audio_path or not script_data or duration < min_dur:
        log_message("ERROR: Could not generate valid assets. Aborting.")
        return False
    
    if not script_data.get("screenshot_path"):
        log_message("ERROR: Could not capture article screenshot after all retries. Aborting.")
        return False

    # Store word_timestamps in script_data for evidence screenshot word highlighting
    script_data["word_timestamps"] = word_timestamps
    
    # ── STEP 4.5: Reserve Topic Early ─────────────────────────────────────────
    log_message("STEP 4.5: Reserving topic in tracker to prevent reuse on failure...")
    title  = script_data.get("title", "Tech News!")
    subcat = script_data.get("sub_category", "")
    # Normalize companies_mentioned to list of strings (handle both string and dict formats)
    raw_companies = script_data.get("companies_mentioned", [])
    companies = []
    for c in raw_companies:
        if isinstance(c, dict):
            name = c.get("name")
            if name:
                companies.append(name)
        elif isinstance(c, str):
            companies.append(c)
    keywords    = script_data.get("keywords", [])
    breaking_level = script_data.get("breaking_news_level", 0)
    voice_used  = script_data.get("edge_tts_voice")
    
    student_vector = script_data.get("topic_category") if (topic_type == "student" or (isinstance(script_data.get("topic_category"), str) and script_data.get("topic_category", "").startswith("student"))) else None
    dyk_vector = script_data.get("topic_category") if topic_type == "did_you_know" else None
    resolved_topic_source = (
        detect_source_from_url(script_data.get("original_news_url")) or "tech_news"
        if target_source == "all"
        else target_source
    )
    record_story(
        title, script_data.get("original_news_headline"),
        subcat, companies, keywords, breaking_level,
        voice_used, "pending_upload", script_data.get("original_news_url"),
        topic_type=topic_type, target_country=target_country,
        avatar_used=script_data.get("lipsync_face_path"),
        student_vector=student_vector,
        dyk_vector=dyk_vector,
        topic_source=resolved_topic_source
    )

    # ── STEP 5: Build Visual Chunks ───────────────────────────────────────────
    log_message("STEP 5: Grouping words into visual chunks...")
    sub_chunks = script_data.get("subtitle_chunks", [])
    for sc in sub_chunks:
        if "text" in sc:
            sc["text"] = clean_tts_text(sc["text"], phonetic=False)
            
    chunks = build_chunks(word_timestamps, sub_chunks)
    chunks = redistribute_to_audio_duration(chunks, duration)
    log_message(f"Built {len(chunks)} visual chunks from {len(word_timestamps)} words.")

    # ── STEP 6: Engagement & Retention Layers ─────────────────────────────────
    # Entity fetching is completely disabled across the pipeline.
    
    # Enable Kinetic Layers (Production Spec 2026)
    retention_config = get_retention_layers_config()
    script_data["retention_config"] = retention_config
    log_message(f"Engagement Layers Active: {list(retention_config.keys())}")

    # ── STEP 7: Visual Generation (Hyperframes + Remotion primary for Shorts) ──
    topic_context = script_data.get("original_news_headline", title)
    is_longform = "Slot C" in slot

    use_hf_remotion_visuals = (
        not is_longform
        and os.environ.get("USE_HYPERFRAMES_REMOTION_VISUALS", "1").strip().lower() in ("1", "true", "yes")
    )
    hf_remotion_ready = False
    if use_hf_remotion_visuals:
        try:
            from shorts_video_composer import (
                assign_hyperframes_remotion_visuals,
                is_hybrid_renderer_ready,
            )
            hf_remotion_ready = is_hybrid_renderer_ready()
        except Exception:
            hf_remotion_ready = False

    if use_hf_remotion_visuals and hf_remotion_ready:
        log_message("STEP 7: Generating native Hyperframes + Remotion motion-graphic visuals for Shorts...")
        chunks = assign_hyperframes_remotion_visuals(chunks, script_json=script_data)
        style_guide = None
    else:
        log_message("STEP 7: Generating visuals using Google Veo and Google Image (primary option)...")
        # Generate global visual style guide for consistency
        style_guide = generate_visual_style_guide(topic_context)
        # Try the primary generator first (Veo and Imagen)
        chunks = fetch_all_chunk_visuals(chunks, topic_context=topic_context, script_data=script_data, is_longform=is_longform)

    # Check success rate of the primary generator
    def is_valid_engagement_source(source):
        if not source:
            return False
        valid_keywords = [
            "Hyperframes+Remotion", "Veo", "Agnes", "MoneyPrinterTurbo", "Imagen",
            "Screenshot", "HuggingFace", "Cloudflare", "Pollinations", "Nano-Scene",
            "Pexels", "Pixabay",
        ]
        return any(k in source for k in valid_keywords)

    gen_success = sum(
        1 for c in chunks
        if (c.get("visual_path") or c.get("visual_type") == "motion")
        and is_valid_engagement_source(c.get("source"))
    )
    
    if gen_success < len(chunks) * 0.5:
        log_message(f"⚠️ Primary visual generator only generated {gen_success}/{len(chunks)} visuals. Falling back to nano-scene engine (Imagen)...")
        chunks = generate_nano_scene_visuals(chunks, topic_context, style_guide=style_guide)
        
        # Check if nano-scene engine ALSO failed to produce new visuals
        final_success = sum(1 for c in chunks if c.get("visual_path") and os.path.exists(c["visual_path"]) and is_valid_engagement_source(c.get("source")))
        
        if final_success < len(chunks) * 0.5:
            log_message(f"⚠️ Both primary and nano-scene visual generation failed (only {final_success}/{len(chunks)} succeeded). Falling back to whiteboard animation videos!")
            from whiteboard_gen import generate_whiteboard_visuals
            chunks = generate_whiteboard_visuals(chunks, topic_context, is_longform=is_longform)
    else:
        log_message(f"✅ Primary visual generator successfully created {gen_success}/{len(chunks)} clips/images.")

    # ── STEP 7.5: Validate Visual Assets Before Render ──────────────────────────
    log_message("STEP 7.5: Validating visual assets exist on disk...")
    validated_chunks = []
    screenshot_fallback = script_data.get("screenshot_path")
    for chunk in chunks:
        vp = chunk.get("visual_path")
        if vp and os.path.exists(vp):
            validated_chunks.append(chunk)
        else:
            chunk_id = chunk.get("chunk_id", "unknown")
            log_message(f"⚠️ Chunk {chunk_id} missing visual asset: {vp}")
            # Try to use screenshot as fallback
            if screenshot_fallback and os.path.exists(screenshot_fallback):
                log_message(f"   → Using main screenshot as fallback for chunk {chunk_id}")
                chunk["visual_path"] = screenshot_fallback
                chunk["visual_type"] = "photo"
                chunk["source"] = "Screenshot fallback"
                validated_chunks.append(chunk)
            elif chunk.get("source", "").startswith("Real Article Screenshot") or chunk.get("source", "").startswith("Evidence Screenshot"):
                # Screenshot was expected but file missing - try evidence screenshot
                evidence_fallback = script_data.get("evidence_screenshot_path")
                if evidence_fallback and os.path.exists(evidence_fallback):
                    log_message(f"   → Using evidence screenshot as fallback for chunk {chunk_id}")
                    chunk["visual_path"] = evidence_fallback
                    chunk["visual_type"] = "photo"
                    chunk["source"] = "Evidence screenshot fallback"
                    validated_chunks.append(chunk)
                else:
                    log_message(f"❌ Chunk {chunk_id} has no valid visual fallback!")
            else:
                log_message(f"❌ Chunk {chunk_id} has no valid visual fallback!")
    
    if not validated_chunks:
        log_message("ERROR: No chunks have valid visual assets after validation. Aborting.")
        return False
    
    chunks = validated_chunks
    log_message(f"✅ Validated {len(chunks)}/{len(chunks)} chunks have visual assets.")
    
    # ── STEP 8: Render Video ──────────────────────────────────────────────────
    log_message("STEP 8: Rendering final video with all engagement layers...")
    try:
        title  = script_data.get("title")
        script = script_data.get("script")
        subcat = script_data.get("sub_category", "")
        # Normalize companies_mentioned to list of strings
        raw_companies = script_data.get("companies_mentioned", [])
        companies = []
        for c in raw_companies:
            if isinstance(c, dict):
                name = c.get("name")
                if name:
                    companies.append(name)
            elif isinstance(c, str):
                companies.append(c)
        keywords    = script_data.get("keywords", [])
        hashtags    = script_data.get("hashtags", [])
        breaking_level = script_data.get("breaking_news_level", 0)
        voice_used  = script_data.get("edge_tts_voice")

        # Determine visual style theme matching the tone/topic of the spoken content
        def get_color_theme_for_topic(category, title, keywords):
            cat_lower = str(category).lower()
            title_lower = str(title).lower()
            kw_lower = [str(k).lower() for k in keywords]
            
            # 1. Cyber Security / Privacy / Threat / Danger / Scam -> Deep Red
            red_indicators = ["security", "privacy", "hack", "scam", "leak", "danger", "scary", "threat", "cyber", "exploit", "warning", "ban"]
            if any(x in cat_lower or x in title_lower for x in red_indicators) or any(x in k for k in kw_lower for x in red_indicators):
                return {"background": "#1A0000", "accent": "#FF4444", "text": "#ffffff"} # Deep Red
                
            # 2. Coding / Development / GitHub / Automation / Tech Tips -> Hacker Green
            green_indicators = ["code", "coding", "developer", "github", "repo", "automation", "workflow", "tip", "hack", "productivity", "python", "javascript", "programming"]
            if any(x in cat_lower or x in title_lower for x in green_indicators) or any(x in k for k in kw_lower for x in green_indicators):
                return {"background": "#0F1A12", "accent": "#00FF7F", "text": "#ffffff"} # Hacker Green
                
            # 3. Business / Finance / Startup / Career / Hustle / Money -> Dark Gold
            gold_indicators = ["money", "earn", "hustle", "business", "startup", "finance", "career", "job", "salary", "million", "billion", "market", "stock", "cost"]
            if any(x in cat_lower or x in title_lower for x in gold_indicators) or any(x in k for k in kw_lower for x in gold_indicators):
                return {"background": "#0D0D1A", "accent": "#FFD700", "text": "#ffffff"} # Dark Gold
                
            # 4. Neural Nets / Models / LLMs / Big Tech Giants (OpenAI, Gemini, Meta) -> Neon Purple
            purple_indicators = ["model", "llm", "gemini", "openai", "gpt", "claude", "meta", "nvidia", "deepseek", "anthropic", "apple", "microsoft"]
            if any(x in cat_lower or x in title_lower for x in purple_indicators) or any(x in k for k in kw_lower for x in purple_indicators):
                return {"background": "#10002B", "accent": "#E0AAFF", "text": "#ffffff"} # Neon Purple

            # 5. Default/General AI / High-tech -> Cyber Cyan
            return {"background": "#121212", "accent": "#00E5FF", "text": "#ffffff"} # Cyber Cyan

        chosen_style = get_color_theme_for_topic(subcat, title, keywords)
        script_data["color_theme"] = chosen_style

        log_message("STEP 8: Calling video renderer...")
        try:
            video_path = create_video(audio_path, script_data, chunks)
        except MemoryError as e:
            log_message(f"❌ OUT OF MEMORY during video render: {e}")
            log_message("💡 Try reducing video resolution or chunk count")
            return False
        except Exception as e:
            log_message(f"❌ Video render exception: {type(e).__name__}: {e}")
            traceback.print_exc()
            return False
        
        if not video_path:
            log_message("ERROR: create_video returned None")
            return False
            
        if not os.path.exists(video_path):
            log_message(f"ERROR: Video file not created at expected path: {video_path}")
            # Check output directory for any video files
            output_files = glob.glob(os.path.join(OUTPUT_DIR, "*.mp4"))
            if output_files:
                log_message(f"   Found other video files in output: {output_files}")
            return False
            
        file_size = os.path.getsize(video_path)
        if file_size == 0:
            log_message(f"ERROR: Video file is empty (0 bytes): {video_path}")
            return False
            
        log_message(f"✅ Video rendered successfully: {video_path} ({file_size/1024/1024:.1f} MB)")
    except Exception as e:
        traceback.print_exc()
        log_message(f"ERROR: Video render failed: {e}")
        return False

    # ── STEP 8: Generate Thumbnail ────────────────────────────────────────────
    log_message("STEP 8: Generating thumbnail...")
    thumbnail_path = generate_thumbnail(script_data)

    # ── STEP 9: Automatic Upload (Consent removed) ──────────────────────────
    log_message("STEP 9: Telegram upload consent removed. Proceeding to upload...")
    approved = True

    # ── STEP 10: YouTube Upload ───────────────────────────────────────────────
    log_message("STEP 10: Uploading to YouTube...")
    # Ensure variety in titles using the options if generated
    ai_desc = script_data.get("description", "")
    if script_data.get("title_options"):
        title = random.choice(script_data["title_options"])
    
    # Generate dynamic, optimized hashtags and tags
    raw_people = script_data.get("people", [])
    initial_people = []
    if isinstance(raw_people, list):
        for p in raw_people:
            if isinstance(p, dict):
                p_name = p.get("name")
                if p_name:
                    initial_people.append(p_name)
            elif isinstance(p, str) and p.strip():
                initial_people.append(p.strip())
    elif isinstance(raw_people, str) and raw_people.strip():
        initial_people.append(raw_people.strip())
    target_country = script_data.get("target_country", "US")
    optimized_metadata = get_optimized_metadata(
        title=title,
        script=script,
        sub_category=script_data.get("sub_category", ""),
        initial_keywords=script_data.get("keywords", []),
        initial_companies=script_data.get("companies_mentioned", []),
        initial_people=initial_people,
        initial_hashtags=script_data.get("hashtags", []),
        is_shorts=True,
        target_country=target_country,
        editorial_perspective=script_data.get("editorial_perspective"),
        content_fingerprint=script_data.get("content_fingerprint"),
        topic_category=script_data.get("topic_category")
    )
    hashtags = optimized_metadata["hashtags"]
    tags = optimized_metadata["tags"]
    
    log_message(f"Optimized Tags: {tags}")
    log_message(f"Optimized Hashtags: {hashtags}")

    # ── Output Metadata ──
    relevant_links = script_data.get("relevant_links", [])
    source_url = script_data.get("original_news_url", "")
    
    # Shorts-optimized description: hook first, hashtags STRICTLY AT THE LAST
    is_shorts_upload = "Slot C" not in slot  # Slot C = longform
    if is_shorts_upload:
        hashtag_str = " ".join(hashtags) if hashtags else ""
        hook_line = script_data.get("hook_text", title)
        source_line = f"📰 Source: {source_url}\n" if source_url else ""
        # Add editorial perspective for YPP compliance
        editorial_line = ""
        if script_data.get("editorial_perspective"):
            editorial_line = f"\n🎯 Lens: {script_data['editorial_perspective']} | ID: {script_data.get('content_fingerprint', '')[:8]}\n"
        description = (
            f"{hook_line}\n\n"
            f"{ai_desc[:200]}\n\n"
            f"{source_line}"
            f"{editorial_line}"
            f"\n🚀 Daily AI News → https://t.me/technewsbyvj\n"
            f"💬 WhatsApp → https://whatsapp.com/channel/0029Vb75sw08vd1GsBm3RD1Z\n\n"
            f"⚠️ AI DISCLOSURE: AI-assisted production (voiceover narration, AI-generated conceptual visuals). All editorial decisions — topic selection, research, scriptwriting, analysis — by VJ. No deepfakes or synthetic depictions of real individuals.\n\n"
            f"{hashtag_str}"
        )
    else:
        description = format_description(ai_desc, script, hashtags, slot=slot, chunks=chunks, relevant_links=relevant_links, source_url=source_url, script_data=script_data)
    
    # NOTE: Hashtag-to-title appending removed — it looked auto-generated
    # and could trigger YouTube's spam classifiers.


    # YouTube Upload
    if dry_run:
        print("🧪 [DRY RUN] Simulating YouTube upload...")
        uploaded, result = True, "MOCK_VIDEO_ID"
    else:
        uploaded, result = upload_video(
            video_path=video_path,
            title=title,
            description=description,
            tags=tags,
            thumbnail_path=thumbnail_path,
            comment_hook=script_data.get("comment_hook"),
            is_longform=False,
            script_data=script_data
        )

    if not uploaded:
        log_message(f"WARNING: YouTube upload failed: {result} — continuing with other platforms")
        youtube_url = None
    else:
        youtube_url = f"https://youtu.be/{result}"
        log_message(f"SUCCESS: {youtube_url}")
    
    # Record hook pattern info for analytics tracking
    try:
        from hook_analytics import record_hook_performance, record_hook_text
        hook_pattern = script_data.get("hook_pattern")
        hook_variant = script_data.get("hook_variant")
        hook_text = script_data.get("hook_text")
        category = script_data.get("sub_category", "AI & Tech Tools")
        if hook_pattern and hook_variant:
            # Record initial upload (0 views initially, will be updated by analytics sync)
            record_hook_performance(
                category=category,
                pattern_id=hook_pattern,
                variant_id=hook_variant,
                views=0,  # Will be updated by analytics sync job
                retention_rate=0.0,
                engagement_rate=0.0
            )
            log_message(f"📊 Hook analytics initialized: {hook_pattern}/{hook_variant}")
            
            # Record the actual hook text for few-shot example retrieval
            if hook_text:
                record_hook_text(
                    category=category,
                    pattern_id=hook_pattern,
                    variant_id=hook_variant,
                    hook_text=hook_text,
                    video_id=result
                )
            
            # Store video_id -> hook mapping for analytics sync
            hook_video_map_file = os.path.join(LOGS_DIR, "hook_video_map.json")
            hook_video_map = {}
            if os.path.exists(hook_video_map_file):
                try:
                    with open(hook_video_map_file, "r") as f:
                        hook_video_map = json.load(f)
                except Exception:
                    pass
            
            hook_video_map[result] = {
                "video_id": result,
                "hook_pattern": hook_pattern,
                "hook_variant": hook_variant,
                "hook_text": hook_text,
                "category": category,
                "title": title,
                "uploaded_at": datetime.now().isoformat(),
                "synced": False
            }
            
            with open(hook_video_map_file, "w") as f:
                json.dump(hook_video_map, f, indent=2)
            
            log_message(f"📊 Hook-video mapping saved: {result} -> {hook_pattern}/{hook_variant}")
    except Exception as e:
        log_message(f"⚠️ Hook analytics init failed: {e}")

    # ── STEP 10c: X.com Auto-Post ─────────────────────────────────────────────
    log_message("STEP 10c: Auto-posting Short to X.com...")
    try:
        yt_link = youtube_url if youtube_url else "YouTube upload pending — check channel"
        x_tags = [f"#{t.lstrip('#').replace(' ', '')}" for t in hashtags if t and not t.startswith("@")]
        x_tags_str = " ".join(x_tags[:4])
        x_hook = title[:160].strip()
        x_post_text = f"🔥 {x_hook}\n\n🎥 Full breakdown: {yt_link}\n\n{x_tags_str}".strip()
        if dry_run:
            print("🧪 [DRY RUN] Simulating X.com auto-post...")
            x_uploaded, x_result = True, "MOCK_TWEET_ID"
        else:
            x_uploaded, x_result = upload_video_to_x(video_path, x_post_text)

        if x_uploaded:
            log_message(f"SUCCESS: Posted video to X.com! Tweet ID: {x_result}")
        else:
            log_message(f"WARNING: X.com posting skipped/failed: {x_result}")
    except Exception as ex:
        log_message(f"WARNING: X.com auto-post failed: {ex}")

    # ── STEP 10d: Instagram Reels Auto-Post ───────────────────────────────────
    log_message("STEP 10d: Auto-posting Reel to Instagram...")
    try:
        # Use platform-native Instagram caption (line breaks, niche + broad hashtags, @mentions)
        ig_caption = format_instagram_caption(description, hashtags, youtube_url, script_data)
        if dry_run:
            print("🧪 [DRY RUN] Simulating Instagram Reel upload...")
            ig_uploaded, ig_result = True, "MOCK_IG_REEL_ID"
        else:
            ig_uploaded, ig_result = upload_reel_to_instagram(video_path, ig_caption)

        if ig_uploaded:
            log_message(f"SUCCESS: Posted Reel to Instagram! ID: {ig_result}")
        else:
            log_message(f"WARNING: Instagram posting skipped/failed: {ig_result}")
    except Exception as ex:
        log_message(f"WARNING: Instagram auto-post failed: {ex}")

    # ── STEP 10e: Facebook Reels Auto-Post ───────────────────────────────────
    log_message("STEP 10e: Auto-posting Reel to Facebook...")
    try:
        # Check if already uploaded to Facebook (prevent duplicate uploads)
        news_headline = script_data.get("original_news_headline", "")
        if news_headline:
            from topic_tracker import load_tracker
            tracker = load_tracker()
            existing_fb_id = None
            for entry in tracker.get("history", []):
                if entry.get("news_headline") == news_headline:
                    existing_fb_id = entry.get("facebook_post_id")
                    break
            if existing_fb_id:
                log_message(f"⏭️ Skipping Facebook upload — already posted (ID: {existing_fb_id})")
                fb_uploaded, fb_result = True, existing_fb_id
            else:
                # Platform-native Facebook caption (5-8 hashtags max, clean body, link in first comment)
                fb_caption = format_facebook_caption(description, hashtags, youtube_url, script_data)
                fb_first_comment = get_facebook_first_comment(youtube_url, hashtags, script_data)
                if dry_run:
                    print("🧪 [DRY RUN] Simulating Facebook Reel upload...")
                    fb_uploaded, fb_result = True, "MOCK_FB_REEL_ID"
                else:
                    # Direct native video binary upload (not YouTube link) to avoid algorithmic reach penalties
                    fb_uploaded, fb_result = post_video_to_facebook_page(video_path, fb_caption, fb_first_comment)
                    if not fb_uploaded:
                        print("⚠️ [Facebook] Trying fallback regular video upload...")
                        fb_uploaded, fb_result = post_video_to_facebook_page_fallback(video_path, fb_caption)

                if fb_uploaded:
                    log_message(f"SUCCESS: Posted Reel to Facebook! ID: {fb_result}")
                    # Track Facebook post ID to prevent duplicate uploads
                    if news_headline and fb_result and fb_result != "MOCK_FB_REEL_ID":
                        update_facebook_post_id(news_headline, fb_result)
                else:
                    log_message(f"WARNING: Facebook posting skipped/failed: {fb_result}")
        else:
            log_message("WARNING: No news_headline in script_data, skipping Facebook upload")
    except Exception as ex:
        log_message(f"WARNING: Facebook auto-post failed: {ex}")

    # ── STEP 10f: Telegram Video Auto-Post ───────────────────────────────────
    log_message("STEP 10f: Auto-posting video to Telegram...")
    try:
        # Use dedicated Telegram caption for Shorts
        tg_caption = format_telegram_caption(title, description, hashtags, youtube_url, script_data)
        if dry_run:
            print("🧪 [DRY RUN] Simulating Telegram video upload...")
            tg_uploaded, tg_result = True, "MOCK_TELEGRAM_VIDEO_ID"
        else:
            tg_uploaded, tg_result = send_video_to_telegram(video_path, tg_caption)

        if tg_uploaded:
            log_message(f"SUCCESS: Posted video to Telegram! File ID: {tg_result}")
        else:
            log_message(f"WARNING: Telegram posting skipped/failed: {tg_result}")
    except Exception as ex:
        log_message(f"WARNING: Telegram auto-post failed: {ex}")

    # ── STEP 10g: Threads Auto-Post ────────────────────────────────────────────
    log_message("STEP 10g: Auto-posting to Threads...")
    try:
        # Use dedicated Threads caption for Shorts
        threads_caption = format_threads_caption(title, description, hashtags, youtube_url, script_data)
        source_url = script_data.get("original_news_url", "") if script_data else ""
        if dry_run:
            print("🧪 [DRY RUN] Simulating Threads upload...")
            threads_uploaded, threads_result = True, "MOCK_THREADS_POST_ID"
        else:
            threads_uploaded, threads_result = upload_video_to_threads(video_path, threads_caption, source_url=source_url, youtube_url=youtube_url)

        if threads_uploaded:
            log_message(f"SUCCESS: Posted to Threads! ID: {threads_result}")
        else:
            log_message(f"WARNING: Threads posting skipped/failed: {threads_result}")
    except Exception as ex:
        log_message(f"WARNING: Threads auto-post failed: {ex}")

    # ── STEP 10b: Generate Pinned Comment ───────────────────────────────────
    next_slot = get_next_slot(slot)
    pinned_comment = generate_pinned_comment(script_data, next_slot)
    log_message(f"📌 PINNED COMMENT TEMPLATE:\n\n{pinned_comment}\n")

    # ── STEP 11: Update Tracker ───────────────────────────────────────────────
    log_message("STEP 11: Updating YouTube URL in tracker...")
    update_youtube_url(script_data.get("original_news_headline"), youtube_url)

    # ── STEP 12: Cleanup Output Folder ────────────────────────────────────────
    log_message("STEP 12: Cleaning up output folder...")
    cleaned_count = 0
    for f in glob.glob(os.path.join(OUTPUT_DIR, "*")):
        try:
            if os.path.isfile(f):
                os.remove(f)
                cleaned_count += 1
        except Exception as e:
            log_message(f"Failed to delete {f}: {e}")

    log_message("=== PIPELINE COMPLETED SUCCESSFULLY ===")
    
    notify_telegram(f"✅ Video Live & Pipeline Finished!\n\n{title}\n{youtube_url}\n\n🧹 Output folder cleaned ({cleaned_count} files removed).", "🚀")
    
    # ── STEP 13: Terminate Orphan Processes ───────────────────────────────────
    log_message("STEP 13: Terminating leftover ffmpeg processes to prevent pipeline hang...")
    try:
        # In CI/CD, orphaned ffmpeg processes can hold stdout open and cause the job to hang
        os.system("pkill -9 -f ffmpeg")
    except Exception as e:
        log_message(f"Process cleanup failed: {e}")
    
    return True


def run_local(topic_type="auto", dry_run=False, topic_source="auto"):
    # XTTS server launch removed. Calling pipeline directly.
    success = run_pipeline(topic_type=topic_type, dry_run=dry_run, topic_source=topic_source)
    if not success:
        print("❌ Pipeline failed. Exiting with error code.")
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--now", action="store_true", help="Run pipeline immediately.")
    parser.add_argument("--type", type=str, choices=["auto", "did_you_know", "research", "tools", "news", "tech_trends", "vaibhav", "interview_questions", "student"], default="auto", help="Content type mapped to the schedule")
    parser.add_argument("--dry-run", action="store_true", help="Run without uploading to YouTube/X.com/Telegram.")
    parser.add_argument(
        "--source",
        type=str,
        choices=[
            "auto",
            "all",
            "tech_news",
            "google_trends",
            "hackernews",
            "youtube",
            "youtube_outliers",
            "reddit",
            "github",
            "medium",
            "huggingface_hub",
        ],
        default="auto",
        help="Topic source selection (auto aggregates all generic tech sources)",
    )
    parser.add_argument("--ai-flag", default="true", help="Altered/Synthetic content disclosure (default: true)")
    args = parser.parse_args()

    ai_flag_val = "true" if str(args.ai_flag).lower() in ("true", "1", "yes") else "false"
    os.environ["AI_FLAG"] = ai_flag_val

    if args.now or args.dry_run:
        run_local(topic_type=args.type, dry_run=args.dry_run, topic_source=args.source)
    else:
        print("Usage: python main.py --now")
        print("For dry runs: python main.py --dry-run")
        print("For scheduled runs: python scheduler.py")
