---
name: youtube-agent-skill
description: Channel strategy, viral outlier research (/yt-viral), voice-consistent retention scripting (/yt-script via channel_voice.md), and title+thumbnail anti-repetition packaging (/yt-package) for Shorts and Longform YouTube pipelines.
---

# YouTube Agent Skill Integration

Adapted from `Jakeschincariol/youtube-agent-skill` into the automated `YtDidYouKnowByVJ` pipelines:

## 1. Viral Outlier Research (`/yt-viral`)
- Powered by `youtube_outlier_ranker.py` (ranks trending/competitor tech topics by outlier momentum before script generation).
- Rewrites winning angles into the channel's own voice via `channel_voice.md`.

## 2. Voice-Locked Retention Scripting (`/yt-script`)
- `channel_voice.md` is automatically loaded by `_load_channel_voice_profile()` in `gemini_script.py` and `gemini_script_longform.py`.
- Enforces: active voice, banned AI clichés, 0–2s hook promise, mid-script open loop, and seamless replay loop / end-screen bridge.

## 3. Title + Thumbnail Pairing & SEO (`/yt-package`, `/yt-seo`)
- Both script generators request a paired `custom_hook` (2–4 uppercase words) that triggers curiosity and **never repeats words from `title`**.
- `thumbnail_gen.py` + `shorts_studio/src/ThumbnailStudio.tsx` render `custom_hook` in 3 high-CTR variants (`authority`, `curiosity`, `urgency`).
- `tags_helper.py` generates optimized YouTube tags and hashtags.
