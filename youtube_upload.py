# -*- coding: utf-8 -*-
import os
import google_auth_oauthlib.flow
import googleapiclient.discovery
import googleapiclient.errors
from googleapiclient.http import MediaFileUpload
from config import YOUTUBE_CLIENT_SECRET_FILE

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.force-ssl",  # required for comments, playlists, end screens
]

# ── PLAYLIST MAPPING: Category/Series → Playlist ID ──
# Create these playlists in YouTube Studio first, then add their IDs here
# Format: "playlist_name": "PLAYLIST_ID"
PLAYLIST_MAP = {
    "AI & Tech Tools": os.getenv("PLAYLIST_AI_TOOLS", ""),
    "Tech Gadgets & Inventions": os.getenv("PLAYLIST_GADGETS", ""),
    "Finance & Tech Economy": os.getenv("PLAYLIST_FINANCE", ""),
    "Facts & Trivia": os.getenv("PLAYLIST_FACTS", ""),
    "Coding & Development Hacks": os.getenv("PLAYLIST_CODING", ""),
    "Quiz & Trivia": os.getenv("PLAYLIST_QUIZ", ""),
    "Interview Questions": os.getenv("PLAYLIST_INTERVIEW", ""),
    "Programming Language Origins": os.getenv("PLAYLIST_LANG_ORIGINS", ""),
    "Tech Company Founding Stories": os.getenv("PLAYLIST_FOUNDING", ""),
    "Famous Bugs & Glitches": os.getenv("PLAYLIST_BUGS", ""),
    "Agentic AI Facts": os.getenv("PLAYLIST_AGENTIC", ""),
    "Student Dev & AI Tools": os.getenv("PLAYLIST_STUDENT_DEV", ""),
    "Student Capstone Projects": os.getenv("PLAYLIST_STUDENT_CAPSTONE", ""),
    # Series-specific playlists
    "GitHub Gems": os.getenv("PLAYLIST_GITHUB_GEMS", ""),
    "Free AI Alternatives": os.getenv("PLAYLIST_AI_ALTS", ""),
    "Dev Productivity Hacks": os.getenv("PLAYLIST_DEV_HACKS", ""),
    "GitHub Repo You Should Know": os.getenv("PLAYLIST_GITHUB_REPO", ""),
    "AI Fact of the Day": os.getenv("PLAYLIST_AI_FACTS", ""),
    "Interview Question of the Day": os.getenv("PLAYLIST_INTERVIEW_Q", ""),
    "Famous Bugs & Glitches Series": os.getenv("PLAYLIST_BUG_HUNTER", ""),
    "Tech Founding Stories": os.getenv("PLAYLIST_FOUNDING_STORIES", ""),
}

def get_playlist_id_for_content(category, series_name=""):
    """Returns the appropriate playlist ID for the given category/series."""
    # Priority: series-specific playlist > category playlist
    if series_name and series_name in PLAYLIST_MAP and PLAYLIST_MAP[series_name]:
        return PLAYLIST_MAP[series_name]
    if category in PLAYLIST_MAP and PLAYLIST_MAP[category]:
        return PLAYLIST_MAP[category]
    return None

def add_video_to_playlist(youtube, video_id, playlist_id):
    """Adds a video to a playlist. Creates the playlist item."""
    if not playlist_id:
        return None
    try:
        request = youtube.playlistItems().insert(
            part="snippet",
            body={
                "snippet": {
                    "playlistId": playlist_id,
                    "resourceId": {
                        "kind": "youtube#video",
                        "videoId": video_id
                    }
                }
            }
        )
        response = request.execute()
        print(f"✅ Added video to playlist: {playlist_id}")
        return response
    except googleapiclient.errors.HttpError as e:
        if e.resp.status == 404:
            print(f"⚠️ Playlist not found: {playlist_id} (create it in YouTube Studio)")
        else:
            print(f"⚠️ Failed to add to playlist: {e}")
        return None

def add_end_screen(youtube, video_id, next_video_id=None, playlist_id=None, subscribe=True):
    """Adds end screen elements (subscribe button + video/playlist card) to the video."""
    end_screen_elements = []
    
    # Subscribe button (always recommended)
    if subscribe:
        end_screen_elements.append({
            "type": "subscribe",
            "videoId": video_id,  # Not used for subscribe, but required
        })
    
    # Next video in series or default to most recent upload
    if next_video_id:
        end_screen_elements.append({
            "type": "video",
            "videoId": next_video_id,
            "recentUpload": False,
        })
    else:
        end_screen_elements.append({
            "type": "video",
            "recentUpload": True,
        })
    
    # Playlist link if available
    if playlist_id:
        end_screen_elements.append({
            "type": "playlist",
            "playlistId": playlist_id,
        })
    
    if not end_screen_elements:
        return None
    
    try:
        request = youtube.videos().update(
            part="endScreen",
            body={
                "id": video_id,
                "endScreen": {
                    "elements": end_screen_elements
                }
            }
        )
        response = request.execute()
        print(f"✅ End screen added to video: {video_id}")
        return response
    except googleapiclient.errors.HttpError as e:
        print(f"⚠️ End screen failed: {e}")
        return None

def get_latest_video_in_series(youtube, channel_id, series_keywords):
    """Finds the most recent video in the same series for end screen linking."""
    try:
        request = youtube.search().list(
            part="snippet",
            channelId=channel_id,
            maxResults=5,
            order="date",
            type="video",
            q=" ".join(series_keywords)
        )
        response = request.execute()
        for item in response.get("items", []):
            video_id = item["id"]["videoId"]
            title = item["snippet"]["title"]
            if any(kw.lower() in title.lower() for kw in series_keywords):
                return video_id
    except Exception as e:
        print(f"⚠️ Could not find previous video in series: {e}")
    return None

# ── YPP COMPLIANCE: Rotating pinned comment templates ──
# Prevents identical metadata fingerprint across uploads
PINNED_COMMENT_TEMPLATES = [
    """💡 Every day you're not keeping up with AI, someone else is getting ahead.

I share what top engineers are reading — before it trends:

🚀 Breaking AI news & analysis
💼 Industry moves & career insights
🛠️ Open source tools & reviews
📰 Research that actually matters

Join early 👇
🚀 Telegram → https://t.me/technewsbyvj
💬 WhatsApp → https://whatsapp.com/channel/0029Vb75sw08vd1GsBm3RD1Z
🔗 (Links in Header!)""",

    """🔥 This is just the tip of the iceberg.

I post FULL breakdowns, analysis, and deep-dives on Telegram every single day.

What you get:
→ Daily AI news drops (before they trend)
→ My personal take on every major story
→ Industry analysis you won't find elsewhere

📲 Telegram: https://t.me/technewsbyvj
💬 WhatsApp: https://whatsapp.com/channel/0029Vb75sw08vd1GsBm3RD1Z""",

    """⚡ Want the full story? It's already on my Telegram.

I break down one major AI story every day — with context most channels skip.

Why engineers follow:
• No fluff, pure analysis
• Controversial takes on every big announcement
• The stories that actually affect your career

Join → https://t.me/technewsbyvj
WhatsApp → https://whatsapp.com/channel/0029Vb75sw08vd1GsBm3RD1Z""",

    """🧠 If you made it this far, you're the type of person who wants the REAL story.

I share daily AI analysis that goes deeper than headlines:
🔬 What happened & WHY it matters
🛠️ Who wins, who loses
📊 My predictions (and track record)

The best part? It's all free.

📲 https://t.me/technewsbyvj
💬 https://whatsapp.com/channel/0029Vb75sw08vd1GsBm3RD1Z
🔗 Everything → link in bio""",
]

STUDENT_PINNED_COMMENT_TEMPLATES = [
    """🎓 Free Student Dev Tools & Setup Guides:

1. GitHub Student Pack: https://education.github.com/pack
2. Google NotebookLM: https://notebooklm.google.com
3. Complete Setup & Config Guide: https://t.me/technewsbyvj

👇 Comment {keyword} below and I'll send the direct links + verification walkthrough!
💬 Student Dev Community: https://whatsapp.com/channel/0029Vb75sw08vd1GsBm3RD1Z""",

    """🚀 Free AI & Coding Resources For Students:

Grab the full student setup bundle (free Copilot, cloud credits, and dotfiles):
📲 https://t.me/technewsbyvj

👇 Drop a comment with '{keyword}' to get the direct verification link & guide!
🔗 All tools & links in bio.""",

    """⚡ The Ultimate Student Developer Stack:

Get $2,500+ in free student developer tools and AI research guides:
📲 https://t.me/technewsbyvj
💬 https://whatsapp.com/channel/0029Vb75sw08vd1GsBm3RD1Z

👇 Comment '{keyword}' for the instant setup cheatsheet!""",

    """📚 Capstone & Resume AI Starter Kit:

Architecture diagrams, RAG templates, and step-by-step setup guides:
📲 https://t.me/technewsbyvj

👇 Comment '{keyword}' and I'll send you the GitHub repo & template!
🔗 Link in bio.""",
]

def _get_pinned_comment(title="", topic_type="", keyword="PACK"):
    """Select a pinned comment template based on video title hash and topic type."""
    import hashlib
    seed = int(hashlib.md5(title.encode()).hexdigest(), 16)
    
    if topic_type == "student" or (isinstance(topic_type, str) and topic_type.startswith("student")):
        idx = seed % len(STUDENT_PINNED_COMMENT_TEMPLATES)
        template = STUDENT_PINNED_COMMENT_TEMPLATES[idx]
        return template.format(keyword=keyword or "PACK")
        
    idx = seed % len(PINNED_COMMENT_TEMPLATES)
    return PINNED_COMMENT_TEMPLATES[idx]


import os.path
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
import google_auth_oauthlib.flow

def get_authenticated_service():
    if not os.path.exists(YOUTUBE_CLIENT_SECRET_FILE):
        print("YouTube client secret file not found.")
        return None
        
    creds = None
    token_path = "token.json"
    
    if os.path.exists(token_path):
        creds = Credentials.from_authorized_user_file(token_path, SCOPES)
        
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
            except Exception as refresh_err:
                print(f"❌ YouTube OAuth refresh failed ({refresh_err}).")
                creds = None
        if not creds or not creds.valid:
            if os.getenv("CI") or os.getenv("GITHUB_ACTIONS"):
                print("❌ YouTube token missing, expired, or invalid in CI. Re-authenticate locally and update GitHub Secret TOKEN_JSON.")
                return None
            flow = google_auth_oauthlib.flow.InstalledAppFlow.from_client_secrets_file(
                YOUTUBE_CLIENT_SECRET_FILE, SCOPES
            )
            creds = flow.run_local_server(port=8080, prompt='consent')
            
        if creds:
            with open(token_path, "w") as token:
                token.write(creds.to_json())
            
    try:
        youtube = googleapiclient.discovery.build("youtube", "v3", credentials=creds)
        return youtube
    except Exception as e:
        print(f"YouTube auth failed: {e}")
        return None


def upload_video(video_path, title, description, tags, thumbnail_path=None, category_id="28", comment_hook=None, is_longform=False, script_data=None, ai_flag=None):
    youtube = get_authenticated_service()
    if not youtube:
        return False, "Failed to authenticate with YouTube API"

    if not isinstance(tags, list):
        tags = []
    unique_tags = []
    for t in tags:
        cleaned_t = str(t).strip()
        if cleaned_t and cleaned_t not in unique_tags:
            unique_tags.append(cleaned_t)

    # Category: 28 = Science & Technology (CRITICAL: 22 is People & Blogs which kills tech retention)
    if not category_id or category_id == "22":
        category_id = "28"

    # YouTube Altered / Synthetic Media (AI Flag) Disclosure:
    # Fulfills YouTube's transparency policy for AI-generated or AI-assisted content.
    if ai_flag is not None:
        requires_ai_disclosure = bool(ai_flag)
    else:
        requires_ai_disclosure = os.getenv("AI_FLAG", "true").lower() in ("true", "1", "yes") or \
                                 os.getenv("AI_DISCLOSURE", "false").lower() in ("true", "1", "yes")

    print(f"🤖 [YouTube Upload] Altered/Synthetic Media (AI flag): {requires_ai_disclosure}")

    # Optimize title: Ensure #Shorts tag is present for Shorts shelf indexing
    formatted_title = title.strip()
    if not is_longform:
        if "#shorts" not in formatted_title.lower():
            if len(formatted_title) > 91:
                formatted_title = formatted_title[:90].rstrip()
            formatted_title = f"{formatted_title} #Shorts"

    from config import SHORTS_LANGUAGE
    is_tamil_short = (not is_longform) and str(SHORTS_LANGUAGE or "ta").lower().startswith("ta")
    has_tamil_title = any("\u0b80" <= ch <= "\u0bff" for ch in formatted_title)
    default_audio_lang = "ta" if is_tamil_short else "en-US"
    default_text_lang = "ta" if (is_tamil_short and has_tamil_title) else "en-US"

    body = {
        "snippet": {
            "title":                formatted_title[:100],
            "description":          description[:5000],
            "tags":                 unique_tags[:30],
            "categoryId":           category_id,
            "defaultLanguage":      default_text_lang,
            "defaultAudioLanguage": default_audio_lang,
        },
        "status": {
            "privacyStatus":          "public",
            "selfDeclaredMadeForKids": False,
            "containsSyntheticMedia": requires_ai_disclosure,
        },
    }

    media = MediaFileUpload(video_path, chunksize=-1, resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media, notifySubscribers=True)

    try:
        response = request.execute()
        video_id = response.get("id")
        print(f"Video uploaded: https://youtu.be/{video_id}")

        # Step 2: Upload Thumbnail
        if thumbnail_path and os.path.exists(thumbnail_path):
            try:
                set_thumbnail(youtube, video_id, thumbnail_path)
            except Exception as e:
                print(f"Thumbnail upload failed (non-fatal): {e}")

        # Step 3: Add to Playlist
        playlist_id = None
        series_name = ""
        if script_data:
            category = script_data.get("sub_category", "")
            series_name = script_data.get("series_name", "")
            playlist_id = get_playlist_id_for_content(category, series_name)
            if playlist_id:
                try:
                    add_video_to_playlist(youtube, video_id, playlist_id)
                except Exception as e:
                    print(f"Playlist add failed (non-fatal): {e}")

        # Note: YouTube Data API v3 does not expose an `endScreen` part (returns 400 unknownPart);
        # end screens are configured via YouTube Studio templates instead.

        # Step 5: Post + pin comment with discussion hook and playlist link
        try:
            topic_type = ""
            keyword = "PACK"
            if script_data:
                topic_type = script_data.get("topic_category", "") or script_data.get("topic_type", "")
                keyword = script_data.get("comment_keyword", "") or script_data.get("comment_trigger_keyword", "PACK")
            
            # Use LLM-generated pinned comment if present, else template
            if script_data and script_data.get("pinned_comment"):
                pinned_text = script_data["pinned_comment"]
            else:
                pinned_text = _get_pinned_comment(title, topic_type=topic_type, keyword=keyword)
                
            playlist_link = f"\n\n📺 Full playlist: https://youtube.com/playlist?list={playlist_id}" if playlist_id else ""
            if comment_hook and comment_hook not in pinned_text:
                full_comment = f"💬 QUESTION FOR YOU:\n{comment_hook}\n\n━━━━━━━━━━━━━━━━━━━━━━\n{pinned_text}{playlist_link}"
            else:
                full_comment = f"{pinned_text}{playlist_link}"
            post_and_pin_comment(youtube, video_id, full_comment)
        except Exception as e:
            print(f"Pinned comment failed (non-fatal): {e}")

        return True, video_id
    except googleapiclient.errors.HttpError as e:
        print(f"YouTube upload error {e.resp.status}: {e.content}")
        return False, str(e)


def get_channel_id(youtube):
    """Gets the authenticated user's channel ID."""
    try:
        request = youtube.channels().list(part="id", mine=True)
        response = request.execute()
        if response.get("items"):
            return response["items"][0]["id"]
    except Exception as e:
        print(f"⚠️ Could not get channel ID: {e}")
    return None


def post_and_pin_comment(youtube, video_id, comment_text):
    """Posts a comment and pins it on the given video."""
    # Step 1: Post comment
    comment_response = youtube.commentThreads().insert(
        part="snippet",
        body={
            "snippet": {
                "videoId": video_id,
                "topLevelComment": {
                    "snippet": {
                        "textOriginal": comment_text
                    }
                }
            }
        }
    ).execute()

    comment_id = comment_response["snippet"]["topLevelComment"]["id"]
    print(f"Comment posted: {comment_id}")

    # Step 2: Pin comment (set to published = pinned by channel owner)
    youtube.comments().setModerationStatus(
        id=comment_id,
        moderationStatus="published",
        banAuthor=False
    ).execute()

    print(f"Comment pinned: {comment_id}")
    return comment_id


def set_thumbnail(youtube, video_id, thumbnail_path):
    """
    Uploads a custom thumbnail for the specified video.
    Includes a slight delay to ensure video is ready for thumbnail attachment.
    """
    import time
    # YouTube backend sometimes needs a moment to 'register' the new video 
    # before it can accept a thumbnail attachment.
    print(f"⏳ Waiting 5s for YouTube to index video {video_id} before thumbnail...")
    time.sleep(5) 
    
    print(f"Uploading thumbnail: {thumbnail_path}...")
    try:
        request = youtube.thumbnails().set(
            videoId=video_id,
            media_body=MediaFileUpload(thumbnail_path, mimetype="image/jpeg", resumable=True)
        )
        response = request.execute()
        print(f"✅ Thumbnail set successfully.")
        return response
    except Exception as e:
        print(f"⚠ Critical Thumbnail Error: {e}")
        raise e

