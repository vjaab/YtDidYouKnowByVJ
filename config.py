"""
config.py — Central Configuration & Feature Flags

Configuration Architecture:
```mermaid
graph TB
    subgraph "API Keys"
        K1[GEMINI_API_KEY]
        K2[ELEVENLABS_API_KEY]
        K3[HF_TOKEN]
        K4[YOUTUBE_DATA_API_KEY]
        K5[REDDIT_CLIENT_ID/SECRET]
        K6[INSTAGRAM/THREADS API]
    end
    
    subgraph "Feature Flags"
        F1[ENABLE_TRENDING_ENGINE]
        F2[ENABLE_LONGFORM]
        F3[ENABLE_KINETIC_CAPTIONS]
        F4[ENABLE_AUDIO_DUCKING]
        F5[ENABLE_PERIODIC_CUTS]
        F6[ENABLE_EVIDENCE_SCREENSHOTS]
        F7[ENABLE_SCREENSHOT_VALIDATION]
        F8[ENABLE_HORMOZI_STYLING]
    end
    
    subgraph "Retention Engine"
        R1[VISUAL_CUT_TARGET_SECONDS=2.0]
        R2[ENABLE_CINEMATIC_TRANSITIONS]
        R3[ENABLE_STRATEGIC_SFX]
        R4[ENABLE_DYNAMIC_BGM_CURVE]
        R5[ENABLE_LAYOUT_VARIATION]
        R6[FORCE_LAYOUT_TYPE]
        R7[TRENDING_NICHE_BIAS=0.15]
    end
    
    subgraph "Source Rotation"
        S1[TRENDING_SOURCES\nPriority Ordered List]
        S2[SOURCE_ROTATION_ENABLED]
        S3[SOURCE_ROTATION_WINDOW=10]
        S4[MIN_ARTICLES_PER_SOURCE=1]
    end
    
    subgraph "Local AI Models"
        L1[EMBEDDING_MODEL\nall-MiniLM-L6-v2]
        L2[ZERO_SHOT_MODEL\nbart-large-mnli]
        L3[EMBEDDING_SIMILARITY_THRESHOLD=0.75]
        L4[ZERO_SHOT_THRESHOLD=0.5]
    end
    
    subgraph "Schedule & Paths"
        P1[UPLOAD_SCHEDULE\nPer-Day IST Times]
        P2[MAX_RETRY_ATTEMPTS=10]
        P3[SIMILARITY_THRESHOLD=75]
        P4[CATEGORY_COOLDOWN_DAYS=3]
        P5[TARGET_AUDIO_DURATION=15-35s]
        P6[TRACKER_FILE=news_log.json]
    end
    
    K1 --> F1
    K2 --> F1
    K3 --> F1
    K4 --> F1
    K5 --> F1
    K6 --> F1
    
    F1 --> S1
    S1 --> S2
    S2 --> S3
    S3 --> S4
    
    F3 --> R1
    R1 --> R2
    R2 --> R3
    R3 --> R4
    R4 --> R5
    R5 --> R6
    R6 --> R7
    
    L1 --> L2
    L2 --> L3
    L3 --> L4
```
"""
import os
from dotenv import load_dotenv

load_dotenv()

# API Keys
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
NEWS_API_KEY = os.getenv("NEWS_API_KEY", "")
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "")
# Tamil Shorts voice clone settings (from vjaab/YtSimpleTips)
SHORTS_LANGUAGE = os.getenv("SHORTS_LANGUAGE", "ta").strip().lower()
TAMIL_ELEVENLABS_VOICE_ID = os.getenv("TAMIL_ELEVENLABS_VOICE_ID", "8Oo4d9mNNwVwK369qOwl")
TAMIL_ELEVENLABS_MODEL_ID = os.getenv("TAMIL_ELEVENLABS_MODEL_ID", "eleven_multilingual_v2")
TAMIL_ELEVENLABS_PRESERVE_ORIGINAL_VOICE = os.getenv("TAMIL_ELEVENLABS_PRESERVE_ORIGINAL_VOICE", "true").lower() in ("true", "1", "yes")
TAMIL_VOICE_REF_WAV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "vj_tamil.wav")
HF_TOKEN = os.getenv("HF_TOKEN", "")
CF_ACCOUNT_ID = os.getenv("CF_ACCOUNT_ID", "")
CF_API_TOKEN = os.getenv("CF_API_TOKEN", "")
YOUTUBE_CLIENT_SECRET_FILE = os.getenv("YOUTUBE_CLIENT_SECRET_FILE", "client_secret.json")
VEO_MODEL_ID = "veo-3.1-generate-preview"

# Model Priority Routing for Content Generation
# Priority 1: nvidia/nemotron-3-ultra-550b-a55b:free (Main content generation / reasoning)
# Priority 2: poolside/laguna-s-2.1:free (Coding + technical topics)
# Priority 3: nvidia/nemotron-3.5-lightning:free (Fast high-volume fallback)
# Priority 4: inclusionai/ling-3.0-flash-fin:free (Finance/business topics)
# Priority 5: Existing Gemini (Google Search / current-topic discovery + generation fallback)
MODEL_PRIORITIES = {
    "main_reasoning": "nvidia/nemotron-3-ultra-550b-a55b:free",
    "coding_technical": "poolside/laguna-s-2.1:free",
    "fast_fallback": "nvidia/nemotron-3.5-lightning:free",
    "finance_business": "inclusionai/ling-3.0-flash-fin:free",
    "gemini_search_discovery": "gemini-3.8-flash",
}

# YouTube Analytics API (for performance feedback loop)
YOUTUBE_ANALYTICS_API_KEY = os.getenv("YOUTUBE_ANALYTICS_API_KEY", "")
YOUTUBE_CHANNEL_ID = os.getenv("YOUTUBE_CHANNEL_ID", "")

# X.com (Twitter) API Credentials
X_API_KEY = os.getenv("X_API_KEY", "")
X_API_SECRET = os.getenv("X_API_SECRET", "")
X_ACCESS_TOKEN = os.getenv("X_ACCESS_TOKEN", "")
X_ACCESS_TOKEN_SECRET = os.getenv("X_ACCESS_TOKEN_SECRET", "")
X_BEARER_TOKEN = os.getenv("X_BEARER_TOKEN", "")

# Instagram Graph API Credentials (Official Reels Publishing)
INSTAGRAM_APP_ID = os.getenv("INSTAGRAM_APP_ID", "")
INSTAGRAM_APP_SECRET = os.getenv("INSTAGRAM_APP_SECRET", "")
INSTAGRAM_ACCESS_TOKEN = os.getenv("INSTAGRAM_ACCESS_TOKEN", "")
INSTAGRAM_BUSINESS_ACCOUNT_ID = os.getenv("INSTAGRAM_BUSINESS_ACCOUNT_ID", "")

# Threads API Credentials (Official Threads Publishing)
THREADS_APP_ID = os.getenv("THREADS_APP_ID", "")
THREADS_APP_SECRET = os.getenv("THREADS_APP_SECRET", "")

# Trending Engine API Keys (Phase 1)
YOUTUBE_DATA_API_KEY = os.getenv("YOUTUBE_DATA_API_KEY", "")
REDDIT_CLIENT_ID = os.getenv("REDDIT_CLIENT_ID", "")
REDDIT_CLIENT_SECRET = os.getenv("REDDIT_CLIENT_SECRET", "")

# Free Music APIs
PIXABAY_API_KEY = os.getenv("PIXABAY_API_KEY", "")  # For video API (audio extraction)
JAMENDO_CLIENT_ID = os.getenv("JAMENDO_CLIENT_ID", "a2e02f14")  # Free at https://developer.jamendo.com


# Directory Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
LOGS_DIR = os.path.join(BASE_DIR, "logs")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
FONTS_DIR = os.path.join(ASSETS_DIR, "fonts")
MUSIC_DIR = os.path.join(ASSETS_DIR, "music")
SFX_DIR = os.path.join(ASSETS_DIR, "sfx")
TRACKER_FILE = os.path.join(BASE_DIR, "news_log.json")

# Create required directories
for d in [OUTPUT_DIR, LOGS_DIR, FONTS_DIR, MUSIC_DIR, SFX_DIR]:
    os.makedirs(d, exist_ok=True)

# Application Settings
TIMEZONE = "Asia/Kolkata"

# Day-specific upload schedule (IST) - 3 Reels per day
UPLOAD_SCHEDULE = {
    "Mon": ["09:00", "14:00", "19:30"],  # Monday: 9:00 AM, 2:00 PM, 7:30 PM
    "Tue": ["08:00", "14:00", "20:00"],  # Tuesday: 8:00 AM, 2:00 PM, 8:00 PM
    "Wed": ["08:00", "14:00", "20:00"],  # Wednesday: 8:00 AM, 2:00 PM, 8:00 PM
    "Thu": ["10:00", "14:00", "20:00"],  # Thursday: 10:00 AM, 2:00 PM, 8:00 PM
    "Fri": ["09:00", "14:00", "20:00"],  # Friday: 9:00 AM, 2:00 PM, 8:00 PM
    "Sat": ["11:00", "14:00", "20:00"],  # Saturday: 11:00 AM, 2:00 PM, 8:00 PM
    "Sun": ["11:00", "14:00", "19:30"],  # Sunday: 11:00 AM, 2:00 PM, 7:30 PM
}

# Legacy: Keep for backward compatibility (uses Mon schedule as default)
UPLOAD_TIMES = UPLOAD_SCHEDULE["Mon"]
MAX_RETRY_ATTEMPTS = 10
SIMILARITY_THRESHOLD = 75
CATEGORY_COOLDOWN_DAYS = 3
BGM_VOLUME = 0.10  # Optimal phone speaker mix: punchy beat without overpowering voice
ENABLE_HIGH_RETENTION_BGM = True  # Enforce Tier-1 high attention-catching BGMs for Shorts
BGM_ROTATION_COOLDOWN = 6         # Prevent repeating the same BGM across consecutive pipeline runs
BGM_MIN_ATTENTION_SCORE = 85      # Minimum retention score (0-100) required for shorts BGM
TARGET_AUDIO_DURATION = (15, 35) # Shorter Shorts = higher completion rates = more algorithmic push

# Global Feature Flags
ENABLE_LONGFORM = False
ENABLE_TRENDING_ENGINE = True    # Phase 1: Multi-source generic tech aggregation
GENERIC_TECH_MODE = os.getenv("GENERIC_TECH_MODE", "1") == "1"
TRENDING_SOURCES = [
    "tech_news",
    "google_trends",
    "hackernews",
    "youtube",
    "youtube_outliers",
    "reddit",
    "github",
    "medium",
    "huggingface_hub",
]

# Topic source rotation across broad tech channels (or 'all' when GENERIC_TECH_MODE is enabled)
SOURCE_SEQUENCE = [
    "tech_news",
    "google_trends",
    "hackernews",
    "reddit",
    "youtube",
    "github",
    "medium",
    "huggingface_hub",
]
SOURCE_TRACKER_FILE = os.path.join(os.path.dirname(__file__), "source_tracker.json")

# Source rotation config - ensures each source gets periodic representation
SOURCE_ROTATION_ENABLED = True
SOURCE_ROTATION_WINDOW = 10  # Number of videos before all sources should have appeared at least once
MIN_ARTICLES_PER_SOURCE = 1  # Minimum articles to take from each source when available

# Engagement & Retention Pillars (Production Spec 2026)
ENABLE_KINETIC_CAPTIONS = True
ENABLE_AUDIO_DUCKING = True
ENABLE_PERIODIC_CUTS = True
ENABLE_EVIDENCE_SCREENSHOTS = True
ENABLE_SCREENSHOT_VALIDATION = True
ENABLE_HORMOZI_STYLING = True
DISABLE_ENTITY_TAGS = True  # Entity fetching & tags completely disabled across pipeline

# Retention Engine Settings (Phase 3 & 4)
VISUAL_CUT_TARGET_SECONDS = 2.0   # Target visual change frequency (was ~4s, now 2s)
ENABLE_CINEMATIC_TRANSITIONS = True  # Whip pan, zoom punch, flash cut, glitch
ENABLE_STRATEGIC_SFX = True       # Whoosh/bass at pattern interrupts
ENABLE_DYNAMIC_BGM_CURVE = True   # BGM energy follows Hook→Body→Payoff→CTA
ENABLE_LAYOUT_VARIATION = True    # Enable deterministic layout variety per video
FORCE_LAYOUT_TYPE = ""            # Force specific layout: "split_screen", "hero_center", "asymmetric", etc.
TRENDING_NICHE_BIAS = 0.15         # 0=prefer broad topics, 1=prefer niche topics
SHORTS_RENDER_ENGINE = os.getenv("SHORTS_RENDER_ENGINE", "hybrid")  # hybrid (Hyperframes + Remotion) | moneyprinter | moviepy
SHORTS_AVATAR_VISIBLE_SEC = float(os.getenv("SHORTS_AVATAR_VISIBLE_SEC", "5.0"))  # Avatar is on screen for only this many seconds per Short

# Agnes Video Generator (lcy362/agnes-video-generator / Agnes AI API — 4-12s 720p clips, zero GPU)
ENABLE_AGNES_VIDEO_GEN = os.getenv("ENABLE_AGNES_VIDEO_GEN", "1") == "1"
AGNES_API_KEY = os.getenv("AGNES_API_KEY", "")
AGNES_API_BASE_URL = os.getenv("AGNES_API_BASE_URL", "https://apihub.agnes-ai.com/v1")
AGNES_VIDEO_MODEL = os.getenv("AGNES_VIDEO_MODEL", "agnes-video-2.5")
AGNES_LOCAL_URL = os.getenv("AGNES_LOCAL_URL", "")

# MoneyPrinterTurbo (harry0703/MoneyPrinterTurbo — vertical 9:16 stock video & CPU render)
ENABLE_MONEYPRINTER_TURBO = os.getenv("ENABLE_MONEYPRINTER_TURBO", "1") == "1"
MONEYPRINTER_API_URL = os.getenv("MONEYPRINTER_API_URL", "")

# Cloudflare Workers AI
CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN", "")
CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID", "")
CF_ACCOUNT_ID = CLOUDFLARE_ACCOUNT_ID
CF_API_TOKEN = CLOUDFLARE_API_TOKEN

# HuggingFace
HF_TOKEN = os.getenv("HF_TOKEN", "")

# Local AI Models (for embedding dedup & zero-shot classification)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # ~80MB, CPU-only
ZERO_SHOT_MODEL = "facebook/bart-large-mnli"  # For category classification
EMBEDDING_SIMILARITY_THRESHOLD = 0.75  # Cosine similarity threshold for deduplication
ZERO_SHOT_THRESHOLD = 0.5  # Confidence threshold for zero-shot classification

# Fallback availability flags
HAS_HF_FALLBACK = bool(HF_TOKEN)
HAS_CF_FALLBACK = bool(CF_ACCOUNT_ID and CF_API_TOKEN)
HAS_PEXELS = bool(os.getenv("PEXELS_API_KEY", ""))

# Check if local transformers models are available
try:
    import sentence_transformers
    HAS_EMBEDDING_MODEL = True
except ImportError:
    HAS_EMBEDDING_MODEL = False

try:
    from transformers import pipeline
    HAS_ZERO_SHOT_MODEL = True
except ImportError:
    HAS_ZERO_SHOT_MODEL = False

def log_fallback_status():
    """Log which fallback generators are available."""
    import logging
    logger = logging.getLogger(__name__)
    logger.info(f"Fallback generators: HF={HAS_HF_FALLBACK}, CF={HAS_CF_FALLBACK}, Pexels={HAS_PEXELS}, Pollinations=True")

# Text Generation Models (LLMs)
CLOUDFLARE_TEXT_MODELS = [
    # Latest flagship models
    "@cf/meta/llama-3.3-70b-instruct",
    "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
    "@cf/meta/llama-3.1-70b-instruct",
    "@cf/meta/llama-3.1-8b-instruct",
    "@cf/meta/llama-3.1-8b-instruct-fp8",
    "@cf/meta/llama-3.1-8b-instruct-fast",
    "@cf/meta/llama-3.2-1b-instruct",
    "@cf/meta/llama-3.2-3b-instruct",
    "@cf/meta/llama-3.2-11b-vision-instruct",
    "@cf/meta/llama-4-scout-17b-16e-instruct",
    "@cf/meta/llama-guard-3-8b",
    
    # Qwen models
    "@cf/qwen/qwen2.5-72b-instruct",
    "@cf/qwen/qwen2.5-coder-32b-instruct",
    "@cf/qwen/qwq-32b",
    "@cf/qwen/qwen3-30b-a3b-fp8",
    
    # Mistral models
    "@cf/mistral/mistral-small-3.1-24b-instruct",
    
    # Google Gemma
    "@cf/google/gemma-4-26b-a4b-it",
    
    # Z.ai GLM
    "@cf/zai-org/glm-4.7-flash",
    "@cf/zai-org/glm-5.2",
    
    # Moonshot Kimi
    "@cf/moonshotai/kimi-k2.5",
    "@cf/moonshotai/kimi-k2.6",
    "@cf/moonshotai/kimi-k2.7-code",
    
    # NVIDIA Nemotron
    "@cf/nvidia/nemotron-3-120b-a12b",
    
    # DeepSeek
    "@cf/deepseek-ai/deepseek-r1-distill-qwen-32b",
    
    # OpenAI
    "@cf/openai/gpt-oss-120b",
    "@cf/openai/gpt-oss-20b",
    
    # Others
    "@cf/baai/bge-reranker-base",
    "@cf/ibm-granite/granite-4.0-h-micro",
    "@cf/aisingapore/gemma-sea-lion-v4-27b-it",
    "@cf/nousresearch/hermes-2-pro-mistral-7b",
    "@cf/defog/sqlcoder-7b-2",
    "@cf/microsoft/phi-2",
    "@cf/meta/bart-large-cnn",
    "@cf/meta/m2m100-1.2b",
]

# Text-to-Image Models
CLOUDFLARE_TEXT_TO_IMAGE_MODELS = [
    "@cf/blackforestlabs/flux-2-dev",
    "@cf/blackforestlabs/flux-2-klein-4b",
    "@cf/blackforestlabs/flux-2-klein-9b",
    "@cf/blackforestlabs/flux-1-schnell",
    "@cf/runwayml/stable-diffusion-v1-5-img2img",
    "@cf/runwayml/stable-diffusion-v1-5-inpainting",
    "@cf/stabilityai/stable-diffusion-xl-base-1.0",
    "@cf/bytedance/stable-diffusion-xl-lightning",
    "@cf/lykon/dreamshaper-8-lcm",
    "@cf/leonardo/lucid-origin",
    "@cf/leonardo/phoenix-1.0",
]

# Text-to-Video Models (if available)
CLOUDFLARE_TEXT_TO_VIDEO_MODELS = [
    # Note: Cloudflare Workers AI currently doesn't have native text-to-video models
]

# Image-to-Text / Vision Models
CLOUDFLARE_IMAGE_TO_TEXT_MODELS = [
    "@cf/meta/llama-3.2-11b-vision-instruct",
    "@cf/llava-hf/llava-1.5-7b-hf",
    "@cf/unum/uform-gen2-qwen-500m",
]

# Text-to-Speech Models
CLOUDFLARE_TEXT_TO_SPEECH_MODELS = [
    "@cf/deepgram/aura-1",
    "@cf/deepgram/aura-2-en",
    "@cf/deepgram/aura-2-es",
    "@cf/myshell/melotts",
]

# Automatic Speech Recognition (Speech-to-Text)
CLOUDFLARE_SPEECH_TO_TEXT_MODELS = [
    "@cf/openai/whisper",
    "@cf/openai/whisper-large-v3-turbo",
    "@cf/openai/whisper-tiny-en",
    "@cf/deepgram/nova-3",
    "@cf/deepgram/flux",
]

# Embedding Models
CLOUDFLARE_EMBEDDING_MODELS = [
    "@cf/baai/bge-large-en-v1.5",
    "@cf/baai/bge-base-en-v1.5",
    "@cf/baai/bge-small-en-v1.5",
    "@cf/baai/bge-m3",
    "@cf/google/embeddinggemma-300m",
    "@cf/qwen/qwen3-embedding-0.6b",
    "@cf/pfnet/plamo-embedding-1b",
]

# Translation Models
CLOUDFLARE_TRANSLATION_MODELS = [
    "@cf/ai4bharat/indictrans2-en-indic-1b",
    "@cf/meta/m2m100-1.2b",
]

# Classification / Other Models
CLOUDFLARE_CLASSIFICATION_MODELS = [
    "@cf/huggingface/distilbert-sst-2-int8",
    "@cf/meta/detr-resnet-50",
    "@cf/microsoft/resnet-50",
]

# Voice Activity Detection
CLOUDFLARE_VAD_MODELS = [
    "@cf/pipecat/smart-turn-v2",
]

# Legacy/Deprecated models (kept for compatibility)
CLOUDFLARE_LEGACY_MODELS = [
    "@cf/meta/llama-2-7b-chat-fp16",
    "@cf/meta/llama-2-7b-chat-int8",
    "@cf/meta/llama-2-7b-chat-hf-lora",
    "@cf/meta/llama-3-8b-instruct",
    "@cf/meta/llama-3-8b-instruct-awq",
    "@cf/meta/meta-llama-3-8b-instruct",
    "@cf/meta/llama-3.1-8b-instruct-awq",
    "@cf/mistral/mistral-7b-instruct-v0.2-lora",
]

# Default model list for fallback (prioritized by capability)
CLOUDFLARE_MODELS = [
    # Top tier - best for reasoning/complex tasks
    "@cf/meta/llama-3.3-70b-instruct",
    "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
    "@cf/zai-org/glm-4.7-flash",
    "@cf/openai/gpt-oss-120b",
    "@cf/nvidia/nemotron-3-120b-a12b",
    "@cf/meta/llama-4-scout-17b-16e-instruct",
    "@cf/qwen/qwq-32b",
    "@cf/deepseek-ai/deepseek-r1-distill-qwen-32b",
    
    # High quality - good balance
    "@cf/meta/llama-3.1-70b-instruct",
    "@cf/qwen/qwen2.5-72b-instruct",
    "@cf/qwen/qwen3-30b-a3b-fp8",
    "@cf/qwen/qwen2.5-coder-32b-instruct",
    "@cf/mistral/mistral-small-3.1-24b-instruct",
    "@cf/google/gemma-4-26b-a4b-it",
    "@cf/moonshotai/kimi-k2.7-code",
    "@cf/moonshotai/kimi-k2.6",
    
    # Fast/Efficient
    "@cf/meta/llama-3.1-8b-instruct",
    "@cf/meta/llama-3.1-8b-instruct-fp8",
    "@cf/meta/llama-3.1-8b-instruct-fast",
    "@cf/meta/llama-3.2-3b-instruct",
    "@cf/zai-org/glm-5.2",
    
    # Lightweight
    "@cf/meta/llama-3.2-1b-instruct",
    "@cf/openai/gpt-oss-20b",
    "@cf/ibm-granite/granite-4.0-h-micro",
]

# All models combined for reference
CLOUDFLARE_ALL_MODELS = (
    CLOUDFLARE_TEXT_MODELS + 
    CLOUDFLARE_TEXT_TO_IMAGE_MODELS + 
    CLOUDFLARE_TEXT_TO_VIDEO_MODELS + 
    CLOUDFLARE_IMAGE_TO_TEXT_MODELS + 
    CLOUDFLARE_TEXT_TO_SPEECH_MODELS + 
    CLOUDFLARE_SPEECH_TO_TEXT_MODELS + 
    CLOUDFLARE_EMBEDDING_MODELS + 
    CLOUDFLARE_TRANSLATION_MODELS + 
    CLOUDFLARE_CLASSIFICATION_MODELS + 
    CLOUDFLARE_VAD_MODELS
)

# Model Configurations (to easily switch/override via env variables or custom values)
# 1. General & High-Performance Workhorses (Gemini 3 Family)
GEMINI_PRO_MODEL = os.getenv("GEMINI_PRO_MODEL", "gemini-3.1-pro-preview")
GEMINI_FLASH_MODEL = os.getenv("GEMINI_FLASH_MODEL", "gemini-3.8-flash")
GEMINI_FLASH_LITE_MODEL = os.getenv("GEMINI_FLASH_LITE_MODEL", "gemini-3.5-flash-lite")

# 2. Audio & Live Real-Time Models
GEMINI_LIVE_MODEL = os.getenv("GEMINI_LIVE_MODEL", "gemini-3.8-live")
GEMINI_LIVE_EXTENDED_THINKING_MODEL = os.getenv("GEMINI_LIVE_EXTENDED_THINKING_MODEL", "gemini-3.8-live-extended-thinking")
GEMINI_TRANSCRIBE_MODEL = os.getenv("GEMINI_TRANSCRIBE_MODEL", "gemini-3.5-transcribe")
GEMINI_TTS_MODEL = os.getenv("GEMINI_TTS_MODEL", "gemini-3.1-flash-tts-preview")

# 3. Stable Legacy Models (Maintained Support)
GEMINI_LEGACY_PRO_MODEL = "gemini-2.5-pro"
GEMINI_LEGACY_FLASH_MODEL = "gemini-2.5-flash"
GEMINI_LEGACY_FLASH_LITE_MODEL = "gemini-2.5-flash-lite"

# Full Active Gemini Candidates (Priority Order, Deprecated 2.0 and 1.5 excluded)
GEMINI_ACTIVE_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-pro-preview",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.5-flash-lite",
]

# API Call Spacing Delay to prevent rate-limiting on Free Tier keys
GEMINI_RPM_SLEEP = float(os.getenv("GEMINI_RPM_SLEEP", "2.0"))
