"""
trending_engine.py — Unified Trending Signal Aggregator (Phase 1)

Fetches real-time engagement signals from platforms where AI content goes viral:
1. Medium RSS Tag Feeds
2. GitHub Trending Repos (No API key needed)
3. Hugging Face Hub Models/Datasets

Returns a unified list of trending topics with virality scores.

Source Priority & Rotation:
```mermaid
flowchart LR
    subgraph "Priority Order (TRENDING_SOURCES)"
        P1[1. Medium RSS<br/>Tag Feeds]
        P2[2. GitHub Trending<br/>Repos & Topics]
        P3[3. HF Hub<br/>Models/Datasets]
    end
    
    P1 --> P2 --> P3
```

Rotation Logic:
```mermaid
stateDiagram-v2
    [*] --> FetchAll: fetch_all_trending_signals()
    FetchAll --> LoadState[Load Rotation State\nfrom JSON]
    LoadState --> ForEach[For Each Source\nin Priority Order]
    ForEach --> CalcBoost{In Recent\nWindow?}
    CalcBoost -->|No| Boost15[Apply 1.5x\nPriority Boost]
    CalcBoost -->|Yes| Boost10[Apply 1.0x\nBase Score]
    Boost15 --> Score[Score Articles\n* Boost]
    Boost10 --> Score
    Score --> SortAll[Sort All by\nBoosted Score]
    SortAll --> Record[Record Usage\nin State File]
    Record --> Return[Return Ranked\nArticles]
    Return --> [*]
```
"""

import os
import re
import json
import time
import requests
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from config import (
    GEMINI_API_KEY, YOUTUBE_DATA_API_KEY, REDDIT_CLIENT_ID,
    REDDIT_CLIENT_SECRET, TRENDING_NICHE_BIAS
)

# ─────────────────────────────────────────────────────────────────────────────
# CATEGORY → SIGNAL MAPPINGS
# Maps each WEEKLY_SCHEDULE category to source-specific keywords, subreddits, queries
# ─────────────────────────────────────────────────────────────────────────────
CATEGORY_SIGNALS = {
    "AI & Tech Tools": {
        "youtube_queries": [
            "AI tools free productivity 2026",
            "best free AI tools for students",
            "ChatGPT alternatives free",
            "AI productivity hacks",
            "local LLM tools Ollama LM Studio",
        ],
        "reddit_subs": ["LocalLLaMA", "MachineLearning", "OpenAI", "ClaudeAI", "ChatGPT", "AI_Agents"],
        "github_topics": ["llm", "ai-agent", "mcp", "rag", "llm-inference", "evals", "local-llm", "ollama"],
        "github_languages": ["python", "typescript", "rust"],
        "hn_keywords": ['llm', 'gpt', 'llama', 'claude', 'deepseek', 'agent', 'mcp', 'rag', 'ollama', 'vllm', 'inference', 'local'],
        "hf_tasks": ["text-generation", "conversational", "text2text-generation", "summarization"],
        "arxiv_cats": ["cs.AI", "cs.CL", "cs.LG"],
        "google_trends_whitelist": {'ai', 'tool', 'chatgpt', 'llm', 'ollama', 'local', 'free', 'productivity'},
        "youtube_outlier_keywords": ["new AI tool", "free AI", "local LLM", "AI productivity"],
    },
    "Tech Gadgets & Inventions": {
        "youtube_queries": [
            "new tech gadgets 2026",
            "smart glasses AR VR review",
            "wearable tech review",
            "smart home devices 2026",
            "cool gadgets you didn't know existed",
        ],
        "reddit_subs": ["gadgets", "hardware", "technology", "smartHome", "wearables", "VR"],
        "github_topics": ["iot", "home-assistant", "esp32", "raspberry-pi", "arduino", "embedded", "robotics"],
        "github_languages": ["cpp", "rust", "python", "c"],
        "hn_keywords": ['gadget', 'hardware', 'wearable', 'ar', 'vr', 'smart-glasses', 'iot', 'raspberry-pi', 'esp32', 'robotics'],
        "hf_tasks": ["computer-vision", "audio-classification", "object-detection"],
        "arxiv_cats": ["cs.HC", "cs.RO", "cs.CV", "eess.SP"],
        "google_trends_whitelist": {'gadget', 'smart', 'glasses', 'wearable', 'ar', 'vr', 'home', 'robot'},
        "youtube_outlier_keywords": ["new gadget", "smart glasses", "wearable", "robot", "smart home"],
    },
    "Finance & Tech Economy": {
        "youtube_queries": [
            "AI finance tools budgeting",
            "fintech apps save money",
            "crypto trading AI bot",
            "stock analysis AI tools",
            "personal finance automation",
        ],
        "reddit_subs": ["personalfinance", "financialindependence", "CryptoCurrency", "stocks", "fintech", "algotrading"],
        "github_topics": ["fintech", "trading-bot", "quantitative-finance", "portfolio-optimization", "crypto-trading"],
        "github_languages": ["python", "rust", "typescript"],
        "hn_keywords": ['fintech', 'crypto', 'trading', 'finance', 'portfolio', 'quantitative', 'yield', 'defi'],
        "hf_tasks": ["tabular-classification", "time-series-forecasting"],
        "arxiv_cats": ["q-fin", "econ.GN", "cs.CY"],
        "google_trends_whitelist": {'finance', 'crypto', 'trading', 'stock', 'money', 'invest', 'fintech', 'budget'},
        "youtube_outlier_keywords": ["finance AI", "crypto bot", "trading AI", "budget app", "fintech"],
    },
    "Facts & Trivia": {
        "youtube_queries": [
            "tech facts you didn't know",
            "computer history trivia",
            "AI facts mind blown",
            "tech myths debunked",
            "weird tech history",
        ],
        "reddit_subs": ["todayilearned", "technology", "computerscience", "programminghorror", "retrobattlestations"],
        "github_topics": ["awesome", "computer-history", "tech-trivia", "fun-facts"],
        "github_languages": [None],
        "hn_keywords": ['history', 'trivia', 'fact', 'origin', 'first', 'invented', 'moth', 'grace-hopper', 'backrub'],
        "hf_tasks": [],
        "arxiv_cats": ["cs.HC", "physics.hist-ph"],
        "google_trends_whitelist": {'fact', 'trivia', 'history', 'myth', 'did-you-know', 'origin', 'invented'},
        "youtube_outlier_keywords": ["tech fact", "history", "trivia", "myth busted", "did you know"],
    },
    "Coding & Development Hacks": {
        "youtube_queries": [
            "coding productivity tips 2026",
            "VS Code extensions must have",
            "Python tricks you didn't know",
            "GitHub Copilot tips",
            "developer workflow automation",
        ],
        "reddit_subs": ["programming", "learnprogramming", "cscareerquestions", "webdev", "rust", "python", "golang"],
        "github_topics": ["developer-tools", "productivity", "vscode-extension", "cli", "automation", "code-generation", "refactoring"],
        "github_languages": ["python", "typescript", "rust", "go", "javascript"],
        "hn_keywords": ['coding', 'programming', 'developer', 'vscode', 'github', 'copilot', 'refactor', 'debug', 'cli', 'terminal'],
        "hf_tasks": ["code-generation", "fill-mask"],
        "arxiv_cats": ["cs.SE", "cs.PL", "cs.MS"],
        "google_trends_whitelist": {'code', 'coding', 'programming', 'developer', 'vscode', 'github', 'python', 'rust', 'trick', 'hack'},
        "youtube_outlier_keywords": ["coding hack", "developer tip", "VS Code", "GitHub Copilot", "Python trick"],
    },
    "Quiz & Trivia": {
        "youtube_queries": [
            "tech quiz questions",
            "programming trivia challenge",
            "computer science quiz",
            "AI history quiz",
            "guess the tech company",
        ],
        "reddit_subs": ["trivia", "quiz", "computerscience", "programminghorror", "todayilearned"],
        "github_topics": ["quiz", "trivia", "interview-prep", "coding-challenges"],
        "github_languages": [None],
        "hn_keywords": ['quiz', 'trivia', 'interview', 'question', 'challenge', 'puzzle'],
        "hf_tasks": [],
        "arxiv_cats": [],
        "google_trends_whitelist": {'quiz', 'trivia', 'question', 'challenge', 'test', 'guess'},
        "youtube_outlier_keywords": ["tech quiz", "trivia", "interview question", "can you guess"],
    },
    "Interview Questions": {
        "youtube_queries": [
            "software engineering interview questions 2026",
            "system design interview",
            "Java interview questions",
            "Python interview questions",
            "Kubernetes Docker interview",
        ],
        "reddit_subs": ["cscareerquestions", "programming", "leetcode", "systemdesign", "java", "python", "kubernetes"],
        "github_topics": ["interview-prep", "system-design", "leetcode", "cracking-the-coding-interview", "algorithms"],
        "github_languages": ["java", "python", "javascript", "go", "cpp"],
        "hn_keywords": ['interview', 'leetcode', 'system-design', 'algorithm', 'data-structure', 'coding-interview', 'spring-boot', 'kubernetes', 'docker'],
        "hf_tasks": [],
        "arxiv_cats": [],
        "google_trends_whitelist": {'interview', 'leetcode', 'system-design', 'algorithm', 'spring', 'kubernetes', 'docker', 'java', 'python'},
        "youtube_outlier_keywords": ["interview question", "system design", "LeetCode", "coding interview", "Spring Boot", "Kubernetes"],
    },
    "Programming Language Origins": {
        "youtube_queries": [
            "programming language history",
            "why was Python created",
            "history of JavaScript",
            "Rust language origin",
            "programming language design",
        ],
        "reddit_subs": ["programming", "computerscience", "rust", "python", "golang", "javascript", "java"],
        "github_topics": ["language-design", "compiler", "programming-language", "history"],
        "github_languages": ["rust", "go", "python", "javascript", "java", "cpp"],
        "hn_keywords": ['language', 'origin', 'history', 'design', 'creator', 'guido', 'brendan-eich', 'graydon-hoare'],
        "hf_tasks": [],
        "arxiv_cats": ["cs.PL"],
        "google_trends_whitelist": {'language', 'origin', 'history', 'python', 'javascript', 'rust', 'java', 'go', 'creator'},
        "youtube_outlier_keywords": ["language origin", "history of", "creator of", "why was", "designed"],
    },
    "Tech Company Founding Stories": {
        "youtube_queries": [
            "how Google started",
            "Apple founding story",
            "Microsoft early days",
            "startup founder story",
            "tech company history",
        ],
        "reddit_subs": ["technology", "startups", "entrepreneur", "business", "YCombinator"],
        "github_topics": ["startup", "business", "entrepreneurship", "founder"],
        "github_languages": [None],
        "hn_keywords": ['founder', 'startup', 'ycombinator', 'google', 'apple', 'microsoft', 'amazon', 'meta', 'nvidia', 'history'],
        "hf_tasks": [],
        "arxiv_cats": ["cs.CY", "econ.GN"],
        "google_trends_whitelist": {'founder', 'startup', 'google', 'apple', 'microsoft', 'amazon', 'nvidia', 'history', 'billion'},
        "youtube_outlier_keywords": ["founder story", "how started", "early days", "Y Combinator", "billion dollar"],
    },
    "Famous Bugs & Glitches": {
        "youtube_queries": [
            "famous software bugs",
            "worst programming mistakes",
            "Mars Climate Orbiter bug",
            "Ariane 5 explosion software",
            "biggest tech failures",
        ],
        "reddit_subs": ["programminghorror", "computerscience", "softwareengineering", "devops", "sysadmin"],
        "github_topics": ["bug", "postmortem", "incident", "failure", "debugging", "outage"],
        "github_languages": [None],
        "hn_keywords": ['bug', 'glitch', 'failure', 'outage', 'postmortem', 'incident', 'mars', 'ariane', 'therac', 'overflow'],
        "hf_tasks": [],
        "arxiv_cats": ["cs.SE", "cs.CR"],
        "google_trends_whitelist": {'bug', 'glitch', 'failure', 'outage', 'crash', 'error', 'mistake', 'disaster'},
        "youtube_outlier_keywords": ["famous bug", "software disaster", "worst bug", "Mars Orbiter", "Ariane 5"],
    },
    "Agentic AI Facts": {
        "youtube_queries": [
            "AI agents explained",
            "autonomous AI agents 2026",
            "AutoGen CrewAI LangGraph",
            "AI agent workflow",
            "multi-agent systems",
        ],
        "reddit_subs": ["AI_Agents", "MachineLearning", "LocalLLaMA", "OpenAI", "LangChain"],
        "github_topics": ["agent", "autogen", "crewai", "langgraph", "multi-agent", "agentic", "autogpt", "babyagi"],
        "github_languages": ["python", "typescript"],
        "hn_keywords": ['agent', 'autogen', 'crewai', 'langgraph', 'autogpt', 'babyagi', 'metaGPT', 'swarm', 'reflexion'],
        "hf_tasks": ["text-generation", "conversational"],
        "arxiv_cats": ["cs.AI", "cs.MA", "cs.LG"],
        "google_trends_whitelist": {'agent', 'autogen', 'crewai', 'langgraph', 'autonomous', 'multi-agent', 'reflexion'},
        "youtube_outlier_keywords": ["AI agent", "AutoGen", "CrewAI", "LangGraph", "autonomous agent", "multi-agent"],
    },
    "Python Libraries & Frameworks": {
        "youtube_queries": [
            "Python libraries you need to know 2026",
            "FastAPI tutorial Python",
            "Pandas vs Polars performance",
            "Python CLI tools Typer Rich",
            "Pydantic validation Python",
            "best Python packages 2026",
        ],
        "reddit_subs": ["Python", "learnpython", "PythonPackages", "django", "fastapi", "DataEngineering"],
        "github_topics": ["python", "fastapi", "django", "pandas", "polars", "pydantic", "typer", "rich", "sqlalchemy", "pytest"],
        "github_languages": ["python"],
        "hn_keywords": ['python', 'fastapi', 'django', 'pandas', 'polars', 'pydantic', 'typer', 'rich', 'sqlalchemy', 'pytest', 'pip', 'uv', 'poetry'],
        "hf_tasks": [],
        "arxiv_cats": ["cs.SE", "cs.PL"],
        "google_trends_whitelist": {'python', 'fastapi', 'django', 'pandas', 'polars', 'pydantic', 'typer', 'library', 'package', 'pip'},
        "youtube_outlier_keywords": ["Python library", "Python package", "FastAPI", "Polars", "Pydantic", "Typer"],
    },
    "AWS Cloud Services": {
        "youtube_queries": [
            "AWS Lambda tutorial 2026",
            "ECS Fargate vs Lambda",
            "DynamoDB single table design",
            "AWS CDK infrastructure as code",
            "EventBridge event driven architecture",
            "AWS cost optimization tips",
        ],
        "reddit_subs": ["aws", "devops", "cloudcomputing", "sysadmin", "serverless", "aws_certification"],
        "github_topics": ["aws", "lambda", "cdk", "terraform", "serverless", "dynamodb", "ecs", "cloudformation"],
        "github_languages": ["python", "typescript", "go", "yaml"],
        "hn_keywords": ['aws', 'lambda', 'dynamodb', 'ecs', 'fargate', 'cdk', 'terraform', 'serverless', 'cloudformation', 'eventbridge', 'step-functions'],
        "hf_tasks": [],
        "arxiv_cats": ["cs.DC", "cs.SE"],
        "google_trends_whitelist": {'aws', 'lambda', 'dynamodb', 'ecs', 'fargate', 'cdk', 'serverless', 'cloud', 'infrastructure'},
        "youtube_outlier_keywords": ["AWS Lambda", "DynamoDB", "CDK", "Fargate", "EventBridge", "AWS cost"],
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# 1. YOUTUBE TRENDING SHORTS ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
def fetch_youtube_trending_shorts(target_country="US", category="AI & Tech Tools"):
    """
    Uses YouTube Data API v3 to find recently uploaded Shorts
    with high view counts for the given category.
    """
    if not YOUTUBE_DATA_API_KEY:
        print("⚠️ YouTube Data API key missing. Skipping YouTube trending fetch.")
        return []

    signals = CATEGORY_SIGNALS.get(category, CATEGORY_SIGNALS["AI & Tech Tools"])
    search_queries = signals.get("youtube_queries", [])
    
    cat_display = category
    print(f"📺 Fetching trending Shorts from YouTube Data API for category='{cat_display}', region={target_country}...")
    
    all_results = []
    
    for query in search_queries:
        try:
            # Search for recent Shorts (< 60s) with high view counts
            published_after = (datetime.now(timezone.utc) - timedelta(hours=72)).strftime("%Y-%m-%dT%H:%M:%SZ")
            
            url = "https://www.googleapis.com/youtube/v3/search"
            params = {
                "part": "snippet",
                "q": query,
                "type": "video",
                "videoDuration": "short",  # < 4 minutes (Shorts)
                "order": "viewCount",
                "publishedAfter": published_after,
                "maxResults": 5,
                "key": YOUTUBE_DATA_API_KEY,
                "relevanceLanguage": "en",
                "regionCode": target_country
            }
            
            r = requests.get(url, params=params, timeout=15)
            if r.status_code != 200:
                print(f"  ⚠️ YouTube API Error ({r.status_code}): {r.text[:200]}")
                continue
                
            data = r.json()
            video_ids = [item["id"]["videoId"] for item in data.get("items", []) if "videoId" in item.get("id", {})]
            
            if not video_ids:
                continue
            
            # Get video statistics for engagement signals
            stats_url = "https://www.googleapis.com/youtube/v3/videos"
            stats_params = {
                "part": "statistics,snippet",
                "id": ",".join(video_ids),
                "key": YOUTUBE_DATA_API_KEY
            }
            
            stats_r = requests.get(stats_url, params=stats_params, timeout=15)
            if stats_r.status_code != 200:
                continue
                
            stats_data = stats_r.json()
            
            for item in stats_data.get("items", []):
                snippet = item.get("snippet", {})
                stats = item.get("statistics", {})
                
                views = int(stats.get("viewCount", 0))
                likes = int(stats.get("likeCount", 0))
                comments = int(stats.get("commentCount", 0))
                
                # Only include videos with meaningful engagement
                if views < 1000:
                    continue
                
                all_results.append({
                    "title": snippet.get("title", ""),
                    "description": snippet.get("description", "")[:300],
                    "source": {"name": f"YouTube ({snippet.get('channelTitle', 'Unknown')})"},
                    "url": f"https://youtube.com/shorts/{item['id']}",
                    "urlToImage": snippet.get("thumbnails", {}).get("high", {}).get("url", ""),
                    "publishedAt": snippet.get("publishedAt", ""),
                    "type": "youtube_trending",
                    "_engagement": {
                        "views": views,
                        "likes": likes,
                        "comments": comments,
                        "like_ratio": (likes / max(views, 1)) * 100
                    }
                })
            
            time.sleep(0.5)  # Rate limit courtesy
            
        except Exception as e:
            print(f"  ⚠️ YouTube search failed for '{query}': {e}")
    
    # Deduplicate by title similarity
    seen = set()
    unique = []
    for r in all_results:
        title_key = re.sub(r'[^a-z0-9]', '', r["title"].lower())[:40]
        if title_key not in seen:
            seen.add(title_key)
            unique.append(r)
    
    print(f"✅ YouTube Trending: Found {len(unique)} high-performing AI Shorts.")
    return unique


# ─────────────────────────────────────────────────────────────────────────────
# 2. REDDIT HOT POSTS
# ─────────────────────────────────────────────────────────────────────────────
def _get_reddit_token():
    """Get OAuth token for Reddit API."""
    if not REDDIT_CLIENT_ID or not REDDIT_CLIENT_SECRET:
        print("  ⚠️ Reddit OAuth credentials missing (REDDIT_CLIENT_ID / REDDIT_CLIENT_SECRET).")
        print("    → Reddit blocks unauthenticated requests from cloud IPs (GitHub Actions).")
        print("    → Create a Reddit app at https://www.reddit.com/prefs/apps and add secrets.")
        return None
    try:
        auth = requests.auth.HTTPBasicAuth(REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET)
        data = {"grant_type": "client_credentials"}
        headers = {"User-Agent": "VJTechNews/1.0 (by /u/vjaab)"}
        r = requests.post("https://www.reddit.com/api/v1/access_token",
                          auth=auth, data=data, headers=headers, timeout=10)
        if r.status_code == 200:
            token = r.json().get("access_token")
            if token:
                print("  ✅ Reddit OAuth token acquired successfully.")
            return token
        else:
            print(f"  ⚠️ Reddit OAuth failed (HTTP {r.status_code}): {r.text[:200]}")
    except Exception as e:
        print(f"  ⚠️ Reddit OAuth failed: {e}")
    return None


def fetch_reddit_via_google_news(sub, category="AI & Tech Tools"):
    """
    Fallback: Query Google News RSS for hot posts in a specific subreddit
    since GHA IPs are blocked by Reddit directly.
    Filters by category-specific keywords.
    Engagement values are estimated baselines (not real), flagged accordingly.
    """
    signals = CATEGORY_SIGNALS.get(category, CATEGORY_SIGNALS["AI & Tech Tools"])
    filter_keywords = signals.get("hn_keywords", [])
    
    import urllib.parse
    import xml.etree.ElementTree as ET
    
    print(f"  🔍 Reddit Fallback: Querying Google News RSS for r/{sub} (category='{category}')...")
    articles = []
    
    try:
        query = f"site:reddit.com/r/{sub}"
        url = f"https://news.google.com/rss/search?q={urllib.parse.quote(query)}"
        headers = {'User-Agent': 'Mozilla/5.0'}
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as response:
            xml_data = response.read()
            
        root = ET.fromstring(xml_data)
        items = root.findall('.//item')
        
        for item in items[:5]: # Limit to top 5 recent posts
            title = item.find('title').text or ""
            # Strip source suffix E.g. "Title - Subreddit - Source"
            title_clean = re.sub(r'\s+-\s+.*$', '', title).strip()
            link = item.find('link').text or ""
            pub_date = item.find('pubDate').text or ""
            
            # Filter by category keywords
            title_lower = title_clean.lower()
            if filter_keywords:
                if not any(kw in title_lower for kw in filter_keywords):
                    continue
            
            # Low baseline engagement — flagged as estimated so scoring can penalize
            articles.append({
                "title": title_clean,
                "description": f"Google News indexed post from r/{sub}: {title_clean}",
                "source": {"name": f"Reddit r/{sub} (via News)"},
                "url": link,
                "urlToImage": "",
                "publishedAt": pub_date,
                "type": "reddit_trending",
                "_engagement": {
                    "upvotes": 10,
                    "comments": 2,
                    "upvote_ratio": 0.7,
                    "upvote_velocity": 1.0,
                    "age_hours": 24.0,
                    "engagement_estimated": True
                }
            })
    except Exception as e:
        print(f"  ⚠️ Reddit Fallback for r/{sub} failed: {e}")
        
    return articles


def fetch_reddit_hot_ai(category="AI & Tech Tools"):
    """
    Fetches hot posts from AI subreddits. Uses OAuth if credentials available,
    falls back to old.reddit.com public JSON API otherwise.
    Filters by category-specific subreddits.
    """
    signals = CATEGORY_SIGNALS.get(category, CATEGORY_SIGNALS["AI & Tech Tools"])
    subreddits = signals.get("reddit_subs", ["MachineLearning", "LocalLLaMA", "AI_Agents", "OpenAI", "ClaudeAI", "singularity", "ChatGPT", "technology", "privacy", "gadgets"])
    
    print(f"🔴 Fetching hot posts from Reddit for category='{category}'...")
    
    token = _get_reddit_token()
    headers = {"User-Agent": "VJTechNews/1.0 (by /u/vjaab)"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
        base_url = "https://oauth.reddit.com"
    else:
        # old.reddit.com is more permissive than www.reddit.com for unauthenticated access
        base_url = "https://old.reddit.com"
    
    all_posts = []
    consecutive_failures = 0  # Early-abort counter
    
    for sub in subreddits:
        # Early abort: if 3+ consecutive subreddits fail, Reddit is blocking us entirely
        if consecutive_failures >= 3:
            remaining = len(subreddits) - subreddits.index(sub)
            print(f"  🛑 Reddit: {consecutive_failures} consecutive failures. Aborting remaining {remaining} subreddits native calls.")
            if not token:
                print("    → Fix: Add REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET as GitHub Secrets.")
            
            # Fall back to Google News for the remaining subreddits
            for fallback_sub in subreddits[subreddits.index(sub):]:
                all_posts.extend(fetch_reddit_via_google_news(fallback_sub, category))
            break
        
        try:
            url = f"{base_url}/r/{sub}/hot.json?limit=10&raw_json=1"
            
            r = requests.get(url, headers=headers, timeout=15)
            if r.status_code != 200:
                print(f"  ⚠️ Reddit r/{sub} failed ({r.status_code})")
                consecutive_failures += 1
                all_posts.extend(fetch_reddit_via_google_news(sub, category))
                continue
            
            # Success — reset consecutive failure counter
            consecutive_failures = 0
            
            data = r.json()
            posts = data.get("data", {}).get("children", [])
            
            for post in posts:
                p = post.get("data", {})
                
                # Skip pinned/stickied and non-text posts
                if p.get("stickied") or p.get("is_video"):
                    continue
                
                ups = p.get("ups", 0)
                num_comments = p.get("num_comments", 0)
                upvote_ratio = p.get("upvote_ratio", 0.5)
                
                # Only include posts with meaningful engagement
                if ups < 50:
                    continue
                
                # Calculate age in hours for velocity scoring
                created_utc = p.get("created_utc", 0)
                age_hours = max(1, (time.time() - created_utc) / 3600)
                upvote_velocity = ups / age_hours  # Upvotes per hour
                
                all_posts.append({
                    "title": p.get("title", ""),
                    "description": (p.get("selftext", "") or p.get("title", ""))[:400],
                    "source": {"name": f"Reddit r/{sub}"},
                    "url": f"https://reddit.com{p.get('permalink', '')}",
                    "urlToImage": "",
                    "publishedAt": datetime.fromtimestamp(created_utc, tz=timezone.utc).isoformat() if created_utc else "",
                    "type": "reddit_trending",
                    "_engagement": {
                        "upvotes": ups,
                        "comments": num_comments,
                        "upvote_ratio": upvote_ratio,
                        "upvote_velocity": round(upvote_velocity, 1),
                        "age_hours": round(age_hours, 1)
                    }
                })
                
            time.sleep(1)  # Reddit rate limit: 1 req/sec
            
        except Exception as e:
            print(f"  ⚠️ Reddit r/{sub} fetch failed: {e}")
            consecutive_failures += 1
            all_posts.extend(fetch_reddit_via_google_news(sub))
    
    # Sort by upvote velocity (fastest-rising posts first)
    all_posts.sort(key=lambda x: x.get("_engagement", {}).get("upvote_velocity", 0), reverse=True)
    
    print(f"✅ Reddit: Found {len(all_posts)} trending AI posts.")
    return all_posts[:20]  # Top 20


# ─────────────────────────────────────────────────────────────────────────────
# 3. GITHUB TRENDING REPOS
# ─────────────────────────────────────────────────────────────────────────────
USER_AGENTS = [
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_2_1) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.2 Safari/605.1.15",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:109.0) Gecko/20100101 Firefox/121.0"
]

GITHUB_TRENDING_CACHE_FILE = os.path.join("logs", "github_trending_cache.json")

def scrape_github_trending(language=None, since="daily"):
    """
    Scrapes github.com/trending directly using BeautifulSoup.
    No API keys/tokens are required.
    """
    import random
    from bs4 import BeautifulSoup
    
    url = "https://github.com/trending"
    if language:
        url += f"/{language}"
    url += f"?since={since}"
    
    headers = {
        "User-Agent": random.choice(USER_AGENTS),
        "Accept-Language": "en-US,en;q=0.9",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8"
    }
    
    try:
        resp = requests.get(url, headers=headers, timeout=15)
        if resp.status_code != 200:
            print(f"  ⚠️ GitHub Scraper HTTP error: {resp.status_code}")
            return []
            
        soup = BeautifulSoup(resp.text, "html.parser")
        repos = []
        for article in soup.select("article.Box-row"):
            # Repo Slug / Name
            a_tag = article.select_one("h2 a")
            if not a_tag or not a_tag.get("href"):
                continue
            slug = a_tag["href"].strip("/")
            
            # Description
            desc_tag = article.select_one("p")
            desc = desc_tag.get_text(strip=True) if desc_tag else ""
            
            # Language
            lang_tag = article.select_one("[itemprop='programmingLanguage']")
            lang = lang_tag.get_text(strip=True) if lang_tag else "Unknown"
            
            # Total Stars
            stars_tag = article.select_one("a[href$='/stargazers']")
            stars = 0
            if stars_tag:
                try:
                    stars_str = stars_tag.get_text(strip=True).replace(",", "")
                    stars = int(stars_str)
                except:
                    pass
                    
            # Total Forks
            forks_tag = article.select_one("a[href$='/forks']")
            forks = 0
            if forks_tag:
                try:
                    forks_str = forks_tag.get_text(strip=True).replace(",", "")
                    forks = int(forks_str)
                except:
                    pass
            
            # Stars Period (daily/weekly/monthly)
            stars_period_tag = article.select_one("span.d-inline-block.float-sm-right") or article.select_one("span.float-sm-right")
            stars_period = 0
            if stars_period_tag:
                try:
                    text = stars_period_tag.get_text(strip=True)
                    digits = "".join([c for c in text if c.isdigit()])
                    if digits:
                        stars_period = int(digits)
                except:
                    pass
                    
            repos.append({
                "repo": slug,
                "full_name": slug,
                "description": desc,
                "language": lang,
                "stargazers_count": stars,
                "forks_count": forks,
                "stars_in_period": stars_period,
                "url": f"https://github.com/{slug}",
                "html_url": f"https://github.com/{slug}"
            })
        return repos
    except Exception as e:
        print(f"  ⚠️ GitHub Scraper Exception: {e}")
        return []

def load_cached_github_trending():
    """Loads cached GitHub trending results, warning if they are >48 hours stale."""
    if not os.path.exists(GITHUB_TRENDING_CACHE_FILE):
        return []
    try:
        mtime = os.path.getmtime(GITHUB_TRENDING_CACHE_FILE)
        age_hours = (time.time() - mtime) / 3600.0
        if age_hours > 48:
            print(f"\n⚠️ CRITICAL: GitHub Trending cache is stale (>48 hours)! Age: {age_hours:.1f} hours.\n")
        else:
            print(f"📋 Loaded GitHub Trending cache (Age: {age_hours:.1f} hours).")
        with open(GITHUB_TRENDING_CACHE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"⚠️ Failed to load github trending cache: {e}")
        return []

def save_github_trending_cache(repos):
    """Saves the successfully scraped/fetched GitHub trending results to cache."""
    if not repos:
        return
    try:
        os.makedirs(os.path.dirname(GITHUB_TRENDING_CACHE_FILE), exist_ok=True)
        with open(GITHUB_TRENDING_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(repos, f, indent=2)
        print("💾 GitHub Trending cache updated successfully.")
    except Exception as e:
        print(f"⚠️ Failed to save github trending cache: {e}")

def _parse_github_repos(repos, min_stars=50, keywords=None):
    """Shared parser: converts GitHub API/scraped repo objects into trending articles."""
    if keywords is None:
        keywords = [
            'llm', 'gpt', 'llama', 'agent', 'ai', 'transformer', 'stable-diffusion', 'deepseek', 
            'compiler', 'terminal', 'database', 'api', 'editor', 'linux', 'rust', 'python', 'go', 
            'security', 'hack', 'exploit', 'performance', 'git', 'open-source', 'productivity', 
            'machine-learning', 'dataset', 'nlp', 'vision', 'neural', 'weights', 'inference'
        ]
    
    results = []
    for repo in repos:
        stars = repo.get("stargazers_count", 0) or repo.get("stars", 0)
        # Scraped repos might have lower total stars initially, but we want to count them if they are trending today
        if stars < min_stars and repo.get("stars_in_period", 0) < 10:
            continue
        
        # Calculate approximate stars velocity
        created_at = repo.get("created_at", "")
        age_days = 1
        if created_at:
            try:
                created_dt = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
                age_days = max(1, (datetime.now(timezone.utc) - created_dt).days)
            except:
                pass
        
        # Normalize stars velocity according to period
        stars_in_period = repo.get("stars_in_period", 0)
        if stars_in_period > 0:
            stars_per_day = stars_in_period
        else:
            stars_per_day = stars / age_days
        
        desc = repo.get('description', '') or ''
        
        # Topical relevance boost
        title_lower = repo.get('full_name', '').lower()
        desc_lower = desc.lower()
        
        relevance_score = 0
        if any(kw in title_lower or kw in desc_lower for kw in keywords):
            relevance_score = 30
        
        results.append({
            "title": f"GitHub Trending: {repo.get('full_name', '')} — {desc[:100]}",
            "description": f"⭐ {stars} stars ({stars_per_day:.0f}/day) | {repo.get('language', 'Unknown')} | {desc}",
            "source": {"name": f"GitHub ({repo.get('full_name', '')})"},
            "url": repo.get("html_url", ""),
            "urlToImage": repo.get("owner", {}).get("avatar_url", "") if isinstance(repo.get("owner"), dict) else "",
            "publishedAt": created_at or datetime.now(timezone.utc).isoformat(),
            "type": "github_trending",
            "_engagement": {
                "stars": stars,
                "stars_per_day": round(stars_per_day, 1),
                "forks": repo.get("forks_count", 0),
                "watchers": repo.get("watchers_count", 0) or repo.get("stargazers_count", 0)
            },
            "_relevance_score": relevance_score
        })
    return results

def fetch_github_trending_ai(category="AI & Tech Tools"):
    """
    Fetches trending AI/ML/Developer repos from GitHub.
    Filters by category-specific topics and languages.
    Tries scraping first, falls back to Search API or local cache if blocked/empty.
    Deduplicates results and ranks by stars velocity.
    """
    import random
    signals = CATEGORY_SIGNALS.get(category, CATEGORY_SIGNALS["AI & Tech Tools"])
    github_topics = signals.get("github_topics")
    if not github_topics:
        github_topics = ['llm', 'gpt', 'llama', 'agent', 'ai', 'transformer', 'stable-diffusion', 'deepseek', 
            'compiler', 'terminal', 'database', 'api', 'editor', 'linux', 'rust', 'python', 'go', 
            'security', 'hack', 'exploit', 'performance', 'git', 'open-source', 'productivity', 
            'machine-learning', 'dataset', 'nlp', 'vision', 'neural', 'weights', 'inference']
    github_languages = signals.get("github_languages")
    if not github_languages:
        github_languages = [None]
    keywords = signals.get("hn_keywords")
    if not keywords:
        keywords = ['llm', 'gpt', 'llama', 'claude', 'deepseek', 'agent', 'mcp', 'transformer', 'quantization', 'gpu', 'inference', 'vllm', 'compiler', 'rust', 'python', 'c++', 'benchmark', 'model', 'dataset', 'arxiv']
    
    print(f"🐙 Fetching trending repos from GitHub for category='{category}'...")
    all_repos = []
    
    # ── Strategy 1: BeautifulSoup scraping of github.com/trending (Option 1) ──
    scraped_any = False
    for since_period in ["daily", "weekly"]:
        for lang in github_languages:
            try:
                scraped = scrape_github_trending(language=lang, since=since_period)
                if scraped:
                    all_repos.extend(scraped)
                    scraped_any = True
                time.sleep(random.uniform(0.5, 1.2))
            except Exception as e:
                print(f"  ⚠️ Error scraping language '{lang}' for since '{since_period}': {e}")
            
    if not scraped_any or len(all_repos) < 10:
        print(f"⚠️ Scraping returned too few results ({len(all_repos)} repos). Checking cache fallback...")
        cached = load_cached_github_trending()
        if cached:
            all_repos = list(cached)
            scraped_any = False
            
    # ── Strategy 2: GitHub Search API (Option 2) ──
    headers = {
        "Accept": "application/vnd.github.v3+json",
        "User-Agent": random.choice(USER_AGENTS)
    }
    since_date = (datetime.now(timezone.utc) - timedelta(days=7)).strftime("%Y-%m-%d")
    search_queries = [
        f"topic:{topic} stars:>10 pushed:>{since_date}" for topic in github_topics[:8]
    ]
    # Add broader queries
    search_queries.extend([
        f"(AI OR LLM OR GPT OR \"open source\") stars:>100 pushed:>{since_date}",
        f"awesome-{github_topics[0]}-servers OR awesome-ai-tools OR awesome-agentic-ai stars:>20 pushed:>{since_date}",
    ])
    
    api_repos = []
    for query in search_queries:
        try:
            url = "https://api.github.com/search/repositories"
            params = {
                "q": query,
                "sort": "stars",
                "order": "desc",
                "per_page": 10
            }
            token = os.getenv("GITHUB_TOKEN")
            if token:
                headers["Authorization"] = f"token {token}"
                
            r = requests.get(url, params=params, headers=headers, timeout=15)
            if r.status_code == 200:
                data = r.json()
                api_repos.extend(data.get("items", []))
            else:
                print(f"  ⚠️ GitHub API Error ({r.status_code}) for query: {query[:50]}")
            time.sleep(0.5)
        except Exception as e:
            print(f"  ⚠️ GitHub Search API query failed: {e}")
            
    # Merge and deduplicate by lowercased slug (full_name)
    merged_repos = []
    seen_lower_slugs = set()
    
    # 1. Scraped / Cached
    for repo in all_repos:
        slug = repo.get("full_name", "") or repo.get("repo", "")
        if not slug:
            continue
        slug_lower = slug.lower()
        if slug_lower not in seen_lower_slugs:
            seen_lower_slugs.add(slug_lower)
            merged_repos.append(repo)
            
    # 2. Search API
    for repo in api_repos:
        slug = repo.get("full_name", "")
        if not slug:
            continue
        slug_lower = slug.lower()
        if slug_lower not in seen_lower_slugs:
            seen_lower_slugs.add(slug_lower)
            merged_repos.append({
                "repo": slug,
                "full_name": slug,
                "description": repo.get("description", "") or "",
                "language": repo.get("language", "Unknown") or "Unknown",
                "stargazers_count": repo.get("stargazers_count", 0),
                "forks_count": repo.get("forks_count", 0),
                "stars_in_period": 0,
                "url": repo.get("html_url", ""),
                "html_url": repo.get("html_url", ""),
                "created_at": repo.get("created_at", "")
            })
            
    if scraped_any:
        # Cache only the live scraped results (which are our raw source)
        save_github_trending_cache(all_repos)
        
    parsed = _parse_github_repos(merged_repos, min_stars=50, keywords=keywords)
    parsed.sort(key=lambda x: x["_engagement"]["stars_per_day"], reverse=True)
    print(f"✅ GitHub: Found {len(parsed)} trending repos for category='{category}'.")
    return parsed

# ─────────────────────────────────────────────────────────────────────────────
# 4. PROGRAMMATIC GOOGLE TRENDS TECH MINER (Stream A)
# ─────────────────────────────────────────────────────────────────────────────
def fetch_google_trending_tech(target_country="US", category="AI & Tech Tools"):
    """
    Fetches the active Google Trends RSS feed for the target region and filters
    terms against a whitelist of tech trigger words.
    Filters by category-specific whitelist.
    """
    signals = CATEGORY_SIGNALS.get(category, CATEGORY_SIGNALS["AI & Tech Tools"])
    general_tech_whitelist = {
        'ai', 'tech', 'apple', 'iphone', 'ipad', 'mac', 'macbook', 'ios',
        'android', 'google', 'pixel', 'samsung', 'galaxy', 'microsoft', 'windows',
        'nvidia', 'amd', 'intel', 'qualcomm', 'chip', 'cpu', 'gpu', 'hardware',
        'software', 'app', 'browser', 'chrome', 'safari', 'firefox', 'whatsapp',
        'instagram', 'youtube', 'tiktok', 'openai', 'chatgpt', 'gemini', 'claude',
        'security', 'privacy', 'cyber', 'cyberattack', 'ransomware', 'breach', 'zero-day',
        'hack', 'leak', 'outage', 'bug', 'upgrade', 'update', 'feature', 'gadget',
        'smartphone', 'laptop', 'battery', 'wifi', 'bluetooth', 'cloud', 'linux', 'github',
        'open-source', 'robot', 'drone', 'ev', 'tesla', 'spacex', 'starlink', 'vr', 'ar',
        'smartwatch', 'ceo', 'altman', 'pichai', 'nadella', 'huang', 'cook', 'zuckerberg',
        'musk', 'amodei', 'tsmc', 'meta', 'amazon', 'oracle', 'regulation', 'antitrust',
        'layoffs', 'datacenter', 'semiconductor', 'quantum',
    }
    whitelist = set(signals.get("google_trends_whitelist", set())) | general_tech_whitelist
    
    print(f"📈 Fetching daily trends from Google Trends RSS for geo={target_country}, category='{category}'...")
    url = f"https://trends.google.com/trending/rss?geo={target_country}"
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0'}
    tech_trends = []
    
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=15) as response:
            xml_data = response.read()
        
        root = ET.fromstring(xml_data)
        items = root.findall('.//item')
        
        for item in items:
            title = item.find('title').text or ""
            desc = ""
            desc_elem = item.find('description')
            if desc_elem is not None:
                desc = desc_elem.text or ""
                
            approx_traffic = item.find('{https://trends.google.com/trends/trendingsearches/daily}approx_traffic')
            traffic_str = approx_traffic.text if approx_traffic is not None else "N/A"
            
            title_lower = title.lower()
            desc_lower = desc.lower()
            
            # Whitelist match
            is_tech = False
            for word in whitelist:
                if word in title_lower or word in desc_lower:
                    is_tech = True
                    break
                    
            if is_tech:
                tech_trends.append({
                    "title": f"Google Trend: {title}",
                    "description": f"Breakout Google search trend with traffic {traffic_str}. Context: {desc}",
                    "source": {"name": f"Google Trends ({target_country})"},
                    "url": f"https://trends.google.com/trends/explore?geo={target_country}&q={urllib.parse.quote(title)}",
                    "urlToImage": "",
                    "publishedAt": datetime.now(timezone.utc).isoformat(),
                    "type": "google_trends",
                    "_engagement": {
                        "traffic": traffic_str,
                        "query": title
                    }
                })
        
        print(f"✅ Google Trends ({target_country}): Found {len(tech_trends)} tech-related trending terms.")
    except Exception as e:
        print(f"⚠️ Google Trends RSS fetch failed: {e}")
        
    return tech_trends


# YouTube videoCategoryId mapping for chart=mostPopular
YOUTUBE_CATEGORY_MAP = {
    "AI & Tech Tools": 28,          # Science & Technology
    "Tech Gadgets & Inventions": 28, # Science & Technology
    "Finance & Tech Economy": 28,   # Science & Technology
    "Coding & Development Hacks": 28, # Science & Technology
    "Agentic AI Facts": 28,         # Science & Technology
    "Facts & Trivia": 28,           # Science & Technology
    "Quiz & Trivia": 28,            # Science & Technology
    "Python Libraries & Frameworks": 28,  # Science & Technology
    "AWS Cloud Services": 28,       # Science & Technology
}


# ─────────────────────────────────────────────────────────────────────────────
# 5a. YOUTUBE MOST POPULAR (Cheap Trending - 1 unit/call vs 100 for search)
# ─────────────────────────────────────────────────────────────────────────────
def fetch_youtube_most_popular(target_country="US", category="AI & Tech Tools", max_results=25):
    """
    Fetch trending videos using videos.list?chart=mostPopular.
    Costs 1 unit/call vs 100 for search.list.
    Returns top videos in the category for the region.
    """
    if not YOUTUBE_DATA_API_KEY:
        print("⚠️ YouTube Data API key missing. Skipping YouTube Most Popular.")
        return []

    video_category_id = YOUTUBE_CATEGORY_MAP.get(category, 28)

    print(f"📺 Fetching YouTube Most Popular for region={target_country}, category={category} (catId={video_category_id})...")

    try:
        url = "https://www.googleapis.com/youtube/v3/videos"
        params = {
            "part": "snippet,statistics",
            "chart": "mostPopular",
            "regionCode": target_country,
            "videoCategoryId": str(video_category_id),
            "maxResults": max_results,
            "key": YOUTUBE_DATA_API_KEY,
        }
        r = requests.get(url, params=params, timeout=15)
        if r.status_code != 200:
            print(f"  ⚠️ YouTube Most Popular failed: {r.text[:200]}")
            return []

        data = r.json()
        trending = []

        for item in data.get("items", []):
            vid = item.get("id")
            snippet = item.get("snippet", {})
            stats = item.get("statistics", {})
            views = int(stats.get("viewCount", 0))

            trending.append({
                "title": snippet.get("title", ""),
                "description": snippet.get("description", ""),
                "channelId": snippet.get("channelId", ""),
                "channelTitle": snippet.get("channelTitle", ""),
                "publishedAt": snippet.get("publishedAt", ""),
                "videoId": vid,
                "views": views,
                "likes": int(stats.get("likeCount", 0)),
                "comments": int(stats.get("commentCount", 0)),
                "tags": snippet.get("tags", []),
                "source": {"name": f"YouTube Trending ({snippet.get('channelTitle', '')})"},
                "url": f"https://youtube.com/watch?v={vid}",
                "urlToImage": snippet.get("thumbnails", {}).get("high", {}).get("url", ""),
                "type": "youtube_most_popular",
                "_engagement": {
                    "views": views,
                    "likes": int(stats.get("likeCount", 0)),
                    "comments": int(stats.get("commentCount", 0)),
                    "tags": snippet.get("tags", []),
                }
            })

        trending.sort(key=lambda x: x["_engagement"]["views"], reverse=True)
        print(f"✅ YouTube Most Popular: Found {len(trending)} trending videos.")
        return trending

    except Exception as e:
        print(f"  ⚠️ YouTube Most Popular error: {e}")
        return []


# ─────────────────────────────────────────────────────────────────────────────
# 5. YOUTUBE OUTLIER HUNTER (Stream B)
# ─────────────────────────────────────────────────────────────────────────────
def fetch_youtube_outlier_trends(target_country="US", category="AI & Tech Tools", outlier_threshold=3.0):
    """
    YouTube Data API (The Outlier Hunter).
    Queries search.list endpoint daily using category-specific keywords,
    then uses channels.list to pull subscriber counts and computes view-to-sub ratio.
    """
    if not YOUTUBE_DATA_API_KEY:
        print("⚠️ YouTube Data API key missing. Skipping YouTube Outlier Hunter.")
        return []

    signals = CATEGORY_SIGNALS.get(category, CATEGORY_SIGNALS["AI & Tech Tools"])
    category_kw = signals.get("youtube_outlier_keywords", ["new AI tool", "tech secrets", "gadget hack"])
    mass_appeal_kw = ["tech secrets you need to know", "phone hidden features", "did you know tech", "stop doing this phone", "secret AI tools free"]
    keywords = list(dict.fromkeys(category_kw + mass_appeal_kw))[:6]
    
    print(f"📺 Running YouTube Shorts Outlier Hunter for region={target_country}, category='{category}'...")
    published_after = (datetime.now(timezone.utc) - timedelta(hours=72)).strftime("%Y-%m-%dT%H:%M:%SZ")
    
    video_candidates = {}
    
    for kw in keywords:
        try:
            url = "https://www.googleapis.com/youtube/v3/search"
            params = {
                "part": "snippet",
                "q": kw,
                "type": "video",
                "videoDuration": "short",  # Strictly search for YouTube Shorts (<60s)
                "publishedAfter": published_after,
                "maxResults": 25,
                "relevanceLanguage": "en",
                "key": YOUTUBE_DATA_API_KEY,
                "regionCode": target_country
            }
            r = requests.get(url, params=params, timeout=15)
            if r.status_code != 200:
                print(f"  ⚠️ YouTube Outlier search failed for '{kw}' (region={target_country}): {r.text[:200]}")
                continue
                
            data = r.json()
            for item in data.get("items", []):
                vid = item.get("id", {}).get("videoId")
                if vid:
                    snippet = item.get("snippet", {})
                    video_candidates[vid] = {
                        "title": snippet.get("title", ""),
                        "description": snippet.get("description", ""),
                        "channelId": snippet.get("channelId", ""),
                        "channelTitle": snippet.get("channelTitle", ""),
                        "publishedAt": snippet.get("publishedAt", ""),
                        "videoId": vid
                    }
            time.sleep(0.5)
        except Exception as e:
            print(f"  ⚠️ YouTube Outlier search query '{kw}' failed: {e}")
            
    if not video_candidates:
        return []
        
    print(f"  🔍 Found {len(video_candidates)} candidate videos. Fetching stats and channel subscriber counts...")
    
    # Batch get statistics and tags for all candidate videos
    vid_list = list(video_candidates.keys())
    outliers = []
    
    for i in range(0, len(vid_list), 50):
        batch_vids = vid_list[i:i+50]
        try:
            url = "https://www.googleapis.com/youtube/v3/videos"
            params = {
                "part": "statistics,snippet",
                "id": ",".join(batch_vids),
                "key": YOUTUBE_DATA_API_KEY
            }
            r = requests.get(url, params=params, timeout=15)
            if r.status_code != 200:
                continue
            data = r.json()
            for item in data.get("items", []):
                vid = item.get("id")
                stats = item.get("statistics", {})
                snippet = item.get("snippet", {})
                views = int(stats.get("viewCount", 0))
                likes = int(stats.get("likeCount", 0))
                comments = int(stats.get("commentCount", 0))
                tags = snippet.get("tags", [])
                
                if vid in video_candidates:
                    video_candidates[vid].update({
                        "views": views,
                        "likes": likes,
                        "comments": comments,
                        "tags": tags
                    })
        except Exception as e:
            print(f"  ⚠️ Error fetching video stats: {e}")
            
    # Batch get channel subscriber counts
    channel_ids = list(set(v["channelId"] for v in video_candidates.values() if v.get("channelId")))
    channel_subs = {}
    
    for i in range(0, len(channel_ids), 50):
        batch_channels = channel_ids[i:i+50]
        try:
            url = "https://www.googleapis.com/youtube/v3/channels"
            params = {
                "part": "statistics",
                "id": ",".join(batch_channels),
                "key": YOUTUBE_DATA_API_KEY
            }
            r = requests.get(url, params=params, timeout=15)
            if r.status_code == 200:
                data = r.json()
                for item in data.get("items", []):
                    cid = item.get("id")
                    stats = item.get("statistics", {})
                    subs = int(stats.get("subscriberCount", 0))
                    channel_subs[cid] = subs
        except Exception as e:
            print(f"  ⚠️ Error fetching channel statistics: {e}")
            
    # Calculate outlier scores and filter
    for vid, v in video_candidates.items():
        if "views" not in v:
            continue
            
        cid = v["channelId"]
        subs = channel_subs.get(cid, 0)
        views = v["views"]
        
        outlier_score = views / max(subs, 1)
        
        if outlier_score > outlier_threshold:
            outliers.append({
                "title": v["title"],
                "description": f"Outlier Score: {outlier_score:.2f} (Views: {views} | Subscribers: {subs}). Description: {v['description']}",
                "source": {"name": f"YouTube Outlier ({v['channelTitle']})"},
                "url": f"https://youtube.com/watch?v={vid}",
                "urlToImage": "",
                "publishedAt": v["publishedAt"],
                "type": "youtube_outliers",
                "_engagement": {
                    "views": views,
                    "likes": v["likes"],
                    "comments": v["comments"],
                    "subscribers": subs,
                    "outlier_score": outlier_score,
                    "tags": v["tags"]
                }
            })
            
    outliers.sort(key=lambda x: x["_engagement"]["outlier_score"], reverse=True)
    print(f"✅ YouTube Outlier Hunter: Found {len(outliers)} viral outlier tech videos.")
    return outliers


# ─────────────────────────────────────────────────────────────────────────────
# 6. HACKER NEWS TRENDING ENGINE
# ─────────────────────────────────────────────────────────────────────────────
def fetch_hacker_news_trending(category="AI & Tech Tools"):
    """
    Fetches top tech/AI discussions from Hacker News.
    Uses Official HN Firebase REST API and RSS fallback.
    Filters by category-specific keywords.
    """
    signals = CATEGORY_SIGNALS.get(category, CATEGORY_SIGNALS["AI & Tech Tools"])
    general_hn_keywords = [
        'ai', 'llm', 'gpt', 'claude', 'gemini', 'tech', 'apple', 'google', 'microsoft',
        'linux', 'windows', 'android', 'ios', 'iphone', 'browser', 'chrome', 'firefox',
        'security', 'privacy', 'vulnerability', 'breach', 'outage', 'hardware', 'chip',
        'nvidia', 'amd', 'cpu', 'gpu', 'cloud', 'aws', 'open-source', 'open source',
        'software', 'database', 'web', 'rust', 'python', 'javascript', 'network',
        'wifi', 'usb', 'battery', 'satellite', 'robot', 'compiler', 'terminal',
    ]
    ai_keywords = list(dict.fromkeys(list(signals.get("hn_keywords", [])) + general_hn_keywords))
    
    print(f"🧡 Fetching top discussions from Hacker News for category='{category}'...")
    articles = []
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
    
    try:
        top_url = "https://hacker-news.firebaseio.com/v0/topstories.json"
        r = requests.get(top_url, headers=headers, timeout=10)
        if r.status_code == 200:
            item_ids = r.json()[:35]
            for item_id in item_ids:
                try:
                    item_url = f"https://hacker-news.firebaseio.com/v0/item/{item_id}.json"
                    ir = requests.get(item_url, headers=headers, timeout=5)
                    if ir.status_code == 200:
                        data = ir.json() or {}
                        title = data.get("title", "")
                        url = data.get("url") or f"https://news.ycombinator.com/item?id={item_id}"
                        score = data.get("score", 0)
                        comments = data.get("descendants", 0)
                        
                        title_lower = title.lower()
                        if score >= 120 or any(kw in title_lower for kw in ai_keywords):
                            articles.append({
                                "title": f"Hacker News: {title}",
                                "description": f"🧡 {score} points | 💬 {comments} comments | HN URL: https://news.ycombinator.com/item?id={item_id}",
                                "source": {"name": "Hacker News"},
                                "url": url,
                                "urlToImage": "",
                                "publishedAt": datetime.fromtimestamp(data.get("time", time.time()), tz=timezone.utc).isoformat(),
                                "type": "hacker_news",
                                "_engagement": {
                                    "points": score,
                                    "comments": comments,
                                    "hn_id": item_id
                                }
                            })
                except Exception:
                    pass
                time.sleep(0.05)
    except Exception as e:
        print(f"  ⚠️ HN Firebase API error: {e}")
        
    # RSS Fallback if API returned < 3 articles
    if len(articles) < 3:
        try:
            feed_url = "https://news.ycombinator.com/rss"
            req = urllib.request.Request(feed_url, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as response:
                xml_data = response.read()
            root = ET.fromstring(xml_data)
            for item in root.findall('.//item')[:20]:
                title = item.find('title').text or ""
                link = item.find('link').text or ""
                if any(kw in title.lower() for kw in ai_keywords):
                    articles.append({
                        "title": f"Hacker News RSS: {title}",
                        "description": f"Top HN Discussion: {title}",
                        "source": {"name": "Hacker News (RSS)"},
                        "url": link,
                        "urlToImage": "",
                        "publishedAt": datetime.now(timezone.utc).isoformat(),
                        "type": "hacker_news",
                        "_engagement": {"points": 50, "comments": 15}
                    })
        except Exception as ex:
            print(f"  ⚠️ HN RSS Fallback error: {ex}")
            
    print(f"✅ Hacker News: Found {len(articles)} AI/engineering discussions.")
    return articles


# ─────────────────────────────────────────────────────────────────────────────
# 7. HUGGING FACE TRENDING PAPERS & MODELS ENGINE
# ─────────────────────────────────────────────────────────────────────────────
def fetch_huggingface_trending(category="AI & Tech Tools"):
    """
    Fetches trending daily papers & open-weight model releases from Hugging Face.
    Uses Hugging Face Daily Papers API (huggingface.co/api/daily_papers).
    Filters by category-relevant tasks.
    """
    signals = CATEGORY_SIGNALS.get(category, CATEGORY_SIGNALS["AI & Tech Tools"])
    hf_tasks = signals.get("hf_tasks", ["text-generation", "conversational", "text2text-generation", "summarization"])
    
    print(f"🤗 Fetching daily trending papers & models from Hugging Face for category='{category}'...")
    articles = []
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
    
    try:
        url = "https://huggingface.co/api/daily_papers"
        r = requests.get(url, headers=headers, timeout=10)
        if r.status_code == 200:
            data = r.json()
            for item in data[:15]:
                paper = item.get("paper", {})
                title = paper.get("title", "")
                summary = paper.get("summary", "") or ""
                paper_id = paper.get("id", "")
                num_upvotes = item.get("publishedAt", "")
                num_upvotes = item.get("upvotes", 0) or paper.get("upvotes", 0) or 10
                
                # Filter by task relevance if task info available
                paper_tags = paper.get("tags", [])
                if hf_tasks and paper_tags:
                    if not any(task in paper_tags for task in hf_tasks):
                        continue
                
                paper_url = f"https://huggingface.co/papers/{paper_id}" if paper_id else "https://huggingface.co/papers"
                
                articles.append({
                    "title": f"Hugging Face Paper: {title}",
                    "description": f"🤗 HF Trending Paper ({num_upvotes} upvotes) | {summary[:280]}",
                    "source": {"name": "Hugging Face Daily Papers"},
                    "url": paper_url,
                    "urlToImage": f"https://arxiv.org/static/browse/0.3.4/images/arxiv-logo-fb.png",
                    "publishedAt": paper.get("publishedAt") or datetime.now(timezone.utc).isoformat(),
                    "type": "huggingface_trending",
                    "_engagement": {
                        "upvotes": num_upvotes,
                        "paper_id": paper_id
                    }
                })
    except Exception as e:
        print(f"  ⚠️ Hugging Face API error: {e}")
        
    print(f"✅ Hugging Face: Found {len(articles)} daily papers/models for category='{category}'.")
    return articles


# ─────────────────────────────────────────────────────────────────────────────
# 7b. HUGGING FACE HUB TRENDING MODELS & DATASETS ENGINE
# ─────────────────────────────────────────────────────────────────────────────
def fetch_huggingface_hub_trending(category="AI & Tech Tools"):
    """
    Fetches trending models & datasets from Hugging Face Hub API.
    Uses huggingface.co/api/models?sort=trendingScore&direction=-1 and huggingface.co/api/datasets?sort=trendingScore&direction=-1
    No auth required for public data.
    """
    signals = CATEGORY_SIGNALS.get(category, CATEGORY_SIGNALS.get("AI & Tech Tools", {}))
    hf_tasks = signals.get("hf_tasks", [])
    
    print(f"🤗 Fetching trending models & datasets from Hugging Face Hub for category='{category}'...")
    articles = []
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
    
    # Trending models (sort=trendingScore&direction=-1)
    try:
        url = "https://huggingface.co/api/models?sort=trendingScore&direction=-1&limit=25"
        r = requests.get(url, headers=headers, timeout=12)
        if r.status_code == 200:
            data = r.json()
            for model in data[:15]:
                model_id = model.get("modelId", "") or model.get("id", "")
                if not model_id:
                    continue
                tags = model.get("tags", [])
                likes = model.get("likes", 0) or 0
                downloads = model.get("downloads", 0) or 0
                
                # Filter by task relevance if strict tasks provided, but allow popular trending models
                if hf_tasks and tags:
                    has_matching_task = any(task in tags for task in hf_tasks)
                    # Allow high-engagement models even if task tags vary slightly
                    if not has_matching_task and likes < 20 and downloads < 500:
                        continue
                
                # Extract description from model card if available
                description = ""
                if "cardData" in model and isinstance(model["cardData"], dict):
                    description = model["cardData"].get("description", "") or ""
                if not description:
                    pipeline_tag = model.get("pipeline_tag", "ai-model")
                    description = f"Trending open-weight AI model on Hugging Face Hub ({pipeline_tag})."
                
                model_name = model_id.split('/')[-1]
                model_url = f"https://huggingface.co/{model_id}"
                
                articles.append({
                    "title": f"HF Trending Model: {model_name}",
                    "description": f"🤗 Trending Model: {model_id} ({likes} likes, {downloads} downloads) | {description[:280]}",
                    "source": {"name": "Hugging Face Hub Models"},
                    "url": model_url,
                    "urlToImage": "https://huggingface.co/front/assets/huggingface_logo-noborder.svg",
                    "publishedAt": datetime.now(timezone.utc).isoformat(),
                    "type": "huggingface_hub_model",
                    "_engagement": {
                        "likes": likes,
                        "downloads": downloads,
                        "model_id": model_id,
                        "tags": tags
                    }
                })
    except Exception as e:
        print(f"  ⚠️ Hugging Face Hub Models API error: {e}")
    
    # Trending datasets (sort=trendingScore&direction=-1)
    try:
        url = "https://huggingface.co/api/datasets?sort=trendingScore&direction=-1&limit=15"
        r = requests.get(url, headers=headers, timeout=12)
        if r.status_code == 200:
            data = r.json()
            for dataset in data[:8]:
                dataset_id = dataset.get("id", "")
                if not dataset_id:
                    continue
                tags = dataset.get("tags", [])
                likes = dataset.get("likes", 0) or 0
                downloads = dataset.get("downloads", 0) or 0
                
                description = ""
                if "cardData" in dataset and isinstance(dataset["cardData"], dict):
                    description = dataset["cardData"].get("description", "") or ""
                if not description:
                    description = f"Trending AI dataset on Hugging Face Hub with {downloads} downloads."
                
                dataset_name = dataset_id.split('/')[-1]
                dataset_url = f"https://huggingface.co/datasets/{dataset_id}"
                
                articles.append({
                    "title": f"HF Trending Dataset: {dataset_name}",
                    "description": f"🤗 Trending Dataset: {dataset_id} ({likes} likes, {downloads} downloads) | {description[:280]}",
                    "source": {"name": "Hugging Face Hub Datasets"},
                    "url": dataset_url,
                    "urlToImage": "https://huggingface.co/front/assets/huggingface_logo-noborder.svg",
                    "publishedAt": datetime.now(timezone.utc).isoformat(),
                    "type": "huggingface_hub_dataset",
                    "_engagement": {
                        "likes": likes,
                        "downloads": downloads,
                        "dataset_id": dataset_id,
                        "tags": tags
                    }
                })
    except Exception as e:
        print(f"  ⚠️ Hugging Face Hub Datasets API error: {e}")
    
    print(f"✅ Hugging Face Hub: Found {len(articles)} trending models/datasets for category='{category}'.")
    return articles


# ─────────────────────────────────────────────────────────────────────────────
# 8. ARXIV AI RESEARCH PAPERS ENGINE
# ─────────────────────────────────────────────────────────────────────────────
def fetch_arxiv_ai_papers(category="AI & Tech Tools"):
    """
    Fetches latest AI research papers directly from ArXiv API
    filtered by category-specific categories.
    """
    signals = CATEGORY_SIGNALS.get(category, CATEGORY_SIGNALS["AI & Tech Tools"])
    arxiv_cats = signals.get("arxiv_cats", ["cs.AI", "cs.CL", "cs.LG"])
    
    if not arxiv_cats:
        print(f"⚠️ No ArXiv categories defined for '{category}', skipping.")
        return []
    
    cat_query = "+OR+".join([f"cat:{c}" for c in arxiv_cats])
    print(f"📄 Fetching latest research papers from ArXiv ({', '.join(arxiv_cats)}) for category='{category}'...")
    articles = []
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
    
    try:
        url = f"https://export.arxiv.org/api/query?search_query={cat_query}&sortBy=submittedDate&sortOrder=descending&max_results=12"
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=12) as resp:
            xml_data = resp.read()
            
        root = ET.fromstring(xml_data)
        namespace = {'atom': 'http://www.w3.org/2005/Atom'}
        entries = root.findall('atom:entry', namespace)
        
        for entry in entries:
            title = entry.find('atom:title', namespace).text or ""
            title_clean = " ".join(title.split())
            summary = entry.find('atom:summary', namespace).text or ""
            summary_clean = " ".join(summary.split())
            link = entry.find('atom:id', namespace).text or ""
            published = entry.find('atom:published', namespace).text or ""
            
            authors = [a.find('atom:name', namespace).text for a in entry.findall('atom:author', namespace) if a.find('atom:name', namespace) is not None]
            authors_str = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")
            
            articles.append({
                "title": f"ArXiv Research: {title_clean}",
                "description": f"Authors: {authors_str} | Abstract: {summary_clean[:300]}...",
                "source": {"name": f"ArXiv ({', '.join(arxiv_cats)})"},
                "url": link,
                "urlToImage": "",
                "publishedAt": published,
                "type": "arxiv_papers",
                "_engagement": {
                    "citations_estimated": 10,
                    "relevance_boost": 25
                }
            })
    except Exception as e:
        print(f"  ⚠️ ArXiv API error: {e}")
        
    print(f"✅ ArXiv: Found {len(articles)} research papers for category='{category}'.")
    return articles


# ─────────────────────────────────────────────────────────────────────────────
# 9. TLDR AI & TECH NEWSLETTERS ENGINE
# ─────────────────────────────────────────────────────────────────────────────
def fetch_tldr_ai_newsletters(category="AI & Tech Tools"):
    """
    Fetches summarized open-source AI announcements from TLDR AI and curated newsletter RSS.
    Filters by category-relevant keywords.
    """
    signals = CATEGORY_SIGNALS.get(category, CATEGORY_SIGNALS["AI & Tech Tools"])
    filter_keywords = signals.get("hn_keywords", [])  # Reuse HN keywords as filter
    
    print(f"📰 Fetching daily announcements from TLDR AI & Newsletters for category='{category}'...")
    articles = []
    feeds = [
        ("TLDR Tech", "https://tldr.tech/tech/rss"),
        ("Import AI", "https://importai.substack.com/feed"),
        ("ByteByteGo", "https://blog.bytebytego.com/feed")
    ]
    
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
    for name, feed_url in feeds:
        try:
            req = urllib.request.Request(feed_url, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as resp:
                xml_data = resp.read()
            root = ET.fromstring(xml_data)
            items = root.findall('.//item')
            for item in items[:4]:
                title = item.find('title').text or ""
                link = item.find('link').text or ""
                desc_elem = item.find('description')
                desc = desc_elem.text if desc_elem is not None else ""
                clean_desc = re.sub('<[^<]+?>', '', desc)[:300].strip()
                
                # Filter by category keywords
                title_lower = title.lower()
                desc_lower = clean_desc.lower()
                if filter_keywords:
                    if not any(kw in title_lower or kw in desc_lower for kw in filter_keywords):
                        continue
                
                articles.append({
                    "title": f"{name}: {title}",
                    "description": clean_desc if clean_desc else title,
                    "source": {"name": name},
                    "url": link,
                    "urlToImage": "",
                    "publishedAt": datetime.now(timezone.utc).isoformat(),
                    "type": "newsletter_ai",
                    "_engagement": {"curated_score": 30}
                })
        except Exception as e:
            print(f"  ⚠️ Newsletter RSS fetch error ({name}): {e}")
            
    print(f"✅ TLDR & Newsletters: Found {len(articles)} curated announcements for category='{category}'.")
    return articles


# ─────────────────────────────────────────────────────────────────────────────
# 9b. MEDIUM RSS FEEDS ENGINE
# ─────────────────────────────────────────────────────────────────────────────
def fetch_medium_rss(category="AI & Tech Tools"):
    """
    Fetches tech/AI articles from Medium tag RSS feeds.
    Uses Medium's built-in RSS feeds for tags (no API key needed).
    Feeds: technology, artificial-intelligence, programming, software-engineering, web-development
    """
    signals = CATEGORY_SIGNALS.get(category, CATEGORY_SIGNALS["AI & Tech Tools"])
    filter_keywords = signals.get("hn_keywords", [])
    
    # Medium tag feeds - these are stable and aggregate across all publishers
    tag_feeds = {
        "technology": "https://medium.com/feed/tag/technology",
        "artificial-intelligence": "https://medium.com/feed/tag/artificial-intelligence",
        "machine-learning": "https://medium.com/feed/tag/machine-learning",
        "programming": "https://medium.com/feed/tag/programming",
        "software-engineering": "https://medium.com/feed/tag/software-engineering",
        "web-development": "https://medium.com/feed/tag/web-development",
        "data-science": "https://medium.com/feed/tag/data-science",
    }
    
    # Select relevant feeds based on category
    if category == "AI & Tech Tools":
        selected_feeds = ["artificial-intelligence", "technology", "programming", "machine-learning"]
    elif category == "Tech Gadgets & Inventions":
        selected_feeds = ["technology", "web-development"]
    elif category == "Finance & Tech Economy":
        selected_feeds = ["technology", "data-science"]
    elif category == "Coding & Development Hacks":
        selected_feeds = ["programming", "software-engineering", "web-development"]
    elif category == "Facts & Trivia":
        selected_feeds = ["technology", "programming"]
    else:
        selected_feeds = ["technology", "artificial-intelligence", "programming", "machine-learning"]
    
    print(f"📰 Fetching Medium RSS feeds for category='{category}' (tags: {', '.join(selected_feeds)})")
    articles = []
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
    
    for tag in selected_feeds:
        feed_url = tag_feeds[tag]
        try:
            req = urllib.request.Request(feed_url, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as resp:
                xml_data = resp.read()
            root = ET.fromstring(xml_data)
            items = root.findall('.//item')
            
            for item in items[:10]:  # Top 10 per tag
                title = item.find('title').text or ""
                link = item.find('link').text or ""
                desc_elem = item.find('description')
                desc = desc_elem.text if desc_elem is not None else ""
                clean_desc = re.sub('<[^<]+?>', '', desc)[:300].strip()
                
                # Filter by category keywords
                title_lower = title.lower()
                desc_lower = clean_desc.lower()
                if filter_keywords:
                    if not any(kw in title_lower or kw in desc_lower for kw in filter_keywords):
                        continue
                
                articles.append({
                    "title": f"Medium ({tag}): {title}",
                    "description": clean_desc if clean_desc else title,
                    "source": {"name": f"Medium - {tag}"},
                    "url": link,
                    "urlToImage": "",
                    "publishedAt": datetime.now(timezone.utc).isoformat(),
                    "type": "medium_rss",
                    "_engagement": {"curated_score": 35, "tag": tag}
                })
        except Exception as e:
            print(f"  ⚠️ Medium RSS fetch error ({tag}): {e}")
            
    print(f"✅ Medium RSS: Found {len(articles)} articles for category='{category}'.")
    return articles


# ─────────────────────────────────────────────────────────────────────────────
# 10. UNIFIED TRENDING AGGREGATOR
# ─────────────────────────────────────────────────────────────────────────────
def compute_engagement_score(article):
    """
    Computes a unified engagement score (0-100) from platform-specific signals.
    This replaces the old keyword-only viral scoring.
    """
    eng = article.get("_engagement", {})
    art_type = article.get("type", "")
    
    score = 0.0
    
    if art_type == "youtube_trending":
        views = eng.get("views", 0)
        likes = eng.get("likes", 0)
        like_ratio = eng.get("like_ratio", 0)
        
        # View count tiers
        if views >= 500000: score += 40
        elif views >= 100000: score += 30
        elif views >= 50000: score += 25
        elif views >= 10000: score += 18
        elif views >= 1000: score += 10
        
        # Like ratio bonus
        if like_ratio > 5: score += 15
        elif like_ratio > 3: score += 10
        
        # Comments
        comments = eng.get("comments", 0)
        if comments > 500: score += 15
        elif comments > 100: score += 10
        elif comments > 20: score += 5
    
    elif art_type == "reddit_trending":
        ups = eng.get("upvotes", 0)
        velocity = eng.get("upvote_velocity", 0)
        ratio = eng.get("upvote_ratio", 0.5)
        comments = eng.get("comments", 0)
        
        if velocity > 200: score += 35
        elif velocity > 100: score += 28
        elif velocity > 50: score += 20
        elif velocity > 20: score += 12
        elif velocity > 5: score += 6
        
        if ups > 5000: score += 20
        elif ups > 1000: score += 15
        elif ups > 500: score += 10
        elif ups > 100: score += 5
        
        if ratio > 0.95: score += 10
        elif ratio > 0.90: score += 7
        
        if comments > 200: score += 10
        elif comments > 50: score += 5
    
    elif art_type == "github_trending":
        stars_pd = eng.get("stars_per_day", 0)
        stars = eng.get("stars", 0)
        
        if stars_pd > 500: score += 35
        elif stars_pd > 100: score += 28
        elif stars_pd > 50: score += 20
        elif stars_pd > 10: score += 12
        
        if stars > 10000: score += 20
        elif stars > 5000: score += 15
        elif stars > 1000: score += 10

    elif art_type == "hacker_news":
        pts = eng.get("points", 0)
        comments = eng.get("comments", 0)
        if pts >= 300: score += 40
        elif pts >= 150: score += 30
        elif pts >= 50: score += 20
        else: score += 10
        
        if comments >= 100: score += 15
        elif comments >= 30: score += 10

    elif art_type == "huggingface_trending":
        upvotes = eng.get("upvotes", 0)
        score += 35
        if upvotes >= 50: score += 15
        elif upvotes >= 20: score += 10

    elif art_type == "arxiv_papers":
        score += 30
        title_desc = (article.get("title", "") + " " + article.get("description", "")).lower()
        if any(kw in title_desc for kw in ["quantization", "vram", "memory", "inference", "agent", "benchmark", "cost", "speed"]):
            score += 15

    elif art_type == "newsletter_ai":
        score += 25

    elif art_type == "medium_rss":
        score += 35
        curated = eng.get("curated_score", 30)
        score += min(25, curated)
        # Boost for AI/tech tags
        tag = eng.get("tag", "")
        if tag in ["artificial-intelligence", "machine-learning", "programming", "software-engineering", "data-science"]:
            score += 10

    elif art_type == "google_trends":
        score += 35
        traffic = eng.get("traffic", "N/A").lower()
        if "m" in traffic:
            score += 25
        elif "k" in traffic:
            try:
                num = int(traffic.replace("k+", "").replace(",", "").strip())
                if num >= 100: score += 20
                elif num >= 50: score += 15
                else: score += 10
            except:
                score += 10

    elif art_type == "youtube_outliers":
        outlier = eng.get("outlier_score", 0.0)
        if outlier >= 20.0: score += 45
        elif outlier >= 10.0: score += 35
        elif outlier >= 5.0: score += 25
        else: score += 15
        
        views = eng.get("views", 0)
        if views >= 100000: score += 20
        elif views >= 50000: score += 15
        elif views >= 10000: score += 10
    
    elif art_type in ["huggingface_hub_model", "huggingface_hub_dataset"]:
        likes = eng.get("likes", 0)
        downloads = eng.get("downloads", 0)
        score += 35
        if likes >= 100 or downloads >= 5000: score += 25
        elif likes >= 30 or downloads >= 1000: score += 18
        elif likes >= 10 or downloads >= 200: score += 12
        else: score += 8

    elif art_type in ["tech_news", "tools", "research"]:
        score += 35
        if article.get("urlToImage"):
            score += 8
        title_desc = (article.get("title", "") + " " + article.get("description", "")).lower()
        if any(kw in title_desc for kw in [
            "apple", "google", "microsoft", "nvidia", "meta", "amazon", "openai", "tesla", "tsmc",
            "iphone", "android", "windows", "ai", "security", "privacy", "cyber", "cyberattack",
            "ransomware", "breach", "zero-day", "upgrade", "update", "launch", "feature", "battery",
            "chip", "ceo", "jensen huang", "sam altman", "tim cook", "sundar pichai", "satya nadella",
            "mark zuckerberg", "elon musk", "global", "world", "regulation", "layoffs", "energy",
        ]):
            score += 12

    elif art_type == "trending":
        score += 25
    
    else:
        score += 5
    
    niche_sources = ["reddit_trending", "github_trending", "youtube_outliers", "hacker_news", "huggingface_trending", "huggingface_hub_model", "huggingface_hub_dataset", "arxiv_papers", "medium_rss"]
    if art_type in niche_sources:
        score += TRENDING_NICHE_BIAS * 15
    
    if eng.get("engagement_estimated"):
        score = int(score * 0.4)
    
    # Compute audience-size multiplier for mass-appeal Shorts
    multiplier = compute_audience_reach_multiplier(article)
    article["_audience_reach_multiplier"] = multiplier
    article["_rank_score"] = min(100, max(1, int(score * multiplier)))
    
    return min(100, score)


def compute_audience_reach_multiplier(article: dict) -> float:
    """
    Computes an audience-size multiplier (0.35x - 1.8x) based on consumer appeal.
    Mass-appeal topics (smartphones, everyday apps, consumer AI, high curiosity)
    get boosted. Ultra-niche developer concepts (GGUF, quantizations, checkpoints)
    are strongly de-prioritized to protect YouTube Shorts swipe-away rates.
    """
    title = (article.get("title") or "").lower()
    desc = (article.get("description") or "").lower()
    full_text = f"{title} {desc}"

    # 1. Heavy penalty for ultra-niche ML/dev jargon
    niche_dev_keywords = [
        "gguf", "quantization", "quantized", "q4_k_m", "q8_0", "lora", "qlora",
        "safetensors", "checkpoint", "weights release", "fine-tune", "finetuning",
        "27b", "32b", "70b", "vllm", "sglang", "unsloth", "deepspeed",
        "arxiv", "ablation", "benchmark score", "loss function", "backpropagation",
        "pull request", "merge request", "dockerfile", "kubernetes cluster",
        "spring boot", "speaker diarization", "tokenizer vocabulary"
    ]
    if any(kw in full_text for kw in niche_dev_keywords):
        return 0.35

    multiplier = 1.0

    # 2. Consumer tech, top tech companies & tech CEOs boost
    consumer_brands = [
        "iphone", "android", "apple", "google", "samsung", "microsoft", "windows", "mac", "macbook",
        "whatsapp", "chrome", "instagram", "youtube", "tiktok", "gmail", "netflix",
        "chatgpt", "gemini", "claude", "deepseek", "copilot", "openai", "anthropic",
        "nvidia", "meta", "amazon", "tesla", "spacex", "starlink", "tsmc", "intel", "amd",
        "sam altman", "sundar pichai", "satya nadella", "jensen huang", "tim cook",
        "mark zuckerberg", "elon musk", "dario amodei", "lisa su", "tech ceo",
    ]
    if any(kw in full_text for kw in consumer_brands):
        multiplier += 0.35

    # 3. Everyday hardware, upgrades, cyber attacks & world tech impact
    consumer_hardware = [
        "phone", "smartphone", "battery", "camera", "charger", "charging", "wifi", "bluetooth",
        "screen", "storage", "laptop", "pc", "headphones", "smartwatch", "tv",
        "upgrade", "cyber attack", "cyberattack", "ransomware", "data breach", "zero-day",
        "world impact", "global impact", "regulation", "antitrust", "layoffs", "power grid",
    ]
    if any(kw in full_text for kw in consumer_hardware):
        multiplier += 0.25

    # 4. High-curiosity hook triggers
    curiosity_triggers = [
        "hidden", "secret", "trick", "hack", "stop doing", "don't do", "never do",
        "mistake", "spying", "tracking", "scam", "danger", "privacy", "delete",
        "did you know", "myth", "actually", "insane", "crazy", "shocking", "mind-blowing"
    ]
    if any(kw in full_text for kw in curiosity_triggers):
        multiplier += 0.30

    return min(1.8, multiplier)


# ─────────────────────────────────────────────────────────────────────────────
# SOURCE ROTATION TRACKER
# ─────────────────────────────────────────────────────────────────────────────
import json
import os
from datetime import datetime

ROTATION_STATE_FILE = "data/source_rotation_state.json"

def load_rotation_state():
    """Load source rotation state from file."""
    if not os.path.exists(ROTATION_STATE_FILE):
        return {"source_history": [], "video_count": 0}
    try:
        with open(ROTATION_STATE_FILE, 'r') as f:
            return json.load(f)
    except Exception:
        return {"source_history": [], "video_count": 0}


def save_rotation_state(state):
    """Save source rotation state to file."""
    os.makedirs(os.path.dirname(ROTATION_STATE_FILE), exist_ok=True)
    try:
        with open(ROTATION_STATE_FILE, 'w') as f:
            json.dump(state, f, indent=2)
    except Exception as e:
        print(f"⚠️ Failed to save rotation state: {e}")


def get_source_priority_boost(source_name, rotation_state, window=10):
    """
    Calculate priority boost for a source based on how recently it was used.
    Sources not used recently get higher boost to ensure rotation.
    """
    history = rotation_state.get("source_history", [])
    recent_sources = set()
    
    # Look at last N videos worth of sources
    for entry in history[-(window * 3):]:  # 3 sources per video on average
        if isinstance(entry, dict):
            recent_sources.add(entry.get("source"))
        elif isinstance(entry, str):
            recent_sources.add(entry)
    
    # If source not used recently, give it a boost
    if source_name not in recent_sources:
        return 1.5  # 50% boost for unused sources
    return 1.0


def record_source_usage(source_name, articles_count):
    """Record that a source contributed articles for this video."""
    state = load_rotation_state()
    state["video_count"] = state.get("video_count", 0) + 1
    state["source_history"].append({
        "source": source_name,
        "articles_count": articles_count,
        "timestamp": datetime.now().isoformat(),
        "video_number": state["video_count"]
    })
    # Keep last 100 entries
    if len(state["source_history"]) > 100:
        state["source_history"] = state["source_history"][-100:]
    save_rotation_state(state)


def fetch_general_tech_news(category="AI & Tech Tools"):
    """
    Aggregates broad generic tech news & product updates across major tech publications
    (The Verge, TechCrunch, Ars Technica, Wired, CNET, BleepingComputer, The Hacker News,
    9to5Mac, 9to5Google, XDA, NewsAPI, and Google Tech News RSS for upgrades, cyber attacks,
    world tech impacts, top tech companies, and tech CEOs).
    """
    articles = []
    try:
        from fetch_research_papers import (
            fetch_tech_news,
            fetch_ai_tools,
            fetch_trending_from_newsapi,
            fetch_global_tech_news_google_rss,
        )

        for art in fetch_global_tech_news_google_rss() or []:
            item = dict(art)
            item["type"] = "tech_news"
            articles.append(item)
        for art in fetch_tech_news(hours=48) or []:
            item = dict(art)
            item["type"] = "tech_news"
            articles.append(item)
        for art in fetch_ai_tools(hours=48) or []:
            item = dict(art)
            item["type"] = "tech_news"
            articles.append(item)
        for art in fetch_trending_from_newsapi() or []:
            item = dict(art)
            item["type"] = "tech_news"
            articles.append(item)
    except Exception as e:
        print(f"  ⚠️ General tech news fetch error: {e}")

    # Deduplicate by URL/title while preserving order
    seen = set()
    deduped = []
    for art in articles:
        key = (art.get("url") or art.get("title") or "").strip().lower()
        if key and key not in seen:
            seen.add(key)
            deduped.append(art)
    print(f"✅ General Tech News: Aggregated {len(deduped)} articles across tech sites.")
    return deduped


def fetch_all_trending_signals(target_country="US", category="AI & Tech Tools", sources=None, active_source=None):
    """
    Master aggregator: fetches from all trending sources and returns
    a unified, scored article list ready for the pipeline.
    Filters all sources by the given category.
    
    Implements source rotation to ensure viewer freshness - each source
    gets periodic representation based on priority order.
    
    Args:
        target_country: Target country for geo-specific trends
        category: Category to filter by
        sources: List of sources to fetch from. Options: "github", "medium", "huggingface_hub"
                Defaults to config.TRENDING_SOURCES or all sources if not specified.
        active_source: Specific source to prioritize for this run (e.g. in sequential rotation)
    """
    from config import TRENDING_SOURCES as DEFAULT_SOURCES, SOURCE_ROTATION_ENABLED, MIN_ARTICLES_PER_SOURCE, SOURCE_ROTATION_WINDOW
    if sources is None:
        sources = list(DEFAULT_SOURCES)
    else:
        sources = list(sources)
        
    # Define source fetchers across broad generic tech publications and platforms
    source_fetchers = [
        ("tech_news", lambda: fetch_general_tech_news(category)),
        ("google_trends", lambda: fetch_google_trending_tech(target_country, category)),
        ("hackernews", lambda: fetch_hacker_news_trending(category)),
        ("youtube", lambda: fetch_youtube_trending_shorts(target_country, category)),
        ("youtube_outliers", lambda: fetch_youtube_outlier_trends(target_country, category)),
        ("youtube_popular", lambda: fetch_youtube_most_popular(target_country, category)),
        ("reddit", lambda: fetch_reddit_hot_ai(category)),
        ("github", lambda: fetch_github_trending_ai(category)),
        ("medium", lambda: fetch_medium_rss(category)),
        ("huggingface_hub", lambda: fetch_huggingface_hub_trending(category)),
        ("arxiv", lambda: fetch_arxiv_ai_papers(category)),
        ("huggingface", lambda: fetch_huggingface_trending(category)),
    ]
    available_source_names = {name for name, _ in source_fetchers}

    # If active_source is provided (and not 'all'/'auto'), reorder so active_source is queried first
    if active_source and active_source.lower() not in ("all", "auto"):
        active_norm = active_source.lower()
        if active_norm in sources:
            sources.remove(active_norm)
            sources.insert(0, active_norm)
        elif active_norm in available_source_names:
            sources.insert(0, active_norm)
    
    rotation_state = load_rotation_state() if SOURCE_ROTATION_ENABLED else {"source_history": [], "video_count": 0}
    print(f"\n🔥 === TRENDING ENGINE: Fetching Multi-Platform Signals for region={target_country}, category='{category}', sources={sources} (active_source={active_source}) === 🔥")
    if SOURCE_ROTATION_ENABLED:
        print(f"🔄 Source Rotation: ENABLED (window={SOURCE_ROTATION_WINDOW}, min_per_source={MIN_ARTICLES_PER_SOURCE})")

    all_articles = []
    source_stats = {}
    
    # Fetch from each enabled source in priority order
    for source_name, fetcher in source_fetchers:
        if source_name not in sources:
            continue
            
        priority_boost = get_source_priority_boost(source_name, rotation_state, SOURCE_ROTATION_WINDOW)
        if active_source and source_name == active_source.lower():
            priority_boost = max(priority_boost, 2.5)  # Enforce decisive boost for sequential active source
        print(f"  📡 Fetching from {source_name} (priority_boost={priority_boost:.1f}x)...")
        
        try:
            articles = fetcher()
            if not articles:
                articles = []
            source_stats[source_name] = len(articles)
            
            # Apply priority boost to engagement scores
            for art in articles:
                art["_source_priority_boost"] = priority_boost
                art["_source_name"] = source_name
            
            all_articles.extend(articles)
            print(f"    ✅ {source_name}: {len(articles)} articles")
        except Exception as e:
            print(f"    ⚠️ {source_name} fetch failed: {e}")
            source_stats[source_name] = 0
    
    # Apply priority boost and audience-reach weighting to engagement scores
    for art in all_articles:
        boost = art.pop("_source_priority_boost", 1.0)
        base_score = art.get("_engagement_score")
        if base_score is None:
            base_score = compute_engagement_score(art)
        boosted_eng = min(100, int(base_score * boost))
        art["_engagement_score"] = boosted_eng
        
        # Audience reach multiplier boosts consumer/viral tech and penalizes ultra-niche dev topics
        reach_mult = compute_audience_reach_multiplier(art)
        art["_audience_reach_multiplier"] = reach_mult
        art["_rank_score"] = min(150, max(1, int(boosted_eng * reach_mult)))
    
    # Sort by audience-reach-weighted rank score (ensures mass-appeal candidates top the list)
    all_articles.sort(key=lambda x: x.get("_rank_score", x.get("_engagement_score", 0)), reverse=True)
    
    # Record source usage for rotation tracking
    if SOURCE_ROTATION_ENABLED:
        for source_name, count in source_stats.items():
            if count > 0:
                record_source_usage(source_name, count)
    
    # Print summary
    print(f"\n📊 Trending Engine Summary: {len(all_articles)} total signals")
    for source_name, fetcher in source_fetchers:
        if source_name in source_stats:
            count = source_stats[source_name]
            boost = get_source_priority_boost(source_name, rotation_state, SOURCE_ROTATION_WINDOW)
            status = "✅" if count > 0 else "⚠️"
            print(f"   {status} {source_name}: {count} articles (boost: {boost:.1f}x)")
    
    if all_articles:
        top = all_articles[0]
        print(f"   🏆 Top Signal: '{top['title'][:60]}...' (Score: {top.get('_engagement_score', 0)}, Source: {top.get('_source_name', 'unknown')})")
    
    return all_articles
