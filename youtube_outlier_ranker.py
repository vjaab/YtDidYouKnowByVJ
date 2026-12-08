# -*- coding: utf-8 -*-
"""
youtube_outlier_ranker.py — YouTube Tech Shorts Outlier & Momentum Ranker.

Uses YouTube Data API v3 (YOUTUBE_DATA_API_KEY) to find recent (72h) tech/AI
Shorts outperforming baseline velocity (views/hour), caches results for 6 hours
to stay well within free quota, and boosts matching news candidates in main.py.
"""

import json
import os
import re
import statistics
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import requests

CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "yt_outlier_cache.json")
CACHE_TTL_SEC = 6 * 3600  # 6 hours

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "your", "have", "will",
    "just", "new", "how", "why", "what", "when", "into", "over", "more", "about",
    "they", "their", "been", "being", "than", "then", "also", "here", "there",
    "shorts", "short", "video", "youtube", "update", "news", "today", "2025",
    "2026", "tech", "explained", "breaking", "viral", "watch", "must", "know",
}


def _extract_keywords(text: str) -> List[str]:
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9\.\-\+]{1,24}", (text or "").lower())
    return [t for t in tokens if len(t) >= 3 and t not in _STOPWORDS]


def _cache_path_for(video_duration: str = "short") -> str:
    safe = re.sub(r"[^a-z0-9_]+", "", (video_duration or "short").lower()) or "short"
    if safe == "short":
        return CACHE_PATH
    return os.path.join(os.path.dirname(CACHE_PATH), f"yt_outlier_cache_{safe}.json")


def _load_cache(video_duration: str = "short") -> Optional[List[Dict[str, Any]]]:
    try:
        path = _cache_path_for(video_duration)
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if time.time() - float(data.get("ts", 0)) <= CACHE_TTL_SEC:
            return data.get("outliers") or []
    except Exception:
        pass
    return None


def _save_cache(outliers: List[Dict[str, Any]], video_duration: str = "short") -> None:
    try:
        path = _cache_path_for(video_duration)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"ts": time.time(), "outliers": outliers}, f, indent=2)
    except Exception:
        pass


def fetch_youtube_tech_outliers(
    api_key: Optional[str] = None,
    lookback_hours: int = 72,
    max_results: int = 15,
    use_cache: bool = True,
    video_duration: str = "short",
) -> List[Dict[str, Any]]:
    """
    Fetch recent high-velocity tech/AI YouTube videos ('short' for Shorts, 'medium'
    for 4-20m longform) and compute outlier ratios (velocity = views / age_hours).
    """
    if use_cache:
        cached = _load_cache(video_duration=video_duration)
        if cached is not None:
            return cached

    key = (api_key or os.getenv("YOUTUBE_DATA_API_KEY", "")).strip()
    if not key:
        return []

    published_after = (
        datetime.now(timezone.utc) - timedelta(hours=lookback_hours)
    ).strftime("%Y-%m-%dT%H:%M:%SZ")

    try:
        search_resp = requests.get(
            "https://www.googleapis.com/youtube/v3/search",
            params={
                "part": "id",
                "q": "AI news OR tech update OR OpenAI OR Apple OR Nvidia OR cybersecurity",
                "type": "video",
                "videoDuration": video_duration,
                "order": "viewCount",
                "publishedAfter": published_after,
                "relevanceLanguage": "en",
                "maxResults": max_results,
                "key": key,
            },
            timeout=15,
        )
        if search_resp.status_code != 200:
            return []
        video_ids = [
            item.get("id", {}).get("videoId")
            for item in search_resp.json().get("items", [])
            if item.get("id", {}).get("videoId")
        ]
        if not video_ids:
            return []

        stats_resp = requests.get(
            "https://www.googleapis.com/youtube/v3/videos",
            params={
                "part": "snippet,statistics",
                "id": ",".join(video_ids),
                "key": key,
            },
            timeout=15,
        )
        if stats_resp.status_code != 200:
            return []

        now_utc = datetime.now(timezone.utc)
        rows: List[Dict[str, Any]] = []
        for item in stats_resp.json().get("items", []):
            snippet = item.get("snippet", {})
            stats = item.get("statistics", {})
            title = str(snippet.get("title", "")).strip()
            views = int(stats.get("viewCount", 0) or 0)
            pub_str = snippet.get("publishedAt", "")
            age_hours = 24.0
            if pub_str:
                try:
                    pub_dt = datetime.fromisoformat(pub_str.replace("Z", "+00:00"))
                    age_hours = max(1.0, (now_utc - pub_dt).total_seconds() / 3600.0)
                except Exception:
                    pass
            velocity = views / age_hours
            rows.append(
                {
                    "video_id": item.get("id", ""),
                    "title": title,
                    "channel": snippet.get("channelTitle", ""),
                    "views": views,
                    "age_hours": round(age_hours, 1),
                    "velocity": round(velocity, 1),
                    "keywords": _extract_keywords(title),
                }
            )

        if not rows:
            return []

        median_vel = max(1.0, statistics.median(r["velocity"] for r in rows))
        for r in rows:
            r["outlier_ratio"] = round(r["velocity"] / median_vel, 2)

        rows.sort(key=lambda r: r["velocity"], reverse=True)
        top_outliers = rows[:10]
        if use_cache:
            _save_cache(top_outliers, video_duration=video_duration)
        return top_outliers
    except Exception as exc:
        print(f"⚠️ [YouTube Outliers] Fetch failed (non-fatal): {exc}")
        return []


def boost_articles_with_youtube_outliers(
    articles: List[Dict[str, Any]],
    outliers: Optional[List[Dict[str, Any]]] = None,
    video_duration: str = "short",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Boost candidate articles that match surging YouTube Tech outliers.
    Returns (re-ranked articles, outliers used).
    """
    if not articles:
        return articles, []

    active_outliers = (
        outliers
        if outliers is not None
        else fetch_youtube_tech_outliers(video_duration=video_duration)
    )
    if not active_outliers:
        return articles, []

    # Build weighted keyword map from top outliers
    kw_weights: Dict[str, float] = {}
    kw_source_title: Dict[str, str] = {}
    for out in active_outliers:
        ratio = max(1.0, float(out.get("outlier_ratio", 1.0)))
        weight = min(15.0, 5.0 * ratio)
        for kw in set(out.get("keywords") or _extract_keywords(out.get("title", ""))):
            if weight > kw_weights.get(kw, 0.0):
                kw_weights[kw] = weight
                kw_source_title[kw] = out.get("title", "")

    for art in articles:
        text = f"{art.get('title', '')} {art.get('description', '')}"
        art_kws = set(_extract_keywords(text))
        matched = [kw for kw in art_kws if kw in kw_weights]
        if matched:
            boost = round(min(35.0, sum(kw_weights[kw] for kw in matched)), 2)
            base = float(art.get("_rank_score", art.get("_engagement_score", 0)) or 0)
            art["_outlier_boost"] = boost
            art["_rank_score"] = base + boost
            art["_youtube_outlier_keywords"] = sorted(matched)[:5]
            best_kw = max(matched, key=lambda k: kw_weights[k])
            art["_youtube_outlier_match"] = kw_source_title.get(best_kw, "")

    articles.sort(
        key=lambda x: x.get("_rank_score", x.get("_engagement_score", 0)),
        reverse=True,
    )
    return articles, active_outliers


def build_outlier_prompt_hint(
    outliers: List[Dict[str, Any]],
    limit: int = 3,
    format_label: str = "SHORTS",
) -> str:
    """Build a concise prompt hint listing the top surging YouTube Tech topics."""
    if not outliers:
        return ""
    lines = []
    for o in outliers[:limit]:
        title = o.get("title", "")
        ratio = o.get("outlier_ratio", 1.0)
        views = int(o.get("views", 0) or 0)
        if title:
            lines.append(f"- {title} ({views:,} views, {ratio}x baseline velocity)")
    if not lines:
        return ""
    return (
        f"\n\nLIVE YOUTUBE {format_label.upper()} OUTLIER MOMENTUM (prefer candidate articles aligned with these surging viewer interests):\n"
        + "\n".join(lines)
        + "\n"
    )
