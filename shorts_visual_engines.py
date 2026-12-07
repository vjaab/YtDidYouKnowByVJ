# -*- coding: utf-8 -*-
"""
shorts_visual_engines.py — Adapters for:
  1. Agnes Video Generator (lcy362/agnes-video-generator / Agnes AI API)
     Generates 4-12s 720p watermark-free AI video clips from text/image prompts with no local GPU.
  2. MoneyPrinterTurbo (harry0703/MoneyPrinterTurbo)
     - Native CPU vertical (9:16) scene-split stock video fetcher (Pexels + Pixabay)
     - Optional FastAPI bridge to a running MoneyPrinterTurbo server for full CPU MP4 rendering.
"""

import os
import re
import time
import shutil
import subprocess
import requests
from typing import Any, Dict, List, Optional, Set, Tuple

from config import (
    AGNES_API_KEY,
    AGNES_API_BASE_URL,
    AGNES_VIDEO_MODEL,
    AGNES_LOCAL_URL,
    ENABLE_AGNES_VIDEO_GEN,
    ENABLE_MONEYPRINTER_TURBO,
    MONEYPRINTER_API_URL,
    OUTPUT_DIR,
)

_USED_MPT_VIDEO_URLS: Set[str] = set()


# ─────────────────────────────────────────────────────────────────────────────
# 1. AGNES VIDEO GENERATOR (lcy362/agnes-video-generator)
# ─────────────────────────────────────────────────────────────────────────────
def is_agnes_configured() -> bool:
    """Return True if Agnes Video Generator is enabled and has an API key or local URL."""
    if not ENABLE_AGNES_VIDEO_GEN:
        return False
    return bool(AGNES_API_KEY or AGNES_LOCAL_URL)


def generate_agnes_video_clip(
    prompt: str,
    output_path: str,
    duration_sec: int = 5,
    aspect_ratio: str = "9:16",
    image_path: Optional[str] = None,
    poll_timeout_sec: int = 180,
) -> Optional[str]:
    """
    Generate a 4-12s 720p watermark-free video clip via Agnes Video Generator
    (lcy362/agnes-video-generator local server or Agnes AI API).

    Returns `output_path` on success, or `None` if not configured / failed.
    """
    if not is_agnes_configured():
        return None

    clamped_duration = max(4, min(12, int(round(duration_sec))))
    headers = {"Content-Type": "application/json"}
    if AGNES_API_KEY:
        headers["Authorization"] = f"Bearer {AGNES_API_KEY}"

    base_url = (AGNES_LOCAL_URL or AGNES_API_BASE_URL).rstrip("/")
    submit_url = f"{base_url}/videos"

    payload: Dict[str, Any] = {
        "model": AGNES_VIDEO_MODEL,
        "prompt": prompt,
        "duration": clamped_duration,
        "aspect_ratio": aspect_ratio,
        "resolution": "720p",
    }
    if image_path and os.path.exists(image_path):
        import base64

        with open(image_path, "rb") as img_f:
            payload["image_base64"] = base64.b64encode(img_f.read()).decode("utf-8")

    try:
        print(f"🎬 [Agnes Video] Submitting {clamped_duration}s {aspect_ratio} clip ({AGNES_VIDEO_MODEL})...")
        resp = requests.post(submit_url, json=payload, headers=headers, timeout=30)
        if resp.status_code not in (200, 201, 202):
            print(f"  ⚠️ [Agnes Video] Submit failed ({resp.status_code}): {resp.text[:200]}")
            return None

        data = resp.json()
        # Support immediate URL or async task polling
        video_url = data.get("url") or data.get("video_url")
        video_id = data.get("video_id") or data.get("task_id") or data.get("id")

        if not video_url and video_id:
            status_url = f"{base_url}/agnesapi?video_id={video_id}&model_name={AGNES_VIDEO_MODEL}"
            deadline = time.time() + poll_timeout_sec
            while time.time() < deadline:
                time.sleep(5)
                s_resp = requests.get(status_url, headers=headers, timeout=20)
                if s_resp.status_code != 200:
                    continue
                s_data = s_resp.json()
                status = str(s_data.get("status", "")).lower()
                if status in ("completed", "succeeded", "success", "done"):
                    video_url = s_data.get("url") or s_data.get("video_url")
                    break
                if status in ("failed", "error", "canceled"):
                    print(f"  ⚠️ [Agnes Video] Task {video_id} failed: {s_data}")
                    return None

        if not video_url:
            print("  ⚠️ [Agnes Video] Timed out or returned no video URL.")
            return None

        dl = requests.get(video_url, stream=True, timeout=60)
        if dl.status_code != 200:
            print(f"  ⚠️ [Agnes Video] Download failed ({dl.status_code}).")
            return None

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "wb") as f:
            for chunk_bytes in dl.iter_content(chunk_size=65536):
                if chunk_bytes:
                    f.write(chunk_bytes)

        if os.path.exists(output_path) and os.path.getsize(output_path) > 10_000:
            print(f"  ✅ [Agnes Video] Saved 720p clip → {output_path}")
            return output_path
        return None
    except Exception as exc:
        print(f"  ⚠️ [Agnes Video] Generation failed: {exc}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# 2. MONEYPRINTERTURBO (harry0703/MoneyPrinterTurbo)
# ─────────────────────────────────────────────────────────────────────────────
def extract_moneyprinter_scene_terms(chunk_text: str, topic_context: str = "", max_terms: int = 3) -> List[str]:
    """
    MoneyPrinterTurbo-style scene keyword extractor:
    Splits a spoken chunk into short, visual 2-3 word search terms suitable for
    vertical Pexels/Pixabay stock video queries.
    """
    stopwords = {
        "the", "and", "for", "that", "this", "with", "from", "your", "have", "will",
        "just", "into", "about", "they", "what", "when", "where", "which", "their",
        "there", "here", "been", "being", "than", "then", "also", "more", "most",
        "very", "some", "only", "over", "such", "make", "made", "does", "dont",
        "cant", "wont", "youre", "theyre", "thats", "heres", "actually", "literally",
    }
    raw_words = re.findall(r"[a-zA-Z0-9]+", f"{chunk_text} {topic_context}".lower())
    clean = [w for w in raw_words if len(w) > 2 and w not in stopwords]

    terms: List[str] = []
    if len(clean) >= 2:
        terms.append(f"{clean[0]} {clean[1]}")
    if len(clean) >= 4:
        terms.append(f"{clean[2]} {clean[3]}")
    if clean:
        terms.append(f"{clean[0]} technology")
    if not terms:
        terms.append("futuristic technology")
    return list(dict.fromkeys(terms))[:max_terms]


def _pick_best_vertical_pexels_video(
    query: str,
    min_duration: float,
    pexels_api_key: str,
) -> Optional[Tuple[str, str]]:
    """Query Pexels vertical (portrait) videos and return (download_url, label)."""
    if not pexels_api_key:
        return None
    try:
        resp = requests.get(
            "https://api.pexels.com/videos/search",
            headers={"Authorization": pexels_api_key},
            params={"query": query, "orientation": "portrait", "per_page": 8},
            timeout=15,
        )
        if resp.status_code != 200:
            return None
        videos = resp.json().get("videos", [])
        for vid in videos:
            if vid.get("duration", 0) < max(2, int(min_duration)):
                continue
            files = sorted(
                vid.get("video_files", []),
                key=lambda f: (
                    1 if (f.get("height", 0) > f.get("width", 0)) else 0,
                    1 if (720 <= f.get("width", 0) <= 1080 and f.get("height", 0) <= 1920) else 0,
                    -abs(1080 - f.get("width", 0)),
                ),
                reverse=True,
            )
            for vf in files:
                link = vf.get("link")
                w, h = vf.get("width", 0), vf.get("height", 0)
                if link and link not in _USED_MPT_VIDEO_URLS and w >= 720 and h >= w:
                    _USED_MPT_VIDEO_URLS.add(link)
                    return link, f"Pexels portrait '{query}'"
    except Exception as exc:
        print(f"  ⚠️ [MoneyPrinterTurbo/Pexels] Search failed for '{query}': {exc}")
    return None


def _pick_best_vertical_pixabay_video(
    query: str,
    min_duration: float,
    pixabay_api_key: str,
) -> Optional[Tuple[str, str]]:
    """Query Pixabay videos and return (download_url, label)."""
    if not pixabay_api_key:
        return None
    try:
        resp = requests.get(
            "https://pixabay.com/api/videos/",
            params={"key": pixabay_api_key, "q": query, "per_page": 8},
            timeout=15,
        )
        if resp.status_code != 200:
            return None
        for hit in resp.json().get("hits", []):
            if hit.get("duration", 0) < max(2, int(min_duration)):
                continue
            vids = hit.get("videos", {})
            for tier in ("large", "medium", "small"):
                cand = vids.get(tier, {})
                link = cand.get("url")
                if link and link not in _USED_MPT_VIDEO_URLS:
                    _USED_MPT_VIDEO_URLS.add(link)
                    return link, f"Pixabay '{query}'"
    except Exception as exc:
        print(f"  ⚠️ [MoneyPrinterTurbo/Pixabay] Search failed for '{query}': {exc}")
    return None


def _resolve_ffmpeg_bin() -> Optional[str]:
    """Resolve an available ffmpeg executable (PATH or imageio_ffmpeg)."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        return ffmpeg_bin
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _sanitize_video_streams(mp4_path: str) -> bool:
    """
    Losslessly remux an MP4 keeping only the primary video stream (-map 0:v:0 -dn -sn -an)
    to strip QuickTime timecode (tmcd) data tracks and FFmpeg 7 'Stream group' headers
    that crash MoviePy's ffmpeg_parse_infos().
    """
    ffmpeg_bin = _resolve_ffmpeg_bin()
    if not ffmpeg_bin or not os.path.exists(mp4_path):
        return False
    tmp_path = f"{mp4_path}.clean.mp4"
    try:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i", mp4_path,
                "-map", "0:v:0",
                "-c:v", "copy",
                "-dn", "-sn", "-an",
                "-movflags", "+faststart",
                tmp_path,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
        if proc.returncode == 0 and os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 10_000:
            os.replace(tmp_path, mp4_path)
            return True
    except Exception:
        pass
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    return False


def _download_stock_video_file(video_url: str, dest_path: str) -> bool:
    """Stream a stock video URL to dest_path. Returns True if non-trivial MP4 written."""
    try:
        dl = requests.get(video_url, stream=True, timeout=45)
        if dl.status_code != 200:
            return False
        os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
        with open(dest_path, "wb") as f:
            for b in dl.iter_content(chunk_size=65536):
                if b:
                    f.write(b)
        if os.path.exists(dest_path) and os.path.getsize(dest_path) > 10_000:
            _sanitize_video_streams(dest_path)
            return True
        return False
    except Exception as exc:
        print(f"  ⚠️ [MoneyPrinterTurbo] Video download failed: {exc}")
        return False


def _stitch_ab_vertical_clips(
    clip_a_path: str,
    clip_b_path: str,
    output_path: str,
    total_duration: float,
) -> Optional[str]:
    """
    Create an A/B mid-scene cut by trimming clip_a and clip_b to half the scene
    duration each, normalizing to 1080x1920 30fps yuv420p, and concatenating with
    -movflags +faststart for smooth mobile playback.
    """
    ffmpeg_bin = _resolve_ffmpeg_bin()
    if not ffmpeg_bin:
        return None

    half_a = round(max(1.0, total_duration / 2.0), 3)
    half_b = round(max(1.0, total_duration - half_a), 3)
    scale_crop = (
        "scale=1080:1920:force_original_aspect_ratio=increase,"
        "crop=1080:1920,fps=30,setsar=1"
    )
    filter_complex = (
        f"[0:v]trim=0:{half_a},setpts=PTS-STARTPTS,{scale_crop}[va];"
        f"[1:v]trim=0:{half_b},setpts=PTS-STARTPTS,{scale_crop}[vb];"
        f"[va][vb]concat=n=2:v=1:a=0[vout]"
    )

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i", clip_a_path,
        "-i", clip_b_path,
        "-filter_complex", filter_complex,
        "-map", "[vout]",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-an",
        output_path,
    ]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=90,
        )
        if proc.returncode == 0 and os.path.exists(output_path) and os.path.getsize(output_path) > 10_000:
            return output_path
    except Exception as exc:
        print(f"  ⚠️ [MoneyPrinterTurbo] A/B stitch failed: {exc}")
    return None


def fetch_moneyprinter_vertical_clip(
    chunk_text: str,
    output_path: str,
    duration_sec: float = 3.0,
    topic_context: str = "",
    ab_split: bool = True,
) -> Tuple[Optional[str], Optional[str]]:
    """
    MoneyPrinterTurbo-style CPU vertical stock video fetcher.
    Extracts scene search terms and downloads deduplicated 9:16 Pexels/Pixabay MP4s.
    For scenes >= 3.5s (when ab_split is enabled), fetches two distinct clips and
    applies an A/B mid-scene cut for higher visual retention.
    Returns (output_path, source_label) or (None, None).
    """
    if not ENABLE_MONEYPRINTER_TURBO:
        return None, None

    pexels_key = os.getenv("PEXELS_API_KEY", "")
    pixabay_key = os.getenv("PIXABAY_API_KEY", "")
    if not pexels_key and not pixabay_key:
        return None, None

    enable_ab = (
        ab_split
        and duration_sec >= 3.5
        and os.getenv("ENABLE_AB_STOCK_SPLIT", "1").strip().lower() in ("1", "true", "yes")
    )
    target_clips = 2 if enable_ab else 1
    min_clip_dur = max(1.5, duration_sec / 2.0) if enable_ab else duration_sec

    terms = extract_moneyprinter_scene_terms(chunk_text, topic_context=topic_context)
    downloaded: List[Tuple[str, str]] = []
    temp_files: List[str] = []

    try:
        for term in terms:
            while len(downloaded) < target_clips:
                match = _pick_best_vertical_pexels_video(term, min_clip_dur, pexels_key)
                if not match:
                    match = _pick_best_vertical_pixabay_video(term, min_clip_dur, pixabay_key)
                if not match:
                    break

                video_url, label = match
                dest = (
                    output_path
                    if target_clips == 1
                    else f"{output_path}.ab_{len(downloaded)}.mp4"
                )
                if _download_stock_video_file(video_url, dest):
                    downloaded.append((dest, label))
                    if dest != output_path:
                        temp_files.append(dest)
                else:
                    break
            if len(downloaded) >= target_clips:
                break

        if not downloaded:
            return None, None

        if len(downloaded) == 2:
            (path_a, label_a), (path_b, label_b) = downloaded
            stitched = _stitch_ab_vertical_clips(path_a, path_b, output_path, duration_sec)
            if stitched:
                print(
                    f"  ✅ [MoneyPrinterTurbo] Created A/B mid-scene stock cut "
                    f"({label_a} + {label_b}) → {output_path}"
                )
                return output_path, f"MoneyPrinterTurbo A/B ({label_a} + {label_b})"
            # Fallback to Clip A if FFmpeg stitching failed
            shutil.move(path_a, output_path)
            if path_a in temp_files:
                temp_files.remove(path_a)
            print(f"  ✅ [MoneyPrinterTurbo] Downloaded vertical stock video ({label_a}) → {output_path}")
            return output_path, f"MoneyPrinterTurbo ({label_a})"

        path_a, label_a = downloaded[0]
        if path_a != output_path:
            shutil.move(path_a, output_path)
            if path_a in temp_files:
                temp_files.remove(path_a)
        print(f"  ✅ [MoneyPrinterTurbo] Downloaded vertical stock video ({label_a}) → {output_path}")
        return output_path, f"MoneyPrinterTurbo ({label_a})"
    finally:
        for tf in temp_files:
            if os.path.exists(tf):
                try:
                    os.remove(tf)
                except OSError:
                    pass


def render_shorts_via_moneyprinter_api(
    script_json: Dict[str, Any],
    output_path: Optional[str] = None,
    poll_timeout_sec: int = 300,
) -> Optional[str]:
    """
    Optional bridge to a running MoneyPrinterTurbo FastAPI server (MONEYPRINTER_API_URL)
    for CPU-only 9:16 MP4 rendering. Returns output_path on success, else None.
    """
    if not ENABLE_MONEYPRINTER_TURBO or not MONEYPRINTER_API_URL:
        return None

    base_url = MONEYPRINTER_API_URL.rstrip("/")
    title = script_json.get("title", "Tech Update")
    script_text = script_json.get("script", "")
    if not script_text:
        return None

    if output_path is None:
        output_path = os.path.join(OUTPUT_DIR, f"mpt_short_{int(time.time())}.mp4")

    payload = {
        "video_subject": title,
        "video_script": script_text,
        "video_terms": ", ".join(script_json.get("keywords", [])[:5]) or title,
        "video_aspect": "9:16",
        "video_concat_mode": "random",
        "video_clip_duration": 3,
        "video_count": 1,
        "video_source": "pexels",
        "subtitle_enabled": True,
    }

    try:
        print(f"🖨️ [MoneyPrinterTurbo API] Submitting 9:16 CPU render to {base_url}...")
        resp = requests.post(f"{base_url}/api/v1/videos", json=payload, timeout=30)
        if resp.status_code not in (200, 201, 202):
            print(f"  ⚠️ [MoneyPrinterTurbo API] Submit failed ({resp.status_code}): {resp.text[:200]}")
            return None

        task_id = (resp.json().get("data") or {}).get("task_id") or resp.json().get("task_id")
        if not task_id:
            return None

        deadline = time.time() + poll_timeout_sec
        video_url = None
        while time.time() < deadline:
            time.sleep(5)
            st = requests.get(f"{base_url}/api/v1/tasks/{task_id}", timeout=20)
            if st.status_code != 200:
                continue
            data = st.json().get("data") or st.json()
            state = data.get("state")
            videos = data.get("videos") or []
            if state == 1 and videos:
                video_url = videos[0]
                break
            if state == -1:
                print(f"  ⚠️ [MoneyPrinterTurbo API] Task {task_id} failed.")
                return None

        if not video_url:
            return None

        if os.path.exists(video_url):
            shutil.copyfile(video_url, output_path)
        else:
            full_url = video_url if video_url.startswith("http") else f"{base_url}/{video_url.lstrip('/')}"
            dl = requests.get(full_url, stream=True, timeout=60)
            if dl.status_code != 200:
                return None
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            with open(output_path, "wb") as f:
                for b in dl.iter_content(chunk_size=65536):
                    if b:
                        f.write(b)

        if os.path.exists(output_path) and os.path.getsize(output_path) > 10_000:
            print(f"  ✅ [MoneyPrinterTurbo API] Rendered 9:16 MP4 → {output_path}")
            return output_path
        return None
    except Exception as exc:
        print(f"  ⚠️ [MoneyPrinterTurbo API] Failed: {exc}")
        return None
