"""Unit tests for Agnes Video Generator and MoneyPrinterTurbo Shorts adapters."""
import os
import sys
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import shorts_visual_engines as sve


def test_extract_moneyprinter_scene_terms():
    terms = sve.extract_moneyprinter_scene_terms(
        "Apple just shipped a massive battery privacy upgrade for iPhone",
        topic_context="iOS update",
    )
    assert len(terms) >= 1
    assert any("apple" in t or "battery" in t or "privacy" in t for t in terms)


def test_generate_agnes_video_clip_async_poll(tmp_path):
    out_mp4 = tmp_path / "agnes_clip.mp4"

    submit_resp = MagicMock(status_code=200)
    submit_resp.json.return_value = {"video_id": "vid_123"}

    poll_resp = MagicMock(status_code=200)
    poll_resp.json.return_value = {"status": "completed", "url": "https://cdn.agnes.test/clip.mp4"}

    dl_resp = MagicMock(status_code=200)
    dl_resp.iter_content.return_value = [b"0" * 16384]

    with patch.object(sve, "ENABLE_AGNES_VIDEO_GEN", True), \
         patch.object(sve, "AGNES_API_KEY", "test-agnes-key"), \
         patch.object(sve.time, "sleep", return_value=None), \
         patch.object(sve.requests, "post", return_value=submit_resp), \
         patch.object(sve.requests, "get", side_effect=[poll_resp, dl_resp]):
        res = sve.generate_agnes_video_clip("Neon data center flythrough", str(out_mp4), duration_sec=6)

    assert res == str(out_mp4)
    assert out_mp4.exists() and out_mp4.stat().st_size > 10_000


def test_fetch_moneyprinter_vertical_clip_pexels(tmp_path):
    out_mp4 = tmp_path / "mpt_clip.mp4"
    sve._USED_MPT_VIDEO_URLS.clear()

    search_resp = MagicMock(status_code=200)
    search_resp.json.return_value = {
        "videos": [
            {
                "duration": 6,
                "video_files": [
                    {"width": 1080, "height": 1920, "link": "https://pexels.test/vertical_1.mp4"},
                    {"width": 1920, "height": 1080, "link": "https://pexels.test/landscape_1.mp4"},
                ],
            }
        ]
    }
    dl_resp = MagicMock(status_code=200)
    dl_resp.iter_content.return_value = [b"1" * 16384]

    with patch.dict(os.environ, {"PEXELS_API_KEY": "mock-pexels-key"}), \
         patch.object(sve, "ENABLE_MONEYPRINTER_TURBO", True), \
         patch.object(sve.requests, "get", side_effect=[search_resp, dl_resp]):
        path, source = sve.fetch_moneyprinter_vertical_clip(
            "Cybersecurity hackers breached cloud servers",
            str(out_mp4),
            duration_sec=3.0,
        )

    assert path == str(out_mp4)
    assert source and "MoneyPrinterTurbo" in source
    assert out_mp4.exists() and out_mp4.stat().st_size > 10_000


def test_render_shorts_via_moneyprinter_api(tmp_path):
    out_mp4 = tmp_path / "mpt_final.mp4"

    submit_resp = MagicMock(status_code=200)
    submit_resp.json.return_value = {"data": {"task_id": "task_99"}}

    poll_resp = MagicMock(status_code=200)
    poll_resp.json.return_value = {"data": {"state": 1, "videos": ["https://mpt.local/out.mp4"]}}

    dl_resp = MagicMock(status_code=200)
    dl_resp.iter_content.return_value = [b"2" * 16384]

    with patch.object(sve, "ENABLE_MONEYPRINTER_TURBO", True), \
         patch.object(sve, "MONEYPRINTER_API_URL", "http://localhost:8080"), \
         patch.object(sve.time, "sleep", return_value=None), \
         patch.object(sve.requests, "post", return_value=submit_resp), \
         patch.object(sve.requests, "get", side_effect=[poll_resp, dl_resp]):
        res = sve.render_shorts_via_moneyprinter_api(
            {"title": "Cyber Alert", "script": "Update your phone right now.", "keywords": ["cyber", "phone"]},
            output_path=str(out_mp4),
        )

    assert res == str(out_mp4)
    assert out_mp4.exists() and out_mp4.stat().st_size > 10_000


def test_pexels_fetcher_uses_agnes_then_moneyprinter_on_veo_failure(tmp_path):
    import pexels_fetcher as pf

    fake_clip = tmp_path / "clip.mp4"
    fake_clip.write_bytes(b"3" * 16384)
    chunk = {"chunk_id": 2, "text": "Quantum chips break speed records", "duration": 4.0}

    with patch.object(pf, "generate_premium_prompt_via_gemini", return_value="cinematic quantum chip"), \
         patch.object(pf, "_generate_veo_video", return_value=None), \
         patch.object(sve, "generate_agnes_video_clip", return_value=str(fake_clip)):
        res = pf.fetch_chunk_visual(dict(chunk), {}, topic_context="Quantum chips", visual_mode="veo_concept")
        assert res["visual_path"] == str(fake_clip)
        assert res["visual_type"] == "video"
        assert "Agnes" in res["source"]

    with patch.object(pf, "generate_premium_prompt_via_gemini", return_value="cinematic quantum chip"), \
         patch.object(pf, "_generate_veo_video", return_value=None), \
         patch.object(sve, "generate_agnes_video_clip", return_value=None), \
         patch.object(sve, "fetch_moneyprinter_vertical_clip", return_value=(str(fake_clip), "MoneyPrinterTurbo (Pexels)")):
        res2 = pf.fetch_chunk_visual(dict(chunk), {}, topic_context="Quantum chips", visual_mode="veo_concept")
        assert res2["visual_path"] == str(fake_clip)
        assert res2["visual_type"] == "video"
        assert "MoneyPrinterTurbo" in res2["source"]
