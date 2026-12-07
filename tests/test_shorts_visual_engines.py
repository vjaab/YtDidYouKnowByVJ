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


def test_fetch_moneyprinter_ab_mid_scene_cut(tmp_path):
    out_mp4 = tmp_path / "mpt_ab.mp4"
    sve._USED_MPT_VIDEO_URLS.clear()

    search_resp = MagicMock(status_code=200)
    search_resp.json.return_value = {
        "videos": [
            {
                "duration": 6,
                "video_files": [
                    {"width": 1080, "height": 1920, "link": "https://pexels.test/ab_clip_1.mp4"},
                ],
            },
            {
                "duration": 6,
                "video_files": [
                    {"width": 1080, "height": 1920, "link": "https://pexels.test/ab_clip_2.mp4"},
                ],
            },
        ]
    }
    dl_resp_a = MagicMock(status_code=200)
    dl_resp_a.iter_content.return_value = [b"A" * 16384]
    dl_resp_b = MagicMock(status_code=200)
    dl_resp_b.iter_content.return_value = [b"B" * 16384]

    def fake_stitch(clip_a, clip_b, output_path, total_duration):
        assert os.path.exists(clip_a)
        assert os.path.exists(clip_b)
        assert clip_a != clip_b
        assert total_duration == 5.0
        with open(output_path, "wb") as f:
            f.write(b"S" * 16384)
        return output_path

    with patch.dict(os.environ, {"PEXELS_API_KEY": "mock-pexels-key", "ENABLE_AB_STOCK_SPLIT": "1"}), \
         patch.object(sve, "ENABLE_MONEYPRINTER_TURBO", True), \
         patch.object(sve.requests, "get", side_effect=[search_resp, dl_resp_a, search_resp, dl_resp_b]), \
         patch.object(sve, "_stitch_ab_vertical_clips", side_effect=fake_stitch):
        path, source = sve.fetch_moneyprinter_vertical_clip(
            "AI datacenter cooling breakthroughs",
            str(out_mp4),
            duration_sec=5.0,
        )

    assert path == str(out_mp4)
    assert source and "MoneyPrinterTurbo A/B" in source
    assert out_mp4.exists() and out_mp4.stat().st_size > 10_000
    assert not (tmp_path / "mpt_ab.mp4.ab_0.mp4").exists()
    assert not (tmp_path / "mpt_ab.mp4.ab_1.mp4").exists()


def test_stitch_ab_vertical_clips_passes_faststart(tmp_path):
    clip_a = tmp_path / "a.mp4"
    clip_b = tmp_path / "b.mp4"
    out_mp4 = tmp_path / "stitched.mp4"
    clip_a.write_bytes(b"A" * 16384)
    clip_b.write_bytes(b"B" * 16384)

    captured_cmd = []

    def fake_run(cmd, **kwargs):
        captured_cmd.extend(cmd)
        out_mp4.write_bytes(b"Z" * 16384)
        return MagicMock(returncode=0)

    with patch.object(sve, "_resolve_ffmpeg_bin", return_value="/usr/bin/ffmpeg"), \
         patch.object(sve.subprocess, "run", side_effect=fake_run):
        res = sve._stitch_ab_vertical_clips(str(clip_a), str(clip_b), str(out_mp4), 4.8)

    assert res == str(out_mp4)
    assert "-movflags" in captured_cmd
    assert "+faststart" in captured_cmd
    assert "yuv420p" in captured_cmd
    assert any("trim=0:2.4" in arg and "concat=n=2" in arg for arg in captured_cmd)


def test_faststart_configured_in_video_gen_and_composer(tmp_path):
    import shorts_video_composer as svc

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(repo_root, "video_gen.py"), "r", encoding="utf-8") as f:
        vg_src = f.read()
    assert '"-movflags", "+faststart"' in vg_src

    sample_mp4 = tmp_path / "final.mp4"
    sample_mp4.write_bytes(b"M" * 4096)
    captured = []

    def fake_remux(cmd, **kwargs):
        captured.extend(cmd)
        with open(cmd[-1], "wb") as f:
            f.write(b"F" * 4096)
        return MagicMock(returncode=0)

    with patch.object(svc.shutil, "which", return_value="/usr/bin/ffmpeg"), \
         patch.object(svc.subprocess, "run", side_effect=fake_remux):
        ok = svc._apply_faststart_remux(str(sample_mp4))

    assert ok is True
    assert "-c" in captured and "copy" in captured
    assert "-movflags" in captured and "+faststart" in captured
    assert sample_mp4.read_bytes() == b"F" * 4096


def test_pexels_prefers_1080p_over_4k():
    sve._USED_MPT_VIDEO_URLS.clear()
    search_resp = MagicMock(status_code=200)
    search_resp.json.return_value = {
        "videos": [
            {
                "duration": 6,
                "video_files": [
                    {"width": 2160, "height": 3840, "link": "https://pexels.test/4k_heavy.mp4"},
                    {"width": 1080, "height": 1920, "link": "https://pexels.test/1080p_clean.mp4"},
                    {"width": 720, "height": 1280, "link": "https://pexels.test/720p.mp4"},
                ],
            }
        ]
    }
    with patch.object(sve.requests, "get", return_value=search_resp):
        match = sve._pick_best_vertical_pexels_video("ai chips", 3.0, "mock-key")
    assert match is not None
    assert match[0] == "https://pexels.test/1080p_clean.mp4"


def test_open_video_clip_safe_recovers_from_ffmpeg_stream_group_error(tmp_path):
    import video_gen as vg

    bad_mp4 = tmp_path / "chunk_15.mp4"
    bad_mp4.write_bytes(b"X" * 16384)
    fake_clip = MagicMock(name="sanitized_clip")
    captured_cmd = []

    def fake_run(cmd, **kwargs):
        captured_cmd.extend(cmd)
        with open(cmd[-1], "wb") as f:
            f.write(b"C" * 16384)
        return MagicMock(returncode=0)

    tmcd_err = Exception(
        "Error passing `ffmpeg -i` command output:\n"
        "Stream group #0:0[0x2]: Track Reference:\n"
        "Stream #0:1[0x2](eng): Data: none (tmcd / 0x64636D74), 0 kb/s"
    )

    with patch.object(vg, "VideoFileClip", side_effect=[tmcd_err, fake_clip]) as mock_vfc, \
         patch.object(vg.shutil, "which", return_value="/usr/bin/ffmpeg"), \
         patch.object(vg.subprocess, "run", side_effect=fake_run):
        clip = vg._open_video_clip_safe(str(bad_mp4))

    assert clip is fake_clip
    assert mock_vfc.call_count == 2
    assert "-map" in captured_cmd and "0:v:0" in captured_cmd
    assert "-dn" in captured_cmd and "-an" in captured_cmd
    assert "+faststart" in captured_cmd
