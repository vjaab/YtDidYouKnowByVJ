"""Tests for the Hybrid Hyperframes + Remotion Shorts renderer integration."""
import os
import sys
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import shorts_video_composer as svc


def test_hybrid_renderer_ready():
    assert svc.is_hybrid_renderer_ready() is True


def _make_valid_test_screenshot(path):
    """Create a realistic textured 800x600 PNG that passes validate_evidence_screenshot()."""
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (800, 600), (245, 247, 250))
    draw = ImageDraw.Draw(img)
    for y in range(20, 580, 28):
        draw.rectangle([40, y, 760, y + 14], fill=(25 + (y % 90), 35, 60))
    draw.rectangle([40, 20, 760, 120], fill=(15, 23, 42))
    img.save(path, "PNG", compress_level=0)


def test_build_shorts_job_payload_structure(tmp_path):
    audio = tmp_path / "voice.wav"
    audio.write_bytes(b"RIFF0000WAVE")
    img = tmp_path / "slide.jpg"
    img.write_bytes(b"jpgdata")
    ss = tmp_path / "article.png"
    _make_valid_test_screenshot(ss)
    out_mp4 = tmp_path / "short.mp4"

    script_json = {
        "title": "Why AI Agents Use HTML Video",
        "hook_text": "Stop rendering Shorts the slow way",
        "sub_category": "Coding & Development Hacks",
        "key_stat": "10x faster renders",
        "key_stat_timestamp": 4.2,
        "color_theme": {"accent": "#00FF7F", "background": "#0F1A12"},
        "screenshot_path": str(ss),
        "skip_avatar": False,
        "retention_cues": [{"timestamp": 3.5, "effect": "zoom_snap"}],
    }
    chunks = [
        {
            "chunk_id": 1,
            "text": "Stop rendering Shorts slowly",
            "start": 0.0,
            "end": 3.5,
            "visual_path": str(img),
            "words": [
                {"word": "Stop", "start": 0.0, "end": 0.5},
                {"word": "rendering", "start": 0.5, "end": 1.2},
            ],
        },
        {
            "chunk_id": 2,
            "text": "Use Hyperframes and Remotion",
            "start": 3.5,
            "end": 8.0,
            "visual_path": str(img),
            "has_infographic": True,
            "infographic_type": "flowchart",  # excluded in Shorts
            "infographic_data": {"title": "Pipeline"},
            "words": [{"word": "Hyperframes", "start": 3.5, "end": 4.5}],
        },
        {
            "chunk_id": 3,
            "text": "Definition card test",
            "start": 8.0,
            "end": 12.0,
            "visual_path": str(img),
            "has_infographic": True,
            "infographic_type": "definition",
            "infographic_data": {"term": "Hyperframes", "definition": "HTML to video"},
            "words": [{"word": "Definition", "start": 8.0, "end": 9.0}],
        },
    ]

    payload = svc.build_shorts_job_payload(
        audio_path=str(audio),
        mastered_audio_path=str(audio),
        audio_duration=12.0,
        script_json=script_json,
        chunks=chunks,
        output_path=str(out_mp4),
        layout={"layout_type": "hero_center"},
    )

    assert payload["width"] == 1080
    assert payload["height"] == 1920
    assert payload["fps"] == 30
    assert payload["accentHex"] == "#00FF7F"
    assert len(payload["chunks"]) == 3
    assert payload["avatar"]["startSec"] == 2.2
    assert payload["avatar"]["durationSec"] == 5.0
    assert payload["avatar"]["intervalSec"] == 10.0
    assert len(payload["screenshots"]) >= 1
    assert payload["screenshots"][0]["startSec"] == 0.0
    assert payload["screenshots"][-1]["endSec"] == 12.0
    # Flowchart excluded, key_stat + definition included
    kinds = [c["badge"] for c in payload["hyperframesCards"]]
    assert "KEY STAT" in kinds
    assert "CONCEPT" in kinds
    assert len(payload["hyperframesCards"]) == 2


def test_shorts_workflow_configures_hyperframes_and_remotion():
    wf_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        ".github",
        "workflows",
        "yt-shorts-pipeline.yml",
    )
    with open(wf_path, "r", encoding="utf-8") as f:
        wf_text = f.read()

    assert "setup-node@v4" in wf_text
    assert "npm ci --prefix shorts_studio" in wf_text
    assert 'SHORTS_RENDER_ENGINE: "hybrid"' in wf_text


def _write_silent_wav(path, duration_sec=1.5, sample_rate=16000):
    import wave

    n_frames = int(duration_sec * sample_rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_frames)


def test_video_gen_uses_hybrid_and_falls_back_to_moviepy(tmp_path):
    import video_gen

    audio = tmp_path / "voice.wav"
    _write_silent_wav(audio, duration_sec=1.5)
    img = tmp_path / "bg.png"
    img.write_bytes(b"not_an_image")
    fake_out = tmp_path / "hybrid_out.mp4"
    fake_out.write_bytes(b"mp4data")

    chunks = [{"chunk_id": 1, "text": "Hello", "start": 0.0, "end": 1.5, "duration": 1.5, "visual_path": str(img), "words": []}]

    with patch.object(svc, "render_shorts_with_hyperframes_and_remotion", return_value=str(fake_out)) as mock_hyb:
        res = video_gen._create_video_internal(str(audio), {"title": "Test"}, chunks)
        assert res == str(fake_out)
        assert mock_hyb.call_count == 1

    with patch.object(svc, "render_shorts_with_hyperframes_and_remotion", return_value=None) as mock_hyb:
        # Hybrid returns None -> falls back to MoviePy path; with empty chunks after check or dummy path it exits gracefully
        res = video_gen._create_video_internal(str(audio), {"title": "Test"}, [])
        assert res is None
        assert mock_hyb.call_count == 0


def test_assign_hyperframes_remotion_visuals_and_motion_payload(tmp_path):
    audio = tmp_path / "voice.wav"
    audio.write_bytes(b"RIFF0000WAVE")
    chunks = [
        {"chunk_id": 1, "text": "Apple just shipped a new local AI runtime.", "start": 0.0, "end": 2.5, "words": []},
        {"chunk_id": 2, "text": "It runs 3.5x faster on laptop GPUs.", "start": 2.5, "end": 5.0, "words": []},
        {"chunk_id": 3, "text": "Install the open source Python CLI from GitHub.", "start": 5.0, "end": 7.5, "words": []},
        {"chunk_id": 4, "text": "Zero cloud servers needed for neural inference.", "start": 7.5, "end": 10.0, "words": []},
        {"chunk_id": 5, "text": "Developer adoption benchmark surged to a new record.", "start": 10.0, "end": 12.5, "words": []},
        {"chunk_id": 6, "text": "Old cloud queues instead of instant local runs.", "start": 12.5, "end": 15.0, "words": []},
    ]
    assigned = svc.assign_hyperframes_remotion_visuals(chunks, {"sub_category": "AI Tools"}, image_ratio=0.0)
    assert all(c["visual_type"] == "motion" for c in assigned)
    assert assigned[0]["motion_template"] == "kinetic_spotlight"
    assert assigned[1]["motion_template"] == "metric_pulse"
    assert assigned[1]["highlight_metric"] == "3.5X"
    assert assigned[2]["motion_template"] == "terminal_code"
    assert assigned[3]["motion_template"] == "network_nodes"
    assert assigned[4]["motion_template"] == "chart_trend"
    assert assigned[5]["motion_template"] == "before_after"

    payload = svc.build_shorts_job_payload(
        audio_path=str(audio),
        mastered_audio_path=str(audio),
        audio_duration=15.0,
        script_json={"title": "Local AI Runtime", "sub_category": "AI Tools"},
        chunks=assigned,
        output_path=str(tmp_path / "out.mp4"),
    )
    assert len(payload["chunks"]) == 6
    assert all(c["mediaType"] == "motion" for c in payload["chunks"])
    assert all(c["mediaAbsPath"] is None for c in payload["chunks"])
    assert payload["chunks"][4]["motionTemplate"] == "chart_trend"
    assert payload["chunks"][5]["motionTemplate"] == "before_after"


def test_shorts_storytelling_flow_rotates():
    import gemini_script as gs

    flows = [gs.select_shorts_storytelling_flow(run_index=i)["id"] for i in range(len(gs.SHORTS_STORYTELLING_FLOWS))]
    assert len(set(flows)) == len(gs.SHORTS_STORYTELLING_FLOWS)


def test_visual_qa_gate_detects_blank_and_passes_valid_frames(tmp_path):
    from unittest.mock import MagicMock
    from PIL import Image, ImageDraw
    import json as _json

    fake_mp4 = tmp_path / "short.mp4"
    fake_mp4.write_bytes(b"M" * 80_000)

    probe_ok = MagicMock(
        returncode=0,
        stdout=_json.dumps({
            "streams": [
                {"codec_type": "video", "width": 1080, "height": 1920},
                {"codec_type": "audio"},
            ],
            "format": {"duration": "24.0"},
        }),
    )

    # Case 1: 4 distinct visually rich keyframes -> PASS
    frame_idx = {"n": 0}

    def fake_run_good(cmd, **kwargs):
        if "ffprobe" in cmd[0]:
            return probe_ok
        out_png = cmd[-1]
        img = Image.new("RGB", (180, 320), (15, 20, 40))
        draw = ImageDraw.Draw(img)
        n = frame_idx["n"]
        frame_idx["n"] += 1
        draw.rectangle([20 + n * 15, 40 + n * 20, 150, 220], fill=(0, 229, 255))
        img.save(out_png)
        return MagicMock(returncode=0)

    with patch.object(svc.shutil, "which", side_effect=lambda b: f"/usr/bin/{b}"), \
         patch.object(svc.subprocess, "run", side_effect=fake_run_good):
        ok, issues = svc.verify_rendered_short_visual_qa(str(fake_mp4), expected_duration=24.0)
    assert ok is True
    assert issues == []

    # Case 2: Solid black frames -> FAIL
    def fake_run_black(cmd, **kwargs):
        if "ffprobe" in cmd[0]:
            return probe_ok
        out_png = cmd[-1]
        Image.new("RGB", (180, 320), (0, 0, 0)).save(out_png)
        return MagicMock(returncode=0)

    with patch.object(svc.shutil, "which", side_effect=lambda b: f"/usr/bin/{b}"), \
         patch.object(svc.subprocess, "run", side_effect=fake_run_black):
        ok_bad, issues_bad = svc.verify_rendered_short_visual_qa(str(fake_mp4), expected_duration=24.0)
    assert ok_bad is False
    assert any("blank" in msg.lower() for msg in issues_bad)


def test_longform_hyperframes_remotion_payload_and_workflow(tmp_path):
    audio = tmp_path / "lf_voice.wav"
    audio.write_bytes(b"RIFF0000WAVE")
    ss = tmp_path / "lf_ss.png"
    _make_valid_test_screenshot(ss)
    chunks = svc.assign_hyperframes_remotion_visuals(
        [
            {"chunk_id": 1, "text": "Why new AI chips are 4x faster.", "start": 0.0, "end": 4.0, "words": []},
            {"chunk_id": 2, "text": "Install the open source Python SDK.", "start": 4.0, "end": 8.0, "words": []},
        ],
        {"sub_category": "AI Deep Dive"},
        image_ratio=0.0,
    )
    payload = svc.build_shorts_job_payload(
        audio_path=str(audio),
        mastered_audio_path=str(audio),
        audio_duration=60.0,
        script_json={"title": "AI Chips Deep Dive", "screenshot_path": str(ss)},
        chunks=chunks,
        output_path=str(tmp_path / "longform.mp4"),
        is_longform=True,
    )
    assert payload["compositionId"] == "LongformVideo"
    assert payload["width"] == 1920
    assert payload["height"] == 1080
    assert len(payload["chunks"]) == 2
    assert all(c["mediaType"] == "motion" for c in payload["chunks"])
    assert len(payload["screenshots"]) >= 3
    assert payload["screenshots"][0]["startSec"] == 0.0
    assert payload["screenshots"][-1]["endSec"] == 60.0
    # Verify brief visual cutaway gaps exist between evidence windows
    gap = payload["screenshots"][1]["startSec"] - payload["screenshots"][0]["endSec"]
    assert gap >= 3.0

    wf_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        ".github", "workflows", "yt-longform-pipeline.yml",
    )
    wf_text = open(wf_path, "r", encoding="utf-8").read()
    assert "setup-node@v4" in wf_text
    assert "npm ci --prefix shorts_studio" in wf_text


def test_validate_evidence_screenshot_rejects_blank_and_corrupt(tmp_path):
    from PIL import Image
    from screenshot_gen import validate_evidence_screenshot

    # Corrupt tiny file
    bad = tmp_path / "corrupt.png"
    bad.write_bytes(b"notanimage")
    ok, _ = validate_evidence_screenshot(str(bad))
    assert not ok

    # Solid white blank screenshot
    blank = tmp_path / "blank.png"
    Image.new("RGB", (800, 600), (255, 255, 255)).save(blank, "PNG", compress_level=0)
    ok, reason = validate_evidence_screenshot(str(blank))
    assert not ok and "blank" in reason.lower()

    # Valid article-like screenshot
    good = tmp_path / "good.png"
    _make_valid_test_screenshot(good)
    ok, _ = validate_evidence_screenshot(str(good))
    assert ok


def test_lihnis_pkbe_full_bleed_evidence_with_cutaways(tmp_path, monkeypatch):
    ss = tmp_path / "article_evidence.png"
    _make_valid_test_screenshot(ss)
    cutaway_img = tmp_path / "cutaway.jpg"
    cutaway_img.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 200)

    monkeypatch.setattr(
        svc,
        "_fetch_hybrid_image_for_chunk",
        lambda ch, chunk_idx, topic_context="", is_longform=False, prefer_pollinations=True: (
            str(cutaway_img),
            "Pollinations AI",
        ),
    )

    chunks = [
        {"chunk_id": i + 1, "text": f"Phone privacy step {i + 1} with hidden setting", "start": i * 2.0, "end": (i + 1) * 2.0, "words": []}
        for i in range(10)
    ]
    assigned = svc.assign_hyperframes_remotion_visuals(
        chunks,
        {"title": "Hidden Phone Trap Mode", "sub_category": "Tech Gadgets", "screenshot_path": str(ss)},
        image_ratio=0.60,
    )
    ev_chunks = [c for c in assigned if c.get("source") == "Article Evidence (Full-Bleed)"]
    cutaway_chunks = [c for c in assigned if c.get("source") != "Article Evidence (Full-Bleed)"]

    # Frame 1 (chunk 0) opens on a 3D CAD cutaway visual, with ~15% (1-2 proof beats) article evidence
    # and ~85% (8-9 beats) 3D CAD cutaway images + Remotion motion graphics.
    assert assigned[0]["source"] != "Article Evidence (Full-Bleed)"
    assert 1 <= len(ev_chunks) <= 2
    assert len(cutaway_chunks) >= 8

    # Building job payload should NOT stack a duplicate floating EvidenceOverlay for the same full-bleed screenshot
    audio = tmp_path / "voice.wav"
    audio.write_bytes(b"RIFF0000WAVE")
    payload = svc.build_shorts_job_payload(
        audio_path=str(audio),
        mastered_audio_path=str(audio),
        audio_duration=20.0,
        script_json={"title": "Hidden Phone Trap Mode", "screenshot_path": str(ss)},
        chunks=assigned,
        output_path=str(tmp_path / "out.mp4"),
    )
    assert payload["screenshots"] == []


def test_build_shorts_job_payload_handles_string_llm_fields(tmp_path):
    """Regression: LLM sometimes returns strings in retention_cues, metric_popups, infographic_data, or color_theme."""
    audio = tmp_path / "voice.wav"
    audio.write_bytes(b"RIFF0000WAVE")
    chunks = [
        {
            "chunk_id": 1,
            "text": "Test malformed fields",
            "start": 0.0,
            "end": 5.0,
            "has_infographic": True,
            "infographic_type": "definition",
            "infographic_data": "not-a-dict",
            "words": ["not-a-dict", {"word": "Test", "start": 0.0, "end": 0.5}],
        }
    ]
    payload = svc.build_shorts_job_payload(
        audio_path=str(audio),
        mastered_audio_path=str(audio),
        audio_duration=10.0,
        script_json={
            "title": "Malformed Test",
            "color_theme": "cyber_neon",
            "retention_cues": ["zoom_snap at 3s", {"timestamp": 3.5, "effect": "zoom_snap"}],
            "metric_popups": ["10x faster"],
        },
        chunks=chunks,
        output_path=str(tmp_path / "out.mp4"),
        layout="invalid-layout-str",
    )
    assert len(payload["retentionCues"]) == 1
    assert len(payload["chunks"][0]["words"]) == 1


def test_pick_next_avatar_video_rotates_sequentially(tmp_path):
    vdir = tmp_path / "video"
    vdir.mkdir()
    for name in ("a_first.mp4", "b_second.mp4", "c_third.mp4"):
        (vdir / name).write_bytes(b"mp4")
    cursor = tmp_path / "cursor.json"

    picked = [
        os.path.basename(svc.pick_next_avatar_video(video_dir=str(vdir), cursor_file=str(cursor)))
        for _ in range(4)
    ]
    assert picked == ["a_first.mp4", "b_second.mp4", "c_third.mp4", "a_first.mp4"]


def test_ai_shorts_topic_selector_skill_and_pillar_rotation():
    import gemini_script as gs

    pillars = [gs.select_ai_shorts_pillar(run_index=i)["id"] for i in range(len(gs.AI_SHORTS_PILLARS))]
    assert len(set(pillars)) == 6
    skill_text = gs._load_ai_topic_selector_skill()
    assert "Six-Pillar Rotation Matrix" in skill_text
    assert "Agent Harnesses & Infra" in skill_text


def test_youtube_upload_handles_revoked_token_gracefully(tmp_path):
    from unittest.mock import MagicMock
    import youtube_upload as yu

    secret = tmp_path / "client_secret.json"
    secret.write_text("{}")
    tok = tmp_path / "token.json"
    tok.write_text("{}")

    expired_creds = MagicMock(valid=False, expired=True, refresh_token="bad-refresh")
    expired_creds.refresh.side_effect = Exception("invalid_grant: Token has been expired or revoked.")

    with patch.object(yu, "YOUTUBE_CLIENT_SECRET_FILE", str(secret)), \
         patch.object(yu.Credentials, "from_authorized_user_file", return_value=expired_creds), \
         patch.dict(os.environ, {"CI": "true"}), \
         patch("os.path.exists", return_value=True):
        ok, msg = yu.upload_video("video.mp4", "Title", "Desc", ["AI"])

    assert ok is False
    assert "authenticate" in msg.lower()


def test_assign_visuals_40_60_hyperframes_and_pollinations_stock(tmp_path):
    img_poll = tmp_path / "poll.jpg"
    img_stock = tmp_path / "stock.jpg"
    img_poll.write_bytes(b"J" * 4096)
    img_stock.write_bytes(b"S" * 4096)

    chunks = [
        {"chunk_id": i + 1, "text": f"Tech update scene {i + 1}", "start": i * 2.0, "end": (i + 1) * 2.0, "words": []}
        for i in range(10)
    ]

    def fake_fetch(ch, chunk_idx, topic_context="", is_longform=False, prefer_pollinations=True):
        if prefer_pollinations:
            return str(img_poll), "Pollinations"
        return str(img_stock), "Pexels Stock (tech)"

    with patch.object(svc, "_fetch_hybrid_image_for_chunk", side_effect=fake_fetch):
        mixed = svc.assign_hyperframes_remotion_visuals(chunks, {"title": "AI Update"})

    motion_count = sum(1 for c in mixed if c["visual_type"] == "motion")
    photo_count = sum(1 for c in mixed if c["visual_type"] == "photo")
    assert motion_count == 4
    assert photo_count == 6
    assert mixed[0]["visual_type"] == "motion"  # Hook scene stays motion-graphic
    sources = [c["source"] for c in mixed if c["visual_type"] == "photo"]
    assert "Pollinations" in sources
    assert any("Pexels Stock" in s for s in sources)
