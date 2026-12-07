"""Unit tests for resilient Gemini + OpenRouter JSON querying in llm_json_client.py."""
import os
import sys
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llm_json_client as ljc


def test_gemini_retries_503_and_json_mode_400():
    calls = []

    class FakeModels:
        def generate_content(self, model, contents, config):
            calls.append((model, dict(config)))
            if len(calls) == 1:
                raise Exception("503 UNAVAILABLE. This model is currently experiencing high demand.")
            if len(calls) == 2:
                raise Exception("400 INVALID_ARGUMENT. JSON mode is not enabled for api version v1.")
            return MagicMock(text='```json\n{"slides": [{"id": 1}]}\n```')

    fake_client = MagicMock(models=FakeModels())
    fake_genai = MagicMock(Client=MagicMock(return_value=fake_client))

    with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key", "GEMINI_API_KEYS": ""}), \
         patch.dict(sys.modules, {"google": MagicMock(genai=fake_genai), "google.genai": fake_genai}), \
         patch.object(ljc.time, "sleep", return_value=None):
        res = ljc._try_gemini("Return JSON", 0.7, "Dialogue LLM")

    assert res == {"slides": [{"id": 1}]}
    assert len(calls) == 3
    # Call 1 & 2 had response_mime_type; Call 3 retried without it after 400 JSON mode error
    assert "response_mime_type" in calls[0][1]
    assert "response_mime_type" in calls[1][1]
    assert "response_mime_type" not in calls[2][1]


def test_openrouter_sends_max_tokens_and_retries_402_affordable_cap():
    payloads = []

    resp_402 = MagicMock(
        status_code=402,
        text='{"error":{"message":"You requested up to 1400 tokens, but can only afford 900."}}',
    )
    resp_200 = MagicMock(status_code=200)
    resp_200.json.return_value = {
        "choices": [{"message": {"content": '{"hook": "AI agents", "slides": []}'}}]
    }

    def fake_post(url, headers=None, json=None, timeout=45):
        payloads.append(dict(json or {}))
        return resp_402 if len(payloads) == 1 else resp_200

    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-or-test"}), \
         patch.object(ljc.requests, "post", side_effect=fake_post):
        res = ljc._try_openrouter("Return JSON", 0.7, "Dialogue LLM")

    assert res == {"hook": "AI agents", "slides": []}
    assert len(payloads) == 2
    assert payloads[0]["max_tokens"] == ljc.OPENROUTER_MAX_TOKENS
    assert payloads[1]["max_tokens"] == 836  # 900 - 64 safety margin
