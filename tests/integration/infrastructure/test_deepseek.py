"""Exercise the DeepSeek review workflow against simulated HTTP responses."""

import json
from types import SimpleNamespace

import httpx
import pytest
from openai import OpenAI

from reviewbuddy.application.ports import ReviewFailure
from reviewbuddy.domain.reviews import Patch, ReviewResult
from reviewbuddy.infrastructure.langchain_engine import LangChainReviewEngine


@pytest.mark.parametrize("model_id", ["deepseek-flash", "deepseek-v4-pro"])
@pytest.mark.parametrize("blank_answer", [False, True])
def test_deepseek_reviews_with_json_output_and_tool_calls(
    monkeypatch, make_settings, project, merge_request, refs, model_id, blank_answer
):
    def read_file(path: str, revision: str, start_line: int, line_count: int) -> str:
        """Read lines from the test revision."""
        assert path == "settings.py"
        assert (revision, start_line, line_count) == ("head", 1, 1)
        return "enabled = True"

    def list_files(prefix: str = "", offset: int = 0) -> str:
        """List the tracked files in the test revision."""
        return "settings.py"

    source = SimpleNamespace(refs=refs, read_file=read_file, list_files=list_files)
    settings = make_settings(
        model={
            "provider": "deepseek",
            "id": model_id,
            "reasoning_effort": "high",
            "timeout_seconds": 45,
        }
    )
    review = {"verdict": "clean", "summary": "Settings checked.", "findings": []}
    reasoning = "Read the changed setting."
    tool_call = {
        "id": "call_read",
        "type": "function",
        "function": {
            "name": "read_file",
            "arguments": json.dumps(
                {
                    "path": "settings.py",
                    "revision": "head",
                    "start_line": 1,
                    "line_count": 1,
                }
            ),
        },
    }
    replies = iter(
        [
            (
                "tool_calls",
                {
                    "content": None,
                    "reasoning_content": reasoning,
                    "tool_calls": [tool_call],
                },
            ),
            ("stop", {"content": "   " if blank_answer else json.dumps(review)}),
        ]
    )
    requests = []

    def respond(request):
        assert request.url == "https://api.deepseek.com/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer fake-key"
        assert request.extensions["timeout"]["read"] == 45
        body = json.loads(request.content)
        assert body["model"] == model_id
        assert body["max_tokens"] == 393_216
        assert body["reasoning_effort"] == "high"
        assert body["thinking"] == {"type": "enabled"}
        assert body["response_format"] == {"type": "json_object"}
        requests.append(body)
        finish_reason, message = next(replies)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 0,
                "model": model_id,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": finish_reason,
                        "message": {"role": "assistant", **message},
                    }
                ],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        monkeypatch.setattr(
            "langchain_deepseek.chat_models.openai.OpenAI",
            lambda *args, **kwargs: OpenAI(
                *args, **{**kwargs, "http_client": http_client}
            ),
        )
        engine = LangChainReviewEngine(settings, "fake-key")
        if blank_answer:
            with pytest.raises(ReviewFailure, match="empty JSON review response"):
                engine.review(project, merge_request, source, Patch(), [])
        else:
            result = engine.review(project, merge_request, source, Patch(), [])
            assert result == ReviewResult("clean", "Settings checked.", [])
    first, second = requests
    assert "read_file" in {tool["function"]["name"] for tool in first["tools"]}
    assert '"verdict"' in first["messages"][0]["content"]
    assert "Example shape" in first["messages"][0]["content"]
    assistant, tool = second["messages"][-2:]
    assert assistant["reasoning_content"] == reasoning
    assert (tool["role"], tool["tool_call_id"], tool["content"]) == (
        "tool",
        "call_read",
        "enabled = True",
    )
