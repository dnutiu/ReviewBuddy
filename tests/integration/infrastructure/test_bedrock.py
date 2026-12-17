"""Exercise the Bedrock review workflow against simulated Converse responses."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

from reviewbuddy.domain.reviews import Patch, ReviewResult
from reviewbuddy.infrastructure.langchain_engine import LangChainReviewEngine


def test_bedrock_reviews_with_json_output_and_tool_calls(
    monkeypatch, make_settings, project, merge_request, refs
):
    def read_file(path: str, revision: str, start_line: int, line_count: int) -> str:
        """Read lines from the test revision."""
        assert (path, revision, start_line, line_count) == ("settings.py", "head", 1, 1)
        return "enabled = True"

    def list_files(prefix: str = "", offset: int = 0) -> str:
        """List the tracked files in the test revision."""
        return "settings.py"

    source = SimpleNamespace(refs=refs, read_file=read_file, list_files=list_files)
    model_id = "amazon.nova-pro-v1:0"
    settings = make_settings(model={"provider": "aws-bedrock", "id": model_id})
    review = {"verdict": "clean", "summary": "Settings checked.", "findings": []}
    tool_use = {
        "toolUseId": "call_read",
        "name": "read_file",
        "input": {
            "path": "settings.py",
            "revision": "head",
            "start_line": 1,
            "line_count": 1,
        },
    }
    client = Mock()
    client.meta.region_name = "us-east-1"
    usage = {"inputTokens": 100, "outputTokens": 20, "totalTokens": 120}
    client.converse.side_effect = [
        {
            "stopReason": "tool_use",
            "output": {
                "message": {"role": "assistant", "content": [{"toolUse": tool_use}]}
            },
            "usage": dict(usage),
        },
        {
            "stopReason": "end_turn",
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [{"text": json.dumps(review)}],
                }
            },
            "usage": dict(usage),
        },
    ]
    monkeypatch.setattr(
        "reviewbuddy.infrastructure.llm_models.boto3.client", Mock(return_value=client)
    )

    result = LangChainReviewEngine(settings, None).review(
        project, merge_request, source, Patch(), []
    )

    assert result == ReviewResult("clean", "Settings checked.", [])
    first, second = (call.kwargs for call in client.converse.call_args_list)
    assert first["modelId"] == model_id
    assert '"verdict"' in first["system"][0]["text"]
    tools = first["toolConfig"]["tools"]
    assert "read_file" in {tool["toolSpec"]["name"] for tool in tools}
    result_block = second["messages"][-1]["content"][0]["toolResult"]
    assert result_block["toolUseId"] == "call_read"
    assert any(
        item.get("text") == "enabled = True"
        or item.get("json") == {"result": "enabled = True"}
        for item in result_block["content"]
    )
