import json

import httpx
import openai
import pytest

from techfiling.model_runtime.llm_openai import OpenAILLM
from techfiling.model_runtime.types import ChatMessage, LLMError

MESSAGES = [
    ChatMessage(role="system", content="Use only the sources."),
    ChatMessage(role="user", content="What were net sales?"),
]
SCHEMA = {
    "title": "LLMAnswer",
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}


def completion_body(content: str | None = '{"answer": "391,035"}', **message) -> dict:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-4o-mini-2024-07-18",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content, **message},
            }
        ],
        "usage": {"prompt_tokens": 120, "completion_tokens": 15, "total_tokens": 135},
    }


def make_llm(handler, **kwargs) -> OpenAILLM:
    client = openai.OpenAI(
        api_key="sk-test",
        base_url="http://openai.test/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    return OpenAILLM("gpt-4o-mini", api_key=None, client=client, **kwargs)


def capture(seen: dict, body: dict | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(path=request.url.path, body=json.loads(request.content))
        return httpx.Response(200, json=body or completion_body())

    return handler


def test_complete_maps_response_fields():
    response = make_llm(capture({})).complete(MESSAGES)
    assert response.text == '{"answer": "391,035"}'
    assert response.provider == "openai"
    assert (
        response.model == "gpt-4o-mini-2024-07-18"
    )  # reported snapshot, not the alias
    assert (response.prompt_tokens, response.completion_tokens) == (120, 15)
    assert response.finish_reason == "stop"


def test_request_sends_messages_and_limits():
    seen = {}
    make_llm(capture(seen), temperature=0.0, max_tokens=256).complete(MESSAGES)
    assert seen["path"] == "/v1/chat/completions"
    body = seen["body"]
    assert body["model"] == "gpt-4o-mini"
    assert body["messages"][1] == {"role": "user", "content": "What were net sales?"}
    assert (body["temperature"], body["max_completion_tokens"]) == (0.0, 256)
    assert "response_format" not in body


def test_schema_uses_strict_structured_outputs():
    seen = {}
    make_llm(capture(seen)).complete(MESSAGES, json_schema=SCHEMA)
    assert seen["body"]["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "LLMAnswer", "schema": SCHEMA, "strict": True},
    }


def test_safety_refusal_becomes_empty_text():
    body = completion_body(content=None, refusal="I can't help with that.")
    response = make_llm(capture({}, body)).complete(MESSAGES, json_schema=SCHEMA)
    assert (response.text, response.finish_reason) == ("", "refusal")


def raise_connect(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused", request=request)


def error(status: int, message: str):
    return lambda request: httpx.Response(status, json={"error": {"message": message}})


@pytest.mark.parametrize(
    ("handler", "message"),
    [
        (error(401, "bad key"), "HTTP 401"),
        (error(429, "slow down"), "HTTP 429"),
        (error(500, "boom"), "HTTP 500"),
        (raise_connect, "APIConnectionError"),
    ],
    ids=["bad_key", "rate_limited", "server_error", "connect_error"],
)
def test_backend_failures_raise_llm_error(handler, message):
    with pytest.raises(LLMError, match=message):
        make_llm(handler).complete(MESSAGES)
