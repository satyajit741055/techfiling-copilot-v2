import json

import httpx
import pytest

from techfiling.model_runtime.llm_ollama import OllamaLLM
from techfiling.model_runtime.types import ChatMessage, LLMError

MESSAGES = [
    ChatMessage(role="system", content="Use only the sources."),
    ChatMessage(role="user", content="What were net sales?"),
]
OK_BODY = {
    "model": "qwen2.5-7b-instruct:latest",
    "message": {"role": "assistant", "content": '{"answer": "391,035"}'},
    "done": True,
    "done_reason": "stop",
    "prompt_eval_count": 56,
    "eval_count": 12,
}


def make_llm(handler, **kwargs) -> OllamaLLM:
    client = httpx.Client(
        base_url="http://ollama.test", transport=httpx.MockTransport(handler)
    )
    return OllamaLLM("qwen2.5-7b-instruct:latest", client=client, **kwargs)


def test_complete_maps_response_fields():
    llm = make_llm(lambda request: httpx.Response(200, json=OK_BODY))
    response = llm.complete(MESSAGES)
    assert response.text == '{"answer": "391,035"}'
    assert (response.provider, response.model) == ("ollama", OK_BODY["model"])
    assert (response.prompt_tokens, response.completion_tokens) == (56, 12)
    assert response.finish_reason == "stop"
    assert response.latency_ms >= 0


def capture_body(seen: dict):
    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(path=request.url.path, body=json.loads(request.content))
        return httpx.Response(200, json=OK_BODY)

    return handler


SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}}


def test_request_sends_messages_and_options():
    seen = {}
    make_llm(capture_body(seen), num_ctx=4096, max_tokens=256).complete(MESSAGES)

    assert seen["path"] == "/api/chat"
    body = seen["body"]
    assert body["stream"] is False
    assert body["messages"][0] == {"role": "system", "content": "Use only the sources."}
    assert body["options"] == {"temperature": 0.0, "num_predict": 256, "num_ctx": 4096}


def test_json_mode_is_the_default_for_a_schema():
    seen = {}
    make_llm(capture_body(seen)).complete(MESSAGES, json_schema=SCHEMA)
    assert seen["body"]["format"] == "json"


def test_schema_mode_sends_the_schema():
    seen = {}
    make_llm(capture_body(seen), structured_output="schema").complete(
        MESSAGES, json_schema=SCHEMA
    )
    assert seen["body"]["format"] == SCHEMA


@pytest.mark.parametrize("mode", ["json", "schema"])
def test_no_schema_means_no_format_field(mode):
    seen = {}
    make_llm(capture_body(seen), structured_output=mode).complete(MESSAGES)
    assert "format" not in seen["body"]


def test_missing_token_counts_default_to_zero():
    body = {**OK_BODY}
    del body["prompt_eval_count"], body["eval_count"], body["done_reason"]
    response = make_llm(lambda request: httpx.Response(200, json=body)).complete(
        MESSAGES
    )
    assert (response.prompt_tokens, response.completion_tokens) == (0, 0)
    assert response.finish_reason is None


def raise_connect(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused", request=request)


def raise_timeout(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("timed out", request=request)


@pytest.mark.parametrize(
    ("handler", "message"),
    [
        (raise_connect, "not reachable"),
        (raise_timeout, "did not answer"),
        (
            lambda request: httpx.Response(404, json={"error": "model 'x' not found"}),
            "HTTP 404.*not found",
        ),
        (lambda request: httpx.Response(500, text="boom"), "HTTP 500"),
    ],
    ids=["connect_error", "timeout", "unknown_model", "server_error"],
)
def test_backend_failures_raise_llm_error(handler, message):
    with pytest.raises(LLMError, match=message):
        make_llm(handler).complete(MESSAGES)
