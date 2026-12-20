"""HuggingFaceApiLLM against a local HTTP server, so the real InferenceClient builds and parses."""

import json
import socket
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from huggingface_hub import InferenceClient

from techfiling.model_runtime.huggingface_api import HuggingFaceApiLLM
from techfiling.model_runtime.types import ChatMessage, LLMError

MESSAGES = [
    ChatMessage(role="system", content="Use only the sources."),
    ChatMessage(role="user", content="What were net sales?"),
]
SCHEMA = {
    "title": "LLMAnswer",
    "type": "object",
    "properties": {"answer": {"type": "string"}},
}
COMPLETION = {
    "id": "1",
    "object": "chat.completion",
    "created": 0,
    "model": "Qwen/Qwen2.5-7B-Instruct",
    "system_fingerprint": "",
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": '{"answer": "391,035"}'},
        }
    ],
    "usage": {"prompt_tokens": 90, "completion_tokens": 11, "total_tokens": 101},
}


class FakeRouter:
    """Answers every POST with ``status`` + ``body`` and records the requests."""

    def __init__(self) -> None:
        self.status, self.body, self.requests = 200, COMPLETION, []
        router = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers["Content-Length"])
                router.requests.append((self.path, json.loads(self.rfile.read(length))))
                payload = json.dumps(router.body).encode()
                self.send_response(router.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args) -> None:
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"


@pytest.fixture
def router() -> Iterator[FakeRouter]:
    fake = FakeRouter()
    thread = threading.Thread(target=fake.server.serve_forever, daemon=True)
    thread.start()
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


def make_llm(base_url: str, **kwargs) -> HuggingFaceApiLLM:
    client = InferenceClient(base_url=f"{base_url}/v1", timeout=5)
    return HuggingFaceApiLLM(
        "Qwen/Qwen2.5-7B-Instruct", api_key=None, client=client, **kwargs
    )


def test_complete_maps_response_fields(router):
    response = make_llm(router.url).complete(MESSAGES)
    assert response.text == '{"answer": "391,035"}'
    assert (response.provider, response.model) == (
        "huggingface",
        "Qwen/Qwen2.5-7B-Instruct",
    )
    assert (response.prompt_tokens, response.completion_tokens) == (90, 11)
    assert response.finish_reason == "stop"


def test_request_sends_messages_limits_and_schema(router):
    make_llm(router.url, max_tokens=256).complete(MESSAGES, json_schema=SCHEMA)
    path, body = router.requests[0]
    assert path == "/v1/chat/completions"
    assert body["messages"][0] == {"role": "system", "content": "Use only the sources."}
    assert (body["temperature"], body["max_tokens"]) == (0.0, 256)
    # We pass the OpenAI-style json_schema format; the SDK adapts it per inference provider.
    # A base_url client uses the hf-inference (TGI) mapping, which sends TGI's grammar format.
    assert body["response_format"] == {"type": "json_object", "value": SCHEMA}


def test_no_schema_means_no_response_format(router):
    make_llm(router.url).complete(MESSAGES)
    assert router.requests[0][1].get("response_format") is None


@pytest.mark.parametrize("status", [401, 500])
def test_http_errors_raise_llm_error(router, status):
    router.status, router.body = status, {"error": "nope"}
    with pytest.raises(LLMError, match=f"HTTP {status}"):
        make_llm(router.url).complete(MESSAGES)


def test_connection_refused_raises_llm_error():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        closed_port = s.getsockname()[1]
    with pytest.raises(LLMError, match="ConnectError"):
        make_llm(f"http://127.0.0.1:{closed_port}").complete(MESSAGES)
