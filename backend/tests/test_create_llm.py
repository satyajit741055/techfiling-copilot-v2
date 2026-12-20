from typing import Any

import pytest
from fakes import FakeLLM

from techfiling.core.config import Settings
from techfiling.model_runtime.factory import create_llm
from techfiling.model_runtime.huggingface_api import HuggingFaceApiLLM
from techfiling.model_runtime.llm_ollama import OllamaLLM
from techfiling.model_runtime.llm_openai import OpenAILLM
from techfiling.model_runtime.types import LLM, ChatMessage, LLMError


def make_settings(**overrides: Any) -> Settings:
    return Settings(_env_file=None, sec_user_agent="Test test@example.com", **overrides)


def test_ollama_is_built_from_settings():
    settings = make_settings(
        llm_model="llama3.2",
        ollama_url="http://gpu-box:11434/",
        ollama_num_ctx=4096,
        llm_max_tokens=300,
        llm_timeout=60,
        ollama_structured_output="schema",
    )
    llm = create_llm(settings=settings)
    assert isinstance(llm, OllamaLLM)
    assert llm.model_name == "llama3.2"
    assert llm.base_url == "http://gpu-box:11434"
    assert llm.options == {"temperature": 0.0, "num_predict": 300, "num_ctx": 4096}
    assert llm.timeout == 60
    assert llm.structured_output == "schema"


def test_arguments_override_settings():
    llm = create_llm(
        "qwen-other", provider="ollama", settings=make_settings(llm_model="x")
    )
    assert llm.model_name == "qwen-other"


def test_openai_is_built_from_settings_with_unwrapped_key():
    settings = make_settings(
        llm_provider="openai",
        llm_model="gpt-4o-mini",
        openai_api_key="sk-test",
        llm_max_tokens=500,
        llm_timeout=30,
        llm_max_retries=5,
    )
    llm = create_llm(settings=settings)
    assert isinstance(llm, OpenAILLM)
    assert (llm.model_name, llm.max_tokens) == ("gpt-4o-mini", 500)
    assert llm.client.api_key == "sk-test"
    assert (llm.client.timeout, llm.client.max_retries) == (30, 5)


@pytest.mark.parametrize("key", [None, ""], ids=["unset", "empty"])
def test_openai_without_key_fails_at_creation(key):
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        create_llm(settings=make_settings(llm_provider="openai", openai_api_key=key))


def test_huggingface_is_built_from_settings():
    settings = make_settings(
        llm_provider="huggingface",
        llm_model="Qwen/Qwen2.5-7B-Instruct",
        huggingface_api_key="hf_x",
        huggingface_llm_provider="together",
        llm_max_tokens=400,
    )
    llm = create_llm(settings=settings)
    assert isinstance(llm, HuggingFaceApiLLM)
    assert (llm.model_name, llm.max_tokens) == ("Qwen/Qwen2.5-7B-Instruct", 400)
    assert llm.client.provider == "together"


def test_fake_llm_replays_script_and_records_calls():
    llm: LLM = FakeLLM(['{"a": 1}', LLMError("down")])
    messages = [ChatMessage(role="user", content="two words")]

    first = llm.complete(messages, json_schema={"type": "object"})
    assert (first.text, first.prompt_tokens, first.completion_tokens) == (
        '{"a": 1}',
        2,
        2,
    )
    with pytest.raises(LLMError):
        llm.complete(messages)
    with pytest.raises(AssertionError, match="no responses left"):
        llm.complete(messages)
    assert [c.json_schema for c in llm.calls] == [{"type": "object"}, None, None]
