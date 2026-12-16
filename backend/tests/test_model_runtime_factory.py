from typing import Any

import pytest
from pydantic import ValidationError

from techfiling.core.config import Settings
from techfiling.model_runtime import factory


class FakeBackend:
    def __init__(self, model_name: str, **kwargs: Any) -> None:
        self.model_name = model_name
        self.kwargs = kwargs


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "LocalEmbedder",
        "LocalReranker",
        "HuggingFaceApiEmbedder",
        "HuggingFaceApiReranker",
    ):
        monkeypatch.setattr(factory, name, type(name, (FakeBackend,), {}))


def make_settings(**overrides: Any) -> Settings:
    return Settings(_env_file=None, sec_user_agent="Test test@example.com", **overrides)


def test_injected_settings_choose_backend_and_unwrap_secret(fakes: None) -> None:
    settings = make_settings(
        model_execution_mode="huggingface_api", huggingface_api_key="hf_x"
    )

    embedder = factory.create_embedder(settings=settings)

    assert type(embedder).__name__ == "HuggingFaceApiEmbedder"
    assert embedder.model_name == settings.embedding_model
    assert embedder.kwargs["api_key"] == "hf_x"


def test_component_mode_overrides_global_mode(fakes: None) -> None:
    settings = make_settings(
        model_execution_mode="huggingface_api",
        embedding_execution_mode="local",
        device="cpu",
    )

    assert type(factory.create_embedder(settings=settings)).__name__ == "LocalEmbedder"
    assert (
        type(factory.create_reranker(settings=settings)).__name__
        == "HuggingFaceApiReranker"
    )


def test_unknown_mode_argument_raises(fakes: None) -> None:
    with pytest.raises(ValueError, match="Unknown embedding execution mode"):
        factory.create_embedder(mode="gpu_cloud", settings=make_settings())


def test_invalid_mode_in_config_fails_at_startup() -> None:
    with pytest.raises(ValidationError, match="model_execution_mode"):
        make_settings(model_execution_mode="gpu_cloud")


def test_cuda_requested_without_gpu_raises(
    fakes: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA is not available"):
        factory.create_embedder(settings=make_settings(device="cuda"))
