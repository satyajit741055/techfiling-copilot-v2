from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[4]

ExecutionMode = Literal["local", "huggingface_api"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    sec_user_agent: str = Field(
        min_length=1,
        description="User-Agent for SEC EDGAR requests (SEC requires a name and email)",
    )
    sec_max_requests_per_second: float = Field(
        default=5.0,
        gt=0,
        le=10,
        description="Request rate limit for SEC (their cap is 10/s)",
    )
    data_dir: Path = Field(
        default=REPO_ROOT / "data", description="Root for raw, parsed and chunked data"
    )
    qdrant_url: str = Field(
        default="http://127.0.0.1:6333", description="Qdrant HTTP endpoint"
    )
    qdrant_collection: str = Field(
        default="techfiling",
        description="Alias the API queries; each index run creates <name>_<chunk_run>_<model>",
    )

    embedding_model: str = Field(
        default="BAAI/bge-base-en-v1.5",
        description="Sentence transformer model for embeddings",
    )
    embed_batch_size: int = Field(
        default=64,
        gt=0,
        description="Chunks encoded per batch (lower it on CPU or low memory)",
    )

    model_cache_dir: Path = Field(
        default=REPO_ROOT / "models" / "sentence_transformers",
        description="Directory for cached sentence transformer models",
    )
    reranker_model: str = Field(
        default="cross-encoder/ettin-reranker-150m-v1",
        description="Cross-encoder model for reranking (chosen in the step 1.2 experiments)",
    )
    retrieval_candidate_limit: int = Field(
        default=30,
        ge=1,
        description="Hybrid prefetch per branch and number of candidates the reranker scores",
    )
    sparse_model: str = Field(
        default="Qdrant/bm25",
        description="fastembed sparse model for BM25 term weights (index and query)",
    )
    fastembed_cache_dir: Path = Field(
        default=REPO_ROOT / "models" / "fastembed",
        description="Directory for cached fastembed model files",
    )
    device: Literal["auto", "cpu", "cuda"] = Field(
        default="auto", description="Compute device for local models"
    )

    model_execution_mode: ExecutionMode = Field(
        default="local",
        description="Where models run: local device or Hugging Face API",
    )
    embedding_execution_mode: ExecutionMode | None = Field(
        default=None, description="Override model_execution_mode for the embedder"
    )
    reranker_execution_mode: ExecutionMode | None = Field(
        default=None, description="Override model_execution_mode for the reranker"
    )

    huggingface_api_key: SecretStr | None = Field(
        default=None, description="Hugging Face Inference API key"
    )
    huggingface_embedding_provider: str = Field(
        default="hf-inference", description="Inference provider for embeddings"
    )
    huggingface_reranker_url: str = Field(
        default="https://router.huggingface.co/hf-inference/models/{model}",
        description="Reranker endpoint; '{model}' is replaced by the reranker model",
    )
    huggingface_timeout: float = Field(
        default=120.0,
        gt=0,
        description="Timeout in seconds for Hugging Face API requests",
    )

    @property
    def effective_device(self) -> str:
        """Get the effective compute device."""
        if self.device == "auto":
            try:
                import torch

                return "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                return "cpu"
        return self.device

    @property
    def effective_embedding_mode(self) -> ExecutionMode:
        """Execution mode for the embedding model."""
        return self.embedding_execution_mode or self.model_execution_mode

    @property
    def effective_reranker_mode(self) -> ExecutionMode:
        """Execution mode for the reranker."""
        return self.reranker_execution_mode or self.model_execution_mode


@lru_cache
def get_settings() -> Settings:
    return Settings()
