from types import SimpleNamespace

import numpy as np
import pytest

from techfiling.core.config import Settings
from techfiling.embedding.sparse import DEFAULT_AVG_LEN, Bm25Encoder

CACHE_DIR = Settings.model_fields["fastembed_cache_dir"].default
needs_model = pytest.mark.skipif(
    not (CACHE_DIR / "models--Qdrant--bm25").exists(),
    reason="Qdrant/bm25 not in the local fastembed cache",
)


@pytest.fixture(scope="module")
def encoder() -> Bm25Encoder:
    return Bm25Encoder("Qdrant/bm25", cache_dir=CACHE_DIR)


def terms(vector) -> set[int]:
    return set(vector.indices)


class FakeModel:
    def embed(self, texts, batch_size):
        return [
            SimpleNamespace(indices=np.array([7, 9]), values=np.array([1.5, 0.5]))
            for _ in texts
        ]

    def query_embed(self, query):
        yield SimpleNamespace(indices=np.array([7]), values=np.array([1.0]))


def test_converts_fastembed_output_to_plain_qdrant_vectors() -> None:
    enc = Bm25Encoder("Qdrant/bm25", cache_dir=".", model=FakeModel())

    (doc,) = enc.encode_documents(["a"])
    query = enc.encode_query("a")

    assert (doc.indices, doc.values) == ([7, 9], [1.5, 0.5])
    assert (query.indices, query.values) == ([7], [1.0])
    assert all(type(i) is int for i in doc.indices)


@needs_model
def test_query_is_unique_terms_with_weight_one(encoder: Bm25Encoder) -> None:
    query = encoder.encode_query("iPhone sales iPhone")

    assert len(query.indices) == 2
    assert query.values == [1.0, 1.0]


@needs_model
def test_document_and_query_share_term_ids(encoder: Bm25Encoder) -> None:
    (doc,) = encoder.encode_documents(["iPhone net sales increased"])

    assert terms(encoder.encode_query("iPhone net sales")) <= terms(doc)


@needs_model
def test_stemming_and_stopwords(encoder: Bm25Encoder) -> None:
    assert terms(encoder.encode_query("revenues")) == terms(
        encoder.encode_query("revenue")
    )
    assert terms(encoder.encode_query("the revenue of the year")) == terms(
        encoder.encode_query("revenue year")
    )


@needs_model
def test_numbers_split_on_commas(encoder: Bm25Encoder) -> None:
    # Known limitation: "191,973" is indexed as two terms, "191" and "973".
    assert terms(encoder.encode_query("191,973")) == terms(
        encoder.encode_query("191 973")
    )


@needs_model
def test_fitted_sets_avg_len_to_mean_counted_terms(encoder: Bm25Encoder) -> None:
    fitted = encoder.fitted(["the iPhone sales", "Azure cloud revenue growth"])

    assert fitted.avg_len == 3.0
    assert fitted.info() == {"name": "Qdrant/bm25", "k": 1.2, "b": 0.75, "avg_len": 3.0}
    assert encoder.avg_len == DEFAULT_AVG_LEN


@needs_model
def test_avg_len_changes_document_weights_only(encoder: Bm25Encoder) -> None:
    text = "iPhone sales grew while Mac sales fell"
    short = encoder.fitted(["iPhone"])

    (default_doc,) = encoder.encode_documents([text])
    (short_doc,) = short.encode_documents([text])

    assert default_doc.values != short_doc.values
    assert encoder.encode_query(text) == short.encode_query(text)


@needs_model
def test_fitted_rejects_empty_corpus(encoder: Bm25Encoder) -> None:
    with pytest.raises(ValueError, match="zero documents"):
        encoder.fitted([])
