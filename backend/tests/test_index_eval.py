from collections.abc import Iterator

import numpy as np
import pytest
from qdrant_client import QdrantClient

from record_index_eval import pick_probes, probe_search
from techfiling.vector_store import qdrant as store

pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")


def chunk(doc_id: str, i: int, section: str = "Item 7", text: str = "x" * 500) -> dict:
    ticker, _, year = doc_id.split("_")
    return {
        "chunk_id": f"{doc_id}_c{i:04d}",
        "doc_id": doc_id,
        "ticker": ticker,
        "fiscal_year": int(year),
        "section": section,
        "type": "text",
        "text": text,
    }


@pytest.fixture
def client() -> Iterator[QdrantClient]:
    c = QdrantClient(":memory:")
    yield c
    c.close()


def test_pick_probes_takes_long_item7_text_evenly() -> None:
    chunks = [chunk("AAPL_10-K_2024", i) for i in range(10)]
    chunks += [
        chunk("AAPL_10-K_2024", 10, section="Item 8"),
        chunk("AAPL_10-K_2024", 11, text="short"),
    ]

    probes = pick_probes(chunks, per_doc=5)

    assert [p["chunk_id"][-2:] for p in probes] == ["00", "02", "04", "06", "08"]


def test_probe_search_shows_year_leak_only_without_filter(client: QdrantClient) -> None:
    # Same text in two fiscal years: identical vectors, like a 10-K that barely changes.
    chunks = [
        chunk("AAPL_10-K_2024", 0),
        chunk("AAPL_10-K_2024", 1),
        chunk("AAPL_10-K_2023", 0),
        chunk("MSFT_10-K_2024", 0),
    ]
    vectors = np.array(
        [[1, 0, 0, 0], [0.9, 0.1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0]], dtype=np.float32
    )
    store.create_collection(client, "test", 4)
    store.upsert_chunks(client, "test", chunks, vectors)

    result = probe_search(client, "test", chunks[0], k=1)

    assert result["filtered_purity"] == 1.0
    assert result["unfiltered_other_filing"] == 1.0
    assert result["unfiltered_same_ticker_other_year"] == 1.0
