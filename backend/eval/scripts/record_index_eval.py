"""Record the step 1.1 eval: chunk + token stats, index integrity, filtered vs unfiltered search.

Reads the collection the alias (QDRANT_COLLECTION) points to; its metadata names the chunk run
and the embedding model. Writes eval/results/<date>_1.1.jsonl: one ``summary`` line and one
``doc`` line per filing.

Filtered vs unfiltered search uses Item 7 text chunks as probes. Each probe's own stored vector
is the query (no model needed; Qdrant leaves the probe itself out of the hits). Filtered by the
probe's doc_id, every hit must come from that filing. Unfiltered, the share of hits from other
filings, and from the same company in other years, shows why every query needs a filing filter.

Usage (from backend/, after dense.py and index.py --set-alias):
    uv run python eval/scripts/record_index_eval.py             # check + write the eval record
    uv run python eval/scripts/record_index_eval.py --dry-run   # check only
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import date
from pathlib import Path
from statistics import mean
from typing import Any

from qdrant_client import QdrantClient

from record_parse_eval import RESULTS_DIR, git_state
from techfiling.core.config import get_settings
from techfiling.embedding.dense import load_chunks, model_dir_name
from techfiling.embedding.index import load_manifest
from techfiling.vector_store import qdrant as store

STEP = "1.1"
K = 10
PROBES_PER_DOC = 5
PROBE_SECTION = "Item 7"
PROBE_MIN_CHARS = 400


def resolve_alias(client: QdrantClient, alias: str) -> str:
    """Return the collection the alias points to."""
    for a in client.get_aliases().aliases:
        if a.alias_name == alias:
            return a.collection_name
    raise SystemExit(f"Alias {alias!r} not found; run index.py with --set-alias")


def pick_probes(chunks: list[dict], per_doc: int = PROBES_PER_DOC) -> list[dict]:
    """Evenly spaced Item 7 text chunks per filing; deterministic, so runs stay comparable."""
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for c in chunks:
        if (
            c["type"] == "text"
            and c.get("section") == PROBE_SECTION
            and len(c["text"]) >= PROBE_MIN_CHARS
        ):
            by_doc[c["doc_id"]].append(c)
    probes: list[dict] = []
    for doc_id in sorted(by_doc):
        candidates = by_doc[doc_id]
        step = max(1, len(candidates) // per_doc)
        probes.extend(candidates[::step][:per_doc])
    return probes


def probe_search(
    client: QdrantClient, name: str, probe: dict, k: int = K
) -> dict[str, Any]:
    """Search with the probe's own vector, with and without its filing filter."""

    def hits(query_filter: Any) -> list[dict]:
        points = client.query_points(
            name,
            query=store.point_id(probe["chunk_id"]),
            using=store.DENSE_VECTOR,
            query_filter=query_filter,
            limit=k,
            with_payload=["doc_id", "ticker", "fiscal_year"],
        ).points
        return [p.payload for p in points]

    filtered = hits(store.field_filter(doc_id=probe["doc_id"]))
    unfiltered = hits(None)
    other_year = [
        h
        for h in unfiltered
        if h["ticker"] == probe["ticker"] and h["fiscal_year"] != probe["fiscal_year"]
    ]
    return {
        "chunk_id": probe["chunk_id"],
        "doc_id": probe["doc_id"],
        "filtered_purity": (
            sum(h["doc_id"] == probe["doc_id"] for h in filtered) / len(filtered)
            if filtered
            else 0.0
        ),
        "unfiltered_other_filing": sum(
            h["doc_id"] != probe["doc_id"] for h in unfiltered
        )
        / len(unfiltered),
        "unfiltered_same_ticker_other_year": len(other_year) / len(unfiltered),
    }


def evaluate(
    client: QdrantClient, alias: str, chunks_root: Path
) -> tuple[dict, list[dict], list[str]]:
    """Return the summary record, the per-filing records and the list of problems."""
    name = resolve_alias(client, alias)
    meta = store.collection_metadata(client, name)
    model = meta["embedding_model"]
    chunks_dir = chunks_root / meta["chunk_run"]
    manifest = load_manifest(chunks_dir / model_dir_name(model["name"]))
    chunks = load_chunks(chunks_dir)
    problems: list[str] = []

    schema = client.get_collection(name).payload_schema or {}
    index_types = {field: str(info.data_type.value) for field, info in schema.items()}
    for field, expected in store.PAYLOAD_INDEXES.items():
        if index_types.get(field) != expected.value:
            problems.append(
                f"payload index {field}: {index_types.get(field)} != {expected.value}"
            )

    points = client.count(name, exact=True).count
    if points != len(chunks):
        problems.append(f"{points} points for {len(chunks)} chunks")

    probes = [probe_search(client, name, p) for p in pick_probes(chunks)]
    if not probes:
        problems.append("no probe chunks found")
    elif min(p["filtered_purity"] for p in probes) < 1.0:
        problems.append("a filtered search returned hits from another filing")

    overall = manifest["overall"]
    if overall["over_model_limit"]:
        problems.append(
            f"{overall['over_model_limit']} chunks over the model token limit"
        )

    docs = []
    for doc_id, stats in manifest["documents"].items():
        doc_points = client.count(
            name, count_filter=store.field_filter(doc_id=doc_id), exact=True
        ).count
        if doc_points != stats["chunks"]:
            problems.append(
                f"{doc_id}: {doc_points} points for {stats['chunks']} chunks"
            )
        doc_probes = [p for p in probes if p["doc_id"] == doc_id]
        docs.append(
            {
                "kind": "doc",
                "doc_id": doc_id,
                "chunks": stats["chunks"],
                "points": doc_points,
                "tiny_chunks": stats["tiny_chunks"],
                "token_p50": stats["token_statistics"]["p50"],
                "token_max": stats["token_statistics"]["max"],
                "n_probes": len(doc_probes),
                "unfiltered_other_filing_rate": (
                    round(mean(p["unfiltered_other_filing"] for p in doc_probes), 4)
                    if doc_probes
                    else None
                ),
            }
        )

    summary = {
        "kind": "summary",
        "metric": "chunk_index",
        "collection": name,
        "chunk_run": meta["chunk_run"],
        "embedding_model": model["name"],
        "dimension": model["dimension"],
        "n_filings": len(docs),
        "chunks": overall["chunks"],
        "chunks_by_type": overall["chunks_by_type"],
        "tiny_chunks": overall["tiny_chunks"],
        "over_recommended_limit": overall["over_recommended_limit"],
        "over_model_limit": overall["over_model_limit"],
        "token_statistics": overall["token_statistics"],
        "points": points,
        "payload_indexes": index_types,
        "k": K,
        "n_probes": len(probes),
        "filtered_purity_min": min((p["filtered_purity"] for p in probes), default=0.0),
        "unfiltered_other_filing_rate": (
            round(mean(p["unfiltered_other_filing"] for p in probes), 4)
            if probes
            else None
        ),
        "unfiltered_same_ticker_other_year_rate": (
            round(mean(p["unfiltered_same_ticker_other_year"] for p in probes), 4)
            if probes
            else None
        ),
        "problems": problems,
    }
    return summary, docs, problems


def main() -> int:
    settings = get_settings()
    ap = argparse.ArgumentParser(description="Record the step 1.1 chunk + index eval")
    ap.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument(
        "--dry-run", action="store_true", help="check only, don't write the eval record"
    )
    args = ap.parse_args()

    client = store.get_client(settings)
    try:
        summary, docs, problems = evaluate(
            client, settings.qdrant_collection, settings.data_dir / "chunks"
        )
    finally:
        client.close()

    print(
        f"{summary['collection']}: {summary['points']} points, {summary['n_filings']} filings, "
        f"token p50 {summary['token_statistics']['p50']} / max "
        f"{summary['token_statistics']['max']}"
    )
    print(
        f"{summary['n_probes']} probes @k={K}: filtered purity min "
        f"{summary['filtered_purity_min']}, unfiltered other-filing rate "
        f"{summary['unfiltered_other_filing_rate']}, same company other year "
        f"{summary['unfiltered_same_ticker_other_year_rate']}"
    )
    for problem in problems:
        print(f"PROBLEM: {problem}")

    if not args.dry_run:
        run = {"date": date.today().isoformat(), "step": STEP, **git_state()}
        lines = [{**run, **summary}, *({**run, **d} for d in docs)]
        out = args.out_dir / f"{run['date']}_{STEP}.jsonl"
        out.write_text(
            "".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8"
        )
        print(f"Wrote {out}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
