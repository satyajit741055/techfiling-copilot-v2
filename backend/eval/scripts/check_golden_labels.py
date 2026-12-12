"""Check that every golden label still points at the right parsed element, and record the result.

Golden labels anchor evidence by ``element_orders``. If the parser output changes, an order can silently
point at a different element. ``evidence`` (a verbatim quote) is the checksum: for each relevant item,

    1. the item's filing has parsed output,
    2. every order in ``value`` exists in that filing,
    3. the evidence quote appears in at least one of the item's elements (words only, in order),
    4. a relevance-3 item doesn't rest on headings only.

When the quote isn't found, the same filing is searched for elements that do contain it (remap candidates),
and the best partial word overlap among the item's own elements is reported, to tell "the text changed"
apart from "the order moved".

Writes eval/results/<date>_0.4.jsonl: one ``summary`` line (with a hash of every elements file, so a later
parser change is visible) and one ``failure`` line per failed item. Exit code 1 if any item fails.

Usage (from backend/):
    uv run python eval/scripts/check_golden_labels.py               # check + write the eval record
    uv run python eval/scripts/check_golden_labels.py --no-record   # check only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

from golden import DEFAULT_GOLDEN, RelevantItem, load_goldens
from record_parse_eval import RESULTS_DIR, git_state

from techfiling.core.config import get_settings

STEP = "0.4"
WORD_RE = re.compile(r"[a-z0-9]+")


def words(text: str | None) -> list[str]:
    """Lowercase alphanumeric words. Punctuation, ``|``, ``>`` and odd characters (``�`` vs ``’``) drop out."""
    return WORD_RE.findall((text or "").lower())


def contains(haystack: list[str], needle: list[str]) -> bool:
    """True if ``needle`` appears in ``haystack`` as a contiguous run of words."""
    return bool(needle) and f" {' '.join(needle)} " in f" {' '.join(haystack)} "


def overlap(element: list[str], evidence: list[str]) -> float:
    """Share of evidence words present in the element (multiset, order ignored)."""
    if not evidence:
        return 0.0
    have = Counter(element)
    need = Counter(evidence)
    return sum(min(n, have[w]) for w, n in need.items()) / len(evidence)


def element_words(element: dict) -> list[str]:
    table = element.get("table")
    if table:
        return words(
            " ".join(
                filter(
                    None,
                    (table.get("title"), table.get("units"), table.get("markdown")),
                )
            )
        )
    return words(element.get("text"))


@dataclass
class Filing:
    elements: dict[int, dict]
    words: dict[int, list[str]]
    sha256: str


def load_filing(parsed_dir: Path, doc_id: str) -> Filing | None:
    path = parsed_dir / f"{doc_id}.elements.jsonl"
    if not path.exists():
        return None
    raw = path.read_bytes()
    elements = {
        e["order"]: e for e in map(json.loads, raw.decode("utf-8").splitlines()) if e
    }
    return Filing(
        elements=elements,
        words={o: element_words(e) for o, e in elements.items()},
        sha256=hashlib.sha256(raw).hexdigest(),
    )


@dataclass
class ItemResult:
    record_id: str
    doc_id: str
    orders: list[int]
    relevance: int
    evidence: str
    problems: list[str] = field(default_factory=list)
    best_overlap: float | None = None
    remap_candidates: list[int] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def check_item(record_id: str, item: RelevantItem, filing: Filing | None) -> ItemResult:
    result = ItemResult(
        record_id, item.doc_id, item.value, item.relevance, item.evidence
    )
    if filing is None:
        result.problems.append("no_parsed_output")
        return result

    missing = [o for o in item.value if o not in filing.elements]
    if missing:
        result.problems.append(f"orders_missing:{missing}")
    present = [o for o in item.value if o in filing.elements]

    evidence = words(item.evidence)
    if not any(contains(filing.words[o], evidence) for o in present):
        result.problems.append("evidence_not_found")
        result.best_overlap = round(
            max((overlap(filing.words[o], evidence) for o in present), default=0.0), 3
        )
        result.remap_candidates = [
            o for o, w in filing.words.items() if contains(w, evidence)
        ][:5]

    if (
        item.relevance == 3
        and present
        and all(filing.elements[o]["type"] == "heading" for o in present)
    ):
        result.problems.append("grade3_heading_only")
    return result


def check_all(
    golden_path: Path, parsed_dir: Path
) -> tuple[list[ItemResult], dict[str, Filing | None], int]:
    records = load_goldens(golden_path)
    filings: dict[str, Filing | None] = {}
    results = []
    for record in records:
        for item in record.relevant:
            if item.doc_id not in filings:
                filings[item.doc_id] = load_filing(parsed_dir, item.doc_id)
            results.append(check_item(record.id, item, filings[item.doc_id]))
    return results, filings, len(records)


def summary_record(
    results: list[ItemResult], filings: dict[str, Filing | None], n_records: int
) -> dict:
    failed = [r for r in results if not r.ok]
    problems = Counter(p.split(":", 1)[0] for r in failed for p in r.problems)
    return {
        "kind": "summary",
        "metric": "golden_label_validity",
        "n_records": n_records,
        "n_items": len(results),
        "n_items_ok": len(results) - len(failed),
        "items_ok_rate": round((len(results) - len(failed)) / len(results), 4)
        if results
        else 0.0,
        "n_records_with_failures": len({r.record_id for r in failed}),
        "problems": dict(problems),
        "elements_sha256": {
            d: f.sha256[:16] if f else None for d, f in sorted(filings.items())
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    ap.add_argument("--parsed-dir", type=Path, help="default: <data_dir>/parsed")
    ap.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument(
        "--no-record",
        action="store_true",
        help="check only, don't write the eval record",
    )
    args = ap.parse_args()
    parsed_dir = args.parsed_dir or get_settings().data_dir / "parsed"

    results, filings, n_records = check_all(args.golden, parsed_dir)
    summary = summary_record(results, filings, n_records)
    failed = [r for r in results if not r.ok]

    print(
        f"{args.golden.name}: {summary['n_items_ok']}/{summary['n_items']} items OK "
        f"({summary['items_ok_rate']:.2%}) across {n_records} records"
    )
    for r in failed:
        print(
            f"  FAIL {r.record_id} {r.doc_id}#{r.orders} rel={r.relevance}: {', '.join(r.problems)}"
            f" | overlap={r.best_overlap} candidates={r.remap_candidates}\n       evidence: {r.evidence!r}"
        )

    if not args.no_record:
        run = {"date": date.today().isoformat(), "step": STEP, **git_state()}
        lines = [{**run, **summary}] + [
            {**run, "kind": "failure", **asdict(r)} for r in failed
        ]
        out = args.out_dir / f"{run['date']}_{STEP}.jsonl"
        out.write_text(
            "".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8"
        )
        print(
            f"{out} | commit {run['git_commit']}{' (dirty: uncommitted changes!)' if run['git_dirty'] else ''}"
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
