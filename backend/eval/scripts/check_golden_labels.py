"""Check that every golden label still points at the right parsed element, and record the result.

Golden labels anchor evidence by ``element_orders``. If the parser output changes, an order can silently
point at a different element. ``evidence`` (a verbatim quote) is the checksum: for each relevant item,

    1. the item's filing has parsed output,
    2. every order in ``value`` exists in that filing,
    3. the evidence quote appears in at least one of the item's elements (words only, in order),
    4. a relevance-3 item doesn't rest on headings only.

Each ``expected_values`` entry is checked too: the number must be found in one of the record's grade-3/2
elements (table cells are read per row and column, with the table's units as the scale) and in the
record's ``expected_answer``. ``locate`` reports where it was found, so a reviewer can see the row and
column (or the sentence) behind every value.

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

from golden import (
    DEFAULT_GOLDEN,
    ExpectedValue,
    GoldenRecord,
    RelevantItem,
    expected_mention,
    load_goldens,
    same_value,
)
from record_parse_eval import RESULTS_DIR, git_state
from techfiling.core.config import get_settings
from techfiling.generation.validation import NumberMention, find_numbers, units_scale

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


def element_numbers(element: dict) -> list[tuple[NumberMention, str]]:
    """Every number in an element with a readable location: row + column + cell, or the sentence."""
    table = element.get("table")
    if table:
        default = units_scale(table.get("units"))
        columns = [c.get("name", "") for c in table.get("columns", [])][1:]
        found = []
        for row in table.get("rows", []):
            label = " > ".join(row.get("path") or [row.get("label", "")])
            for i, cell in enumerate(row.get("cells", [])):
                column = columns[i] if i < len(columns) else "?"
                for m in find_numbers(cell.get("text") or "", skip_years=False):
                    if default and not m.scale:
                        m = NumberMention(m.text, m.digits, default, m.percent)
                    found.append(
                        (
                            m,
                            f"row {label!r} | col {column!r} | cell {cell.get('text')!r}",
                        )
                    )
        return found
    text = element.get("text") or ""
    found = []
    for m in find_numbers(text, skip_years=False):
        at = max(text.find(m.text), 0)
        snippet = " ".join(text[max(0, at - 80) : at + len(m.text) + 40].split())
        found.append((m, f"text '...{snippet}...'"))
    return found


@dataclass
class ValueResult:
    record_id: str
    label: str
    value: str
    locations: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def locate(
    value: ExpectedValue, record: GoldenRecord, filings: dict[str, Filing | None]
) -> list[str]:
    """Where ``value`` appears in the record's grade-3/2 elements."""
    target = expected_mention(value)
    locations = []
    for item in record.relevant:
        filing = filings.get(item.doc_id)
        if item.relevance < 2 or filing is None:
            continue
        for order in item.value:
            for mention, where in element_numbers(filing.elements.get(order, {})):
                if how := same_value(target, mention):
                    locations.append(f"#{order} {where} ({how})")
    return locations


def check_values(
    record: GoldenRecord, filings: dict[str, Filing | None]
) -> list[ValueResult]:
    answer_numbers = find_numbers(record.expected_answer, skip_years=False)
    results = []
    for value in record.expected_values:
        result = ValueResult(record.id, value.label, value.value)
        result.locations = locate(value, record, filings)
        if not result.locations:
            result.problems.append("value_not_in_cited_elements")
        target = expected_mention(value)
        if not any(same_value(target, m) for m in answer_numbers):
            result.problems.append("value_not_in_expected_answer")
        results.append(result)
    return results


def check_all(
    golden_path: Path, parsed_dir: Path
) -> tuple[list[ItemResult], list[ValueResult], dict[str, Filing | None], int]:
    records = load_goldens(golden_path)
    filings: dict[str, Filing | None] = {}
    results = []
    value_results = []
    for record in records:
        for item in record.relevant:
            if item.doc_id not in filings:
                filings[item.doc_id] = load_filing(parsed_dir, item.doc_id)
            results.append(check_item(record.id, item, filings[item.doc_id]))
        value_results.extend(check_values(record, filings))
    return results, value_results, filings, len(records)


def summary_record(
    results: list[ItemResult],
    value_results: list[ValueResult],
    filings: dict[str, Filing | None],
    n_records: int,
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
        "n_expected_values": len(value_results),
        "n_expected_values_ok": sum(v.ok for v in value_results),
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

    results, value_results, filings, n_records = check_all(args.golden, parsed_dir)
    summary = summary_record(results, value_results, filings, n_records)
    failed = [r for r in results if not r.ok]
    failed_values = [v for v in value_results if not v.ok]

    print(
        f"{args.golden.name}: {summary['n_items_ok']}/{summary['n_items']} items OK "
        f"({summary['items_ok_rate']:.2%}) across {n_records} records"
    )
    for r in failed:
        print(
            f"  FAIL {r.record_id} {r.doc_id}#{r.orders} rel={r.relevance}: {', '.join(r.problems)}"
            f" | overlap={r.best_overlap} candidates={r.remap_candidates}\n       evidence: {r.evidence!r}"
        )

    print(
        f"expected_values: {summary['n_expected_values_ok']}/{summary['n_expected_values']} OK"
    )
    for v in failed_values:
        print(f"  FAIL {v.record_id} {v.label!r} = {v.value}: {', '.join(v.problems)}")

    if not args.no_record:
        run = {"date": date.today().isoformat(), "step": STEP, **git_state()}
        lines = (
            [{**run, **summary}]
            + [{**run, "kind": "failure", **asdict(r)} for r in failed]
            + [{**run, "kind": "value_failure", **asdict(v)} for v in failed_values]
        )
        out = args.out_dir / f"{run['date']}_{STEP}.jsonl"
        out.write_text(
            "".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8"
        )
        print(
            f"{out} | commit {run['git_commit']}{' (dirty: uncommitted changes!)' if run['git_dirty'] else ''}"
        )
    return 1 if failed or failed_values else 0


if __name__ == "__main__":
    sys.exit(main())
