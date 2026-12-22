"""Label ``expected_values`` one golden record at a time, from the parsed filing (never from memory).

    show <id>          print the question, the expected answer and every grade-3/2 element of the record
                       (tables as rows x columns with the units; paragraphs as text)
    set <id> '<json>'  validate a list of expected values for one record and write only that line, after
                       printing where each value was found (row + column + cell, or the sentence). Nothing
                       is written if any value is missing from the cited elements or the expected answer.

Usage (from backend/):
    uv run python eval/scripts/expected_values.py show q001
    uv run python eval/scripts/expected_values.py set q001 '[{"label": "iPhone net sales", "value": "191,973",
        "scale": "million", "unit": "USD", "period": "FY2021"}]'
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from check_golden_labels import check_values, load_filing
from golden import DEFAULT_GOLDEN, GoldenRecord, load_goldens
from techfiling.core.config import get_settings


def _record(records: list[GoldenRecord], record_id: str) -> GoldenRecord:
    for record in records:
        if record.id == record_id:
            return record
    raise SystemExit(f"no record {record_id}")


def show(record: GoldenRecord, parsed_dir: Path) -> None:
    print(f"{record.id} [{record.category}] {record.doc_id}")
    print(f"Q: {record.query}")
    print(f"A: {record.expected_answer}")
    if record.expected_values:
        print(
            "current expected_values:",
            json.dumps([v.model_dump() for v in record.expected_values]),
        )
    for item in record.relevant:
        if item.relevance < 2:
            continue
        filing = load_filing(parsed_dir, item.doc_id)
        for order in item.value:
            element = filing.elements[order] if filing else {}
            print(
                f"\n--- {item.doc_id} #{order} grade {item.relevance} {element.get('type')} "
                f"({element.get('section')})"
            )
            table = element.get("table")
            if not table:
                print(element.get("text"))
                continue
            columns = [c.get("name", "") for c in table.get("columns", [])]
            print(f"title: {table.get('title')} | units: {table.get('units')}")
            print("columns: " + " | ".join(columns))
            for row in table.get("rows", []):
                cells = " | ".join(c.get("text") or "" for c in row.get("cells", []))
                print(
                    f"  {' > '.join(row.get('path') or [row.get('label', '')])} | {cells}"
                )


def set_values(record_id: str, values_json: str, golden: Path, parsed_dir: Path) -> int:
    lines = golden.read_text(encoding="utf-8").splitlines()
    index = next(
        (i for i, line in enumerate(lines) if json.loads(line)["id"] == record_id), None
    )
    if index is None:
        raise SystemExit(f"no record {record_id}")
    raw = json.loads(lines[index])
    updated: dict = {}
    for key, val in raw.items():
        if key != "expected_values":
            updated[key] = val
        if key == "expected_answer":
            updated["expected_values"] = json.loads(values_json)
    record = GoldenRecord.model_validate_json(json.dumps(updated))

    filings = {d: load_filing(parsed_dir, d) for d in record.doc_ids}
    results = check_values(record, filings)
    for value, result in zip(record.expected_values, results, strict=True):
        status = "OK  " if result.ok else "FAIL"
        print(
            f"{status} {value.label!r} = {value.value} {value.scale or ''} {value.unit} ({value.period})"
        )
        for location in result.locations:
            print(f"       {location}")
        for problem in result.problems:
            print(f"       ! {problem}")
    if not all(r.ok for r in results):
        print("nothing written")
        return 1
    lines[index] = json.dumps(updated, ensure_ascii=False)
    golden.write_text("\n".join(lines) + "\n", encoding="utf-8")
    load_goldens(golden)
    print(f"written: {record_id} ({len(record.expected_values)} values)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("command", choices=["show", "set"])
    ap.add_argument("record_id")
    ap.add_argument("values", nargs="?", help="JSON list (set only)")
    ap.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    args = ap.parse_args()
    parsed_dir = get_settings().data_dir / "parsed"
    if args.command == "show":
        show(_record(load_goldens(args.golden), args.record_id), parsed_dir)
        return 0
    if not args.values:
        raise SystemExit("set needs a JSON list of values")
    return set_values(args.record_id, args.values, args.golden, parsed_dir)


if __name__ == "__main__":
    sys.exit(main())
