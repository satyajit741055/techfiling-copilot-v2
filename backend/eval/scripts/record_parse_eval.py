"""Turn data/parsed/coverage_report.json into the committed step 0.3 eval record.

Writes eval/results/<date>_0.3.jsonl: one ``summary`` line (the baseline to compare against) and
one ``doc`` line per filing (so a single filing getting worse can't hide behind the average).

Usage (from backend/, after the parser and check_coverage.py have run):
    uv run python eval/scripts/record_parse_eval.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from datetime import date
from pathlib import Path
from statistics import mean

from techfiling.core.config import get_settings

STEP = "0.3"
CHECKS = ("words", "blocks", "facts", "structure")
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def git_state() -> dict:
    """Commit the numbers belong to, and whether uncommitted changes were present.

    eval/results/ is excluded from the dirty check: the record being (re)written there is not
    code, and counting it would make every first run of a step look dirty.
    """

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    return {
        "git_commit": git("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(
            git("status", "--porcelain", "--", ":(exclude,glob)**/eval/results/**")
        ),
    }


def doc_record(r: dict) -> dict:
    facts = r["facts"]
    return {
        "kind": "doc",
        "doc_id": r["doc_id"],
        "verdict": r["verdict"],
        "confidence": r["confidence"],
        **{k: r["scores"][k] for k in CHECKS},
        "facts_visible": facts["visible"],
        "facts_missing": facts.get("missing", 0),
        "facts_value_mismatch": facts.get("linked_value_mismatch", 0),
        "lost_html_rows": r["structure"].get("lost_html_rows", 0),
        "sections_ok": r["sections"]["ok"],
    }


def summary_record(docs: list[dict], n_errors: int) -> dict:
    verdicts = Counter(d["verdict"] for d in docs)
    return {
        "kind": "summary",
        "metric": "parse_coverage",
        "n_filings": len(docs) + n_errors,
        "n_no_parsed_output": n_errors,
        "verdicts": {v: verdicts.get(v, 0) for v in ("PASS", "WARN", "FAIL")},
        "confidence_mean": round(mean(d["confidence"] for d in docs), 4),
        "confidence_min": min(d["confidence"] for d in docs),
        **{f"{k}_mean": round(mean(d[k] for d in docs), 4) for k in CHECKS},
        **{f"{k}_min": min(d[k] for d in docs) for k in CHECKS},
        "facts_missing_total": sum(d["facts_missing"] for d in docs),
        "facts_value_mismatch_total": sum(d["facts_value_mismatch"] for d in docs),
        "sections_ok": sum(d["sections_ok"] for d in docs),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--report", type=Path, help="default: <data_dir>/parsed/coverage_report.json"
    )
    ap.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = ap.parse_args()
    report_path = (
        args.report or get_settings().data_dir / "parsed" / "coverage_report.json"
    )

    reports = json.loads(report_path.read_text(encoding="utf-8"))
    docs = [doc_record(r) for r in reports if "error" not in r]
    n_errors = len(reports) - len(docs)
    run = {"date": date.today().isoformat(), "step": STEP, **git_state()}

    lines = [{**run, **summary_record(docs, n_errors)}] + [{**run, **d} for d in docs]
    out = args.out_dir / f"{run['date']}_{STEP}.jsonl"
    out.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")

    s = lines[0]
    print(
        f"{out}: {s['verdicts']} | confidence mean {s['confidence_mean']:.2%} min {s['confidence_min']:.2%}"
    )
    print(
        f"commit {run['git_commit']}{' (dirty: uncommitted changes!)' if run['git_dirty'] else ''}"
    )


if __name__ == "__main__":
    main()
