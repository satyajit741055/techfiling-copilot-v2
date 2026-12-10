"""Download SEC 10-K filings (FY2021-FY2025 by default) and write a typed manifest."""

from __future__ import annotations

import argparse
import hashlib
import re
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from techfiling.core.config import get_settings
from techfiling.ingestion.models import (
    MANIFEST_FILE_NAME,
    FilingRecord,
    Manifest,
    SubmissionFiling,
)
from techfiling.ingestion.sec_client import SecClient

COMPANY_CIKS = {
    "AAPL": "0000320193",
    "MSFT": "0000789019",
    "TSLA": "0001318605",
}
DEFAULT_START_YEAR = 2021
DEFAULT_END_YEAR = 2025
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions"
SEC_ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data"
CDN_INJECTED_SCRIPT = re.compile(
    rb'<script type="text/javascript"\s+src="/[^"]+"></script>'
)


def extract_10k_filings(submission_page: dict[str, Any]) -> list[SubmissionFiling]:
    columns = (
        submission_page["filings"]["recent"]
        if "filings" in submission_page
        else submission_page
    )
    rows = zip(
        columns["form"],
        columns["accessionNumber"],
        columns["primaryDocument"],
        columns["filingDate"],
        columns["reportDate"],
        strict=True,
    )
    return [
        SubmissionFiling(
            accession_number=accession,
            primary_document=document,
            filing_date=filing_date,
            report_date=report_date,
        )
        for form, accession, document, filing_date, report_date in rows
        if form == "10-K"
    ]


def select_by_fiscal_year(
    filings: list[SubmissionFiling], years: range
) -> dict[int, SubmissionFiling]:
    by_year: dict[int, list[SubmissionFiling]] = defaultdict(list)
    for filing in {f.accession_number: f for f in filings}.values():
        if filing.fiscal_year in years:
            by_year[filing.fiscal_year].append(filing)
    duplicates = {
        year: [f.accession_number for f in found]
        for year, found in by_year.items()
        if len(found) > 1
    }
    if duplicates:
        raise ValueError(f"More than one 10-K for the same fiscal year: {duplicates}")
    return {year: found[0] for year, found in sorted(by_year.items())}


def find_10k_filings(
    client: SecClient, cik: str, years: range
) -> dict[int, SubmissionFiling]:
    submission = client.get_json(f"{SEC_SUBMISSIONS_URL}/CIK{cik}.json")
    filings = extract_10k_filings(submission)
    for older_page in submission["filings"].get("files", []):
        if set(years) <= {f.fiscal_year for f in filings}:
            break
        filings += extract_10k_filings(
            client.get_json(f"{SEC_SUBMISSIONS_URL}/{older_page['name']}")
        )
    return select_by_fiscal_year(filings, years)


def content_sha256(content: bytes) -> str:
    """Hash without the bot-protection script SEC's CDN injects (random path on every response)."""
    return hashlib.sha256(CDN_INJECTED_SCRIPT.sub(b"", content)).hexdigest()


def archive_url(cik: str, filing: SubmissionFiling) -> str:
    accession_path = filing.accession_number.replace("-", "")
    return f"{SEC_ARCHIVES_URL}/{int(cik)}/{accession_path}/{filing.primary_document}"


def write_atomic(path: Path, content: bytes) -> None:
    tmp_path = path.with_name(path.name + ".part")
    tmp_path.write_bytes(content)
    tmp_path.replace(path)


def download_filing(
    client: SecClient,
    ticker: str,
    cik: str,
    filing: SubmissionFiling,
    output_dir: Path,
    force: bool,
) -> FilingRecord:
    path = output_dir / f"{ticker}_10-K_{filing.fiscal_year}.html"
    source_url = archive_url(cik, filing)
    if path.exists() and not force:
        content = path.read_bytes()
        status = "skipped"
    else:
        content = client.get_bytes(source_url)
        write_atomic(path, content)
        status = "downloaded"
    return FilingRecord(
        ticker=ticker,
        cik=cik,
        fiscal_year=filing.fiscal_year,
        accession_number=filing.accession_number,
        primary_document=filing.primary_document,
        filing_date=filing.filing_date,
        report_date=filing.report_date,
        source_url=source_url,
        file_name=path.name,
        content_sha256=content_sha256(content),
        status=status,
    )


def download_filings(
    client: SecClient,
    output_dir: Path,
    start_year: int = DEFAULT_START_YEAR,
    end_year: int = DEFAULT_END_YEAR,
    force: bool = False,
) -> Manifest:
    years = range(start_year, end_year + 1)

    selected: dict[str, dict[int, SubmissionFiling]] = {}
    for ticker, cik in COMPANY_CIKS.items():
        print(f"Finding {ticker} 10-K filings...")
        selected[ticker] = find_10k_filings(client, cik, years)
        missing = sorted(set(years) - selected[ticker].keys())
        if missing:
            raise RuntimeError(f"{ticker}: no 10-K found for fiscal years {missing}")

    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[FilingRecord] = []
    for ticker, filings in selected.items():
        for filing in filings.values():
            record = download_filing(
                client, ticker, COMPANY_CIKS[ticker], filing, output_dir, force
            )
            records.append(record)
            print(
                f"  {ticker} FY{record.fiscal_year}: {record.status} {record.file_name}"
            )

    manifest = Manifest(
        generated_at_utc=datetime.now(UTC),
        start_year=start_year,
        end_year=end_year,
        filings=records,
    )
    (output_dir / MANIFEST_FILE_NAME).write_text(
        manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download 10-K filings for the RAG corpus."
    )
    parser.add_argument(
        "--output-dir", type=Path, default=get_settings().data_dir / "raw"
    )
    parser.add_argument(
        "--start-year",
        type=int,
        default=DEFAULT_START_YEAR,
        help="First fiscal year, inclusive (default: %(default)s)",
    )
    parser.add_argument(
        "--end-year",
        type=int,
        default=DEFAULT_END_YEAR,
        help="Last fiscal year, inclusive (default: %(default)s)",
    )
    parser.add_argument(
        "--force", action="store_true", help="Re-download files that already exist"
    )
    args = parser.parse_args()
    if args.start_year > args.end_year:
        parser.error("--start-year must be less than or equal to --end-year")
    return args


def main() -> None:
    args = parse_args()
    settings = get_settings()
    with SecClient(
        settings.sec_user_agent, settings.sec_max_requests_per_second
    ) as client:
        manifest = download_filings(
            client, args.output_dir, args.start_year, args.end_year, force=args.force
        )
    downloaded = sum(record.status == "downloaded" for record in manifest.filings)
    print(
        f"Finished: {downloaded} downloaded, {len(manifest.filings) - downloaded} already present"
    )
    print(f"Manifest: {args.output_dir / MANIFEST_FILE_NAME}")


if __name__ == "__main__":
    main()
