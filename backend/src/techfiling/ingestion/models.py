"""Data contracts for the ingestion pipeline. The manifest is the hand-off from download (0.2) to parse (0.3)."""

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel

MANIFEST_FILE_NAME = "manifest.json"


class SubmissionFiling(BaseModel):
    """One 10-K row from the SEC submissions JSON."""

    accession_number: str
    primary_document: str
    filing_date: date
    report_date: date

    @property
    def fiscal_year(self) -> int:
        return self.report_date.year


class FilingRecord(BaseModel):
    ticker: str
    cik: str
    fiscal_year: int
    form: Literal["10-K"] = "10-K"
    accession_number: str
    primary_document: str
    filing_date: date
    report_date: date
    source_url: str
    file_name: str
    content_sha256: str
    status: Literal["downloaded", "skipped"]


class Manifest(BaseModel):
    source: Literal["SEC EDGAR"] = "SEC EDGAR"
    generated_at_utc: datetime
    start_year: int
    end_year: int
    filings: list[FilingRecord]
