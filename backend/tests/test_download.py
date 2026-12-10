from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from techfiling.ingestion import download
from techfiling.ingestion.download import (
    content_sha256,
    download_filings,
    extract_10k_filings,
    find_10k_filings,
    select_by_fiscal_year,
)
from techfiling.ingestion.models import MANIFEST_FILE_NAME, Manifest, SubmissionFiling
from techfiling.ingestion.sec_client import SecClient

Row = tuple[str, str, str, str, str]


def page(rows: list[Row]) -> dict[str, list[str]]:
    keys = ["form", "accessionNumber", "primaryDocument", "filingDate", "reportDate"]
    return {key: [row[i] for row in rows] for i, key in enumerate(keys)}


def submission(rows: list[Row], older_pages: list[str] | None = None) -> dict[str, Any]:
    files = [{"name": name} for name in older_pages or []]
    return {"filings": {"recent": page(rows), "files": files}}


def ten_k(year: int, cik: str = "1", report_month_day: str = "09-28") -> Row:
    return (
        "10-K",
        f"{cik}-{year}",
        f"doc{year}.htm",
        f"{year}-11-01",
        f"{year}-{report_month_day}",
    )


class FakeSec:
    def __init__(self, json_by_url: dict[str, Any]) -> None:
        self.json_by_url = json_by_url
        self.requests: list[str] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.requests.append(url)
        if url in self.json_by_url:
            return httpx.Response(200, json=self.json_by_url[url])
        if "/Archives/" in url:
            return httpx.Response(200, content=f"<html>{url}</html>".encode())
        return httpx.Response(404)

    def client(self) -> SecClient:
        return SecClient(
            "Test test@example.com", 1000.0, transport=httpx.MockTransport(self.handler)
        )

    def archive_requests(self) -> list[str]:
        return [url for url in self.requests if "/Archives/" in url]


def submissions_url(cik: str) -> str:
    return f"{download.SEC_SUBMISSIONS_URL}/CIK{cik}.json"


def test_extract_keeps_only_exact_10k() -> None:
    rows = [
        ten_k(2024),
        ("10-K/A", "a", "a.htm", "2025-01-10", "2024-09-28"),
        ("10-Q", "q", "q.htm", "2024-08-01", "2024-06-29"),
    ]
    filings = extract_10k_filings(submission(rows))
    assert [f.accession_number for f in filings] == ["1-2024"]


def test_fiscal_year_comes_from_report_date_not_filing_date() -> None:
    tsla = SubmissionFiling(
        accession_number="x",
        primary_document="x.htm",
        filing_date="2025-01-29",
        report_date="2024-12-31",
    )
    assert tsla.fiscal_year == 2024


def test_missing_report_date_fails_closed() -> None:
    with pytest.raises(ValidationError):
        extract_10k_filings(submission([("10-K", "x", "x.htm", "2024-11-01", "")]))


def test_select_filters_to_year_range_and_dedupes_accessions() -> None:
    filings = extract_10k_filings(
        submission([ten_k(y) for y in (2020, 2021, 2021, 2022, 2026)])
    )
    assert list(select_by_fiscal_year(filings, range(2021, 2026))) == [2021, 2022]


def test_select_rejects_two_different_10ks_for_one_year() -> None:
    rows = [ten_k(2024), ("10-K", "other", "o.htm", "2024-12-01", "2024-09-28")]
    with pytest.raises(ValueError, match="2024"):
        select_by_fiscal_year(extract_10k_filings(submission(rows)), range(2024, 2025))


def test_find_reads_older_pages_only_when_years_are_missing() -> None:
    older = f"{download.SEC_SUBMISSIONS_URL}/CIK1-submissions-001.json"
    fake = FakeSec(
        {
            submissions_url("1"): submission(
                [ten_k(2024), ten_k(2025)], older_pages=["CIK1-submissions-001.json"]
            ),
            older: page([ten_k(2021), ten_k(2022), ten_k(2023)]),
        }
    )
    with fake.client() as client:
        assert list(find_10k_filings(client, "1", range(2024, 2026))) == [2024, 2025]
        assert older not in fake.requests
        assert list(find_10k_filings(client, "1", range(2021, 2026))) == [
            2021,
            2022,
            2023,
            2024,
            2025,
        ]
        assert older in fake.requests


@pytest.fixture
def three_companies(monkeypatch: pytest.MonkeyPatch) -> FakeSec:
    ciks = {"AAPL": "1", "MSFT": "2", "TSLA": "3"}
    monkeypatch.setattr(download, "COMPANY_CIKS", ciks)
    return FakeSec(
        {
            submissions_url(cik): submission([ten_k(2024, cik), ten_k(2025, cik)])
            for cik in ciks.values()
        }
    )


def test_download_writes_files_and_valid_manifest(
    three_companies: FakeSec, tmp_path: Path
) -> None:
    with three_companies.client() as client:
        manifest = download_filings(client, tmp_path, 2024, 2025)

    assert len(manifest.filings) == 6
    assert {r.status for r in manifest.filings} == {"downloaded"}
    assert (tmp_path / "TSLA_10-K_2025.html").is_file()
    assert not list(tmp_path.glob("*.part"))
    reloaded = Manifest.model_validate_json(
        (tmp_path / MANIFEST_FILE_NAME).read_text(encoding="utf-8")
    )
    assert reloaded == manifest


def test_second_run_is_idempotent_and_force_redownloads(
    three_companies: FakeSec, tmp_path: Path
) -> None:
    with three_companies.client() as client:
        first = download_filings(client, tmp_path, 2024, 2025)
        three_companies.requests.clear()
        second = download_filings(client, tmp_path, 2024, 2025)
        assert three_companies.archive_requests() == []
        assert {r.status for r in second.filings} == {"skipped"}
        assert [r.content_sha256 for r in second.filings] == [
            r.content_sha256 for r in first.filings
        ]

        three_companies.requests.clear()
        download_filings(client, tmp_path, 2024, 2025, force=True)
        assert len(three_companies.archive_requests()) == 6


def test_missing_year_fails_before_any_download(
    three_companies: FakeSec, tmp_path: Path
) -> None:
    with three_companies.client() as client, pytest.raises(RuntimeError, match="2023"):
        download_filings(client, tmp_path, 2023, 2025)
    assert three_companies.archive_requests() == []


def test_content_hash_ignores_cdn_script_but_not_real_changes() -> None:
    body = b"<html><p>Revenue 391,035</p></div>"
    a = (
        body
        + b'<script type="text/javascript"  src="/l4yM8x/Xt9y/2aTN"></script></body></html>'
    )
    b = (
        body
        + b'<script type="text/javascript"  src="/xSSjOa/YcdAV5/X"></script></body></html>'
    )
    changed = a.replace(b"391,035", b"391,036")
    assert content_sha256(a) == content_sha256(b)
    assert content_sha256(a) != content_sha256(changed)
