from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from finrag.config import CACHE_DIR, RAW_DIR, SEC_RATE_LIMIT_SECONDS, SEC_USER_AGENT

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"

COMPANY_ALIASES = {
    "apple": "AAPL",
    "microsoft": "MSFT",
    "amazon": "AMZN",
    "google": "GOOGL",
    "alphabet": "GOOGL",
    "meta": "META",
    "facebook": "META",
    "tesla": "TSLA",
    "nvidia": "NVDA",
    "netflix": "NFLX",
    "jpmorgan": "JPM",
    "jp morgan": "JPM",
    "johnson & johnson": "JNJ",
    "johnson and johnson": "JNJ",
    "pepsico": "PEP",
    "pepsi": "PEP",
    "3m": "MMM",
    "amd": "AMD",
    "boeing": "BA",
    "nike": "NKE",
    "adobe": "ADBE",
    "pfizer": "PFE",
    "verizon": "VZ",
    "best buy": "BBY",
    "american express": "AXP",
    "amex": "AXP",
}


@dataclass
class FilingRef:
    ticker: str
    cik: str
    company: str
    form: str
    filing_date: str
    report_date: str
    accession: str
    primary_document: str

    @property
    def fiscal_year(self) -> int | None:
        if self.report_date and len(self.report_date) >= 4:
            return int(self.report_date[:4])
        if self.filing_date and len(self.filing_date) >= 4:
            return int(self.filing_date[:4])
        return None

    @property
    def accession_nodash(self) -> str:
        return self.accession.replace("-", "")

    @property
    def source_url(self) -> str:
        return ARCHIVE_URL.format(
            cik=str(int(self.cik)),
            accession=self.accession_nodash,
            document=self.primary_document,
        )

    @property
    def local_path(self) -> Path:
        suffix = Path(self.primary_document).suffix or ".htm"
        name = f"{self.ticker}_{self.form}_{self.report_date or self.filing_date}_{self.accession_nodash}{suffix}"
        return RAW_DIR / self.ticker / name


class EdgarClient:
    def __init__(self) -> None:
        self._last_request = 0.0
        self._tickers: dict[str, dict[str, str]] | None = None
        self.client = httpx.Client(
            headers={
                "User-Agent": SEC_USER_AGENT,
                "Accept-Encoding": "gzip, deflate",
                "Accept": "application/json, text/html, */*",
            },
            timeout=60.0,
            follow_redirects=True,
        )

    def close(self) -> None:
        self.client.close()

    def _get(self, url: str) -> httpx.Response:
        wait = SEC_RATE_LIMIT_SECONDS - (time.time() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        response = self.client.get(url)
        self._last_request = time.time()
        response.raise_for_status()
        return response

    def ticker_map(self) -> dict[str, dict[str, str]]:
        if self._tickers is not None:
            return self._tickers
        cache_path = CACHE_DIR / "company_tickers.json"
        if cache_path.exists() and time.time() - cache_path.stat().st_mtime < 7 * 86400:
            payload = json.loads(cache_path.read_text())
        else:
            payload = self._get(TICKERS_URL).json()
            cache_path.write_text(json.dumps(payload))
        mapping: dict[str, dict[str, str]] = {}
        for row in payload.values():
            ticker = str(row["ticker"]).upper()
            mapping[ticker] = {
                "ticker": ticker,
                "cik": str(row["cik_str"]).zfill(10),
                "company": row["title"],
            }
        self._tickers = mapping
        return mapping

    def resolve_company(self, query: str) -> dict[str, str] | None:
        text = query.strip()
        if not text:
            return None
        mapping = self.ticker_map()
        upper = text.upper()
        if upper in mapping:
            return mapping[upper]
        lowered = text.lower()
        if lowered in COMPANY_ALIASES:
            return mapping.get(COMPANY_ALIASES[lowered])
        for alias, ticker in COMPANY_ALIASES.items():
            if alias in lowered:
                return mapping.get(ticker)
        for row in mapping.values():
            name = row["company"].lower()
            if lowered == name or lowered in name or name in lowered:
                return row
        return None

    def detect_tickers(self, question: str) -> list[str]:
        found: list[str] = []
        mapping = self.ticker_map()
        tokens = {token.strip(".,?!").upper() for token in question.split()}
        for ticker in mapping:
            if ticker in tokens and ticker not in found:
                found.append(ticker)
        lowered = question.lower()
        for alias, ticker in COMPANY_ALIASES.items():
            if alias in lowered and ticker not in found:
                found.append(ticker)
        resolved = self.resolve_company(question)
        if resolved and resolved["ticker"] not in found and len(question.split()) <= 4:
            found.append(resolved["ticker"])
        return found

    def list_filings(
        self,
        ticker: str,
        forms: tuple[str, ...] = ("10-K", "10-Q"),
        limit_per_form: int = 4,
        years: list[int] | None = None,
    ) -> list[FilingRef]:
        info = self.resolve_company(ticker)
        if not info:
            raise ValueError(f"Unknown ticker or company: {ticker}")
        payload = self._get(SUBMISSIONS_URL.format(cik=info["cik"])).json()
        recent = payload["filings"]["recent"]
        rows = [dict(zip(recent, values)) for values in zip(*recent.values())]
        selected: list[FilingRef] = []
        counts = {form: 0 for form in forms}
        year_set = set(years or [])

        def consider(row: dict) -> bool:
            form = row.get("form")
            if form not in counts:
                return False
            report_date = row.get("reportDate") or row.get("filingDate") or ""
            year = int(report_date[:4]) if report_date[:4].isdigit() else None
            if year_set:
                if year not in year_set:
                    return False
            elif counts[form] >= limit_per_form:
                return False
            selected.append(
                FilingRef(
                    ticker=info["ticker"],
                    cik=info["cik"],
                    company=info["company"],
                    form=form,
                    filing_date=row.get("filingDate") or "",
                    report_date=row.get("reportDate") or "",
                    accession=row["accessionNumber"],
                    primary_document=row["primaryDocument"],
                )
            )
            counts[form] += 1
            return True

        for row in rows:
            consider(row)
            if year_set and year_set.issubset({filing.fiscal_year for filing in selected if filing.fiscal_year}):
                if all(any(f.form == form and f.fiscal_year in year_set for f in selected) for form in forms):
                    break
            if not year_set and all(counts[form] >= limit_per_form for form in forms):
                break
        missing_years = year_set - {filing.fiscal_year for filing in selected if filing.fiscal_year}
        if (year_set and missing_years) or (not year_set and any(counts[form] < limit_per_form for form in forms)):
            selected.extend(self._overflow_filings(info, forms, counts, limit_per_form, payload, year_set, selected))
        if year_set:
            selected = [filing for filing in selected if filing.fiscal_year in year_set]
        return selected

    def _overflow_filings(
        self,
        info: dict[str, str],
        forms: tuple[str, ...],
        counts: dict[str, int],
        limit_per_form: int,
        payload: dict[str, Any],
        years: set[int] | None = None,
        already: list[FilingRef] | None = None,
    ) -> list[FilingRef]:
        extra: list[FilingRef] = []
        have_years = {filing.fiscal_year for filing in (already or []) if filing.fiscal_year}
        for file_info in payload.get("filings", {}).get("files", []):
            if years and years.issubset(have_years):
                break
            if not years and all(counts[form] >= limit_per_form for form in forms):
                break
            overflow = self._get(f"https://data.sec.gov/submissions/{file_info['name']}").json()
            rows = [dict(zip(overflow, values)) for values in zip(*overflow.values())]
            for row in rows:
                form = row.get("form")
                report_date = row.get("reportDate") or row.get("filingDate") or ""
                year = int(report_date[:4]) if report_date[:4].isdigit() else None
                if form not in counts:
                    continue
                if years:
                    if year not in years:
                        continue
                elif counts[form] >= limit_per_form:
                    continue
                extra.append(
                    FilingRef(
                        ticker=info["ticker"],
                        cik=info["cik"],
                        company=info["company"],
                        form=form,
                        filing_date=row.get("filingDate") or "",
                        report_date=row.get("reportDate") or "",
                        accession=row["accessionNumber"],
                        primary_document=row["primaryDocument"],
                    )
                )
                counts[form] += 1
                if year:
                    have_years.add(year)
        return extra

    def download_filing(self, filing: FilingRef) -> Path:
        filing.local_path.parent.mkdir(parents=True, exist_ok=True)
        if filing.local_path.exists() and filing.local_path.stat().st_size > 1000:
            return filing.local_path
        response = self._get(filing.source_url)
        filing.local_path.write_bytes(response.content)
        meta_path = filing.local_path.with_suffix(filing.local_path.suffix + ".json")
        meta_path.write_text(
            json.dumps(
                {
                    "ticker": filing.ticker,
                    "cik": filing.cik,
                    "company": filing.company,
                    "form": filing.form,
                    "filing_date": filing.filing_date,
                    "report_date": filing.report_date,
                    "accession": filing.accession,
                    "primary_document": filing.primary_document,
                    "source_url": filing.source_url,
                    "fiscal_year": filing.fiscal_year,
                },
                indent=2,
            )
        )
        return filing.local_path
