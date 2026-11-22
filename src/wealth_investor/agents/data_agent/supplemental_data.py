"""Financial-news sentiment and bank savings-rate inputs for the Data Agent."""

from __future__ import annotations

import json
import re
from io import BytesIO
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class FinancialNews:
    news_id: str
    symbol: str
    headline: str
    summary: str
    source: str
    url: str
    published_at: datetime
    sentiment_label: str
    sentiment_score: float
    collected_at: datetime


@dataclass(frozen=True)
class BankSavingsRate:
    product_key: str
    bank_name: str
    product_name: str
    currency: str
    annual_rate: float
    minimum_balance: float
    maximum_balance: float | None
    interest_frequency: str
    effective_date: date
    source: str
    collected_at: datetime


class CompanyNewsProvider(Protocol):
    def fetch(
        self, symbols: tuple[str, ...], start_date: date, end_date: date
    ) -> list[tuple[str, dict[str, Any]]]:
        """Return `(requested_symbol, raw_article)` pairs."""


class SentimentAnalyzer(Protocol):
    def analyze(self, text: str) -> tuple[str, float]:
        """Return a positive, neutral, or negative label and score."""


class SavingsRateProvider(Protocol):
    def fetch(self) -> list[BankSavingsRate]:
        """Return validated savings products."""


class FinnhubCompanyNewsProvider:
    """Retrieve recent company news through Finnhub's REST API."""

    def __init__(self, api_key: str) -> None:
        try:
            import finnhub
        except ImportError as error:
            raise RuntimeError(
                "finnhub-python is required. Reinstall the Data Agent requirements."
            ) from error
        self.client = finnhub.Client(api_key=api_key)

    def fetch(
        self, symbols: tuple[str, ...], start_date: date, end_date: date
    ) -> list[tuple[str, dict[str, Any]]]:
        articles: list[tuple[str, dict[str, Any]]] = []
        for symbol in symbols:
            response = self.client.company_news(
                symbol,
                _from=start_date.isoformat(),
                to=end_date.isoformat(),
            )
            if not isinstance(response, list):
                continue
            articles.extend(
                (symbol, item) for item in response if isinstance(item, dict)
            )
        return articles


class VaderHeadlineSentiment:
    """Small local sentiment classifier suitable for short news headlines."""

    def __init__(self) -> None:
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        except ImportError as error:
            raise RuntimeError(
                "vaderSentiment is required. Reinstall the Data Agent requirements."
            ) from error
        self.analyzer = SentimentIntensityAnalyzer()

    def analyze(self, text: str) -> tuple[str, float]:
        score = float(self.analyzer.polarity_scores(text)["compound"])
        if score >= 0.05:
            return "positive", score
        if score <= -0.05:
            return "negative", score
        return "neutral", score


def normalize_news(
    symbol: str,
    raw: dict[str, Any],
    analyzer: SentimentAnalyzer,
    collected_at: datetime,
) -> FinancialNews:
    """Validate a Finnhub article and attach local headline sentiment."""
    news_id = str(raw.get("id", "")).strip()
    headline = str(raw.get("headline", "")).strip()
    if not news_id or not headline:
        raise ValueError("News article requires an id and headline")
    try:
        published_timestamp = int(raw["datetime"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("News article requires a numeric datetime") from error
    if published_timestamp <= 0:
        raise ValueError("News datetime must be positive")
    label, score = analyzer.analyze(headline)
    if label not in {"positive", "neutral", "negative"}:
        raise ValueError(f"Unsupported sentiment label: {label}")
    return FinancialNews(
        news_id=news_id,
        symbol=symbol.strip().upper(),
        headline=headline,
        summary=str(raw.get("summary", "")).strip(),
        source=str(raw.get("source", "Finnhub")).strip() or "Finnhub",
        url=str(raw.get("url", "")).strip(),
        published_at=datetime.fromtimestamp(published_timestamp, tz=timezone.utc),
        sentiment_label=label,
        sentiment_score=float(score),
        collected_at=collected_at.astimezone(timezone.utc),
    )


class ConfiguredSavingsRateProvider:
    """Load verified bank products from a team-maintained JSON configuration."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def fetch(self) -> list[BankSavingsRate]:
        with self.path.open(encoding="utf-8") as stream:
            payload = json.load(stream)
        products = payload.get("products")
        if not isinstance(products, list):
            raise ValueError("Savings-rate configuration requires a products list")
        collected_at = datetime.now(timezone.utc)
        rates: list[BankSavingsRate] = []
        keys: set[str] = set()
        for index, product in enumerate(products):
            if not isinstance(product, dict):
                raise ValueError(f"Savings product at index {index} must be an object")
            required = {
                "product_key",
                "bank_name",
                "product_name",
                "currency",
                "annual_rate",
                "minimum_balance",
                "maximum_balance",
                "interest_frequency",
                "effective_date",
                "source",
            }
            missing = required - product.keys()
            if missing:
                raise ValueError(
                    f"Savings product at index {index} is missing: {sorted(missing)}"
                )
            key = str(product["product_key"]).strip()
            if not key or key in keys:
                raise ValueError(f"Invalid or duplicate savings product key: {key}")
            keys.add(key)
            bank_name = str(product["bank_name"]).strip()
            product_name = str(product["product_name"]).strip()
            currency = str(product["currency"]).strip().upper()
            source = str(product["source"]).strip()
            interest_frequency = str(product["interest_frequency"]).strip().lower()
            if not bank_name or not product_name or not source or not interest_frequency:
                raise ValueError(f"Savings product {key} contains an empty field")
            if currency != "USD":
                raise ValueError(f"Savings product {key} currency must be USD")
            try:
                annual_rate = float(product["annual_rate"])
                minimum_balance = float(product["minimum_balance"])
                maximum_value = product["maximum_balance"]
                maximum_balance = (
                    None if maximum_value is None else float(maximum_value)
                )
                effective_date = date.fromisoformat(str(product["effective_date"]))
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Savings product {key} contains an invalid number or date"
                ) from error
            if not 0 <= annual_rate <= 1:
                raise ValueError(f"Savings product {key} annual_rate must be 0 to 1")
            if minimum_balance < 0:
                raise ValueError(
                    f"Savings product {key} minimum_balance cannot be negative"
                )
            if maximum_balance is not None and maximum_balance <= minimum_balance:
                raise ValueError(
                    f"Savings product {key} maximum_balance must exceed minimum_balance"
                )
            rates.append(
                BankSavingsRate(
                    product_key=key,
                    bank_name=bank_name,
                    product_name=product_name,
                    currency=currency,
                    annual_rate=annual_rate,
                    minimum_balance=minimum_balance,
                    maximum_balance=maximum_balance,
                    interest_frequency=interest_frequency,
                    effective_date=effective_date,
                    source=source,
                    collected_at=collected_at,
                )
            )
        return rates


def parse_banque_misr_al_mongez_usd_rates(
    text: str, source: str, collected_at: datetime | None = None
) -> list[BankSavingsRate]:
    """Extract the Al Mongez USD tiers from Banque Misr's official rate sheet."""
    normalized = re.sub(r"\s+", " ", text)
    section_match = re.search(
        r"Al Mongez Saving Account in US Dollar\s*\(USD\)(.*?)"
        r"Al Mongez Saving Account in Euro",
        normalized,
        flags=re.IGNORECASE,
    )
    if section_match is None:
        raise ValueError("Al Mongez USD savings section was not found in the PDF")
    section = section_match.group(1)
    tier_patterns = [
        (
            "banque-misr-al-mongez-usd-100-4999",
            "Al Mongez USD Savings - USD 100 to below 5,000",
            100.0,
            5000.0,
            r"From 100 to less Than 5,?000\s+(\d+(?:\.\d+)?)%",
        ),
        (
            "banque-misr-al-mongez-usd-5000-9999",
            "Al Mongez USD Savings - USD 5,000 to below 10,000",
            5000.0,
            10000.0,
            r"From 5,?000 to less Than 10,?000\s+(\d+(?:\.\d+)?)%",
        ),
        (
            "banque-misr-al-mongez-usd-10000-20000",
            "Al Mongez USD Savings - USD 10,000 to 20,000",
            10000.0,
            20000.0,
            r"From 10,?000 to 20,?000\s+(\d+(?:\.\d+)?)%",
        ),
    ]
    date_match = re.search(
        r"\b(\d{1,2}\s+[A-Za-z]+\s+\d{4})\b", normalized
    )
    if date_match is None:
        raise ValueError("The Banque Misr rate-sheet effective date was not found")
    effective_date = datetime.strptime(date_match.group(1), "%d %B %Y").date()
    timestamp = collected_at or datetime.now(timezone.utc)
    rates: list[BankSavingsRate] = []
    for key, name, minimum, maximum, pattern in tier_patterns:
        match = re.search(pattern, section, flags=re.IGNORECASE)
        if match is None:
            raise ValueError(f"Rate was not found for tier {key}")
        rates.append(
            BankSavingsRate(
                product_key=key,
                bank_name="Banque Misr",
                product_name=name,
                currency="USD",
                annual_rate=float(match.group(1)) / 100,
                minimum_balance=minimum,
                maximum_balance=maximum,
                interest_frequency="monthly",
                effective_date=effective_date,
                source=source,
                collected_at=timestamp,
            )
        )
    return rates


class BanqueMisrPdfSavingsRateProvider:
    """Refresh USD savings tiers from Banque Misr's official PDF each day."""

    def __init__(
        self,
        url: str,
        fallback_path: Path | None = None,
        timeout_seconds: int = 20,
    ) -> None:
        self.url = url
        self.fallback_path = fallback_path
        self.timeout_seconds = timeout_seconds
        self.last_fetch_mode = "not_started"

    def fetch(self) -> list[BankSavingsRate]:
        try:
            import requests
            from pypdf import PdfReader

            response = requests.get(
                self.url,
                timeout=self.timeout_seconds,
                headers={"User-Agent": "WealthInvestorDataAgent/1.0"},
            )
            response.raise_for_status()
            reader = PdfReader(BytesIO(response.content))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
            rates = parse_banque_misr_al_mongez_usd_rates(text, self.url)
            self.last_fetch_mode = "official_pdf"
            return rates
        except Exception:
            if self.fallback_path is None:
                raise
            rates = ConfiguredSavingsRateProvider(self.fallback_path).fetch()
            self.last_fetch_mode = "verified_fallback"
            return rates
