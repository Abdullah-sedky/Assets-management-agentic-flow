import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


MODULE_PATH = (
    Path(__file__).resolve().parents[3]
    / "src"
    / "wealth_investor"
    / "agents"
    / "data_agent"
    / "supplemental_data.py"
)
SPEC = importlib.util.spec_from_file_location("supplemental_data", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_vader_labels_clear_headlines() -> None:
    analyzer = MODULE.VaderHeadlineSentiment()

    positive_label, positive_score = analyzer.analyze(
        "Company reports excellent record profit and strong growth"
    )
    negative_label, negative_score = analyzer.analyze(
        "Company suffers terrible losses and bankruptcy risk"
    )

    assert positive_label == "positive"
    assert positive_score > 0
    assert negative_label == "negative"
    assert negative_score < 0


def test_normalize_news_adds_sentiment() -> None:
    class FakeAnalyzer:
        def analyze(self, text):
            assert text == "Revenue rises"
            return "positive", 0.75

    collected = datetime(2026, 11, 21, 12, tzinfo=timezone.utc)
    result = MODULE.normalize_news(
        "aapl",
        {
            "id": 123,
            "headline": "Revenue rises",
            "summary": "Quarterly revenue increased.",
            "source": "Example News",
            "url": "https://example.com/article",
            "datetime": 1795262400,
        },
        FakeAnalyzer(),
        collected,
    )

    assert result.news_id == "123"
    assert result.symbol == "AAPL"
    assert result.sentiment_label == "positive"
    assert result.sentiment_score == 0.75


def test_configured_savings_rates_are_validated(tmp_path: Path) -> None:
    path = tmp_path / "rates.json"
    path.write_text(
        json.dumps(
            {
                "products": [
                    {
                        "product_key": "bank-usd-savings",
                        "bank_name": "Example Bank",
                        "product_name": "USD Savings",
                        "currency": "usd",
                        "annual_rate": 0.04,
                        "minimum_balance": 100,
                        "maximum_balance": 10000,
                        "interest_frequency": "monthly",
                        "effective_date": "2026-11-21",
                        "source": "https://example.com/rates",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    rates = MODULE.ConfiguredSavingsRateProvider(path).fetch()

    assert len(rates) == 1
    assert rates[0].currency == "USD"
    assert rates[0].annual_rate == 0.04
    assert rates[0].minimum_balance == 100
    assert rates[0].maximum_balance == 10000
    assert rates[0].interest_frequency == "monthly"


def test_savings_rate_rejects_percentage_instead_of_decimal(tmp_path: Path) -> None:
    path = tmp_path / "rates.json"
    path.write_text(
        json.dumps(
            {
                "products": [
                    {
                        "product_key": "bad-rate",
                        "bank_name": "Example Bank",
                        "product_name": "USD Savings",
                        "currency": "USD",
                        "annual_rate": 4,
                        "minimum_balance": 0,
                        "maximum_balance": 10000,
                        "interest_frequency": "monthly",
                        "effective_date": "2026-11-21",
                        "source": "https://example.com/rates",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    try:
        MODULE.ConfiguredSavingsRateProvider(path).fetch()
    except ValueError as error:
        assert "annual_rate must be 0 to 1" in str(error)
    else:
        raise AssertionError("Expected percentage-format rate to be rejected")


def test_banque_misr_pdf_parser_extracts_usd_tiers() -> None:
    text = """
    Banque Misr Interest Rates 1 November 2026
    Al Mongez Saving Account in US Dollar (USD)
    TIERS INTEREST RATE
    From 100 to less Than 5,000 1.77760%
    From 5,000 to less Than 10,000 1.87760%
    From 10,000 to 20,000 1.87760%
    Minimum amount for the account opening USD 50
    Minimum amount for interest calculation USD 100
    Maximum amount for interest calculation USD 20,000
    Interest Frequency MONTHLY
    Al Mongez Saving Account in Euro (EUR)
    """

    rates = MODULE.parse_banque_misr_al_mongez_usd_rates(
        text, "https://example.com/official.pdf"
    )

    assert len(rates) == 3
    assert rates[0].annual_rate == 0.017776
    assert rates[1].minimum_balance == 5000
    assert rates[2].maximum_balance == 20000
    assert rates[0].effective_date.isoformat() == "2026-11-01"
