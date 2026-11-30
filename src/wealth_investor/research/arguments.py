"""Build each side's arguments from an AnalysisResult (rule mode, deterministic).

The weights follow section 6.1 of the brief. Every claim is written from the
numbers here, so the debate text never invents a figure.
"""

from __future__ import annotations

from wealth_investor.common.schemas import AnalysisResult, Argument

SENTIMENT_THRESHOLD = 0.05


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _combined_sentiment(r: AnalysisResult) -> float | None:
    values = [v for v in (r.news_sentiment, r.social_sentiment) if v is not None]
    return sum(values) / len(values) if values else None


def bull_arguments(r: AnalysisResult) -> list[Argument]:
    """The case for buying, strongest first (ties keep this order)."""

    found: list[tuple[str, str, float]] = []

    if r.expected_return > 0:
        found.append(("positive_forecast",
                      f"The {r.best_model} forecast is positive: about "
                      f"{_pct(r.expected_return)} a year.", 2))
    if r.expected_return > r.savings_rate:
        found.append(("beats_savings",
                      f"The expected {_pct(r.expected_return)} a year beats the "
                      f"{_pct(r.savings_rate)} savings rate.", 1))
    if r.news_sentiment is not None and r.news_sentiment > SENTIMENT_THRESHOLD:
        found.append(("positive_news",
                      f"News mood is positive ({r.news_sentiment:+.2f} over "
                      f"{r.news_count} articles).", 1))
    if r.social_sentiment is not None and r.social_sentiment > SENTIMENT_THRESHOLD:
        found.append(("positive_social",
                      f"Social mood is positive ({r.social_sentiment:+.2f}).", 1))

    income = max(y for y in (r.earnings_yield, r.dividend_yield, -1.0) if y is not None)
    if income > r.savings_rate:
        found.append(("yield_beats_savings",
                      f"Its income yield of {_pct(income)} beats the "
                      f"{_pct(r.savings_rate)} savings rate.", 1))
    if r.annual_volatility < 0.15:
        found.append(("low_volatility",
                      f"Volatility is low at {_pct(r.annual_volatility)} a year.", 1))
    if r.confidence >= 0.6:
        found.append(("high_confidence",
                      f"The forecast is fairly reliable (confidence {r.confidence:.2f}).", 1))

    return _ordered(found, "Bull")


def bear_arguments(r: AnalysisResult) -> list[Argument]:
    """The case against buying, strongest first (ties keep this order)."""

    found: list[tuple[str, str, float]] = []

    if r.annual_volatility > 0.25:
        found.append(("high_volatility",
                      f"Volatility is high at {_pct(r.annual_volatility)} a year.", 2))
    if r.max_drawdown > 0.20:
        found.append(("deep_drawdown",
                      f"It has fallen {_pct(r.max_drawdown)} from a past peak.", 2))
    if r.rmse > abs(r.predicted_next_return):
        found.append(("forecast_unreliable",
                      f"The model's typical error ({_pct(r.rmse)} a day) is bigger than "
                      f"its forecast ({_pct(r.predicted_next_return)} a day).", 1))

    mood = _combined_sentiment(r)
    if (mood is not None and abs(mood) > SENTIMENT_THRESHOLD
            and r.expected_return != 0 and (mood > 0) != (r.expected_return > 0)):
        found.append(("sentiment_contradicts",
                      f"Market mood ({mood:+.2f}) points the other way from the forecast.", 1))
    if r.confidence < 0.3:
        found.append(("low_confidence",
                      f"Forecast confidence is low ({r.confidence:.2f}).", 1))
    if r.savings_rate > r.expected_return:
        found.append(("savings_beats_forecast",
                      f"The {_pct(r.savings_rate)} savings rate beats the expected "
                      f"{_pct(r.expected_return)} a year with no risk.", 1))
    if r.dividend_yield is not None and r.dividend_yield < r.savings_rate:
        found.append(("dividend_below_savings",
                      f"Its dividend yield of {_pct(r.dividend_yield)} is below the "
                      f"{_pct(r.savings_rate)} savings rate.", 1))

    return _ordered(found, "Bear")


# attacker argument -> the opponent arguments it can rebut.
# From the brief's counters table; the last two rows are read as "drawdown /
# low confidence rebut the positive forecast" so the worked example in 6.4 holds.
# The Bull rows were extended (29 Nov 2026) so both sides can answer back: with
# only the brief's rows the Bull had 2 counters to the Bear's 6 and, on real
# data, never rebutted anything.
COUNTERS: dict[str, list[str]] = {
    # Bear rebuttals
    "forecast_unreliable": ["high_confidence"],
    "low_confidence": ["high_confidence", "positive_forecast"],
    "deep_drawdown": ["low_volatility", "positive_forecast"],
    "savings_beats_forecast": ["beats_savings"],
    "dividend_below_savings": ["beats_savings"],
    "sentiment_contradicts": ["positive_news", "positive_social"],
    # Bull rebuttals
    "low_volatility": ["high_volatility"],
    # "you are paid while you wait": income answers price swings and savings
    "yield_beats_savings": ["savings_beats_forecast", "high_volatility",
                            "dividend_below_savings"],
    # "it is expected to recover": a positive forecast answers a past fall
    "positive_forecast": ["deep_drawdown"],
    # "the market agrees with buying": mood answers a weak model
    "positive_news": ["forecast_unreliable", "low_confidence"],
    "positive_social": ["forecast_unreliable", "low_confidence"],
    # "the total return still beats savings": answers a low dividend
    "beats_savings": ["dividend_below_savings"],
    # "the forecast is reliable": answers price swings
    "high_confidence": ["high_volatility"],
}


def can_rebut(attacker_id: str, target_id: str) -> bool:
    return target_id in COUNTERS.get(attacker_id, [])


def _ordered(found: list[tuple[str, str, float]], side: str) -> list[Argument]:
    # sorted() is stable, so equal weights keep the table order
    found = sorted(found, key=lambda item: -item[2])
    return [Argument(id=i, side=side, claim=c, weight=w, original_weight=w)
            for i, c, w in found]
