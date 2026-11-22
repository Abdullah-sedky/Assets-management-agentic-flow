
"""Public interface for the Analysis Agent."""

from .analysis_agent import analyze_assets
from .forecasting import forecast_returns
from .risk_metrics import calculate_risk_metrics

__all__ = [
    "analyze_assets",
    "forecast_returns",
    "calculate_risk_metrics",
]
