"""Analysis Agent package API; import CLI lazily to avoid runpy warnings."""

from .forecasting import forecast_returns
from .risk_metrics import calculate_risk_metrics

__all__ = ["forecast_returns", "calculate_risk_metrics", "analyze_assets", "run_analysis"]


def __getattr__(name):
    if name in {"analyze_assets", "run_analysis"}:
        from .analysis_agent import analyze_assets, run_analysis
        return {"analyze_assets": analyze_assets, "run_analysis": run_analysis}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
