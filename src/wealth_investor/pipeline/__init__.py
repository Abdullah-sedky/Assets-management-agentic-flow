"""Public interface for the pipeline."""

from .loop import LoopResult, run_guarded_loop
from .run_pipeline import PipelineResult, run_pipeline

__all__ = [
    "LoopResult",
    "PipelineResult",
    "run_guarded_loop",
    "run_pipeline",
]
