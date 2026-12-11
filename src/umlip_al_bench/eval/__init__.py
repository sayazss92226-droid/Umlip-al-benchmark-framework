"""Benchmark evaluation and UQ calibration metrics implementing BenchmarkEvaluator."""

from umlip_al_bench.eval.evaluator import (
    StandardBenchmarkEvaluator,
    eval_metrics_to_dict,
    save_learning_curve,
)
from umlip_al_bench.eval.metrics import (
    compute_error_metrics,
    compute_uq_spearman_rho,
)

__all__ = [
    "StandardBenchmarkEvaluator",
    "compute_error_metrics",
    "compute_uq_spearman_rho",
    "eval_metrics_to_dict",
    "save_learning_curve",
]
