"""TSDiag diagnostic infrastructure."""
from tsdiag.diagnose.oracle import get_oracle, monte_carlo_oracle_mse
from tsdiag.diagnose.features import catch22_features
from tsdiag.diagnose.error_decompose import decompose_errors, ErrorDecomposition
from tsdiag.diagnose.coverage import coverage_report

__all__ = [
    "get_oracle",
    "monte_carlo_oracle_mse",
    "catch22_features",
    "decompose_errors",
    "ErrorDecomposition",
    "coverage_report",
]
