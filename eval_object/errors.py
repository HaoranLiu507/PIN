"""Hard-failure error for the object evaluator."""

from __future__ import annotations


class EvaluationError(RuntimeError):
    """Abort the run with a non-zero process status."""
