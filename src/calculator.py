"""Deterministic arithmetic tools for financial QA."""

from __future__ import annotations

import math

from src.models import CalculationPlan, Operation


class CalculationError(RuntimeError):
    """Raised when a calculation plan cannot be executed."""


class FinancialCalculator:
    """Execute typed arithmetic plans produced by the LLM."""

    def compute(self, plan: CalculationPlan) -> float | None:
        """Return the numeric result of a calculation plan."""
        operands = plan.operands
        operation = plan.operation

        if operation == Operation.NONE:
            return operands[0] if operands else None
        if operation == Operation.ADD:
            self._require_at_least(operands, 2, operation)
            return math.fsum(operands)
        if operation == Operation.SUBTRACT:
            self._require_exactly(operands, 2, operation)
            return operands[0] - operands[1]
        if operation == Operation.MULTIPLY:
            self._require_at_least(operands, 2, operation)
            result = 1.0
            for value in operands:
                result *= value
            return result
        if operation == Operation.DIVIDE:
            self._require_exactly(operands, 2, operation)
            return self._divide(operands[0], operands[1])
        if operation == Operation.RATIO:
            self._require_exactly(operands, 2, operation)
            return self._divide(operands[0], operands[1])
        if operation == Operation.PERCENT_CHANGE:
            self._require_exactly(operands, 2, operation)
            return self._divide(operands[0] - operands[1], operands[1])
        if operation == Operation.AVERAGE:
            self._require_at_least(operands, 1, operation)
            return math.fsum(operands) / len(operands)
        raise CalculationError(f"Unsupported operation: {operation}")

    def format_answer(
        self, value: float | str | None, display_as_percentage: bool = False
    ) -> str:
        """Format a numeric or textual answer for display."""
        if value is None:
            return "I could not determine the answer from the provided document."
        if isinstance(value, str):
            return value
        display_value = value * 100 if display_as_percentage else value
        formatted = f"{display_value:.6f}".rstrip("0").rstrip(".")
        return f"{formatted}%" if display_as_percentage else formatted

    def _divide(self, numerator: float, denominator: float) -> float:
        if denominator == 0:
            raise CalculationError("Cannot divide by zero")
        return numerator / denominator

    def _require_exactly(
        self, operands: list[float], expected: int, operation: Operation
    ) -> None:
        if len(operands) != expected:
            raise CalculationError(
                f"{operation.value} requires {expected} operands; got {len(operands)}"
            )

    def _require_at_least(
        self, operands: list[float], expected: int, operation: Operation
    ) -> None:
        if len(operands) < expected:
            raise CalculationError(
                f"{operation.value} requires at least {expected} operands; got {len(operands)}"
            )
