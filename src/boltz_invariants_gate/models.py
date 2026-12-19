"""Shared data models and report formatters for invariant gates."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal

Severity = Literal["error", "warning"]


@dataclass(frozen=True)
class Violation:
    """Single deterministic invariant violation with structured provenance."""

    code: str
    gate: str
    message: str
    severity: Severity = "error"
    location: str | None = None
    issue_ref: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the violation into a JSON-compatible mapping."""
        payload: dict[str, Any] = {
            "code": self.code,
            "gate": self.gate,
            "severity": self.severity,
            "message": self.message,
        }
        if self.location is not None:
            payload["location"] = self.location
        if self.issue_ref is not None:
            payload["issue_ref"] = self.issue_ref
        if self.details:
            payload["details"] = self.details
        return payload


@dataclass(frozen=True)
class GateReport:
    """Result of executing a single verification gate."""

    gate: str
    passed: bool
    violations: tuple[Violation, ...] = ()
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def error_count(self) -> int:
        """Count error-severity violations."""
        return sum(1 for v in self.violations if v.severity == "error")

    @property
    def warning_count(self) -> int:
        """Count warning-severity violations."""
        return sum(1 for v in self.violations if v.severity == "warning")

    def to_dict(self) -> dict[str, Any]:
        """Serialize the gate report into a JSON-compatible mapping."""
        return {
            "gate": self.gate,
            "passed": self.passed,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "metrics": self.metrics,
            "violations": [v.to_dict() for v in self.violations],
        }


@dataclass(frozen=True)
class SuiteReport:
    """Aggregated verdict across one or more invariant gates."""

    reports: tuple[GateReport, ...]

    @property
    def passed(self) -> bool:
        """Return True iff every gate in the suite passed."""
        return all(report.passed for report in self.reports)

    @property
    def violations(self) -> tuple[Violation, ...]:
        """Return all violations across all gates in execution order."""
        return tuple(v for report in self.reports for v in report.violations)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the aggregated suite report into a JSON-compatible mapping."""
        return {
            "verdict": "PASS" if self.passed else "FAIL",
            "passed": self.passed,
            "gate_count": len(self.reports),
            "error_count": sum(r.error_count for r in self.reports),
            "warning_count": sum(r.warning_count for r in self.reports),
            "gates": [r.to_dict() for r in self.reports],
        }

    def to_json(self, *, indent: int = 2) -> str:
        """Render the suite report as formatted JSON."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    def to_markdown(self) -> str:
        """Render the suite report as a concise Markdown verdict table."""
        verdict = "PASS" if self.passed else "FAIL"
        lines: list[str] = [
            f"# Boltz Invariants Gate Verdict: {verdict}",
            "",
            "| Gate | Status | Errors | Warnings |",
            "| :--- | :--- | ---: | ---: |",
        ]
        for report in self.reports:
            status = "PASS" if report.passed else "FAIL"
            lines.append(
                f"| `{report.gate}` | {status} | {report.error_count} | {report.warning_count} |"
            )

        all_violations = self.violations
        if all_violations:
            lines.extend(
                [
                    "",
                    "## Violations",
                    "",
                    "| Code | Gate | Location | Issue | Message |",
                    "| :--- | :--- | :--- | :--- | :--- |",
                ]
            )
            for v in all_violations:
                loc = v.location if v.location is not None else "-"
                issue = v.issue_ref if v.issue_ref is not None else "-"
                msg = v.message.replace("|", "\\|")
                lines.append(f"| `{v.code}` | `{v.gate}` | `{loc}` | {issue} | {msg} |")
        else:
            lines.extend(["", "No invariant violations detected."])

        return "\n".join(lines) + "\n"
