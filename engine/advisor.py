"""Member 4: Policy rule evaluator and synthetic persona profile provider."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from shared.config import get_config
from shared.schemas import BudgetReport


class BudgetAdvisor:
    """Evaluates a BudgetReport against synthetic policy thresholds and supplies profiles."""

    def __init__(
        self,
        rules_path: Path | None = None,
        profiles_path: Path | None = None,
    ) -> None:
        cfg = get_config()
        self._rules = json.loads(
            (rules_path or cfg.rules_path).read_text(encoding="utf-8")
        )
        self._profiles_payload = json.loads(
            (profiles_path or cfg.profiles_path).read_text(encoding="utf-8")
        )

    def list_profiles(self) -> dict[str, dict[str, Any]]:
        """Return all available synthetic budget profiles."""
        return dict(self._profiles_payload.get("profiles", {}))

    def get_profile(self, name: str | None) -> tuple[str, dict[str, Any]] | None:
        """Find a synthetic profile by exact or partial key/label match."""
        profiles = self.list_profiles()
        if not profiles:
            return None
        if not name:
            first_key = next(iter(profiles))
            return first_key, profiles[first_key]

        needle = name.strip().lower().replace(" ", "_")
        if needle in profiles:
            return needle, profiles[needle]

        for key, data in profiles.items():
            label = str(data.get("label", "")).lower()
            if needle in key.lower() or needle.replace("_", " ") in label:
                return key, data
        return None

    def evaluate(self, report: BudgetReport) -> BudgetReport:
        """Populate alerts and recommendations on a BudgetReport based on policy rules."""
        thresholds = self._rules.get("thresholds", {})
        rec_texts = self._rules.get("recommendations", {})
        alerts: list[str] = []
        recommendations: list[str] = []

        if report.total_income <= 0:
            if report.total_expenses > 0:
                alerts.append("Monthly income is not set yet.")
                recommendations.append(rec_texts.get("missing_income", ""))
            report.alerts = alerts
            report.recommendations = [r for r in recommendations if r]
            return report

        if report.net_balance < 0:
            deficit = abs(report.net_balance)
            alerts.append(
                f"Budget deficit of INR {deficit:,.2f}: expenses exceed income."
            )
            recommendations.append(rec_texts.get("deficit", ""))

        housing_metric = report.category_breakdown.get("housing")
        housing_cap = float(thresholds.get("housing_max_pct", 35.0))
        if housing_metric and housing_metric.pct_of_income > housing_cap:
            alerts.append(
                f"Housing is {housing_metric.pct_of_income:.1f}% of income "
                f"(recommended <= {housing_cap:.0f}%)."
            )
            recommendations.append(rec_texts.get("housing_high", ""))

        dining_metric = report.category_breakdown.get("dining_entertainment")
        dining_cap = float(thresholds.get("dining_max_pct", 15.0))
        if dining_metric and dining_metric.pct_of_income > dining_cap:
            alerts.append(
                f"Dining & entertainment is {dining_metric.pct_of_income:.1f}% of income "
                f"(recommended <= {dining_cap:.0f}%)."
            )
            recommendations.append(rec_texts.get("dining_high", ""))

        needs_pct = report.bucket_percentages.get("needs", 0.0)
        needs_cap = float(thresholds.get("needs_max_pct", 50.0))
        if needs_pct > needs_cap:
            alerts.append(
                f"Needs bucket is {needs_pct:.1f}% of income (50/30/20 target <= {needs_cap:.0f}%)."
            )
            recommendations.append(rec_texts.get("needs_high", ""))

        wants_pct = report.bucket_percentages.get("wants", 0.0)
        wants_cap = float(thresholds.get("wants_max_pct", 30.0))
        if wants_pct > wants_cap:
            alerts.append(
                f"Wants bucket is {wants_pct:.1f}% of income (50/30/20 target <= {wants_cap:.0f}%)."
            )
            recommendations.append(rec_texts.get("wants_high", ""))

        savings_min = float(thresholds.get("savings_min_pct", 20.0))
        if report.net_balance >= 0 and report.savings_rate_pct < savings_min:
            alerts.append(
                f"Effective savings rate is {report.savings_rate_pct:.1f}% "
                f"(target >= {savings_min:.0f}%)."
            )
            recommendations.append(rec_texts.get("savings_low", ""))

        if not alerts and report.total_expenses > 0:
            recommendations.append(rec_texts.get("healthy", ""))

        # Preserve insertion order while deduplicating
        report.alerts = alerts
        report.recommendations = list(dict.fromkeys(r for r in recommendations if r))
        return report
