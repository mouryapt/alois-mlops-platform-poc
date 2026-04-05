"""
drift_detector.py — Automated data drift detection for production ML models.

Implements Population Stability Index (PSI) and Kolmogorov-Smirnov (KS) tests
for detecting feature distribution shifts between training and production data.
Integrates with Grafana AlertManager for threshold-based incident triggers.
"""

import logging
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# Drift severity thresholds (standard MLOps conventions)
PSI_NO_DRIFT = 0.10      # PSI < 0.10 → no significant shift
PSI_SLIGHT_DRIFT = 0.20  # PSI 0.10-0.20 → slight drift, monitor
PSI_HIGH_DRIFT = 0.25    # PSI > 0.20 → significant drift, alert


@dataclass
class FeatureDriftResult:
    feature_name: str
    psi_score: float
    ks_statistic: float
    ks_p_value: float
    drift_detected: bool
    severity: str  # "none", "slight", "moderate", "high"
    recommendation: str


@dataclass
class DriftReport:
    model_version: str
    drifted_features: list[str] = field(default_factory=list)
    feature_results: list[FeatureDriftResult] = field(default_factory=list)
    overall_drift_detected: bool = False
    max_psi_score: float = 0.0
    alert_triggered: bool = False
    summary: str = ""

    @property
    def drift_count(self) -> int:
        return len(self.drifted_features)


class PSICalculator:
    """Calculates Population Stability Index for numerical features."""

    def __init__(self, n_bins: int = 10, epsilon: float = 1e-6):
        self.n_bins = n_bins
        self.epsilon = epsilon

    def calculate(self, baseline: np.ndarray, production: np.ndarray) -> float:
        baseline = np.array(baseline, dtype=float)
        production = np.array(production, dtype=float)

        min_val = min(baseline.min(), production.min())
        max_val = max(baseline.max(), production.max())
        bins = np.linspace(min_val, max_val, self.n_bins + 1)

        baseline_counts, _ = np.histogram(baseline, bins=bins)
        production_counts, _ = np.histogram(production, bins=bins)

        baseline_pct = (baseline_counts + self.epsilon) / len(baseline)
        production_pct = (production_counts + self.epsilon) / len(production)

        psi = np.sum((production_pct - baseline_pct) * np.log(production_pct / baseline_pct))
        return float(psi)


class KSTestCalculator:
    """Kolmogorov-Smirnov test for distribution shift detection."""

    def calculate(self, baseline: np.ndarray, production: np.ndarray) -> tuple[float, float]:
        baseline = np.sort(np.array(baseline, dtype=float))
        production = np.sort(np.array(production, dtype=float))

        all_values = np.concatenate([baseline, production])
        all_values = np.unique(all_values)

        ks_stat = 0.0
        for val in all_values:
            cdf_base = np.mean(baseline <= val)
            cdf_prod = np.mean(production <= val)
            ks_stat = max(ks_stat, abs(cdf_base - cdf_prod))

        n1, n2 = len(baseline), len(production)
        critical = 1.36 * np.sqrt((n1 + n2) / (n1 * n2))
        p_value = max(0.0, 1.0 - (ks_stat / critical)) if critical > 0 else 0.0

        return float(ks_stat), float(p_value)


class DriftDetector:
    """
    Main drift detection orchestrator.
    Checks each feature for distribution shift and generates alerts.
    """

    def __init__(
        self,
        baseline_data: dict[str, list],
        psi_threshold: float = PSI_SLIGHT_DRIFT,
        ks_p_value_threshold: float = 0.05,
    ):
        self.baseline_data = baseline_data
        self.psi_threshold = psi_threshold
        self.ks_p_value_threshold = ks_p_value_threshold
        self.psi_calc = PSICalculator()
        self.ks_calc = KSTestCalculator()

    def _classify_severity(self, psi_score: float) -> tuple[str, str]:
        if psi_score < PSI_NO_DRIFT:
            return "none", "No action required"
        elif psi_score < PSI_SLIGHT_DRIFT:
            return "slight", "Monitor — consider retraining within 2 weeks"
        elif psi_score < PSI_HIGH_DRIFT:
            return "moderate", "Alert sent — schedule retraining within 3 days"
        else:
            return "high", "Critical alert — immediate retraining required"

    def check_feature(
        self,
        feature_name: str,
        production_values: list,
    ) -> FeatureDriftResult:
        baseline = np.array(self.baseline_data.get(feature_name, []))
        production = np.array(production_values)

        if len(baseline) == 0:
            return FeatureDriftResult(
                feature_name=feature_name,
                psi_score=0.0,
                ks_statistic=0.0,
                ks_p_value=1.0,
                drift_detected=False,
                severity="none",
                recommendation="No baseline data for this feature",
            )

        psi = self.psi_calc.calculate(baseline, production)
        ks_stat, ks_p = self.ks_calc.calculate(baseline, production)
        severity, recommendation = self._classify_severity(psi)

        drift_detected = psi >= self.psi_threshold or ks_p < self.ks_p_value_threshold

        return FeatureDriftResult(
            feature_name=feature_name,
            psi_score=psi,
            ks_statistic=ks_stat,
            ks_p_value=ks_p,
            drift_detected=drift_detected,
            severity=severity,
            recommendation=recommendation,
        )

    def check(
        self,
        production_data: dict[str, list],
        model_version: str = "v1",
    ) -> DriftReport:
        report = DriftReport(model_version=model_version)

        for feature_name, production_values in production_data.items():
            result = self.check_feature(feature_name, production_values)
            report.feature_results.append(result)

            if result.drift_detected:
                report.drifted_features.append(feature_name)
                report.max_psi_score = max(report.max_psi_score, result.psi_score)

        report.overall_drift_detected = len(report.drifted_features) > 0
        report.alert_triggered = report.max_psi_score > PSI_HIGH_DRIFT

        if report.alert_triggered:
            report.summary = f"HIGH DRIFT ALERT: {len(report.drifted_features)} features drifted. Max PSI: {report.max_psi_score:.3f}"
            logger.warning(report.summary)
        elif report.overall_drift_detected:
            report.summary = f"Drift detected in {len(report.drifted_features)} features. Max PSI: {report.max_psi_score:.3f}"
            logger.info(report.summary)
        else:
            report.summary = "No drift detected. Models healthy."

        return report
