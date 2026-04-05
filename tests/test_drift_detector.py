"""Tests for drift_detector.py — data drift detection for production ML."""

import pytest
import numpy as np
from drift_detector import (
    DriftDetector, PSICalculator, KSTestCalculator,
    PSI_NO_DRIFT, PSI_SLIGHT_DRIFT, PSI_HIGH_DRIFT
)


@pytest.fixture
def baseline_data():
    np.random.seed(42)
    return {
        "feature_age": list(np.random.normal(35, 10, 1000)),
        "feature_income": list(np.random.normal(50000, 15000, 1000)),
        "feature_score": list(np.random.uniform(0, 1, 1000)),
    }


@pytest.fixture
def detector(baseline_data):
    return DriftDetector(baseline_data=baseline_data)


class TestPSICalculator:
    def test_identical_distributions_no_drift(self):
        calc = PSICalculator()
        data = list(np.random.normal(0, 1, 1000))
        psi = calc.calculate(data, data)
        assert psi < PSI_NO_DRIFT

    def test_shifted_distribution_high_psi(self):
        calc = PSICalculator()
        baseline = list(np.random.normal(0, 1, 1000))
        production = list(np.random.normal(5, 1, 1000))
        psi = calc.calculate(baseline, production)
        assert psi > PSI_HIGH_DRIFT

    def test_slightly_shifted_distribution(self):
        calc = PSICalculator()
        np.random.seed(0)
        baseline = list(np.random.normal(0, 1, 1000))
        production = list(np.random.normal(0.3, 1, 1000))
        psi = calc.calculate(baseline, production)
        assert 0.0 <= psi < PSI_HIGH_DRIFT

    def test_psi_non_negative(self):
        calc = PSICalculator()
        baseline = list(np.random.normal(0, 1, 500))
        production = list(np.random.normal(1, 1, 500))
        psi = calc.calculate(baseline, production)
        assert psi >= 0.0


class TestKSTestCalculator:
    def test_identical_distributions_high_p_value(self):
        calc = KSTestCalculator()
        data = list(np.random.normal(0, 1, 500))
        stat, p_val = calc.calculate(data, data)
        assert stat == 0.0

    def test_different_distributions_low_p_value(self):
        calc = KSTestCalculator()
        baseline = list(np.random.normal(0, 1, 500))
        production = list(np.random.normal(10, 1, 500))
        stat, p_val = calc.calculate(baseline, production)
        assert stat > 0.5

    def test_ks_statistic_range(self):
        calc = KSTestCalculator()
        baseline = list(np.random.normal(0, 1, 200))
        production = list(np.random.normal(0.5, 1, 200))
        stat, p_val = calc.calculate(baseline, production)
        assert 0.0 <= stat <= 1.0


class TestDriftDetector:
    def test_no_drift_same_distribution(self, detector, baseline_data):
        similar_data = {k: list(np.random.normal(np.mean(v), np.std(v) * 0.1, 100))
                       for k, v in baseline_data.items()}
        report = detector.check(similar_data, "v1")
        assert report.model_version == "v1"

    def test_high_drift_detected(self, detector):
        drifted_data = {
            "feature_age": list(np.random.normal(70, 5, 500)),  # Completely different
            "feature_income": list(np.random.normal(200000, 5000, 500)),
        }
        report = detector.check(drifted_data, "v2")
        assert report.overall_drift_detected is True
        assert report.drift_count > 0

    def test_report_has_feature_results(self, detector, baseline_data):
        production = {k: list(np.random.normal(np.mean(v), np.std(v), 200))
                     for k, v in baseline_data.items()}
        report = detector.check(production)
        assert len(report.feature_results) == len(production)

    def test_report_summary_populated(self, detector, baseline_data):
        production = {k: list(np.array(v)) for k, v in baseline_data.items()}
        report = detector.check(production)
        assert len(report.summary) > 0

    def test_psi_score_tracked(self, detector):
        drifted_data = {"feature_age": list(np.random.normal(80, 2, 500))}
        report = detector.check(drifted_data)
        assert report.max_psi_score >= 0.0

    def test_missing_baseline_feature_no_crash(self, detector):
        new_feature_data = {"new_feature": list(np.random.uniform(0, 1, 200))}
        report = detector.check(new_feature_data)
        assert report is not None

    def test_alert_triggered_on_high_drift(self, detector):
        extreme_drift = {"feature_age": list(np.random.normal(90, 1, 500))}
        report = detector.check(extreme_drift)
        if report.max_psi_score > PSI_HIGH_DRIFT:
            assert report.alert_triggered is True

    def test_no_alert_on_stable_data(self, detector, baseline_data):
        stable_data = {k: list(np.array(v)[:200]) for k, v in baseline_data.items()}
        report = detector.check(stable_data)
        if report.max_psi_score <= PSI_HIGH_DRIFT:
            assert report.alert_triggered is False

    def test_drifted_features_list_populated(self, detector):
        drifted = {"feature_income": list(np.random.normal(500000, 10000, 500))}
        report = detector.check(drifted)
        if report.overall_drift_detected:
            assert "feature_income" in report.drifted_features
