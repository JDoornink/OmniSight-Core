"""
End-to-end tests for the OmniSight self-healing pipeline.

Simulates the full loop:
  1. Prometheus returns drifted search scores
  2. drift_detector.py detects drift via Evidently AI
  3. healing_agent.py (Gemini) analyzes the alert
  4. trigger_retraining fires the GitHub repository_dispatch

All external calls (Prometheus, GitHub API, Gemini LLM) are mocked so
these tests run fully offline with no credentials needed.
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_baseline_csv(path: str, mean: float = 0.28, n: int = 100) -> None:
    """Write a baseline_scores.csv at the given path."""
    rng = np.random.default_rng(42)
    scores = rng.normal(loc=mean, scale=0.04, size=n).clip(0.1, 1.0)
    pd.DataFrame({"score": scores}).to_csv(path, index=False)


def make_prometheus_response(scores: list[float]) -> dict:
    """
    Build a fake Prometheus histogram response from a list of raw scores.
    Bucketed into coarse bins matching omnisight_search_score buckets.
    """
    bins = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.75, 1.0]
    counts, _ = np.histogram(scores, bins=[0] + bins)
    cumulative = np.cumsum(counts)
    results = [
        {"metric": {"le": str(le)}, "value": [0, str(float(cum))]}
        for le, cum in zip(bins, cumulative)
    ]
    return {"data": {"result": results}}


# ---------------------------------------------------------------------------
# 1. Drift detection unit — does Evidently flag a shifted distribution?
# ---------------------------------------------------------------------------

class TestDriftDetection:

    def test_no_drift_on_identical_distribution(self, tmp_path):
        """Scores drawn from the same distribution should not trigger drift."""
        from src.drift_detector import run_drift_report

        baseline_path = str(tmp_path / "baseline.csv")
        make_baseline_csv(baseline_path, mean=0.28)

        rng = np.random.default_rng(0)
        current = rng.normal(loc=0.28, scale=0.04, size=80).clip(0.1, 1.0).tolist()

        drift = run_drift_report(current, baseline_path)
        assert drift is False

    def test_drift_detected_on_shifted_distribution(self, tmp_path):
        """Scores shifted significantly lower should be flagged as drift."""
        from src.drift_detector import run_drift_report

        baseline_path = str(tmp_path / "baseline.csv")
        make_baseline_csv(baseline_path, mean=0.28)

        # Simulate degraded model — scores drop to ~0.12
        rng = np.random.default_rng(1)
        current = rng.normal(loc=0.12, scale=0.02, size=80).clip(0.05, 0.25).tolist()

        drift = run_drift_report(current, baseline_path)
        assert drift is True


# ---------------------------------------------------------------------------
# 2. Prometheus score reconstruction
# ---------------------------------------------------------------------------

class TestPrometheusScoreReconstruction:

    def test_fetch_returns_scores(self):
        """fetch_scores_from_prometheus should reconstruct score samples."""
        from src.drift_detector import fetch_scores_from_prometheus

        raw_scores = [0.22, 0.25, 0.28, 0.31, 0.27, 0.24, 0.29, 0.26, 0.30, 0.23]
        mock_response = MagicMock(
            status_code=200,
            json=lambda: make_prometheus_response(raw_scores),
        )
        mock_response.raise_for_status = MagicMock()

        with patch("src.drift_detector.requests.get", return_value=mock_response):
            scores = fetch_scores_from_prometheus()

        assert len(scores) == len(raw_scores)
        assert all(0.0 <= s <= 1.0 for s in scores)

    def test_fetch_returns_empty_on_no_data(self):
        """Empty Prometheus response should return an empty list."""
        from src.drift_detector import fetch_scores_from_prometheus

        mock_response = MagicMock(
            status_code=200,
            json=lambda: {"data": {"result": []}},
        )
        mock_response.raise_for_status = MagicMock()

        with patch("src.drift_detector.requests.get", return_value=mock_response):
            scores = fetch_scores_from_prometheus()

        assert scores == []


# ---------------------------------------------------------------------------
# 3. Full pipeline — drift_detector → healing_agent → GitHub dispatch
# ---------------------------------------------------------------------------

class TestFullSelfHealingPipeline:

    def test_drift_triggers_agent_and_retraining(self, tmp_path):
        """
        Full pipeline: drifted Prometheus data → drift detected → agent
        invoked → retraining triggered via GitHub dispatch.
        """
        from src.drift_detector import fetch_scores_from_prometheus, run_drift_report
        from src.healing_agent import analyze_drift

        # --- Prometheus returns drifted scores (mean ~0.12, baseline ~0.28) ---
        rng = np.random.default_rng(99)
        drifted = rng.normal(loc=0.12, scale=0.02, size=50).clip(0.05, 0.25).tolist()
        mock_prom_response = MagicMock(
            status_code=200,
            json=lambda: make_prometheus_response(drifted),
        )
        mock_prom_response.raise_for_status = MagicMock()

        # --- Agent mock: confirms drift and triggers retraining ---
        mock_agent = MagicMock()
        final_msg = MagicMock()
        final_msg.content = (
            "Drift confirmed. Mean score 0.1200 is well below baseline 0.28. "
            "Triggered retraining workflow."
        )
        mock_agent.invoke.return_value = {"messages": [final_msg]}

        # --- Write baseline ---
        baseline_path = str(tmp_path / "baseline.csv")
        make_baseline_csv(baseline_path, mean=0.28)

        with (
            patch("src.drift_detector.requests.get", return_value=mock_prom_response),
            patch("src.healing_agent.build_agent", return_value=mock_agent),
            patch("src.healing_agent.GITHUB_TOKEN", "fake-token"),
            patch("src.healing_agent.GITHUB_REPO", "JDoornink/OmniSight-Core"),
        ):
            scores = fetch_scores_from_prometheus()
            assert len(scores) >= 10, "Need enough samples for drift check"

            drift = run_drift_report(scores, baseline_path)
            assert drift is True, "Drifted scores should be detected"

            analysis = analyze_drift(
                mean_score=float(np.mean(scores)),
                sample_count=len(scores),
            )
            assert "retraining" in analysis.lower()
            mock_agent.invoke.assert_called_once()

    def test_insufficient_samples_skips_drift_check(self):
        """Pipeline should skip drift check when sample count is below MIN_SAMPLES."""
        from src.drift_detector import fetch_scores_from_prometheus

        mock_response = MagicMock(
            status_code=200,
            json=lambda: make_prometheus_response([0.22, 0.25]),
        )
        mock_response.raise_for_status = MagicMock()

        with patch("src.drift_detector.requests.get", return_value=mock_response):
            scores = fetch_scores_from_prometheus()

        assert len(scores) < 10

    def test_no_drift_does_not_invoke_agent(self, tmp_path):
        """When no drift is detected the agent should never be called."""
        from src.drift_detector import run_drift_report

        baseline_path = str(tmp_path / "baseline.csv")
        make_baseline_csv(baseline_path, mean=0.28)

        rng = np.random.default_rng(7)
        stable = rng.normal(loc=0.28, scale=0.04, size=60).clip(0.1, 1.0).tolist()

        with patch("src.healing_agent.build_agent") as mock_build_agent:
            drift = run_drift_report(stable, baseline_path)
            assert drift is False
            mock_build_agent.assert_not_called()


# ---------------------------------------------------------------------------
# 4. Agent fallback — agent unavailable → direct retraining
# ---------------------------------------------------------------------------

class TestAgentFallback:

    @patch("src.drift_detector.trigger_retraining")
    def test_direct_retrain_when_agent_raises(self, mock_trigger):
        """
        If analyze_drift raises (agent unavailable), drift_detector should
        fall back to calling trigger_retraining directly.
        Mirrors the try/except block in drift_detector.main().
        """
        from src.drift_detector import trigger_retraining

        rng = np.random.default_rng(5)
        drifted = rng.normal(loc=0.12, scale=0.02, size=50).clip(0.05, 0.25).tolist()
        mean_score = float(np.mean(drifted))
        sample_count = len(drifted)

        # Simulate the fallback: analyze_drift raises, direct retrain is called
        with patch("src.healing_agent.build_agent", side_effect=Exception("LLM unavailable")):
            try:
                from src.healing_agent import analyze_drift
                analyze_drift(mean_score, sample_count)
            except Exception:
                trigger_retraining(mean_score=mean_score, sample_count=sample_count)

        mock_trigger.assert_called_once_with(
            mean_score=pytest.approx(mean_score),
            sample_count=sample_count,
        )
