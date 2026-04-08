"""Tests for the self-healing LLM agent."""

from unittest.mock import MagicMock, patch

from src.healing_agent import (
    check_api_health,
    query_prometheus,
    trigger_retraining,
    analyze_drift,
)


class TestQueryPrometheus:
    """Tests for the query_prometheus tool."""

    @patch("src.healing_agent.requests.get")
    def test_returns_formatted_results(self, mock_get):
        mock_get.return_value = MagicMock(
            status_code=200,
            json=lambda: {
                "data": {
                    "result": [
                        {"metric": {"job": "omnisight-api"}, "value": [0, "0.35"]}
                    ]
                }
            },
        )
        result = query_prometheus.invoke("omnisight_search_score_sum")
        assert "0.35" in result

    @patch("src.healing_agent.requests.get")
    def test_returns_message_on_empty(self, mock_get):
        mock_get.return_value = MagicMock(
            status_code=200,
            json=lambda: {"data": {"result": []}},
        )
        result = query_prometheus.invoke("nonexistent_metric")
        assert "No data" in result

    @patch("src.healing_agent.requests.get")
    def test_handles_connection_error(self, mock_get):
        mock_get.side_effect = ConnectionError("refused")
        result = query_prometheus.invoke("test_query")
        assert "failed" in result.lower()


class TestCheckApiHealth:
    """Tests for the check_api_health tool."""

    @patch("src.healing_agent.requests.get")
    def test_healthy(self, mock_get):
        mock_get.return_value = MagicMock(
            status_code=200, json=lambda: {"status": "ok"}
        )
        result = check_api_health.invoke("")
        assert "200" in result
        assert "ok" in result

    @patch("src.healing_agent.requests.get")
    def test_unhealthy(self, mock_get):
        mock_get.side_effect = ConnectionError("refused")
        result = check_api_health.invoke("")
        assert "failed" in result.lower()


class TestTriggerRetraining:
    """Tests for the trigger_retraining tool."""

    @patch("src.healing_agent.GITHUB_REPO", "JDoornink/OmniSight-Core")
    @patch("src.healing_agent.GITHUB_TOKEN", "fake-token")
    @patch("src.healing_agent.requests.post")
    def test_successful_trigger(self, mock_post):
        mock_post.return_value = MagicMock(status_code=204)
        result = trigger_retraining.invoke("drift detected")
        assert "successfully" in result.lower()

    @patch("src.healing_agent.GITHUB_REPO", None)
    @patch("src.healing_agent.GITHUB_TOKEN", None)
    def test_missing_credentials(self):
        result = trigger_retraining.invoke("test")
        assert "not set" in result

    @patch("src.healing_agent.GITHUB_REPO", "JDoornink/OmniSight-Core")
    @patch("src.healing_agent.GITHUB_TOKEN", "fake-token")
    @patch("src.healing_agent.requests.post")
    def test_github_api_error(self, mock_post):
        mock_post.return_value = MagicMock(status_code=403, text="Forbidden")
        result = trigger_retraining.invoke("test")
        assert "Failed" in result


class TestAnalyzeDrift:
    """Tests for the full agent pipeline with mocked LLM."""

    @patch("src.healing_agent.build_agent")
    def test_agent_returns_analysis(self, mock_build):
        mock_agent = MagicMock()
        mock_message = MagicMock()
        mock_message.content = "Drift confirmed. Triggered retraining due to score drop."
        mock_agent.invoke.return_value = {"messages": [mock_message]}
        mock_build.return_value = mock_agent

        result = analyze_drift(mean_score=0.18, sample_count=50)
        assert "retraining" in result.lower()
        mock_agent.invoke.assert_called_once()

    @patch("src.healing_agent.build_agent")
    def test_agent_receives_correct_context(self, mock_build):
        mock_agent = MagicMock()
        mock_message = MagicMock()
        mock_message.content = "No action needed."
        mock_agent.invoke.return_value = {"messages": [mock_message]}
        mock_build.return_value = mock_agent

        analyze_drift(mean_score=0.32, sample_count=25)

        call_args = mock_agent.invoke.call_args[0][0]
        input_text = call_args["messages"][0][1]
        assert "0.3200" in input_text
        assert "25" in input_text
