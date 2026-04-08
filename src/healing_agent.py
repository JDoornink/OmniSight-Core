"""
Self-healing LLM agent for OmniSight.

Uses LangChain + Google Gemini to analyze drift alerts from Prometheus,
decide whether retraining is needed, and trigger the retrain workflow
via GitHub Actions repository_dispatch.
"""

import os
from datetime import datetime, timezone

import requests
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent

PROMETHEUS_URL = os.getenv("PROMETHEUS_URL", "http://prometheus:9090")
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
GITHUB_REPO = os.getenv("GITHUB_REPO")

SYSTEM_PROMPT = """\
You are the OmniSight self-healing agent. You receive drift alerts about
a CLIP-based video search engine and must decide how to respond.

When called, you will be given drift analysis data including the mean search
score and sample count. Your job is to:

1. Check system health using the available tools.
2. Query Prometheus for additional context on recent search performance.
3. Analyze whether the drift is a real problem or a transient anomaly.
4. If retraining is warranted, trigger the retraining workflow.

Be conservative — only trigger retraining when the evidence clearly supports it.
Explain your reasoning before taking action.
"""


@tool
def query_prometheus(query: str) -> str:
    """Execute a PromQL query against the Prometheus server.

    Useful queries:
    - rate(omnisight_search_score_sum[1h]) / rate(omnisight_search_score_count[1h])
      → average search score over the last hour
    - omnisight_searches_no_results_total
      → total searches with zero results
    - rate(omnisight_searches_no_results_total[1h])
      → rate of zero-result searches
    """
    try:
        response = requests.get(
            f"{PROMETHEUS_URL}/api/v1/query",
            params={"query": query},
            timeout=10,
        )
        response.raise_for_status()
        data = response.json()
        results = data.get("data", {}).get("result", [])
        if not results:
            return "No data returned for this query."
        lines = []
        for r in results:
            metric = r.get("metric", {})
            value = r.get("value", [None, None])[1]
            lines.append(f"{metric}: {value}")
        return "\n".join(lines)
    except Exception as e:
        return f"Prometheus query failed: {e}"


@tool
def check_api_health() -> str:
    """Check the OmniSight API health endpoint to verify the service is running."""
    api_url = os.getenv("OMNISIGHT_API_URL", "http://omnisight-api:8000")
    try:
        response = requests.get(f"{api_url}/health", timeout=5)
        return f"Status {response.status_code}: {response.json()}"
    except Exception as e:
        return f"Health check failed: {e}"


@tool
def trigger_retraining(reason: str) -> str:
    """Trigger the OmniSight retraining workflow via GitHub Actions.

    Only call this when drift analysis confirms retraining is needed.
    Provide a clear reason explaining why retraining was triggered.
    """
    if not GITHUB_TOKEN or not GITHUB_REPO:
        return "GITHUB_TOKEN or GITHUB_REPO not set — cannot trigger retraining."

    try:
        response = requests.post(
            f"https://api.github.com/repos/{GITHUB_REPO}/dispatches",
            headers={
                "Authorization": f"Bearer {GITHUB_TOKEN}",
                "Accept": "application/vnd.github+json",
            },
            json={
                "event_type": "retrain",
                "client_payload": {
                    "reason": reason,
                    "triggered_by": "healing_agent",
                    "triggered_at": datetime.now(timezone.utc).isoformat(),
                },
            },
            timeout=10,
        )
        if response.status_code == 204:
            return f"Retraining triggered successfully. Reason: {reason}"
        return f"Failed to trigger retraining: {response.status_code} {response.text}"
    except Exception as e:
        return f"Error triggering retraining: {e}"


TOOLS = [query_prometheus, check_api_health, trigger_retraining]


def build_agent():
    """Build and return the self-healing LangGraph react agent."""
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        temperature=0,
    )

    return create_react_agent(llm, TOOLS, prompt=SYSTEM_PROMPT)


def analyze_drift(mean_score: float, sample_count: int) -> str:
    """Entry point: hand a drift alert to the agent and return its analysis."""
    agent = build_agent()

    alert_message = (
        f"DRIFT ALERT: The OmniSight search score distribution has shifted.\n"
        f"- Mean search score: {mean_score:.4f}\n"
        f"- Sample count: {sample_count}\n\n"
        f"Investigate the current system state and decide whether to trigger "
        f"retraining. Use the available tools to gather context before deciding."
    )

    result = agent.invoke({"messages": [("human", alert_message)]})
    # Extract the final AI message content
    return result["messages"][-1].content
