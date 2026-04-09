"""
Drift detector for OmniSight.

Queries Prometheus for recent omnisight_search_score histogram data,
reconstructs the score distribution, and uses Evidently AI to compare
it against a baseline. Exits with code 1 if drift is detected so the
Kubernetes CronJob registers a failure and surfaces it in kubectl logs.
"""

import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
from evidently import Report
from evidently.presets import DataDriftPreset

PROMETHEUS_URL = os.getenv("PROMETHEUS_URL", "http://prometheus:9090")
BASELINE_PATH = os.getenv("BASELINE_PATH", "data/baseline_scores.csv")
MIN_SAMPLES = int(os.getenv("MIN_SAMPLES", "10"))
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
GITHUB_REPO = os.getenv("GITHUB_REPO")  # e.g. "JDoornink/OmniSight-Core"


def fetch_scores_from_prometheus() -> list[float]:
    """
    Reconstruct a score distribution from the omnisight_search_score
    Prometheus histogram by querying bucket counts and sampling midpoints.
    """
    response = requests.get(
        f"{PROMETHEUS_URL}/api/v1/query",
        params={"query": "omnisight_search_score_bucket"},
        timeout=10,
    )
    response.raise_for_status()

    results = response.json()["data"]["result"]
    if not results:
        return []

    # Build {le -> cumulative_count} from Prometheus response
    buckets: dict[float, float] = {}
    for item in results:
        le = item["metric"]["le"]
        if le == "+Inf":
            continue
        buckets[float(le)] = float(item["value"][1])

    if not buckets:
        return []

    # Reconstruct individual score samples using bucket midpoints
    sorted_les = sorted(buckets)
    scores: list[float] = []
    prev_count = 0.0
    prev_le = 0.0

    for le in sorted_les:
        count = int(buckets[le] - prev_count)
        if count > 0:
            midpoint = (prev_le + le) / 2
            scores.extend([midpoint] * count)
        prev_count = buckets[le]
        prev_le = le

    return scores


def run_drift_report(current_scores: list[float], baseline_path: str) -> bool:
    """
    Run an Evidently DataDrift report comparing current scores to baseline.
    Returns True if drift is detected.
    """
    baseline = pd.read_csv(baseline_path)
    current = pd.DataFrame({"score": current_scores})

    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(reference_data=baseline, current_data=current)

    # Evidently 0.7+ returns a Snapshot; extract drift result from widget counters
    drift_detected = False
    share = 0.0
    for widget in snapshot._snapshot_item[0].widgets:
        params = getattr(widget, "params", {})
        for counter in params.get("counters", []):
            label = counter.get("label", "")
            if "Dataset Drift is detected." in label:
                drift_detected = True
            if counter.get("label") == "Share of Drifted Columns":
                try:
                    share = float(counter.get("value", 0))
                except ValueError:
                    pass

    print(f"Drift detected: {drift_detected} (drifted columns share: {share:.2f})")
    print(f"Current samples: {len(current_scores)}, mean score: {np.mean(current_scores):.4f}")
    return drift_detected


def trigger_retraining(mean_score: float, sample_count: int) -> None:
    """Fire a repository_dispatch event to kick off the retrain workflow."""
    if not GITHUB_TOKEN or not GITHUB_REPO:
        print("GITHUB_TOKEN or GITHUB_REPO not set — skipping retraining trigger.")
        return

    response = requests.post(
        f"https://api.github.com/repos/{GITHUB_REPO}/dispatches",
        headers={
            "Authorization": f"Bearer {GITHUB_TOKEN}",
            "Accept": "application/vnd.github+json",
        },
        json={
            "event_type": "retrain",
            "client_payload": {
                "mean_score": round(mean_score, 4),
                "sample_count": sample_count,
                "triggered_at": datetime.now(timezone.utc).isoformat(),
            },
        },
        timeout=10,
    )
    if response.status_code == 204:
        print("Retraining workflow triggered successfully.")
    else:
        print(f"Failed to trigger retraining: {response.status_code} {response.text}")


def main() -> None:
    print(f"Querying Prometheus at {PROMETHEUS_URL} ...")
    scores = fetch_scores_from_prometheus()

    if len(scores) < MIN_SAMPLES:
        print(f"Only {len(scores)} samples available (min {MIN_SAMPLES}). Skipping drift check.")
        sys.exit(0)

    print(f"Fetched {len(scores)} score samples from Prometheus.")
    drift_detected = run_drift_report(scores, BASELINE_PATH)

    if drift_detected:
        print("DRIFT DETECTED — search score distribution has shifted from baseline.")
        mean_score = float(np.mean(scores))
        sample_count = len(scores)

        # Route through LLM healing agent if available, else direct retrain
        try:
            from src.healing_agent import analyze_drift
            print("Handing off to self-healing agent...")
            analysis = analyze_drift(mean_score, sample_count)
            print(f"Agent analysis:\n{analysis}")
        except Exception as e:
            print(f"Healing agent unavailable ({e}), triggering retraining directly.")
            trigger_retraining(mean_score=mean_score, sample_count=sample_count)

        sys.exit(1)

    print("No drift detected.")
    sys.exit(0)


if __name__ == "__main__":
    main()
