"""
Main pipeline entry point.

Workflow:
1. Load the models from `src.config.MODELS`.
2. Load the stratified split via `src.data.load_dataset_split()`.
3. Compute test-set metrics via `src.metrics.compute_all_metrics()`.
4. Persist metrics to `results/model_metrics.csv`.
5. Generate the three Deliverable-4 plots (idempotent).
6. Optionally launch the Streamlit app (skipped with --no-app).

Run:
    python scripts/main.py            # full pipeline + Streamlit
    python scripts/main.py --no-app   # full pipeline, no Streamlit launch
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

# Allow `python scripts/main.py` to resolve `src.*` imports even when the
# script is executed from the repo root or anywhere else.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import METRICS_FILE  # noqa: E402
from src.metrics import compute_all_metrics  # noqa: E402


def run_pipeline() -> None:
    """Train every registered model and persist the metrics table."""
    print("[1/3] Computing model metrics on stratified 80/20 split...")
    metrics = compute_all_metrics()
    print(metrics.to_string(index=False))

    METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(METRICS_FILE, index=False)
    print(f"[2/3] Saved metrics to {METRICS_FILE}")

    print("[3/3] Generating Deliverable-4 plots...")
    plot_script = ROOT / "scripts" / "generate_deliverable4_plots.py"
    subprocess.run([sys.executable, str(plot_script)], check=True)


def launch_streamlit() -> None:
    """Hand off to Streamlit. Replaces this process so Ctrl-C goes to Streamlit."""
    app_file = ROOT / "src" / "app.py"
    print(f"Launching Streamlit: streamlit run {app_file}")
    # Use subprocess so the user can Ctrl-C cleanly without leaving Python.
    subprocess.run(["streamlit", "run", str(app_file)], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-app",
        action="store_true",
        help="Run the pipeline only; do not launch the Streamlit dashboard.",
    )
    args = parser.parse_args()

    run_pipeline()

    if args.no_app:
        print("Pipeline complete (Streamlit launch skipped).")
        return

    try:
        launch_streamlit()
    except FileNotFoundError:
        print(
            "Streamlit is not installed. Install with `pip install streamlit` "
            "or re-run with --no-app."
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
