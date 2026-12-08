"""
Train every model and rebuild every report, in order:

1. src/train_*.py          fit each model and save it to saved_model/
2. src/*_report.py         per-model figures and metrics in docs/<Model>/
3. src/evaluate.py         compare the saved models in docs/Model_Comparison/

Usage (from anywhere; paths are resolved against the repository root):
    python run.py                  # everything
    python run.py --skip-train     # reports + comparison only, using the models already saved
    python run.py --skip-reports   # training + comparison only
    python run.py --dry-run        # print the steps without running them

Stops at the first step that fails. Running it overwrites the saved models and the files
in docs/, so review the git diff before committing.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

TRAIN = ["src/train_logisticregression.py", "src/train_randomforest.py", "src/train_xgboost.py"]
REPORTS = ["src/logisticregression_report.py", "src/randomforest_report.py", "src/xgboost_report.py"]
COMPARE = ["src/evaluate.py"]   # needs the models saved by the training step


def run(script: str) -> float:
    """Run one script with the current Python from the repository root; return its run time."""
    print(f"\n{'=' * 70}\n>>> {script}\n{'=' * 70}", flush=True)
    start = time.perf_counter()
    result = subprocess.run([sys.executable, script], cwd=ROOT)
    elapsed = time.perf_counter() - start
    if result.returncode != 0:
        sys.exit(f"\n{script} failed (exit code {result.returncode}) after {elapsed:.0f}s. Stopping.")
    return elapsed


def main() -> None:
    """Parse the options, then run the train, report and comparison steps in order."""
    p = argparse.ArgumentParser(description="Train all models and rebuild all reports.")
    p.add_argument("--skip-train", action="store_true", help="use the models already in saved_model/")
    p.add_argument("--skip-reports", action="store_true", help="skip the per-model report scripts")
    p.add_argument("--dry-run", action="store_true", help="print the steps without running them")
    args = p.parse_args()

    steps = ([] if args.skip_train else TRAIN) + ([] if args.skip_reports else REPORTS) + COMPARE
    if args.dry_run:
        print("\n".join(f"{sys.executable} {s}" for s in steps))
        return

    times = {script: run(script) for script in steps}

    print(f"\n{'=' * 70}\nAll {len(steps)} steps finished.")
    for script, seconds in times.items():
        print(f"  {seconds:7.0f}s  {script}")
    print(f"  {sum(times.values()):7.0f}s  total")


if __name__ == "__main__":
    main()
