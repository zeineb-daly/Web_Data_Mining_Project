import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS = ["qwen2.5:0.5b", "qwen2.5:1.5b"]


def run_command(args, cwd: Path) -> None:
    print("Running:", " ".join(map(str, args)))
    subprocess.run(args, cwd=cwd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the TD6 pipeline end to end.")
    parser.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    args = parser.parse_args()

    python_exe = sys.executable

    for model in args.models:
        safe_name = model.replace(":", "").replace(".", "").replace("-", "").lower()
        run_command(
            [
                python_exe,
                "scripts/evaluate_rag.py",
                "--model",
                model,
                "--output",
                f"results/evaluation_results_{safe_name}.json",
                "--csv-output",
                f"results/evaluation_results_{safe_name}.csv",
            ],
            cwd=ROOT,
        )

    run_command([python_exe, "scripts/plot_td6_results.py"], cwd=ROOT)


if __name__ == "__main__":
    main()
