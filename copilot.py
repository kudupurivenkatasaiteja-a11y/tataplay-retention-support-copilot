
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

SCRIPTS = [
    "support_copilot.py",
    "rag_evaluation.py",
    "generate_retention_briefs.py"
]


def main():
    print("Starting Tata Play Support Copilot...\n")

    for script in SCRIPTS:
        script_path = BASE_DIR / "src" / script

        print(f"\nRunning: {script}")

        subprocess.run(
            [sys.executable, str(script_path)],
            cwd=BASE_DIR,
            check=True
        )

    print("\nAll Part D tasks completed successfully!")


if __name__ == "__main__":
    main()
