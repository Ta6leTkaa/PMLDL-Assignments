import argparse
import subprocess
import sys
import time


STEPS = [
    ("Data preparation", [sys.executable, "code/datasets/prepare.py"]),
    ("Model training", [sys.executable, "code/models/train.py"]),
    (
        "Deployment",
        [
            "docker", "compose", "-f", "code/deployment/docker-compose.yml",
            "up", "--build", "-d", "--wait",
        ],
    ),
]


def run_pipeline():
    for name, command in STEPS:
        print(f"\n--- {name} ---", flush=True)
        subprocess.run(command, check=True)
    print("\nPipeline completed successfully.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--schedule", action="store_true")
    args = parser.parse_args()

    if not args.schedule:
        run_pipeline()
        return

    while True:
        started = time.time()
        run_pipeline()
        wait = max(0, 300 - (time.time() - started))
        print(f"Next run in {wait:.0f} seconds. Press Ctrl+C to stop.", flush=True)
        time.sleep(wait)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nPipeline stopped.")
