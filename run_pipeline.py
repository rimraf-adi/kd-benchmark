"""
run_pipeline.py — Master orchestrator to run all benchmark stages sequentially.

Execution Sequence:
  1. finetune_labram.py       (Fine-tune LaBraM teacher)
  2. distill_eegnet.py        (EEGNet student: Phase A, B, C)
  3. distill_shallowconv.py   (ShallowConvNet student: Phase A, B, C)
  4. distill_deepconv.py      (DeepConvNet student: Phase A, B, C)
  5. distill_atcnet.py        (ATCNet student: Phase A, B, C)
  6. generate_report.py       (Generate markdown summary report)

Usage:
    uv run python run_pipeline.py
    uv run python run_pipeline.py --start-from distill_eegnet.py
"""

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


PIPELINE_STEPS = [
    ("Teacher: EEGConformer Training", "train_teacher.py"),
    ("Student: EEGNet Distillation", "distill_eegnet.py"),
    ("Student: ShallowConvNet Distillation", "distill_shallowconv.py"),
    ("Student: DeepConvNet Distillation", "distill_deepconv.py"),
    ("Student: ATCNet Distillation", "distill_atcnet.py"),
    ("Report Generation", "generate_report.py"),
]


def run_step(step_name: str, script_name: str, root_dir: Path) -> bool:
    print("\n" + "=" * 80)
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] STARTING STEP: {step_name}")
    print(f"Executing: python {script_name}")
    print("=" * 80 + "\n", flush=True)

    t0 = time.time()
    cmd = [sys.executable, str(root_dir / script_name)]

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(root_dir),
            check=True,
            text=True,
        )
        elapsed = time.time() - t0
        print("\n" + "=" * 80)
        print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] COMPLETED: {step_name}")
        print(f"Time taken: {elapsed:.1f}s ({elapsed/60:.1f}m)")
        print("=" * 80 + "\n", flush=True)
        return True
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - t0
        print("\n" + "!" * 80)
        print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] FAILED: {step_name} (exit code {e.returncode})")
        print(f"Time elapsed before failure: {elapsed:.1f}s")
        print("!" * 80 + "\n", flush=True)
        return False


def main():
    parser = argparse.ArgumentParser(description="Run complete EEG-BCI KD benchmark pipeline.")
    parser.add_argument(
        "--start-from",
        type=str,
        default=None,
        help="Optional script name to resume/start from (e.g. distill_shallowconv.py)",
    )
    args = parser.parse_args()

    root_dir = Path(__file__).parent
    steps_to_run = PIPELINE_STEPS

    if args.start_from:
        start_idx = None
        for i, (_, script) in enumerate(PIPELINE_STEPS):
            if script == args.start_from or args.start_from in script:
                start_idx = i
                break
        if start_idx is not None:
            steps_to_run = PIPELINE_STEPS[start_idx:]
            print(f"Resuming pipeline from: {PIPELINE_STEPS[start_idx][0]} ({PIPELINE_STEPS[start_idx][1]})")
        else:
            print(f"Error: Step '{args.start_from}' not found in pipeline.")
            sys.exit(1)

    pipeline_start = time.time()
    successful = []
    failed = []

    for name, script in steps_to_run:
        success = run_step(name, script, root_dir)
        if success:
            successful.append((name, script))
        else:
            failed.append((name, script))
            print(f"Pipeline stopped due to error in {script}.")
            break

    total_time = time.time() - pipeline_start
    print("\n" + "#" * 80)
    print("PIPELINE EXECUTION SUMMARY")
    print("#" * 80)
    print(f"Total time: {total_time:.1f}s ({total_time/60:.1f}m)")
    print(f"Successful steps ({len(successful)}):")
    for name, script in successful:
        print(f"  [OK] {name} ({script})")
    if failed:
        print(f"Failed steps ({len(failed)}):")
        for name, script in failed:
            print(f"  [FAIL] {name} ({script})")
    print("#" * 80 + "\n")


if __name__ == "__main__":
    main()
