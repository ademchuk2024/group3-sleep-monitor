"""
check_model.py - Check that a model folder will work in the web app, and score it.

For teammates handing over a model (see docs/MODEL_HANDOFF.md). Point it at a
folder that holds model.onnx and model.json:

    python scripts/check_model.py path/to/my_model_folder
    python scripts/check_model.py path/to/my_model_folder --score-on test

It does three things:
1. Checks model.json and model.onnx against what the app sends and expects,
   and lists every problem in plain words.
2. Runs the made-up sample night through the whole app path (signal
   processing, the model, smoothing, the night summary) and prints the result.
   This needs no datasets.
3. With --score-on test (or validation), scores the model on the same people
   every other model was scored on, with the same code, so the comparison is
   fair. This needs the datasets downloaded and their features built
   (docs/DATASETS.md).

Needs only the app's packages (no PyTorch).
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

import config  # noqa: E402
from sample_data.make_sample import sample_csv_bytes  # noqa: E402
from sleepmon import evaluate, experiments, pipeline, report, stage_runner  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", help="folder holding model.onnx and model.json")
    parser.add_argument("--score-on", choices=["validation", "test"],
                        help="also score it on these people (needs the datasets)")
    args = parser.parse_args()

    # 1. The shape check.
    print(f"Checking {args.folder} ...")
    try:
        # Test scores may still be missing: step 3 below is how they are measured.
        runner, about = stage_runner.StageRunner.from_folder(args.folder, need_scores=False)
    except stage_runner.ModelProblem as problem:
        print("\nNOT READY. Fix these and run this again:\n")
        print(problem)
        sys.exit(1)
    freqs, steps = stage_runner.window_shape()
    print(f"  OK: kind {about['kind']}, input {about['version']} "
          f"({stage_runner.CHANNELS[about['version']]} channel(s) x {freqs} frequencies x {steps} steps), "
          f"scaling {about['norm']}, heart rate {'yes' if about.get('use_heart_rate') else 'no'}")

    # 2. The made-up sample night, through the same path the app uses.
    processed = pipeline.process_csv(sample_csv_bytes())
    payload = report.analyse(processed, runner.predict_proba, about=dict(about, is_placeholder=False))
    # payload["windows"] holds one list per field (docs/RESULTS_JSON.md); None = unusable window.
    stages = np.array([s for s in payload["windows"]["stage"] if s is not None])
    shares = ", ".join(f"{name} {np.mean(stages == name):.0%}" for name in config.STAGES)
    print(f"  OK: the sample night ran ({len(payload['windows']['stage'])} windows). Stages: {shares}")
    print("      (The sample night is made up, so these shares say nothing about accuracy.)")

    # 3. Optional fair score on held-out people.
    if args.score_on:
        nights = experiments.load_sets(version=about["version"], norm=about["norm"],
                                       log=lambda *a: None)[args.score_on]
        if not nights:
            print(f"\nNo {args.score_on} nights found. Download the data and build the features first "
                  "(docs/DATASETS.md).")
            sys.exit(1)
        result = evaluate.evaluate(runner, nights)
        print()
        print(evaluate.format_table(result, title=f"{about.get('label', args.folder)} on {args.score_on} people"))
        if args.score_on == "test":
            measured = {k: round(result["overall"][k], 4) for k in stage_runner.SCORE_NAMES}
            print('\nFor model.json:  "test_scores": ' + json.dumps(measured))

    # The app shows the test scores to every user, so they must be in model.json.
    try:
        stage_runner.check_model_folder(args.folder)
    except stage_runner.ModelProblem as problem:
        print(f"\nALMOST READY. One thing left:\n{problem}")
        sys.exit(1)
    print("\nReady for the app. Hand over the folder as described in docs/MODEL_HANDOFF.md.")


if __name__ == "__main__":
    main()
