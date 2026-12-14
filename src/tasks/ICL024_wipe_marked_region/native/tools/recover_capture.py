"""Finish encoding a fully executed and synchronized capture after encoder failure."""
import argparse
import json
from pathlib import Path
import shutil

from finalize_captures import finalize_recording
from register_clean import ROOT, check_provenance, check_replay, load, register


def commands(path):
    with path.open() as file:
        return [row for line in file if "control" in (row:=json.loads(line))]


def recover(plan, recording):
    plan, recording = plan.resolve(), recording.resolve()
    plan.relative_to(ROOT)
    recording.relative_to(ROOT)
    result_file = recording/"result.json"
    original = load(result_file)
    expected = load(plan/"result.json")
    if not original.get("physics_pass") or any(original["remaining_mark_cells"]):
        raise ValueError("Capture did not independently finish the task")
    check_provenance(plan,recording,expected,original)
    if original["physics_steps"] != expected["physics_steps"]:
        raise ValueError("Capture recovery physics step count differs")
    source_steps = commands(plan/"commands.jsonl")
    recorded_steps = commands(recording/"commands.jsonl")
    if source_steps != recorded_steps or len(recorded_steps) != original["physics_steps"]:
        raise ValueError("Capture stopped before the last planned motor step")
    check_replay(plan,recording)
    diagnostic = recording/"result.before_encoding_recovery.json"
    if not diagnostic.exists():
        shutil.copyfile(result_file,diagnostic)
    recovered = dict(original,passed=True,replayed_from=str(plan),capture_pending_encoding=True)
    recovered["initial_encoding_error"] = recovered.pop("error","")
    recovered.pop("traceback",None)
    finalize_recording(recording,recovered)
    for filename in ("commands.jsonl","curobo_planner_calls.jsonl",
                     "curobo_nominal_paths.jsonl","curobo_scene_snapshots.jsonl"):
        shutil.copyfile(plan/filename,recording/filename)
    register(plan,recording)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan",type=Path)
    parser.add_argument("recording",type=Path)
    args = parser.parse_args()
    recover(args.plan,args.recording)


if __name__ == "__main__":
    main()
