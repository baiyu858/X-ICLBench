"""Finish encoding and register recorded episodes already available on disk."""
from pathlib import Path

from collection_config import CLEAN, PROFILE, REPORTS, motion_reference
from recover_capture import recover
from register_clean import check_provenance, load, register
from video_spool import spool_path


def matching_plan(recording, captured):
    candidates = sorted(recording.parent.glob("plan_*/result.json"))
    if PROFILE == "clean":
        candidates.append(motion_reference(captured["session"])/"result.json")
    for outcome in candidates:
        planned = load(outcome)
        if not planned.get("passed") or planned.get("physics_steps")!=captured.get("physics_steps"):
            continue
        try:
            check_provenance(outcome.parent,recording,planned,captured)
        except ValueError:
            continue
        return outcome.parent
    return None


def main():
    for result in sorted(REPORTS.glob("session_*/capture_*/result.json")):
        recording = result.parent
        session = recording.parent.name
        accepted = CLEAN/session/"acceptance.json"
        if accepted.exists():
            continue
        try:
            captured = load(result)
            if not captured.get("physics_pass"):
                continue
            assets = [recording/item["file"] for item in captured["camera_videos"].values()]
            if any(not path.is_file() and not spool_path(path).is_file() for path in assets):
                continue
            if captured.get("passed") and captured.get("replayed_from"):
                register(Path(captured["replayed_from"]),recording)
                continue
            plan = matching_plan(recording,captured)
            if plan is not None:
                recover(plan,recording)
        except (ValueError,OSError,RuntimeError) as error:
            if not accepted.exists():
                print(f"{session}: {str(error).splitlines()[0]}",flush=True)


if __name__ == "__main__":
    main()
