"""Independent audit for the 75 ICL016 clean episodes."""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from shared_runtime.five_camera_dataset import validate_dataset
from collect_clean import ASSET_MANIFEST, QUEUE
from collect_replays import EXPECTED
from gripper_visual import validate_housing_metadata
from install_replay import ARCHIVE, read, sha, write
from scene import make_scene, read_records, shift_scene
from validate_render import validate_render

ROOT = Path(__file__).resolve().parent
EPISODES = ROOT / "clean_collection/episodes"
OUTPUT = ROOT / "clean_collection/delivery_audit.json"


def validate_pairing(directory, episode, session):
    reviewed = read_records()[session]
    queued, = (item for item in read(QUEUE) if item["human_reference"]["session_id"] == session)
    if episode["human_reference"] != reviewed or queued["human_reference"] != reviewed:
        raise ValueError(f"{session}: human reference differs from reviewed first-frame measurements")
    source_info = episode["recorded_state_replay"]
    source = (ROOT / source_info["source"]).resolve(strict=True)
    if source not in {ROOT / "reports/physics_sources" / session, ARCHIVE / session}:
        raise ValueError(f"{session}: measured source does not belong to this session")
    measured = read(source / "episode.json")
    if measured["human_reference"] != reviewed or measured["layout"] != episode["layout"]:
        raise ValueError(f"{session}: installed and measured layouts differ")
    trajectory_hash = sha(source / "trajectory.jsonl")
    if trajectory_hash != source_info["physics_trajectory_sha256"] or trajectory_hash != sha(directory / "trajectory.jsonl"):
        raise ValueError(f"{session}: installed motion differs from measured motion")
    source_clock = source / "video_frames.jsonl"
    if sha(source_clock) != source_info["frame_index_sha256"]:
        raise ValueError(f"{session}: source clock hash changed")
    clock_fields = ("frame", "step", "time_s")
    with source_clock.open() as original, (directory / "video_frames.jsonl").open() as installed:
        for old, new in zip(map(json.loads, original), map(json.loads, installed), strict=True):
            if any(old[key] != new[key] for key in clock_fields):
                raise ValueError(f"{session}: camera timestamp differs at frame {old['frame']}")
    return dict(human_preview_id=reviewed["preview_id"], source=source_info["source"],
                physics_trajectory_sha256=trajectory_hash, frame_index_sha256=source_info["frame_index_sha256"])


def audit(directory, expected_session=None):
    episode = json.loads((directory / "episode.json").read_text())
    if episode.get("asset_manifest") != json.loads(ASSET_MANIFEST.read_text()):
        raise ValueError("Episode uses a different asset manifest")
    validate_housing_metadata(episode)
    reference = episode["human_reference"]
    expected_session = expected_session or directory.name
    if reference["session_id"] != expected_session:
        raise ValueError("Episode is paired with a different human session")
    if episode["seed"] != reference["seed"] or episode["seed"] != 16000 + int(expected_session[-3:]):
        raise ValueError("Episode seed does not match the human layout record")
    if episode["success"] is not True or episode["measured_cap_turn_degrees"] < 240.:
        raise ValueError("Measured cap removal does not pass")
    if episode["cap_lift_m"] < .034:
        raise ValueError("The unscrewed cap was not physically lifted")
    shift = episode.get("layout_shift_xy_m", [0., 0.])
    if len(shift) != 2 or np.linalg.norm(shift) > .040001:
        raise ValueError("Human layout correction exceeds 4 cm")
    reconstructed = make_scene(reference)
    shift_scene(reconstructed, shift)
    for category, rows in reconstructed["layout"]["Rigid"].items():
        saved, = episode["layout"]["Rigid"][category]
        for key in ("default_pos", "default_ori", "xlim", "ylim"):
            if not np.allclose(saved[key], rows[0][key], rtol=0., atol=1e-9):
                raise ValueError(f"{category} {key} differs from reconstructed layout")
    final_body = np.asarray(episode["body_final_m"], float)
    start_body = np.asarray(episode["layout"]["Rigid"]["icl016_body"][0]["default_pos"], float)
    if np.linalg.norm(final_body[:2] - start_body[:2]) > .025:
        raise ValueError("Bottle did not return near its human starting layout")
    initial_rotation = Rotation.from_quat(np.roll(
        np.asarray(episode["layout"]["Rigid"]["icl016_body"][0]["default_ori"]), -1))
    final_rotation = Rotation.from_quat(np.roll(
        np.asarray(episode["body_final_quaternion_wxyz"], float), -1))
    bottle_axis = [0., 0., 1.]
    cosine = initial_rotation.apply(bottle_axis) @ final_rotation.apply(bottle_axis)
    orientation_error = float(np.degrees(np.arccos(np.clip(cosine, -1., 1.))))
    if orientation_error > 8.:
        raise ValueError(f"Bottle did not return to horizontal ({orientation_error:.1f} deg)")
    cap_final = np.asarray(episode["cap_final_m"], float)
    if not .768 < cap_final[2] < .80:
        raise ValueError("The detached cap did not come to rest on the tabletop")
    frame_count = int(episode["video_frames"])
    result = validate_dataset(directory, episode, frame_count,
                              episode["dataset_validation"]["physics_samples"] - 1)
    if not result["passed"]:
        raise ValueError("Shared dataset validator failed")
    render_validation = validate_render(directory, episode["camera_videos"])
    rows = 0
    with (directory / "trajectory.jsonl").open() as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            if (row["step"] != index or len(row["robots"]) != 2
                    or {arm["arm"] for arm in row["robots"]} != {"left", "right"}):
                raise ValueError("Missing synchronized dual-arm motor command")
            for arm in row["robots"]:
                commands = np.asarray(arm["joint_position_command"], float)
                if commands.shape != (8,) or not np.isfinite(commands).all():
                    raise ValueError("Invalid saved motor command")
            rows += 1
    if rows != result["physics_samples"]:
        raise ValueError("Motor command trace length differs from physics timeline")
    return dict(session=expected_session, seed=episode["seed"],
                measured_cap_turn_degrees=episode["measured_cap_turn_degrees"],
                cap_lift_m=episode["cap_lift_m"],
                body_final_translation_m=float(np.linalg.norm(final_body-start_body)),
                body_final_orientation_error_deg=orientation_error,
                layout_shift_xy_m=shift, render_validation=render_validation, **result)


def main():
    directories = sorted(path for path in EPISODES.iterdir() if path.is_dir())
    actual = {directory.name for directory in directories}
    expected = set(EXPECTED)
    if actual != expected:
        raise ValueError(f"Missing sessions {sorted(expected-actual)}; unexpected sessions {sorted(actual-expected)}")
    results = []
    for directory in directories:
        try:
            result = audit(directory)
            result["source_pairing"] = validate_pairing(directory, read(directory / "episode.json"), directory.name)
            results.append(result)
        except Exception as exc:
            results.append(dict(session=directory.name, passed=False, error=str(exc)))
    passed = sum(row["passed"] for row in results)
    write(OUTPUT, dict(
        task_id="ICL016", profile="clean",
        audited_at=datetime.now(timezone.utc).isoformat(),
        expected=75, passed=passed, episodes=results))
    print(f"{passed}/75 clean episodes independently audited")
    return passed == 75


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
