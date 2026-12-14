"""Independently validate a synchronized render repair before publication."""
import hashlib
import json
import sys
import time
from pathlib import Path

TASK = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(TASK / "code"), "/autodl-fs/data/kangning",
               "/autodl-fs/data/kangning/icl050_franka_x5_20261117/code",
               "/autodl-fs/data/kangning/icl061_solve_equation_x5_20261113/code"]


def main(out):
    out = Path(out).resolve()
    assert out.parent == TASK / "attempts"
    result = json.loads((out / "result.json").read_text())
    audit = json.loads((out / "render_replay_validation.json").read_text())
    assert result["status"] == "repair_candidate" and not result["accepted"]
    assert audit["physics_steps_during_render_playback"] == 0
    assert audit["original_physics_and_planning_reused"]
    assert hashlib.sha256((out / "extensions/render_repair/render_replay_synced.py").read_bytes()).hexdigest() == audit["renderer_script_sha256"]
    for name, expected in audit["source_manifest"].items():
        path = out / ("source_result.json" if name == "result.json" else name)
        assert path.stat().st_size == expected["size"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected["sha256"], name
    assert audit["metrics"]["max_source_hand_error_m"] < .001
    assert audit["metrics"]["max_camera_position_error_m"] < .001
    assert audit["metrics"]["max_camera_rotation_error"] < .001
    assert audit["metrics"]["max_tube_pose_error_m"] < .001
    from validate import validate
    report = validate(out)
    assert report["passed"], {name: passed for name, passed in report["checks"].items() if not passed}
    from franka_config.t32_json import validate_json
    validate_json(out)
    report["visual_review"] = "machine_render_pose_and_source_camera_checks_passed"
    report["validation_scope"] = "Original physical task evidence rechecked; repaired RGB/depth and camera poses revalidated"
    (out / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    audit.update(status="machine_validated", accepted=True, independently_validated_unix=time.time(),
                 task_validation_passed=True, synchronized_storage_passed=True,
                 human_visual_review="not_performed_by_user_for_this_repair")
    (out / "render_replay_validation.json").write_text(json.dumps(audit, indent=2) + "\n")
    result.update(status="completed", accepted=True, render_repair=audit,
                  provenance="Original physical trajectory; synchronized RGB/depth/camera poses regenerated",
                  validation_file="validation.json", storage_validation_file="storage_validation.json")
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / f'ICL012_episode_{result["episode_id"]:03d}.json').write_text(json.dumps(result, indent=2) + "\n")
    target = TASK / json.loads((out / "effective_scene.json").read_text())["output_relpath"]
    target.parent.mkdir(exist_ok=True)
    assert not target.exists(), target
    out.rename(target)
    print(json.dumps(dict(delivery=str(target), source_episode=result["source_episode"],
                          duration_s=result["video_duration_s"], render_elapsed_s=audit["elapsed_s"])), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
