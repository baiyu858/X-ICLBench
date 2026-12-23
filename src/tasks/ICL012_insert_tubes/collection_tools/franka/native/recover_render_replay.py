"""Close an interrupted replay through its original controller, preserving evidence."""
import gc
import json

expected = "render_replay_clean_episode_072_20261120T084715Z"
matches = []
for value in gc.get_objects():
    try:
        output = getattr(value, "out", None)
        recorders = getattr(value, "rec", None)
        if (output is not None and str(output).endswith(expected)
                and isinstance(recorders, dict) and recorders
                and all(type(item).__name__ == "TimelineRecorder" for item in recorders.values())):
            matches.append(value)
    except Exception:
        continue

assert len(matches) == 1, {"matching_replay_controllers": len(matches)}
controller = matches[0]
assert getattr(controller, "capture", False)
controller.finish({"error": "Resource admission failed before replay frame zero",
                   "stage": "resource_guard", "accepted": False})
print(json.dumps({"output": str(controller.out), "status": controller.report["status"],
                  "frames": controller.report["frames"],
                  "video_duration_s": controller.report["video_duration_s"]}, indent=2), flush=True)
