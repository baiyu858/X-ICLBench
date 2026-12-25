"""Check recorded serveware placement, release timing and camera streams."""

import json
import subprocess

ITEMS = ("cup", "plate", "bowl")
CAMERAS = ("cam_head", "cam_left_front", "cam_right_front")


def read_json(path):
    return json.loads(path.read_text())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def validate_episode(run, split, seed):
    result = read_json(run / "result.json")
    require(result.get("scene_passed") and result.get("motion_completed") and not result.get("error"),
            result.get("error") or "Scene or motion failed")
    require(result["task"] == "ICL036" and result["variant"] == f"{split}_serveware"
            and result["seed"] == seed and result["mixed_starts"], "Scene, split or seed mismatch")
    require(tuple(result["objects_completed"]) == ITEMS, "At least one placement is missing")
    require(result["motion_seconds"]["transfer"] == 1.08, "Unexpected motion profile")
    require(max(result["final_zero_error_rad"]) <= 0.025, "Final arm pose is outside zero tolerance")
    require((run / "layout.json").is_file(), "Missing scene layout")
    with (run / "trajectory.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    require(rows and max(row["idle_zero_error_rad"] for row in rows) <= 0.025, "Idle arm left zero")
    for item in ITEMS:
        proof = result["item_motion"][item]
        limit = 0.001 if item == "plate" else 0.007
        require(proof["grasp_style"] == "wall_pinch" and "wall_contact" in proof, f"{item} wall grip is unverified")
        final = result["final_objects"][item]
        require(final["in_zone"] and final["upright"] and abs(final["floor_gap_m"]) <= limit,
                f"{item} is outside its region or unsettled at the end")
        release, = [e["step"] for e in result["events"]
                    if e["target"] == item and e["phase"] == "release_authorized"]
        seat = [x for x in rows if x["target"] == item and x["phase"] == "seat_check"]
        placed = [x for x in rows if x["target"] == item and x["phase"] == "placed"]
        lift = [x["position"][2] for x in rows if x["target"] == item and x["phase"] == "lift"]
        require(seat and placed and seat[-1]["step"] <= release < placed[0]["step"]
                and proof["seat_check"]["seconds"] >= 0.30, f"{item} release order or dwell failed")
        require(all(x["in_zone"] and x["upright"] and abs(x["floor_gap_m"]) <= limit for x in seat + placed),
                f"{item} moved outside its accepted placement")
        require(all(x["gripper_m"] >= proof["held_min_m"] for x in seat)
                and all(x["gripper_m"] > 0.035 for x in placed), f"{item} gripper did not release in order")
        require(lift and max(lift) - result["objects"][item]["initial_position"][2] >= 0.055,
                f"{item} did not lift clear of the table")
    plate = result["item_motion"]["plate"]
    require(plate["table_clearance"]["min_gap_m"] >= 0.001 and plate["carry"]["max_slip_m"] <= 0.006
            and plate["carry"]["max_tilt_deg"] <= 12, "Plate clearance or grip stability failed")
    if split == "hard":
        quality = read_json(run / "hard_layout_quality.json")
        require(quality["acceptance"]["passed"], "Rendered Hard layout failed")
        require(plate["finger_clutter_clearance"]["min_gap_m"] > 0, "Plate gripper entered clutter bounds")
        for item in ITEMS:
            distances = result["item_motion"][item]["hard_clearance"]
            require({"lift", "transfer", "lower"} <= set(distances)
                    and min(value["distance_m"] for value in distances.values()) >= 0.012,
                    f"{item} lost clearance from clutter")
    expected = result["motion_videos"]["cam_head"]["frames"]
    require(expected > 0, "No rendered frames")
    for camera in CAMERAS:
        video = result["motion_videos"][camera]
        name = video["file"]
        require(name == "video_" + camera.removeprefix("cam_") + ".mp4", f"Unexpected {camera} file")
        probe = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=nb_frames,duration", "-of", "json", str(run / name)], text=True, timeout=25,
        )
        stream, = json.loads(probe)["streams"]
        require(int(stream["nb_frames"]) == video["frames"] == expected and float(stream["duration"]) > 0,
                f"{camera} frame count is inconsistent")
    slip = result["item_motion"]["cup"]["grip_slip_m"]["lift"]
    require(0 <= slip <= 0.010, "Cup slipped during lift")
    return expected
