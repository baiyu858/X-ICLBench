"""Audit the one-to-one clean manifest against the locked preview source catalog."""
import argparse
import hashlib
import json
from math import hypot
import os
from pathlib import Path

from contact import inactive_arm_contact
from collection_config import CATALOG, CLEAN, CLOTH_USD, EDITION, PROFILE



def read(path):
    return json.loads(path.read_text())


def audit():
    sources = read(CATALOG)["sessions"]
    if len(sources) != 75 or len({s["id"] for s in sources}) != 75:
        raise ValueError("Expected 75 unique source sessions")
    asset_sha = hashlib.sha256(CLOTH_USD.read_bytes()).hexdigest()
    episodes, pending = [], []
    for source in sources:
        name = source["session"]
        path = CLEAN/name
        if not (path/"acceptance.json").is_file():
            pending.append(name)
            continue
        certificate = read(path/"acceptance.json")
        result = read(path/"result.json")
        if not certificate["passed"] or certificate["source_id"] != source["id"]:
            raise ValueError(f"{name}: invalid clean registration")
        if (result.get("edition") != EDITION or result.get("cloth_mesh_updates") != 0 or result.get("grasp_count") != 1
                or result.get("wipe_arms") != [result.get("grasp_arm")]):
            raise ValueError(f"{name}: wrong collection edition or gripper count")
        if result["asset_sha256"] != asset_sha or certificate["asset_sha256"] != asset_sha:
            raise ValueError(f"{name}: cloth asset differs from the clean collection")
        if not result["passed"] or result.get("capture_pending_encoding") is True:
            raise ValueError(f"{name}: incomplete replay")
        layout = path/"source_layout.json"
        layout_sha = hashlib.sha256(layout.read_bytes()).hexdigest()
        if layout_sha != certificate["layout_sha256"]:
            raise ValueError(f"{name}: layout changed after acceptance")
        replay = read(layout)["_icl024"]
        if replay["profile"] != PROFILE or replay["source_id"] != source["id"]:
            raise ValueError(f"{name}: invalid profile or replay provenance")
        original = replay["source_layout"]
        anchor = replay["table_anchor_xy_m"]
        cloth = original["cloth_center_m"]
        scale = replay["layout_scale"]
        translation = replay["layout_translation_m"]
        cloth_translation = replay["cloth_translation_m"]
        deviations = [hypot(*(v*(scale-1.)+d+c
                            for v,d,c in zip(cloth,translation,cloth_translation)))]
        for human,sim in zip(original["mark_polygons_m"],replay["mark_polygons_world_m"],strict=True):
            deviations.extend(hypot(*(b-a-offset for a,b,offset in zip(h,s,anchor,strict=True)))
                              for h,s in zip(human,sim,strict=True))
        max_displacement = max(deviations)
        camera_videos = result["camera_videos"]
        required = [entry["file"] for entry in camera_videos.values()]
        required.extend(("depth.parquet","joint.parquet","ee_pose.parquet","ee_delta.parquet",
                         "commands.jsonl","cloth_contacts.jsonl","source_layout.json","seed.json"))
        if len(camera_videos) != 5 or any(not (path/name).is_file() or not (path/name).stat().st_size for name in required):
            raise ValueError(f"{path.name}: incomplete episode")
        if any(result["remaining_mark_cells"]) or result["contact_steps"] <= 0:
            raise ValueError(f"{path.name}: physical coverage not verified")
        with (path/"commands.jsonl").open("rb") as commands:
            if hashlib.file_digest(commands,"sha256").hexdigest() != certificate["commands_sha256"]:
                raise ValueError(f"{name}: control log changed after acceptance")
            commands.seek(0)
            tool_actions = [json.loads(line) for line in commands
                            if line.startswith((b'{"attach":',b'{"detach":'))]
        arm = result["grasp_arm"]
        if (len(tool_actions) != 2 or tool_actions[0].get("attach") != arm
                or tool_actions[1] != {"detach":arm}):
            raise ValueError(f"{name}: expected one grasp and one release by arm {arm}")
        if inactive_arm_contact(path/"cloth_contacts.jsonl",arm) > .1:
            raise ValueError(f"{name}: cloth collided with the parked arm")
        hard_metadata = {}
        if PROFILE == "hard":
            from hard_wipe_scene import validate_hard_manifest
            hard = validate_hard_manifest(path,result)
            required.extend(("hard_scene.json","hard_scene_overrides.usda","distractor_catalog.json"))
            hard_metadata = dict(clutter_split=hard["config"]["clutter_split"],
                                 distractor_count=len(hard["distractors"]),
                                 tabletop_height_m=hard["placement"]["tabletop_z"],
                                 table_rgb_srgb=hard["table"]["base_color_rgb"],
                                 applied_lighting=hard["lighting_generalization"]["color_name"])
        episodes.append(dict(session=name,source_id=source["id"],source_stream=replay["source_stream"],
                             seed=replay["seed"],layout_sha256=layout_sha,
                             layout_translation_m=replay["layout_translation_m"],
                             cloth_translation_m=replay["cloth_translation_m"],
                             cloth_yaw_offset_deg=replay.get("cloth_yaw_offset_deg",0.),
                             max_landmark_displacement_m=max_displacement,
                             layout_scale=replay["layout_scale"],grasp_arm=result["grasp_arm"],
                             video_frames=result["frames"],physics_steps=result["physics_steps"],
                             duration_s=result["duration_s"],
                             files=[str(Path(name)/filename) for filename in required],
                             verification=f"{name}/acceptance.json",**hard_metadata))
    actual = {p.name for p in CLEAN.glob("session_*") if (p/"acceptance.json").is_file()}
    if actual != {e["session"] for e in episodes}:
        raise ValueError("Unexpected registered episode in the clean directory")
    return dict(task="ICL024",task_name="wipe_marked_region",profile=PROFILE,target=75,
                cloth_asset_sha256=asset_sha,
                accepted=len(episodes),complete=len(episodes)==75,episodes=episodes,pending=pending)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-complete",action="store_true")
    args=parser.parse_args()
    summary=audit()
    dest=CLEAN/"manifest.json"
    stage=CLEAN/f".manifest.{os.getpid()}.tmp"
    stage.write_text(json.dumps(summary,indent=2)+"\n")
    stage.replace(dest)
    print(f"ICL024 {PROFILE}: {summary['accepted']}/75 accepted",flush=True)
    if args.require_complete and not summary["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
