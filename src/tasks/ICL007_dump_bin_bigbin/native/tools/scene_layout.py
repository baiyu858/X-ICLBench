"""Build the deterministic native scene input for one reviewed human reference."""
import hashlib
import json
from pathlib import Path

from shared_runtime.camera_profile import (
    OFFICIAL_CAMERA_BACK_M, OFFICIAL_CAMERA_PITCH_FROM_VERTICAL_DEG,
    OFFICIAL_HEAD_HEIGHT_ABOVE_TABLE_M, OFFICIAL_TABLETOP_HEIGHT_M,
)
from math import cos, radians, sin, tan

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_ASSETS = Path("/nas/ouziyi/RoboDojo/.cache/robodojo_assets_repo/Assets")
IDENTITY = [1., 0., 0., 0.]


def native_entry(category, label, xyz, relative_plane, physics, visual, mode):
    x, y, _ = xyz
    return {
        "category": category, "category_idx": 0, "group": None,
        "xlim": [x, x], "ylim": [y, y], "zlim": None,
        "qpos": IDENTITY, "rotate_deg": 0, "rotate_rand": False,
        "relative_plane": relative_plane, "place_tag": None, "margin": 0.005,
        "check_mode": mode, "need_check_stable": True, "label": label,
        "default_pos": xyz, "default_ori": IDENTITY, "scale": [1., 1., 1.],
        "physics": physics, "visual": visual,
    }


def authored_scene(session, *, rim_bowl=False, cup_source=False, grasp_tab=False,
                   target_shift_x=0.0, target_shift_y=0.0, source_shift_x=0.0,
                   source_shift_y=0.0, source_yaw=0.0, hard=False,
                   hard_layout_scale=(.72, .88)):
    reference_file = ROOT / 'layouts' / ('human_hard_layouts.json' if hard else 'human_layouts.json')
    source = reference_file.read_bytes()
    record = next((item for item in json.loads(source)["records"]
                   if item["session_id"] == session), None)
    if record is None or record["review_source"]:
        raise ValueError(f"Missing reviewed source and target for {session}")
    origin_y = (OFFICIAL_HEAD_HEIGHT_ABOVE_TABLE_M
                * tan(radians(OFFICIAL_CAMERA_PITCH_FROM_VERTICAL_DEG))
                - OFFICIAL_CAMERA_BACK_M)
    rigid = {}
    native_labels = {"source": "bottle", "target": "cup"}
    for role in ("source", "target"):
        container = record["containers"][role]
        model = "rim_bowl" if rim_bowl and role == "source" else "bowl"
        if cup_source and role == "source":
            model = "source_cup"
        if grasp_tab and role == "source":
            model = "tab_bowl"
        category = f"icl007_{container['appearance']}_{model}"
        meta = metadata("Rigid", category)
        bbox = meta["geometry"]["aligned_bbox"]
        bottom = min(v[2] for v in bbox["vertices"])
        x, y = container["table_xy_m"]
        if hard:
            # Human RGB-D covers a wider table region than the fixed robot camera.
            x, y = hard_layout_scale[0] * x, hard_layout_scale[1] * y
        if role == "target":
            x += target_shift_x
            y += target_shift_y
        elif role == "source":
            x += source_shift_x
            y += source_shift_y
        # Keep the estimated table-relative distances for the first reachability test.
        pos = [x, y + origin_y, OFFICIAL_TABLETOP_HEIGHT_M - bottom]
        physics = {**meta["physics"], "type": "rigid", "size": bbox["extents"]}
        rigid[category] = [native_entry(category, native_labels[role], pos, "Table", physics, {}, "bbox")]
        if role == "source":
            source_xyz = pos
            if source_yaw:
                half_angle = radians(source_yaw) / 2
                orientation = [cos(half_angle), 0., 0., sin(half_angle)]
                rigid[category][0].update(default_ori=orientation, qpos=orientation)

    liquid = metadata("Fluid", "icl007_liquid")
    visual = {
        **liquid["visual"],
        "visual_mdl_path": str(OFFICIAL_ASSETS / "Material/Fluid/Linen_Red.mdl"),
        "scale": [1., 1., .35],
    }
    # Begin with a shallow charge centered in the bowl. Check the settled
    # particle load in PhysX before using it for expert data.
    fluid = native_entry("icl007_liquid", "wine", source_xyz, "bottle",
                         liquid["physics"], visual, "enforce")
    fluid.update(xlim=[0., 0.], ylim=[0., 0.], zlim=[0., 0.])
    asset_hashes = {}
    for kind, categories in (("Rigid", rigid), ("Fluid", {"icl007_liquid": [fluid]})):
        for category in categories:
            asset = Path(f"assets/Object/RoboDojo/{kind}/{category}/00000/object.usd")
            asset_hashes[str(asset)] = hashlib.sha256((ROOT / asset).read_bytes()).hexdigest()
    return {
        "session_id": session, "seed": record["seed"], "profile": "hard" if hard else "clean",
        **({"human_reference": record,
            "human_table_registration_xy_scale": list(hard_layout_scale)} if hard else {}),
        "target_shift_xy_m": [target_shift_x, target_shift_y],
        "source_shift_xy_m": [source_shift_x, source_shift_y],
        "source_yaw_deg": source_yaw,
        "human_layouts_sha256": hashlib.sha256(source).hexdigest(),
        "asset_sha256": asset_hashes,
        "status": "candidate_requires_physx_and_reachability",
        "variant": {"material": "red_liquid", "target_opening_diameter_m": None,
                    "completion_ratio": None},
        "native_layout": {"Rigid": rigid, "Fluid": {"icl007_liquid": [fluid]},
                          "ProhibitedArea": []},
    }


def metadata(kind, category):
    path = ROOT / f"assets/Object/RoboDojo/{kind}/{category}/00000/metadata.json"
    return json.loads(path.read_text())
