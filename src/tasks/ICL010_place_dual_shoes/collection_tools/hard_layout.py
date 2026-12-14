"""ICL010 v19 zoned Hard layout and native head-camera qualification."""

from dataclasses import asdict, replace
import hashlib
import os
from itertools import product as cartesian_product
import json
from pathlib import Path

import numpy as np


POLICY = "icl010_zoned_clutter_v7"
CLEARANCE_M = 0.025
LEFT_LIFT_M = 0.14
SHOE_START_RANGES = {
    "shoe_b": ((-0.280, -0.254), (-0.071, -0.026), (-83, -61)),
    "shoe_a": ((0.256, 0.293), (-0.146, -0.092), (31, 58)),
}
# Keep the box and both low pickup corridors open. The transfer crosses
# between these corridors at carry height, above the two flat objects below.
PROTECTED_REGIONS = (
    (-0.117, -0.401, 0.117, -0.184),
    (-0.354, -0.170, -0.185, 0.071),
    (0.166, -0.244, 0.387, -0.014),
)
# Zone, certified asset ID, world tabletop XY, yaw. This explicit recipe is
# one training layout. The episode seed still controls shared table/lighting.
PLACEMENTS = (
    ("back", "notebook", -0.360, 0.340, 0),
    ("back", "tissue_box", -0.115, 0.363, 0),
    ("middle", "bowl_blue", 0.103, 0.323, 0),
    ("middle", "banana", -0.142, 0.197, 90),
    ("middle", "red_food_tongs", 0.119, 0.177, 0),
    ("middle", "remote_control", 0.028, 0.027, 90),
    ("left_pickup_neighbor", "green_pepper", -0.111, -0.077, 0),
    ("right_pickup_neighbor", "pumpkin", 0.182, 0.062, 0),
    ("left_box_gap", "tape_roll", -0.181, -0.246, 0),
    ("right_box_gap", "key", 0.175, -0.305, 90),
    ("left_pickup_neighbor", "ceramic_cup", -0.341, 0.149, 0),
    ("left_box_gap", "earbud_case", -0.319, -0.254, 90),
    ("right_pickup_neighbor", "plate_blue", 0.388, 0.092, 0),
    ("inside_band", "camera", 0.321, 0.275, 0),
)


def sample_shoe_starts(seed):
    # Use a separate RNG stream so shoe changes do not affect table or lighting.
    rng = np.random.default_rng(np.random.SeedSequence([seed, 10]))
    return {name: tuple(float(rng.uniform(low, high)) for low, high in ranges)
            for name, ranges in SHOE_START_RANGES.items()}


def apply_zoned_layout(env, output, seed, shoe_starts, *, placements=PLACEMENTS, regions=PROTECTED_REGIONS):
    from core.common import hard_scene
    from core.common.distractor_assets import asset_allowed_in_split, load_distractor_catalog
    from core.common.hard_scene_usd import world_bounds

    table = env.scene_manager._tables[0]
    low, high = world_bounds(env.scene_manager.stage, table.prim_path)
    catalog_path = Path(os.environ["ROBODOJO_CLUTTER_CATALOG"])
    catalog = load_distractor_catalog(catalog_path)
    release = json.loads(catalog_path.with_name("release.json").read_text())
    portable_subset = (
        release["status"] == "portable_subset"
        and release.get("asset_ids") == sorted(row[1] for row in placements)
        and release.get("source_catalog_sha256") == catalog.get("release_id")
    )
    if (release["status"] != "published" and not portable_subset) or release["catalog_sha256"] != catalog["sha256"]:
        raise ValueError("Unified clutter catalog does not match its published release")
    assets = {asset["id"]: asset for asset in catalog["assets"]}
    config = hard_scene.HardSceneConfig(
        catalog_path=catalog["path"], clutter_split="train", clutter_pool_sha256=catalog["sha256"],
        distractor_asset_ids=tuple(row[1] for row in placements),
        distractor_count=(len(placements), len(placements)), distractor_scale=(1., 1.),
        clearance_m=CLEARANCE_M,
    )

    def sample(layout_seed, *, config, **kwargs):
        # Use the shared sampler for the table and lighting. The zoned recipe
        # supplies clutter instead of using the whole-table random sampler.
        plan = hard_scene.sample_hard_scene(
            layout_seed, config=replace(config, distractor_count=(0, 0)), **kwargs,
        )
        for zone, asset_id, x, y, yaw in placements:
            asset = assets[asset_id]
            if not asset_allowed_in_split(asset, config.clutter_split):
                raise ValueError(f"{asset_id} is outside the {config.clutter_split} split")
            size = asset["size_m"]
            plan["distractors"].append(dict(
                zone=zone, asset=asset, scale=1., size_m=size, yaw_deg=yaw,
                position_xyz_m=[x, y, kwargs["tabletop_z"]],
                footprint_radius_m=float(np.linalg.norm(size[:2]) / 2),
            ))
        plan.update(config=asdict(config), layout_generation=POLICY, left_lift_m=LEFT_LIFT_M,
                    shoe_start_sampling={"seed": layout_seed, "ranges": SHOE_START_RANGES, "poses_xy_yaw": shoe_starts},
                    catalog={key: catalog[key] for key in ("path", "sha256", "schema_version", "release_id")})
        plan.pop("plan_sha256")
        plan["plan_sha256"] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
        return plan

    return hard_scene.apply_hard_scene(
        env, output, seed, episode_index=0, config=config, scene_sampler=sample,
        table_bounds_xy=[*low[:2], *high[:2]], tabletop_z=float(high[2]),
        protected_regions=regions,
    )


def geometry_evidence(env, plan, objects):
    from core.common.hard_scene_usd import exact_visible_bounds, world_bounds
    from core.common.hard_quality import require_asset_quality
    from core.common.native_x5 import robot_root
    from core.common.task_hard import rendered_bounds

    stage = env.scene_manager.stage
    items = plan["distractors"]
    table = np.asarray(plan["placement"]["table_bounds_xy"])
    table_z = plan["placement"]["tabletop_z"]
    bounds, contacts, violations = {}, [], []
    for item in items:
        asset = item["asset"]
        name = asset["id"]
        require_asset_quality(asset["quality_certificate"], current_sha256=asset["sha256"])
        low, high = bounds[name] = exact_visible_bounds(stage, item["prim_path"])
        contacts.append({"id": name, "minimum_mesh_above_table_m": float(low[2] - table_z)})
        if np.any(low[:2] < table[:2] + CLEARANCE_M - 1e-5) or np.any(high[:2] > table[2:] - CLEARANCE_M + 1e-5):
            violations.append([name, "table_edge"])
        for region in plan["placement"]["protected_regions"]:
            if np.all(high[:2] > np.asarray(region[:2]) - CLEARANCE_M) and np.all(low[:2] < np.asarray(region[2:]) + CLEARANCE_M):
                violations.append([name, "protected_workspace"])

    def gap(first, second):
        low, high = first
        other_low, other_high = second
        return np.linalg.norm(np.maximum(np.maximum(low - other_high, other_low - high), 0))

    task_bounds = {name: rendered_bounds(stage, obj.prim_path) for name, obj in objects.items()}
    clutter_bounds = list(bounds.items())
    for i, (name, box) in enumerate(clutter_bounds):
        for other, other_box in clutter_bounds[:i]:
            if gap(box, other_box) < CLEARANCE_M - 1e-5:
                violations.append([name, other])
        for other, other_box in task_bounds.items():
            if gap(box, other_box) < CLEARANCE_M - 1e-5:
                violations.append([name, other])

    roots = [robot_root(key, stage) for key in env.robot_manager.robot_key]
    robot_hits = []
    for root in roots:
        for link in ("base_link", *(f"link{i}" for i in range(1, 9))):
            path = f"{root}/{link}"
            if stage.GetPrimAtPath(path):
                link_box = world_bounds(stage, path)
                robot_hits.extend([name, path] for name, box in bounds.items() if gap(box, link_box) < 1e-4)
    return contacts, {"passed": not violations, "violations": violations}, {
        "passed": not robot_hits, "intersections": robot_hits,
    }, roots


def qualify_head_view(env, plan, objects, output):
    import cv2
    import omni.replicator.core as rep
    from isaacsim.core.utils.semantics import add_update_semantics
    from pxr import Usd, UsdGeom
    from core.common.hard_quality import assess_rendered_layout, QualityLimits
    from core.common.task_hard import IMAGE_MARGIN

    stage = env.scene_manager.stage
    contacts, geometry, robot_geometry, robot_roots = geometry_evidence(env, plan, objects)
    clutter_tags = {f"icl010_clutter_{i}": item["asset"]["id"] for i, item in enumerate(plan["distractors"])}
    table_path = env.scene_manager._tables[0].prim_path
    with Usd.EditContext(stage, env._shared_hard_layer[1]):
        for label, item in zip(clutter_tags, plan["distractors"]):
            add_update_semantics(stage.GetPrimAtPath(item["prim_path"]), label, type_label="class")
        add_update_semantics(stage.GetPrimAtPath(table_path), "icl010_table", type_label="class")
        for path in [*(obj.prim_path for obj in objects.values()), *robot_roots]:
            add_update_semantics(stage.GetPrimAtPath(path), "icl010_excluded", type_label="class")

    camera = "/World/envs/env_0/Camera_0/cam_head"
    if not stage.GetPrimAtPath(camera):
        raise RuntimeError(f"Missing official head camera {camera}")
    product = rep.create.render_product(camera, (640, 480), force_new=True, name="ICL010ClutterQuality")
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    segmentation = rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": False})
    rgb.attach([product])
    segmentation.attach([product])
    try:
        for _ in range(8):
            env.render()
        pixels = np.asarray(rgb.get_data())[:, :, :3].copy()
        annotation = segmentation.get_data()
        labels = np.asarray(annotation["data"]).squeeze().copy()
    finally:
        rgb.detach([product.path])
        segmentation.detach([product.path])
        product.destroy()

    counts = dict.fromkeys(clutter_tags.values(), 0)
    clutter = np.zeros(labels.shape, bool)
    table, excluded = clutter.copy(), clutter.copy()
    for value, label in annotation["info"]["idToLabels"].items():
        mask = labels == int(value)
        names = {name.strip() for name in label.get("class", "").split(",")}
        for name in names & clutter_tags.keys():
            counts[clutter_tags[name]] += int(mask.sum())
            clutter |= mask
        if "icl010_table" in names:
            table |= mask
        if "icl010_excluded" in names:
            excluded |= mask
    usable = (table | clutter) & ~excluded
    visible = clutter & usable
    denominator = int(usable.sum())
    # Keep the unoccluded tabletop projection as a comparison denominator.
    # The admission numerator and denominator still come from the RTX masks.
    xmin, ymin, xmax, ymax = plan["placement"]["table_bounds_xy"]
    z = plan["placement"]["tabletop_z"]
    corners = np.asarray([(xmin, ymin, z, 1), (xmax, ymin, z, 1),
                          (xmax, ymax, z, 1), (xmin, ymax, z, 1)])
    frustum = UsdGeom.Camera(stage.GetPrimAtPath(camera)).GetCamera().frustum
    world_to_clip = np.asarray(frustum.ComputeViewMatrix()) @ np.asarray(frustum.ComputeProjectionMatrix())
    projected = corners @ world_to_clip
    ndc = projected[:, :2] / projected[:, 3, None]
    xy = (ndc * [0.5, -0.5] + 0.5) * [labels.shape[1], labels.shape[0]]
    tabletop_projection = np.zeros(labels.shape, np.uint8)
    cv2.fillConvexPoly(tabletop_projection, np.rint(xy).astype(np.int32), 1)
    projected_pixels = int(tabletop_projection.sum())
    frame_margins = {}
    for item in plan["distractors"]:
        low, high = item["actual_bounds_world_m"]
        corners = np.asarray([(*point, 1) for point in cartesian_product(*zip(low, high))])
        clip = corners @ world_to_clip
        margin = 0.0 if np.any(clip[:, 3] <= 0) else (1 - np.abs(clip[:, :2] / clip[:, 3, None]).max()) / 2
        frame_margins[item["asset"]["id"]] = float(margin)
    cells = [[int(cell.sum()) for cell in np.array_split(row, 4, axis=1)]
             for row in np.array_split(visible, 3, axis=0)]
    # Same 50px per occupied cell convention as the shared T13 review tool.
    record = dict(
        policy=POLICY, measurement="actual_rendered_semantic_masks", camera=camera,
        resolution_px=[pixels.shape[1], pixels.shape[0]], object_count=len(counts),
        visible_pixels_per_object=counts, visible_table_pixels=denominator,
        visible_clutter_pixels=int(visible.sum()),
        clutter_coverage_of_table=float(visible.sum() / max(denominator, 1)),
        full_table_projection_pixels=projected_pixels,
        clutter_coverage_of_full_table_projection=float(visible.sum() / max(projected_pixels, 1)),
        grid_clutter_pixels=cells, min_grid_cell_pixels=50,
        occupied_grid_cells=sum(n >= 50 for row in cells for n in row),
        mesh_table_contacts=contacts, geometry=geometry, robot_geometry=robot_geometry,
        catalog_sha256=plan["catalog"]["sha256"],
        head_frame_margin_by_asset=frame_margins, min_head_frame_margin_required=IMAGE_MARGIN,
    )
    acceptance = assess_rendered_layout(record, limits=QualityLimits())
    if denominator < 1000:
        acceptance["passed"] = False
        acceptance["issues"].append("visible_table_mask_missing")
    if any(margin < IMAGE_MARGIN for margin in frame_margins.values()):
        acceptance["passed"] = False
        acceptance["issues"].append("clutter_outside_head_frame_margin")
    record["acceptance"] = acceptance
    cv2.imwrite(str(output / "quality_initial_head.png"), cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR))
    evidence = np.zeros((*labels.shape, 3), np.uint8)
    evidence[usable] = (95, 95, 95)
    evidence[visible] = (64, 221, 255)
    cv2.imwrite(str(output / "quality_clutter_mask.png"), evidence)
    (output / "hard_layout_quality.json").write_text(json.dumps(record, indent=2) + "\n")
    print("[ICL010 HARD QUALITY] " + json.dumps(record), flush=True)
    if not acceptance["passed"]:
        raise RuntimeError("Main-camera Hard layout failed: " + ", ".join(acceptance["issues"]))
    return record
