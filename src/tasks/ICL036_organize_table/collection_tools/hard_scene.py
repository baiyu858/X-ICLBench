"""ICL036 layout using the shared certified assets and real head-camera checks."""

from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

import numpy as np


POLICY = "icl036_serveware_mixed_hard_v4"
CLEARANCE_M = 0.025
PLACEMENT_MARGIN_M = CLEARANCE_M + 0.002
PLACEMENTS = (
    ("back", "notebook", -0.370, 0.337, 0),
    ("back", "tissue_box", -0.140, 0.346, 0),
    ("back", "headphones", 0.091, 0.338, 0),
    ("back", "phone", 0.342, 0.341, 0),
    ("middle", "eggplant", -0.369, 0.174, 90),
    ("middle", "banana", -0.136, 0.178, 90),
    ("middle", "red_food_tongs", 0.103, 0.156, 0),
    ("middle", "carrot", 0.349, 0.174, 0),
    ("left_flank", "tape_roll", -0.399, -0.056, 0),
    ("right_flank", "pear", 0.405, -0.064, 0),
    ("left_flank", "earbud_case", -0.382, -0.180, 0),
    ("right_flank", "building_block_blue", 0.382, -0.170, 0),
    ("pickup_gap", "key", -0.091, -0.289, 90),
    ("pickup_gap", "button_green", 0.113, -0.208, 0),
    ("pickup_gap", "mandarin", 0.013, -0.273, 0),
    ("pickup_gap", "eraser", 0.069, -0.108, 0),
    ("between_regions", "wood_block", -0.085, 0.033, 0),
)


def protected_corridors(serveware):
    from scipy.spatial.transform import Rotation

    corridors = []
    for info in serveware.values():
        initial_xy = np.asarray(info["initial_position"][:2])
        goal_xy = np.asarray(info["goal_center_xy"])
        transform = Rotation.from_quat(np.roll(info["initial_orientation"], -1))
        offsets = transform.apply(info["bbox_local"])[:, :2]
        half = np.max(np.abs(offsets), axis=0) + 0.004
        count = max(1, int(np.ceil(np.linalg.norm(goal_xy - initial_xy) / 0.025)))
        nodes = np.linspace(initial_xy, goal_xy, count + 1)
        for start, end in zip(nodes[:-1], nodes[1:]):
            low = np.minimum(start, end) - half
            high = np.maximum(start, end) + half
            corridors.append((*low, *high))
    return corridors


def place_clutter(assets, table_bounds, corridors, seed, *, camera_projection=None):
    """Keep the established mixed layout and move fixtures around this episode's paths."""
    bounds = np.asarray(table_bounds, dtype=float).reshape(2, 2)
    protected = np.asarray(corridors, dtype=float).reshape(-1, 4)
    rng = np.random.default_rng(seed)
    grid = np.arange(-10, 11) * 0.012
    offsets = np.array([(x, y) for x in grid for y in grid if np.hypot(x, y) <= 0.121])
    costs = np.linalg.norm(offsets, axis=1) + rng.uniform(0, 0.001, len(offsets))
    offsets = offsets[np.argsort(costs)]
    choices = []
    for zone, key, x, y, yaw in PLACEMENTS:
        size = np.asarray(assets[key]["size_m"][:2])
        angle = np.deg2rad(yaw)
        rotation = np.abs([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        half = rotation @ size / 2
        centers = np.array([x, y]) + offsets
        lows, highs = centers - half, centers + half
        inside = ((lows >= bounds[0] + PLACEMENT_MARGIN_M)
                  & (highs <= bounds[1] - PLACEMENT_MARGIN_M)).all(axis=1)
        gaps = np.maximum(np.maximum(lows[:, None] - protected[:, 2:],
                                     protected[:, :2] - highs[:, None]), 0)
        # The rendered-layout validator expands each protected rectangle on both axes.
        clears = (gaps.max(axis=2) >= PLACEMENT_MARGIN_M).all(axis=1)
        if camera_projection is not None:
            world_to_clip, tabletop_z, min_margin = camera_projection
            corners = np.stack([np.column_stack((xy, np.full(len(centers), z), np.ones(len(centers))))
                                for x_end in (0, 1) for y_end in (0, 1)
                                for xy in [np.column_stack(((lows, highs)[x_end][:, 0],
                                                            (lows, highs)[y_end][:, 1]))]
                                for z in (tabletop_z, tabletop_z + assets[key]["size_m"][2])], axis=1)
            clip = corners @ world_to_clip
            visible = (clip[:, :, 3] > 0).all(axis=1)
            limit = 1 - 2 * (min_margin + 0.003)
            visible &= (np.abs(clip[:, :, :2]) <= limit * clip[:, :, 3, None]).all(axis=(1, 2))
            clears &= visible
        choices.append([(centers[i], lows[i], highs[i]) for i in np.flatnonzero(inside & clears)])

    order = sorted(range(len(choices)), key=lambda i: len(choices[i]))
    selected = {}
    checks = 0

    def assign(depth):
        nonlocal checks
        if depth == len(order):
            return True
        index = order[depth]
        for center, low, high in choices[index]:
            checks += 1
            if checks > 15000:
                return False
            if any(np.linalg.norm(np.maximum(np.maximum(low - end, start - high), 0)) < PLACEMENT_MARGIN_M
                   for _, start, end in selected.values()):
                continue
            selected[index] = (center, low, high)
            if assign(depth + 1):
                return True
            del selected[index]
        return False

    if not assign(0):
        raise RuntimeError(f"Cannot fit mixed Hard clutter outside the carry corridors for seed {seed}")
    return [(zone, key, *selected[i][0].tolist(), yaw)
            for i, (zone, key, _, _, yaw) in enumerate(PLACEMENTS)]


def apply_and_qualify(env, output, seed, catalog_path, serveware):
    from tasks.ICL010_place_dual_shoes.collection_tools.hard_layout import qualify_head_view
    from pxr import UsdGeom
    from core.common import hard_scene as shared
    from core.common.task_hard import IMAGE_MARGIN
    from core.common.distractor_assets import asset_allowed_in_split, load_distractor_catalog
    from core.common.hard_scene_usd import exact_visible_bounds, world_bounds

    catalog_path = Path(catalog_path).resolve()
    catalog = load_distractor_catalog(catalog_path)
    release = json.loads(catalog_path.with_name("release.json").read_text())
    if release["status"] != "published" or release["catalog_sha256"] != catalog["sha256"]:
        raise RuntimeError("Hard clutter must come from the verified shared release")
    assets = {asset["id"]: asset for asset in catalog["assets"]}
    ids = tuple(row[1] for row in PLACEMENTS)
    config = shared.HardSceneConfig(
        catalog_path=str(catalog_path), clutter_split="train", clutter_pool_sha256=catalog["sha256"],
        distractor_count=(len(ids), len(ids)), distractor_asset_ids=ids,
        distractor_scale=(1., 1.), clearance_m=CLEARANCE_M,
    )

    def sample(layout_seed, *, config, **kwargs):
        plan = shared.sample_hard_scene(
            layout_seed, config=replace(config, distractor_count=(0, 0)), **kwargs,
        )
        for zone, key, x, y, yaw in place_clutter(
            assets, kwargs["table_bounds_xy"], kwargs["protected_regions"], layout_seed,
            camera_projection=(world_to_clip, kwargs["tabletop_z"], IMAGE_MARGIN),
        ):
            item = assets[key]
            if not asset_allowed_in_split(item, config.clutter_split):
                raise ValueError(f"{key} is outside the shared train clutter pool")
            size = item["size_m"]
            plan["distractors"].append(dict(
                zone=zone, asset=item, size_m=size, scale=1.0, yaw_deg=yaw,
                position_xyz_m=[x, y, kwargs["tabletop_z"]],
                footprint_radius_m=float(np.linalg.norm(size[:2]) / 2),
            ))
        plan["config"] = asdict(config)
        plan["layout_generation"] = POLICY
        plan["catalog"] = {k: catalog[k] for k in ("path", "sha256", "schema_version", "release_id")}
        plan.pop("plan_sha256")
        plan["plan_sha256"] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
        return plan

    manager = env.scene_manager
    camera = UsdGeom.Camera(manager.stage.GetPrimAtPath("/World/envs/env_0/Camera_0/cam_head"))
    frustum = camera.GetCamera().frustum
    world_to_clip = np.asarray(frustum.ComputeViewMatrix()) @ np.asarray(frustum.ComputeProjectionMatrix())
    low, high = world_bounds(manager.stage, manager._tables[0].prim_path)
    plan = shared.apply_hard_scene(
        env, output, seed, episode_index=0, config=config, scene_sampler=sample,
        table_bounds_xy=[*low[:2], *high[:2]], tabletop_z=float(high[2]),
        protected_regions=protected_corridors(serveware),
    )
    objects = {}
    for kind in ("rigid", "geometry"):
        for obj in manager.get_objects(env_ids=[0], object_type=kind).values():
            objects[obj.prim_path] = obj
    quality = qualify_head_view(env, plan, objects, output)
    quality["policy"] = POLICY
    clutter = [(row["asset"]["id"], *np.asarray(row["actual_bounds_world_m"])) for row in plan["distractors"]]
    nearest = {}
    for label, item in serveware.items():
        lower, upper = exact_visible_bounds(manager.stage, item["prim_path"])
        gap, name = min(
            (float(np.linalg.norm(np.maximum(np.maximum(lower[:2] - high[:2], low[:2] - upper[:2]), 0))), key)
            for key, low, high in clutter
        )
        nearest[label] = {"asset_id": name, "planar_gap_m": gap}
    quality["nearest_initial_clutter"] = nearest
    (output / "hard_layout_quality.json").write_text(json.dumps(quality, indent=2) + "\n")
    return plan, quality
