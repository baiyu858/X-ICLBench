"""Apply the shared Hard scene, paired human clutter, and rendered quality checks."""
import json
import math
from pathlib import Path

import numpy as np

from shared_runtime import hard_scene
from shared_runtime.camera_profile import OFFICIAL_TABLETOP_HEIGHT_M
from shared_runtime.hard_quality import QualityLimits, assess_rendered_layout
from shared_runtime.hard_scene_usd import exact_visible_bounds, world_bounds
from shared_runtime.task_hard import digest, head_rectangle, item_bounds, overlap_fraction, require_in_frame, sample_scene

CATALOG = Path(hard_scene.__file__).parent / "assets/distractors/unified/catalog.json"
TRAIN = ("green_long_pepper", "strawberry", "pumpkin", "starfruit", "button_green",
         "xylophone", "potato", "button_yellow", "mandarin", "mango", "peach",
         "pear", "lemon", "onion", "coaster")
EVAL = ("green_long_pepper", "strawberry", "pumpkin", "starfruit", "button_green",
        "xylophone", "potato", "button_yellow", "mandarin", "mango", "peach",
        "calculator", "toy_car", "rubiks_cube", "stapler")
# Ten objects with spacing for an articulated laptop. Occupancy is measured on actual masks.
LIMITS = QualityLimits(min_count=10, max_count=10, min_table_coverage=.045,
                       min_object_pixels=60, min_occupied_grid_cells=5,
                       contact_tolerance_m=.003)


def measured_chains(episode, trace, stride=1):
    from shared_runtime.hard_workspace import link_points

    angles = [[], []]
    with trace.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["step"] % stride:
                continue
            for arm, robot in zip(episode.arms, row["robots"], strict=True):
                angles[arm.index].append([robot["positions"][i] for i in arm.arm])
    return [link_points(arm.kine, angles[arm.index]) for arm in episode.arms]


def check_motion_clearance(episode, trace, plan):
    from shared_runtime.hard_workspace import clearance_to_distractors

    minimum = min(clearance_to_distractors(chain, plan["distractors"], height_aware=True)
                  for chain in measured_chains(episode, trace))
    return dict(passed=minimum > 0., minimum_link_envelope_clearance_m=minimum,
                method="all_physx_joint_samples_shared_x5_link_capsules")


def observed_clutter(reference):
    observations = [dict(item) for item in reference["clutter_observations"]]
    evidence = Path(__file__).resolve().parents[1] / "reference/hard/depth_observations.json"
    if not evidence.is_file():
        return observations
    paired = next((row for row in json.loads(evidence.read_text())
                   if row.get("preview_id") == reference["preview_id"]), {})
    scale = .32 / reference["long_side_px"]
    matches = {item["asset_id"]: item for item in paired.get("matched_clutter", ())}
    for observation in observations:
        match = matches.get(observation["asset_id"])
        if match is None or match["anchor_px"] != observation["center_px"]:
            continue
        x, y = match["center_px"]
        observation.update(depth_component=match,
                           xy_m=[(x-640)*scale, (360-y)*scale])
    return observations


def align_clutter(plan, reference, bounds, camera):
    items = plan["distractors"]
    targets = [head_rectangle(*b, camera) for b in bounds]
    regions = [np.array(r) for r in plan["placement"]["protected_regions"]]
    table = np.array(plan["placement"]["table_bounds_xy"])
    used = set()
    observations = observed_clutter(reference)
    offsets = np.zeros((1, 2))
    angles = np.arange(12) * (math.tau / 12)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    offsets = np.vstack((offsets, *(radius * directions for radius in (.02, .04, .065, .095, .13))))

    def place(item, index):
        origin = np.asarray(item["position_xyz_m"][:2])
        anchor = np.asarray(observations[index]["xy_m"])
        radius = item["footprint_radius_m"]
        margin = radius + plan["config"]["clearance_m"]
        others = [other for other in items if other is not item]
        projections = [head_rectangle(*item_bounds(other), camera) for other in others]
        for center in anchor + offsets:
            if (np.any(center < table[:2] + margin) or np.any(center > table[2:] - margin)
                    or any(math.dist(center, np.clip(center, r[:2], r[2:])) <= margin for r in regions)
                    or any(math.dist(center, other["position_xyz_m"][:2]) <= margin + other["footprint_radius_m"]
                           for other in others)):
                continue
            position = [*center.tolist(), item["position_xyz_m"][2]]
            box = head_rectangle(*item_bounds({**item, "position_xyz_m": position}), camera)
            try:
                require_in_frame(box, item["asset"]["id"])
            except ValueError:
                continue
            if (any(overlap_fraction(box, target) > .12 for target in targets)
                    or any(overlap_fraction(box, rect) > .20 for rect in projections)):
                continue
            if math.dist(center, anchor) > math.dist(origin, anchor):
                continue
            item.update(position_xyz_m=position, human_clutter_observation=index,
                        human_clutter_offset_m=math.dist(center, anchor))
            used.add(index)
            return True
        return False

    for same_identity in (True, False):
        for item in items:
            if "human_clutter_observation" in item:
                continue
            candidates = sorted(
                (i for i, row in enumerate(observations) if i not in used
                 and (row["asset_id"] == item["asset"]["id"]) == same_identity),
                key=lambda i: math.dist(observations[i]["xy_m"], item["position_xyz_m"][:2]),
            )
            for i in candidates:
                if place(item, i):
                    break
    plan["human_clutter_reference"] = observations
    plan["head_view_validation"]["distractors"] = [
        dict(id=item["asset"]["id"],normalized_image_bounds=head_rectangle(*item_bounds(item),camera).tolist())
        for item in items]


def apply_profile(episode, reference, replay_source, retry, *, revise_saved=False):
    env, stage = episode.native_env, episode.stage
    table_path = env.scene_manager._tables[0].prim_path
    low, high = world_bounds(stage,table_path)
    top = float(high[2])
    if abs(top - OFFICIAL_TABLETOP_HEIGHT_M) > .001:
        raise ValueError(f"Unexpected native tabletop height {top}")
    saved_path = replay_source / "hard_scene.json" if replay_source else None
    saved = json.loads(saved_path.read_text()) if saved_path and saved_path.is_file() else None
    if revise_saved:
        if not saved or saved["human_preview_id"] != reference["preview_id"]:
            raise ValueError("Hard appearance source must match the paired human layout")
        from hard_policy import revise_scene
        revise_scene(saved)
    if saved:
        config = hard_scene.HardSceneConfig(**saved["config"])
        placement = saved["placement"]
        seed = saved["seed"]

        def sampler(seed, **kwargs):
            plan = {k:v for k,v in saved.items() if k not in
                    ("applied_table","overrides_file","overrides_sha256","quality","geometry")}
            return plan
    else:
        from laptop_expert import laptop_links
        from shared_runtime.native_x5 import robot_root
        left,right = laptop_links(episode)
        parts = [exact_visible_bounds(stage,str(p.GetPath())) for p in (left,right)]
        a = np.min([v[0] for v in parts],axis=0)
        b = np.max([v[1] for v in parts],axis=0)
        regions = [[a[0]-.025,a[1]-.026,b[0]+.025,b[1]+.026]]
        for key in env.robot_manager.robot_key:
            root = robot_root(key,stage)
            for name in ("base_link","link1","link2","link3","link4","link5","link6","link7","link8"):
                x,y = world_bounds(stage,f"{root}/{name}")
                if x[2] < top+.09:
                    regions.append([x[0]-.016,x[1]-.016,y[0]+.016,y[1]+.016])
        from shared_runtime.hard_workspace import (
            LINK_RADIUS_M, clearance_to_distractors, rasterize_swept_regions,
        )

        table_xy = np.r_[low[:2], high[:2]]
        chains = measured_chains(episode, replay_source / "trajectory.jsonl", stride=4) if replay_source else []

        def protected_at(height):
            return regions + rasterize_swept_regions(
                chains, table_xy, grid=.04, padding=LINK_RADIUS_M, z_max=top+height,
            )

        placement = dict(table_bounds_xy=table_xy.tolist(), tabletop_z=top,
                         protected_regions=protected_at(.21))
        split = "train" if reference["episode_index"] < 50 else "eval"
        config = hard_scene.HardSceneConfig(table_styles=(reference["table_style"],),
                catalog_path=str(CATALOG),clutter_split=split,
                distractor_asset_ids=TRAIN if split=="train" else EVAL,
                distractor_count=(10,10),distractor_scale=(.90,1.05),clearance_m=.016)
        seed = reference["seed"] + 1000*retry

        def sampler(seed, **kwargs):
            camera = env._official_scene_profile.camera
            shortlist = ((.21, seed), (.14, seed), (.14, seed + 100003), (.14, seed + 200003))
            for height, placement_seed in shortlist:
                constraints = {**kwargs, "protected_regions": protected_at(height)}
                try:
                    plan = sample_scene(placement_seed, task_bounds=[(a,b)], camera=camera, **constraints)
                except ValueError as error:
                    if not str(error).startswith("Cannot fit a visually distributed clutter set"):
                        raise
                    continue
                align_clutter(plan, reference, [(a,b)], camera)
                clearance = min((clearance_to_distractors(chain, plan["distractors"], height_aware=True)
                                 for chain in chains), default=None)
                if clearance is not None and clearance <= .008:
                    continue
                plan["table"] = {**plan["table"], "kind":"solid", "texture_file":None,
                                 "native_plain_color_from_human_style":reference["table_style"]}
                plan.update(human_preview_id=reference["preview_id"], clutter_retry=retry,
                            preflight_sweep_height_m=height,
                            preflight_link_envelope_clearance_m=clearance)
                plan.pop("plan_sha256", None)
                plan["plan_sha256"] = digest(plan)
                return plan
            raise ValueError("Cannot place ten visible Hard distractors with measured X5 clearance")

    plan = hard_scene.apply_hard_scene(env,episode.args.output_dir,seed,
        episode_index=reference["episode_index"],batch_seed=reference["batch_seed"],
        config=config,scene_sampler=sampler,preserve_failed_layer=True,**placement)
    if abs(world_bounds(stage,table_path)[1][2]-top) > 1e-7:
        raise ValueError("Hard material changed the tabletop height")
    return plan


def check_render(episode, plan):
    import omni.replicator.core as rep
    from isaacsim.core.utils.semantics import add_update_semantics

    stage = episode.stage
    env = episode.native_env
    table = env.scene_manager._tables[0].prim_path
    add_update_semantics(stage.GetPrimAtPath(table),"icl018_table",type_label="class")
    items = plan["distractors"]
    for i,item in enumerate(items,1):
        add_update_semantics(stage.GetPrimAtPath(item["prim_path"]),f"icl018_clutter_{i}",type_label="class")
    names = list(env.capture_manager.camera_names[0])
    camera = env.capture_manager.camera_prim_paths[0][names.index("cam_head")]
    product = rep.create.render_product(camera, (640, 480), force_new=True)
    seg = rep.AnnotatorRegistry.get_annotator("semantic_segmentation",init_params={"colorize":False})
    seg.attach([product])
    try:
        for _ in range(10):
            env.render()
        payload = seg.get_data()
        data = np.asarray(payload["data"]).reshape(480,640)
        labels = payload["info"]["idToLabels"]
        mask = np.zeros(data.shape,np.uint8)
        table_mask = np.zeros(data.shape,bool)
        for k,label in labels.items():
            classes = label.get("class","").split(",") if isinstance(label,dict) else str(label).split(",")
            selected = data == int(k)
            for value in map(str.strip,classes):
                if value=="icl018_table":
                    table_mask |= selected
                elif value.startswith("icl018_clutter_"):
                    mask[selected] = int(value.rsplit("_",1)[-1])
        contacts = [{"asset_id":o["asset"]["id"],"minimum_mesh_above_table_m":
                     float(exact_visible_bounds(stage,o["prim_path"])[0][2]-plan["placement"]["tabletop_z"])}
                    for o in items]
        pixels = {o["asset"]["id"]:int(np.count_nonzero(mask==i)) for i,o in enumerate(items,1)}
        cells = sum(np.count_nonzero(mask[y:y+160,x:x+160])>=60
                    for y in range(0,480,160) for x in range(0,640,160))
        geometry = True
        for i,o in enumerate(items):
            radius = o["footprint_radius_m"]
            center = np.asarray(o["position_xyz_m"][:2])
            for other in items[:i]:
                geometry &= math.dist(center,other["position_xyz_m"][:2]) > radius + other["footprint_radius_m"]
        robot = all(math.dist(o["position_xyz_m"][:2],np.clip(o["position_xyz_m"][:2],r[:2],r[2:]))
                    > o["footprint_radius_m"]
                    for o in items for r in plan["placement"]["protected_regions"])
        record = dict(measurement="actual_rendered_semantic_masks",object_count=len(items),
                      visible_pixels_per_object=pixels,
                      clutter_coverage_of_table=float(np.count_nonzero(mask)/max(1,np.count_nonzero(table_mask | (mask>0)))),
                      occupied_grid_cells=cells,mesh_table_contacts=contacts,
                      geometry={"passed":bool(geometry)},robot_geometry={"passed":bool(robot)})
        verdict = assess_rendered_layout(record,limits=LIMITS)
        from PIL import Image
        out = episode.args.output_dir
        Image.fromarray(mask).save(out/"head_clutter_mask.png")
        Image.fromarray(table_mask).save(out/"head_table_mask.png")
        (out/"hard_quality.json").write_text(json.dumps({**record,"assessment":verdict},indent=2)+"\n")
        return verdict
    finally:
        seg.detach(product.path)
        product.destroy()
